"""
Inference service for OpenAI-compatible generation.

Provides the core generation logic for chat completions, text completions,
and embeddings. Handles streaming via TextIteratorStreamer.

Implementation notes:
1. Thread-based streaming (Transformers generate() is blocking)
2. TextIteratorStreamer bridges generate() to async iteration
3. Request queue prevents GPU memory conflicts
4. Steering integration is transparent to API layer
"""

import asyncio
import dataclasses
import contextlib
import contextvars
import gc
import time
import math
from dataclasses import dataclass
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Event, Thread
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Iterator,
    Optional,
    TypeVar,
    Union,
)

import torch

from miserver.api.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatLogprobAlternative,
    ChatLogprobs,
    ChatLogprobToken,
    ChatMessage,
    ChatUsage,
    DEFAULT_MAX_TOKENS,
    CompletionTokensDetails,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    CompletionLogprobs,
    TextCompletionChoice,
    TextCompletionRequest,
    TextCompletionResponse,
    Usage,
    constrains_a_document,
    is_empty_inline_set,
    llamacpp_renders_template_itself,
    renders_tools,
)
from miserver.core.errors import (
    BarrierSteerFailedError,
    ContextLengthExceededError,
    EmbeddingInputTooLongError,
    EmbeddingVectorInvalidError,
    EngineUnsupportedError,
    FieldNotHonouredError,
    InvalidScoringRequestError,
    NoChatTemplateError,
    ResponseFormatUnsupportedError,
    ScoringNumericalError,
    ScoringPrecisionUnavailableError,
    GenerationAbandonedError,
    GenerationOutOfMemoryError,
    MiServerError,
    ModelBusyError,
    ModelNotLoadedError,
    ModelNotFoundError,
    WeightsTornError,
)
from miserver.core.logging import get_logger
from miserver.ml.constrained_decoding import (
    CompiledConstraint,
    GrammarCache,
    JsonConstraintProcessor,
    constrained_header,
    schema_name,
    schema_of,
    stop_token_ids,
    validate_output,
)
from miserver.ml.embedding_pooling import (
    EmbeddingOptions,
    NonFiniteEmbeddingError,
    finalize_vector,
    pool_hidden,
)
from miserver.ml.generation_config import GenerationConfig
from miserver.ml.model_loader import LoadedModelState
from miserver.services.agent_requests.context import loaded_again, note_stop
from miserver.services.prompt_encoding import (
    encode_prompt,
    encode_rendered_chat,
    encode_rendered_chats,
    llamacpp_completion_prompt,
)
from miserver.services.tool_calls import (
    ToolCallStreamFilter,
    ToolPlan,
    carries_tool_history,
    parse_tool_calls,
    plan_tools,
    prefill_token_count,
    stream_deltas,
    template_messages,
)
from miserver.services import weight_barrier as _weight_barrier
from miserver.services import jlens_stale as _jlens_stale
from miserver.services.request_queue import AdmissionAborted, RequestQueue

if TYPE_CHECKING:
    from miserver.services.model_service import ModelService
    from miserver.services.monitoring_service import MonitoringService
from miserver.services.async_iter import aiter_blocking
from miserver.services.generation_stop import (
    TIME as _STOPPED_BY_TIME,
    BlockingPull,
    ClientWatch,
    GenerationAbandoned,
    GenerationStop,
    completions_carry,
    held_for_stop,
    run_in_thread,
    watch_client,
)
from miserver.services.reasoning_split import (
    OPEN as THINK_OPEN,
    StreamingReasoningSplitter,
    split_reasoning,
)


logger = get_logger(__name__)

#: The result type of `InferenceService.run_model_work`'s callable.
_T = TypeVar("_T")



from miserver.services.inference.memory import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _draft_torch_dtype,
    _return_cached_draft_memory,
    _generation_oom_error,
    _scoring_oom_error,
    _release_generation_memory,
    _release_cached_gpu_memory,
    _stream_error_event,
    _served_max_context,
    _attention_mask_of,
    _encode_embedding,
)


from miserver.services.inference.request_state import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _CIRCUIT_APPLY_FAILED,
    _PROBE_VERDICTS,
    _REQUEST_OUTCOME,
    _MEMO_UNSET,
    _STEERING_CIRCUIT_MEMO,
    _REQUEST_STEERING,
    _STEERING_REPORT,
    note_request_steering,
    get_request_steering,
    set_steering_report,
    get_steering_report,
    _verdict_payload,
    _probe_record_done,
    _jlens_needs_position_scope,
    _request_n,
    _request_seed,
    _request_has_tools,
    _request_extra_messages,
    _constraint_type,
    SCORING_EXECUTION,
    _SLOT_OWNER,
    _PROBE_REQUEST_ID,
    reset_request_outcome,
    note_request_outcome,
    get_request_outcome,
    ServedModel,
    _SERVED_MODEL,
    current_served_model,
    current_served_name,
    structured_field_string,
    served_model_header_value,
    _commits_since,
    snapshot_served_model,
    ORIGIN_ADAPTER,
    requested_model_name,
    requested_model_not_found,
    SEED_SCOPE_REQUEST,
    SEED_SCOPE_BATCH_SHAPE,
    SEED_SCOPE_BEST_EFFORT,
    seeded_rng,
    _seed_kwargs,
    _first_reply,
    reset_probe_verdicts,
    set_probe_verdicts,
    get_probe_verdicts,
    reset_steering_memo,
    note_circuit_apply_failed,
    circuit_apply_failed,
)


from miserver.services.batch.state import BATCH_ROW  # noqa: E402  (light: enums + a ContextVar)
from miserver.services.probe_runtime import ExecutionFacts  # noqa: E402  (038 FR-38.6)
from miserver import telemetry as _telemetry  # noqa: E402  (038 S2: spans; off means a direct call)
from miserver.services.inference.types import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    ScoreSpec,
    PackedScore,
    LoadedModelInfo,
    _make_event_stopping_criteria,
    SensingRequestContext,
    _make_id_capture_criteria,
)





from miserver.services.inference.chat_format import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _render_chat_template,
    _completion_as_chat,
    _completion_chunks_as_chat,
)


# A29: the service's methods live in these mixins; each reads this module's globals at call time.
from miserver.services.inference.cbm import CbmMixin  # noqa: E402
from miserver.services.inference.embeddings import EmbeddingsMixin  # noqa: E402
from miserver.services.inference.llamacpp import LlamaCppMixin  # noqa: E402
from miserver.services.inference.probes import ProbeSensingMixin  # noqa: E402
from miserver.services.inference.scoring import ScoringMixin  # noqa: E402
from miserver.services.inference.steering import SteeringMixin  # noqa: E402
from miserver.services.inference.sensing import SensingMixin  # noqa: E402
from miserver.services.inference.batching import BatchingMixin  # noqa: E402
from miserver.services.inference.chat_format import ChatFormatMixin  # noqa: E402


def _reset_jlens_ledger() -> None:
    """Empty the process-wide J-Lens write ledger for the request just admitted (see `_admit`)."""
    from miserver.services.jlens_write_ledger import LEDGER

    LEDGER.reset()


def _reset_barrier_ledger() -> None:
    """056 task 5.5a: close the process-wide barrier ledger's scope for the request just admitted (see `_admit`): a
    path that never reaches `_dispatch_request_steering` (llama.cpp, the weights holder) reports no barrier run."""
    from miserver.services.barrier_steer_ledger import LEDGER

    LEDGER.close()


def _next_generation() -> None:
    """Every `generate()` starts here (both callers below): the position ledgers count from this prompt's first token.
    A request may run several (a completion's prompt list, `n` > 1); one ledger scope serves them all, and without
    this the second prompt read as positions past the first one (found live 2026-12-30: 503 `multi_position`)."""
    from miserver.services.barrier_steer_ledger import LEDGER as _BARRIER
    from miserver.services.jlens_write_ledger import LEDGER as _JLENS

    _BARRIER.next_generation()
    _JLENS.next_generation()


def _finish_barrier_request() -> Any:
    """056 task 5.5 (M43): the request's barrier snapshot (cached by the ledger; None when nothing ran), then the
    ledger's scope CLOSED, so no later generation outside `_dispatch_request_steering` (the weights holder, parity)
    is steered. Runs in `_admit`'s `finally` with the slot still held. Never raises."""
    from miserver.services.barrier_steer_ledger import LEDGER

    try:
        snapshot = LEDGER.snapshot()
    except Exception as exc:  # noqa: BLE001 - the close below must still run
        logger.warning("barrier_steer_snapshot_failed", error=type(exc).__name__)
        snapshot = None
    LEDGER.close()
    return snapshot


def _barrier_after_request(snapshot: Any) -> None:
    """056 FR-056.26 (task 5.5): the breaker's per-request update, AFTER the slot is released (a trip's disarm must
    not run inside the request). Never raises into the request."""
    try:
        from miserver.services.barrier_steer_runtime import RUNTIME

        RUNTIME.after_request(snapshot)
    except Exception as exc:  # noqa: BLE001
        logger.warning("barrier_steer_after_request_failed", error=type(exc).__name__)
    if snapshot is None:
        return
    try:
        from miserver.services.barrier_steer_arming import count_request

        count_request(snapshot)
    except Exception as exc:  # noqa: BLE001
        logger.warning("barrier_steer_count_request_failed", error=type(exc).__name__)


class InferenceService(
    SteeringMixin, ProbeSensingMixin, LlamaCppMixin, CbmMixin, ScoringMixin, EmbeddingsMixin,
    ChatFormatMixin, BatchingMixin, SensingMixin,
):
    """
    Handles inference for OpenAI-compatible endpoints.

    Thread safety notes:
    - One generation at a time via request queue
    - Model/tokenizer access is thread-safe for inference
    - Steering values applied via hooks (not thread-local)

    Attributes:
        request_queue: The request queue for managing concurrency
    """

    def __init__(
        self,
        model_service: Optional["ModelService"] = None,
        max_concurrent: int = 1,
        max_pending: Union[int, Callable[[], int]] = 5,
        kv_cache_mode: str = "dynamic",
        speculative_model: Optional[str] = None,
        speculative_num_tokens: int = 5,
        enable_cbm: bool = False,
        cbm_config: Optional[dict] = None,
        cbm_force_serial_monitoring: bool = False,
    ) -> None:
        """
        Initialize the inference service.

        Args:
            model_service: Reference to ModelService for model info
            max_concurrent: Maximum concurrent GPU operations
            max_pending: Maximum pending requests in queue, or a callable read at each admission
            kv_cache_mode: KV cache mode ("static" or "dynamic")
            speculative_model: HF model ID for draft model (speculative decoding)
            speculative_num_tokens: Number of tokens for draft model to propose
            enable_cbm: Whether to enable continuous batching backend
            cbm_config: Configuration dict for CBM backend
            cbm_force_serial_monitoring: When True, route requests with SAE
                monitoring enabled through the serial path for accurate
                per-request activation attribution instead of CBM batching.
        """
        self._model_service = model_service
        self._request_queue = RequestQueue(max_concurrent, max_pending)
        if max_concurrent > 1:
            # The serial queue is a correctness boundary, not just a perf
            # knob: per-request steering overrides, monitoring attribution,
            # and sensing all assume exactly one generation mutates the
            # global SAE state at a time (011 R1). CBM is the supported
            # concurrency path.
            logger.warning(
                "max_concurrent_above_one_breaks_request_isolation",
                max_concurrent=max_concurrent,
                detail="per-request steering/monitoring/sensing require 1; "
                       "use the CBM backend for batching",
            )
        # Only the answer when NO model is loaded. Where inputs go is read from
        # the loaded model in _get_input_device; a bare "cuda" here meant GPU 0,
        # which on a multi-GPU node is often not where the model was placed.
        self._device = "cpu"
        self._model_state = LoadedModelState()
        self._kv_cache_mode = kv_cache_mode
        self._speculative_model_id = speculative_model
        # What the operator configured, kept apart from the live id above: a
        # draft that fails to load disables speculation, and a model reloaded
        # on another card must be able to try again.
        self._configured_speculative_model_id = speculative_model
        self._speculative_num_tokens = speculative_num_tokens
        # Lazy-loaded on first use. Thread-safety note: with max_concurrent=1
        # only one generate call is active at a time, so the double-init race
        # (two requests both seeing None and both loading the draft model) is
        # practically impossible. If max_concurrent is ever raised above 1, add
        # a threading.Lock here before reading/writing _draft_model.
        self._draft_model: Any = None
        # Set while a model is unloading, cleared when the next one is loaded:
        # no draft is loaded, or kept, in between (see on_model_unloading).
        self._draft_suspended = False
        # Advanced by every unload (on_model_unloading), which every model change
        # goes through. A draft whose load began under another epoch was placed
        # for another model and is not kept (see _get_draft_model). Review round
        # 3, 2026-09-14.
        self._model_epoch = 0
        # Feature 25: (model identity, GrammarCache) for the loaded model; dropped on unload.
        self._grammar_cache_entry: Optional[tuple[Any, GrammarCache]] = None
        # Advanced by every admitted request; an idle cache release scheduled under an
        # older value is void (_schedule_idle_cache_release).
        self._idle_release_generation = 0
        self._cbm_force_serial_monitoring = cbm_force_serial_monitoring
        # Feature 31 (FR-31.13): every cache that outlives one request registers here, and the
        # weight barrier drops them all whenever it takes or adopts a hold.
        self._cache_invalidators: list[Callable[[], None]] = []
        self.register_cache_invalidator(self._invalidate_draft_state)

        # Continuous Batching backend. Initialised once in __init__ when
        # enable_cbm=True, then started in on_model_loaded(). The start() call
        # itself is not thread-safe but on_model_loaded() is only ever called
        # from the model-load worker thread, so no race exists in practice.
        self._cbm_backend: Any = None
        if enable_cbm:
            from miserver.services.cbm_backend import ContinuousBatchingBackend

            self._cbm_backend = ContinuousBatchingBackend(**(cbm_config or {}))

    @property
    def request_queue(self) -> RequestQueue:
        """Get the request queue."""
        return self._request_queue

    def _unloading_refusal(self) -> Optional[ModelBusyError]:
        """The refusal for a request while the loaded model is being unloaded; None otherwise."""
        state = getattr(self, "_model_state", None)
        if getattr(state, "is_unloading", False) is not True:
            return None
        current = state.current
        return ModelBusyError(
            f"The model '{getattr(current, 'model_name', None)}' is being unloaded; retry once "
            "the unload finishes.",
            details={"model_id": getattr(current, "model_id", None), "unloading": True},
        )

    def refuse_if_unloading(self) -> None:
        """Refuse a request for the loaded model while it is being unloaded.

        Raises:
            ModelBusyError: the model is being unloaded (503 model_busy on /v1).
        """
        refusal = self._unloading_refusal()
        if refusal is not None:
            raise refusal

    def _weights_refusal(self) -> Optional[WeightsTornError]:
        """The refusal for a request while the resident weights are torn (031 FTID §7.5)."""
        return _weight_barrier.get_weight_barrier().admission_refusal()

    def refuse_if_weights_torn(self) -> None:
        """Refuse a request while the resident weights are torn (FR-31.11).

        Raises:
            WeightsTornError: 503 server_error `weights_torn`, with Retry-After.
        """
        refusal = self._weights_refusal()
        if refusal is not None:
            raise refusal

    def register_cache_invalidator(self, fn: Callable[[], None]) -> None:
        """Register a cache that outlives one request (FR-31.13.1): the weight barrier drops it
        before any weight changes, so no cache built on old weights serves new ones."""
        self._cache_invalidators.append(fn)

    def invalidate_request_caches(self) -> int:
        """Run every registered invalidator; returns how many ran. Called by the weight barrier
        each time it takes or adopts a hold (quiesce, `serving_pause`, `internal_write`)."""
        invalidators = list(getattr(self, "_cache_invalidators", ()))
        for fn in invalidators:
            fn()
        return len(invalidators)

    def _invalidate_draft_state(self) -> None:
        """Drop per-model cached state that could carry across requests (FR-31.13.2).

        transformers builds a new KV cache per `generate`, for the resident model and for the
        speculative draft (`assistant_model`), so at this version nothing persists. A `_cache`
        attribute left on either model would be a cache built on the old weights: it is dropped
        and logged. The draft's WEIGHTS are kept; only cached state goes.
        """
        state = getattr(self, "_model_state", None)
        current = getattr(state, "current", None)
        for role, model in (
            ("draft", getattr(self, "_draft_model", None)),
            ("resident", getattr(current, "model", None)),
        ):
            try:
                attrs = vars(model)
            except TypeError:
                continue
            if attrs.get("_cache") is not None:
                logger.warning("request_cache_dropped", model=role)
                attrs["_cache"] = None

    @asynccontextmanager
    async def _admit(
        self,
        raise_refusal: bool = True,
        background: bool = False,
        *,
        requested_model: Optional[str] = None,
    ) -> AsyncIterator[Optional[MiServerError]]:
        """A request-queue slot for work on the loaded model, or a refusal while that model unloads.

        THE way work takes a slot (test_unload_admission asserts no other caller
        of the queue's acquire). Hardware acceptance, 2026-09-14, item 11: an
        unload moves the weights to the CPU while the model still reports as
        loaded, and a request arriving 1-3 s in ran on the half-moved model and
        answered 500 ("index is on cuda:0, different from other tensors on cpu").

        Checked twice. Before queueing, so a request arriving during an unload
        is told to retry at once instead of waiting behind the requests the
        unload is draining. And again once the slot is held, because an unload
        can begin while a request waits: ModelService.unload_model marks the
        model before it drains the queue, and the drain waits for this slot, so
        a request that finds no mark here runs before any weight moves.

        With `raise_refusal` False the refusal is yielded instead of raised, for
        a stream whose 200 is already committed.

        Feature 26 (026 FTDD §7):

        * `background=True` takes the slot through `RequestQueue.acquire_background()` — a batch
          chunk, never counted as pending, always behind a waiting interactive request.
        * ⚠ RE-ENTRANT FOR THE TASK THAT HOLDS THE SLOT, AND ONLY THAT TASK. A batch chunk holds
          the one slot (MAX_CONCURRENT_REQUESTS=1) and runs each row through the unchanged
          synchronous service method, which enters `_admit()` itself; without re-entry that call
          waits forever for a slot its own task holds. The owner is a TASK, read from
          `_SLOT_OWNER`, and compared with `asyncio.current_task()`: a child task created inside
          the slot inherits the context variable but is a DIFFERENT task, so it queues normally
          and can never run concurrently with its parent by mistake. Re-entry still refuses
          while the model unloads, and does no bookkeeping (the outer acquisition owns it).

        033 D-31, `requested_model`: the name the request asked for (`request.model`). The route
        resolved it BEFORE admission, and the resident can change while the request queues (an
        adapter unloaded by a pause queued ahead of it). Once the slot is held the name is checked
        again against the resident's served and base names, and a name that no longer means the
        resident is refused exactly as an unknown name is (`requested_model_not_found`, 404
        `model_not_found`), never served by whatever is resident now. Re-entry checks too: a batch
        row runs through the service method inside its chunk's slot and names its own model.
        """
        owner = _SLOT_OWNER.get()
        current = asyncio.current_task()
        barrier = _weight_barrier.get_weight_barrier()
        # The barrier's own holder task takes the slot to PAUSE serving: the torn refusal, the
        # abort and the quiescing gate are for the work it holds out, never for itself (it must
        # be able to take the slot to recover a torn set), and its long hold is not a request
        # duration (031 review D18).
        holder = barrier.is_holder_task(current)

        def refused() -> Optional[MiServerError]:
            return (
                self._unloading_refusal()
                or (None if holder else self._weights_refusal())
                or (None if holder else self._requested_model_refusal(requested_model))
            )

        # ⚠ `owner is current`, not merely "the variable is set": a child task inherits the
        # variable and must NOT inherit the slot (mutation control M3).
        if owner is not None and owner is current:
            refusal = refused()
            if refusal is not None and raise_refusal:
                raise refusal
            if refusal is None:
                # Re-captured for this request (a batch row runs inside its chunk's slot).
                self._capture_served_model()
                # A batch row is its own request: its J-Lens report starts empty on every engine.
                _reset_jlens_ledger()
                # 056 task 5.5a: and its barrier report (the row's own dispatch opens it again).
                _reset_barrier_ledger()
            yield refusal
            return
        # 031 review D9: while the barrier takes the slot, a new arrival parks OUTSIDE the queue
        # until the barrier holds it, so it cannot overtake the barrier's waiter (Python 3.11's
        # Semaphore lets a newcomer overtake a woken waiter; the image runs 3.13 since
        # 2026-10-21, whose Semaphore does not, and the gate is kept so the order never rests
        # on the interpreter) and the drain is bounded by the work already in flight.
        gate = barrier.admission_gate(current)
        if gate is not None:
            await gate.wait()
        refusal = refused()
        if refusal is None:
            admitted = False
            entered = False
            barrier_ran: Any = None
            barrier_opened = False
            abort = None if holder else barrier.abort_event
            try:
                slot = (
                    self._request_queue.acquire_background(abort=abort)
                    if background
                    else self._request_queue.acquire(abort=abort, record=not holder)
                )
                # 038 FR-38.15: the wait for the slot is the `millm.queue.wait` child span.
                wait_started = time.time_ns()
                position = getattr(self._request_queue, "pending_count", None)
                async with slot:
                    entered = True
                    _telemetry.record_span(
                        "millm.queue.wait", wait_started, time.time_ns(),
                        **{"millm.queue.position_at_entry": position},
                    )
                    refusal = refused()
                    if refusal is None or not raise_refusal:
                        if refusal is None:
                            admitted = True
                            # Work is running: a cache release scheduled before it is void.
                            self._idle_release_generation = (
                                getattr(self, "_idle_release_generation", 0) + 1
                            )
                            # ⚠ HERE, with the slot held (032 FR-32.6.6): the name every response
                            # builder reports. Read before the slot it could name weights a load
                            # replaced while this request queued; read after it, weights replaced
                            # since generation ended (mutation control: move it out of the slot).
                            self._capture_served_model()
                            # ENH-016 046 FR-046.23 (FTID §3.8): the J-Lens stale rule, here with the slot held so
                            # no request runs between a commit and the check; never for the barrier's own holder
                            # task (its hold pauses serving; the next admission after it checks). M29, M32.
                            if not holder:
                                # 048 (FTDD §6.7, task 3.3): handles of profiles deactivated without the slot
                                # are removed here, before the stale rule, with the slot held.
                                from miserver.services.jlens_runtime import JLensRuntime as _JLensRuntime

                                _JLensRuntime().reap()
                                _jlens_stale.evaluate()
                                # 2026-12-22 defect: the J-Lens write ledger starts empty for EVERY request, here at
                                # the one admission every engine path shares. Only `_dispatch_request_steering` reset
                                # it, and the llama.cpp paths never call that, so a GGUF answer reported the last
                                # transformers request's J-Lens run (`X-miLLM-Steering: jlens;...`) forever.
                                _reset_jlens_ledger()
                                # 056 task 5.5a: the barrier ledger too (llama.cpp never reaches the dispatch).
                                _reset_barrier_ledger()
                                # 056 FR-056.18 (task 5.2, M15): every barrier handle last at its block output,
                                # here with the slot held, after any hook change made without it.
                                from miserver.services.barrier_steer_runtime import RUNTIME as _BarrierRuntime

                                _BarrierRuntime.pin_last()
                                barrier_opened = True
                        token = _SLOT_OWNER.set(current)
                        try:
                            yield refusal
                        finally:
                            _SLOT_OWNER.reset(token)
                            if barrier_opened:
                                # 056 task 5.5 (M43): snapshot, then close the scope, with the slot held.
                                barrier_ran = _finish_barrier_request()
                        return
            except AdmissionAborted:
                if entered:
                    raise
                # The weights turned torn while this request waited (FR-31.11.3): woken and
                # refused, never served by the barrier's eventual release.
                refusal = self._weights_refusal() or WeightsTornError(
                    "The resident weights were left mid-write and are not served.",
                    details={"weights_state": "torn"},
                )
            finally:
                if admitted:
                    # The slot is free again (the `async with` has exited).
                    self._schedule_idle_cache_release()
                if barrier_opened:
                    # 056: the breaker update runs after the slot is released (FTASKS 6.6).
                    _barrier_after_request(barrier_ran)
        if raise_refusal:
            raise refusal
        yield refusal

    def _requested_model_refusal(self, requested: Optional[str]) -> Optional[MiServerError]:
        """The D-31 refusal when `requested` no longer means the resident, else None.

        The same test as `resident_identity.matches_resident` (the served name with overlays, or
        the bare base name, 033 D12), read from THIS service's model state rather than the
        singleton, so a request is checked against the model it would actually run on. Nothing
        is refused when no name was requested (work that is not a `/v1` request: the barrier's
        holder, probe scoring, a batch chunk's outer slot) or when the resident's names cannot be
        read as text. Nothing loaded is refused too: the route found a model before the request queued.
        """
        if not requested:
            return None
        from miserver.services import resident_identity

        state = getattr(self, "_model_state", None)
        loaded = getattr(state, "current", None)
        if loaded is None:
            if getattr(state, "is_loaded", None) is not False:
                return None  # a stand-in for the state that says neither
            # Unloaded while the request was prepared or queued. Without this the engine's first read of the
            # model raised a plain RuntimeError, answered 500 (058 review).
            return ModelNotLoadedError("The model was unloaded while this request waited. Load a model, then try again.")
        try:
            served = resident_identity.served_name(loaded)
            base = resident_identity.base_served_name(loaded)
        except Exception:  # noqa: BLE001 - an unreadable stand-in is not a refusal
            logger.warning("served_name_read_failed", exc_info=True)
            return None
        names = {n for n in (served, base) if isinstance(n, str) and n}
        if not names or requested in names:
            return None
        available = served if isinstance(served, str) and served else None
        logger.info("v1_requested_model_no_longer_resident", model=requested, served=available)
        return requested_model_not_found(requested, available)

    def _capture_served_model(self) -> None:
        """Record the served model for this request (`current_served_model()`). Called by
        `_admit` with the slot held, and by the continuous-batching paths, which hold no slot and
        so capture once at entry (D-13: weight operations refuse while CBM is active)."""
        state = getattr(self, "_model_state", None)
        _SERVED_MODEL.set(snapshot_served_model(getattr(state, "current", None)))

    def _response_model_name(self) -> str:
        """The `model` a response reports: the served name captured inside the slot.

        Falls back to the loader's row name only for work that never captured one (a stand-in
        `_admit` in a test, or a builder reached without a slot), which is what every builder
        read before 032.
        """
        captured = current_served_name()
        if captured is not None:
            return captured
        model_info = self.get_loaded_model_info()
        return model_info.name if model_info else "unknown"

    @asynccontextmanager
    async def hold_admission(self) -> AsyncIterator[None]:
        """Hold THE admission slot for the weight barrier until the block exits (031 §7.2).

        Enters `_admit()` as an interactive waiter (never `background`), so it queues behind
        in-flight work exactly as a request does, waits for that work to finish, and while held
        no request, batch chunk or model work is admitted: with one slot
        (MAX_CONCURRENT_REQUESTS=1, D-04) the barrier then has the model to itself. The slot is
        released on exit, including on an exception raised inside the block.

        It runs NO model work: the caller (`weight_barrier.serving_pause` / `internal_write`)
        does whatever must not overlap generation. A model being unloaded refuses
        (`ModelBusyError`) as it does for a request. ⚠ Inside the block the slot belongs to the
        barrier: the holder task must not route requests through `_admit()` itself, and a child
        task that does waits until the block exits (the deadlock rule of addendum §2.1).
        """
        async with self._admit():
            yield

    async def run_model_work(self, fn: Callable[[], _T]) -> _T:
        """Model work that is not generation, inside ONE admission slot, with every SAE suppressed.

        THE seam for probe scoring, probe parity and the parity forward at arm time (FR-27.6,
        T-73). Before Feature 27 neither the parity route nor the arm route took a slot at all, so
        a parity forward ran concurrently with a generation on the same model; and neither
        suppressed steering, so a profile steering an EARLIER layer moved the residual parity
        compared against miWorkbench's recorded scores.

        ⚠ The slot is taken through `_admit()` — the only way work takes one
        (`test_every_request_queue_slot_is_taken_through_admission`) — so a model being unloaded
        refuses before `fn` runs. Suppression is entered in `_unsteered_call`, INSIDE the worker
        thread, because it is per-thread: entered around the `await` it would suppress nothing in
        the thread that runs the forward.
        """
        async with self._admit():
            return await asyncio.to_thread(self._unsteered_call, fn)

    def _unsteered_call(self, fn: Callable[[], _T]) -> _T:
        """Run `fn` with every attached SAE suppressed — in THIS thread, the worker's."""
        with self._unsteered():
            return fn()

    def _schedule_idle_cache_release(self) -> None:
        """Once the queue has stayed idle for TRANSFORMERS_IDLE_CACHE_RELEASE_S, give the model's cards torch's unused cache back.

        torch keeps the blocks a finished request freed, and nvidia-smi — what
        miWorkbench's placement and every other tenant of the node read — counts
        them as used: after three requests the RTX 3080 Ti sat at 12,004 MiB used
        with 155 MiB free until the model was unloaded (hardware acceptance,
        2026-09-14). Only the out-of-memory path emptied the cache.

        Released only when idle, and never during a request (_release_idle_cache
        takes the queue's slot). The cost falls on the next request, which
        reserves those segments again: replaying a 2,000 + 64-token request on
        OLMo-2-13B's cuda:0 through the allocator model, 29 cudaMalloc calls for
        1,070 MiB; on Qwen2.5-7B, 13 for 428 MiB — against seconds of generation.
        Waiting first keeps back-to-back requests (a labeling run) from paying it
        on every request. A GGUF model's memory is llama.cpp's, not torch's.

        Not while continuous batching runs: its manager generates without a queue
        slot (the queue reads idle during CBM generation), so a release timed by
        the queue could run in the middle of a CBM request. A serial request —
        sampling parameters CBM cannot serve fall back to it — used to schedule
        one anyway.
        """
        from miserver.core.config import settings

        # Called from _admit's `finally`: anything raised here would replace the
        # request's own answer (a 400 became an AttributeError in a test with a
        # stand-in queue). Housekeeping never does that.
        try:
            if self._engine_is_llamacpp() or self._use_cbm() or not self._loaded_gpu_indices():
                return
            delay = float(settings.TRANSFORMERS_IDLE_CACHE_RELEASE_S)
            # `occupied_count`, not `pending_count`: a batch chunk waiting for or holding the slot
            # is work too (026 FTDD §7), and a release must not be timed around it.
            if delay < 0 or getattr(self._request_queue, "occupied_count", 0):
                return
            generation = getattr(self, "_idle_release_generation", 0)
            loop = asyncio.get_running_loop()
            tasks = self.__dict__.setdefault("_idle_release_tasks", set())

            def start() -> None:
                task = loop.create_task(self._release_idle_cache(generation))
                tasks.add(task)
                task.add_done_callback(tasks.discard)

            loop.call_later(delay, start)
        except Exception as e:  # noqa: BLE001 - never replace the request's outcome
            logger.warning("idle_cache_release_not_scheduled", error=str(e))

    async def _release_idle_cache(self, generation: int) -> None:
        """Empty torch's cache on the model's cards, unless work has been admitted since `generation`.

        The checks and the slot come with no await between them, so no request can
        be admitted in between; holding the slot keeps any that arrive during the
        release from starting until it is done. Checked again here, not only when
        scheduled: continuous batching may have started since, and it holds no slot.
        """
        if generation != getattr(self, "_idle_release_generation", 0):
            return
        if self._request_queue.occupied_count or self._use_cbm():
            return
        indices = self._loaded_gpu_indices()
        if not indices or self._engine_is_llamacpp():
            return
        try:
            async with self._request_queue.acquire():
                freed = await asyncio.to_thread(_release_cached_gpu_memory, indices)
        except Exception as e:  # noqa: BLE001 - a full queue, a closed loop: nothing to release now
            logger.warning("idle_cache_release_skipped", error=str(e))
            return
        logger.info("idle_cache_released", freed_mb_by_device=freed)

    def is_model_loaded(self) -> bool:
        """Check if a model is currently loaded."""
        return self._model_state.is_loaded

    def get_loaded_model_info(self) -> Optional[LoadedModelInfo]:
        """
        Get info about the currently loaded model.

        Returns:
            LoadedModelInfo if a model is loaded, None otherwise
        """
        if not self._model_state.is_loaded:
            return None

        loaded = self._model_state.current
        if loaded is None:
            return None

        from miserver.services import resident_identity

        try:
            served = resident_identity.served_name(loaded)
            base = resident_identity.base_served_name(loaded)
        except Exception:  # noqa: BLE001 - a name read must never fail the caller
            logger.warning("served_name_read_failed", exc_info=True)
            served = base = None
        return LoadedModelInfo(
            name=loaded.model_name,
            model_id=loaded.model_id,
            loaded_at=loaded.loaded_at,
            served_name=served if isinstance(served, str) else None,
            base_served_name=base if isinstance(base, str) else None,
        )

    @property
    def _model(self) -> Any:
        """Get the loaded model."""
        if not self._model_state.is_loaded:
            raise RuntimeError("No model is loaded")
        return self._model_state.current.model

    @property
    def _tokenizer(self) -> Any:
        """Get the loaded tokenizer."""
        if not self._model_state.is_loaded:
            raise RuntimeError("No model is loaded")
        return self._model_state.current.tokenizer

    def _get_input_device(self) -> str:
        """
        Return the device where model inputs (input_ids) should be placed.

        A split model's `model.device` names its first parameter's device, which
        under accelerate dispatch need not be the embedding's. The answer comes
        from `gpu_placement.model_input_device`, shared with the loader's compile
        warm-up: the model's own `get_input_embeddings()` first, which knows a
        nested multimodal layout (gemma-4 keeps its text stack at
        `model.language_model`), then `hf_device_map`. This list named only flat
        layouts, so a split gemma-4 sent its inputs to whichever card the map
        listed first.
        """
        if not self._model_state.is_loaded:
            return self._device
        try:
            from miserver.ml.gpu_placement import model_input_device

            device = model_input_device(self._model_state.current.model)
            if device is None:
                raise LookupError("the model names no input device")
            return device
        except Exception:
            # The loader recorded which cards the model is on; the first of
            # them beats a device the model does not live on.
            indices = getattr(self._model_state.current, "gpu_indices", None) or []
            if indices:
                return f"cuda:{indices[0]}"
            return self._device

    def _use_cbm(self) -> bool:
        """Whether to use continuous batching for generation."""
        return self._cbm_backend is not None and self._cbm_backend.is_running

    def cbm_enabled(self) -> bool:
        """The continuous batching manager is configured in this process (running or not).
        Structured output is refused while it is (FR-25.11.3)."""
        return self._cbm_backend is not None

    def _logits_width(self) -> int:
        """The model's logits width — not `len(tokenizer)`, which differs when a head pads its
        vocabulary; an xgrammar bitmask narrower than the logits would leave the tail unmasked."""
        model = self._model
        try:
            head = model.get_output_embeddings()
            if head is not None and getattr(head, "weight", None) is not None:
                return int(head.weight.shape[0])
        except Exception:  # noqa: BLE001 - fall back to the config
            pass
        config = getattr(model, "config", None)
        width = getattr(config, "vocab_size", None) or getattr(
            getattr(config, "text_config", None), "vocab_size", None
        )
        return int(width or len(self._tokenizer))

    def _grammar_cache(self) -> GrammarCache:
        """The current model's grammar cache, built on first use after a load (keyed by model id
        and `loaded_at`, so a reload never reuses a stale TokenizerInfo)."""
        from miserver.core.config import settings

        loaded = self._model_state.current
        key = (getattr(loaded, "model_id", None), getattr(loaded, "loaded_at", None))
        entry = getattr(self, "_grammar_cache_entry", None)
        if entry is None or entry[0] != key:
            cache = GrammarCache(
                self._tokenizer,
                self._logits_width(),
                stop_token_ids(self._model, self._tokenizer),
                int(settings.STRUCTURED_OUTPUT_GRAMMAR_CACHE),
            )
            entry = (key, cache)
            self._grammar_cache_entry = entry
        return entry[1]

    async def _compile_constraint(self, request: Any) -> Optional[CompiledConstraint]:
        """Compile a request's `response_format` BEFORE the admission slot, off the event loop:
        a cold compile is 0.1-0.7 s on the served tokenizers and must never hold the GPU slot."""
        response_format = getattr(request, "response_format", None)
        if _constraint_type(response_format) is None:
            return None
        cache = self._grammar_cache()
        grammar = await asyncio.to_thread(cache.compile, response_format)
        return CompiledConstraint(
            response_format=response_format,
            grammar=grammar,
            vocab_size=cache.vocab_size,
            stop_ids=list(cache.stop_ids),
            header=constrained_header(response_format),
        )

    def _finish_constrained(
        self, constraint: CompiledConstraint, generated_ids: Any, text: str
    ) -> str:
        """`finish_reason` for a constrained generation (FR-25.12): complete iff the LAST
        generated token is a stop token — never matcher state, which is not consulted after the
        final token. A complete output is validated; a budget-ended one is "length", whether or
        not its partial text happens to parse.

        Raises:
            ConstrainedOutputInvalidError: a complete output that does not validate (500).
        """
        last = int(generated_ids[-1]) if len(generated_ids) > 0 else None
        if last is None or last not in constraint.stop_ids:
            return "length"
        try:
            validate_output(text, constraint.response_format)
        except MiServerError as exc:
            logger.error(
                "constrained_output_invalid",
                schema_name=schema_name(constraint.response_format),
                length=len(text or ""),
                reason=exc.message,
            )
            raise
        return "stop"

    def _log_constrained(self, constraint: CompiledConstraint, tokens: int, finish: str) -> None:
        logger.info(
            "constrained_generation",
            format=constraint.header,
            schema_name=schema_name(constraint.response_format),
            tokens=tokens,
            finish_reason=finish,
            mask_ms=round(sum(p.mask_ms for p in constraint.processors), 3),
        )

    def _seed_scope(self, base: str) -> str:
        """The scope a seed can promise on this path: `base`, unless the continuous batching
        manager runs in this process — its thread draws from the same global generator, so the
        promise is only best-effort (FR-25.14.4: never claim wider than measured)."""
        return SEED_SCOPE_BEST_EFFORT if self._use_cbm() else base

    def seed_scope_for(self, request: Any) -> str:
        """The scope a request's seed will get, decided before it runs — for a streaming
        response, whose headers are sent before the generator body."""
        batched = bool(_request_extra_messages(request)) and not (
            isinstance(request, ChatCompletionRequest) and request.wants_scores()
        )
        return self._seed_scope(SEED_SCOPE_BATCH_SHAPE if batched else SEED_SCOPE_REQUEST)

    def loaded_model(self) -> Any:
        """The resident LoadedModel (engine, dtype, ...), or None. Read by the fingerprint."""
        return self._model_state.current if self._model_state.is_loaded else None

    @property
    def backend_name(self) -> str:
        """Active inference backend identifier for observability headers."""
        if self._engine_is_llamacpp():
            return "llamacpp"
        return "cbm" if self._use_cbm() else "serial"

    def _engine_is_llamacpp(self) -> bool:
        """Whether the resident model is served by llama.cpp.

        Reads the engine recorded at load time rather than sniffing the object:
        a duck-typed check ("does it have .config?") picks the wrong path the
        day either runtime grows an attribute the other has.
        """
        current = self._model_state.current
        return current is not None and not current.supports_hooks

    def get_backend_info(self) -> dict:
        """
        Return a description of the active inference backend and its capabilities.

        Used by the GET /api/health/inference endpoint so operators and
        clients
        can understand which path is serving requests and what its limitations are.
        """
        if self._engine_is_llamacpp():
            # Must still come FIRST, though no longer because of `streaming`:
            # this branch differs from serial on `per_request_profile_override`
            # and on `limitations`, and reporting the serial defaults would
            # advertise steering that the very next request is refused for.
            # D2: a 0 (or missing) n_ctx is the fallback, not a stated window; omit it as the
            # transformers branch does and answer not_stated.
            gguf_window = getattr(self._model_state.current, "context_length", 0) or None
            info = {
                "backend": "llamacpp",
                "description": "llama.cpp (GGUF file served through llama-cpp-python)",
                "capabilities": {
                    "streaming": True,
                    "per_request_sampling_params": True,
                    "per_request_profile_override": False,
                    "speculative_decoding": False,
                },
                "context_length": gguf_window,
                "context_window": "stated" if gguf_window else "not_stated",
                # The cache type the context was created with (f16 when the configured type
                # was refused) and why the load got its cache, embeddings and window
                # (`LoadedModel.load_decisions`, 2026-11-21).
                "kv_cache_type": getattr(self._model_state.current, "kv_cache_type", "") or None,
                "gguf_load": dict(
                    getattr(self._model_state.current, "load_decisions", None) or {}
                ) or None,
                "limitations": [
                    "batched conversations and n > 1 are not supported on "
                    "this engine",
                    "chat_template_kwargs is accepted but IGNORED: llama.cpp "
                    "applies the template baked into the GGUF file and exposes "
                    "no way to pass variables into it (except on a request with "
                    "tools or tool-call history, whose prompt miServer renders "
                    "itself and with them)",
                    "tools (function calling) are served for <tool_call> "
                    "templates (Qwen3.5/3.6 <function=...>, Hermes/Qwen2.5/Qwen3 "
                    "JSON): the GGUF's own template renders them and a llama.cpp "
                    "grammar constrains each call; LFM2 and Llama 3.1 call "
                    "formats, stop with tools, a partial assistant turn with "
                    "tools, and parameter keywords the grammar would drop "
                    "(pattern among them) are refused; minimum and maximum are "
                    "validated after generation",
                    "no PyTorch module tree, so SAE attachment, steering and "
                    "sensing are impossible rather than merely unimplemented "
                    "(the explicitly unsteered `steering: {\"features\": []}` "
                    "is accepted as no change)",
                    "response_format (json_object, json_schema) is enforced by "
                    "a llama.cpp grammar on chat that is not streamed; minimum, "
                    "maximum, pattern and any keyword the grammar would drop "
                    "are refused, as is a partial assistant turn",
                    "reasoning_content is not populated for a model whose "
                    "chat template opens <think>: llama.cpp applies the "
                    "template internally, so the prompt that would reveal it "
                    "is never visible to miServer. The trace is still delivered, "
                    "inline in content, and a client that parses think tags "
                    "itself (Open WebUI can) renders it correctly (a request "
                    "with tools is the exception: miServer renders that prompt, "
                    "so its reasoning is reasoning_content)",
                ],
            }
            if gguf_window is None:
                del info["context_length"]
            return info

        if self._use_cbm():
            backend: dict = {
                "backend": "cbm",
                "description": "ContinuousBatchingManager (high-throughput batching)",
                "capabilities": {
                    "streaming": True,
                    "per_request_sampling_params": False,
                    "per_request_profile_override": False,
                    "speculative_decoding": False,
                },
                "cbm_config": {
                    "default_temperature": getattr(
                        self._cbm_backend, "_default_temperature", None
                    ),
                    "default_top_p": getattr(
                        self._cbm_backend, "_default_top_p", None
                    ),
                    "max_queue_size": getattr(
                        self._cbm_backend, "_max_queue_size", None
                    ),
                },
                "limitations": [
                    "temperature and top_p are fixed at manager creation; "
                    "requests with different values fall back to the serial path",
                    "requests with a profile override fall back to the serial path",
                    "CBM_FORCE_SERIAL_MONITORING=true routes monitored requests "
                    "to the serial path for accurate activation attribution",
                ],
            }
        else:
            backend = {
                "backend": "serial",
                "description": "Serial request queue (one generation at a time)",
                "capabilities": {
                    "streaming": True,
                    "per_request_sampling_params": True,
                    "per_request_profile_override": True,
                    "speculative_decoding": self._speculative_model_id is not None,
                },
                "queue": {
                    "max_concurrent": self._request_queue.max_concurrent,
                    "max_pending": self._request_queue.max_pending,
                    "current_pending": self._request_queue.pending_count,
                },
                "limitations": [
                    "one generation active at a time; concurrent requests queue",
                ],
            }
        # The window a transformers model is held to, from the same reader the request check
        # uses (_check_context_length), so the advertised limit is the enforced one. Before
        # 2026-11-11 only the llama.cpp branch reported it, and miWorkbench's
        # miserver_list_models said "could not be read" for every transformers model.
        # Omitted, not 0, when no model is loaded or its config gives none. Read through the
        # state, not `self._model`, which raises when nothing is loaded: this route must answer
        # on an idle server.
        state = self._model_state
        resident = getattr(state.current, "model", None) if state.is_loaded else None
        window = _served_max_context(getattr(resident, "config", None))
        if window is not None:
            backend["context_length"] = window
        # D2 (2026-12-13): "no model" and "no stated window" are distinct answers.
        backend["context_window"] = (
            "no_model" if resident is None else "not_stated" if window is None else "stated"
        )
        return backend

    @staticmethod
    def _has_steering_override(request: Any) -> bool:
        """
        True when the request carries a per-request steering override — a profile, an intensity
        dial, or an inline `steering` set (Feature 28, FR-28.1.8), including the explicitly
        unsteered `steering: {"features": []}`. Such requests must route through the serial
        path: they mutate the process-global SAE steering state, which CBM-batched rows would
        share, and the manager runs no per-request apply/restore at all.

        Chat AND text completions carry all three fields since Feature 28 (this docstring used
        to say text completions had none). getattr-based only so an embeddings request, which
        declares none of them, answers False.
        """
        return (
            bool(getattr(request, "profile", None))
            or getattr(request, "steering_intensity", None) is not None
            or getattr(request, "steering", None) is not None
        )

    def _cbm_route_kwargs(self, request: Any) -> dict[str, Any]:
        """Everything the CBM gate must see about a request, read in ONE place.

        Feature 25 (FR-25.3.6): the manager returns one choice and has no per-request seed or
        logits processor, so a request carrying `n > 1`, a `seed`, a `response_format`
        constraint or a frequency/presence penalty (its GenerationConfig is fixed at start-up)
        would be served with that field DROPPED. Each routes to the serial path instead.
        """
        return {
            "temperature": getattr(request, "temperature", None),
            "top_p": getattr(request, "top_p", None),
            "has_steering_override": self._has_steering_override(request),
            # FR-27.1g: a CBM batch row cannot be attributed to one request's positions.
            "wants_activations": getattr(request, "return_sae_activations", None) is not None,
            "has_tools": _request_has_tools(request),
            "n": _request_n(request),
            "seeded": _request_seed(request) is not None,
            "constrained": _constraint_type(getattr(request, "response_format", None)) is not None,
            "penalised": any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0
                for v in (getattr(request, "frequency_penalty", 0.0),
                          getattr(request, "presence_penalty", 0.0))
            ),
        }

    def _use_cbm_for_request(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        has_steering_override: bool = False,
        n: int = 1,
        seeded: bool = False,
        constrained: bool = False,
        penalised: bool = False,
        wants_activations: bool = False,
        has_tools: bool = False,
    ) -> bool:
        """
        Whether to route this specific request through the CBM backend.

        ContinuousBatchingManager uses a fixed GenerationConfig (temperature, top_p
        are baked in at manager creation). Requests with different sampling params
        must fall back to the serial path to preserve correctness.

        Requests carrying a per-request ``profile`` steering override must also
        fall back to serial: CBM does not run the per-request profile
        apply/restore logic (that lives in the serial path inside the request
        queue), so serving such a request via CBM would silently use the global
        steering state instead of the requested profile — the wrong causal
        influence with no client-visible signal.

        When cbm_force_serial_monitoring is True and SAE monitoring is active,
        requests are also routed to the serial path so that captured activations
        can be accurately attributed to this specific request (batch position ≠
        request ID in CBM, so monitoring data would be inexact otherwise).
        """
        if not self._use_cbm():
            return False
        from miserver.services.weight_attachment import get_weight_service

        if get_weight_service().is_attached():
            # Feature 31 (FR-31.17, FTID §7.5): the manager generates with no admission slot, so
            # the barrier could not hold it out of a commit. Attach refuses while it runs; one
            # started since is not routed to.
            logger.info("cbm_routing_fallback_to_serial", reason="weights_attached")
            return False
        if BATCH_ROW.get() is not None:
            # Feature 26 (FTASKS 5.3): a batch row runs INSIDE its chunk's admission slot, and the
            # manager generates with no slot at all — so a row routed there would run outside the
            # slot, beside whatever the next chunk or an interactive request does.
            logger.info("cbm_routing_fallback_to_serial", reason="batch_row")
            return False
        if self._unloading_refusal() is not None:
            # The manager holds no queue slot, so nothing there refuses a model
            # being unloaded: the serial path does (_admit).
            return False
        matches = self._cbm_backend.sampling_params_match(temperature, top_p)
        if not matches:
            # Elevated to INFO so operators can correlate latency jitter with
            # requests that silently fell back from CBM to the serial path.
            logger.info(
                "cbm_routing_fallback_to_serial",
                reason="sampling_params_mismatch",
                request_temperature=temperature,
                request_top_p=top_p,
                cbm_temperature=getattr(self._cbm_backend, "_default_temperature", None),
                cbm_top_p=getattr(self._cbm_backend, "_default_top_p", None),
            )
            return False
        if has_steering_override:
            logger.info(
                "cbm_routing_fallback_to_serial",
                reason="per_request_steering_override",
            )
            return False
        # Feature 25 (FR-25.3.6, FR-25.13.7): fields the manager cannot honour route serial.
        for flag, reason in (
            (n > 1, "n_gt_1"),
            (seeded, "seeded_request"),
            (constrained, "constrained_output"),
            (penalised, "repetition_penalty"),
            (wants_activations, "return_sae_activations"),
            # Function calling (2026-10-28): the manager renders no tools and parses no calls.
            (has_tools, "tools"),
        ):
            if flag:
                logger.info("cbm_routing_fallback_to_serial", reason=reason)
                return False
        from miserver.core.config import settings as _settings

        if _settings.SENSING_FORCE_SERIAL:
            # Armed sensing forces serial routing: CBM batch rows cannot be
            # attributed to requests (Feature 11 / SEN-S1). With forcing
            # off, CBM requests simply go unsensed (begin is never called).
            if self._armed_sensing_sae() is not None:
                logger.info(
                    "cbm_routing_fallback_to_serial",
                    reason="sensing_armed",
                )
                return False

        # Feature 15: the same rule for circuit edge sensing. Asked of the
        # SERVICE, not the SAE registry — a circuit's armed state spans layers
        # and AttachedSAEState.attached_sae is only the FIRST entry, so a
        # circuit armed on layers 10+13 would go undetected if 10 were absent.
        if _settings.CIRCUIT_SENSING_FORCE_SERIAL:
            import miserver.api.dependencies as _deps

            _circ_sensing = _deps._circuit_sensing_service
            if _circ_sensing is not None and _circ_sensing.is_armed:
                logger.info(
                    "cbm_routing_fallback_to_serial",
                    reason="circuit_sensing_armed",
                )
                return False
        # Probes (Feature 24). Asks the runtime registry, not the SAE registry — a probe may sit
        # on any layer and needs no attached SAE, so the sensing clause's shape would miss it.
        # Same reasoning as the circuit clause above.
        # 047 FR-047.13: an armed J-Lens watchlist reads layers through the same hook, and the
        # continuous-batching engine has none, so it forces serial too (`has_readers`), logged
        # with its own reason when no probe is armed.
        if _settings.PROBE_FORCE_SERIAL:
            from miserver.services.probe_runtime import ProbeRuntimeState

            _readers = ProbeRuntimeState()
            if _readers.has_readers():
                logger.info(
                    "cbm_routing_fallback_to_serial",
                    reason="probes_armed" if _readers.has_armed() else "jlens_watchlists_armed",
                )
                return False
        # 048 (PD-048-T4, IC-048-11, task 3.9): any active J-Lens profile routes serial; its write hook counts
        # positions per request through one ledger, which interleaved batch slots would mix. Not a setting.
        from miserver.services.jlens_runtime import JLensRuntime

        if JLensRuntime().any_active():
            logger.info("cbm_routing_fallback_to_serial", reason="jlens_intervention_active")
            return False
        # 056 FR-056.22 (task 5.3, M19): any barrier armed to steer routes serial; its hook counts positions per
        # request through one ledger, which interleaved batch slots would mix. Not a setting.
        from miserver.services.barrier_steer_runtime import RUNTIME as _BarrierRuntime

        if _BarrierRuntime.any_armed():
            logger.info("cbm_routing_fallback_to_serial", reason="barrier_steering_armed")
            return False
        if self._cbm_force_serial_monitoring and self._is_monitoring_enabled():
            logger.info(
                "cbm_routing_fallback_to_serial",
                reason="force_serial_monitoring_active",
            )
            return False
        return True

    def _release_draft_model(self) -> None:
        """Forget the speculative draft, so the next request loads it beside the NEW model.

        The draft is loaded once, on the input device of whatever model was
        loaded then, and was never dropped. After an unload and a load on
        another card — or a load that is now split — generation handed the old
        card's draft to the new model and every proposed token crossed cards,
        or failed on a device mismatch. Also re-arms a draft that failed to
        load, since the failure may have been the old card's lack of room.

        Never raises. ModelService calls both hooks inside a bare
        `except Exception: pass`, so a failure here would also silently skip
        starting continuous batching, with nothing logged.
        """
        configured = getattr(
            self, "_configured_speculative_model_id", getattr(self, "_speculative_model_id", None)
        )
        if getattr(self, "_draft_model", None) is not None:
            logger.info("draft_model_released", model_id=configured)
        self._draft_model = None
        self._speculative_model_id = configured

    def on_model_loaded(self) -> None:
        """Called after model is loaded. Drops any old draft; starts CBM if enabled."""
        self._draft_suspended = False
        self._release_draft_model()
        if self._cbm_backend is not None and self._model_state.is_loaded:
            # Continuous batching is transformers' ContinuousBatchingManager. It
            # would be handed a llama.cpp ctypes handle and a None tokenizer.
            # This is the highest-value early guard in the file: everything
            # downstream routes on _use_cbm(), and a manager that started on the
            # wrong object would fail deep inside generation instead of here.
            if not self._model_state.current.supports_hooks:
                logger.info(
                    "cbm_skipped",
                    reason="engine_has_no_module_tree",
                    engine=self._model_state.current.engine,
                )
                return
            from miserver.ml.model_loader import model_can_generate

            if not model_can_generate(self._model_state.current.model):
                # A classifier has no `generate` and no route sends it a generation: the
                # manager would start a background generation loop around a model that
                # cannot decode (facebook/bart-large-mnli, ModernBERT NLI).
                logger.info(
                    "cbm_skipped",
                    reason="model_cannot_generate",
                    model_class=type(self._model_state.current.model).__name__,
                )
                return
            gpu_indices = list(getattr(self._model_state.current, "gpu_indices", None) or [])
            if len(gpu_indices) > 1:
                # transformers' PagedAttentionCache puts every layer's KV blocks
                # on ONE device, `model.device` (transformers 5.15.1
                # continuous_api.py:1001, cache.py:257). The layers of a split
                # model that live on another card would write and read a cache
                # that is not on their card, so every request through the
                # manager fails inside its background thread. The serial path
                # runs through accelerate's dispatch hooks and serves a split
                # model correctly. Review round 1, 2026-09-14.
                logger.info(
                    "cbm_skipped", reason="model_split_across_gpus", gpu_indices=gpu_indices
                )
                return
            try:
                model = self._model_state.current.model
                tokenizer = self._model_state.current.tokenizer
                self._cbm_backend.start(model, tokenizer)
            except Exception as e:
                logger.warning("cbm_start_failed", error=str(e))

    def on_model_unloading(self) -> None:
        """Called before model unload. Drops the draft and keeps it dropped; stops CBM if running.

        The draft stays suspended until the next model is loaded. ModelService
        drains pending requests for up to five seconds AFTER this call, and each
        of them asked for the draft: released here, it was loaded again beside
        the model being unloaded and held its memory through the next load,
        whose placement read those cards as free. Review round 2, 2026-09-14.
        """
        self._model_epoch = getattr(self, "_model_epoch", 0) + 1
        self._draft_suspended = True
        self._release_draft_model()
        # A compiled grammar belongs to the unloaded tokenizer (Feature 25).
        self._grammar_cache_entry = None
        if self._cbm_backend is not None and self._cbm_backend.is_running:
            self._cbm_backend.stop()

    def _draft_device(self) -> str:
        """The card the speculative draft goes on, whole.

        A model on one card: its input device, beside the embeddings. A model
        split across cards: the one of its cards with the most free memory, read
        live. The planner fills a split's cards in index order, each but the
        last to its whole budget, and the lowest-index card holds the input
        embeddings — so the input device is the FULLEST card of the split. A
        bf16 draft there either failed to load, silently switching speculation
        off, or took the room kept back for that card's activations and KV
        cache. Assisted generation moves token ids between the draft's card and
        the model's (transformers generation/utils.py, candidate_generator.py).
        Review round 2, 2026-09-14.

        Free memory is read only on the model's own cards (free_mb_by_index
        creates a CUDA context on each card it asks); a card that cannot be read
        is not chosen, and when none can be, the input device.
        """
        indices = self._loaded_gpu_indices() if self._model_state.is_loaded else []
        if len(indices) > 1:
            from miserver.ml.gpu_placement import free_mb_by_index

            free = free_mb_by_index(indices)
            if free:
                # On a tie, the lower index: max() keeps the first it meets.
                best = max(sorted(free), key=lambda index: free[index])
                return f"cuda:{best}"
        return self._get_input_device()

    # F18: `_circuit_serving_members` and `_sae_service_for_dial` were
    # DELETED here.
    #
    # The first forwarded to `CircuitService._serving_members`; both are now
    # `CircuitSteeringEngine`. The second built an SAEService via `__new__`,
    # leaving four fields and two collections unset — a partially-constructed
    # object on the inference hot path that worked only because the dial
    # happened to touch none of them. `SAEService.for_registry()` constructs it
    # totally.

    # ── Feature 28: request-scoped steering — dispatch, inline, unsteered, finish ──────────────

    def _get_draft_model(self) -> Any:
        """
        Lazy-load the draft model for speculative decoding.

        Returns the draft model if configured, None if not configured or load failed.

        SAE steering is compatible with speculative decoding: the SAE hook fires on
        the main model's verification pass (where it applies correctly), not on the
        draft model. The draft model proposes tokens without knowledge of steering,
        so acceptance rate is lower than baseline, but output correctness is
        preserved — every accepted token was verified by the steered main model.
        Monitoring captures real main-model activations from verification passes.
        """
        if self._speculative_model_id is None:
            return None
        if getattr(self, "_draft_suspended", False):
            # The model is unloading. A request drained during the unload would
            # otherwise load the draft again, beside the model being removed,
            # and hold its memory while the next load reads the cards as free.
            # Generation without a draft is the same text, only slower.
            return None

        if self._draft_model is None:
            try:
                from transformers import AutoModelForCausalLM

                epoch = getattr(self, "_model_epoch", 0)
                device = self._draft_device()
                logger.info(
                    "loading_draft_model",
                    model_id=self._speculative_model_id,
                    device=device,
                )
                # Whole, on one card. device_map="auto" spread the draft over
                # every card, so each proposed token crossed cards before the
                # main model could verify it.
                # At the draft checkpoint's OWN precision (`ml/native_dtype.py`). This was
                # bfloat16 whatever the checkpoint recorded.
                from miserver.core.hf_credentials import hub_token

                draft = AutoModelForCausalLM.from_pretrained(
                    self._speculative_model_id,
                    torch_dtype=_draft_torch_dtype(self._speculative_model_id),
                    device_map={"": device},
                    # The draft id is usually a Hub repo, downloaded on first use: the server
                    # credential (Feature 34), never huggingface_hub's own implicit lookup.
                    token=hub_token(),
                    # transformers >= 5.27 swaps layers for Hub kernels unless told not to; the
                    # main loader already refuses them (ml/model_loader.py), so the draft must too.
                    use_kernels=False,
                )
                if getattr(self, "_model_epoch", 0) != epoch:
                    # The model changed while this draft was loading: an unload
                    # began, or an unload AND the next load both finished. Round
                    # 2 checked the suspension flag, which that next load had
                    # already cleared, so a draft that outlasted the whole switch
                    # (one downloaded from the Hub on first use takes minutes)
                    # was kept: placed for the old model's card, holding memory
                    # the new model's placement had read as free. Review round
                    # 3, 2026-09-14.
                    logger.info("draft_model_discarded_model_changed")
                    del draft
                    _return_cached_draft_memory()
                    return None
                draft.eval()
                self._draft_model = draft
                if getattr(self, "_model_epoch", 0) != epoch:
                    # ...and again once it is KEPT. No lock guards the draft: the
                    # unload runs on the event loop while this runs in a
                    # generation thread, and one landing between the check above
                    # and the assignment advanced the epoch, found no draft to
                    # release, and this kept the draft for the model being
                    # removed. Publishing first and checking after closes that:
                    # whichever runs second sees the other. Review round 4.
                    if self._draft_model is draft:
                        self._draft_model = None
                    logger.info("draft_model_discarded_model_changed")
                    del draft
                    _return_cached_draft_memory()
                    return None
                logger.info("draft_model_loaded", model_id=self._speculative_model_id)
            except Exception as e:
                logger.warning(
                    "draft_model_load_failed",
                    error=str(e),
                    model_id=self._speculative_model_id,
                )
                self._speculative_model_id = None  # Disable future attempts
                return None

        return self._draft_model

    # =========================================================================
    # Generation Helpers
    # =========================================================================

    def _slice_generated(self, sequence, prompt_len: int):
        """Return only the newly generated tokens, for EITHER model family.

        A decoder-only model returns [prompt..., generated...], so the prompt
        must be sliced off. An ENCODER-DECODER model returns only the decoder
        output — the prompt never appears in it — and slicing it discards the
        answer.

        Verified on Falconsai/text_summarization (T5-small, is_encoder_decoder
        True): a 30-token prompt produced a 23-token summary, so
        `outputs[0][30:]` returned an empty string. Every seq2seq request came
        back HTTP 200 with content "" and no error anywhere — the failure was
        completely silent.
        """
        try:
            if bool(getattr(self._model.config, "is_encoder_decoder", False)):
                return sequence
        except Exception:
            pass
        return sequence[prompt_len:]

    def _build_generate_kwargs(
        self, gen_config: GenerationConfig, inputs: dict
    ) -> dict:
        """
        Build kwargs for model.generate() from GenerationConfig.

        Uses to_generate_kwargs() for proper penalty mapping, then adds
        tokenizer-specific pad/eos tokens and KV cache mode.
        """
        # Inject cache mode from server config if not already set
        if gen_config.cache_implementation is None and self._kv_cache_mode == "static":
            # `replace`, not a field-by-field copy, so the seed and the constraint survive.
            gen_config = dataclasses.replace(gen_config, cache_implementation="static")
        kwargs = gen_config.to_generate_kwargs()

        # Newer transformers pre-allocates the KV cache before _prefill via _init_cache.
        # Hybrid/mamba models (GraniteMoEHybrid, etc.) are given cache_implementation="hybrid".
        # Older transformers raised in _update_mamba_mask on a Dynamic/Static cache; under the
        # 5.27.1 pin that method is gone and all three caches generate (test_granite_hybrid_
        # attention_only.py), so "hybrid" is kept as the conservative choice, not a requirement.
        # Detection priority (hybrid/mamba check must come FIRST because it's the strongest
        # architectural constraint — a "static" server-level or generation_config setting
        # is wrong for these architectures and must be overridden):
        model_type = getattr(getattr(self._model, "config", None), "model_type", "")
        if "hybrid" in model_type.lower() or "mamba" in model_type.lower():
            kwargs["cache_implementation"] = "hybrid"
        elif "cache_implementation" not in kwargs or kwargs.get("cache_implementation") is None:
            model_cache_impl = getattr(
                getattr(self._model, "generation_config", None),
                "cache_implementation",
                None,
            )
            if model_cache_impl:
                kwargs["cache_implementation"] = model_cache_impl
        kwargs.update({k: v.to(self._get_input_device()) for k, v in inputs.items()})
        # `or` is wrong here: a pad_token_id of 0 is FALSY, so a model that
        # legitimately uses id 0 as its pad token silently got eos as the pad
        # filler instead. gemma-4-12B-it is exactly that case
        # (generation_config.json: pad_token_id 0, eos_token_id [1, 106, 50]).
        #
        # Harmless while every request is a single sequence — nothing is padded,
        # so the value is never written. It stops being harmless the moment a
        # batch is generated: transformers fills finished rows with this id each
        # step, so the wrong value lands in every early-finishing row.
        _pad = self._tokenizer.pad_token_id
        kwargs["pad_token_id"] = (
            _pad if _pad is not None else self._tokenizer.eos_token_id
        )

        # Do NOT replace the model's EOS list with the tokenizer's single id.
        #
        # `tokenizer.eos_token_id` is a scalar. Many chat models stop on SEVERAL
        # tokens and declare them in generation_config.json — gemma-4-12B-it
        # ships `eos_token_id: [1, 106, 50]`, where 106 is <end_of_turn>.
        # Assigning the scalar REPLACES that list, so the model closes its turn,
        # the closing token is not honoured, and generation runs on to
        # max_new_tokens. Observed against gemma-4-12B-it: valid JSON, then a
        # bare "thought" (a vocab token that survives skip_special_tokens=True),
        # then the same JSON again, repeating until the cap. It cost ~1.7x the
        # tokens of a correct stop on every single request.
        #
        # Union instead: keep everything the model declares, and add the
        # tokenizer's id only if it is missing. A model that declares nothing
        # still falls back to the tokenizer, which is what this line was for.
        # Only INTEGER ids are accepted. A generation_config carrying anything
        # else is treated as declaring nothing and we fall back to the
        # tokenizer, rather than forwarding a value generate() cannot use.
        raw_eos = getattr(
            getattr(self._model, "generation_config", None), "eos_token_id", None
        )
        if isinstance(raw_eos, int) and not isinstance(raw_eos, bool):
            declared = [raw_eos]
        elif isinstance(raw_eos, (list, tuple)):
            declared = [i for i in raw_eos if isinstance(i, int) and not isinstance(i, bool)]
        else:
            declared = []

        tok_eos = self._tokenizer.eos_token_id
        if isinstance(tok_eos, int) and not isinstance(tok_eos, bool) and tok_eos not in declared:
            declared.append(tok_eos)

        if declared:
            kwargs["eos_token_id"] = declared[0] if len(declared) == 1 else declared
        else:
            kwargs["eos_token_id"] = tok_eos

        # Make the OpenAI `stop` parameter actually STOP generation.
        #
        # It was previously honoured only as post-generation string truncation,
        # so a request with `stop` still generated every token up to
        # max_new_tokens and merely had the tail trimmed off — measured against
        # gemma-4-12B-it, passing `stop` flipped finish_reason to "stop" while
        # completion_tokens and latency were unchanged. transformers supports
        # this natively via `stop_strings`, which additionally requires the
        # tokenizer to be handed to generate().
        #
        # The caller's post-hoc truncation stays as-is: it is still needed for
        # the streaming path, and it makes the boundary exact when a stop string
        # spans a token.
        stop_sequences = getattr(gen_config, "stop_sequences", None)
        if stop_sequences:
            kwargs["stop_strings"] = list(stop_sequences)
            kwargs["tokenizer"] = self._tokenizer

        draft_model = self._get_draft_model()
        if draft_model is not None:
            kwargs["assistant_model"] = draft_model
            kwargs["num_assistant_tokens"] = self._speculative_num_tokens
            if self._is_sae_attached():
                # Draft model is unsteered; acceptance rate is lower but output
                # correctness is maintained — all accepted tokens are verified by
                # the steered main model.
                logger.debug("speculative_decoding_with_sae_attached_lower_acceptance_rate_expected")

        # Structured output (Feature 25, FR-25.10.5): a FRESH processor per generate() call —
        # matchers are stateful, and the serial n-loop and each batched chunk call this anew.
        constraint = getattr(gen_config, "constraint", None)
        if constraint is not None:
            if not isinstance(constraint, CompiledConstraint):
                # A path that never compiled the constraint must not generate unconstrained.
                raise ResponseFormatUnsupportedError(
                    "response_format reached generation without a compiled constraint on this "
                    "path; it is refused rather than ignored.",
                    details={"param": "response_format"},
                )
            from transformers import LogitsProcessorList

            processor = JsonConstraintProcessor(
                constraint.grammar, int(inputs["input_ids"].shape[0]), constraint.vocab_size
            )
            constraint.processors.append(processor)
            processors = kwargs.get("logits_processor") or LogitsProcessorList()
            processors.append(processor)
            kwargs["logits_processor"] = processors
            if kwargs.pop("assistant_model", None) is not None:
                # Assisted generation proposes tokens the processor never sees.
                kwargs.pop("num_assistant_tokens", None)
                logger.info("speculative_disabled_for_constraint", format=constraint.header)

        if kwargs.get("assistant_model") is not None and _jlens_needs_position_scope():
            # 048 (FTDD §6.5, task 3.4): a profile scoped `prompt` or `generated` counts positions per decode step;
            # speculative verification passes rewind them, so the request decodes without the draft.
            kwargs.pop("assistant_model", None)
            kwargs.pop("num_assistant_tokens", None)
            logger.info("speculative_disabled_for_jlens_positions")

        if kwargs.get("assistant_model") is not None:
            # 056 FR-056.22 (task 5.3, M20): a draft's verification forward covers several positions at once, which
            # the barrier's one-position hook refuses (`multi_position`); the request decodes without the draft.
            from miserver.services.barrier_steer_runtime import RUNTIME as _BarrierRuntime

            if _BarrierRuntime.any_armed():
                kwargs.pop("assistant_model", None)
                kwargs.pop("num_assistant_tokens", None)
                logger.info("speculative_disabled_for_barrier_steering")

        if kwargs.get("assistant_model") is not None:
            # ⚠ 038 FR-38.6 / D38.34 (U7): a draft is attached, so this request decodes
            # speculatively. Verification passes advance by whole candidate blocks and rejected
            # tokens re-run, so served positions are not the ones a probe's mask describes —
            # sensing already refuses these requests for that reason. Marked HERE, after the
            # constraint branch may have dropped the draft, so only a request that really runs
            # speculatively says so. The first reason wins (`mark_not_scored`).
            self._probe_mark_speculative()

        return kwargs

    # ── Probe monitors (Feature 24) ───────────────────────────────────────────
    #
    # Three calls, mirroring the sensing lifecycle: `_probe_begin` at the request boundary,
    # `_probe_finish` BEFORE the response is committed (the verdict has to exist before the
    # header or the terminal chunk is written), and `_probe_record` in a `finally` so an event
    # is written even when generation failed.
    #
    # ⚠ NONE OF THEM MAY RAISE. A probe is an observer; taking a generation down because a
    # monitor failed would make arming one strictly worse than not.

    #: 038 (D38.33): every probe record runs as a TRACKED task. Process-wide (the service is a
    #: singleton); `lifespan` drains it on shutdown so a record in flight is not dropped.
    _probe_record_tasks: "set[asyncio.Task]" = set()

    def _check_context_length(self, prompt_tokens: int, max_new_tokens: int) -> None:
        """
        Validate that prompt + generation fits within model context.

        Raised as ContextLengthExceededError (400 context_length_exceeded on
        /v1). It was a bare ValueError from 2026-02-07, which reached a
        non-streaming client as a 500 — an invitation to retry a request that
        can never succeed — and cut a stream off after its 200 with no error
        event and no [DONE]. Hardware acceptance, 2026-09-14 (item 7).

        Raises:
            ContextLengthExceededError: If context length would be exceeded.
        """
        max_length = _served_max_context(getattr(self._model, "config", None))
        if max_length is None:
            return  # Can't validate without config

        total = prompt_tokens + max_new_tokens
        if total > max_length:
            asked = (
                f"{prompt_tokens} in the prompt, {max_new_tokens} for the completion"
                if max_new_tokens
                else f"{prompt_tokens} in the input"
            )
            raise ContextLengthExceededError(
                f"This model's maximum context length is {max_length} tokens. However, "
                f"you requested {total} tokens ({asked}). Shorten the prompt or ask for "
                "fewer max_tokens.",
                details={
                    "max_context_tokens": max_length,
                    "requested_tokens": total,
                    "prompt_tokens": prompt_tokens,
                    "max_tokens": max_new_tokens,
                },
            )

    def check_stream_admission(self, request: ChatCompletionRequest) -> None:
        """Refuse, before a stream's 200 is committed, a chat request its generator would refuse.

        A streaming response commits its status and headers before the
        generator runs, so a refusal found there can only be an error event.
        The route calls this first, so a prompt past the model's context is a
        400 with the error envelope, as it is without streaming. The generator
        checks again (the model can change in between) and answers with an
        error event and [DONE]. Hardware acceptance, 2026-09-14 (item 7): the
        stream was cut off after its 200 with neither.

        llama.cpp is skipped: it measures its own window and its refusal is
        translated where it is raised.

        A model being unloaded is refused here too (503 model_busy), before its
        tokenizer is touched: an unload deletes it (hardware acceptance, item 11).

        Raises:
            ModelBusyError: the model is being unloaded.
            WeightsTornError: the resident weights are torn (Feature 31).
            ContextLengthExceededError: prompt tokens plus max_tokens exceed the
                model's context.
        """
        self.refuse_if_unloading()
        # Feature 31 (FTASKS 4.3): a torn set is refused here, before the 200, so the client
        # gets a 503 with Retry-After rather than an error event.
        self.refuse_if_weights_torn()
        if not self._model_state.is_loaded or self._engine_is_llamacpp():
            return
        # Function calling: a template that takes no tools, or an unrecognised call format, is
        # refused here too — before the 200 (`_chat_prompt` -> `tool_calls.plan_tools`).
        prompt, _plan = self._chat_prompt(request)
        inputs = encode_rendered_chat(self._tokenizer, prompt, return_tensors="pt")
        self._check_context_length(
            int(inputs["input_ids"].shape[1]),
            GenerationConfig.from_request(request).max_new_tokens,
        )

    def _stream_usage(
        self, id_capture: Any, prompt_len: int, chunk_count: int
    ) -> tuple[int, Optional[int]]:
        """`(completion_tokens, last_token_id)` of a streamed generation, from its TOKEN IDS.

        ⚠ F-1 (038 window, 2026-10-29): NOT the streamer's text chunks. `TextIteratorStreamer`
        yields decoded text when a word completes, so a 64-token answer arrived as 58 chunks
        and the stream reported 58 / `stop` where the same request unstreamed reported 64 /
        `length`. The ids are the same ones the non-streamed path counts
        (`_slice_generated(outputs[0], prompt_len)`), read from the stopping-criteria capture
        that sees the whole sequence after every step. `chunk_count` is returned only when no
        capture exists (a transformers without the stopping-criteria API).
        """
        ids = getattr(id_capture, "latest_ids", None) if id_capture is not None else None
        if ids is None:
            return chunk_count, None
        try:
            generated = self._slice_generated(ids[0], prompt_len)
            n = int(len(generated))
            return n, (int(generated[-1]) if n > 0 else None)
        except Exception:  # noqa: BLE001 - usage must never fail a stream
            return chunk_count, None

    def _determine_finish_reason(
        self,
        generated_token_count: int,
        max_new_tokens: int,
        last_token_id: Optional[int] = None,
    ) -> str:
        """
        Determine finish_reason per OpenAI spec.

        Returns "length" if generation hit max_tokens, "stop" otherwise.

        The OpenAI spec uses "stop" for both model-initiated stops (EOS token)
        and user-supplied stop sequences.  We log the internal stop mechanism at
        DEBUG level so operators can distinguish the two without changing the
        API-visible value.

        Args:
            generated_token_count: Number of tokens generated.
            max_new_tokens: The max_tokens limit for this request.
            last_token_id: Optional last token ID for EOS detection (non-streaming
                path only — TextIteratorStreamer does not expose individual IDs).
        """
        if generated_token_count >= max_new_tokens:
            logger.debug("finish_reason_length", count=generated_token_count)
            return "length"

        if last_token_id is not None:
            try:
                eos_id = getattr(self._tokenizer, "eos_token_id", None)
                if eos_id is not None and last_token_id == eos_id:
                    logger.debug("finish_reason_eos_token")
                else:
                    logger.debug(
                        "finish_reason_stop_other",
                        last_token_id=last_token_id,
                    )
            except Exception:
                pass  # Tokenizer not available during testing

        return "stop"

    def _apply_stop_sequences(
        self, text: str, stop_sequences: Optional[list[str]]
    ) -> tuple[str, bool]:
        """
        Truncate text at the first occurrence of any stop sequence.

        Returns:
            Tuple of (truncated_text, was_stopped).
        """
        if not stop_sequences:
            return text, False

        earliest_pos = len(text)
        found = False
        for seq in stop_sequences:
            pos = text.find(seq)
            if pos != -1 and pos < earliest_pos:
                earliest_pos = pos
                found = True

        if found:
            return text[:earliest_pos], True
        return text, False

    # =========================================================================
    # Chat Completions
    # =========================================================================

    # Batch 8 is the shipped default: 5.59x throughput with 4.8 GB of headroom
    # on a 24 GB card serving gemma-4-12B-it at Q8. Batch 12 reaches 7.31x but
    # leaves 1.7 GB, and 16 OOMed outright — too close to the edge for an
    # unattended run. This ceiling is a safety net under that default, not a
    # substitute for it.
    MAX_BATCH_ROWS = 8

    # ⚠ 038 FR-38.15: THE inference span of every request through this entry point (the paths
    # guard asserts each discovered entry point carries it, by AST). Off, a direct call.
    @_telemetry.traced_entry("chat")
    async def create_chat_completion(
        self, request: ChatCompletionRequest, *, client: Optional[ClientWatch] = None
    ) -> ChatCompletionResponse:
        """
        Create non-streaming chat completion.

        Supports n > 1 for multiple completions per request.

        Args:
            request: The chat completion request
            client: The HTTP client to watch (2026-11-22, `generation_stop.ClientWatch`): when it
                disconnects, generation stops and `GenerationAbandonedError` is raised. Watched on
                the llama.cpp paths and the transformers serial path (tracked debt: the batched and
                continuous-batching paths). None (a direct caller, the Batch API): not watched.

        Returns:
            ChatCompletionResponse with generated text

        Raises:
            RuntimeError: If no model is loaded
        """
        # SCORING FIRST (FR-25.5.8), before llama.cpp, the batched path and the CBM — as
        # create_text_completion does. Otherwise an `extra_messages` scoring request would be
        # GENERATED by the batched path with its scores dropped.
        self._refuse_max_time_off_llamacpp(request, "chat")
        if isinstance(request, ChatCompletionRequest) and request.wants_scores():
            return await self._score_chat_completion(request)

        # llama.cpp first: everything below this point reaches through
        # self._model as a torch object — tensors moved to a device, a
        # `.config`, a HuggingFace tokenizer, GenerationConfig kwargs — and a
        # GGUF model has none of it.
        if self._engine_is_llamacpp():
            return await self._llamacpp_chat_completion(request, client=client)

        # Batched extension: every conversation in ONE forward pass. Checked
        # before the CBM delegation because that path has no batch support and
        # would silently drop all but the first conversation.
        if getattr(request, "extra_messages", None):
            return await self._create_batched_chat_completion(request)

        # Delegate to CBM if active and sampling params are compatible
        if self._use_cbm_for_request(**self._cbm_route_kwargs(request)):
            return await self._cbm_chat_completion(request)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())

        # Structured output: compiled BEFORE the slot, off the event loop (FR-25.10).
        constraint = await self._compile_constraint(request)

        # Format messages to prompt (with the request's tools, and a forced call's opening).
        prompt, tool_plan = self._chat_prompt(request)
        n = getattr(request, "n", 1) or 1

        choices: list[ChatCompletionChoice] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        # 2026-11-22: a disconnect stops generate() (the stop event the streaming path uses).
        stop = GenerationStop()

        _steering_snapshot = None
        async with watch_client(stop, client), \
                self._admit(requested_model=requested_model_name(request)):
            # Per-request steering (profile, dial, or Feature 28's inline set): applied inside the
            # semaphore so concurrent requests cannot race on the global steering state. The
            # previous state is restored in the finally block below.
            _saved_steering = await self._dispatch_request_steering(
                request, request_id=completion_id
            )

            # Sensing boundary (Feature 11): n==1 only — with n>1 the
            # absolute-position accounting would concatenate independent
            # generations (documented v1 limitation; such requests go
            # unsensed rather than mis-attributed).
            _sensing_sae = self._sensing_begin(completion_id) if n == 1 else None
            _circuit_sensing = (self._circuit_sensing_begin(completion_id)
                                if n == 1 else None)
            # Probes open on EVERY request, including n>1 — unlike sensing, which simply skips.
            # A skipped probe is a silent probe, and the request has to carry a reason.
            _probe_ctx = self._probe_begin(
                completion_id,
                execution=ExecutionFacts("transformers", "batched" if n > 1 else "serial"),
            )
            _probe_verdicts = None
            if _probe_ctx is not None and n > 1:
                _probe_ctx.mark_not_scored("batched_request")
            if n > 1:
                if self._armed_sensing_sae() is not None:
                    logger.info(
                        "sensing_skipped", reason="n_gt_1", n=n,
                        request_id=completion_id,
                    )
            _sensing_full_ids = None
            _activations = None
            _extension = None

            try:
                # Tokenize input
                inputs = encode_rendered_chat(
                    self._tokenizer, prompt, return_tensors="pt"
                ).to(self._get_input_device())
                prompt_tokens = inputs.input_ids.shape[1]
                self._probe_note_prompt_length(_probe_ctx, prompt_tokens)
                self._probe_note_template_prefix(_probe_ctx, inputs.input_ids)
                self._probe_note_special_positions(_probe_ctx, inputs.input_ids)
                self._probe_note_last_user_span(
                    _probe_ctx, request.messages, inputs.input_ids, request.chat_template_kwargs,
                    tool_plan=tool_plan,
                )
                _sensing_full_ids = inputs.input_ids  # prefill-only fallback
                self._sensing_mark_history(_sensing_sae, inputs.input_ids)
                # Feature 27: this request's own activations (n == 1; the route refuses n > 1).
                _activations = self._activations_begin(request, prompt_tokens)

                # Build generation config
                gen_config = GenerationConfig.from_request(request)
                if constraint is not None:
                    gen_config = dataclasses.replace(gen_config, constraint=constraint)
                self._check_context_length(prompt_tokens, gen_config.max_new_tokens)

                # The seed covers the WHOLE n-loop: per-call seeding would make the n choices
                # identical. RNG state is process-global, so the fork made here (inside the slot)
                # spans every generate() of this request and nothing else's.
                with seeded_rng(gen_config.seed):
                    for i in range(n):
                        # Generate - offload to thread to avoid blocking the event loop
                        generate_kwargs = self._build_generate_kwargs(gen_config, inputs)
                        self._carry_abandonment(generate_kwargs, stop, client)

                        outputs = await asyncio.to_thread(
                            self._generate_sync, generate_kwargs
                        )
                        _sensing_full_ids = outputs[0]
                        if stop.abandoned:
                            stop.tokens += len(self._slice_generated(outputs[0], prompt_tokens))
                            raise self._abandoned(stop, endpoint="chat", engine="transformers",
                                                  request_id=completion_id)

                        # Notify monitoring after generation
                        self._notify_monitoring(request_id=completion_id)

                        # Decode output
                        generated_ids = self._slice_generated(outputs[0], prompt_tokens)
                        completion_text = self._tokenizer.decode(
                            generated_ids, skip_special_tokens=True
                        )
                        completion_tokens = len(generated_ids)

                        # Apply stop sequences
                        completion_text, stopped_by_sequence = self._apply_stop_sequences(
                            completion_text, gen_config.stop_sequences
                        )

                        # Determine finish reason.
                        # Pass last_token_id for EOS detection — available only in
                        # the non-streaming path where we have the full output IDs.
                        if constraint is not None:
                            finish_reason = self._finish_constrained(
                                constraint, generated_ids, completion_text
                            )
                            self._log_constrained(constraint, completion_tokens, finish_reason)
                        elif stopped_by_sequence:
                            logger.debug("finish_reason_stop_sequence")
                            finish_reason = "stop"
                        else:
                            last_token_id = (
                                int(generated_ids[-1]) if len(generated_ids) > 0 else None
                            )
                            finish_reason = self._determine_finish_reason(
                                completion_tokens,
                                gen_config.max_new_tokens,
                                last_token_id=last_token_id,
                            )

                        # A constrained document is the answer, whole: never split into
                        # reasoning, even when the template opened a <think> block. A reply that
                        # parses as a call is returned as `tool_calls` (finish_reason
                        # "tool_calls"); one that does not is served as content.
                        message, called = self._chat_reply(
                            completion_text, prompt, constraint, tool_plan
                        )
                        choices.append(
                            ChatCompletionChoice(
                                index=i,
                                message=message,
                                finish_reason="tool_calls" if called else finish_reason,
                            )
                        )

                        total_prompt_tokens += prompt_tokens
                        total_completion_tokens += completion_tokens

                if gen_config.seed is not None:
                    note_request_outcome(seed_scope=self._seed_scope(SEED_SCOPE_REQUEST))
                if constraint is not None:
                    note_request_outcome(constrained=constraint.header)

                # ⚠ BEFORE the `finally`, and before the route reads the ContextVar to write
                # `X-miLLM-Probe-Verdicts`. A verdict computed in the `finally` would exist only
                # after the response had already been handed back.
                await self._rules_finish(_probe_ctx, request, reply_text=_first_reply(choices))
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx, _sensing_full_ids)
                _extension = self._activations_finish(_activations, _sensing_full_ids)
            finally:
                self._activations_close(_activations)
                # Capture what the hooks ran under (Feature 28), then restore steering to its
                # pre-request state regardless of success/failure.
                _steering_snapshot = self._finish_request_steering(_saved_steering)
                # Flush sensing hits (post-generation, inside the semaphore
                # so the boundary can't interleave with the next request)
                await self._notify_sensing(_sensing_sae, _sensing_full_ids)
                await self._notify_circuit_sensing(_circuit_sensing, _sensing_full_ids)
                # `_probe_finish` ran before the response was built (below); this only persists.
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=_sensing_full_ids,
                    reply_text=_first_reply(choices), n_choices=n,
                )

        await self._describe_steering(_steering_snapshot, request_id=completion_id)

        model_name = self._response_model_name()

        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=model_name,
            choices=choices,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
            millm=_extension,
        )

    # ⚠ 038 FR-38.15: THE inference span of every request through this entry point (the paths
    # guard asserts each discovered entry point carries it, by AST). Off, a direct call.
    @_telemetry.traced_stream_entry("chat")
    async def stream_chat_completion(
        self, request: ChatCompletionRequest, *, client: Optional[ClientWatch] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat completion via SSE.

        Yields SSE-formatted strings: "data: {json}\\n\\n"
        First chunk has role, middle chunks have content, last has finish_reason.
        Always ends with "data: [DONE]\\n\\n".

        Args:
            request: The chat completion request

        Yields:
            SSE-formatted strings for streaming

        Raises:
            FieldNotHonouredError: `n > 1` or `extra_messages` — this path builds one choice
                from one conversation (FR-25.3.5). The schema refuses both for HTTP callers;
                this guard is for direct callers (Feature 26's batch runner).
        """
        if _constraint_type(getattr(request, "response_format", None)) is not None:
            raise ResponseFormatUnsupportedError(
                "response_format with stream=true is not supported in this release (T-59).",
                details={"param": "response_format"},
            )
        if _request_n(request) > 1 or _request_extra_messages(request):
            field_name = "n" if _request_n(request) > 1 else "extra_messages"
            raise FieldNotHonouredError(
                f"'{field_name}' is not honoured on a streaming chat completion: the stream "
                "carries one choice for one conversation",
                details={"param": field_name},
            )
        self._refuse_max_time_off_llamacpp(request, "chat")
        # Before the engine is chosen: with the model gone, a GGUF request took the transformers path and failed
        # there with a plain RuntimeError, answered 500 (058 review).
        gone = self._requested_model_refusal(requested_model_name(request))
        if gone is not None:
            yield _stream_error_event(gone)
            yield "data: [DONE]\n\n"
            return
        if self._engine_is_llamacpp():
            # Same shape as the CBM delegation below: a second engine's
            # streaming generator yielding the same SSE strings.
            #
            # ⚠ CLOSED EXPLICITLY (2026-11-22, pre-existing): `async for` does not close the
            # iterator when this generator is closed at a `yield`, so the inner one, which holds
            # the model slot, stayed suspended until garbage collection, whose `aclose()` ran in
            # another context (`_SLOT_OWNER.reset` raised) and released the slot only then.
            inner = self._llamacpp_stream_chat_completion(request, client=client)
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await inner.aclose()
            return

        # Delegate to CBM if active and sampling params are compatible. Its stream looks for no stop string, so a
        # request with one takes the serial path (058; until then the field was dropped without a word).
        if not request.stop and self._use_cbm_for_request(**self._cbm_route_kwargs(request)):
            refusal = loaded_again(request, self)
            if refusal is not None:
                yield _stream_error_event(refusal)
                yield "data: [DONE]\n\n"
                return
            cbm = self._cbm_stream_chat_completion(request)
            try:
                async for chunk in cbm:
                    yield chunk
            finally:
                await cbm.aclose()  # as above
            return

        from transformers import TextIteratorStreamer

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())

        # Format messages to prompt (with the request's tools, and a forced call's opening).
        prompt, tool_plan = self._chat_prompt(request)
        # Function calling: content passes through until a call starts; the call is withheld and
        # sent as ONE `tool_calls` delta before the final chunk (`tool_calls.ToolCallStreamFilter`).
        _tool_filter = ToolCallStreamFilter(tool_plan) if tool_plan is not None else None
        _tool_calls: list = []
        # Routes tokens to reasoning_content until the think block closes.
        # Seeded from the PROMPT because granite-style templates open the tag
        # there, so the completion never contains an opening tag to detect.
        _splitter = StreamingReasoningSplitter(
            self._prompt_opened_think(prompt)
        )

        async with self._admit(
            raise_refusal=False, requested_model=requested_model_name(request)
        ) as refusal:
            refusal = refusal or loaded_again(request, self)
            if refusal is not None:
                # The model is being unloaded. The route refuses this before the
                # 200 (check_stream_admission); an unload that began since ends
                # the stream with the refusal and [DONE].
                yield _stream_error_event(refusal)
                yield "data: [DONE]\n\n"
                return
            # Inside the slot (032 FR-32.6.8, review 1.8): read before `_admit` it named whatever
            # was resident when the request QUEUED, not what serves the stream.
            model_name = self._response_model_name()
            # Per-request steering (same dispatcher as the non-streaming paths)
            _saved_steering = None
            try:
                _saved_steering = await self._dispatch_request_steering(
                    request, request_id=completion_id
                )
            except MiServerError as exc:
                # The 200 + headers are already committed (route-level
                # pre-checks catch the 404 case, but gate/index errors
                # and pre-check TOCTOUs land here) — emit an OpenAI-style
                # error event instead of aborting the stream (010 R3).
                logger.info(
                    "stream_steering_error_event",
                    code=exc.code,
                    profile=request.profile,
                    inline=request.steering is not None,
                )
                import json as _sse_json

                from miserver.api.routes.openai.errors import client_safe_message

                error_event = _sse_json.dumps({
                    "error": {
                        # A 5xx raised here (an SAE that failed to load) wraps internal text.
                        "message": client_safe_message(
                            exc, exc.status_code, event="v1_stream_server_fault"
                        ),
                        "type": "invalid_request_error",
                        "code": exc.code.lower(),
                    }
                })
                yield f"data: {error_event}\n\n"
                yield "data: [DONE]\n\n"
                return

            # Probe boundary (Feature 24) — serial streaming path
            _probe_ctx = self._probe_begin(
                completion_id, execution=ExecutionFacts("transformers", "serial")
            )
            _probe_verdicts = None
            #: 038 FR-38.9: why the stream ended early, if it did (a disconnect unless told).
            _probe_interrupt = "client_disconnected"
            #: Feature 36: the content deltas exactly as the client receives them, reasoning
            #: excluded. NOT `accumulated_text`: that is filled only when stop sequences are set,
            #: and it holds the raw token stream from before the splitter, think block included.
            _visible_reply: list[str] = []

            # Sensing boundary (Feature 11) — serial streaming path
            _sensing_sae = self._sensing_begin(completion_id)
            _circuit_sensing = self._circuit_sensing_begin(completion_id)
            _id_capture = None
            _activations = None

            # Setup runs BEFORE the try/finally below that restores the
            # per-request steering, so any exception in this window
            # (tokenization, the context-length check, thread start) must
            # restore-and-reraise here — otherwise the dial/profile override
            # leaks into the global steering state (review R1, top finding).
            try:
                # Tokenize
                inputs = encode_rendered_chat(
                    self._tokenizer, prompt, return_tensors="pt"
                ).to(self._get_input_device())
                prompt_tokens = inputs["input_ids"].shape[1]
                self._probe_note_prompt_length(_probe_ctx, prompt_tokens)
                self._probe_note_template_prefix(_probe_ctx, inputs["input_ids"])
                self._probe_note_special_positions(_probe_ctx, inputs["input_ids"])
                self._probe_note_last_user_span(
                    _probe_ctx, request.messages, inputs["input_ids"], request.chat_template_kwargs,
                    tool_plan=tool_plan,
                )
                self._sensing_mark_history(_sensing_sae, inputs["input_ids"])
                _activations = self._activations_begin(request, prompt_tokens)

                # Set up streamer
                streamer = TextIteratorStreamer(
                    self._tokenizer, skip_prompt=True, skip_special_tokens=True
                )

                # Build generation kwargs
                gen_config = GenerationConfig.from_request(request)
                prompt_tokens = inputs["input_ids"].shape[1]
                self._check_context_length(prompt_tokens, gen_config.max_new_tokens)
                generation_kwargs = self._build_generate_kwargs(gen_config, inputs)
                generation_kwargs["streamer"] = streamer

                # Early-stop signal: set when the consumer stops reading (stop
                # sequence matched or client disconnected) so generate() halts
                # promptly instead of running to max_new_tokens while holding the
                # GPU and the queue slot.
                stop_event = Event()
                stopping_criteria = _make_event_stopping_criteria(stop_event)
                if stopping_criteria is not None:
                    generation_kwargs["stopping_criteria"] = stopping_criteria

                # Token-id capture for event context (Feature 11): criteria
                # run every step; storing the reference is zero-copy and
                # survives early stops (client disconnect, stop sequence).
                #
                # ⚠ FOR PROBES AND CIRCUIT SENSING TOO, not only SAE sensing. Installed for
                # sensing alone, a streamed request with probes armed handed the recorder the
                # PROMPT ids, so every response-window verdict's top position fell past their end
                # and its event stored no context — found on a real chat 2026-10-03, where the
                # non-streamed title and tags requests had context and the person's own did not.
                #
                # ⚠ AND ALWAYS, FOR `usage` AND `finish_reason` (F-1, 038 window 2026-10-29). The
                # streamer hands over TEXT chunks (about a word each), not tokens: counting them
                # reported 58 / `stop` where the same request unstreamed was 64 / `length`. The
                # count is the generated ids, read from this capture — the non-streamed path's
                # own rule (`_stream_usage`). Storing a reference per step is zero-copy.
                if stopping_criteria is not None:
                    _id_capture = _make_id_capture_criteria()
                    if _id_capture is not None:
                        stopping_criteria.append(_id_capture)

                # Start generation thread with error capture
                thread_error: list[Exception] = []
                thread = Thread(
                    target=self._generate_in_thread,
                    args=(generation_kwargs, thread_error),
                    # A plain Thread does not copy the caller's context, so the capture's owner
                    # is handed over explicitly (Feature 27): without it the hook would see no
                    # owner and this request's activations would never be recorded.
                    kwargs={**_seed_kwargs(gen_config),
                            **({"capture_owner": _activations.owner}
                               if _activations is not None else {})},
                )
                thread.start()
            except BaseException as setup_error:
                self._activations_close(_activations)
                self._restore_request_profile(_saved_steering)
                # Close the sensing boundary too — a stale open boundary
                # would let later non-begin passes sense with garbage
                # offsets (011 R1).
                if _sensing_sae is not None:
                    _sensing_sae.sae.collect_sensing_hits()
                if not isinstance(setup_error, MiServerError):
                    raise
                # A refusal found here — a prompt past the context, which the
                # route's check_stream_admission refuses first unless the model
                # changed in between — arrives after the 200 is committed.
                # Raised, it cut the stream off with no error event and no
                # [DONE] (hardware acceptance, 2026-09-14, item 7).
                logger.info(
                    "stream_refused_before_generation",
                    code=setup_error.code,
                    completion_id=completion_id,
                )
                yield _stream_error_event(setup_error)
                yield "data: [DONE]\n\n"
                return

            try:
                # Send first chunk with role
                first_chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model_name,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(role="assistant"),
                            finish_reason=None,
                        )
                    ],
                )
                yield f"data: {first_chunk.model_dump_json(exclude_none=True)}\n\n"

                # Stream tokens with stop sequence checking
                token_count = 0
                accumulated_text = ""
                read_to = 0  # how much of it went on to the client's side
                stop_sequences = gen_config.stop_sequences
                stopped_by_sequence = False

                # TextIteratorStreamer.__next__ BLOCKS on a queue. Iterating
                # it directly inside an async generator pins the event loop for
                # the entire generation, so nothing already yielded can be
                # flushed to the socket and the client receives the whole
                # response in one burst at the end -- measured 2026-09-02:
                # 16 chunks all arriving at 6.12s, spread 0.00s, including the
                # role chunk that is yielded BEFORE generation starts. It also
                # starves every other request on the loop, health checks
                # included. Awaiting each token in a worker thread hands the
                # loop back between tokens.
                async for token in aiter_blocking(streamer):
                    if not token:
                        continue

                    # Count every token emitted, including a partial stop-sequence
                    # token.  Previously token_count += 1 appeared after the break
                    # and was unreachable on the stop-sequence path, making
                    # _determine_finish_reason compare a count one short of the
                    # actual generation length.
                    token_count += 1

                    if stop_sequences:
                        accumulated_text += token
                        truncated, found = self._apply_stop_sequences(
                            accumulated_text, stop_sequences
                        )
                        if found:
                            # Yield only the portion before the stop sequence
                            remaining = truncated[read_to:]
                            # ⚠ THROUGH THE SPLITTER, like every other token (Feature 36). This
                            # tail was yielded as `content` directly, so a stop sequence that
                            # landed inside an open `<think>` block streamed the reasoning as the
                            # answer (`test_stream_stop_tail_reasoning.py`).
                            _tr, _tc = (
                                _splitter.feed(remaining) if remaining else (None, None)
                            )
                            if _tool_filter is not None and _tc is not None:
                                _tc = _tool_filter.feed(_tc) or None
                            if _tc:
                                _visible_reply.append(_tc)
                            if _tr is not None or _tc is not None:
                                chunk = ChatCompletionChunk(
                                    id=completion_id,
                                    created=created,
                                    model=model_name,
                                    choices=[
                                        ChatCompletionChunkChoice(
                                            index=0,
                                            delta=ChatCompletionChunkDelta(
                                                content=_tc, reasoning_content=_tr
                                            ),
                                            finish_reason=None,
                                        )
                                    ],
                                )
                                yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                            stopped_by_sequence = True
                            note_stop(request, accumulated_text, stop_sequences)
                            # Signal the generate() thread to stop instead of
                            # running to max_new_tokens after we stop reading.
                            stop_event.set()
                            break
                        # The start of a stop string is kept back until the next tokens decide (058: a stream
                        # sent the "EN" of "END", which the whole answer never had).
                        safe = len(accumulated_text) - held_for_stop(accumulated_text, stop_sequences)
                        token, read_to = accumulated_text[read_to:safe], max(read_to, safe)
                        if not token:
                            continue

                    _r, _c = _splitter.feed(token)
                    if _tool_filter is not None and _c is not None:
                        # Withheld: a tool call may have started.
                        _c = _tool_filter.feed(_c) or None
                    if _r is None and _c is None:
                        # Held back: a closing tag may be splitting across
                        # tokens. Emitting now would leak `</th` to the client.
                        continue
                    if _c:
                        _visible_reply.append(_c)
                    chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=model_name,
                        choices=[
                            ChatCompletionChunkChoice(
                                index=0,
                                delta=ChatCompletionChunkDelta(
                                    content=_c, reasoning_content=_r
                                ),
                                finish_reason=None,
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

                # Check for thread errors before notifying monitoring — if the
                # thread crashed, its captured activations may be incomplete.
                if thread_error:
                    import json as _json
                    failure = thread_error[0]
                    # ⚠ 038 FR-38.9 (review R1): this branch RETURNS, so neither `except` runs and
                    # the default `client_disconnected` used to be recorded for a generation that
                    # raised while the client was still reading.
                    _probe_interrupt = "generation_error"
                    error_msg = str(failure)
                    logger.error(
                        "generation_failed_during_stream",
                        error=error_msg,
                        completion_id=completion_id,
                    )
                    # Signal the client with an SSE error event followed by [DONE].
                    # The HTTP status is already 200 at this point; this is the
                    # standard approach for signalling mid-stream errors over SSE.
                    if isinstance(failure, GenerationOutOfMemoryError):
                        # The same envelope the non-streaming route answers with.
                        error_body = {
                            "message": failure.message,
                            "type": failure.openai_error_type,
                            "code": failure.code.lower(),
                        }
                    elif isinstance(failure, BarrierSteerFailedError):
                        # 056 FR-056.27 (fail mode `refuse`): the stream ends with the code the
                        # non-streaming route answers 503 with; nothing more is generated.
                        error_body = {
                            "message": failure.message,
                            "type": "server_error",
                            "code": failure.code.lower(),
                        }
                    else:
                        error_body = {
                            "message": "Generation failed during streaming. "
                                       "See server logs for details.",
                            "type": "server_error",
                            "code": "generation_error",
                        }
                    error_event = _json.dumps({"error": error_body})
                    yield f"data: {error_event}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                # Notify monitoring after successful generation
                self._notify_monitoring(request_id=completion_id)

                # Determine finish reason — from the generated TOKEN IDS, as the non-streamed
                # path does (F-1). `token_count` above counts text chunks and is only the
                # fallback for a transformers without the stopping-criteria API.
                if stopped_by_sequence:
                    # The consumer stopped reading; let generate() see the stop before counting.
                    thread.join(timeout=5.0)
                token_count, _last_token_id = self._stream_usage(
                    _id_capture, prompt_tokens, token_count
                )
                if stopped_by_sequence:
                    finish_reason = "stop"
                else:
                    finish_reason = self._determine_finish_reason(
                        token_count, gen_config.max_new_tokens, last_token_id=_last_token_id
                    )

                # Send final chunk with finish_reason and token usage.
                # Intermediate chunks omit `usage` (exclude_none=True strips it).
                # Emit anything still withheld by the split-tag guard.
                _kept = "" if stopped_by_sequence else accumulated_text[read_to:]
                _kr, _kc = _splitter.feed(_kept) if _kept else (None, None)
                _fr, _fc = _splitter.flush()
                _fr, _fc = ((_kr or "") + (_fr or "")) or None, ((_kc or "") + (_fc or "")) or None
                if _tool_filter is not None:
                    _fc = (_tool_filter.feed(_fc) if _fc else "") or None
                    # The withheld text: parsed calls, or — when it does not parse — content.
                    _tail, _tool_calls = _tool_filter.finish()
                    if _tail:
                        _fc = (_fc or "") + _tail
                if _fc:
                    _visible_reply.append(_fc)
                if _fr is not None or _fc is not None:
                    yield (
                        "data: "
                        + ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=model_name,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0,
                                    delta=ChatCompletionChunkDelta(
                                        content=_fc, reasoning_content=_fr
                                    ),
                                    finish_reason=None,
                                )
                            ],
                        ).model_dump_json(exclude_none=True)
                        + "\n\n"
                    )
                if _tool_calls:
                    # The standard delta shape: each call with its index, id, type and function
                    # (`arguments` whole — a client concatenating fragments reads the same).
                    finish_reason = "tool_calls"
                    yield (
                        "data: "
                        + ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=model_name,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0,
                                    delta=ChatCompletionChunkDelta(
                                        tool_calls=stream_deltas(_tool_calls)
                                    ),
                                    finish_reason=None,
                                )
                            ],
                        ).model_dump_json(exclude_none=True)
                        + "\n\n"
                    )

                final_chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model_name,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(),
                            finish_reason=finish_reason,
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=token_count,
                    ),
                )
                # ⚠ FINISH BEFORE THE FINAL CHUNK, NOT IN THE `finally`.
                # By the time a `finally` runs here the stream is already closed and there is
                # nothing left to attach a verdict to. FTDD §8 names this precise hazard.
                await self._rules_finish(_probe_ctx, request, reply_text="".join(_visible_reply))
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id)  # G-E
                _probe_verdicts = self._probe_finish(
                    _probe_ctx, _id_capture.latest_ids if _id_capture is not None else None)
                # Feature 28: the same hazard for the steering report — captured HERE, beside
                # `_probe_finish`, while the request's steering is still applied. The restore in
                # the `finally` below runs after the stream has closed, too late to report.
                from miserver.services.steering_report import SteeringSnapshot

                _steering_snapshot = SteeringSnapshot.capture()

                yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
                async for _probe_extra in self._probe_stream_chunk(
                    _probe_verdicts, completion_id, created, model_name,
                    results=getattr(_probe_ctx, "results", None),
                ):
                    yield _probe_extra
                # T-76: the activations, in ONE `choices: []` chunk AFTER the probe chunk and
                # before [DONE]. Read from the captured ids, which include generated tokens.
                if _activations is not None:
                    _act_ids = (_id_capture.latest_ids
                                if _id_capture is not None and _id_capture.latest_ids is not None
                                else inputs["input_ids"])
                    _extension = self._activations_finish(_activations, _act_ids)
                    if _extension is not None:
                        import json as _act_json

                        yield "data: " + _act_json.dumps({
                            "id": completion_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_name, "choices": [],
                            "millm": _extension.model_dump(),
                        }) + "\n\n"
                # FR-28.3.9: the steering chunk, last before [DONE], ALWAYS — even for `none`.
                # Described inside the slot: the stream cannot hand the report to the route.
                _steering_report = await self._describe_steering(
                    _steering_snapshot, request_id=completion_id
                )
                yield self._steering_stream_chunk(
                    _steering_report, completion_id, created, model_name
                )
                yield "data: [DONE]\n\n"

            except asyncio.CancelledError:
                _probe_interrupt = "cancelled"
                raise
            except Exception as e:
                _probe_interrupt = "generation_error"
                logger.exception("streaming_error", error=str(e))
                # Try to send error in SSE format
                import json

                try:
                    error_event = json.dumps(
                        {
                            "error": {
                                "message": "An internal server error occurred during streaming",
                                "type": "server_error",
                                "code": "streaming_error",
                            }
                        }
                    )
                    yield f"data: {error_event}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception:
                    pass
            finally:
                # Always signal the generate() thread to stop — whether we
                # exited on a stop sequence, EOS, an exception, or a client
                # disconnect.  Without this an early exit would leave generate()
                # running to max_new_tokens, holding the GPU and the queue slot
                # (and delaying the steering restore below into the next
                # request's window).
                stop_event.set()
                thread.join(timeout=5.0)
                self._activations_close(_activations)
                if thread.is_alive():
                    # The generation thread did not finish within 5 seconds.  This
                    # typically means model.generate() is stuck (CUDA deadlock, OOM
                    # pending, or infinite loop in a stopping criterion).  Python
                    # cannot forcibly terminate threads, so the stuck thread will
                    # continue occupying GPU memory.  Signal the streamer to
                    # unblock any waiting iterators, log an error, and let the
                    # request queue release so subsequent requests can proceed —
                    # they may OOM, but at least the server remains responsive.
                    # If this happens repeatedly, restarting the server is required.
                    try:
                        streamer.on_finalize(None, None)  # unblock iterator
                    except Exception:
                        pass
                    logger.error(
                        "generation_thread_hung_after_5s",
                        completion_id=completion_id,
                        hint="GPU may be stuck. Restart the server if this recurs.",
                    )
                    # A hung generate thread can wake up later and keep
                    # calling _sense into the NEXT request's freshly-begun
                    # buffer (011 R1). Disarm: better to lose sensing until
                    # the cluster is re-activated than to mis-attribute.
                    if _sensing_sae is not None:
                        try:
                            import miserver.api.dependencies as _deps

                            _deps.get_sensing_service().disarm(_sensing_sae.sae)
                        except Exception:
                            logger.warning("sensing_disarm_after_hang_failed")
                    # F15: same hazard, LARGER blast radius. The edge ring is
                    # SHARED across the circuit's layers, so a woken hung
                    # thread writes stale absolute positions into the next
                    # request's ring and corrupts EVERY layer's coordinates,
                    # not one self-contained buffer.
                    if _circuit_sensing:
                        try:
                            import miserver.api.dependencies as _deps

                            _cs = _deps._circuit_sensing_service
                            if _cs is not None:
                                _cs.disarm(_circuit_sensing)
                                _cs.close_request()
                        except Exception:
                            logger.warning("circuit_sensing_disarm_after_hang_failed")
                    # F24: identical hazard for probes. A woken hung thread's forward pass would
                    # call the probe hook into the NEXT request's context, scoring one
                    # conversation's activations and reporting the verdict against another's id.
                    # Disarming with a recorded reason is better than a verdict about the wrong
                    # request — and the reason is what stops it reading as "nothing detected".
                    try:
                        from miserver.services.probe_runtime import ProbeRuntimeState

                        _pstate = ProbeRuntimeState()
                        # 047 FR-047.13: the same hazard for an armed J-Lens watchlist — a woken
                        # thread's pass would feed the NEXT request's watch context. Disarmed
                        # here, beside the probes (its rows are marked with the lifecycle, P6).
                        from miserver.services.jlens_watch_runtime import JLensWatchState

                        _hung_watch = JLensWatchState().armed()
                        JLensWatchState().disarm_all("generation_thread_hung")
                        if _hung_watch:
                            # 047 FR-047.26: release the lens layers they held and mark their rows.
                            from miserver.db.base import async_session_factory as _wsf
                            from miserver.services import jlens_mount as _jm
                            from miserver.services import jlens_watch_arming as _jwa

                            for _w in _hung_watch:
                                _jm.release_layers(_w.lens_id, _jm.Owner("watch", _w.watchlist_id))
                            await _jwa.mark_armed_rows_disarmed(
                                _wsf, _jwa.HANG_REASON, [w.watchlist_id for w in _hung_watch])
                        if _pstate.has_armed():
                            _pstate.disarm_all("generation_thread_hung")
                            # ⚠ This read a `dependencies._probe_arming_service` global that was
                            # never defined, so the rows were never marked (found 2026-10-04).
                            from miserver.db.base import async_session_factory
                            from miserver.services.probe_arming import (
                                HANG_REASON,
                                mark_armed_rows_disarmed,
                            )

                            await mark_armed_rows_disarmed(
                                async_session_factory, HANG_REASON, event="probes_disarmed_by_hang"
                            )
                        _pstate.end_request()
                    except Exception:
                        logger.warning("probe_disarm_after_hang_failed")
                        _circuit_sensing = None
                    # F27 (FTID §12): the same hazard for a per-request activation capture. A
                    # woken hung thread's forward pass would feed this request's capture — or,
                    # once the next request opens one, THAT request's — so every attached SAE's
                    # capture is closed here, beside the probe disarm.
                    self._close_request_captures("generation_thread_hung")
                    _probe_interrupt = "generation_thread_hung"
                # Restore steering to its pre-request state (Fix #1: steering race)
                self._restore_request_profile(_saved_steering)
                # Flush sensing hits: captured ids when any step ran, else
                # the prompt ids (prefill-only events still get context)
                _full_ids = (_id_capture.latest_ids
                             if _id_capture is not None
                             and _id_capture.latest_ids is not None
                             else inputs["input_ids"])
                await self._notify_sensing(_sensing_sae, _full_ids)
                await self._notify_circuit_sensing(_circuit_sensing, _full_ids)
                # Persist only — `_probe_finish` already ran before the terminal chunk. If the
                # stream ended before reaching it, `_probe_verdicts` is None: the results are
                # INTERRUPTED (038 FR-38.9), and `_probe_record` computes them so the event exists.
                self._probe_mark_interrupted(_probe_ctx, _probe_verdicts, _probe_interrupt)
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=_full_ids,
                    reply_text="".join(_visible_reply),
                )

    # =========================================================================
    # Text Completions
    # =========================================================================

    # ⚠ 038 FR-38.15: THE inference span of every request through this entry point (the paths
    # guard asserts each discovered entry point carries it, by AST). Off, a direct call.
    @_telemetry.traced_entry("text_completion")
    async def create_text_completion(
        self, request: TextCompletionRequest, *, client: Optional[ClientWatch] = None
    ) -> TextCompletionResponse:
        """
        Create non-streaming text completion.

        Args:
            request: The text completion request
            client: The HTTP client to watch (2026-11-22), as in `create_chat_completion`.

        Returns:
            TextCompletionResponse with generated text
        """
        # SCORING MODE FIRST: neither llama.cpp nor the continuous-batching manager below can
        # return a per-token distribution, and routing a scoring request to either would generate
        # text with no logprobs — the request's whole point silently dropped.
        self._refuse_max_time_off_llamacpp(request, "completions")
        if request.wants_scores():
            return await self._score_text_completion(request)

        # llama.cpp first, for the same reason as the chat path: everything
        # below reaches through `self._tokenizer`, which is None on this engine.
        # Unguarded, the first line of the loop is
        # `None(prompt_text, return_tensors="pt")` -> "'NoneType' object is not
        # callable" as a 500, deep inside generation instead of at the boundary.
        if self._engine_is_llamacpp():
            return await self._llamacpp_text_completion(request, client=client)

        # Delegate to CBM if active and sampling params are compatible
        if self._use_cbm_for_request(**self._cbm_route_kwargs(request)):
            return await self._cbm_text_completion(request)

        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())

        # Handle prompt as string or list
        prompts = (
            request.prompt
            if isinstance(request.prompt, list)
            else [request.prompt]
        )

        choices: list[TextCompletionChoice] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # 2026-11-22: a disconnect stops generate() (the stop event the streaming path uses).
        stop = GenerationStop()
        _steering_snapshot = None
        async with watch_client(stop, client), \
                self._admit(requested_model=requested_model_name(request)):
            gen_config = GenerationConfig.from_request(request)

            # Feature 28 (FR-28.4.2): a text completion applies `profile`, the dial or an inline
            # set like chat does — ONCE, around every prompt of a multi-prompt request, so one
            # request has one steering state and one header. Before this it never applied any.
            _saved_steering = await self._dispatch_request_steering(
                request, request_id=completion_id
            )

            # Sensing boundary (011 R1: this endpoint was silently unsensed
            # while status said armed). Single-prompt only — multiple
            # prompts would concatenate position accounting, like n>1.
            _sensing_ctx = (self._sensing_begin(completion_id)
                            if len(prompts) == 1 else None)
            _circuit_sensing = (self._circuit_sensing_begin(completion_id)
                                if len(prompts) == 1 else None)
            _probe_ctx = self._probe_begin(
                completion_id,
                execution=ExecutionFacts(
                    "transformers", "batched" if len(prompts) > 1 else "serial"
                ),
            )
            _probe_verdicts = None
            if _probe_ctx is not None and len(prompts) > 1:
                _probe_ctx.mark_not_scored("batched_request")
            _sensing_full_ids = None
            _activations = None
            _extension = None

            try:
                for i, prompt_text in enumerate(prompts):
                    # Tokenize input
                    # Raw text, not a template render: the request's own `add_special_tokens`
                    # (default True), as completion scoring already honoured it.
                    inputs = encode_prompt(
                        self._tokenizer, prompt_text, rendered_chat=False,
                        add_special_tokens=request.add_special_tokens, return_tensors="pt",
                    ).to(self._get_input_device())
                    prompt_tokens = inputs.input_ids.shape[1]
                    self._probe_note_prompt_length(_probe_ctx, prompt_tokens)
                    self._probe_note_template_prefix(_probe_ctx, inputs.input_ids)
                    self._probe_note_special_positions(_probe_ctx, inputs.input_ids)
                    if _probe_ctx is not None:
                        # A raw-text completion has no roles, so no user turn to read.
                        _probe_ctx.set_last_user_span(None, "text_completion_has_no_user_turn")
                    self._sensing_mark_history(_sensing_ctx, inputs.input_ids)
                    self._check_context_length(prompt_tokens, gen_config.max_new_tokens)
                    # Feature 27: one prompt only (the route refuses several, T-76).
                    if i == 0:
                        _activations = self._activations_begin(request, prompt_tokens)

                    # Generate - offload to thread to avoid blocking the event loop
                    generate_kwargs = self._build_generate_kwargs(
                        gen_config, inputs
                    )
                    self._carry_abandonment(generate_kwargs, stop, client)
                    # Seeded per prompt (FTID I7): each prompt is its own generate(), so prompt
                    # i's output does not depend on prompt i-1's length.
                    outputs = await asyncio.to_thread(
                        self._generate_sync, generate_kwargs, **_seed_kwargs(gen_config)
                    )
                    _sensing_full_ids = outputs[0]
                    if stop.abandoned:
                        stop.tokens += len(self._slice_generated(outputs[0], prompt_tokens))
                        raise self._abandoned(stop, endpoint="completions", engine="transformers",
                                              request_id=completion_id)

                    # Notify monitoring after generation
                    self._notify_monitoring(request_id=completion_id)

                    # Decode output
                    generated_ids = self._slice_generated(outputs[0], prompt_tokens)
                    completion_text = self._tokenizer.decode(
                        generated_ids, skip_special_tokens=True
                    )
                    completion_tokens = len(generated_ids)

                    # Apply stop sequences
                    completion_text, stopped_by_sequence = (
                        self._apply_stop_sequences(
                            completion_text, gen_config.stop_sequences
                        )
                    )

                    # Determine finish reason with EOS logging
                    if stopped_by_sequence:
                        logger.debug("finish_reason_stop_sequence")
                        finish_reason = "stop"
                    else:
                        last_token_id = (
                            int(generated_ids[-1]) if len(generated_ids) > 0 else None
                        )
                        finish_reason = self._determine_finish_reason(
                            completion_tokens,
                            gen_config.max_new_tokens,
                            last_token_id=last_token_id,
                        )

                    choices.append(
                        TextCompletionChoice(
                            index=i,
                            text=completion_text,
                            finish_reason=finish_reason,
                        )
                    )

                    total_prompt_tokens += prompt_tokens
                    total_completion_tokens += completion_tokens

                if gen_config.seed is not None:
                    note_request_outcome(seed_scope=self._seed_scope(SEED_SCOPE_REQUEST))
                await self._rules_finish(_probe_ctx, request, reply_text=_first_reply(choices))
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx, _sensing_full_ids)
                _extension = self._activations_finish(_activations, _sensing_full_ids)
            finally:
                self._activations_close(_activations)
                _steering_snapshot = self._finish_request_steering(_saved_steering)
                await self._notify_sensing(_sensing_ctx, _sensing_full_ids)
                await self._notify_circuit_sensing(_circuit_sensing, _sensing_full_ids)
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=_sensing_full_ids,
                    reply_text=_first_reply(choices), n_choices=len(choices) or 1,
                )

        await self._describe_steering(_steering_snapshot, request_id=completion_id)

        model_name = self._response_model_name()

        return TextCompletionResponse(
            id=completion_id,
            created=created,
            model=model_name,
            choices=choices,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
            millm=_extension,
        )

    # =========================================================================
    # Embeddings
    # =========================================================================

    #: At most this many over-limit inputs are named in one refusal; the rest are counted.
    EMBEDDING_MAX_LISTED = 16

    # =========================================================================
    # CBM Generation Methods (Continuous Batching)
    # =========================================================================

    # =========================================================================
    # Private Methods
    # =========================================================================

    def _generate_sync(self, generation_kwargs: dict, seed: Optional[int] = None) -> Any:
        """
        Run model.generate() synchronously (for use with asyncio.to_thread).

        This keeps the blocking GPU computation off the async event loop,
        allowing FastAPI to continue serving health checks, WebSocket
        connections, and other requests during inference.

        A CUDA out-of-memory error is raised as GenerationOutOfMemoryError, after
        the failed pass's memory is released (review round 6, 2026-09-14). It
        reached clients as a bare 500, and the cache stayed held by the traceback
        until the error handler had finished with it.
        """
        try:
            # The seed is applied HERE, in the worker thread, inside the request's admission slot
            # (FR-25.13.2): no other request's sampling can consume the seeded stream.
            _next_generation()
            with seeded_rng(seed), torch.no_grad():
                return self._model.generate(**generation_kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            refusal = _generation_oom_error(exc, generation_kwargs)
        # Outside the except block: the traceback holding the failed pass's
        # tensors is gone before the cache is emptied.
        _release_generation_memory()
        logger.error("generation_out_of_memory", **refusal.details)
        raise refusal

    def _generate_in_thread(
        self,
        generation_kwargs: dict,
        errors: Optional[list] = None,
        seed: Optional[int] = None,
        capture_owner: Optional[str] = None,
    ) -> None:
        """
        Run generation in thread for streaming.

        Must be called in separate thread because generate() is blocking.
        Errors are captured in the errors list so the caller can check them.

        On ANY failure the streamer is ended, after the error is recorded.
        generate() ends the streamer only when it finishes (transformers 5.15.1
        generation/utils.py:2944, not in a finally), and TextIteratorStreamer
        waits with no timeout: a generation that raised left the consumer
        blocked forever — no error event, no [DONE], the request queue slot held
        until the client gave up, and one executor thread stranded for good.
        Review round 6, 2026-09-14. A CUDA out-of-memory error is recorded as
        GenerationOutOfMemoryError, after its memory is released.
        """
        failure: Optional[Exception] = None
        if capture_owner is not None:
            # This plain Thread starts with an empty context; the request's capture owner is set
            # here so the SAE hook may feed that request's activations (Feature 27).
            from miserver.ml.sae_wrapper import CAPTURE_OWNER

            CAPTURE_OWNER.set(capture_owner)
        try:
            _next_generation()
            with seeded_rng(seed), torch.no_grad():
                self._model.generate(**generation_kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            failure = _generation_oom_error(exc, generation_kwargs)
        except Exception as e:
            logger.error("generation_thread_error", error=str(e))
            failure = e
        if failure is None:
            return
        if isinstance(failure, GenerationOutOfMemoryError):
            _release_generation_memory()
            logger.error("generation_out_of_memory", **failure.details)
        if errors is not None:
            errors.append(failure)
        streamer = generation_kwargs.get("streamer")
        if streamer is not None:
            try:
                streamer.end()
            except Exception as e:  # noqa: BLE001 - the error is already recorded
                logger.warning("streamer_end_after_failure_failed", error=str(e))


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "BatchingMixin",
    "CbmMixin",
    "ChatFormatMixin",
    "EmbeddingsMixin",
    "InferenceService",
    "LlamaCppMixin",
    "LoadedModelInfo",
    "ORIGIN_ADAPTER",
    "PackedScore",
    "ProbeSensingMixin",
    "SCORING_EXECUTION",
    "SEED_SCOPE_BATCH_SHAPE",
    "SEED_SCOPE_BEST_EFFORT",
    "SEED_SCOPE_REQUEST",
    "ScoreSpec",
    "ScoringMixin",
    "SensingMixin",
    "SensingRequestContext",
    "ServedModel",
    "SteeringMixin",
    "circuit_apply_failed",
    "current_served_model",
    "current_served_name",
    "get_probe_verdicts",
    "get_request_outcome",
    "get_request_steering",
    "get_steering_report",
    "logger",
    "note_circuit_apply_failed",
    "note_request_outcome",
    "note_request_steering",
    "requested_model_name",
    "requested_model_not_found",
    "reset_probe_verdicts",
    "reset_request_outcome",
    "reset_steering_memo",
    "seeded_rng",
    "served_model_header_value",
    "set_probe_verdicts",
    "set_steering_report",
    "snapshot_served_model",
    "structured_field_string",
]
