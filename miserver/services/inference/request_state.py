"""Request-scoped state (each context variable is defined once, here) and served-model identity (moved from inference_service.py, A29; inference_service re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import asyncio
import contextlib
import contextvars
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Iterator,
    Optional,
)
from miserver.core.errors import (
    ModelNotFoundError,
)
from miserver.services.probe_runtime import ExecutionFacts


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


#: Per-request memo for "which circuit is actually steering". A ContextVar
#: because the InferenceService is a process singleton (see _steering_circuit).
#: Reset at the top of each chat request by reset_steering_memo().
_MEMO_UNSET: Any = object()


_STEERING_CIRCUIT_MEMO: "contextvars.ContextVar[Any]" = contextvars.ContextVar(
    "miserver_steering_circuit_memo", default=_MEMO_UNSET
)


#: Set when a per-request circuit dial FAILED to apply, so the rung echo can be
#: retracted. F18 R3-01: the header is computed at request entry and the apply
#: happens later inside generation, so an apply failure left the response
#: advertising `X-miLLM-Circuit-Rung: 2; language="causally validated (edge)"`
#: for an intervention that provably did not run. `_steering_circuit`'s own
#: docstring names that hazard — the R1 fix closed it for the LOOKUP path and
#: left the apply-failure path open. Same ContextVar discipline as the memo:
#: the service is a process singleton, so per-request state cannot live on it.
_CIRCUIT_APPLY_FAILED: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "miserver_circuit_apply_failed", default=False
)


#: This request's probe verdicts, published by `_probe_finish` and read by the chat route when it
#: writes `X-miLLM-Probe-Verdicts` (non-streaming) or the terminal chunk (streaming).
#:
#: ⚠ Same ContextVar discipline as the memos above, for the same reason: the InferenceService is a
#: process singleton, so per-request state cannot live on it. And the same explicit reset — an ASGI
#: server may reuse a context across requests, so a stale list would attach one request's verdicts
#: to another's response. That is not a cosmetic leak: it would report a concept as detected in a
#: conversation that never contained it.
_PROBE_VERDICTS: "contextvars.ContextVar[list]" = contextvars.ContextVar(
    "millm_probe_verdicts", default=[]
)


#: Feature 28: what THIS request applied (`RequestSteeringRecord`), set by the dispatcher inside
#: the slot. LABELLING ONLY — the report's truth is the snapshot of what the hooks read.
_REQUEST_STEERING: "contextvars.ContextVar[Any]" = contextvars.ContextVar(
    "miserver_request_steering", default=None
)


#: Feature 28: this request's `SteeringReport`, published after generation and read by the routes
#: (`X-miLLM-Steering`) and the Batch API, the pattern `get_probe_verdicts()` uses. Same explicit
#: reset as the verdicts: a stale report would describe another request's steering.
_STEERING_REPORT: "contextvars.ContextVar[Any]" = contextvars.ContextVar(
    "miserver_steering_report", default=None
)


def note_request_steering(record: Any) -> None:
    _REQUEST_STEERING.set(record)


def get_request_steering() -> Any:
    return _REQUEST_STEERING.get()


def set_steering_report(report: Any) -> None:
    _STEERING_REPORT.set(report)


def get_steering_report() -> Any:
    """This request's steering report, or None when no generation path published one."""
    return _STEERING_REPORT.get()


def _verdict_payload(verdict: Any) -> dict:
    """One verdict, as it travels on the wire.

    `not_scored` entries carry their reason and nothing else numeric — reporting a score of 0 for
    a request nobody scored would be a measurement that was never taken.
    """
    # ⚠ `probe_id` and `window` are both here now. This emitted neither, so three verdicts from
    # one probe reached a streaming consumer as three entries distinguishable only by their
    # numbers — and `provisional` is the difference between a calibrated alert and one fired
    # against a bar that was never cut for that window.
    if not verdict.scored:
        return {
            "name": verdict.name,
            "probe_id": verdict.probe_id,
            "window": verdict.window,
            "provisional": bool(verdict.provisional),
            "scored": False,
            "reason": verdict.not_scored_reason,
            "rung": verdict.rung,
            "rung_language": verdict.rung_language,
            "served_model": _verdict_served_model(verdict),
        }
    return {
        "name": verdict.name,
        "probe_id": verdict.probe_id,
        "window": verdict.window,
        "provisional": bool(verdict.provisional),
        "scored": True,
        "score": verdict.score,
        "threshold": verdict.threshold,
        "verdict": verdict.fires,
        "rung": verdict.rung,
        "rung_language": verdict.rung_language,
        "served_model": _verdict_served_model(verdict),
    }


def _probe_record_done(task: "asyncio.Task") -> None:
    """Done-callback of a tracked probe record (038 D38.33): forget it, and say if it failed.

    The CLASS NAME only: an exception from a failed INSERT can quote the row's values.
    """
    from miserver.services.inference_service import InferenceService as _Service

    _Service._probe_record_tasks.discard(task)
    if task.cancelled():
        _svc.logger.warning("probe_record_task_failed", error="CancelledError")
        return
    exc = task.exception()
    if exc is not None:
        _svc.logger.warning("probe_record_task_failed", error=type(exc).__name__)


def _verdict_served_model(verdict: Any) -> Optional[str]:
    """The model whose residual the verdict read (033 D-14, addendum D-36), only as text; None =
    not recorded. On both shapes of `_verdict_payload`: an unscored verdict was still about a
    model, and an adapter applied is part of why a reader should discount it."""
    value = getattr(verdict, "served_model", None)
    return value if isinstance(value, str) and value else None


def _jlens_needs_position_scope() -> bool:
    """Whether a live J-Lens profile is scoped `prompt` or `generated` (048 FTDD §6.5): such a request decodes
    without a speculative draft."""
    from miserver.services.jlens_runtime import JLensRuntime

    return any(p.positions != "all" for p in JLensRuntime().installed() if not p.inert)


def _request_n(request: Any) -> int:
    """`n` as an int; anything that is not an int (absent, a stand-in) reads as 1."""
    n = getattr(request, "n", 1)
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 1


def _request_seed(request: Any) -> Optional[int]:
    """The request's seed, or None when none was sent (T-60: miServer never chooses one)."""
    seed = getattr(request, "seed", None)
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else None


def _request_has_tools(request: Any) -> bool:
    """Whether a request renders tools (function calling): `tools` sent, `tool_choice` not none."""
    tools = getattr(request, "tools", None)
    # A list, never mere truthiness: a request double's MagicMock attribute is not a tool list.
    return isinstance(tools, list) and bool(tools) and getattr(request, "tool_choice", None) != "none"


def _request_extra_messages(request: Any) -> list[Any]:
    extra = getattr(request, "extra_messages", None)
    return extra if isinstance(extra, list) else []


def _constraint_type(response_format: Any) -> Optional[str]:
    """`json_object` / `json_schema` when a request asks for a constraint; None for none or text."""
    if response_format is None:
        return None
    kind = (
        response_format.get("type") if isinstance(response_format, dict)
        else getattr(response_format, "type", None)
    )
    return kind if kind in ("json_object", "json_schema") else None


#: How `/v1` scoring requests run (FR-25.9: one unpacked transformers forward per input, in order).
SCORING_EXECUTION = ExecutionFacts("transformers", "serial")


#: The asyncio TASK holding the request-queue slot, set by `_admit` while the slot is held
#: (Feature 26, FTDD §7 constraint 1). `_admit` re-enters ONLY when this is the current task.
_SLOT_OWNER: "contextvars.ContextVar[Optional[asyncio.Task]]" = contextvars.ContextVar(
    "miserver_slot_owner", default=None
)


#: Feature 25: what this request's generation actually did, for the route's headers — the seed
#: scope that was promised (X-miLLM-Seed) and the constraint that was applied
#: (X-miLLM-Constrained). Request-scoped like the probe verdicts above; reset with them.
#: 048 FR-048.14: this request's id as `_probe_begin` received it, for the intervention results of a request with
#: nothing armed (no probe context carries the id then).
_PROBE_REQUEST_ID: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("probe_request_id", default=None)


_REQUEST_OUTCOME: "contextvars.ContextVar[Optional[dict[str, Any]]]" = contextvars.ContextVar(
    "miserver_request_outcome", default=None
)


def reset_request_outcome() -> None:
    _REQUEST_OUTCOME.set({})


def note_request_outcome(**values: Any) -> None:
    """Record part of this request's outcome — always a new dict, never mutated in place."""
    _REQUEST_OUTCOME.set({**(_REQUEST_OUTCOME.get() or {}), **values})


def get_request_outcome() -> dict[str, Any]:
    return dict(_REQUEST_OUTCOME.get() or {})


@dataclass(frozen=True)
class ServedModel:
    """What a response says served it (032 FR-32.6.6/7): the name, the identity's origin, and the
    commits applied since that identity was set (None = not recorded, never 0)."""

    name: str
    origin: str = "model"
    commits: Optional[int] = None


#: The served model, captured by `_admit` INSIDE the slot (032 FR-32.6.6). Every response builder
#: reads this capture, never the loader's name: a weights load, a save or an adapter flip that lands
#: between the end of generation and the response would otherwise relabel an answer the old
#: weights produced. NOT reset on the slot's exit, on purpose: a non-streaming builder runs after
#: the `async with`, and every `_admit` sets it afresh, so it can never carry a previous request's
#: value into one that held a slot.
_SERVED_MODEL: "contextvars.ContextVar[Optional[ServedModel]]" = contextvars.ContextVar(
    "miserver_served_model", default=None
)


def current_served_model() -> Optional[ServedModel]:
    """The served model captured for this request inside its admission slot; None if none was."""
    return _SERVED_MODEL.get()


def current_served_name() -> Optional[str]:
    """The served name captured for this request inside its admission slot; None if none was."""
    served = _SERVED_MODEL.get()
    return served.name if served is not None else None


def structured_field_string(value: str) -> str:
    """`value` as an RFC 8941 sf-string: quoted, `\\` and `"` escaped, every character outside
    printable ASCII (0x20-0x7E) replaced by `?` (032 review 5.9).

    A served name can come from a foreign manifest (`base_model`, an adapter `name`), so it is
    untrusted text going into a response header: unescaped, a `"` ends the string early and a
    CR/LF would split the header.
    """
    out = []
    for char in value:
        if char in ('\\', '"'):
            out.append("\\" + char)
        elif " " <= char <= "~":
            out.append(char)
        else:
            out.append("?")
    return '"' + "".join(out) + '"'


def served_model_header_value(served: ServedModel) -> str:
    """`X-miLLM-Model` (032 FR-32.6.7): `"<name>";origin=<origin>[;commits=<n>]`.

    `commits` is omitted when it was not recorded: a missing parameter says "unknown", where a 0
    would claim a count nobody took.
    """
    value = f"{structured_field_string(served.name)};origin={served.origin}"
    if served.commits is not None:
        value += f";commits={int(served.commits)}"
    return value


def _commits_since(identity: Any) -> Optional[int]:
    """Commits applied since `identity` was set, from the weight barrier when one exists.

    The barrier (Feature 31, `miserver.services.weight_barrier`) counts steps since the parameter set
    was last replaced; an identity records the count at the moment it was set. Without a barrier,
    or when it cannot answer, the count is None (not recorded), never 0.
    """
    try:
        from miserver.services import weight_barrier  # Feature 31 (W0a); may be absent

        steps = getattr(weight_barrier.get_weight_barrier().snapshot(), "steps_since_load", None)
    except Exception:  # noqa: BLE001 - provenance must never fail a request
        return None
    if not isinstance(steps, int) or isinstance(steps, bool):
        return None
    at_identity = getattr(identity, "commits_at_identity", 0) if identity is not None else 0
    if not isinstance(at_identity, int):
        at_identity = 0
    if steps < at_identity:
        # The counter was reset (a new parameter set) after this identity was recorded, so the
        # two describe different parameter sets: not recorded, never a fabricated 0.
        return None
    return steps - at_identity


def snapshot_served_model(loaded: Any) -> Optional[ServedModel]:
    """The served model for `loaded` NOW (resident identity + overlays), or None when it cannot be
    read as text (nothing loaded, or a stand-in whose attributes are not strings)."""
    from miserver.services import resident_identity

    if loaded is None:
        return None
    try:
        name = resident_identity.served_name(loaded)
        identity = resident_identity.identity_of(loaded)
    except Exception:  # noqa: BLE001 - provenance must never fail a request
        _svc.logger.warning("served_name_read_failed", exc_info=True)
        return None
    if not isinstance(name, str):
        return None
    origin = getattr(identity, "origin", None) if identity is not None else "model"
    if _adapter_supplies(name):
        # D-33: the name came from an applied adapter, so the header says so (additive value).
        origin = ORIGIN_ADAPTER
    return ServedModel(
        name=name,
        origin=origin if isinstance(origin, str) else "model",
        commits=_commits_since(identity),
    )


#: `X-miLLM-Model` origin while an adapter is applied (033 D-33), in place of the base identity's
#: origin (`model` or `checkpoint`). Additive structured-field value: a consumer that knows only
#: `model`/`checkpoint` still parses the header.
ORIGIN_ADAPTER = "adapter"


def _adapter_supplies(name: str) -> bool:
    """Whether `name` (the served name just read) is an applied adapter's (033 D-33).

    Lazy import: the adapter service registers the served-name overlay, and this module must not
    import it at load time. Compared with the name, not merely "an adapter is applied", so the
    origin describes the name it is printed beside. Never raises: provenance must never fail a
    request, and a failed read leaves the base identity's origin.
    """
    try:
        from miserver.services.adapter_service import applied_adapter_name

        applied = applied_adapter_name()
    except Exception:  # noqa: BLE001 - provenance must never fail a request
        _svc.logger.warning("adapter_name_read_failed", exc_info=True)
        return False
    return isinstance(applied, str) and bool(applied) and applied == name


def requested_model_name(request: Any) -> Optional[str]:
    """The model a request named (`request.model`), or None when it names none as text (a probe
    scoring line, a stand-in). What `_admit` re-checks against the resident (033 D-31)."""
    name = getattr(request, "model", None)
    return name if isinstance(name, str) and name else None


def requested_model_not_found(requested: str, available: Optional[str]) -> ModelNotFoundError:
    """The refusal for a request whose model is no longer the resident (033 D-31).

    EXACTLY the unknown-model refusal the `/v1` routes answer (`model_not_found_error` in
    `miserver/api/routes/openai/errors.py`): 404, `invalid_request_error`, code `model_not_found`,
    param `model`, the same message. Raised as a `MiServerError` because it is decided inside the
    service; the `/v1` exception handler renders it through `ERROR_STATUS_MAP` to that envelope,
    and a batch row's error line is built from the same handler.
    """
    if available:
        message = f"The model '{requested}' does not exist. Available: {available}"
    else:
        message = (
            f"The model '{requested}' does not exist or has not been downloaded. "
            "Download it first using the Management API."
        )
    return ModelNotFoundError(message, details={"param": "model"})


#: Seed scopes (FR-25.13.6, FR-25.14). A response never claims a wider scope than measured.
SEED_SCOPE_REQUEST = "request"


SEED_SCOPE_BATCH_SHAPE = "batch-shape"


SEED_SCOPE_BEST_EFFORT = "best-effort"


def _rng_devices() -> list[int]:
    """Every CUDA device whose generator `torch.manual_seed` reseeds — all of them, once CUDA is
    initialised. Forking only the model's own cards would leave the others permanently reseeded
    (manual_seed seeds every device), so every initialised device is saved and restored."""
    if _svc.torch.cuda.is_available() and _svc.torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        return list(range(_svc.torch.cuda.device_count()))
    return []


@contextlib.contextmanager
def seeded_rng(seed: Optional[int]) -> Iterator[None]:
    """Sampling inside this block draws from a stream seeded with `seed`; outside it the global
    generators are exactly as they were (FR-25.13.2). A no-op when `seed` is None.

    ⚠ BOTH LINES ARE LOAD-BEARING. Without `fork_rng` an unseeded request after a seeded one
    replays the seeded stream (the state is left at the seed); without `manual_seed` the seed is
    echoed and never applied. Each has a mutation control.
    """
    if seed is None:
        yield
        return
    with _svc.torch.random.fork_rng(devices=_rng_devices()):
        _svc.torch.manual_seed(seed)
        yield


def _seed_kwargs(gen_config: Any) -> dict[str, Any]:
    """`{"seed": n}` for a seeded request, else `{}` — so an unseeded call is exactly the call it
    was before Feature 25 (stand-ins that take one positional argument keep working)."""
    seed = getattr(gen_config, "seed", None)
    return {"seed": seed} if seed is not None else {}


def _first_reply(choices: Any) -> Optional[str]:
    """The first choice's visible reply (Feature 36), or None when nothing was generated.

    `message.content` is already split from `reasoning_content` by `_assistant_message`, so this
    is what the client reads as the answer — the text the turn's continuation hash is built from.
    """
    try:
        if not choices:
            return None
        first = choices[0]
        message = getattr(first, "message", None)
        if message is not None:
            return getattr(message, "content", None)
        return getattr(first, "text", None)
    except Exception:  # an observer never breaks generation
        return None


def reset_probe_verdicts() -> None:
    """Drop any probe verdicts left over from an earlier request in this context."""
    _PROBE_VERDICTS.set([])


def set_probe_verdicts(verdicts: list) -> None:
    _PROBE_VERDICTS.set(list(verdicts))


def get_probe_verdicts() -> list:
    """This request's verdicts. Empty when nothing was armed."""
    return list(_PROBE_VERDICTS.get())


def reset_steering_memo() -> None:
    """Drop any memoised steering-circuit verdict for this context.

    Called at the top of each chat request. An ASGI server may reuse a context
    across requests, so the reset is explicit — assuming a fresh context per
    request would repeat the very "it's request-scoped" mistake that made the
    previous memo process-wide.

    Also clears the apply-failure flag, for the identical reason: a stale True
    would suppress the rung header on an unrelated later request that steered
    perfectly well.
    """
    _STEERING_CIRCUIT_MEMO.set(_MEMO_UNSET)
    _CIRCUIT_APPLY_FAILED.set(False)
    # Probe verdicts reset here too, deliberately: a route that has to remember TWO resets is a
    # route that will one day remember one. Same context, same lifetime, same hazard.
    _PROBE_VERDICTS.set([])
    # 038 (FTID X-11): the finalized results, beside the verdicts they were built from. Packed
    # Batch rows reach this through `pre_generation`; without it row N's body field would carry
    # row N-1's results.
    from miserver.services.probe_result import reset_probe_results

    reset_probe_results()
    _REQUEST_OUTCOME.set({})
    # Feature 28: the request record and the published report, for the same reason — a report
    # left from an earlier request in a reused context would describe someone else's steering.
    _REQUEST_STEERING.set(None)
    _STEERING_REPORT.set(None)
    # Feature 36: the session a route resolved. Reset for the same reason — and because the batch
    # runner calls this per row, a batch row can never inherit an interactive request's session.
    from miserver.api.probe_request_meta import reset_probe_meta

    reset_probe_meta()


def note_circuit_apply_failed() -> None:
    """Record that this request's circuit dial did not apply."""
    _CIRCUIT_APPLY_FAILED.set(True)


def circuit_apply_failed() -> bool:
    """True if this request's circuit dial failed to apply.

    The rung echo MUST consult this before emitting a header: a rung phrase
    describes evidence for an intervention, and no intervention ran.
    """
    return _CIRCUIT_APPLY_FAILED.get()


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ORIGIN_ADAPTER",
    "SCORING_EXECUTION",
    "SEED_SCOPE_BATCH_SHAPE",
    "SEED_SCOPE_BEST_EFFORT",
    "SEED_SCOPE_REQUEST",
    "ServedModel",
    "circuit_apply_failed",
    "current_served_model",
    "current_served_name",
    "get_probe_verdicts",
    "get_request_outcome",
    "get_request_steering",
    "get_steering_report",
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
