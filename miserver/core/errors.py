"""
Custom exception hierarchy for miServer.

All application errors inherit from MiServerError, which provides
consistent error codes and HTTP status codes for API responses.
"""

from typing import Any, Optional

from miserver.core import next_tools


class MiServerError(Exception):
    """Base exception for all miServer errors."""

    code: str = "INTERNAL_ERROR"
    status_code: int = 500
    #: Response headers the handler adds to the error response (both envelopes). A class
    #: attribute, like `code`: `WEIGHTS_UNAUTHORIZED` carries `WWW-Authenticate: Bearer`.
    headers: Optional[dict[str, str]] = None
    #: A 5xx is a server fault: its message and exception-text details are logged with an
    #: `error_id` and never sent (`miserver.core.error_reference`). A class whose every message is
    #: composed by miServer, with no wrapped exception text, may set this to send its message anyway.
    message_is_client_safe: bool = False
    #: The MCP tool that resolves this refusal (039 FR-39.30), serialised by the MANAGEMENT
    #: envelope as `error.next`. A class default; an instance may override it. `/v1` errors keep
    #: the OpenAI shape exactly and never carry it (FTID Discrepancy 3, I-5).
    next_tool: Optional[str] = None

    def __init__(
        self,
        message: str,
        details: Optional[dict[str, Any]] = None,
        *,
        next_tool: Optional[str] = None,
    ) -> None:
        self.message = message
        self.details = details or {}
        if next_tool is not None:
            self.next_tool = next_tool
        super().__init__(message)

    def __str__(self) -> str:
        return self.message


# =============================================================================
# Model Errors
# =============================================================================


class SensingThresholdMissing(MiServerError, ValueError):
    """ENH-018 049 (FR-049.17): a cluster member has no usable `max_activation`, so sensing refuses to arm
    (it used to give that member an infinite threshold, or the floor alone, and arm quietly). A ValueError
    too, so every arming site that already reports a refusal reports this one."""

    code = "SENSING_THRESHOLD_MISSING"
    status_code = 400
    message_is_client_safe = True


class SensingEventNotFoundError(MiServerError):
    """Sensing event does not exist (pruned, cleared, or never existed)."""

    code = "SENSING_EVENT_NOT_FOUND"
    status_code = 404


class EngineUnsupportedError(MiServerError):
    """The resident inference engine cannot perform the requested operation.

    A LIMIT OF THE RUNTIME, not of the request: llama.cpp exposes no PyTorch
    module tree, so streaming, embeddings, batched conversations, steering and
    chat_template_kwargs are refused rather than quietly degraded.

    Declared as a class, because `code` and `status_code` on MiServerError are
    CLASS attributes — `MiServerError(msg, code=..., status_code=...)` is a
    TypeError, and every refusal raised that way surfaced as a 500 instead of
    the 400 it meant to be.
    """

    code = "ENGINE_UNSUPPORTED"
    status_code = 400


class InvalidScoringRequestError(MiServerError):
    """A scoring-mode request (`logprobs` / `allowed_token_ids`) the loaded model cannot answer —
    e.g. a token id outside its vocabulary. A fault of the request, so 400, never a 500."""

    code = "INVALID_SCORING_REQUEST"
    status_code = 400


class ScoringPrecisionUnavailableError(MiServerError):
    """`scoring_precision: "float32"` cannot be served for this request (Feature 25, FR-25.15).

    REFUSED, NEVER DOWNGRADED: answering in the model's native precision would hand a caller that
    compares against a float32 reference a bfloat16 answer under a float32 bar — the exact failure
    miForge F11 R-02.2 (FTDD §6.10) exists to rule out. `details["reason"]` is one of
    `SCORING_PRECISION_REASONS`; the reason is also sent as the `X-miLLM-Scoring-Precision-Reason`
    header, because the OpenAI error envelope has no field for it.
    """

    code = "SCORING_PRECISION_UNAVAILABLE"
    status_code = 409

    def __init__(self, reason: str, message: str, details: Optional[dict[str, Any]] = None) -> None:
        if reason not in SCORING_PRECISION_REASONS:
            raise ValueError(f"unknown scoring-precision refusal reason {reason!r}")
        super().__init__(
            f"float32 scoring is unavailable (reason: {reason}): {message}",
            details={"param": "scoring_precision", "reason": reason, **(details or {})},
        )
        self.reason = reason
        self.headers = {"X-miLLM-Scoring-Precision-Reason": reason}


#: Why float32 scoring can be refused (FR-25.15.5). `memory`: the float32 copy does not fit where
#: it would be built; `device`: the configured device cannot hold it; `model_not_float32_castable`:
#: a quantized (bitsandbytes / pre-quantized / GGUF) model, or one whose structure cannot be
#: copied; `busy`: another float32 copy is being scored right now.
SCORING_PRECISION_REASONS = ("memory", "device", "model_not_float32_castable", "busy")


# =============================================================================
# Request validation, chat scoring and structured output (Feature 25)
#
# Every one of these answers a request that miServer would otherwise have served with a
# field silently dropped. `details["param"]` names the field; the /v1 handler copies
# it into the OpenAI envelope's `param`.
# =============================================================================


class InvalidParameterError(MiServerError):
    """A request parameter or header with a value miServer does not accept, e.g. an
    `X-miLLM-Strict` value other than true/1/false/0 (FR-25.2.2). The code has had an
    ERROR_STATUS_MAP row for a long time; this is its first class."""

    code = "INVALID_PARAMETER"
    status_code = 400


class FieldNotHonouredError(MiServerError):
    """An output-changing field this endpoint and engine cannot honour (FR-25.3).

    Raised whether or not the client asked for strict mode: ignoring such a field
    returns a 200 whose output is not the output the request described."""

    code = "FIELD_NOT_HONOURED"
    status_code = 400


class UnusedFieldsRefusedError(MiServerError):
    """`X-miLLM-Strict: true` and at least one field the request path would not use
    (FR-25.2). `details["fields"]` lists every location, not only the first."""

    code = "UNUSED_FIELDS_REFUSED"
    status_code = 400


class ResponseFormatUnsupportedError(MiServerError):
    """`response_format` cannot be honoured here: a schema keyword outside the declared
    subset, a GGUF model, the continuous batching manager, or a combination (stop,
    stream, scoring) that would report truncated JSON as complete (FR-25.11)."""

    code = "RESPONSE_FORMAT_UNSUPPORTED"
    status_code = 400


class NoChatTemplateError(MiServerError):
    """Chat scoring on a model without a chat template (T-55, FR-25.5.9).

    Generation keeps its generic fallback format; scoring refuses, because a score of a
    prompt the model was never trained on looks exactly like a real score."""

    code = "NO_CHAT_TEMPLATE"
    status_code = 400


class ConstrainedOutputInvalidError(MiServerError):
    """A COMPLETE constrained generation failed miServer's own validation (FR-25.10.6).

    A server fault, never the client's: the constraint should have made it impossible.
    Reported as an error instead of a 200 carrying invalid JSON."""

    code = "CONSTRAINED_OUTPUT_INVALID"
    status_code = 500


class ToolCallArgumentsInvalidError(ConstrainedOutputInvalidError):
    """A grammar-constrained tool call whose arguments fail their parameter schema (2026-11-21):
    a keyword the llama.cpp grammar cannot enforce (`minimum`/`maximum`), checked after generation.

    The same code and status as any constrained output that fails validation, but the message is
    miServer's own (the tool, the keyword, its pointer and the schema's bound — never the model's
    value), so the client sees it and may retry."""

    message_is_client_safe = True


class GenerationAbandonedError(MiServerError):
    """The client of a generation request disconnected, and generation was stopped (2026-11-22,
    `miserver/services/generation_stop.py`). Raised so the request unwinds through its usual
    clean-up (the slot released, steering restored, probes recorded); nobody receives the response.
    499 is nginx's "client closed request", as `DOWNLOAD_CANCELLED` uses it."""

    code = "GENERATION_ABANDONED"
    status_code = 499
    message_is_client_safe = True


class ScoringNumericalError(MiServerError):
    """The model produced NaN or infinite logits, so no probability can be reported. A fault of the
    model or its weights, not of the request — and reported, never serialised as `NaN`."""

    code = "NON_FINITE_LOGITS"
    status_code = 500


class ContextLengthExceededError(MiServerError):
    """The request does not fit in the model's context window.

    A LIMIT OF THE REQUEST, not a server fault, and the distinction is not
    cosmetic: llama.cpp raises a bare ValueError for this, which reached the
    client as a 500 "An internal server error occurred". A 500 means "try
    again" — miWorkbench's labeling run duly retried each oversized prompt three
    times, burning a model call each time on a request that could never
    succeed, and reported nothing an operator could act on.

    OpenAI returns 400 `context_length_exceeded` here, and clients know it.
    """

    code = "CONTEXT_LENGTH_EXCEEDED"
    status_code = 400


class EmbeddingInputTooLongError(ContextLengthExceededError):
    """One or more `/v1/embeddings` inputs exceed the model's limit (Feature 30, FR-30.3).

    Inputs are NEVER truncated. Before Feature 30 the tokenizer was called with
    `truncation=True`, so an over-long input was embedded from its first N tokens and returned
    a 200 for text the caller never sent whole. Every input is measured before any forward pass
    and the refusal names each over-limit index. `details["param"]` is `input[i]` for the first
    (or `input` for a string input); the live handler forwards it as the OpenAI `param`.
    """


class EmbeddingVectorInvalidError(MiServerError):
    """A pooled embedding vector is non-finite, or has a zero or non-finite norm under
    `normalize` (FR-30.2.6). The request was valid, so this is a 500, and it names the input's
    index rather than return NaN."""

    code = "EMBEDDING_VECTOR_INVALID"
    status_code = 500


class AmbiguousModelNameError(MiServerError):
    """A bare repo name matches several quantizations.

    Since a repository's quantizations can coexist, `foo-GGUF` may be any of
    `foo-GGUF:Q4_K_M`, `foo-GGUF:IQ4_XS`… Picking one silently would make the
    served model depend on insertion order, and nothing on the wire would say
    which answered. The caller is told which tags exist instead.
    """

    code = "AMBIGUOUS_MODEL_NAME"
    status_code = 400


class ModelNotFoundError(MiServerError):
    """Raised when a requested model does not exist."""

    code = "MODEL_NOT_FOUND"
    status_code = 404


class ModelAlreadyExistsError(MiServerError):
    """Raised when attempting to create a model that already exists."""

    code = "MODEL_ALREADY_EXISTS"
    status_code = 409


class ModelLoadError(MiServerError):
    """Raised when model loading fails."""

    code = "MODEL_LOAD_FAILED"
    status_code = 500


class GgufTensorSplitError(ModelLoadError):
    """GGUF_TENSOR_SPLIT does not name one proportion per card a GGUF split uses.

    A configuration error, not a failed load, and only the setting fixes it.
    Raised as MODEL_LOAD_FAILED, the Admin UI replaced its message with that
    code's generic text — "Please check that you have sufficient VRAM available"
    — and the refusal round 1 moved before the unload read as a memory problem.
    A subclass of ModelLoadError, so every handler of that still catches it.
    Review round 2, 2026-09-14.
    """

    code = "INVALID_GGUF_TENSOR_SPLIT"
    status_code = 500
    #: Every message is configuration guidance miServer composes (counts, card labels), never a
    #: wrapped exception, and the operator needs it to fix GGUF_TENSOR_SPLIT.
    message_is_client_safe = True


class UnsupportedQuantizationError(MiServerError):
    """Raised when a load asks for a quantization its engine cannot apply.

    Q2 on a transformers checkpoint that is not already quantized: bitsandbytes
    has no 2-bit mode, so the load ran unquantized in bfloat16 — eight times the
    memory its 2-bit estimate planned for, under a label that still said Q2.
    A wrong request, not a failed load, so it is a 400.
    """

    code = "UNSUPPORTED_QUANTIZATION"
    status_code = 400


class ModelNotLoadedError(MiServerError):
    """Raised when operation requires a loaded model but none is loaded."""

    code = "MODEL_NOT_LOADED"
    status_code = 400


class ModelAlreadyLoadedError(MiServerError):
    """A load of the resident model that would change nothing (its ceiling and card as loaded).

    409 since MCP contract v1.31 (2026-11-21; 400 before): the request is well formed, it
    conflicts with what is served. A load of the resident that changes its context ceiling or
    its card is a reload, not this (`services/resident_reload.py`). `details.fix` says what to
    send instead. The /v1 table keeps its own mapping (`routes/openai/errors.py`).
    """

    code = "MODEL_ALREADY_LOADED"
    status_code = 409


class ModelBusyError(MiServerError):
    """Raised when model is busy with another operation.

    On /v1 it is 503 server_error `model_busy`: the request is fine and succeeds
    once the other operation — a load, or an unload of the model it names —
    finishes, so a client is told to retry, not to change it. The management API
    answers 409.
    """

    code = "MODEL_BUSY"
    status_code = 409
    #: The OpenAI envelope's `type` (exception_handlers and a stream's error event read it).
    openai_error_type = "server_error"


class ModelLockedError(MiServerError):
    """Raised when a model operation is blocked because a model is locked for steering."""

    code = "MODEL_LOCKED"
    status_code = 409


# =============================================================================
# Model lease (Feature 29)
#
# A lease pins the resident model for a named holder until its TTL. It sits BESIDE
# `locked` (checkpoint decision C8): ModelLeasedError must never subclass
# ModelLockedError, because the /v1 routes catch ModelLockedError first and would
# answer `model_locked` — a code that names no holder and no expiry.
# =============================================================================


class ModelLeasedError(MiServerError):
    """A load, unload or swap refused because another holder leases the resident model.

    `details` names holder, reason, `expires_at` and the leased model so the caller knows
    who to wait for and until when. It never carries the lease ID, its digest or its ref.
    """

    code = "MODEL_LEASED"
    status_code = 409

    @classmethod
    def for_lease(
        cls,
        *,
        model_id: int,
        model_name: str,
        holder: str,
        reason: str,
        expires_at: str,
        operation: str,
        target_model_id: Optional[int],
    ) -> "ModelLeasedError":
        """The refusal for `operation` on `target_model_id` under the given live lease."""
        message = (
            f"Model '{model_name}' is leased by '{holder}' until {expires_at} ({reason}); "
            f"{operation} of model {target_model_id} refused."
        )
        return cls(
            message,
            details={
                "holder": holder,
                "reason": reason,
                "expires_at": expires_at,
                "leased_model_id": model_id,
                "leased_model_name": model_name,
                "operation": operation,
                "target_model_id": target_model_id,
            },
        )


class ModelNotResidentError(MiServerError):
    """A lease asked for a model that is not the resident, LOADED one (T-85)."""

    code = "MODEL_NOT_RESIDENT"
    status_code = 409
    next_tool = next_tools.LOAD_MODEL


class LeaseNotFoundError(MiServerError):
    """An unknown lease ID, or one that belongs to a different model than the route names."""

    code = "LEASE_NOT_FOUND"
    status_code = 404


class LeaseExpiredError(MiServerError):
    """A lease ID this process has seen, which has ended (`details.end_reason`)."""

    code = "LEASE_EXPIRED"
    status_code = 409


class InvalidLeaseRequestError(MiServerError):
    """A lease request field outside its bounds; `details.param` names it and the limit."""

    code = "INVALID_LEASE_REQUEST"
    status_code = 400


# =============================================================================
# Resource Errors
# =============================================================================


class InsufficientMemoryError(MiServerError):
    """Raised when there's not enough GPU memory."""

    code = "INSUFFICIENT_MEMORY"
    status_code = 507


class GenerationOutOfMemoryError(InsufficientMemoryError):
    """A request ran a card out of memory while generating.

    Raised in place of torch's OutOfMemoryError, which reached a non-streaming
    client as a bare 500 "An internal server error occurred." and left a
    streaming one waiting forever (review round 6, 2026-09-14). The load's
    per-card fit keeps each card room for a KV cache at TRANSFORMERS_MIN_CONTEXT;
    a longer prompt, a larger batch or another tenant on the card can still
    exhaust it. That is the size of the request, not a fault to retry unchanged,
    so /v1 types it invalid_request_error (status 503, INSUFFICIENT_MEMORY's
    row); the management API answers 507.
    """

    #: The OpenAI envelope's `type` for this error (exception_handlers and the
    #: streaming error event both read it).
    openai_error_type = "invalid_request_error"


class GpuNotFoundError(MiServerError):
    """Raised when a load names a GPU (index or UUID) that is not visible.

    Separate from InsufficientMemoryError: a card that does not exist is a
    wrong request, not a full card, and the fix is different.
    """

    code = "GPU_NOT_FOUND"
    status_code = 404


class GpuUuidUnknownError(MiServerError):
    """A load's `gpu_uuid` names no card visible to miServer now (2026-12-19, demo gap G4).

    Checked against the live enumeration at the request, before an agent's approval is filed, and again when
    the approved load runs. `details.live_gpu_uuids` lists every visible card's UUID.
    """

    code = "GPU_UUID_UNKNOWN"
    status_code = 422


class SplitNotHonouredError(MiServerError):
    """A split across every GPU ("all") would leave a card with none of the model.

    transformers fills the cards of a split in index order with whole layers and
    keeps room for the largest layer free on the lowest-index card, so a card's
    share can hold nothing, or the first card can hold everything. The load would
    then record "all" and run on fewer cards. Measured on transformers' own map
    inference (review round 3, 2026-09-14): Qwen2.5-7B at Q4 on both cards idle
    mapped entirely onto the 3090, and gemma-3-1b at FP16 with the 3080 Ti busy
    entirely onto the 3080 Ti. "all" is honoured or refused, never swapped, so it
    is refused — before anything is unloaded.

    Not an INSUFFICIENT_MEMORY: the cards may have room to spare; it is the
    request that cannot be met as asked.

    Also raised (review round 4, 2026-09-14) when a visible card is too full to
    take any share — the plan used to leave it out and split over the rest — and
    by the load itself when the preflight could not compute the map ahead and the
    model landed on fewer cards (`details.before_loading` False).
    """

    code = "SPLIT_NOT_HONOURED"
    status_code = 409


class InsufficientDiskError(MiServerError):
    """Raised when there's not enough disk space."""

    code = "INSUFFICIENT_DISK"
    status_code = 507


# =============================================================================
# Download Errors
# =============================================================================


class DownloadFailedError(MiServerError):
    """Raised when model download fails."""

    code = "DOWNLOAD_FAILED"
    status_code = 502


class DownloadCancelledError(MiServerError):
    """Raised when download is cancelled by user."""

    code = "DOWNLOAD_CANCELLED"
    status_code = 499  # Client Closed Request


class RepoNotFoundError(MiServerError):
    """Raised when HuggingFace repository is not found."""

    code = "REPO_NOT_FOUND"
    status_code = 404


class GatedModelError(MiServerError):
    """Raised when accessing a gated model without proper authentication."""

    code = "GATED_MODEL_NO_TOKEN"
    status_code = 401


class InvalidTokenError(MiServerError):
    """Raised when HuggingFace token is invalid."""

    code = "INVALID_HF_TOKEN"
    status_code = 401


# =============================================================================
# Path Errors
# =============================================================================


class InvalidLocalPathError(MiServerError):
    """Raised when local path is invalid or doesn't exist."""

    code = "INVALID_LOCAL_PATH"
    status_code = 400


# =============================================================================
# SAE Errors
# =============================================================================


class SAENotFoundError(MiServerError):
    """Raised when a requested SAE does not exist."""

    code = "SAE_NOT_FOUND"
    status_code = 404


class SAENotAttachedError(MiServerError):
    """Raised when operation requires an attached SAE but none is attached."""

    code = "SAE_NOT_ATTACHED"
    status_code = 400


class SAEAlreadyAttachedError(MiServerError):
    """Raised when attempting to attach an SAE when one is already attached."""

    code = "SAE_ALREADY_ATTACHED"
    status_code = 409


class SAEIncompatibleError(MiServerError):
    """Raised when SAE is incompatible with the loaded model."""

    code = "SAE_INCOMPATIBLE"
    status_code = 400


class SAELoadError(MiServerError):
    """Raised when SAE loading fails."""

    code = "SAE_LOAD_FAILED"
    status_code = 500


class InvalidFeatureIndexError(MiServerError):
    """Raised when a feature index is outside the SAE's valid range [0, d_sae)."""

    code = "INVALID_FEATURE_INDEX"
    status_code = 400


class SAESetIncompleteError(MiServerError):
    """A circuit member's layer has no (unique) attached SAE.

    Feature 12: a cross-layer circuit is only serveable when every member's
    layer resolves to exactly one attached SAE. If any member's layer has no
    attached SAE — or an ambiguous one, or the member index is out of that
    layer's range — serving is refused rather than steering through the wrong
    basis. The offenders list names each ``{feature_idx, layer, sae_id?,
    reason?}`` so the caller can fall back to the per-layer cluster slice.
    """

    code = "SAE_SET_INCOMPLETE"
    status_code = 422

    def __init__(self, offenders: list[dict[str, Any]]) -> None:
        self.offenders = offenders
        super().__init__(
            f"SAE set incomplete: {len(offenders)} member(s) have no attached "
            f"SAE for their layer",
            details={"offenders": offenders},
        )


# =============================================================================
# Profile Errors
# =============================================================================


class ProfileNotFoundError(MiServerError):
    """Raised when a requested profile does not exist."""

    code = "PROFILE_NOT_FOUND"
    status_code = 404


class ProfileAlreadyExistsError(MiServerError):
    """Raised when attempting to create a profile that already exists."""

    code = "PROFILE_ALREADY_EXISTS"
    status_code = 409


class ProfileCompatibilityError(MiServerError):
    """Raised when profile is incompatible with current configuration."""

    code = "PROFILE_INCOMPATIBLE"
    status_code = 400


class InvalidProfileFormatError(MiServerError):
    """Raised when profile import format is invalid."""

    code = "INVALID_PROFILE_FORMAT"
    status_code = 400


# =============================================================================
# Validation Errors
# =============================================================================


class ValidationError(MiServerError):
    """Raised when request validation fails."""

    code = "VALIDATION_ERROR"
    status_code = 422


# =============================================================================
# Circuit Errors (Feature 13)
# =============================================================================


class CircuitNotFoundError(MiServerError):
    """Raised when a requested circuit does not exist."""

    code = "CIRCUIT_NOT_FOUND"
    status_code = 404


class UnvalidatedCircuitError(MiServerError):
    """Activating a circuit whose evidence rung is below CAUSALLY_VALIDATED (2)
    without an explicit acknowledgement.

    The evidence ladder forbids describing such a circuit as causal; steering
    live traffic with one is allowed, but only deliberately — the caller must
    re-send with ``acknowledge_unvalidated=true``.
    """

    code = "UNVALIDATED_CIRCUIT"
    status_code = 200  # house style: handler-level refusal in the envelope


#: The measurement behind the default refusal. Carried IN the refusal payload
#: because §6.2 of the contention model makes it a binding retention condition:
#: an operator who overrides has been told what happened last time. The caveat
#: is part of the data, not a footnote — it is one model and one fixture, and
#: stating it as more would be the same overclaim the evidence ladder exists to
#: prevent.
CONTENTION_MEASURED_HAZARD: dict[str, Any] = {
    "source": "GPU close-out 2026-07-20, LFM2.5-1.2B-Instruct",
    "one_layer_at_strength_5": "coherent, indistinguishable from baseline",
    "two_layers_at_strength_5": "degenerate output (repeated tokens)",
    "note": "one model, one fixture — indicative, not exhaustive",
}


class CircuitLayerContentionError(MiServerError):
    """Activating a circuit whose layers another active circuit already holds.

    Refused BY DEFAULT rather than composed, because composition on a layer is
    additive and unbounded in aggregate: the ±200 clamp bounds each member
    individually and nothing bounds the sum. The GPU close-out measured two
    steered layers at strength 5 destroying generation entirely, two orders of
    magnitude below that clamp.

    The refusal NAMES THE INCUMBENT so the operator's next action is obvious
    (deactivate it, or edit one circuit's layers), and carries the measurement
    so an override is an informed act rather than a guess. A refusal that
    states only the fact of contention does not satisfy BR-011.

    A same-key COLLISION uses this same code but is never overridable — see
    `colliding_keys` in the details.
    """

    code = "CIRCUIT_LAYER_CONTENTION"
    status_code = 200  # house style: handler-level refusal in the envelope

    def __init__(
        self,
        *,
        contended_layers: Any,
        incumbent_id: Optional[str] = None,
        incumbent_name: Optional[str] = None,
        requested_id: Optional[str] = None,
        requested_name: Optional[str] = None,
        colliding_keys: Any = (),
        all_incumbents: Any = (),
        detail: Optional[str] = None,
        overridable: Optional[bool] = None,
    ) -> None:
        layers = sorted(contended_layers or [])
        # A collision is never overridable; neither is contention while CIRCUIT_ALLOW_CONCURRENT
        # is off, whose caller passes False. The Circuits page offers "Compose anyway" from this
        # field alone, so a flag-off refusal saying `true` offered a button the server refused
        # again (found on hardware 2026-10-16).
        if overridable is None:
            overridable = not bool(colliding_keys)
        who = f"circuit '{incumbent_name}'" if incumbent_name else "another active circuit"
        if incumbent_id:
            who += f" ({incumbent_id})"

        if colliding_keys:
            pairs = ", ".join(
                f"L{layer}/feature {idx}" for layer, idx, _cid in colliding_keys
            )
            message = (
                f"{pairs} are steered by BOTH this circuit and {who}. "
                "Composition merges into one steering dict, so one strength "
                "would silently overwrite the other and the served value would "
                "belong to neither author. This cannot be overridden — edit "
                "one circuit's members."
            )
        else:
            message = (
                f"Layers {layers} are already served by {who}. Overriding "
                "composes both circuits additively on those layers. In "
                "close-out testing, TWO steered layers at individually-harmless "
                "strength (5) destroyed generation entirely — two orders of "
                "magnitude below the per-member clamp. Pass "
                "allow_layer_overlap=true only if you intend a compounding "
                "study; the circuit-rung header is omitted while any layer is "
                "composed, because no single circuit's evidence describes the "
                "response."
            )
        if detail:
            message = f"{message} ({detail})"

        super().__init__(
            message,
            details={
                "contended_layers": layers,
                "incumbent": {"id": incumbent_id, "name": incumbent_name},
                "requested": {"id": requested_id, "name": requested_name},
                # Absent for a collision: naming an override parameter that
                # cannot help would be an invitation to try it.
                **(
                    {}
                    if not overridable
                    else {
                        "override_param": "allow_layer_overlap",
                        "rung_header_suppressed_if_overridden": True,
                    }
                ),
                "colliding_keys": [
                    {"layer": layer, "feature_idx": idx, "incumbent": cid}
                    for layer, idx, cid in (colliding_keys or ())
                ],
                # R2-12: every incumbent, not just the one the dialog can
                # offer to deactivate. With two circuits holding two contended
                # layers, naming one sent the operator to deactivate it, retry,
                # and be refused again with no hint the second existed.
                "all_incumbents": list(all_incumbents or []),
                "overridable": bool(overridable),
                "measured_hazard": CONTENTION_MEASURED_HAZARD,
            },
        )


class NoActiveCircuitError(MiServerError):
    """An operation needing an active circuit was called with none serving."""

    code = "NO_ACTIVE_CIRCUIT"
    status_code = 200  # house style: handler-level refusal in the envelope


class CircuitSensingEventNotFoundError(MiServerError):
    """A circuit edge sensing event id that does not exist (Feature 15)."""

    code = "CIRCUIT_SENSING_EVENT_NOT_FOUND"
    status_code = 404

# ── Probe monitors (Feature 24) ───────────────────────────────────────────────
#
# ⚠ PROBES REFUSE WHERE CIRCUITS BIND. A circuit may be bound to a model whose identity does not
# match, because a circuit is an authored artifact a human can reason about. A probe cannot: its
# weights are a direction in one specific model's residual space, and read in another model's
# space they produce numbers that are plausible, stable, and about nothing.


class ProbeNotFoundError(MiServerError):
    """No probe with that id."""

    code = "PROBE_NOT_FOUND"
    status_code = 404


class ProbeModelMismatchError(MiServerError):
    """The definition was fitted on a different model than the one loaded.

    ``details["mismatches"]`` names every field that differs — all of them, not the first — so an
    operator sees whether they loaded the wrong model or imported the wrong probe.
    """

    code = "PROBE_MODEL_MISMATCH"
    status_code = 409


class ProbeDtypeMismatchError(ProbeModelMismatchError):
    """The probe was fitted at a different PRECISION than this server loaded the model at.

    Same model, same layer, same weights — and still a different distribution: the residual
    stream a probe reads depends on the precision the model ran at. Re-scoring a float16-fitted
    probe at bfloat16 moved its combined scores by up to 0.25 (2026-10-03), more than parity's
    whole tolerance. Split out from `ProbeModelMismatchError` because "fitted on a different model"
    is the wrong sentence for it and points an operator at the wrong fix.

    A subclass, so every handler of a model mismatch still catches it.
    """

    code = "PROBE_DTYPE_MISMATCH"
    status_code = 409


class ProbeArchitectureUnsupportedError(MiServerError):
    """055 FR-055.4 (IC-055-9): the definition names an architecture this server does not serve.

    055 11.1 (2026-12-29): each 055 refusal's class-level `next_tool` is its fix's tool, sent as `error.next`:
    `miserver_probe_status` here (its `architectures` lists the served types; a rule or basis the type does not admit
    names `export_probe_definition` at its raise site); `export_probe_definition` (miWorkbench's own tool) for a
    definition or weights file to fetch again (capability, tensor, size, SHA-256); `miserver_set_environment` for
    `PROBE_HEAD_MAX_BYTES` (too large); `miserver_upload_probe_weights` (not ready; also the store's `missing` and
    `sha256` at arm time); `miserver_download_model` (ceiling unknown); `miserver_delete_probe` for the probe store's
    `INSUFFICIENT_STORAGE` (a raise-site keyword: the class is shared with checkpoints). `PROBE_NOT_STREAMABLE` and
    `PROBE_HEAD_NOT_EXPECTED` name none: no tool changes either fact.

    A reserved name (`probe_architectures.RESERVED`) or an unknown one. ``details``: ``type``, ``served`` (the
    registered types, from the live registry), ``fix``.
    """

    code = "PROBE_ARCHITECTURE_UNSUPPORTED"
    status_code = 422
    next_tool = next_tools.PROBE_STATUS


class ProbeArchitectureCapabilityMismatchError(MiServerError):
    """055 FR-055.4: the document's ``architecture.capabilities`` differ from what this server derives.

    ``details``: ``type``, ``differs`` (EVERY differing key, ``{key: {declared, derived}}``), ``fix``.
    """

    code = "PROBE_ARCHITECTURE_CAPABILITY_MISMATCH"
    status_code = 422
    next_tool = next_tools.EXPORT_PROBE_DEFINITION


class ProbeNotStreamableError(MiServerError):
    """055: a registered architecture whose capabilities say it cannot score while text streams."""

    code = "PROBE_NOT_STREAMABLE"
    status_code = 409


class ProbeHeadTensorMismatchError(MiServerError):
    """055 FR-055.5: the declared tensor list is not the layout the architecture block implies.

    ``details``: ``reason`` (``names`` | ``shape`` | ``dtype`` | a header reason), the tensor names, ``fix``.
    """

    code = "PROBE_HEAD_TENSOR_MISMATCH"
    status_code = 422
    next_tool = next_tools.EXPORT_PROBE_DEFINITION


class ProbeHeadSizeMismatchError(MiServerError):
    """055 FR-055.5/.6: the declared or received byte count is outside the layout's window or not the declared one.

    ``details``: ``reason`` (``declared_size`` | ``longer_than_declared`` | ``shorter_than_declared``), byte counts.
    """

    code = "PROBE_HEAD_SIZE_MISMATCH"
    status_code = 422
    next_tool = next_tools.EXPORT_PROBE_DEFINITION


class ProbeHeadTooLargeError(MiServerError):
    """055 D-055-SIZE: declared head + definition bytes exceed the ceiling derived from the model (or the override).

    ``details``: ``declared``, ``ceiling``, ``ceiling_source`` (``override`` | ``served_model`` | ``checkpoint``),
    ``setting`` (``PROBE_HEAD_MAX_BYTES``), ``fix``.
    """

    code = "PROBE_HEAD_TOO_LARGE"
    status_code = 413
    next_tool = next_tools.SET_ENVIRONMENT


class ProbeHeadShaMismatchError(MiServerError):
    """055 FR-055.6/.7: the received (or stored) weights file does not hash to the declared SHA-256."""

    code = "PROBE_HEAD_SHA_MISMATCH"
    status_code = 422
    next_tool = next_tools.EXPORT_PROBE_DEFINITION


class ProbeHeadNotReadyError(MiServerError):
    """055: the probe's weights have not been uploaded yet (``head_state`` is ``awaiting_weights``)."""

    code = "PROBE_HEAD_NOT_READY"
    status_code = 409
    next_tool = next_tools.UPLOAD_PROBE_WEIGHTS


class ProbeHeadNotExpectedError(MiServerError):
    """055: a weights upload for a probe whose definition carries no weights reference (a v1 probe)."""

    code = "PROBE_HEAD_NOT_EXPECTED"
    status_code = 409


class ProbeHeadCeilingUnknownError(MiServerError):
    """055 D-055-SIZE: no ceiling resolves (no override, no downloaded checkpoint, no served model of that repo).

    ``details``: the model to load or download, ``setting`` (``PROBE_HEAD_MAX_BYTES``), ``fix``.
    """

    code = "PROBE_HEAD_CEILING_UNKNOWN"
    status_code = 409
    next_tool = next_tools.DOWNLOAD_MODEL


class ProbeScopeUnverifiableError(MiServerError):
    """The probe's scope cannot be checked against its recorded scores at all.

    ⚠ **NOT THE SAME AS FAILING PARITY, AND SAYING SO MATTERS.** Only `scope: all` is exactly
    reproducible. For `prompt` and `response`, miWorkbench scored under a narrower internal role
    mask and `mistudio.probe-definition/v1` carries no record of WHICH positions those were —
    only the token ids. So nothing can be compared, and the probe is refused rather than armed
    unverified.

    This used to surface as `PROBE_PARITY_FAILED` — *"this build does not reproduce the scores
    miWorkbench recorded"* — over a report where **zero of sixteen vectors were comparable and zero
    tokens were scored**. An operator reading that goes and debugs their build, their model and
    their precision, none of which is involved. This estate already has the rule, written after
    the mirror-image defect: a parity check that reports "incorrect" against a correct
    implementation is worse than none, because it is believed the first time.

    The fix is on the PRODUCER side — export the probe with `scope: all`, or extend the contract
    to record the mask — so the message says that instead of implying a numerical disagreement.
    """

    code = "PROBE_SCOPE_UNVERIFIABLE"
    status_code = 409


class ProbeParityFailedError(MiServerError):
    """This build does not reproduce the scores miWorkbench recorded for the definition's vectors.

    Refusing to arm is the whole point: the alternative is a probe that scores subtly differently
    from the one whose AUROC was measured, reporting under that measurement's authority.
    """

    code = "PROBE_PARITY_FAILED"
    status_code = 409


class UnvalidatedProbeError(MiServerError):
    """Arming below rung 2 without an explicit acknowledgement.

    Returned in the envelope with a 200, following the circuit house style: this is a refusal the
    caller can resolve by asserting intent, not a malformed request.
    """

    code = "UNVALIDATED_PROBE"
    status_code = 200


class ProbeLimitError(MiServerError):
    """More probes armed than ``PROBE_MAX_ARMED`` allows (the armed-PROBE backstop; 039 counts
    behaviours with `BEHAVIOUR_LIMIT`)."""

    code = "PROBE_LIMIT"
    status_code = 409
    next_tool = next_tools.DISARM_BEHAVIOUR


# ── 039 S1: behaviour sets (FR-39.30; FTDD §5.4) ─────────────────────────────────────────────


class BehaviourLimitError(MiServerError):
    """RETIRED by ENH-006 D83 (2026-10-29): no behaviour count refuses any more; the class stays so
    the code catalogue and older clients keep the name. Was: arming would take the armed
    BEHAVIOURS past the resident model's effective limit (D13)."""

    code = "BEHAVIOUR_LIMIT"
    status_code = 409
    next_tool = next_tools.GET_PROBE_LIMIT_RECOMMENDATION


class BehaviourVersionMixedError(MiServerError):
    """The selected probes of one behaviour span several versions (FR-39.1). `details.versions`
    lists each version with its probe ids."""

    code = "BEHAVIOUR_VERSION_MIXED"
    status_code = 409
    next_tool = next_tools.ARM_BEHAVIOUR


class InvalidProbeSelectionError(MiServerError):
    """A `probe_ids` entry is not an imported probe of the behaviour (FR-39.1)."""

    code = "INVALID_PROBE_SELECTION"
    status_code = 400
    next_tool = next_tools.LIST_PROBES


class ProbeModelChangedError(MiServerError):
    """The resident model changed between a set's gate checks and its commit (TD39-9). Nothing
    was armed. `details`: the pin before and after. (FTID Discrepancy 1: `MODEL_CHANGED` was only a
    string in stateless scoring until 039.)"""

    code = "MODEL_CHANGED"
    status_code = 409
    next_tool = next_tools.ARM_BEHAVIOUR


class CatalogueLimitError(MiServerError):
    """A per-deployment catalogue limit would be exceeded (FR-39.15). `details`: which limit, its
    value and its source."""

    code = "CATALOGUE_LIMIT"
    status_code = 409
    next_tool = next_tools.DELETE_PROBE


class RecommendationChangedError(MiServerError):
    """An approval named a recommendation digest the server no longer computes (TD39-31).
    Nothing was written. `details`: the new values and digest."""

    code = "RECOMMENDATION_CHANGED"
    status_code = 409
    next_tool = next_tools.GET_PROBE_LIMIT_RECOMMENDATION


# ── 039 S2: rule sets (FTDD §5.4) ────────────────────────────────────────────────────────


class RuleSetInvalidError(MiServerError):
    """The document is refused by size, JSON, the vendored schema or a reference check. `details`
    name where (a JSON pointer, a signal, a case index) — never the document's text."""

    code = "RULE_SET_INVALID"
    status_code = 422
    next_tool = next_tools.VALIDATE_RULE_SET


class RulePatternUnsupportedError(MiServerError):
    """A pattern uses a construct outside the linear-time dialect. `details`: signal, rule
    (backreference, lookaround, ...) and code-point position."""

    code = "RULE_PATTERN_UNSUPPORTED"
    status_code = 422
    next_tool = next_tools.VALIDATE_RULE_SET


class RuleFormUnavailableError(MiServerError):
    """A signal kind this miServer neither evaluates nor defers, or a validator it does not register
    (`details.signal`, `details.form` or `details.validator`)."""

    code = "RULE_FORM_UNAVAILABLE"
    status_code = 422
    next_tool = next_tools.LIST_RULE_VALIDATORS


class RuleVectorsFailedError(MiServerError):
    """The rule set disagrees with one of its own cases. `details`: case index and id, the output
    column (or `vetoed`, `spans:<name>`) and the signal it is attributed to."""

    code = "RULE_VECTORS_FAILED"
    status_code = 422
    next_tool = next_tools.VALIDATE_RULE_SET


class RuleSetDigestMismatchError(MiServerError):
    """The caller declared a digest that is not the document's identity. `details`: both."""

    code = "RULE_SET_DIGEST_MISMATCH"
    status_code = 422
    next_tool = next_tools.VALIDATE_RULE_SET


class RuleSetNotFoundError(MiServerError):
    code = "RULE_SET_NOT_FOUND"
    status_code = 404
    next_tool = next_tools.LIST_RULE_SETS


class RuleSetInUseError(MiServerError):
    """Deleting a rule set attached to a behaviour that has an armed probe. `details`: those
    behaviours."""

    code = "RULE_SET_IN_USE"
    status_code = 409
    next_tool = next_tools.CLEAR_BEHAVIOUR_RULE_SIGNALS


class RuleSetBehaviourMismatchError(MiServerError):
    """Attaching a rule set whose own behaviour key is not the path's. `details`: both keys."""

    code = "RULE_SET_BEHAVIOUR_MISMATCH"
    status_code = 409
    next_tool = next_tools.LIST_RULE_SETS


# ── ENH-006 G19: behaviour verdicts ──────────────────────────────────────────────────────


class BehaviourVerdictInvalidError(MiServerError):
    """The verdict definition is refused by the vendored `mistudio.behaviour-verdict/v1` schema or a
    consistency check (members digest, candidate shape, a score kind's veto scope, the path's key, the
    rule set's match expressions). `details` name where — never text."""

    code = "BEHAVIOUR_VERDICT_INVALID"
    status_code = 422


class BehaviourVerdictParityError(MiServerError):
    """A combiner vector of the definition disagrees with miServer's combiner (`verdict_parity_failed`):
    the definition and this server would serve different verdicts. `details.vectors` name them."""

    code = "VERDICT_PARITY_FAILED"
    status_code = 422


class BehaviourVerdictMembersMismatchError(MiServerError):
    """The behaviour's armed probes are not the definition's members (bound by detector digest).
    `details`: the digests armed but not in the definition, and in the definition but not armed."""

    code = "BEHAVIOUR_VERDICT_MEMBERS_MISMATCH"
    status_code = 409
    next_tool = next_tools.ARM_BEHAVIOUR


class BehaviourVerdictRuleSetError(MiServerError):
    """A `rules_or_*` definition names a rule set that is not attached to the behaviour."""

    code = "BEHAVIOUR_VERDICT_RULE_SET_NOT_ATTACHED"
    status_code = 409
    next_tool = next_tools.LIST_RULE_SETS


class BehaviourVerdictNotFoundError(MiServerError):
    code = "BEHAVIOUR_VERDICT_NOT_FOUND"
    status_code = 404


class InvalidCursorError(MiServerError):
    """A pagination cursor that this server did not issue, or that no longer decodes."""

    code = "INVALID_CURSOR"
    status_code = 400
    next_tool = next_tools.LIST_PROBES


class SessionIdInvalidError(MiServerError):
    """`X-miLLM-Session` is not 1-128 printable ASCII characters (Feature 36, FR-36.1).

    ⚠ The message never echoes the value: a client may have put anything there.
    """

    code = "SESSION_ID_INVALID"
    status_code = 400
    openai_error_type = "invalid_request_error"


class OriginInvalidError(MiServerError):
    """`X-miLLM-Origin` carries a value other than `judge` (Feature 36, FR-36.13).

    Refused rather than ignored: no request field is dropped without a trace.
    """

    code = "ORIGIN_INVALID"
    status_code = 400
    openai_error_type = "invalid_request_error"


class ProbeSessionNotFoundError(MiServerError):
    """No probe session (or no recorded turn) with that id (Feature 36)."""

    code = "PROBE_SESSION_NOT_FOUND"
    status_code = 404


class ProbeBudgetError(MiServerError):
    """Arming this probe would take the armed set past its per-pass cost budget (Feature 37,
    FR-37.3), or its cost could not be measured. `details` name both figures and its share."""

    code = "PROBE_BUDGET"
    status_code = 409
    next_tool = next_tools.GET_PROBE_LIMIT_RECOMMENDATION


class ProbeCapacityRefusedError(MiServerError):
    """A capacity measurement cannot run now (model not resident, probes armed, engine)."""

    code = "PROBE_CAPACITY_REFUSED"
    status_code = 409


class ProbeSaeMissingError(MiServerError):
    """A k-sparse probe's SAE is not downloaded here. Names the repo and path to fetch."""

    code = "PROBE_SAE_MISSING"
    status_code = 409


class ProbeSaeMismatchError(MiServerError):
    """The downloaded SAE is not the one the probe was fitted against."""

    code = "PROBE_SAE_MISMATCH"
    status_code = 409


class ProbeNoModelLoadedError(MiServerError):
    """Nothing is loaded, or its width and depth cannot be read from its config.

    ⚠ Raised rather than defaulted. A fabricated ``d_model`` compares cleanly against a
    definition's model block, so every identity gate would report a match while the probe read a
    residual space it was never fitted in.
    """

    code = "PROBE_NO_MODEL_LOADED"
    status_code = 409


class LayerMeaningChangedError(MiServerError):
    """An artefact recorded before ENH-011 X-1 names a layer index that now hooks a different module.

    Before X-1, layer resolution took the first layer stack in the module tree; on a composite model
    (Gemma 3 and 4, LLaVA, Qwen2.5-VL) that was the vision encoder. A probe, circuit or cluster
    recorded then names indices into that stack, and the same index now means a text decoder layer.
    Operator decision Q1 (2026-11-15): refused for arming and activation until it is re-validated on
    the corrected resolver (recorded again, which makes a new artefact); nothing is deleted.
    ``details`` names the kind, the id and, per layer, the old and the new module path.
    """

    code = "LAYER_MEANING_CHANGED"
    status_code = 409


class ProbeRecalibrationMismatchError(MiServerError):
    """The incoming cut does not describe the probe whose bar it would move.

    ⚠ THE WHOLE CARVE-OUT RESTS ON THIS REFUSAL. Moving a bar in place is permitted only because
    the detector underneath is provably unchanged, and `provenance.probe_id` plus
    `provenance.run_id` are what prove it. A definition carrying neither cannot be verified, so it
    refuses rather than defaulting to yes — that probe goes disarm -> delete -> import like any
    other rebuild.
    """

    code = "PROBE_RECALIBRATION_MISMATCH"
    status_code = 409


class ProbeIdentityMismatchError(MiServerError):
    """A carried identity digest is not the one miServer recomputes from the same document (D38.29).

    Raised by import and hub import when `identity.detector_digest` or `identity.decision_digest`
    differs from the recomputation, and by recalibrate when a sent `decision_digest` differs from
    the digest of the decision it would store (D38.28). `details`: `field`, `carried`,
    `recomputed`, `algorithm`, `next_step`.

    ⚠ NEVER STORED "AS CARRIED". A digest that disagrees with its own document names a detector
    nobody can reproduce; every result would carry it as `producer` while describing another one.
    """

    code = "PROBE_IDENTITY_MISMATCH"
    status_code = 409


class ProbeIdentityAlgorithmUnknownError(MiServerError):
    """A carried `identity.algorithm` this server cannot verify (D38.29). `details`: `algorithm`,
    `supported`, `next_step`. Refused rather than stored unverified: a digest under an algorithm
    miServer cannot compute could not be compared with anything it reports."""

    code = "PROBE_IDENTITY_ALGORITHM_UNKNOWN"
    status_code = 409


class ProbeThresholdUncalibratedError(MiServerError):
    """A bar nobody calibrated, or one the runtime's own parser would discard.

    Two cases, one refusal. A `threshold` with no `target_fpr` and no `threshold_source` is an
    opinion wearing a measurement's clothes, and every surface downstream would present it as the
    latter. A per-window or per-length entry the arming parsers DROP would mean a 200 that moved
    no bar — the import-time tolerance that is correct there and inverted here.
    """

    code = "PROBE_THRESHOLD_UNCALIBRATED"
    status_code = 409


class ProbeHookUnsupportedError(MiServerError):
    """The loaded runtime exposes no module tree to hook.

    A statement of fact about llama.cpp, not a policy: ``register_forward_hook`` has nothing to
    attach to and no per-layer residual tensor is reachable from Python.
    """

    code = "PROBE_HOOK_UNSUPPORTED"
    status_code = 409


class ProbeScoreRequestError(MiServerError):
    """A `POST /api/probes/score` request this server refuses as a whole, before any forward:
    no inputs, too many inputs or probes, an input with two kinds, `prompt_tokens` past the input,
    a token id outside the vocabulary, every probe skipped, or `text` while the T-49 switch
    (`probe_scoring.TEXT_INPUT_VERIFIED`) is off (Feature 27, FR-27.4). A fault of the request,
    so 400."""

    code = "INVALID_PROBE_SCORE_REQUEST"
    status_code = 400
    next_tool = next_tools.SCORE_PROBES


class SaeActivationsRefusedError(MiServerError):
    """A `return_sae_activations` request refused before generation (Feature 27, FR-27.1i,
    FR-27.2): a shape with no single position axis (`n > 1`, `extra_messages`, several prompts),
    an ambiguous SAE, a feature index past the SAE's width, `top_k` over the cap, or a worst-case
    entry count over the cap. Refused rather than answered partly — 400, never after generating."""

    code = "SAE_ACTIVATIONS_REFUSED"
    status_code = 400


# =============================================================================
# Batch API (Feature 26)
#
# Every refusal names the field, limit, model or batch that caused it (FPRD §4). On `/v1` they
# render through the OpenAI envelope with `param` from `details["param"]`.
# =============================================================================


class InvalidBatchRequestError(MiServerError):
    """A files/batches request field outside its bounds (purpose, endpoint, window, …)."""

    code = "INVALID_BATCH_REQUEST"
    status_code = 400


class BatchFileLimitError(MiServerError):
    """An upload over BATCH_MAX_FILE_BYTES or BATCH_MAX_ROWS (FR-26.8.2). Nothing is stored."""

    code = "BATCH_FILE_LIMIT"
    status_code = 400


class BatchFileNotFoundError(MiServerError):
    code = "FILE_NOT_FOUND"
    status_code = 404


class BatchFileExpiredError(MiServerError):
    """The file's bytes were pruned by retention (FR-26.9.3); the record remains."""

    code = "FILE_EXPIRED"
    status_code = 404


class BatchFileDeletedError(MiServerError):
    code = "FILE_DELETED"
    status_code = 404


class BatchFileInUseError(MiServerError):
    """DELETE of a file a non-terminal batch references (FR-26.6.10); names the batch."""

    code = "FILE_IN_USE"
    status_code = 409


class BatchNotFoundError(MiServerError):
    code = "BATCH_NOT_FOUND"
    status_code = 404


class BatchStateConflictError(MiServerError):
    """A transition the batch's current status does not allow (FR-26.3.5); names the status."""

    code = "BATCH_STATE_CONFLICT"
    status_code = 409


# =============================================================================
# Attachable weights (Features 31, 32, 33)
#
# Contract: 0xcc/reviews/attachable_weights_impl_addendum_2026-10-14.md §2.3. Every refusal
# names a reason or the figures in `details`, and NONE carries a token, an attachment ID or
# a path outside the checkpoint root: `miserver_error_handler` logs `details` on every refusal.
# Helper constructors are classmethods, so every class keeps MiServerError's (message, details).
# =============================================================================

# --- Feature 31: weight attachment and the step barrier ----------------------------------


class AlreadyAttachedError(MiServerError):
    """An operation refused because an attachment (active or stale) holds the weights.

    On `/v1` it answers the auto-load refusal: 409 `invalid_request_error`, the caller must
    wait for the trainer to detach or ask an operator to clear a stale attachment.
    """

    code = "ALREADY_ATTACHED"
    status_code = 409

    @classmethod
    def for_attachment(
        cls,
        *,
        role: str,
        label: str,
        state: str,
        attached_at: str,
        operation: str,
    ) -> "AlreadyAttachedError":
        """The refusal for `operation` while `label` (role `role`) holds an attachment."""
        return cls(
            f"The resident weights are attached by '{label}' ({role}, {state}) since "
            f"{attached_at}; {operation} refused until it detaches.",
            details={
                "role": role,
                "label": label,
                "state": state,
                "attached_at": attached_at,
                "operation": operation,
            },
        )


class NotAttachableError(MiServerError):
    """The resident model cannot be attached. `details.reason` is one of `gguf`, `quantized`,
    `dtype`, `not_on_gpu`, `continuous_batching_running`, `allocator` (not an attachable load,
    addendum D-03), `concurrency` (more than one admission slot, D-04), `model_transition`
    (a load, an unload or an internal write is in progress) or `weights_writing` (a commit left
    open for the watchdog by clear-stale, D-40); `details.parameter` names the first offending
    tensor where one exists."""

    code = "NOT_ATTACHABLE"
    status_code = 400

    @classmethod
    def for_reason(cls, reason: str, parameter: Optional[str] = None) -> "NotAttachableError":
        message = f"The resident model cannot be attached: {reason}"
        if parameter:
            message += f" (first offending parameter: {parameter})"
        details: dict[str, Any] = {"reason": reason}
        if parameter:
            details["parameter"] = parameter
        return cls(message + ".", details=details)


class WeightsNotCleanError(MiServerError):
    """An operation that needs `weights_state == clean` (a save, a pause, an internal write)
    found a commit open (`writing`) or the weights `torn`. `details.weights_state` says which."""

    code = "WEIGHTS_NOT_CLEAN"
    status_code = 409


class WeightsTornError(MiServerError):
    """The resident weights were left mid-write and are not served (R-01.23).

    503 everywhere, with `Retry-After: RETRY_AFTER_WEIGHTS_TORN_S`: a late `commit-end` from
    the writer, or a weights load, restores serving.
    """

    code = "WEIGHTS_TORN"
    status_code = 503


class WeightsUnsavedError(MiServerError):
    """A `/v1` auto-load refused because the resident weights carry commits not saved to a
    checkpoint (addendum D-45, review R2-A F-A).

    "Unsaved" is derived, never stored: the barrier's `steps_since_load` minus the resident
    identity's `commits_at_identity` (a save sets that to the counter at the save; a load resets
    the counter). Swapping the model out would discard those commits on the strength of a name a
    client typed, so the auto-load is refused until a save records them or an explicit operator
    load (`POST /api/weights/load`, the management load) replaces them. `details`: `operation`,
    `resident` (the served name), `resident_model_id`, `unsaved_commits`, `requested_model`,
    `requested_model_id`, `recovery`.
    """

    code = "WEIGHTS_UNSAVED"
    status_code = 409


class WeightsUnauthorizedError(MiServerError):
    """A gated weights call without a valid bearer token. `details.reason`: `missing`,
    `invalid_token`, `no_tokens_configured` or `tokens_malformed`. Never names the token."""

    code = "WEIGHTS_UNAUTHORIZED"
    status_code = 401
    headers = {"WWW-Authenticate": "Bearer"}

    #: Appended to the `no_tokens_configured` message on an adapter route (addendum D-07): an
    #: operator serving adapters may run no trainer at all, and still needs a token.
    ADAPTER_NO_TOKENS_GUIDANCE = (
        "Serving an adapter needs an operator token even with no trainer; see the configuration "
        "reference (WEIGHTS_TOKENS, manual/docs/reference/configuration.md)."
    )

    @classmethod
    def for_reason(
        cls, reason: str, operation: Optional[str] = None
    ) -> "WeightsUnauthorizedError":
        """The refusal for `reason`. `operation` (the route name, e.g. `adapter/load`) makes the
        `no_tokens_configured` guidance specific to the call that was refused."""
        messages = {
            "missing": "This weights operation needs an 'Authorization: Bearer <token>' header.",
            "invalid_token": "The bearer token is not one this deployment accepts.",
            "no_tokens_configured": (
                "No weights tokens are configured (WEIGHTS_TOKENS is empty), so every gated "
                "weights operation is refused. An operator must configure a trainer or "
                "operator token."
            ),
            "tokens_malformed": (
                "WEIGHTS_TOKENS is malformed, so every gated weights operation is refused. "
                "The server log names the faulty entry."
            ),
        }
        message = messages.get(reason, "Unauthorized.")
        details: dict[str, Any] = {"reason": reason}
        if (
            reason == "no_tokens_configured"
            and isinstance(operation, str)
            and operation.startswith("adapter/")
        ):
            message = f"{message} {cls.ADAPTER_NO_TOKENS_GUIDANCE}"
            # Also on its own: the management handler replaces `message` with the code's generic
            # sentence (`error_messages.ERROR_MESSAGES`), keeping this one only as
            # `technical_message`; `details` reaches the client whole.
            details["guidance"] = cls.ADAPTER_NO_TOKENS_GUIDANCE
        return cls(message, details=details)


class WeightsForbiddenError(MiServerError):
    """A valid token whose role may not perform this call (`details.required_roles`)."""

    code = "WEIGHTS_FORBIDDEN"
    status_code = 403

    @classmethod
    def for_roles(cls, role: str, required: tuple[str, ...]) -> "WeightsForbiddenError":
        return cls(
            f"A '{role}' token may not perform this weights operation; it needs one of: "
            f"{', '.join(required)}.",
            details={"role": role, "required_roles": list(required)},
        )


class NotAttachmentHolderError(MiServerError):
    """A holder-only call whose `X-miLLM-Attachment` is missing or names another attachment,
    or whose token label is not the label that attached."""

    code = "NOT_ATTACHMENT_HOLDER"
    status_code = 403


class NotAttachedError(MiServerError):
    """A holder-only call while nothing is attached."""

    code = "NOT_ATTACHED"
    status_code = 409


class NotQuiescedError(MiServerError):
    """`commit-begin` while the barrier is serving (or the holder's quiesce has not returned),
    or `resume` while the holder's quiesce is still draining in-flight work (addendum D-39,
    `details.reason` `quiesce_in_progress`). A `resume` while serving is a no-op, not this."""

    code = "NOT_QUIESCED"
    status_code = 409


class AlreadyQuiescedError(MiServerError):
    """`quiesce` while the barrier already holds."""

    code = "ALREADY_QUIESCED"
    status_code = 409


class NoOpenCommitError(MiServerError):
    """`commit-end` with no commit open. A `commit-end` from someone other than the commit's
    owner is refused `NOT_ATTACHMENT_HOLDER` instead (FR-31.12.2)."""

    code = "NO_OPEN_COMMIT"
    status_code = 409


class AttachmentNotStaleError(MiServerError):
    """`clear-stale` against an attachment whose heartbeat is current."""

    code = "ATTACHMENT_NOT_STALE"
    status_code = 409


class PauseInProgressError(MiServerError):
    """A serving pause (a save snapshot, an adapter load or unload) is in progress, so a
    `commit-begin`, a second pause or a concurrent save is refused. `details.operation` names
    the pause. Renamed from SAVE_IN_PROGRESS (addendum D-06); a 409, so no `Retry-After`."""

    code = "PAUSE_IN_PROGRESS"
    status_code = 409

    @classmethod
    def for_operation(cls, active: str, refused: str) -> "PauseInProgressError":
        return cls(
            f"A serving pause for '{active}' is in progress; {refused} refused. Retry once "
            "it finishes.",
            details={"operation": active, "refused_operation": refused},
        )


class WeightsBarrierUnavailableError(MiServerError):
    """The step barrier cannot hold serving, so a pause or internal write is refused.

    `details.reason`: `cbm` (the continuous batching manager generates without the admission
    slot, addendum D-13) or `concurrency` (more than one admission slot, D-04). Both are
    deployment settings; a retry does not help.
    """

    code = "BARRIER_UNAVAILABLE"
    status_code = 409

    @classmethod
    def for_reason(cls, reason: str, operation: str) -> "WeightsBarrierUnavailableError":
        why = {
            "cbm": "continuous batching is enabled (ENABLE_CONTINUOUS_BATCHING) and generates "
            "without the admission slot",
            "concurrency": "MAX_CONCURRENT_REQUESTS is above 1, so holding one slot stops "
            "nothing",
        }.get(reason, reason)
        return cls(
            f"{operation} refused: the weights barrier cannot pause serving because {why}.",
            details={"reason": reason, "operation": operation},
        )


# --- Feature 32: checkpoints, load and lineage --------------------------------------------


class InvalidRunIdError(MiServerError):
    """A `run_id` outside the save rule (strict) or the load rule (safe segment), or too long
    for the carrier row's name (addendum D-22). `details`: `run_id`, `pattern`."""

    code = "INVALID_RUN_ID"
    status_code = 400


class ManifestFieldNotCallersError(MiServerError):
    """A save named manifest fields the writer owns (`details.fields`)."""

    code = "MANIFEST_FIELD_NOT_CALLERS"
    status_code = 400


class InvalidManifestError(MiServerError):
    """A checkpoint manifest that fails the vendored schema (`details.errors[]` with
    `json_path` and `message`), or, with `details.reason = "schema_ownership"`, any 032 save or
    load while the vendored schema itself has a field whose owner cannot be derived (D-35)."""

    code = "INVALID_MANIFEST"
    status_code = 400


class CheckpointExistsError(MiServerError):
    """The step directory already exists (`details.path`, relative to the root)."""

    code = "CHECKPOINT_EXISTS"
    status_code = 409


class CheckpointAmbiguousError(MiServerError):
    """A `run_id` present under more than one checkpoint root (addendum D-21); `details.roots`."""

    code = "CHECKPOINT_AMBIGUOUS"
    status_code = 409


class InsufficientStorageError(MiServerError):
    """Free disk below the checkpoint estimate times the headroom factor (`details`:
    `need_bytes`, `free_bytes`, `factor`), refused before quiescing."""

    code = "INSUFFICIENT_STORAGE"
    status_code = 507


class CheckpointWriteFailedError(MiServerError):
    """Writing a checkpoint failed after the snapshot (`details`: `stage`, `error`)."""

    code = "CHECKPOINT_WRITE_FAILED"
    status_code = 500


class InvalidCheckpointPathError(MiServerError):
    """A checkpoint path resolving outside every checkpoint root. `details.input` is what the
    caller sent, never the resolved outside path."""

    code = "INVALID_CHECKPOINT_PATH"
    status_code = 400


class CheckpointNotFoundError(MiServerError):
    """No checkpoint by that name or path (`details.name` or `details.path`)."""

    code = "CHECKPOINT_NOT_FOUND"
    status_code = 404


class CheckpointHashMismatchError(MiServerError):
    """The weights file's SHA-256 differs from the manifest (`expected`, `actual`) or changed
    after hashing (`changed_since_hash: true`). Refused before any write."""

    code = "CHECKPOINT_HASH_MISMATCH"
    status_code = 422


class CheckpointNotLoadableError(MiServerError):
    """A verified checkpoint miServer will not load as it stands. `details.reason`: `dtype` (weights
    not 16-bit, never cast silently, addendum D-25) or `remote_code` (a config with `auto_map`
    and no operator `trust_remote_code: true`, D-23)."""

    code = "CHECKPOINT_NOT_LOADABLE"
    status_code = 400


class WeightsLoadFailedError(MiServerError):
    """A weights load failed after its first write: the weights are `torn` (`details`:
    `stage`, `error`, `weights_state`)."""

    code = "WEIGHTS_LOAD_FAILED"
    status_code = 500


class NotInstantiableError(MiServerError):
    """Instantiate refused (`details.reason`). Instantiate is DEFERRED (addendum scope); the
    class exists so the code is reserved and mapped."""

    code = "NOT_INSTANTIABLE"
    status_code = 400


class ModelNameTakenError(MiServerError):
    """A carrier row's name is held by another row (`details.name`)."""

    code = "MODEL_NAME_TAKEN"
    status_code = 409


class LocalPathRegisteredError(MiServerError):
    """A checkpoint directory already registered as a plain LOCAL model row (addendum D-26):
    delete or re-register that row (`details.model_id`). Without it `uq_local_path` would 500."""

    code = "LOCAL_PATH_REGISTERED"
    status_code = 409


class LoadThroughWeightsApiError(MiServerError):
    """A weights-origin row named by the management load or `/v1`; it loads only through
    `POST /api/weights/load`, which verifies its hash (`details`: `model_id`,
    `weights_origin`)."""

    code = "LOAD_THROUGH_WEIGHTS_API"
    status_code = 409


# --- Feature 33: adapter serving ------------------------------------------------------------


class AdapterNotServableError(MiServerError):
    """The resident model cannot serve an adapter. `details.reason`: `engine`, `quantization`
    or `cbm` (continuous batching enabled, addendum D-13)."""

    code = "ADAPTER_NOT_SERVABLE"
    status_code = 400


class AdapterInvalidError(MiServerError):
    """The adapter directory or its weights file is unusable. `details.reason`:

    - the path: `bad_path`, `not_found`, `outside_root`, `ambiguous` (in more than one root);
    - a file: `missing_file`, `not_regular_file`, `unreadable` (cannot be opened, not
      safetensors, or an OS error while preparing — `details.error` names the exception type),
      `too_large` (above the bound the targets' shapes allow, or grew while read);
    - the tensors (from `adapter_hooks`, with `offenders` and `first`): `unsupported_tensor` (a
      key that is not LoRA's A or B), `dtype`, `non_finite`, `empty`, `scaling`.

    The path is never echoed beyond the root."""

    code = "ADAPTER_INVALID"
    status_code = 400


class AdapterManifestInvalidError(MiServerError):
    """`adapter_manifest.json` fails the vendored schema; each failing field is named."""

    code = "ADAPTER_MANIFEST_INVALID"
    status_code = 400


class AdapterHashMismatchError(MiServerError):
    """The adapter weights' SHA-256 differs from the manifest (`expected`, `actual`)."""

    code = "ADAPTER_HASH_MISMATCH"
    status_code = 400


class AdapterBaseMismatchError(MiServerError):
    """The manifest names another base (name or manifest hash); both identities in `details`."""

    code = "ADAPTER_BASE_MISMATCH"
    status_code = 400


class AdapterShapeMismatchError(MiServerError):
    """The adapter does not fit the resident model. `details.reason`: `rank`, `shape`,
    `missing_module`, `unsupported_module` (not an unquantized `nn.Linear`),
    `fused_by_transformers`, `incomplete_pair`, `duplicate_target`, `invalid_target_entry`,
    `target_not_declared`, `target_unused` (a `target_modules` entry, or the whole list, matches
    no module). `details.offenders` lists every offender and `details.first` the first; a tensor
    outside LoRA's A and B is `ADAPTER_INVALID` (`unsupported_tensor`), not this."""

    code = "ADAPTER_SHAPE_MISMATCH"
    status_code = 400


class AdapterSchemaNotVendoredError(MiServerError):
    """The adapter manifest schema is not vendored, so every load is refused."""

    code = "ADAPTER_SCHEMA_NOT_VENDORED"
    status_code = 409


class AdapterAlreadyLoadedError(MiServerError):
    """Another adapter is applied (`details` name it); unload it first."""

    code = "ADAPTER_ALREADY_LOADED"
    status_code = 409


class NoAdapterLoadedError(MiServerError):
    """Adapter unload with nothing applied."""

    code = "NO_ADAPTER_LOADED"
    status_code = 409


class AdapterBaseChangedError(MiServerError):
    """The base was replaced between verification and the pause; nothing was installed."""

    code = "ADAPTER_BASE_CHANGED"
    status_code = 409


class AdapterInstallFailedError(MiServerError):
    """Nothing was installed. `details.reason`: `install_failed` (a hook install failed partway;
    every installed hook was removed) or `prepare_failed` (an unexpected torch / safetensors
    error while placing the tensors, before the pause). `details.error` names the exception
    type, never its message."""

    code = "ADAPTER_INSTALL_FAILED"
    status_code = 500


class AdapterAppliedError(MiServerError):
    """An operation that compares against the base (probe parity) refused while an adapter is
    applied (addendum D-14); `details.adapter` names it."""

    code = "ADAPTER_APPLIED"
    status_code = 409


# =============================================================================
# Approval queue (ENH-008 D1). Lower-case codes: the same spelling as the sibling apps'
# approval queues (miForge, miDataworks), so one agent contract reads all three.
# =============================================================================


class ApprovalNotFoundError(MiServerError):
    """No approval request has that id."""

    code = "approval_not_found"
    status_code = 404
    message_is_client_safe = True
    next_tool = next_tools.LIST_APPROVALS


class ApprovalNotPendingError(MiServerError):
    """The request was already decided (or is running); only a pending request can be decided."""

    code = "approval_not_pending"
    status_code = 409
    message_is_client_safe = True
    next_tool = next_tools.GET_APPROVAL_STATUS


class ApprovalExpiredError(MiServerError):
    """The request expired before anyone decided it; it will never run."""

    code = "approval_expired"
    status_code = 409
    message_is_client_safe = True
    next_tool = next_tools.GET_APPROVAL_STATUS


class ApprovalTamperedError(MiServerError):
    """The stored request no longer matches the digest taken when it was made; it will not run."""

    code = "approval_tampered"
    status_code = 409
    message_is_client_safe = True
    next_tool = next_tools.GET_APPROVAL_STATUS


class ApprovalOperatorOnlyError(MiServerError):
    """An agent tried to approve or reject (OSD-56): only the operator decides."""

    code = "approval_operator_only"
    status_code = 403
    message_is_client_safe = True


class SettingsOperatorOnlyError(MiServerError):
    """ENH-014 PW1 (BRD D1, FPRD FR-19 and FR-23): an agent sent a settings write only the operator may make: saving
    or clearing the Hugging Face token, or an environment setting that keeps users' text or recorded events longer,
    turns transcripts on, or changes an approval or sandbox limit. Nothing was read or changed."""

    code = "settings_operator_only"
    status_code = 403
    message_is_client_safe = True


class HfTokenFromAgentError(MiServerError):
    """ENH-014 PW1 (BRD D1, FPRD FR-21): an agent's request carried a Hugging Face token. No credential reaches
    miServer through an agent; miServer uses the token saved on its Settings page. Nothing was sent to the Hub."""

    code = "hf_token_from_agent"
    status_code = 403
    message_is_client_safe = True


class ApprovalExecutorMissingError(MiServerError):
    """The stored request names a route this server no longer serves."""

    code = "approval_executor_missing"
    status_code = 409
    message_is_client_safe = True


class ApprovalBatchRefusedError(MiServerError):
    """``POST /api/approvals/approve-batch`` named an id that is not a waiting request of the
    batch's kind (ENH-006 D79 settings, D81 code rules). ``details.refused`` names each one and
    why; NOTHING in the batch was approved."""

    code = "approval_batch_refused"
    status_code = 409
    message_is_client_safe = True
    next_tool = next_tools.LIST_APPROVALS


# =============================================================================
# J-Lens (ENH-016, 046 FTDD §6.10; IC-046-4: real HTTP statuses, never the circuit-era envelope 200).
#
# 047 and 048 raise JLensUngatedError, JLensNoGoError and JLensLensStaleError too. Every message is
# composed by miServer (no wrapped exception text), so each is client-safe. `next_tool` hints that
# name the `miserver_*jlens*` tools wait for 046-2 (miWorkbench registers those tools first; FTASKS 12.1).
# =============================================================================


class JLensError(MiServerError):
    """Base of the J-Lens refusals; never raised itself."""

    message_is_client_safe = True


class JLensNotFoundError(JLensError):
    """No J-Lens row has this id."""

    code = "JLENS_NOT_FOUND"
    status_code = 404


class JLensPathOutsideRootError(JLensError):
    """A local import named a path that does not resolve under `JLENS_ROOT` (symlinks followed)."""

    code = "JLENS_PATH_OUTSIDE_ROOT"
    status_code = 400


class JLensUnsafeFileError(JLensError):
    """The file is not a weights-only zip archive within its size bound. `details.reason` is one of
    `legacy_pickle_format`, `expansion`, `weights_only_refused`. Nothing in it was executed."""

    code = "JLENS_UNSAFE_FILE"
    status_code = 422


class JLensSha256MismatchError(JLensError):
    """The bytes received are not the bytes named (`details.expected`, `details.actual`)."""

    code = "JLENS_SHA256_MISMATCH"
    status_code = 422


class JLensValidationFailedError(JLensError):
    """A validation class failed; `details.class` names it and `details.detail` says why."""

    code = "JLENS_VALIDATION_FAILED"
    status_code = 422


class JLensRecipeUnsupportedError(JLensError):
    """ENH-018 049 (FR-049.19, F-19): the lens's `recipe.aggregation` is one miServer does not mount (only `mean` and
    `median`); `details.aggregation` names it."""

    code = "JLENS_RECIPE_UNSUPPORTED"
    status_code = 422


class JLensIdentityMismatchError(JLensError):
    """The lens was fitted on weights other than the served ones; `details.mismatches` lists every field."""

    code = "JLENS_IDENTITY_MISMATCH"
    status_code = 409


class JLensNotBaseWeightsError(JLensError):
    """The served weights are not the base the lens was fitted on (a checkpoint, an adapter, a commit
    since load, a checkpoint-origin lens; D46)."""

    code = "JLENS_NOT_BASE_WEIGHTS"
    status_code = 409


class JLensUngatedError(JLensError):
    """The lens's gate blocks this use (no record, or a record for another digest) and no override stands."""

    code = "JLENS_UNGATED"
    status_code = 409
    next_tool = next_tools.REQUEST_JLENS_UNGATED_OVERRIDE


class JLensNoGoError(JLensError):
    """miWorkbench's gate decided NO-GO for this lens and no override stands."""

    code = "JLENS_NO_GO"
    status_code = 409
    next_tool = next_tools.REQUEST_JLENS_UNGATED_OVERRIDE


class JLensEngineUnsupportedError(JLensError):
    """The resident engine exposes no module tree to read a lens through (llama.cpp)."""

    code = "JLENS_ENGINE_UNSUPPORTED"
    status_code = 400


class JLensNotMountedError(JLensError):
    """The lens is not mounted (or its file changed and it was unmounted; `details.reason`)."""

    code = "JLENS_NOT_MOUNTED"
    status_code = 409
    next_tool = next_tools.MOUNT_JLENS_LENS


class JLensInUseError(JLensError):
    """The lens has uses (`details.uses`); an agent may not unmount or delete it under them."""

    code = "JLENS_IN_USE"
    status_code = 409


class JLensLensStaleError(JLensError):
    """The served weights changed after the lens was mounted (`details.stale_reason`)."""

    code = "JLENS_LENS_STALE"
    status_code = 409
    next_tool = next_tools.MOUNT_JLENS_LENS


class JLensOverrideNotNeededError(JLensError):
    """The lens's gate already opens use (`go` or `go_at_larger_scale`); no override is recorded."""

    code = "JLENS_OVERRIDE_NOT_NEEDED"
    status_code = 409


class JLensOverrideNotFoundError(JLensError):
    """No standing override for this lens and use class."""

    code = "JLENS_OVERRIDE_NOT_FOUND"
    status_code = 404


class JLensLayerNotFittedError(JLensError):
    """A `jacobian` readout named a layer the lens has no matrix for (`details.layers`, `details.fitted`)."""

    code = "JLENS_LAYER_NOT_FITTED"
    status_code = 400


class JLensFinalNormUnresolvedError(JLensError):
    """The served model exposes no final norm the readout can apply; there is no fallback."""

    code = "JLENS_FINAL_NORM_UNRESOLVED"
    status_code = 409


class JLensImportSourceError(JLensError):
    """An import must name exactly one source: `hub`, `local_path` or `handoff`."""

    code = "JLENS_IMPORT_SOURCE"
    status_code = 400


class JLensReadoutInputError(JLensError):
    """A readout must carry exactly one of `text` and `token_ids`, each id inside the vocabulary."""

    code = "JLENS_READOUT_INPUT"
    status_code = 400


# --- 047: watchlists (FR-047.2, FR-047.3) -----------------------------------------------------------------------


class WatchlistUnscorableError(JLensError):
    """A watchlist entry cannot be scored as miWorkbench scored it. `details.missing` names every absent field by its
    handoff name; `details.unsupported` a value the definition does not admit; `details.mismatch` two fields that must
    agree; `details.invalid` a field present with a value outside its contract."""

    code = "WATCHLIST_UNSCORABLE"
    status_code = 422


class WatchlistDefinitionUnknownError(JLensError):
    """The entry names a scoring definition miServer's registry does not hold (`details.definition_id`,
    `details.known`)."""

    code = "WATCHLIST_DEFINITION_UNKNOWN"
    status_code = 422


class WatchlistNotFoundError(JLensError):
    """No watchlist has this id."""

    code = "WATCHLIST_NOT_FOUND"
    status_code = 404


class WatchEventNotFoundError(JLensError):
    """No recorded watch result has this event id (it was never recorded, or retention or a clear removed it)."""

    code = "WATCH_EVENT_NOT_FOUND"
    status_code = 404


class WatchlistConflictError(JLensError):
    """The import collides with a stored watchlist: the same entry bytes (`details.reason: "same_entry"`, any
    `on_conflict`), or the same name under `on_conflict=fail` (`details.reason: "name"`). `details.existing_id` names it."""

    code = "WATCHLIST_CONFLICT"
    status_code = 409


# --- 047: arming (FR-047.5, FR-047.8) ---------------------------------------------------------------------------


class WatchlistOverBudgetError(JLensError):
    """Arming this watchlist would take the armed readers (probes and watchlists) past the shared per-pass budget
    (FR-047.5, FR-047.14), or its cost could not be measured. `details.gate: "budget"`, `details.reason`
    (`jlens_over_budget` or `measurement_failed`), `details.half` (`decode`, `prefill` or both), `projected`,
    `budget`."""

    code = "WATCHLIST_OVER_BUDGET"
    status_code = 409
    next_tool = next_tools.DISARM_WATCHLIST


class WatchlistParityFailedError(JLensError):
    """The served model does not reproduce the watchlist's test vectors within their own absolute tolerance
    (FR-047.8). `details.worst` names the vector (`prompt_index`) and the concept (`concept_index`); `details.report`
    is the full report."""

    code = "WATCHLIST_PARITY_FAILED"
    status_code = 409
# ENH-016 048 (FTID §12): J-Lens intervention profiles.
def _deactivate_hint(kind: Any) -> dict[str, str]:
    """The incumbent's deactivate tool as `error.next` (048 9.1). Each value is a `next_tool=` keyword so both hint
    walkers (miServer's `test_next_tools.py`, miWorkbench's `miserver_hints.source_hints`) read it statically."""
    if kind == "jlens_profile":
        return dict(next_tool=next_tools.DEACTIVATE_JLENS_PROFILE)
    if kind == "circuit":
        return dict(next_tool=next_tools.DEACTIVATE_CIRCUIT)
    if kind == "profile":
        return dict(next_tool=next_tools.DEACTIVATE_PROFILE)
    if kind == "cluster":  # an active cluster-definition profile row; its id is the cluster id
        return dict(next_tool=next_tools.DEACTIVATE_CLUSTER)
    return {}  # manual steering, or no holder named: no single tool resolves it


class JLensLayerContentionError(JLensError):
    """A layer is wanted by two holders and one of them is a J-Lens intervention profile (FR-048.11, FR-048.12).

    NEVER overridable: the circuit overlap override (`allow_layer_overlap`) does not compose onto a J-Lens hold,
    and a J-Lens profile composes onto nothing. `details` carries `contended_layers`, `incumbent {kind, id, name}`
    (the first holder), `all_incumbents` (every holder of either kind with its layers), `requested {kind, id, name}`
    and `overridable: false`.
    """

    code = "JLENS_LAYER_CONTENTION"
    status_code = 409

    def __init__(
        self,
        *,
        contended_layers: Any,
        incumbents: Any,
        requested: Optional[dict[str, Any]] = None,
        detail: Optional[str] = None,
    ) -> None:
        layers = sorted(int(x) for x in (contended_layers or []))
        all_incumbents = [dict(i) for i in (incumbents or [])]
        first = all_incumbents[0] if all_incumbents else None
        if first:
            label = {"jlens_profile": "J-Lens profile", "circuit": "circuit", "profile": "SAE profile",
                     "manual": "manual steering"}.get(first.get("kind"), str(first.get("kind")))
            who = f"{label} '{first.get('name') or first.get('id')}'"
            if first.get("id") and first.get("name"):
                who += f" ({first['id']})"
        else:
            who = "another holder"
        message = (
            f"Layers {layers} are already held by {who}. A J-Lens intervention profile never shares a layer, "
            "and this cannot be overridden: deactivate the holder, or use other layers."
        )
        if detail:
            message += f" ({detail})"
        super().__init__(
            message,
            {
                "contended_layers": layers,
                "incumbent": ({k: first.get(k) for k in ("kind", "id", "name")} if first else None),
                "all_incumbents": all_incumbents,
                "requested": requested,
                "overridable": False,
            },
            **_deactivate_hint(first.get("kind") if first else None),
        )


class JLensProfileNotFoundError(JLensError):
    """No J-Lens intervention profile has this id (FR-048.20)."""

    code = "JLENS_PROFILE_NOT_FOUND"
    status_code = 404


class JLensPrimitiveUnsupportedError(JLensError):
    """A profile names a primitive miServer does not serve (FR-048.1). `dynamic_topk_ablation` is named as out of scope
    (BRD §8); `details.served` lists the four."""

    code = "JLENS_PRIMITIVE_UNSUPPORTED"
    status_code = 422


class JLensDirectionBasisUnsupportedError(JLensError):
    """A direction's basis is not one of the two miServer recomputes, its vector count does not fit its basis
    (`reason: "vector_count"`), the directions disagree on `positions` (`reason: "positions_disagree"`), or the served
    model has no output embedding to recompute from (FR-048.1, FR-048.3; R8-final)."""

    code = "JLENS_DIRECTION_BASIS_UNSUPPORTED"
    status_code = 422


class JLensDirectionMismatchError(JLensError):
    """A carried direction differs from miServer's recomputation below the profile's `direction_tolerance.min`, or its
    bytes do not hash to its stated SHA-256 (`reason: "sha256"`). Names the token, the layer and the basis."""

    code = "JLENS_DIRECTION_MISMATCH"
    status_code = 422


class JLensSwapDirectionsTooSimilarError(JLensError):
    """A coordinate swap pair whose carried unit vectors have |cosine| above `MAX_SWAP_COSINE` (FR-048.1)."""

    code = "JLENS_SWAP_DIRECTIONS_TOO_SIMILAR"
    status_code = 422


class JLensLayerBudgetError(JLensError):
    """A profile wants more layers than the budget (the fitted layers of the lens's workspace band when it carries a band
    report, else `max(1, n_layers // 4)` of the served model) and the activation did not carry
    `acknowledge_layer_budget: true` (FR-048.10, ENH-016 B2). Names the requested count, the budget and its source."""

    code = "JLENS_LAYER_BUDGET"
    status_code = 422
    next_tool = next_tools.ACTIVATE_JLENS_PROFILE


class JLensWriteScopeUnsupportedError(JLensError):
    """A profile's `write` scope cannot be served (2026-12-19): an unknown scope, a primitive that is not linear (write
    scope serves `projective_ablation` and `coordinate_swap`, the forms that fold into a matrix), or a block whose two
    write matrices cannot be found from the loaded module tree (`details.reason`: `unknown_scope`, `primitive`,
    `write_points_unresolved`, `no_hidden_size`)."""

    code = "JLENS_WRITE_SCOPE_UNSUPPORTED"
    status_code = 422


class JLensProfileActiveError(JLensError):
    """A profile's scope was set while it is active (2026-12-19): deactivate it first."""

    code = "JLENS_PROFILE_ACTIVE"
    status_code = 409
    next_tool = next_tools.DEACTIVATE_JLENS_PROFILE


class JLensHubIndexInvalidError(JLensError):
    """A Hub document import (2026-12-18, Hub profiles): the path holds no readable `documents-index.json`, the index
    is not a `miworkbench.jlens-hub-documents/v1` document, or it does not list the file named (`details.reason`)."""

    code = "JLENS_HUB_INDEX_INVALID"
    status_code = 422


class JLensHubLensNotHeldError(JLensError):
    """A Hub document binds a lens (`details.lens_sha256`, the shipped digest) that miServer has not imported, or
    whose import has not finished. Import that lens first (`miserver_import_jlens_lens` with the same repo and path)."""

    code = "JLENS_HUB_LENS_NOT_HELD"
    status_code = 409
    next_tool = next_tools.IMPORT_JLENS_LENS


# ── 056 Barrier Steering Runtime (FTDD §5, IC-056-13) ───────────────────────────────────────────────────────────
# Every refusal carries `details.fix` and `details.next` (the MCP tool that resolves it). Only
# `BarrierSteerFailedError` can reach an OpenAI route (`api/routes/openai/errors.py`).


class BarrierSteerError(MiServerError):
    """056: base of the barrier-steering refusals. Each class's `next_tool` is its fix's tool (FR-056.46, 11.1); a raise
    site overrides it only where the fix differs (gate 8's `part`), as a `next_tool=` keyword both hint walkers read.
    SCOPE_UNDEFINED (the build's scope rule) and FAILED (a `/v1` 503, which never carries `error.next`) have none."""

    code = "BARRIER_STEER_ERROR"
    status_code = 409
    message_is_client_safe = True


class BarrierSteerDisabledError(BarrierSteerError):
    """FR-056.1: `BARRIER_STEERING_ENABLED` is false; arming to steer is refused."""

    code = "BARRIER_STEER_DISABLED"
    status_code = 409
    next_tool = next_tools.SET_ENVIRONMENT


class BarrierSteerScopeUndefinedError(BarrierSteerError):
    """D28 gate 1a (FR-056.5): the scope rule is not enforced in this build (`SCOPE_ENFORCED` false)."""

    code = "BARRIER_STEER_SCOPE_UNDEFINED"
    status_code = 409


class BarrierSteerNotSteerableError(BarrierSteerError):
    """FR-056.5: the probe is not a steerable barrier (not `barrier_mlp`, or a non-C¹ activation)."""

    code = "BARRIER_STEER_NOT_STEERABLE"
    status_code = 409
    next_tool = next_tools.ARM_PROBE


class BarrierSteerAcceptanceMissingError(BarrierSteerError):
    """FR-056.5: the definition carries no steering acceptance."""

    code = "BARRIER_STEER_ACCEPTANCE_MISSING"
    status_code = 409
    next_tool = next_tools.START_BARRIER_ACCEPTANCE


class BarrierSteerAcceptanceStaleError(BarrierSteerError):
    """FR-056.5: the acceptance names another model identity or head."""

    code = "BARRIER_STEER_ACCEPTANCE_STALE"
    status_code = 409
    next_tool = next_tools.START_BARRIER_ACCEPTANCE


class BarrierSteerAlphaOutOfRangeError(BarrierSteerError):
    """FR-056.5 / PD-056-T10: α outside (0, 1] or outside the definition's range."""

    code = "BARRIER_STEER_ALPHA_OUT_OF_RANGE"
    status_code = 422
    next_tool = next_tools.ARM_BARRIER_STEERING


class BarrierSteerParityRequiredError(BarrierSteerError):
    """FR-056.5: no passing parity verdict at the current base epoch."""

    code = "BARRIER_STEER_PARITY_REQUIRED"
    status_code = 409
    next_tool = next_tools.PROBE_PARITY


class BarrierSteerCompositionMismatchError(BarrierSteerError):
    """FR-056.5: another barrier at the layer composes with a different κ, δ or merge rule."""

    code = "BARRIER_STEER_COMPOSITION_MISMATCH"
    status_code = 409
    next_tool = next_tools.BARRIER_STEERING_STATUS


class BarrierSteerLimitError(BarrierSteerError):
    """FR-056.5: `BARRIER_STEER_MAX_ARMED` or `BARRIER_STEER_MAX_CONSTRAINTS` would be exceeded."""

    code = "BARRIER_STEER_LIMIT"
    status_code = 409
    next_tool = next_tools.DISARM_BARRIER_STEERING


class BarrierSteerArmedError(BarrierSteerError):
    """FR-056.33: the probe is armed to steer; delete or re-import over its id is refused until disarmed."""

    code = "BARRIER_STEER_ARMED"
    status_code = 409
    next_tool = next_tools.DISARM_BARRIER_STEERING


class BarrierSteerFailedError(BarrierSteerError):
    """FR-056.27: fail mode `refuse` and the steering hook failed; the request answers 503 with no text."""

    code = "BARRIER_STEER_FAILED"
    status_code = 503
