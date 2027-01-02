"""
OpenAI API compatible schemas.

Provides Pydantic models for OpenAI-compatible API endpoints.
All schemas match the OpenAI API specification for client compatibility.

Key implementation notes:
1. Use Literal types for fixed string values
2. model_dump() replaces deprecated .dict()
3. model_dump_json() for SSE chunk serialization
4. Field() with ge/le for range validation
5. extra="allow" (Feature 25): unknown fields are ACCEPTED and kept in `model_extra`, so
   `miserver/api/request_policy.py` can report them (X-miLLM-Ignored-Fields) or, under
   X-miLLM-Strict, refuse them. They were `extra="ignore"`, which dropped them with no trace.
   Nothing in this package dumps a request object, so an extra never reaches generation
   (test_unused_fields_http pins that a message extra never reaches apply_chat_template).
"""

import math
from typing import Annotated, Any, ClassVar, Literal, Optional, Union

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from miserver.api.schemas.common import SAE_ID_MAX_LENGTH
from miserver.api.schemas.miserver_extension import MillmExtension, ReturnSaeActivations


# =============================================================================
# Message Types
# =============================================================================


class ChatMessage(BaseModel):
    """Chat message with role and content."""

    role: Literal["system", "user", "assistant", "tool", "function"]
    content: Optional[str] = None

    # Reasoning trace, separated from the answer. NOT an OpenAI field -- a
    # de-facto convention from DeepSeek, adopted by vLLM/SGLang, and what
    # Open WebUI renders as a collapsible "Thinking" section. Serialised only
    # when present (responses use exclude_none), so non-reasoning models and
    # older clients see exactly the payload they saw before.
    reasoning_content: Optional[str] = None

    #: Function calling (2026-10-28): an assistant turn's calls. In a request they are rendered
    #: into the template as history (arguments may be the JSON string OpenAI sends, or an object);
    #: in a response they are the calls the model made, `arguments` a JSON string. Omitted when
    #: absent, so a body without calls is byte-identical to before.
    tool_calls: Optional[list[dict[str, Any]]] = Field(
        default=None, exclude_if=lambda v: v is None
    )
    #: A `role: tool` message's answer to the call with this id.
    tool_call_id: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)

    # Extra fields (OpenAI clients send name, function_call, ...) are kept so the request
    # policy can REPORT them as messages[i].<key>; they are never passed to the template.
    model_config = {"extra": "allow"}

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _tool_calls_shape(cls, v: Any) -> Any:
        if v is None:
            return v
        if not isinstance(v, list):
            raise ValueError("tool_calls must be a list of calls")
        for call in v:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ValueError(
                    'each tool call needs {"type": "function", "function": {"name": ..., '
                    '"arguments": ...}}'
                )
        return v


# =============================================================================
# Structured output (Feature 25, FR-25.10)
# =============================================================================


class ResponseFormatText(BaseModel):
    """No constraint — the neutral value (FR-25.3.4)."""

    type: Literal["text"]
    model_config = {"extra": "forbid"}


class ResponseFormatJsonObject(BaseModel):
    """The output parses as one JSON object."""

    type: Literal["json_object"]
    model_config = {"extra": "forbid"}


class JsonSchemaSpec(BaseModel):
    """OpenAI's `json_schema` block. `strict: false` is accepted and the schema is STILL
    enforced (FR-25.10.4): enforcing more than asked is not a silent drop.

    `schema` is held as `schema_` because `schema` shadows a BaseModel attribute; requests are
    never dumped, so the alias only matters on input. Unknown keys are refused (`forbid`), so a
    misspelt field inside the block cannot be dropped silently.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    schema_: dict[str, Any] = Field(alias="schema")
    description: Optional[str] = None
    strict: Optional[bool] = None
    model_config = {"extra": "forbid", "populate_by_name": True}


class ResponseFormatJsonSchema(BaseModel):
    type: Literal["json_schema"]
    json_schema: JsonSchemaSpec
    model_config = {"extra": "forbid"}


ResponseFormat = Annotated[
    Union[ResponseFormatText, ResponseFormatJsonObject, ResponseFormatJsonSchema],
    Field(discriminator="type"),
]


# =============================================================================
# Request Schemas
# =============================================================================

#: Below this, dividing the logits by the temperature can overflow them; 0 means "no scaling".
MIN_SCORING_TEMPERATURE = 1e-3

# `user` is deliberately NOT declared on any request (T-57, FR-25.3.3b): nothing in miserver reads
# it, so it lands in `model_extra` and is reported as unused — and refused under X-miLLM-Strict.


#: The seed range (FR-25.13.1, 025_FTDD U7): 0 to 2**32-1 — fits torch and llama.cpp. Outside it
#: the request is refused, never wrapped or clamped.
SEED_MAX = 2**32 - 1

#: `max_tokens` when a request sends none (chat and completions; `GenerationConfig.from_request`
#: reads this, and the request policy compares `max_reasoning_tokens` with it).
DEFAULT_MAX_TOKENS = 512


def _reject_bool_seed(v: Any) -> Any:
    # bool is an int subclass: without this, `"seed": true` silently becomes seed 1.
    if isinstance(v, bool):
        raise ValueError("seed must be an integer")
    return v


def _reject_bool_max_time(v: Any) -> Any:
    """`max_time_s: true` is not one second."""
    if isinstance(v, bool):
        raise ValueError("max_time_s must be a number of seconds")
    return v


def _fold_max_completion_tokens(data: Any) -> Any:
    """`max_completion_tokens` is honoured AS `max_tokens` (T-58, FR-25.3.3a).

    Runs before field validation so every downstream reader — including the scoring check that
    requires max_tokens=1 — sees one number. Sent together with a DIFFERENT `max_tokens`, the
    request is refused naming both: picking one would silently drop the other.
    """
    if not isinstance(data, dict):
        return data
    mct = data.get("max_completion_tokens")
    if mct is None:
        return data
    mt = data.get("max_tokens")
    if mt is not None and mt != mct:
        raise ValueError(
            f"max_completion_tokens ({mct}) and max_tokens ({mt}) disagree; send one, or the "
            "same value in both"
        )
    if mt is None:
        data = dict(data)
        data["max_tokens"] = mct
    return data


# =============================================================================
# Inline steering (Feature 28, FR-28.1 / FR-28.2)
# =============================================================================


def _reject_bool_number(v: Any, name: str) -> Any:
    # bool is an int subclass: without this, `true` silently becomes 1 / 1.0.
    if isinstance(v, bool):
        raise ValueError(f"{name} must be a number, not a boolean")
    return v


class InlineSteeringFeature(BaseModel):
    """One `{index, strength}` of an inline set. A `strength` outside the steering range (±300) is refused at
    validation, before admission (ENH-018 049 FR-049.11, FTID T14); nothing is clamped, so the header's
    `clamped` is always 0."""

    index: int = Field(ge=0)
    strength: float

    # ⚠ forbid INSIDE `steering` (FTID ID5): a misspelt `strenght` must fail, not vanish — a
    # vanished strength is a request steered differently from what the client sent.
    model_config = {"extra": "forbid"}

    @field_validator("index", mode="before")
    @classmethod
    def _index_not_bool(cls, v: Any) -> Any:
        return _reject_bool_number(v, "steering.features[].index")

    @field_validator("strength", mode="before")
    @classmethod
    def _strength_not_bool(cls, v: Any) -> Any:
        return _reject_bool_number(v, "steering.features[].strength")

    @field_validator("strength")
    @classmethod
    def _strength_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("steering.features[].strength must be a finite number")
        from miserver.core.steering_range import STEERING_RANGE

        if abs(v) > STEERING_RANGE:
            raise ValueError(
                f"STEERING_STRENGTH_OUT_OF_RANGE: steering.features[].strength {v:g} is outside "
                f"±{STEERING_RANGE:g}; it is refused, never clamped")
        return v


class InlineSteering(BaseModel):
    """`steering: {sae_id?, features: [{index, strength}]}` (FR-28.1.1).

    `features: []` means EXPLICITLY UNSTEERED for this request, on every attached SAE (FR-28.2.2);
    an `sae_id` beside it is refused, because it suggests a scope the empty form does not have.
    """

    #: `SAE.id` is String(100) (`common.SAE_ID_MAX_LENGTH`).
    sae_id: Optional[str] = Field(default=None, min_length=1, max_length=SAE_ID_MAX_LENGTH)
    features: list[InlineSteeringFeature]

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _set_rules(self) -> "InlineSteering":
        seen: set[int] = set()
        for feature in self.features:
            if feature.index in seen:
                # A dictionary merge would keep one strength silently (FR-28.1.6).
                raise ValueError(
                    f"steering.features lists index {feature.index} more than once"
                )
            seen.add(feature.index)
        if not self.features and self.sae_id is not None:
            raise ValueError(
                "steering.sae_id cannot be sent with an empty features list: "
                "`steering: {\"features\": []}` unsteers every attached SAE"
            )
        return self


def is_empty_inline_set(value: Any) -> bool:
    """Exactly `steering: {"features": []}`: the explicitly unsteered set and nothing else
    (FR-28.2.2; its neutral value, FR-25.3.4, 2026-11-20).

    Read in two shapes: a parsed `InlineSteering` (chat and completions declare `steering`) and
    the raw JSON object an undeclared field arrives as (embeddings). Only the bare form counts:
    `sae_id` (even `null`) or any other key makes it something else, so a refused cell still
    refuses it.
    """
    if isinstance(value, InlineSteering):
        return value.model_fields_set == {"features"} and value.features == []
    if isinstance(value, dict):
        features = value.get("features")
        return set(value) == {"features"} and isinstance(features, list) and not features
    return False


def renders_tools(request: Any) -> bool:
    """Whether a chat request shows the model tools: `tools` sent (a non-empty list) and
    `tool_choice` not "none". A list, never mere truthiness: a request double's MagicMock
    attribute is not a tool list."""
    tools = getattr(request, "tools", None)
    return isinstance(tools, list) and bool(tools) and getattr(request, "tool_choice", None) != "none"


def carries_tool_history(messages: Any) -> bool:
    """Whether any message is a tool result or an assistant tool call."""
    return any(
        getattr(m, "role", None) == "tool" or getattr(m, "tool_calls", None)
        for m in (messages or [])
    )


def constrains_a_document(request: Any) -> bool:
    """Whether a request asks for a constrained document: `response_format` json_schema or
    json_object (`text` and absent are no constraint)."""
    fmt = getattr(request, "response_format", None)
    if fmt is None:
        return False
    kind = fmt.get("type") if isinstance(fmt, dict) else getattr(fmt, "type", None)
    return isinstance(kind, str) and kind != "text"


def llamacpp_renders_template_itself(request: Any) -> bool:
    """Whether miServer renders a GGUF chat request's prompt ITSELF (function calling on llama.cpp,
    2026-11-21) instead of handing role and content to llama-cpp-python's chat handler.

    True when the request shows tools or carries tool-call history: both must reach the model's
    own template (`miserver/services/llamacpp_tools.py`), which llama-cpp-python's handler would
    give neither the history nor a grammar that keeps the call well formed. Also true (structured
    thinking, 2026-11-21) for a constrained `response_format`: miServer must know whether the
    prompt opened a `<think>` block, so that the reasoning is generated freely and the grammar
    starts after `</think>`. On that path the template is rendered with the request's
    `chat_template_kwargs` too (so `enable_thinking` reaches it).

    THE ONE DERIVATION of that fact: the request policy reads it to decide whether
    `chat_template_kwargs` and the history fields are used, and the service reads it to route the
    request, so the report cannot say "ignored" about a field the path used, or the reverse.
    """
    return (getattr(type(request), "renders_own_prompt", False) is True  # an agent request, always (057)
            or renders_tools(request)
            or carries_tool_history(getattr(request, "messages", None))
            or constrains_a_document(request))


def _validate_steering_intensity_value(v: Any) -> Any:
    # Runs after Union coercion, so numeric strings ("1.5") are floats here.
    if isinstance(v, float) and not 0.0 <= v <= 2.0:
        raise ValueError("steering_intensity must be within [0, 2]")
    return v


def _steering_conflicts(request: Any) -> None:
    """`steering` with `profile` (FR-28.2.1) or with `steering_intensity` (T-78): refused,
    naming both fields, at schema validation — before admission and any auto-load."""
    if request.steering is None:
        return
    if request.profile is not None:
        raise ValueError(
            "'steering' and 'profile' are mutually exclusive: send an inline feature set or a "
            "saved profile, not both"
        )
    if request.steering_intensity is not None:
        raise ValueError(
            "'steering' and 'steering_intensity' cannot be combined: the dial scales a profile "
            "or circuit, and an inline set has no stored intensity to scale"
        )



class ChatToolFunction(BaseModel):
    """A function the model may call (OpenAI `tools[].function`)."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")
    description: Optional[str] = None
    #: A JSON Schema object, passed to the chat template as given.
    parameters: Optional[dict[str, Any]] = None
    strict: Optional[bool] = None

    model_config = {"extra": "allow"}


class ChatTool(BaseModel):
    """One entry of `tools` (function calling, 2026-10-28)."""

    type: Literal["function"] = "function"
    function: ChatToolFunction


class ToolChoiceFunctionName(BaseModel):
    name: str


class ToolChoiceFunction(BaseModel):
    """`tool_choice: {"type": "function", "function": {"name": ...}}`: call exactly this one."""

    type: Literal["function"] = "function"
    function: ToolChoiceFunctionName


class ChatCompletionRequest(BaseModel):
    """
    Chat completion request - OpenAI format.

    Supports all standard OpenAI chat completion parameters. Unknown fields are kept
    (extra="allow") and reported or refused by `miserver/api/request_policy.py`.
    """

    #: True on the agent endpoints' subclass (057): miServer renders every prompt of it on GGUF, tools or not.
    #: A class variable, so no request body can set it.
    renders_own_prompt: ClassVar[bool] = False

    model: str
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    #: OpenAI's newer name for `max_tokens`; folded into it (T-58).
    max_completion_tokens: Optional[int] = Field(default=None, gt=0)
    stop: Optional[Union[str, list[str]]] = None
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)

    # miServer extension - BATCHED generation.
    #
    # A list of additional conversations to generate alongside `messages`, in
    # ONE batched forward pass. The weights are read once and amortised across
    # the batch: measured 5.59x aggregate throughput at batch 8 on
    # gemma-4-12B-it (4.63 -> 25.90 tok/s), with GPU utilisation moving from
    # 29.7% to 51.5% mean. N independent concurrent requests do NOT achieve
    # this — each re-reads the full weights — which is why this is a batch
    # field and not a higher concurrency limit.
    #
    # A batch is still ONE request holding ONE queue slot, so
    # MAX_CONCURRENT_REQUESTS stays at 1 and the steering isolation it provides
    # is untouched. Steering applies uniformly to every row, which is correct
    # for a single request; sensing is refused for a batch (it cannot attribute
    # positions to a row) and says so in the log.
    #
    # Response carries one choice per conversation, `index` in input order:
    # index 0 is `messages`, index i is `extra_messages[i-1]`. Clients must
    # demultiplex on `index`, never on wire order.
    #
    # For clients: a server that predates this field ACCEPTS it and silently returns a
    # single choice (those servers were extra="ignore"). Since Feature 25 an unknown field is
    # reported in X-miLLM-Ignored-Fields (or refused under X-miLLM-Strict), and X-miLLM-Batch
    # remains the capability probe for this one.
    extra_messages: Optional[list[list[ChatMessage]]] = None

    # miServer extension - chat-template variables (the vLLM/SGLang convention).
    #
    # Forwarded verbatim as keyword arguments to
    # `tokenizer.apply_chat_template(...)`, which exposes them as Jinja
    # variables to the model's own template. This is the ONLY way to reach a
    # control that lives in the template rather than in the generation config.
    #
    # The motivating case is reasoning. granite-4.2-8b's template sets
    # `enable_thinking` to True when undefined, and its generation prompt then
    # ends with an OPEN `<think>` tag, so the model resumes inside a reasoning
    # block and emits paragraphs of deliberation before any answer. Because the
    # opening tag is in the PROMPT and not the completion, a client stripping
    # `<think>...</think>` from the response finds no opening tag and strips
    # nothing — the reasoning arrives as ordinary untagged prose and lands in
    # the caller's parsed output. Send {"enable_thinking": false} and the
    # template emits `<think></think>` instead, so the model answers directly.
    #
    # Also honoured by that template: {"reasoning_effort": "low"} (equivalently
    # {"low_effort": true}) for abbreviated reasoning.
    #
    # Unknown keys are harmless — Jinja ignores variables a template does not
    # reference — but that cuts both ways: a model whose template has no
    # `enable_thinking` will accept the flag and keep thinking. This field
    # cannot promise an effect, only delivery. What it does guarantee is that a
    # template which RAISES on these kwargs fails loudly instead of silently
    # falling back to a generic format with the request ignored.
    chat_template_kwargs: Optional[dict[str, Any]] = None

    # SCORING MODE on chat (Feature 25, FR-25.5). OpenAI's chat names and shapes: `logprobs` is a
    # BOOLEAN here (it is a count on legacy completions) and `top_logprobs` the number of
    # alternatives. Scoring is on when `logprobs` is true or `allowed_token_ids` is sent; the
    # chat template is rendered and the SAME scorer /v1/completions uses is called, so chat and
    # completion scores of one rendered prompt agree by construction.
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = Field(default=None, ge=0, le=20)
    #: As on completions: restrict the next token to these ids, renormalised over the set.
    allowed_token_ids: Optional[list[int]] = Field(default=None, min_length=1, max_length=1024)
    #: Key tokens as "token_id:<id>" (vLLM's switch). `bytes` stays the decoded text's UTF-8.
    return_tokens_as_token_ids: bool = False

    #: Reproducible sampling (FR-25.13): applied inside the admission slot under a forked RNG,
    #: echoed in X-miLLM-Seed with the scope of the promise. Accepted and echoed under greedy
    #: decoding and scoring, where it changes nothing.
    seed: Optional[int] = Field(default=None, ge=0, le=SEED_MAX)
    #: Structured output (FR-25.10): `json_object` or `json_schema`, constrained during decoding
    #: on the transformers engine; refused everywhere else, with a reason.
    response_format: Optional[ResponseFormat] = None

    # miServer extension - steering profile override
    profile: Optional[str] = None

    # miServer extension (Feature 10) - per-request cluster intensity dial.
    # Numeric lambda in [0, 2], or a symbolic position resolved server-side
    # against the active cluster's declared intensity_range: "off" -> 0,
    # "min"/"max" -> the range bounds. Applied and restored inside the
    # request boundary - concurrent requests never see each other's dial.
    steering_intensity: Optional[Union[float, Literal["off", "min", "max"]]] = None

    # miServer extension (Feature 28, FR-28.1) - an inline feature set for THIS request only.
    # Applied and restored inside the admission slot; no profile is created and the steering
    # epoch never moves. Mutually exclusive with `profile` and `steering_intensity`.
    steering: Optional[InlineSteering] = None

    # Function calling (2026-10-28; `miserver/services/tool_calls.py`): honoured on the transformers
    # engine for chat generation — rendered by the model's own chat template, the reply parsed
    # back into `tool_calls`. `tool_choice`: "none" | "auto" (the default with tools) |
    # "required" | {"type": "function", "function": {"name": ...}}.
    tools: Optional[list[ChatTool]] = None
    tool_choice: Optional[Union[Literal["none", "auto", "required"], ToolChoiceFunction]] = None
    #: `false` returns at most one call.
    parallel_tool_calls: Optional[bool] = None

    #: miServer extension (2026-11-21, `miserver/services/llamacpp_tools.py`): the REASONING
    #: ALLOWANCE of a structured-output request (`response_format` json_schema / json_object) on
    #: a GGUF model whose rendered prompt opens a `<think>` block. `max_tokens` stays the whole
    #: completion, reasoning included (OpenAI's meaning for a reasoning model); this many tokens
    #: of it, at most, are the reasoning block, its closing `</think>` included, and the rest is
    #: left to the document. When the allowance runs out the block is closed by miServer and the
    #: document is generated under its grammar, so reasoning never starves the answer. Absent:
    #: half of `max_tokens` (rounded down). Must be smaller than `max_tokens`. Refused on every
    #: other path (`request_policy.OUTPUT_CHANGING`), never accepted and ignored.
    max_reasoning_tokens: Optional[int] = Field(default=None, gt=0)
    #: miServer extension (2026-11-22, `miserver/services/generation_stop.py`): the most WALL-CLOCK
    #: seconds this request may take, from when it reaches the request queue (queueing included,
    #: an auto-load before it excluded). Free generation stops at the deadline as a LENGTH stop
    #: (`finish_reason: "length"`, usage counting what was generated). A grammar-constrained phase
    #: (a GGUF tool call or structured-output document) may run to a grace past it,
    #: min(30 s, 10 %), so a tool run whose reasoning the deadline cut still returns a well-formed
    #: call. Absent: no time limit. Honoured on the llama.cpp engine; refused on the transformers
    #: engine (`request_policy.OUTPUT_CHANGING`), never accepted and ignored.
    max_time_s: Optional[float] = Field(default=None, gt=0, le=3600)

    @field_validator("max_time_s", mode="before")
    @classmethod
    def _max_time_not_bool(cls, v: Any) -> Any:
        return _reject_bool_max_time(v)

    @field_validator("tools")
    @classmethod
    def _tools_not_with_a_constraint(cls, v: Any, info: ValidationInfo) -> Any:
        """A constrained document cannot also be a call: `tools` with a non-text
        `response_format` is refused, naming `tools` (validated after `response_format`)."""
        fmt = info.data.get("response_format")
        if v and fmt is not None and getattr(fmt, "type", "text") != "text":
            raise ValueError("tools cannot be combined with response_format: a constrained "
                             "document cannot also be a tool call")
        return v

    @field_validator("tool_choice")
    @classmethod
    def _tool_choice_needs_tools(cls, v: Any, info: ValidationInfo) -> Any:
        """OpenAI's rule: a forced call needs the tool it forces (validated after `tools`)."""
        names = {t.function.name for t in (info.data.get("tools") or [])}
        if isinstance(v, ToolChoiceFunction):
            if v.function.name not in names:
                raise ValueError(
                    f"tool_choice names function '{v.function.name}', which is not in tools"
                )
        elif v == "required" and not names:
            raise ValueError("tool_choice 'required' needs at least one entry in tools")
        return v

    @field_validator("chat_template_kwargs", mode="before")
    @classmethod
    def _coerce_chat_template_kwargs(cls, v):
        """Accept the shapes real clients send, not just the tidy one.

        Open WebUI's "Add Custom Parameter" editor emits a JSON ARRAY wrapping
        the object -- `[{"enable_thinking": false}]` -- and a strict
        `dict[str, Any]` rejects it with "Input should be a valid dictionary",
        which is useless to someone typing into a UI field that gave them no
        choice about the shape. Some clients send it as a JSON string too.

        Being liberal here costs nothing: every accepted form collapses to the
        same dict before it reaches apply_chat_template. Genuinely wrong input
        still fails, and says what it received.
        """
        import json as _json

        if v is None or isinstance(v, dict):
            return v

        if isinstance(v, str):
            text = v.strip()
            if not text:
                return None
            try:
                v = _json.loads(text)
            except ValueError as exc:
                raise ValueError(
                    "chat_template_kwargs must be a JSON object such as "
                    f'{{"enable_thinking": false}}; could not parse {v!r} ({exc})'
                ) from exc
            return cls._coerce_chat_template_kwargs(v)

        if isinstance(v, (list, tuple)):
            merged: dict = {}
            for item in v:
                if isinstance(item, str):
                    item = cls._coerce_chat_template_kwargs(item)
                if not isinstance(item, dict):
                    raise ValueError(
                        "chat_template_kwargs list entries must be JSON "
                        f"objects; got {type(item).__name__}: {item!r}"
                    )
                # Later entries win, matching dict.update semantics.
                merged.update(item)
            return merged or None

        raise ValueError(
            "chat_template_kwargs must be a JSON object such as "
            f'{{"enable_thinking": false}}; got {type(v).__name__}: {v!r}'
        )

    @model_validator(mode="before")
    @classmethod
    def _max_completion_tokens(cls, data: Any) -> Any:
        return _fold_max_completion_tokens(data)

    @field_validator("seed", mode="before")
    @classmethod
    def _seed_not_bool(cls, v: Any) -> Any:
        return _reject_bool_seed(v)

    @field_validator("response_format")
    @classmethod
    def _response_format_combinations(cls, v: Any, info: ValidationInfo) -> Any:
        """Refused combinations, naming `response_format` (FR-25.11.5, T-59, FR-25.6.4):
        * `stop` — a stop string can cut a document and report finish_reason "stop", which is
          truncated JSON reported as complete;
        * `stream` — refused until proven (T-59);
        * scoring — scoring returns one token's log-probabilities, not a document.
        Validated after `stream`, `stop`, `logprobs` and `allowed_token_ids` (declared earlier).
        """
        if v is None or getattr(v, "type", "text") == "text":
            return v
        data = info.data
        if data.get("stop"):
            raise ValueError("response_format cannot be combined with stop: a stop string can "
                             "cut a document and report it as complete")
        if data.get("stream"):
            raise ValueError("response_format with stream=true is not supported in this release")
        if data.get("logprobs") is True or data.get("allowed_token_ids") is not None:
            raise ValueError("response_format cannot be combined with scoring (logprobs / "
                             "allowed_token_ids): scoring returns one token, not a document")
        return v

    @field_validator("n")
    @classmethod
    def _no_n_when_streaming(cls, v: Any, info: ValidationInfo) -> Any:
        # FR-25.3.5: the streaming path reads neither `n` nor `extra_messages`; a streamed n=3
        # returned ONE choice. Refused, naming the field (validated after `stream`).
        if v > 1 and info.data.get("stream"):
            raise ValueError("n > 1 is not supported with stream=true; send n=1 or stream=false")
        return v

    @field_validator("extra_messages")
    @classmethod
    def _no_extra_messages_when_streaming(cls, v: Any, info: ValidationInfo) -> Any:
        if v and info.data.get("stream"):
            raise ValueError(
                "extra_messages (batched conversations) is not supported with stream=true"
            )
        return v

    @field_validator("steering_intensity", mode="before")
    @classmethod
    def _reject_bool_steering_intensity(cls, v):
        # bool is an int subclass — without this, true silently becomes 1.0.
        if isinstance(v, bool):
            raise ValueError("steering_intensity must be a number or off|min|max")
        return v

    @field_validator("steering_intensity")
    @classmethod
    def _validate_steering_intensity(cls, v: Any) -> Any:
        return _validate_steering_intensity_value(v)

    @model_validator(mode="after")
    def _steering_exclusive(self) -> "ChatCompletionRequest":
        _steering_conflicts(self)
        return self

    #: Feature 27 (FR-27.1): this request's own SAE activations, in the response's `millm` object.
    #: Declared, so Feature 25's policy knows it (never reported as an ignored field).
    return_sae_activations: Optional[ReturnSaeActivations] = None

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def validate_stop_sequences(self) -> "ChatCompletionRequest":
        """Limit stop sequences to 4 (OpenAI limit)."""
        if isinstance(self.stop, list) and len(self.stop) > 4:
            raise ValueError("Maximum 4 stop sequences allowed")
        return self

    @field_validator("top_logprobs")
    @classmethod
    def _top_logprobs_needs_logprobs(cls, v: Any, info: ValidationInfo) -> Any:
        # OpenAI's rule (FR-25.5.3): alternatives are only returned when logprobs is true.
        # `logprobs` is declared before `top_logprobs`, so it is already in info.data.
        if v is not None and info.data.get("logprobs") is not True:
            raise ValueError("top_logprobs requires logprobs: true")
        return v

    @model_validator(mode="after")
    def validate_scoring_mode(self) -> "ChatCompletionRequest":
        """Chat scoring carries completion scoring's limits, plus no streaming (FR-25.6.1)."""
        if self.wants_scores():
            if self.max_tokens != 1:
                raise ValueError("logprobs and allowed_token_ids require max_tokens=1")
            if self.n != 1:
                raise ValueError("logprobs and allowed_token_ids require n=1")
            if self.stream:
                raise ValueError("logprobs and allowed_token_ids require stream=false")
            if self.allowed_token_ids is not None and any(i < 0 for i in self.allowed_token_ids):
                raise ValueError("allowed_token_ids must be non-negative token ids")
            if 0.0 < self.temperature < MIN_SCORING_TEMPERATURE:
                raise ValueError(
                    f"scoring mode needs temperature 0 or at least {MIN_SCORING_TEMPERATURE}"
                )
        return self

    def wants_scores(self) -> bool:
        """Scoring mode (FR-25.5.2): `logprobs: false` alone is ordinary generation."""
        return self.logprobs is True or self.allowed_token_ids is not None

    def continues_assistant_turn(self) -> bool:
        """The last message is a non-empty assistant turn, which the llama.cpp engine CONTINUES
        rather than answering (`_llamacpp_continuation_prompt`). A grammar starts at the
        document's first character, so it cannot constrain the rest of a partial one: structured
        output on that shape is refused on llama.cpp (2026-11-20)."""
        if not self.messages or self.messages[-1].role != "assistant":
            return False
        return bool((self.messages[-1].content or "").strip())


class TextCompletionRequest(BaseModel):
    """Text completion request - OpenAI format (legacy completions endpoint).

    Known deviation from the OpenAI API: max_tokens defaults to None (→ 512
    in GenerationConfig) rather than the OpenAI spec value of 16.  The OpenAI
    default is counterproductive for a self-hosted LLM where users always want
    more than 16 tokens.  Clients that need the original 16-token behaviour
    must set max_tokens=16 explicitly.
    """

    model: str
    prompt: Union[str, list[str]]
    stream: bool = False
    n: int = Field(default=1, ge=1)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    #: OpenAI's newer name for `max_tokens`; folded into it (T-58).
    max_completion_tokens: Optional[int] = Field(default=None, gt=0)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stop: Optional[Union[str, list[str]]] = None
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    #: SCORING MODE (2026-10-04). Return the log-probabilities of the next token instead of only
    #: generating text — what a typed-decision judge (Jev-style classifiers, jevify) reads its answer
    #: from. Named as OpenAI's legacy completions and vLLM name them, so their clients work unchanged.
    #: `logprobs` is how many alternatives to return per position (0–20, OpenAI's limit).
    logprobs: Optional[int] = Field(default=None, ge=0, le=20)
    #: Restrict the next token to these ids. The returned log-probabilities are then normalised over
    #: this set only (vLLM's `processed_logprobs` semantics), so a judge's answer tokens are always
    #: present even when the model would not rank them in its unrestricted top 20.
    allowed_token_ids: Optional[list[int]] = Field(default=None, min_length=1, max_length=1024)
    #: Whether the tokenizer adds its special tokens (a BOS) to the prompt. A template-exact judge
    #: prompt needs False. Defaults to the tokenizer's behaviour, as before.
    add_special_tokens: bool = True
    #: Key `top_logprobs` by "token_id:<id>" instead of the decoded token, which is ambiguous
    #: (vLLM's name for the same switch).
    return_tokens_as_token_ids: bool = False
    #: Reproducible sampling (FR-25.13). Applied per prompt — each prompt is its own generate(),
    #: so prompt i's output does not depend on prompt i-1's length (FTID I7).
    seed: Optional[int] = Field(default=None, ge=0, le=SEED_MAX)
    #: Feature 27 (FR-27.1): this request's own SAE activations, in the response's `millm` object.
    #: Declared, so Feature 25's policy knows it (never reported as an ignored field).
    return_sae_activations: Optional[ReturnSaeActivations] = None
    #: FR-25.15 (D61; miForge F11 FTDD §6.10): the precision of the scoring FORWARD. `native` (the
    #: default, also when absent) is today's forward in the precision the model was loaded in;
    #: `float32` runs this request's forward over a float32 COPY of the resident parameters, built
    #: for the request and released after it — the served tensors are never cast. Valid only in
    #: scoring mode. The response echoes what ran (`scoring_precision` in the body and
    #: `X-miLLM-Scoring-Precision`); when float32 cannot be served the request is refused 409
    #: `SCORING_PRECISION_UNAVAILABLE` with a reason, never answered in another precision.
    scoring_precision: Optional[Literal["native", "float32"]] = None

    # Feature 28 (FR-28.4.1): the same three steering fields chat carries, with the same types and
    # validators, so a text completion can choose the active profile or refuse it. Before this a
    # text completion ran under whatever steering was live and could neither see nor change it.
    profile: Optional[str] = None
    steering_intensity: Optional[Union[float, Literal["off", "min", "max"]]] = None
    steering: Optional[InlineSteering] = None

    #: miServer extension (2026-11-22, `miserver/services/generation_stop.py`): the most WALL-CLOCK
    #: seconds this request may take, from when it reaches the request queue (queueing included,
    #: an auto-load before it excluded). Free generation stops at the deadline as a LENGTH stop
    #: (`finish_reason: "length"`, usage counting what was generated). A grammar-constrained phase
    #: (a GGUF tool call or structured-output document) may run to a grace past it,
    #: min(30 s, 10 %), so a tool run whose reasoning the deadline cut still returns a well-formed
    #: call. Absent: no time limit. Honoured on the llama.cpp engine; refused on the transformers
    #: engine (`request_policy.OUTPUT_CHANGING`), never accepted and ignored.
    max_time_s: Optional[float] = Field(default=None, gt=0, le=3600)

    model_config = {"extra": "allow"}

    @field_validator("max_time_s", mode="before")
    @classmethod
    def _max_time_not_bool(cls, v: Any) -> Any:
        return _reject_bool_max_time(v)

    @field_validator("steering_intensity", mode="before")
    @classmethod
    def _reject_bool_steering_intensity(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("steering_intensity must be a number or off|min|max")
        return v

    @field_validator("steering_intensity")
    @classmethod
    def _validate_steering_intensity(cls, v: Any) -> Any:
        return _validate_steering_intensity_value(v)

    @model_validator(mode="after")
    def _steering_exclusive(self) -> "TextCompletionRequest":
        _steering_conflicts(self)
        return self

    @field_validator("seed", mode="before")
    @classmethod
    def _seed_not_bool(cls, v: Any) -> Any:
        return _reject_bool_seed(v)

    @model_validator(mode="before")
    @classmethod
    def _max_completion_tokens(cls, data: Any) -> Any:
        return _fold_max_completion_tokens(data)

    @field_validator("n")
    @classmethod
    def _n_greater_than_one_is_refused(cls, v: int) -> int:
        # T-56 / FR-25.4.3: create_text_completion never read `n`, so n=3 returned one choice per
        # prompt. Implementing it is deferred (FR-25.4.2); until then it is refused, on every
        # engine, before any auto-load (schema validation runs first).
        if v > 1:
            raise ValueError(
                "n > 1 is not implemented on /v1/completions in this release (T-56); send n=1 "
                "and repeat the request for more completions"
            )
        return v

    @model_validator(mode="after")
    def validate_stop_sequences(self) -> "TextCompletionRequest":
        """Limit stop sequences to 4 (OpenAI limit)."""
        if isinstance(self.stop, list) and len(self.stop) > 4:
            raise ValueError("Maximum 4 stop sequences allowed")
        return self

    @model_validator(mode="after")
    def validate_scoring_mode(self) -> "TextCompletionRequest":
        """Scoring mode scores ONE next token. Refused, not approximated, outside that.

        Returning log-probabilities for a multi-token generation needs every step's distribution;
        silently scoring only the first token while generating more would hand a client numbers
        that describe a different output than the text it received.
        """
        if self.wants_scores():
            if self.max_tokens != 1:
                raise ValueError("logprobs and allowed_token_ids require max_tokens=1")
            if self.n != 1:
                raise ValueError("logprobs and allowed_token_ids require n=1")
            if self.allowed_token_ids is not None and any(i < 0 for i in self.allowed_token_ids):
                raise ValueError("allowed_token_ids must be non-negative token ids")
            if isinstance(self.prompt, list) and not self.prompt:
                raise ValueError("scoring mode needs at least one prompt")
            if 0.0 < self.temperature < MIN_SCORING_TEMPERATURE:
                # Dividing by a vanishing temperature overflows finite logits to +inf, and the
                # result would be refused as a model fault it is not (review round 3).
                raise ValueError(
                    f"scoring mode needs temperature 0 or at least {MIN_SCORING_TEMPERATURE}"
                )
            if self.scoring_precision == "float32" and self.return_sae_activations is not None:
                # The activations would come from a forward other than the one scored.
                raise ValueError(
                    "scoring_precision float32 cannot be combined with return_sae_activations: "
                    "the activations are read from the served model's forward, not from the "
                    "float32 copy that is scored"
                )
        return self

    def wants_scores(self) -> bool:
        return self.logprobs is not None or self.allowed_token_ids is not None

    def wants_float32_scores(self) -> bool:
        """FR-25.15: a scoring request asking for the float32 forward."""
        return self.wants_scores() and self.scoring_precision == "float32"


class EmbeddingRequest(BaseModel):
    """Embedding request - OpenAI format."""

    model: str
    input: Union[str, list[str]]
    encoding_format: Literal["float", "base64"] = "float"
    # Refused on every model by the request policy (Feature 30, T-91): no model declares
    # truncated-embedding support. Declared so a non-positive value is a schema error.
    dimensions: Optional[int] = Field(default=None, gt=0)
    # Feature 30 (FR-30.2): how the last hidden layer is pooled over REAL tokens, and whether
    # the vector is L2-normalised. The defaults return the vectors served before Feature 30.
    pooling: Literal["mean", "last", "cls"] = "mean"
    normalize: bool = False

    model_config = {"extra": "allow"}

    @field_validator("input")
    @classmethod
    def _input_shape(cls, value: str | list[str]) -> str | list[str]:
        """Empty input and lists over the cap are refused here, before any auto-load
        (FR-30.3.6, FR-30.3.8, T-94).

        A FIELD validator, not a model validator: the /v1 validation handler builds `param`
        from the error's `loc`, which for a field validator is ("body", "input"). The message
        carries the index. `[]` used to auto-load the model and return a 200 with no data.
        """
        from miserver.core.config import settings

        items = [value] if isinstance(value, str) else value
        if not items:
            raise ValueError("input must contain at least one string")
        empty = [i for i, text in enumerate(items) if text == ""]
        if empty:
            where = "input" if isinstance(value, str) else f"input[{empty[0]}]"
            more = f" (and {len(empty) - 1} more empty)" if len(empty) > 1 else ""
            raise ValueError(f"{where} must not be empty{more}")
        cap = settings.EMBEDDINGS_MAX_INPUTS
        if len(items) > cap:
            raise ValueError(
                f"input has {len(items)} items; the limit is {cap} (EMBEDDINGS_MAX_INPUTS)"
            )
        return value


# =============================================================================
# Response Schemas - Token Usage
# =============================================================================


class CompletionTokensDetails(BaseModel):
    """OpenAI's breakdown of `completion_tokens`. miServer fills `reasoning_tokens` where it
    counts the reasoning block itself (structured output on a GGUF model, 2026-11-21)."""

    #: Tokens of the reasoning block, its closing tag included; part of `completion_tokens`.
    reasoning_tokens: int = 0


class Usage(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int
    completion_tokens: int = 0
    total_tokens: int = 0

    @model_validator(mode="after")
    def compute_total(self) -> "Usage":
        """Auto-compute total if not provided."""
        if self.total_tokens == 0:
            object.__setattr__(
                self, "total_tokens", self.prompt_tokens + self.completion_tokens
            )
        return self


class ChatUsage(Usage):
    """`usage` of a chat completion: `Usage` plus OpenAI's `completion_tokens_details`.

    A subclass, not a field on `Usage`, so `/v1/completions` (whose response is in the vendored
    scoring contract, `docs/schemas/millm-scoring-api-v1.json`) is unchanged."""

    #: Omitted where miServer does not count reasoning separately, so those bodies are unchanged.
    completion_tokens_details: Optional[CompletionTokensDetails] = Field(
        default=None, exclude_if=lambda v: v is None
    )


# =============================================================================
# Response Schemas - Chat Completions
# =============================================================================


class ChatLogprobAlternative(BaseModel):
    """One entry of `top_logprobs` in OpenAI's chat logprobs shape."""

    token: str
    logprob: float
    #: UTF-8 of the DECODED token text, always — `return_tokens_as_token_ids` changes `token` only.
    bytes: list[int]


class ChatLogprobToken(ChatLogprobAlternative):
    """The scored next token (FR-25.8): `content` holds exactly one of these."""

    top_logprobs: list[ChatLogprobAlternative]


class ChatLogprobs(BaseModel):
    content: list[ChatLogprobToken]


class ChatCompletionChoice(BaseModel):
    """Single completion choice in non-streaming response."""

    index: int
    message: ChatMessage
    finish_reason: Literal["stop", "length", "timeout", "tool_calls"]
    #: Present only for chat scoring with `logprobs: true` (FR-25.8). Omitted otherwise, so a
    #: client that sends no new field receives the body it received before Feature 25.
    logprobs: Optional[ChatLogprobs] = Field(default=None, exclude_if=lambda v: v is None)


class ChatCompletionResponse(BaseModel):
    """
    Non-streaming chat completion response.

    The `id` format is "chatcmpl-{24 hex chars}".
    """

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int  # Unix timestamp
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatUsage
    #: model, revision, precision and engine (FR-25.13.8-13.10); set by the route.
    system_fingerprint: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    #: Feature 27: the `millm` extension object. OMITTED when absent, so a client that asked for
    #: nothing new receives exactly the body it did before (FR-27.1e).
    millm: Optional[MillmExtension] = Field(default=None, exclude_if=lambda v: v is None)
    #: Feature 038 (FR-38.4, D38.1): the probe results, the same entries as the streaming terminal
    #: chunk (`mi.probe.result/v1` objects plus their legacy keys). Set by `finish_body` only when
    #: a probe produced a result, and OMITTED otherwise, so an unarmed body is byte-identical.
    millm_probe_verdicts: Optional[list[dict[str, Any]]] = Field(
        default=None, exclude_if=lambda v: v is None
    )
    #: 056 FR-056.36 (IC-056-4): what the steering barriers did in this request. Set by `finish_body` only when one
    #: ran, and OMITTED otherwise, so an unarmed body is byte-identical. Counts and extremes only, never text.
    miserver_barrier: Optional[dict[str, Any]] = Field(default=None, exclude_if=lambda v: v is None)

    @field_validator("usage", mode="before")
    @classmethod
    def _plain_usage(cls, v: Any) -> Any:
        """A plain `Usage` (what every other chat path builds) is taken as a `ChatUsage` with no
        details, so only the path that counts reasoning needs to know the subclass."""
        if isinstance(v, Usage) and not isinstance(v, ChatUsage):
            return v.model_dump()
        return v


# =============================================================================
# Response Schemas - Streaming Chat Completions
# =============================================================================


class ChatCompletionChunkDelta(BaseModel):
    """
    Delta for streaming chunks.

    Streaming pattern:
    - First chunk: role="assistant", content=None
    - Middle chunks: role=None, content="token"
    - Final chunk: role=None, content=None (finish_reason set on choice)
    """

    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    #: Function calling: the calls, each with its `index`, in one delta at the end of the stream.
    tool_calls: Optional[list[dict[str, Any]]] = None


class ChatCompletionChunkChoice(BaseModel):
    """Single choice in streaming chunk."""

    index: int
    delta: ChatCompletionChunkDelta
    finish_reason: Optional[Literal["stop", "length", "timeout", "tool_calls"]] = None


class ChatCompletionChunk(BaseModel):
    """
    Streaming chunk response.

    Usage: chunk.model_dump_json(exclude_none=True) for SSE data field.

    The final chunk (the one that carries finish_reason) also carries a
    `usage` field so clients can track token consumption from streamed
    responses.  Intermediate chunks leave `usage=None` which is excluded
    by exclude_none=True.
    """

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    #: A `ChatUsage`: the tool path's terminal chunk carries `completion_tokens_details` (2026-11-21).
    usage: Optional[ChatUsage] = None

    @field_validator("usage", mode="before")
    @classmethod
    def _plain_usage(cls, v: Any) -> Any:
        """A plain `Usage`, as every other stream builds it, is a `ChatUsage` with no details."""
        if isinstance(v, Usage) and not isinstance(v, ChatUsage):
            return v.model_dump()
        return v


# =============================================================================
# Response Schemas - Text Completions
# =============================================================================


class CompletionLogprobs(BaseModel):
    """OpenAI legacy-completions `logprobs` object, one entry per generated token."""

    tokens: list[str]
    token_logprobs: list[float]
    top_logprobs: list[dict[str, float]]
    text_offset: list[int]


class TextCompletionChoice(BaseModel):
    """Single completion choice in text completion response."""

    index: int
    text: str
    finish_reason: Literal["stop", "length", "timeout"]
    #: Present only in scoring mode (`logprobs` / `allowed_token_ids` on the request).
    logprobs: Optional[CompletionLogprobs] = None


class TextCompletionResponse(BaseModel):
    """
    Non-streaming text completion response.

    The `id` format is "cmpl-{24 hex chars}".
    """

    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int  # Unix timestamp
    model: str
    choices: list[TextCompletionChoice]
    usage: Usage
    #: model, revision, precision and engine (FR-25.13.8-13.10); set by the route.
    system_fingerprint: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    #: Feature 27: the `millm` extension object. OMITTED when absent, so a client that asked for
    #: nothing new receives exactly the body it did before (FR-27.1e).
    millm: Optional[MillmExtension] = Field(default=None, exclude_if=lambda v: v is None)
    #: FR-25.15: the precision the scoring forward ACTUALLY ran in, present only when the request
    #: sent `scoring_precision` in scoring mode. Set from what the scorer recorded, never copied
    #: from the request: a caller comparing against a float32 reference refuses any answer whose
    #: echo is not `float32` (miForge `provider_scoring_precision_unconfirmed`).
    scoring_precision: Optional[Literal["native", "float32"]] = Field(
        default=None, exclude_if=lambda v: v is None
    )
    #: Feature 038 (FR-38.4): as on `ChatCompletionResponse`.
    millm_probe_verdicts: Optional[list[dict[str, Any]]] = Field(
        default=None, exclude_if=lambda v: v is None
    )
    #: 056 FR-056.36 (IC-056-4): what the steering barriers did in this request. Set by `finish_body` only when one
    #: ran, and OMITTED otherwise, so an unarmed body is byte-identical. Counts and extremes only, never text.
    miserver_barrier: Optional[dict[str, Any]] = Field(default=None, exclude_if=lambda v: v is None)


# =============================================================================
# Response Schemas - Embeddings
# =============================================================================


class EmbeddingData(BaseModel):
    """Single embedding result. Embedding is float list or base64 string."""

    object: Literal["embedding"] = "embedding"
    index: int
    embedding: Union[list[float], str]


class EmbeddingResponse(BaseModel):
    """Embedding response containing one or more embeddings."""

    object: Literal["list"] = "list"
    data: list[EmbeddingData]
    model: str
    usage: Usage


# =============================================================================
# Response Schemas - Models
# =============================================================================


class ModelObject(BaseModel):
    """Model metadata for /v1/models endpoint."""

    id: str
    object: Literal["model"] = "model"
    created: int  # Unix timestamp
    owned_by: str = "miServer"


class ModelListResponse(BaseModel):
    """List of available models."""

    object: Literal["list"] = "list"
    data: list[ModelObject]


# =============================================================================
# Error Schemas
# =============================================================================


class OpenAIError(BaseModel):
    """OpenAI-format error detail."""

    message: str
    type: Literal[
        "invalid_request_error",
        "authentication_error",
        "rate_limit_error",
        "server_error",
    ]
    param: Optional[str] = None
    code: Optional[str] = None


class OpenAIErrorResponse(BaseModel):
    """OpenAI-format error response wrapper."""

    error: OpenAIError
