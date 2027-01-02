"""Request policy for the OpenAI-compatible `/v1` surface (Feature 25, FR-25.1 – FR-25.3).

THE GUARANTEE: no request field is dropped without a trace, and a field that changes the
output is never ignored — on any endpoint, on either engine, strict mode or not.

THE DEFECT IT PREVENTS: every `/v1` request schema was `extra="ignore"`. A client sending
`response_format`, `seed` or chat `logprobs` got a 200 that silently ignored them, and nothing
in the response said so — a labelling job would record "structured output, seed 7" against rows
produced with neither (BRD-04 §1).

How:

* The request schemas are `extra="allow"`, so pydantic's own parse leaves every undeclared key
  in `model_extra` (top level and per message). Nothing here re-parses the body, so this cannot
  drift from validation.
* `OUTPUT_CHANGING` is THE list of output-changing fields, with one outcome per
  (endpoint, engine) cell. **Every cell is filled; there is no default outcome**, so a new
  endpoint or engine cannot inherit "honoured" by accident (a test enforces completeness).
  Features 26–30 add rows here; they never add a second table.
* A field present with a value that is not its neutral value (FR-25.3.4) is refused with a
  400 naming it when its cell is *refused* — always, not only under strict mode.
* Everything else the path will not use is REPORTED: `X-miLLM-Ignored-Fields` plus one
  `request_fields_unused` warning carrying locations, never values (FR-25.1.8). Under
  `X-miLLM-Strict: true` it is refused instead, naming every location (FR-25.2).
* Everything is decided from the request and the model ROW, so the routes run it before the
  auto-load that would evict the resident model and its SAEs (FR-25.2.3, FR-25.3.8).

Feature 26 note (FR-25.1.1; 026 FR-26.1.6, FR-26.10.1): batch lines construct request objects
per line and MUST call `evaluate(..., strict=True)`; the per-line extension values reuse
`encode_field_list`. Nothing here imports from `services` or `ml`.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from miserver.api.schemas.openai import (
    DEFAULT_MAX_TOKENS,
    constrains_a_document,
    is_empty_inline_set,
    llamacpp_renders_template_itself,
    renders_tools,
)
from miserver.core.errors import (
    FieldNotHonouredError,
    InvalidParameterError,
    UnusedFieldsRefusedError,
)
from miserver.core.logging import get_logger

logger = get_logger(__name__)

#: The request header that turns reporting into refusal (FR-25.2; miWorkbench 034 TD5 sends it).
STRICT_HEADER = "X-miLLM-Strict"
#: The response header that names unused fields (FR-25.1).
IGNORED_FIELDS_HEADER = "X-miLLM-Ignored-Fields"


class Endpoint(StrEnum):
    CHAT = "chat"
    COMPLETIONS = "completions"
    EMBEDDINGS = "embeddings"
    #: The coding-agent endpoints (Feature 057; the routes are 058 and 059).
    MESSAGES = "messages"
    RESPONSES = "responses"


class Engine(StrEnum):
    TRANSFORMERS = "transformers"
    LLAMACPP = "llamacpp"


#: Every `/v1` path that takes a body, and the table column it reads. The coverage test
#: enumerates POST paths from `app.openapi()["paths"]` and fails on a path missing here.
ENDPOINT_PATHS: dict[str, Endpoint] = {
    "/v1/chat/completions": Endpoint.CHAT,
    "/v1/completions": Endpoint.COMPLETIONS,
    "/v1/embeddings": Endpoint.EMBEDDINGS,
    "/v1/messages": Endpoint.MESSAGES,
    "/v1/messages/count_tokens": Endpoint.MESSAGES,
    "/v1/responses": Endpoint.RESPONSES,
}


#: `/v1` POST paths that carry NO generation body (Feature 26): the batch and file control plane.
#: They have no column in the output-changing table because nothing they accept changes a model's
#: output; `POST /v1/batches` applies the unknown-field rule through `evaluate_control` instead
#: (FR-26.1.6). The coverage test requires every live `/v1` POST path to be in exactly one of
#: `ENDPOINT_PATHS` and this set, so a new GENERATION path still cannot slip in uncovered.
CONTROL_PATHS: frozenset[str] = frozenset({
    "/v1/files",
    "/v1/batches",
    "/v1/batches/{batch_id}/cancel",
    "/v1/batches/{batch_id}/lease",
})


@dataclass(frozen=True)
class Honoured:
    """The field is served. `refuse_if`, when set, names a request shape in which this
    endpoint still cannot honour it (e.g. a steering profile on a scoring request, which is
    always unsteered — X-09) and returns the reason, or None."""

    refuse_if: Callable[[Any], str | None] | None = None


@dataclass(frozen=True)
class Refused:
    """`neutral_too`: also refuse the field's neutral value, where "no change" would be untrue."""

    reason: str
    neutral_too: bool = False


@dataclass(frozen=True)
class Reported:
    """Not refused, and not used: the field stays in `X-miLLM-Ignored-Fields` (057). For a field that changes
    the output on one endpoint and was only ever reported on the others."""


Outcome = Honoured | Refused | Reported
HONOURED = Honoured()


def refused(reason: str) -> Refused:
    return Refused(reason)


def _wants_scores(request: Any) -> bool:
    fn = getattr(request, "wants_scores", None)
    return bool(fn()) if callable(fn) else False


def _continues_assistant_turn(request: Any) -> bool:
    fn = getattr(request, "continues_assistant_turn", None)
    return bool(fn()) if callable(fn) else False


def _unless_scoring(reason: str) -> Honoured:
    return Honoured(refuse_if=lambda request: reason if _wants_scores(request) else None)


CHAT, COMPLETIONS, EMBEDDINGS = Endpoint.CHAT, Endpoint.COMPLETIONS, Endpoint.EMBEDDINGS
MESSAGES, RESPONSES = Endpoint.MESSAGES, Endpoint.RESPONSES
TF, LC = Engine.TRANSFORMERS, Engine.LLAMACPP


def _cells(
    *, chat_tf: Outcome, chat_lc: Outcome, comp_tf: Outcome, comp_lc: Outcome,
    emb_tf: Outcome, emb_lc: Outcome, msg_tf: Outcome, msg_lc: Outcome,
    resp_tf: Outcome, resp_lc: Outcome,
) -> dict[tuple[Endpoint, Engine], Outcome]:
    """One row. Every column is named and required, so a forgotten one is an error at import."""
    return {
        (CHAT, TF): chat_tf, (CHAT, LC): chat_lc,
        (COMPLETIONS, TF): comp_tf, (COMPLETIONS, LC): comp_lc,
        (EMBEDDINGS, TF): emb_tf, (EMBEDDINGS, LC): emb_lc,
        (MESSAGES, TF): msg_tf, (MESSAGES, LC): msg_lc,
        (RESPONSES, TF): resp_tf, (RESPONSES, LC): resp_lc,
    }


#: The columns that are not a coding-agent endpoint's.
_OLDER = ("chat_tf", "chat_lc", "comp_tf", "comp_lc", "emb_tf", "emb_lc")


def _agents(outcome: Outcome) -> dict[str, Outcome]:
    """The four coding-agent columns of a row, when they agree."""
    return dict.fromkeys(("msg_tf", "msg_lc", "resp_tf", "resp_lc"), outcome)


def _messages_row(tf: Outcome, lc: Outcome) -> dict[tuple[Endpoint, Engine], Outcome]:
    """A field of /v1/messages only."""
    return _cells(**dict.fromkeys(_OLDER, Reported()), msg_tf=tf, msg_lc=lc,
                  resp_tf=_NO_RESPONSES_FIELD, resp_lc=_NO_RESPONSES_FIELD)


def _responses_row(outcome: Outcome) -> dict[tuple[Endpoint, Engine], Outcome]:
    """A field of /v1/responses only, the same on both engines."""
    return _cells(**dict.fromkeys((*_OLDER, "msg_tf", "msg_lc"), Reported()), resp_tf=outcome, resp_lc=outcome)


_NO_DISTRIBUTION = refused(
    "scoring needs the transformers engine; a GGUF model served by llama.cpp exposes no "
    "per-token distribution"
)
_EMB_NO_TOKENS = refused("embeddings return vectors, not token probabilities")
#: Function calling on llama.cpp (2026-11-21, `miserver/services/llamacpp_tools.py`): miServer
#: renders the GGUF's own template with the tools and constrains the call with a grammar. A
#: partial assistant turn, which this engine CONTINUES, cannot be continued into a constrained call,
#: so it is refused while tools are shown; scoring is refused by its own cells here.
_TOOLS_LC = Honoured(refuse_if=lambda request: (
    "the last message is a partial assistant turn, which the llama.cpp engine continues; a tool "
    "call is generated under a grammar from its first character, so it cannot continue one"
    if renders_tools(request) and _continues_assistant_turn(request) else None
))
_TOOLS_CHAT_ONLY = refused("function calling is served on /v1/chat/completions only")
_TOOLS_EMB = refused("embeddings call no functions")
_TOOLS_TF = Honoured(refuse_if=lambda request: (
    "scoring returns one token's log-probabilities, not a tool call"
    if _wants_scores(request) else None
))
#: The reasoning allowance (2026-11-21, `llamacpp_tools.reasoning_allowance`): honoured where
#: miServer itself bounds a reasoning block — before a constrained document or a tool call on a GGUF
#: model. Without either, nothing would read it, so it is refused.
_REASONING_ONLY_LC = "max_reasoning_tokens is served with the llama.cpp engine only"


#: `max_time_s` (2026-11-22): honoured where every generation call carries the stop.
_MAX_TIME_LC = "max_time_s is served with the llama.cpp engine only"


def _reasoning_allowance_refusal(request: Any) -> str | None:
    if not constrains_a_document(request) and not renders_tools(request):
        return ("max_reasoning_tokens bounds the reasoning before a structured-output document or "
                "a tool call; it applies to response_format json_schema or json_object, or to "
                "tools")
    sent = getattr(request, "max_tokens", None)
    total = sent or DEFAULT_MAX_TOKENS
    if request.max_reasoning_tokens >= total:
        which = "" if sent else ", the default"
        return (f"max_reasoning_tokens ({request.max_reasoning_tokens}) must be smaller than "
                f"max_tokens ({total}{which}): max_tokens bounds the whole completion, reasoning "
                "included, and the document needs the rest")
    return None


#: A cell whose phase of Feature 25 has not landed yet: refused, never silently dropped.
_PENDING = refused("not implemented on this endpoint yet")
_STEER_LC = refused("steering needs forward hooks on a PyTorch module tree; llama.cpp has none")
_NEVER_STEERED = refused("embeddings are never steered")
_ACTIVATIONS_LC = refused(
    "per-request SAE activations need forward hooks on a PyTorch module tree; llama.cpp has none"
)
#: Feature 30, T-91. The route prefixes the model's name, so the message names the model.
DIMENSIONS_REASON = (
    "this model does not declare truncated-embedding support, and no model can: "
    "miServer records no such declaration (T-91), so vectors are always full width"
)
_DIMENSIONS_UNDECLARED = refused(DIMENSIONS_REASON)
_GGUF_POOLING = refused(
    "llama.cpp fixes pooling when the model is loaded, and miServer loads GGUF models with mean "
    "pooling; only `pooling: \"mean\"` is served on a GGUF model"
)


def _EMBEDDINGS_ONLY(name: str) -> Refused:  # noqa: N802 - reads as a table constant
    return refused(f"{name} applies to /v1/embeddings")


_AGENT_NO_SCORES = refused(
    "an agent endpoint returns an answer, not token probabilities; scoring is served on "
    "/v1/chat/completions and /v1/completions"
)
#: 057 D3: an agent's request is steered by whatever is active on the server, as chat is. So the empty set,
#: which asks for an unsteered answer, is refused here too: reading it as "no change" would be untrue.
_AGENT_LIVE_STEERING = Refused(
    "an agent's request is steered by what is active on this server; per-request steering is served on "
    "/v1/chat/completions and /v1/completions",
    neutral_too=True,
)
_MESSAGES_PARALLEL = refused("/v1/messages takes this in `tool_choice.disable_parallel_tool_use`")
_MESSAGES_LIMIT = refused("/v1/messages takes the output limit in `max_tokens`")
_NO_RESPONSES_FIELD = refused("/v1/responses has no such field")
#: As chat's `stop` beside tools: the string could end a tool call part-way.
_MESSAGES_STOP_LC = Honoured(refuse_if=lambda request: (
    "a tool call is generated under a grammar, and a stop string could end it part-way"
    if request.tools and getattr(request.tool_choice, "type", None) != "none" else None
))
_RESPONSES_LIMIT = refused("/v1/responses takes the output limit in `max_output_tokens`")
_SCORING_UNSTEERED = "scoring is always unsteered (X-09), so a steering field cannot be honoured"
_SCORING_PRECISION_COMPLETIONS_ONLY = (
    "scoring_precision is served on /v1/completions scoring only (FR-25.15)"
)

#: THE output-changing list (FR-25.3.3). Field -> (endpoint, engine) -> outcome.
OUTPUT_CHANGING: dict[str, dict[tuple[Endpoint, Engine], Outcome]] = {
    "logprobs": _cells(
        chat_tf=HONOURED, chat_lc=_NO_DISTRIBUTION, comp_tf=HONOURED, comp_lc=_NO_DISTRIBUTION,
        emb_tf=_EMB_NO_TOKENS, emb_lc=_EMB_NO_TOKENS, **_agents(_AGENT_NO_SCORES),
    ),
    "top_logprobs": _cells(
        chat_tf=HONOURED, chat_lc=_NO_DISTRIBUTION,
        comp_tf=refused("/v1/completions takes the number of alternatives in `logprobs`"),
        comp_lc=refused("/v1/completions takes the number of alternatives in `logprobs`"),
        emb_tf=_EMB_NO_TOKENS, emb_lc=_EMB_NO_TOKENS,
        **_agents(_AGENT_NO_SCORES),
    ),
    "allowed_token_ids": _cells(
        chat_tf=HONOURED, chat_lc=_NO_DISTRIBUTION, comp_tf=HONOURED, comp_lc=_NO_DISTRIBUTION,
        emb_tf=_EMB_NO_TOKENS, emb_lc=_EMB_NO_TOKENS, **_agents(_AGENT_NO_SCORES),
    ),
    # Structured output. Transformers: xgrammar (FR-25.10). llama.cpp (2026-11-20, operator; was
    # "refused in v1", FR-25.11.1): a GBNF grammar miServer builds with llama-cpp-python's own
    # converter and passes as `grammar=` (`_llamacpp_grammar`), never llama-cpp-python's
    # `response_format`, which ignores `json_schema` and falls back to plain JSON when a schema
    # does not convert. A schema keyword that converter does not enforce is refused before any
    # load (`json_schema_subset.check_llamacpp`); a partial assistant turn, which llama.cpp
    # continues rather than answers, is refused here; streaming stays refused by the schema (T-59).
    "response_format": _cells(
        chat_tf=_unless_scoring("scoring returns one token's log-probabilities, not a document"),
        chat_lc=Honoured(refuse_if=lambda request: (
            "the last message is a partial assistant turn, which the llama.cpp engine continues; "
            "a grammar constrains a document from its first character, so it cannot constrain "
            "the rest of one"
            if _continues_assistant_turn(request) else None
        )),
        comp_tf=refused("structured output is served on /v1/chat/completions only"),
        comp_lc=refused("structured output is served on /v1/chat/completions only"),
        emb_tf=refused("embeddings return vectors, not text"),
        emb_lc=refused("embeddings return vectors, not text"),
        **_agents(refused("structured output is served on /v1/chat/completions only")),
    ),
    "seed": _cells(
        # llama.cpp honours seed since T-61 passed on hardware (2026-10-06; 025_FTASKS 6.6).
        chat_tf=HONOURED, chat_lc=HONOURED, comp_tf=HONOURED, comp_lc=HONOURED,
        emb_tf=refused("embeddings are deterministic; there is no sampling for a seed to fix"),
        emb_lc=refused("embeddings are deterministic; there is no sampling for a seed to fix"),
        **_agents(refused("seed is served on /v1/chat/completions and /v1/completions")),
    ),
    "n": _cells(
        chat_tf=HONOURED,
        chat_lc=refused("the llama.cpp engine returns one completion per request"),
        comp_tf=refused("n > 1 on /v1/completions is not implemented in v1 (T-56)"),
        comp_lc=refused("n > 1 on /v1/completions is not implemented in v1 (T-56)"),
        emb_tf=refused("/v1/embeddings returns one embedding per input"),
        emb_lc=refused("/v1/embeddings returns one embedding per input"),
        **_agents(refused("an agent endpoint returns one answer per request")),
    ),
    "dimensions": _cells(
        chat_tf=refused("dimensions applies to /v1/embeddings"),
        chat_lc=refused("dimensions applies to /v1/embeddings"),
        comp_tf=refused("dimensions applies to /v1/embeddings"),
        comp_lc=refused("dimensions applies to /v1/embeddings"),
        # Feature 30 (FR-30.1.1, FR-30.1.6): `dimensions` is honoured only for a model that
        # DECLARES truncated-embedding support, and no model can (T-91: no declaration exists).
        # So it is refused on both engines, at every value — the native width included, since
        # `dimensions` has no neutral value — and never accepted and ignored.
        emb_tf=_DIMENSIONS_UNDECLARED, emb_lc=_DIMENSIONS_UNDECLARED,
        **_agents(_EMBEDDINGS_ONLY("dimensions")),
    ),
    # Feature 30 (FR-30.2.7, FR-30.2.11): llama.cpp fixes pooling at construction and miServer
    # builds GGUF models with MEAN, so `last` and `cls` are refused there before any load
    # (`mean` is neutral). `normalize` is post-processing in miServer, honoured on both engines.
    "pooling": _cells(
        chat_tf=_EMBEDDINGS_ONLY("pooling"), chat_lc=_EMBEDDINGS_ONLY("pooling"),
        comp_tf=_EMBEDDINGS_ONLY("pooling"), comp_lc=_EMBEDDINGS_ONLY("pooling"),
        emb_tf=HONOURED, emb_lc=_GGUF_POOLING,
        **_agents(_EMBEDDINGS_ONLY("pooling")),
    ),
    "normalize": _cells(
        chat_tf=_EMBEDDINGS_ONLY("normalize"), chat_lc=_EMBEDDINGS_ONLY("normalize"),
        comp_tf=_EMBEDDINGS_ONLY("normalize"), comp_lc=_EMBEDDINGS_ONLY("normalize"),
        emb_tf=HONOURED, emb_lc=HONOURED,
        **_agents(_EMBEDDINGS_ONLY("normalize")),
    ),
    # Feature 28 (FR-28.4.5, FR-25.3.7): inline steering is honoured on transformers chat and
    # completions; scoring is always unsteered (X-09, FR-25.7.2); llama.cpp has no hooks and is
    # refused here, before any auto-load (FR-28.1.9); embeddings are never steered. The empty set
    # `{"features": []}` is NEUTRAL (2026-11-20): it asks for an unsteered answer, which these
    # refused cells always give, so it is honoured as no change on them. On transformers
    # generation it still reaches the steering code and turns every live source off (FR-28.2.2).
    "steering": _cells(
        chat_tf=_unless_scoring(_SCORING_UNSTEERED), chat_lc=_STEER_LC,
        comp_tf=_unless_scoring(_SCORING_UNSTEERED), comp_lc=_STEER_LC,
        emb_tf=_NEVER_STEERED, emb_lc=_NEVER_STEERED,
        msg_tf=_AGENT_LIVE_STEERING, msg_lc=_STEER_LC, resp_tf=_AGENT_LIVE_STEERING, resp_lc=_STEER_LC,
    ),
    # Function calling (2026-10-28, `miserver/services/tool_calls.py`; llama.cpp since 2026-11-21,
    # `miserver/services/llamacpp_tools.py`). A model whose template takes no tools, or whose call
    # format is not recognised (on llama.cpp: not one it has a grammar for), is refused after the
    # load (the template lives in the tokenizer or the GGUF file), still before any slot or
    # generation. On llama.cpp a parameter schema the call grammar would not enforce is refused
    # before the load (`json_schema_subset.check_llamacpp_tools`).
    "tools": _cells(
        chat_tf=_TOOLS_TF, chat_lc=_TOOLS_LC, comp_tf=_TOOLS_CHAT_ONLY, comp_lc=_TOOLS_CHAT_ONLY,
        emb_tf=_TOOLS_EMB, emb_lc=_TOOLS_EMB,
        **_agents(HONOURED),
    ),
    "tool_choice": _cells(
        chat_tf=_TOOLS_TF, chat_lc=_TOOLS_LC, comp_tf=_TOOLS_CHAT_ONLY, comp_lc=_TOOLS_CHAT_ONLY,
        emb_tf=_TOOLS_EMB, emb_lc=_TOOLS_EMB,
        **_agents(HONOURED),
    ),
    "parallel_tool_calls": _cells(
        chat_tf=_TOOLS_TF, chat_lc=_TOOLS_LC, comp_tf=_TOOLS_CHAT_ONLY, comp_lc=_TOOLS_CHAT_ONLY,
        emb_tf=_TOOLS_EMB, emb_lc=_TOOLS_EMB,
        msg_tf=_MESSAGES_PARALLEL, msg_lc=_MESSAGES_PARALLEL, resp_tf=HONOURED, resp_lc=HONOURED,
    ),
    "logit_bias": _cells(
        **dict.fromkeys(_OLDER, refused("logit_bias is not implemented in v1")),
        **_agents(refused("logit_bias is not implemented in v1")),
    ),
    # The reasoning allowance (2026-11-21): llama.cpp chat structured output and tools, where
    # miServer renders the template and bounds the reasoning before the grammar or the answer.
    "max_reasoning_tokens": _cells(
        chat_tf=refused(_REASONING_ONLY_LC + " (structured output or tools on a GGUF model)"),
        chat_lc=Honoured(refuse_if=_reasoning_allowance_refusal),
        comp_tf=refused(_REASONING_ONLY_LC + ", on /v1/chat/completions"),
        comp_lc=refused(_REASONING_ONLY_LC + ", on /v1/chat/completions"),
        emb_tf=refused("embeddings generate no tokens"),
        emb_lc=refused("embeddings generate no tokens"),
        **_agents(refused(_REASONING_ONLY_LC + ", on /v1/chat/completions")),
    ),
    # 2026-11-22 (`generation_stop`): a wall-clock deadline on generation. llama.cpp generation
    # carries a stop on every call; the transformers paths (serial, batched, continuous batching,
    # streaming) do not all carry one, so it is refused there rather than honoured on some.
    "max_time_s": _cells(
        chat_tf=refused(_MAX_TIME_LC), chat_lc=HONOURED, comp_tf=refused(_MAX_TIME_LC), comp_lc=HONOURED,
        emb_tf=refused("embeddings generate no tokens"),
        emb_lc=refused("embeddings generate no tokens"),
        **_agents(refused("max_time_s is served on /v1/chat/completions and /v1/completions")),
    ),
    "max_completion_tokens": _cells(
        chat_tf=HONOURED, chat_lc=HONOURED, comp_tf=HONOURED, comp_lc=HONOURED,
        emb_tf=refused("embeddings generate no tokens"),
        emb_lc=refused("embeddings generate no tokens"),
        msg_tf=_MESSAGES_LIMIT, msg_lc=_MESSAGES_LIMIT, resp_tf=_RESPONSES_LIMIT, resp_lc=_RESPONSES_LIMIT,
    ),
    # Feature 28 (FR-28.4.1): /v1/completions gains `profile` and the dial too.
    "profile": _cells(
        chat_tf=_unless_scoring(_SCORING_UNSTEERED), chat_lc=_STEER_LC,
        comp_tf=_unless_scoring(_SCORING_UNSTEERED), comp_lc=_STEER_LC, emb_tf=_NEVER_STEERED, emb_lc=_NEVER_STEERED,
        msg_tf=_AGENT_LIVE_STEERING, msg_lc=_STEER_LC, resp_tf=_AGENT_LIVE_STEERING, resp_lc=_STEER_LC,
    ),
    "steering_intensity": _cells(
        chat_tf=_unless_scoring(_SCORING_UNSTEERED), chat_lc=_STEER_LC,
        comp_tf=_unless_scoring(_SCORING_UNSTEERED), comp_lc=_STEER_LC, emb_tf=_NEVER_STEERED, emb_lc=_NEVER_STEERED,
        msg_tf=_AGENT_LIVE_STEERING, msg_lc=_STEER_LC, resp_tf=_AGENT_LIVE_STEERING, resp_lc=_STEER_LC,
    ),
    # FR-25.15 (D61; miForge F11 FTDD §6.10): the float32 scoring forward. Declared on
    # /v1/completions only and honoured there in scoring mode; everywhere else a non-native value
    # is REFUSED, never accepted and ignored — a caller asking for float32 and receiving the
    # native forward is comparing bfloat16 against float32 under a float32 bar. `native` is the
    # neutral value (it changes nothing), so it is accepted on every cell.
    "scoring_precision": _cells(
        chat_tf=refused(_SCORING_PRECISION_COMPLETIONS_ONLY), chat_lc=refused(_SCORING_PRECISION_COMPLETIONS_ONLY),
        comp_tf=Honoured(refuse_if=lambda request: None if _wants_scores(request) else (
            "scoring_precision applies to scoring mode (logprobs / allowed_token_ids with "
            "max_tokens=1); a generation has no single scoring forward to run in float32"
        )),
        comp_lc=_NO_DISTRIBUTION,
        emb_tf=refused(_SCORING_PRECISION_COMPLETIONS_ONLY), emb_lc=refused(_SCORING_PRECISION_COMPLETIONS_ONLY),
        **_agents(refused(_SCORING_PRECISION_COMPLETIONS_ONLY)),
    ),
    # Feature 27 (FR-27.1, FR-27.2g): refused on a GGUF row BEFORE any auto-load — llama.cpp
    # exposes no layer to read — and on embeddings, which generate no positions to report.
    "return_sae_activations": _cells(
        chat_tf=HONOURED, chat_lc=_ACTIVATIONS_LC, comp_tf=HONOURED, comp_lc=_ACTIVATIONS_LC,
        emb_tf=refused("per-request SAE activations apply to chat and text completions"),
        emb_lc=refused("per-request SAE activations apply to chat and text completions"),
        **_agents(refused("per-request SAE activations apply to chat and text completions")),
    ),
    # Feature 058: the fields of /v1/messages. `Reported` elsewhere, as an unknown field there always was.
    "stop_sequences": _messages_row(HONOURED, _MESSAGES_STOP_LC),
    "thinking": _messages_row(HONOURED, HONOURED),
    # An effort only; `anthropic_map.map_settings` refuses any other key by name.
    "output_config": _messages_row(HONOURED, HONOURED),
    "top_k": _messages_row(*(refused("top_k is not implemented; use temperature or top_p"),) * 2),
    "mcp_servers": _messages_row(*(refused("this server connects to no tool servers; the client does"),) * 2),
    "container": _messages_row(*(refused("this server runs no code for a request"),) * 2),
    # Feature 059: the fields of /v1/responses.
    "max_output_tokens": _responses_row(HONOURED),
    "instructions": _responses_row(HONOURED),
    # An effort only, and plain text only; `responses_map.map_settings` names or refuses the rest.
    "reasoning": _responses_row(HONOURED),
    "text": _responses_row(HONOURED),
    "store": _responses_row(refused("this server keeps no conversations; send `store: false`")),
    "previous_response_id": _responses_row(refused("this server keeps no conversations; send the full input")),
    "conversation": _responses_row(refused("this server keeps no conversations; send the full input")),
    "background": _responses_row(refused("this server does no work in the background")),
    # A stored prompt there, and the text itself on /v1/completions.
    "prompt": {**_responses_row(refused("this server stores no prompts; send the full input")),
               (COMPLETIONS, TF): HONOURED, (COMPLETIONS, LC): HONOURED},
    "truncation": _responses_row(refused("this server never cuts a prompt silently; one that is too long is refused")),
    "max_tool_calls": _responses_row(refused("this server calls no tools; the client does")),
}


def _format_type(value: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get("type")
    return getattr(value, "type", None)


#: Values that are explicitly "no change" (FR-25.3.4). A refused field sent with its neutral
#: value is honoured as no change; every other value of a refused field is refused, including
#: its zero value. An explicit JSON null is "not sent" for every field.
NEUTRAL: dict[str, Callable[[Any], bool]] = {
    "n": lambda v: v == 1 and not isinstance(v, bool),
    "logprobs": lambda v: v is False,
    "response_format": lambda v: _format_type(v) == "text",
    "tools": lambda v: v == [],
    "tool_choice": lambda v: v == "none",
    # `true` is OpenAI's default: it changes nothing.
    "parallel_tool_calls": lambda v: v is True,
    "logit_bias": lambda v: v == {},
    "stop_sequences": lambda v: v == [],
    "mcp_servers": lambda v: v == [],
    "store": lambda v: v is False,
    "background": lambda v: v is False,
    "truncation": lambda v: v == "disabled",
    # Feature 30: the defaults, which change nothing (FR-30.2.2).
    "pooling": lambda v: v == "mean",
    "normalize": lambda v: v is False,
    # FR-25.15: the native forward is what every scoring request already gets.
    "scoring_precision": lambda v: v == "native",
    # FR-28.2.2 (2026-11-20): exactly `{"features": []}`, "unsteered for this request". A cell
    # that refuses steering (llama.cpp, scoring, embeddings) never steers, so the empty set changes
    # nothing there; miForge's editor gateway sends it on every turn. Any feature, `sae_id` or
    # other key is not neutral and stays refused. `profile` and `steering_intensity` get no entry:
    # a profile name always names steering, and the dial's `0`/`"off"` are not "no change" when
    # several circuits serve (the manual's editor-endpoint section).
    "steering": is_empty_inline_set,
}

#: Declared fields an engine path does not consume (FR-25.1.2 case b). On llama.cpp the template
#: is baked into the GGUF file and llama-cpp-python's chat handler takes no variables, so
#: `chat_template_kwargs` is unused there (it was logged at info only,
#: `_refuse_unsupported_llamacpp_request`) — EXCEPT on the path where miServer renders the
#: template itself (`ENGINE_USED_WHEN`).
ENGINE_UNUSED: dict[tuple[Endpoint, Engine], frozenset[str]] = {
    (CHAT, LC): frozenset({"chat_template_kwargs"}),
}

#: When a request takes a path that DOES use the cell's `ENGINE_UNUSED` fields. A GGUF chat request
#: with tools, tool-call history or a constrained `response_format` is rendered by miServer, with
#: its `chat_template_kwargs` (2026-11-21). The predicate is the one the service routes on, so the two cannot disagree.
ENGINE_USED_WHEN: dict[tuple[Endpoint, Engine], Callable[[Any], bool]] = {
    (CHAT, LC): llamacpp_renders_template_itself,
}


@dataclass
class PolicyResult:
    """What the route reports: unused field locations, in request order, no duplicates."""

    unused: list[str] = field(default_factory=list)
    endpoint: Endpoint | None = None
    engine: Engine | None = None


def parse_strict(value: str | None) -> bool:
    """`X-miLLM-Strict`: `true`/`1` on; `false`/`0`/absent off; anything else refused.

    A client that wrote `yes` meant strict, and serving it lenient would be the silent drop this
    feature removes (FR-25.2.2).
    """
    if value is None:
        return False
    text = value.strip().lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise InvalidParameterError(
        f"{STRICT_HEADER} must be true, 1, false or 0 (case-insensitive); got {value!r}",
        details={"param": STRICT_HEADER},
    )


def engine_of(row: Any) -> Engine:
    """The engine a model row is served by. `gguf_files` is set at download time, so this is
    knowable with nothing resident (Feature 23)."""
    return Engine.LLAMACPP if getattr(row, "gguf_files", None) else Engine.TRANSFORMERS


def _present(request: Any, name: str) -> tuple[bool, Any, bool]:
    """(sent, value, declared). "Sent" means in the body: a defaulted field is not a presence."""
    if name in type(request).model_fields:
        if name in request.model_fields_set:
            return True, getattr(request, name), True
        return False, None, True
    extra = request.model_extra or {}
    if name in extra:
        return True, extra[name], False
    return False, None, False


#: Declared MESSAGE fields an engine path does not consume. Empty since 2026-11-21: a GGUF chat
#: request carrying tool-call history is rendered by miServer with that history
#: (`llamacpp_renders_template_itself`), so `tool_calls` and `tool_call_id` reach the template on
#: both engines (until then llama.cpp was handed role and content only, and they were reported).
ENGINE_UNUSED_MESSAGE_FIELDS: dict[tuple[Endpoint, Engine], tuple[str, ...]] = {}


def _message_locations(
    request: Any, endpoint: Endpoint | None = None, engine: Engine | None = None
) -> list[str]:
    locations: list[str] = []
    declared_unused = ENGINE_UNUSED_MESSAGE_FIELDS.get((endpoint, engine), ()) if (
        endpoint is not None and engine is not None
    ) else ()
    for i, message in enumerate(getattr(request, "messages", None) or []):
        for name in declared_unused:
            if getattr(message, name, None) is not None:
                locations.append(f"messages[{i}].{name}")
        for key in (getattr(message, "model_extra", None) or {}):
            locations.append(f"messages[{i}].{key}")
    for j, conversation in enumerate(getattr(request, "extra_messages", None) or []):
        for i, message in enumerate(conversation or []):
            for key in (getattr(message, "model_extra", None) or {}):
                locations.append(f"extra_messages[{j}][{i}].{key}")
    return locations


def evaluate(
    request: Any,
    endpoint: Endpoint,
    engine: Engine,
    *,
    strict: bool,
    model_name: str | None = None,
) -> PolicyResult:
    """Apply the output-changing table, then find the unused fields.

    Raises:
        FieldNotHonouredError: a listed field whose outcome here is *refused* (always).
        UnusedFieldsRefusedError: strict mode and at least one unused field.
    """
    refusals: list[tuple[str, str]] = []
    handled: set[str] = set()
    reported: list[str] = []
    for name, cells in OUTPUT_CHANGING.items():
        sent, value, declared = _present(request, name)
        if not sent:
            continue
        outcome = cells[(endpoint, engine)]  # KeyError = an unfilled cell: a defect, not a default
        if isinstance(outcome, Reported):
            # Never in `handled`: an undeclared key is then found again in `model_extra` below.
            if declared and value is not None:
                reported.append(name)
            continue
        handled.add(name)
        if value is None:
            continue  # an explicit null is "not sent"
        neutral = NEUTRAL.get(name, lambda _v: False)(value)
        if isinstance(outcome, Refused):
            if not neutral or outcome.neutral_too:
                refusals.append((name, outcome.reason))
            continue
        # HONOURED. Honouring needs a schema field to read it: a listed field that arrives as an
        # undeclared extra would be dropped while the table says "honoured" — fail closed.
        if not declared and not neutral:
            refusals.append((name, f"`{name}` is not implemented on this endpoint"))
            continue
        if outcome.refuse_if is not None and not neutral:
            reason = outcome.refuse_if(request)
            if reason:
                refusals.append((name, reason))
    if refusals:
        name, reason = refusals[0]
        logger.info(
            "request_field_refused",
            field=name,
            fields=[n for n, _ in refusals],
            endpoint=endpoint.value,
            engine=engine.value,
            reason=reason,
        )
        others = (
            " (also refused: " + ", ".join(f"'{n}'" for n, _ in refusals[1:]) + ")"
            if refusals[1:] else ""
        )
        # The model is named when the caller knows it (Feature 30, FR-30.1.2: a `dimensions`
        # refusal names the model that declares nothing).
        on_model = f" for model '{model_name}'" if model_name else ""
        raise FieldNotHonouredError(
            f"'{name}' is not honoured on /v1/{_path_name(endpoint)}{on_model} with the "
            f"{engine.value} engine: {reason}{others}",
            details={
                "param": name,
                "fields": [n for n, _ in refusals],
                "endpoint": endpoint.value,
                "engine": engine.value,
            },
        )

    unused: list[str] = reported
    for key in (request.model_extra or {}):
        if key not in handled:
            unused.append(key)
    used_when = ENGINE_USED_WHEN.get((endpoint, engine))
    if used_when is None or not used_when(request):
        for name in sorted(ENGINE_UNUSED.get((endpoint, engine), frozenset())):
            if name in request.model_fields_set and getattr(request, name, None) is not None:
                unused.append(name)
    unused.extend(_message_locations(request, endpoint, engine))
    unused = list(dict.fromkeys(unused))

    if unused and strict:
        raise UnusedFieldsRefusedError(
            f"{STRICT_HEADER} is set and this request carries fields the server would not use: "
            + ", ".join(unused),
            details={"param": unused[0], "fields": unused},
        )
    return PolicyResult(unused=unused, endpoint=endpoint, engine=engine)


def evaluate_control(request: Any, path: str, *, strict: bool) -> PolicyResult:
    """The unknown-field rule for a control-plane body (FR-26.1.6): every undeclared key is
    reported, or refused under `X-miLLM-Strict: true`. Nothing here changes an output, so there
    is no table to apply."""
    unused = list(dict.fromkeys(request.model_extra or {}))
    if unused and strict:
        raise UnusedFieldsRefusedError(
            f"{STRICT_HEADER} is set and this request carries fields the server would not use: "
            + ", ".join(unused),
            details={"param": unused[0], "fields": unused},
        )
    if unused:
        logger.warning("request_fields_unused", endpoint=path, fields=unused, count=len(unused))
    return PolicyResult(unused=unused)


def _path_name(endpoint: Endpoint) -> str:
    return "chat/completions" if endpoint is CHAT else endpoint.value


def _sf_string(location: str) -> str:
    """One RFC 8941 sf-string. Field names are client-chosen JSON keys, so `\\` and `"` are
    escaped and every byte outside printable ASCII — CR and LF included, which would otherwise
    split the header — is percent-encoded, as is `%` itself so the encoding is unambiguous."""
    out: list[str] = []
    for byte in location.encode("utf-8"):
        ch = chr(byte)
        if byte == 0x25 or byte < 0x20 or byte > 0x7E:
            out.append(f"%{byte:02X}")
        elif ch in ('"', "\\"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def encode_field_list(locations: list[str], max_bytes: int) -> str:
    """The `X-miLLM-Ignored-Fields` value: an RFC 8941 list of sf-strings, at most `max_bytes`.

    When members are dropped to fit, the last member is `"+N more"` (FR-25.1.6). Returns "" for
    an empty list, and the caller then sets no header (FR-25.1.5).
    """
    members = [_sf_string(loc) for loc in locations]
    for keep in range(len(members), -1, -1):
        parts = members[:keep]
        if keep < len(members):
            parts = parts + [f'"+{len(members) - keep} more"']
        value = ", ".join(parts)
        if len(value) <= max_bytes or keep == 0:
            return value
    return ""  # pragma: no cover - the loop always returns


def log_unused(endpoint: Endpoint, request_id: str, locations: list[str], *, usual: bool = False) -> None:
    """One structured warning per request: endpoint, request id, LOCATIONS. Never values —
    a field's value may be prompt text (FR-25.1.8).

    `usual`: the client sends these with every request, so the line is not a warning (059).
    """
    (logger.info if usual else logger.warning)(
        "request_fields_unused",
        endpoint=endpoint.value,
        request_id=request_id,
        fields=locations,
        count=len(locations),
    )


def apply_request_policy(
    request: Any, endpoint: Endpoint, row: Any, headers: Mapping[str, str]
) -> PolicyResult:
    """The route's single call: parse strict mode, read the engine from the row, evaluate, log.

    Called after the row lookup and before the auto-load, so every refusal here costs no load.
    """
    strict = parse_strict(headers.get(STRICT_HEADER))
    result = evaluate(
        request, endpoint, engine_of(row), strict=strict, model_name=model_name_of(row),
    )
    report_unused(result, endpoint, headers)
    return result


def model_name_of(row: Any) -> str | None:
    """The row's name for refusal messages (Feature 30), or None when it has none."""
    name = getattr(row, "name", None)
    return name if isinstance(name, str) else None


def report_unused(
    result: PolicyResult, endpoint: Endpoint, headers: Mapping[str, str], usual: frozenset[str] = frozenset(),
) -> None:
    """The one `request_fields_unused` log line for a request with unused fields.

    Args:
        usual: names this endpoint's client sends with every request.
    """
    if result.unused:
        request_id = headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        log_unused(endpoint, request_id, result.unused, usual=usual.issuperset(result.unused))


def ignored_fields_header(result: PolicyResult) -> str | None:
    """The header value for a policy result, or None when nothing was ignored."""
    if not result.unused:
        return None
    from miserver.core.config import settings

    return encode_field_list(result.unused, int(settings.IGNORED_FIELDS_HEADER_MAX_BYTES))
