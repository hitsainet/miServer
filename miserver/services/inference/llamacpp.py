"""InferenceService: the llama.cpp (GGUF) generation, tool, grammar and embedding paths (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib

import asyncio
import uuid
from datetime import datetime
from typing import (
    Any,
    AsyncGenerator,
    Optional,
)
from miserver.api.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
    DEFAULT_MAX_TOKENS,
    CompletionTokensDetails,
    Usage,
    constrains_a_document,
    is_empty_inline_set,
    llamacpp_renders_template_itself,
    renders_tools,
)
from miserver.core.errors import (
    ContextLengthExceededError,
    EngineUnsupportedError,
    FieldNotHonouredError,
    ResponseFormatUnsupportedError,
    GenerationAbandonedError,
    MiServerError,
)
from miserver.ml.constrained_decoding import (
    constrained_header,
    schema_name,
    schema_of,
)
from miserver.ml.embedding_pooling import (
    EmbeddingOptions,
    NonFiniteEmbeddingError,
)
from miserver.ml.generation_config import GenerationConfig
from miserver.services.agent_requests.context import agent_context, loaded_again
from miserver.services.prompt_encoding import (
    llamacpp_completion_prompt,
)
from miserver.services.tool_calls import (
    carries_tool_history,
    plan_tools,
    stream_deltas,
)
from miserver.services.generation_stop import (
    TIME as _STOPPED_BY_TIME,
    BlockingPull,
    ClientWatch,
    GenerationAbandoned,
    GenerationStop,
    completions_carry,
    run_in_thread,
    watch_client,
)
from miserver.services.reasoning_split import (
    StreamingReasoningSplitter,
)
from miserver.services.probe_runtime import ExecutionFacts  # noqa: E402  (038 FR-38.6)


class _Origin:
    """Stands in for `miserver.services.inference_service` until first use, then is replaced by it.

    The moved methods read that module's globals as `_svc.<name>` at call time, so a patch on the
    service module (its `torch`, `logger`, helpers) reaches them exactly as before the split. The
    import is lazy because the service module imports this one.
    """

    def __getattr__(self, name: str) -> Any:
        global _svc
        _svc = importlib.import_module("miserver.services.inference_service")
        return getattr(_svc, name)


_svc: Any = _Origin()


class LlamaCppMixin:
    """InferenceService: the llama.cpp (GGUF) generation, tool, grammar and embedding paths (moved from inference_service.py, A29)."""

    @staticmethod
    def _translate_llamacpp_error(exc: Exception) -> Exception:
        """Turn llama.cpp's bare ValueErrors into errors that mean something.

        It signals an oversized prompt as `ValueError: Requested tokens (4703)
        exceed context window of 4096`, which propagates as an unhandled
        exception and reaches the client as a 500. That is the wrong answer in
        the way that matters: a 500 invites a retry, and an oversized prompt
        will fail identically every time.
        """
        text = str(exc)
        if "exceed context window" in text or "exceeds context window" in text:
            return ContextLengthExceededError(
                f"{text}. The model is serving a smaller context than its file "
                "declares because the larger one did not fit in VRAM — see the "
                "context_length in GET /api/health/inference. Shorten the "
                "prompt, raise GGUF_CONTEXT_LENGTH, or use a smaller "
                "quantization."
            )
        return exc

    def _llamacpp_continuation_prompt(self, messages: list[dict]) -> Optional[str]:
        """A prompt that CONTINUES a partial assistant turn, or None.

        THE BUG THIS FIXES. An OpenAI client that offers "continue" — Open WebUI
        does — resends the conversation with the truncated answer as a trailing
        assistant message. `create_chat_completion` applies the GGUF's baked-in
        template to that list, and every such template CLOSES the last turn:

            no trailing assistant : ...<|turn>model\n<|channel>thought\n<channel|>
            trailing assistant    : ...<|turn>model\nPARTIAL<turn|>\n

        Sealed with `<turn|>`, the model cannot do anything but start a new
        answer. Observed on both GGUF models here: gemma restated its whole
        explanation from the top ("It looks like your previous message had a
        technical glitch... Let's start fresh"), and the Qwen reasoning model
        re-opened and restarted its <think> block three times, because the
        template re-opens the thought channel on every fresh turn.

        The fix is the same one HuggingFace calls `continue_final_message`:
        render the prompt for everything BEFORE the partial with a generation
        prompt, then append the partial text raw. The turn stays open and the
        model resumes mid-sentence.

        Returns None whenever continuation does not apply or cannot be done
        safely — an ordinary request, an empty partial, or a model whose
        template is unreadable. The caller then takes the normal path, so a
        failure here costs the continuation feature and never the request.
        """
        if not messages or messages[-1].get("role") != "assistant":
            return None
        partial = messages[-1].get("content") or ""
        if not partial.strip():
            # An empty trailing assistant turn is how some clients ask for a
            # FRESH answer. Continuing it would append to nothing.
            return None

        try:
            model = self._model
            template = (getattr(model, "metadata", None) or {}).get(
                "tokenizer.chat_template"
            )
            if not template:
                return None

            # Token TEXT, not ids: the template interpolates the strings.
            inner = model._model
            eos = inner.token_get_text(model.token_eos())
            bos = inner.token_get_text(model.token_bos())

            # Rendered with jinja2 DIRECTLY rather than through
            # llama_cpp.llama_chat_format.Jinja2ChatFormatter. That class does
            # the same thing, but importing it ties this behaviour to
            # llama-cpp-python internals that have moved between versions, and
            # makes the whole feature untestable anywhere the wheel is not
            # installed — which is every developer machine here, though not CI.
            # A capability that can only be exercised in CI is one nobody can
            # iterate on.
            # `create_completion` adds the vocabulary's BOS itself; a render that already begins
            # with it would start with two (prompt_encoding.llamacpp_completion_prompt).
            return llamacpp_completion_prompt(
                model,
                _svc._render_chat_template(template, list(messages[:-1]), bos=bos, eos=eos) + partial,
                bos,
            )
        except Exception as exc:  # noqa: BLE001
            # Never let this break a request. A model whose template does not
            # render is served the ordinary way — it restarts, which is the old
            # behaviour, rather than failing outright.
            _svc.logger.warning(
                "llamacpp_continuation_prompt_failed",
                error=str(exc)[:200],
                detail="serving as a fresh turn; the answer will not continue",
            )
            return None

    def _llamacpp_sync(
        self, messages: list[dict], params: dict, stop: Optional[GenerationStop] = None
    ) -> dict:
        """Blocking llama.cpp call, for `generation_stop.run_in_thread`.

        `create_chat_completion` applies the chat template baked into the GGUF
        file. We deliberately do NOT pre-format the prompt with
        `_format_chat_messages` first: that would apply a template twice, once
        from a HuggingFace tokenizer this model does not have and once inside
        llama.cpp, producing doubled control tokens.

        `stop` (2026-11-22): the call carries its criterion, so a disconnect ends it within a token
        (`GenerationAbandoned` raised) and a `max_time_s` deadline ends it as a LENGTH stop.
        `create_chat_completion` takes no `stopping_criteria` in llama-cpp-python 0.3.36, so the
        criterion rides on the inner `create_completion` its chat handler makes
        (`generation_stop.completions_carry`).
        """
        from miserver.ml.llamacpp_modes import generation_mode

        stop = stop if stop is not None else GenerationStop()
        stop.raise_if_abandoned()
        criteria = stop.criteria()
        prompt = self._llamacpp_continuation_prompt(messages)
        # Suite tracker 1.9: an embedding-mode context answers with EMPTY content.
        with generation_mode(self._model):
            if prompt is not None:
                # RAW completion, deliberately. create_chat_completion would
                # re-template and re-seal the turn we are trying to keep open.
                raw = self._model.create_completion(
                    prompt=prompt, stopping_criteria=criteria, **params
                )
                out = _svc._completion_as_chat(raw)
            else:
                with completions_carry(self._model, criteria):
                    out = self._model.create_chat_completion(messages=messages, **params)
        stop.raise_if_abandoned()
        if criteria.fired == _STOPPED_BY_TIME:
            # llama.cpp reports a stopping criterion as "stop"; the deadline is a length stop.
            for choice in out.get("choices") or []:
                choice["finish_reason"] = "length"
        return out

    def _refuse_max_time_off_llamacpp(self, request: Any, endpoint: str) -> None:
        """`max_time_s` on the transformers engine: refused, never accepted and ignored (the route's
        policy refuses it before any load; this is the defence for a direct caller)."""
        if getattr(request, "max_time_s", None) is None or not self.is_model_loaded() \
                or self._engine_is_llamacpp():
            return
        path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
        raise FieldNotHonouredError(
            f"'max_time_s' is not honoured on {path} with the transformers engine: it is served "
            "with the llama.cpp engine only, where every generation call carries the stop.",
            details={"param": "max_time_s", "fields": ["max_time_s"], "endpoint": endpoint,
                     "engine": "transformers"},
        )

    @staticmethod
    def _carry_abandonment(
        generate_kwargs: dict, stop: GenerationStop, client: Optional[ClientWatch]
    ) -> None:
        """A watched transformers `generate()` stops on the request's abandonment (2026-11-22):
        the same event criterion the streaming path installs. Unwatched, the kwargs are untouched."""
        if client is None:
            return
        criteria = _svc._make_event_stopping_criteria(stop.event)
        if criteria is not None:
            generate_kwargs["stopping_criteria"] = criteria

    @staticmethod
    def _abandoned(
        stop: GenerationStop, *, endpoint: str, engine: str, request_id: str, stream: bool = False
    ) -> GenerationAbandonedError:
        """Log `generation_abandoned` (once) and the error the request unwinds with."""
        stop.log_abandoned(endpoint=endpoint, engine=engine, request_id=request_id, stream=stream)
        return GenerationAbandonedError(
            "The client disconnected, so generation was stopped.",
            details={"tokens_generated": stop.tokens, "elapsed_s": stop.elapsed_s(),
                     "reason": stop.abandon_reason},
        )

    @staticmethod
    def _refuse_llamacpp_steering(request: Any) -> None:
        """Steering of any kind on llama.cpp: refused, never quietly unsteered (FR-28.1.9).

        Shared by chat (both paths) and, since Feature 28 gave text completions the steering
        fields, `_llamacpp_text_completion`. The request policy refuses these from a GGUF model
        ROW before any load; this is the defence in depth for a direct caller (Feature 26).

        `steering: {"features": []}` exactly is NOT refused (2026-11-20, FR-25.3.4): it asks for
        an unsteered answer, which is the only answer this engine gives. Any other inline set is.
        """
        steering = getattr(request, "steering", None)
        if (getattr(request, "profile", None)
                or getattr(request, "steering_intensity", None) is not None
                or (steering is not None and not is_empty_inline_set(steering))):
            raise EngineUnsupportedError(
                "Steering requires forward hooks on a PyTorch module tree, which "
                "the llama.cpp engine does not have. Load a transformers-served "
                "model to steer.",
                details={"param": "steering" if getattr(request, "steering", None) is not None
                         else ("profile" if getattr(request, "profile", None)
                               else "steering_intensity")},
            )

    def _refuse_unsupported_llamacpp_request(
        self, request: ChatCompletionRequest, *, streaming: bool = False
    ) -> None:
        """Refuse the chat features this engine cannot honour.

        SHARED BY BOTH the streaming and non-streaming paths, and that sharing is
        the point. These guards lived inside `_llamacpp_chat_completion` alone,
        so adding a streaming generator beside it bypassed every one of them —
        and each bypass is SILENT. A steered streaming request would have served
        unsteered output rather than refusing, which is the exact failure this
        codebase has recorded twice.

        Raising rather than degrading: a quietly unsteered answer, or a response
        carrying one choice where three were asked for, looks like success.
        """
        if getattr(request, "extra_messages", None):
            raise EngineUnsupportedError(
                "Batched conversations are not supported on the llama.cpp engine."
            )
        self._refuse_llamacpp_steering(request)
        # chat_template_kwargs is IGNORED here, not refused, and the difference
        # matters more than the principle it bends.
        #
        # miWorkbench's labeling service sends {"enable_thinking": False} on EVERY
        # request (openai_labeling_service.py:270), on the documented premise
        # that "a template that does not reference the variable ignores it".
        # That premise held for every transformers-served model and is false for
        # this engine, so refusing turned "labeling with a GGUF judge" into a
        # 400 on every call — not a degraded result, a total failure.
        #
        # Ignoring is defensible here in a way it would not be for steering,
        # because nothing downstream is silently wrong: the caller asked to
        # suppress a reasoning block, we cannot, and the reasoning arrives in
        # the completion where miWorkbench's own _strip_think already handles the
        # exact shape a template-opened GGUF produces (its case (c),
        # openai_labeling_service.py:1287 — reasoning with a CLOSING tag only).
        # Steering ignored would serve unsteered text that looks steered; this
        # is visible in the output and already handled.
        #
        # Logged, never silent, so an unhonoured instruction is discoverable.
        #
        # Since 2026-11-21 a request with tools or tool-call history is rendered by miServer
        # (`_llamacpp_tool_run`), WITH its chat_template_kwargs, so only the other path ignores them.
        if getattr(request, "chat_template_kwargs", None) and not \
                llamacpp_renders_template_itself(request):
            _svc.logger.info(
                "chat_template_kwargs_ignored",
                engine="llamacpp",
                keys=sorted(request.chat_template_kwargs),
                detail=(
                    "llama.cpp applies the template baked into the GGUF file "
                    "and exposes no way to pass variables into it"
                ),
            )
        # Feature 25 defence in depth: the request policy and the schema refuse these before any
        # load; a direct caller (Feature 26) must not reach here and be served with the field
        # dropped. Non-streaming structured output IS served here since 2026-11-20 (a grammar,
        # `_llamacpp_grammar`); the stream applies none, so it is refused (T-59), and so is a
        # partial assistant turn, which `_llamacpp_sync` continues with a raw completion whose
        # document a grammar could not pick up mid-way.
        if _svc._constraint_type(getattr(request, "response_format", None)) is not None:
            if streaming:
                raise ResponseFormatUnsupportedError(
                    "response_format with stream=true is not supported in this release (T-59).",
                    details={"param": "response_format"},
                )
            continues = getattr(request, "continues_assistant_turn", None)
            if callable(continues) and continues():
                raise FieldNotHonouredError(
                    "'response_format' is not honoured on /v1/chat/completions with the llamacpp "
                    "engine: the last message is a partial assistant turn, which this engine "
                    "continues, and a grammar cannot constrain the rest of a document.",
                    details={"param": "response_format", "fields": ["response_format"],
                             "endpoint": "chat", "engine": "llamacpp"},
                )
        # Function calling (2026-11-21): the route refuses these before the load; a direct caller
        # (Feature 26) must not reach generation with a stop string that could cut a constrained
        # call, or with a partial assistant turn this engine would continue into one.
        if renders_tools(request):
            if getattr(request, "stop", None):
                raise FieldNotHonouredError(
                    "'stop' is not honoured on /v1/chat/completions with the llamacpp engine when "
                    "tools are sent: a tool call is generated under a grammar, and a stop string "
                    "could end it part-way.",
                    details={"param": "stop", "fields": ["stop"], "endpoint": "chat",
                             "engine": "llamacpp"},
                )
            continues = getattr(request, "continues_assistant_turn", None)
            if callable(continues) and continues():
                raise FieldNotHonouredError(
                    "'tools' is not honoured on /v1/chat/completions with the llamacpp engine: the "
                    "last message is a partial assistant turn, which this engine continues, and a "
                    "tool call is generated under a grammar from its first character.",
                    details={"param": "tools", "fields": ["tools"], "endpoint": "chat",
                             "engine": "llamacpp"},
                )
        # The reasoning allowance (2026-11-21): the route's policy refuses it off its one path (a
        # constrained document) and at or above max_tokens; a direct caller must not reach
        # generation with an allowance nothing reads, or one that leaves the document nothing.
        if getattr(request, "max_reasoning_tokens", None) is not None:
            from miserver.api.request_policy import _reasoning_allowance_refusal

            why = _reasoning_allowance_refusal(request)
            if why:
                raise FieldNotHonouredError(
                    "'max_reasoning_tokens' is not honoured on /v1/chat/completions with the "
                    f"llamacpp engine: {why}",
                    details={"param": "max_reasoning_tokens", "fields": ["max_reasoning_tokens"],
                             "endpoint": "chat", "engine": "llamacpp"},
                )
        if (getattr(request, "n", 1) or 1) > 1:
            # The transformers path documents and honours n > 1. This one builds
            # exactly one choice, so an unguarded n=3 returned a single-choice
            # response with no error — the quiet degradation every other branch
            # here refuses. A client demultiplexing on `index` silently loses
            # two thirds of what it asked for.
            raise EngineUnsupportedError(
                "n > 1 is not supported on the llama.cpp engine in this "
                "release: it returns one completion per request. Send n "
                "separate requests, or use a transformers-served model."
            )

    def _llamacpp_grammar(self, response_format: Any) -> Any:
        """The llama.cpp grammar for a `response_format`, or None for none / `text` (2026-11-20).

        Built with llama-cpp-python's OWN converter (`llamacpp_tools.schema_grammar`, the steps
        its `response_format` path calls) and handed to `create_chat_completion` as `grammar=`.
        llama-cpp-python's `response_format` argument is deliberately NOT used: in 0.3.36 it
        reads only `{"type": "json_object", "schema"?}`, so OpenAI's `json_schema` would reach
        generation with NO grammar, and a schema that fails to convert falls back to plain JSON.
        Both are the silent degradation this engine refuses everywhere else.

        `from_string` does not parse in 0.3.36; llama.cpp parses natively when sampling starts and
        returns no sampler for a grammar it rejects. So the grammar is parsed here, once, against
        the resident vocabulary (`_llamacpp_grammar_parses`) and refused if it does not.

        Raises:
            FieldNotHonouredError: the schema does not convert, or the grammar does not parse.
        """
        kind = _svc._constraint_type(response_format)
        if kind is None:
            return None
        import json as _json

        def refuse(why: str) -> FieldNotHonouredError:
            return FieldNotHonouredError(
                "'response_format' is not honoured on /v1/chat/completions with the llamacpp "
                f"engine: {why}",
                details={"param": "response_format", "fields": ["response_format"],
                         "endpoint": "chat", "engine": "llamacpp",
                         "schema_name": schema_name(response_format)},
            )

        try:
            from llama_cpp.llama_grammar import JSON_GBNF, LlamaGrammar, SchemaConverter
        except ImportError as exc:  # a GGUF model cannot load without it either
            raise refuse("llama-cpp-python is not installed in this process") from exc
        try:
            if kind == "json_schema":
                # Annotation-only subschemas (and `{}`) as the converter's any-value rule
                # (2026-11-21, `json_schema_subset.for_llamacpp_converter`).
                from miserver.api.json_schema_subset import for_llamacpp_converter

                # 2026-11-21: the converter's string character admits raw control characters,
                # which JSON forbids, so such a document failed validation (a 500). Made JSON's.
                # 2026-12-31: optional properties in any order (`schema_grammar`, `any_order`).
                from miserver.services.llamacpp_tools import schema_grammar

                grammar = LlamaGrammar.from_string(
                    schema_grammar(
                        SchemaConverter, for_llamacpp_converter(schema_of(response_format))
                    ),
                    verbose=False,
                )
            else:
                # JSON_GBNF's root is `object`: json_object means one JSON object.
                grammar = LlamaGrammar.from_string(JSON_GBNF, verbose=False)
        except Exception as exc:  # noqa: BLE001 - the converter raises bare Exceptions/asserts
            raise refuse(
                f"the schema could not be converted to a llama.cpp grammar ({str(exc)[:200]})"
            ) from exc
        if not self._llamacpp_grammar_parses(grammar):
            raise refuse("llama.cpp rejected the grammar built from the schema")
        return grammar

    def _llamacpp_grammar_parses(self, grammar: Any) -> bool:
        """Whether llama.cpp itself accepts `grammar` for the resident model's vocabulary.

        The same native call `LlamaSampler.add_grammar` makes, whose NULL result llama-cpp-python
        would add to the sampler chain unchecked. Created and freed here; nothing is kept.
        """
        import llama_cpp

        with self._model_state.reading():
            vocab = self._model._model.vocab
            sampler = llama_cpp.llama_sampler_init_grammar(
                vocab, grammar._grammar.encode("utf-8"), grammar._root.encode("utf-8")
            )
            if not sampler:
                return False
            llama_cpp.llama_sampler_free(sampler)
            return True

    def _finish_llamacpp_constrained(
        self, response_format: Any, finish_reason: str, text: Optional[str], tokens: int
    ) -> str:
        """FR-25.12 on llama.cpp: a document the model ended ("stop") is VALIDATED with
        `jsonschema` (a 500 `constrained_output_invalid` if it fails, never a 200), and one the
        budget ended stays "length", whether or not its partial text parses. The header names
        the constraint that was applied."""
        if finish_reason != "length":
            try:
                _svc.validate_output(text or "", response_format)
            except MiServerError as exc:
                _svc.logger.error(
                    "constrained_output_invalid",
                    engine="llamacpp",
                    schema_name=schema_name(response_format),
                    length=len(text or ""),
                    reason=exc.message,
                )
                raise
            finish_reason = "stop"
        _svc.note_request_outcome(constrained=constrained_header(response_format))
        _svc.logger.info(
            "constrained_generation",
            engine="llamacpp",
            format=constrained_header(response_format),
            schema_name=schema_name(response_format),
            tokens=tokens,
            finish_reason=finish_reason,
        )
        return finish_reason

    def _llamacpp_params(self, gen_config: Any, request: ChatCompletionRequest) -> dict:
        """Map a request onto create_chat_completion's keyword arguments.

        Shared so the two paths cannot sample differently for the same request.
        """
        params: dict[str, Any] = {
            "max_tokens": gen_config.max_new_tokens,
            "temperature": gen_config.temperature,
            "top_p": gen_config.top_p,
            # The transformers path HONOURS these (see _build_generate_kwargs),
            # so dropping them here would make the same request sample
            # differently depending on which engine happens to hold the model —
            # a quiet degradation of exactly the kind this path refuses
            # elsewhere. llama.cpp takes both under the same names.
            "frequency_penalty": gen_config.frequency_penalty,
            "presence_penalty": gen_config.presence_penalty,
        }
        # gen_config already normalised str-or-list into a list; re-deriving it
        # from request.stop was a second implementation of the same rule.
        if gen_config.stop_sequences:
            params["stop"] = list(gen_config.stop_sequences)
        # T-61, measured 2026-10-06 on the 3090 (LFM2.5-1.2B-Instruct Q4_K_M, temperature 1.0):
        # seed 7 twice in one instance AND in a fresh instance gave byte-identical text, and
        # seed 8 differed. So the seed is forwarded, not refused (025_FTASKS 6.6).
        if gen_config.seed is not None:
            params["seed"] = gen_config.seed
        return params

    def _llamacpp_messages(self, request: ChatCompletionRequest) -> list[dict]:
        """The message list llama.cpp templates internally."""
        return [{"role": m.role, "content": m.content or ""} for m in request.messages]

    def _llamacpp_call_grammar(
        self, fmt: str, tools: Any, *, allowed: frozenset[str], parallel: bool
    ) -> tuple[str, Any]:
        """The call grammar for `tools`: its text, and the grammar parsed against the resident vocabulary.

        Raises:
            FieldNotHonouredError: the grammar does not build or parse (`param: tools`).
        """
        from miserver.services import llamacpp_tools as lt

        try:
            from llama_cpp.llama_grammar import LlamaGrammar, SchemaConverter
        except ImportError as exc:  # a GGUF model cannot load without it either
            raise lt.refuse_tools("llama-cpp-python is not installed in this process") from exc
        converter = lt.order_free(SchemaConverter)(
            prop_order={}, allow_fetch=False, dotall=False, raw_pattern=False
        )
        text = lt.build_call_grammar(fmt, tools, allowed=allowed, parallel=parallel, converter=converter)
        try:
            grammar = LlamaGrammar.from_string(text, verbose=False)
        except Exception as exc:  # noqa: BLE001
            raise lt.refuse_tools(f"the tool-call grammar could not be built ({str(exc)[:200]})") from exc
        if not self._llamacpp_grammar_parses(grammar):
            raise lt.refuse_tools("llama.cpp rejected the grammar built from the tools")
        return text, grammar

    def _llamacpp_tool_run(
        self, request: ChatCompletionRequest, document_grammar: Any = None, *, count_only: bool = False
    ) -> Any:
        """`_build_tool_run`, with the model kept open: this runs before the slot, where no unload waits for it."""
        with self._model_state.reading():
            return self._build_tool_run(request, document_grammar, count_only=count_only)

    def _build_tool_run(self, request: ChatCompletionRequest, document_grammar: Any, *, count_only: bool) -> Any:
        """Prepare a GGUF chat request that miServer renders ITSELF (function calling, 2026-11-21):
        one with tools, or with tool-call history, or a constrained `response_format`
        (`llamacpp_renders_template_itself`).

        A constrained `response_format` (structured thinking, 2026-11-21) runs in "document" mode
        with `document_grammar` (`_llamacpp_grammar`'s): free reasoning within the allowance when
        the rendered prompt opens `<think>`, then the document under the grammar. Returns None for
        such a request on a GGUF file with no chat template and no tool history: there is nothing
        to render, so it takes llama-cpp-python's handler with the grammar from the first token,
        as before (its `chat_template_kwargs` logged as ignored).

        Off the event loop and BEFORE the slot, like the response_format grammar: the GGUF's own
        `tokenizer.chat_template` rendered with the tools, the history and `chat_template_kwargs`
        (`llamacpp_tools.render_chat_prompt`), tokenized as llama-cpp-python's chat handler
        tokenizes; and, with tools, the call grammar built (`build_call_grammar`, the converter
        llama-cpp-python's own `response_format` path uses) and parsed natively against the resident
        vocabulary. Anything that cannot be honoured refuses here, before a token is generated.

        `count_only` stops at the prompt's tokens: no grammar is built, and the run must not be generated from (058).

        Raises:
            FieldNotHonouredError: no chat template (`param: tools`, or `messages` for history
                alone); a template that takes no tools, or whose call format has no grammar here;
                a template that raises; a grammar that does not build or parse.
        """
        from types import SimpleNamespace

        from miserver.services import llamacpp_tools as lt

        model = self._model
        shows_tools = renders_tools(request)
        history = carries_tool_history(request.messages)
        # tools with a constrained response_format are refused by the schema, so no plan here.
        document = not shows_tools and constrains_a_document(request)
        if document and document_grammar is None:
            raise FieldNotHonouredError(
                "'response_format' is not honoured on /v1/chat/completions with the llamacpp "
                "engine: it reached generation without a compiled grammar.",
                details={"param": "response_format", "fields": ["response_format"],
                         "endpoint": "chat", "engine": "llamacpp"},
            )
        param = ("tools" if shows_tools else
                 "messages" if history or not document else "response_format")

        def refuse(why: str) -> FieldNotHonouredError:
            name = {"tools": "'tools'", "messages": "tool-call history in 'messages'",
                    "response_format": "'response_format'"}[param]
            return FieldNotHonouredError(
                f"{name} is not honoured on /v1/chat/completions with the llamacpp engine: {why}",
                details={"param": param, "fields": [param], "endpoint": "chat",
                         "engine": "llamacpp"},
            )

        template = (getattr(model, "metadata", None) or {}).get("tokenizer.chat_template")
        if not isinstance(template, str) or not template:
            if document and not history:
                if request.chat_template_kwargs:
                    _svc.logger.info(
                        "chat_template_kwargs_ignored", engine="llamacpp",
                        keys=sorted(request.chat_template_kwargs),
                        detail="this GGUF file carries no chat template to give them to",
                    )
                return None
            raise refuse("this GGUF file carries no chat template (tokenizer.chat_template), so "
                         "the tools and the history cannot be rendered in the model's own format")
        plan = plan_tools(request, SimpleNamespace(chat_template=template)) if shows_tools else None
        if plan is not None and plan.fmt not in lt.GGUF_FORMATS:
            raise refuse(lt.UNCONSTRAINED_FORMAT.format(fmt=plan.fmt))

        inner = model._model
        eos_id, bos_id = model.token_eos(), model.token_bos()
        eos = inner.token_get_text(eos_id) if eos_id != -1 else ""
        bos = inner.token_get_text(bos_id) if bos_id != -1 else ""

        messages = lt.history_messages(request.messages)
        partial: Optional[str] = None
        if plan is None and request.continues_assistant_turn():
            # History alone, ending in a partial answer: continued, as `_llamacpp_sync` continues
            # one (the turn is rendered open and the partial appended).
            partial = messages[-1].get("content") or ""
            messages = messages[:-1]
        try:
            prompt = lt.render_chat_prompt(
                template, messages, bos=bos, eos=eos,
                tools=(plan.template_tools or None) if plan is not None else None,
                tool_choice=lt.choice_value(request.tool_choice) if plan is not None else None,
                template_kwargs=request.chat_template_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - third-party template code inside a model file
            raise refuse(f"the model's chat template could not render this request "
                         f"({str(exc)[:200]})") from exc
        opened = lt.prompt_opens_think(prompt)
        if partial is not None:
            opened = opened and lt.THINK_CLOSE not in partial
            prompt = prompt + partial

        grammar_text = grammar = None
        if plan is not None and not count_only:
            forced = lt.forced_name(request.tool_choice)
            grammar_text, grammar = self._llamacpp_call_grammar(
                plan.fmt, plan.grammar_tools,
                allowed=frozenset({forced}) if forced else plan.names, parallel=plan.parallel,
            )
        allowance: Optional[int] = None
        reserve = 0
        if document or plan is not None:
            # The reasoning allowance (a prompt-opened `<think>` block, documents and tools alike).
            allowance = lt.reasoning_allowance(
                request.max_tokens or DEFAULT_MAX_TOKENS, request.max_reasoning_tokens
            )
        if document:
            grammar = document_grammar
            grammar_text = getattr(document_grammar, "_grammar", None)
        elif plan is not None and not count_only:
            # What an "auto" answer holds back so a call it opens late still fits.
            forced = lt.forced_name(request.tool_choice)
            shortest = lt.shortest_call(
                plan.fmt, plan.grammar_tools, frozenset({forced}) if forced else plan.names
            )
            reserve = len(model.tokenize(shortest.encode("utf-8"), add_bos=False,
                                         special=True)) + lt.CALL_MARGIN
        tokens = model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        return lt.LlamaToolRun(
            prompt=prompt, prompt_tokens=list(tokens), opened_think=opened, plan=plan,
            mode="document" if document else lt.plan_mode(plan, request.tool_choice),
            grammar_text=grammar_text, grammar=grammar,
            schemas=lt.schemas_by_name(plan.tools) if plan is not None else {},
            reasoning_allowance=allowance, call_reserve=reserve,
            check_arguments=agent_context(request) is None,
        )

    def _llamacpp_tool_sync(self, generation: Any) -> Any:
        """Blocking: run a prepared `llamacpp_tools.ToolGeneration` to the end (for to_thread)."""
        from miserver.ml.llamacpp_modes import generation_mode

        with generation_mode(self._model):
            for _ in generation.events():
                pass
        return generation.result

    def _llamacpp_tool_message(self, run: Any, result: Any) -> ChatMessage:
        """The assistant message for a tool run: the reasoning split by the prompt miServer
        rendered (so a template-opened `<think>` block is `reasoning_content`), the calls, and
        `content` null when there is no text beside them."""
        if run.mode == "document":
            # Split by construction, not by searching the text: the reasoning is what phase 1
            # generated, the content exactly the document the grammar produced.
            return ChatMessage(role="assistant", content=result.text,
                               reasoning_content=result.reasoning)
        message = self._assistant_message(result.text, run.prompt)
        if not result.tool_calls:
            return message
        return ChatMessage(
            role="assistant", content=(message.content or "").strip() or None,
            reasoning_content=message.reasoning_content, tool_calls=result.tool_calls,
        )

    def _log_llamacpp_tool_run(
        self, run: Any, result: Any, stop: Optional[GenerationStop] = None
    ) -> None:
        """One line per tool run: what was asked and what came back, never any text."""
        _svc.logger.info(
            "llamacpp_tool_generation",
            stopped_by=stop.stopped_by if stop is not None else None,
            format=run.plan.fmt if run.plan is not None else None,
            mode=run.mode,
            opened_think=run.opened_think,
            calls=len(result.tool_calls),
            names=[c["function"]["name"] for c in result.tool_calls],
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            prompt_tokens_read=result.prompt_tokens_read,
            completion_tokens=result.completion_tokens,
            reasoning_tokens=result.reasoning_tokens,
            reasoning_allowance=run.reasoning_allowance,
            reasoning_cut_short=result.reasoning_cut_short,
            think_misclosed=result.think_misclosed,
            call_unopened=result.call_unopened,
        )

    async def _llamacpp_chat_completion(
        self, request: ChatCompletionRequest, *, client: Optional[ClientWatch] = None
    ) -> ChatCompletionResponse:
        """Non-streaming chat through llama.cpp.

        `client` (2026-11-22): the HTTP client, watched from before the slot is taken until the
        answer is ready; a disconnect stops generation within a token, releases the slot and
        raises `GenerationAbandonedError`. Every llama.cpp call carries the request's stop
        (`generation_stop`), which also ends free generation at `max_time_s`.

        The streaming counterpart is `_llamacpp_stream_chat_completion`; both
        share the guards and the parameter mapping so one request cannot be
        refused on one path and quietly served on the other.

        Anything this engine cannot honour REFUSES rather than degrading quietly
        — a silently unsteered answer, or an embedding computed by a different
        method than the caller expects, is worse than a clear error.
        """
        self._refuse_unsupported_llamacpp_request(request)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        gen_config = GenerationConfig.from_request(request)

        params = self._llamacpp_params(gen_config, request)
        messages = self._llamacpp_messages(request)
        # Structured output (2026-11-20): the grammar is built and parsed BEFORE the slot, off
        # the event loop, and refused there if it cannot be; it is the only constraint applied.
        response_format = getattr(request, "response_format", None)
        grammar = await asyncio.to_thread(self._llamacpp_grammar, response_format)
        # Function calling and structured thinking (2026-11-21): tools, tool-call history or a
        # constrained response_format are rendered by miServer (`llamacpp_tools`); a call, or the
        # document after any reasoning block, is generated under a grammar. Prepared here, before
        # the slot. The document's grammar travels in the run, never as a free-phase parameter.
        tool_run = (await asyncio.to_thread(self._llamacpp_tool_run, request, grammar)
                    if llamacpp_renders_template_itself(request) else None)
        if grammar is not None and tool_run is None:
            # No template to render (llama-cpp-python's handler): the grammar from the first token.
            params["grammar"] = grammar
        # 2026-11-22: the request's stop (a disconnect, `max_time_s`), carried by every call.
        stop = GenerationStop(getattr(request, "max_time_s", None))

        async with watch_client(stop, client), \
                self._admit(requested_model=_svc.requested_model_name(request)):
            _entry_epoch = self._current_steering_epoch()
            # FR-27.8f: llama.cpp exposes no hook, so a probe cannot score here — and says so
            # rather than reaching generation silently. Arming refuses on this engine, so in
            # production nothing is armed and this is None; it lets the path guard hold on every
            # path with no exemption (FR-27.9).
            _probe_ctx = self._probe_begin_detached(
                completion_id, "engine_unsupported",
                execution=ExecutionFacts("llamacpp", "serial"),
            )
            _probe_verdicts = None
            _message: Optional[ChatMessage] = None
            try:
                if tool_run is not None:
                    from miserver.services.llamacpp_tools import ToolGeneration

                    try:
                        result = await run_in_thread(
                            stop, self._llamacpp_tool_sync,
                            ToolGeneration(self._model, tool_run, params, stop),
                        )
                    except GenerationAbandoned:
                        raise self._abandoned(stop, endpoint="chat", engine="llamacpp",
                                              request_id=completion_id) from None
                    except MiServerError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        raise self._translate_llamacpp_error(exc) from exc
                    self._log_llamacpp_tool_run(tool_run, result, stop)
                    _message = self._llamacpp_tool_message(tool_run, result)
                    finish_reason = result.finish_reason
                    raw = {"usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    }}
                    if result.reasoning_tokens is not None:
                        raw["usage"]["reasoning_tokens"] = result.reasoning_tokens
                else:
                    try:
                        raw = await run_in_thread(stop, self._llamacpp_sync, messages, params, stop)
                    except GenerationAbandoned:
                        raise self._abandoned(stop, endpoint="chat", engine="llamacpp",
                                              request_id=completion_id) from None
                    except Exception as exc:  # noqa: BLE001
                        raise self._translate_llamacpp_error(exc) from exc
                    choice_raw = (raw.get("choices") or [{}])[0]
                    # ⚠ SPLIT, AS THE STREAMING PATH SPLITS (pre-existing defect fixed in Feature
                    # 36). `_llamacpp_stream_chat_completion` routes a `<think>` block to
                    # `reasoning_content` through `StreamingReasoningSplitter(False)`; this path put
                    # the raw text, reasoning included, in `content` — so the same GGUF request
                    # answered differently streamed and not. `split_reasoning(text, False)` is the
                    # same rule.
                    _message = self._assistant_message(
                        (choice_raw.get("message") or {}).get("content") or ""
                    )
                    # llama.cpp reports its own reason; fall back to "stop" rather than inventing a
                    # length claim we did not observe.
                    finish_reason = choice_raw.get("finish_reason") or "stop"
                if grammar is not None:
                    finish_reason = self._finish_llamacpp_constrained(
                        response_format, finish_reason, _message.content,
                        int((raw.get("usage") or {}).get("completion_tokens", 0)),
                    )
                stop.log_time_stop(endpoint="chat", engine="llamacpp", request_id=completion_id,
                                   finish_reason=finish_reason)
                await self._rules_finish(_probe_ctx, request, reply_text=_message.content if _message is not None else None)
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id, engine="llamacpp", entry_epoch=_entry_epoch)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx)
            finally:
                # llama.cpp tokenizes internally; there are no served ids to give a context window.
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=None, detached=True,
                    reply_text=_message.content if _message is not None else None,
                )
            # Feature 28: entries are expected empty here (an SAE attaches to transformers only).
            await self._report_unrecorded_path(_entry_epoch, engine="llamacpp",
                                               request_id=completion_id)

        usage_raw = raw.get("usage") or {}

        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=self._response_model_name(),
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=_message,
                    finish_reason=finish_reason,
                )
            ],
            usage=ChatUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
                # OpenAI's field, where miServer counted the reasoning block itself.
                completion_tokens_details=(
                    CompletionTokensDetails(reasoning_tokens=int(usage_raw["reasoning_tokens"]))
                    if "reasoning_tokens" in usage_raw else None
                ),
            ),
        )

    async def _llamacpp_stream_chat_completion(
        self, request: ChatCompletionRequest, *, client: Optional[ClientWatch] = None
    ) -> AsyncGenerator[str, None]:
        """Streaming chat through llama.cpp, as SSE strings.

        Yields the SAME framed strings as the transformers path — role-only
        first chunk, content chunks, a final chunk carrying finish_reason and
        usage, then `data: [DONE]`. The route does no framing of its own, so
        matching that sequence exactly is the whole contract.

        MUCH THINNER than the transformers path, and deliberately so. llama.cpp
        already yields OpenAI-shaped `chat.completion.chunk` dicts, so there is
        no token reassembly; and its generator is PULL-based, so there is no
        producer thread and no five-second join.

        ⚠ A PULL CAN STILL BE LONG, and that is why the stream carries a stop (2026-11-22). One
        `next()` of a tool run is a whole grammar-constrained call phase (a non-streamed
        `create_completion`), and the slot used to be released, on a disconnect, while that
        `next()` was still running in its executor thread: generation went on unseen, and the next
        request could enter the same, non-thread-safe `Llama` context. Now every llama.cpp call
        carries the request's stop (`generation_stop`); on ANY exit the stop is set abandoned
        (unless the stream finished), the in-flight `next()` is awaited (`BlockingPull.aclose`,
        bounded, through the cancellation) and only then is the stream closed and the slot
        released. `client` is watched too (Starlette's own disconnect listener exists only for
        ASGI servers older than spec 2.4), and `max_time_s` ends free generation as a length stop.
        """
        self._refuse_unsupported_llamacpp_request(request, streaming=True)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        gen_config = GenerationConfig.from_request(request)

        # `prompt_opened_think=False`, and it cannot be otherwise here.
        # reasoning_split's contract is that this is "knowable exactly — it is
        # the string the template produced", which holds only because the
        # transformers path produces that string itself. llama.cpp applies the
        # template INTERNALLY, so miServer never sees it.
        #
        # Consequence, stated precisely: for a model whose template opens
        # `<think>`, `reasoning_content` stays empty and the trace is delivered
        # inline in `content`. NOTHING IS LOST — a client that parses think tags
        # itself renders it correctly, and Open WebUI has a setting for exactly
        # this. What is lost is the wire-level split, which a client relying on
        # the `reasoning_content` convention would want.
        #
        # This is reasoning_split's own safe default: a visible trace beats an
        # answer moved into reasoning_content and looking like data loss.
        params = self._llamacpp_params(gen_config, request)
        messages = self._llamacpp_messages(request)
        # Function calling (2026-11-21), as in `_llamacpp_chat_completion`: prepared before the
        # slot. miServer rendered this prompt, so here it DOES know whether `<think>` was opened.
        # An agent request (057) was rendered when it was counted, before its 200: that run is used.
        agent = agent_context(request)
        tool_run = agent.prepared_run if agent is not None else None
        if tool_run is None and llamacpp_renders_template_itself(request):
            tool_run = await asyncio.to_thread(self._llamacpp_tool_run, request)
        splitter = StreamingReasoningSplitter(tool_run.opened_think if tool_run is not None
                                              else False)
        # Suite tracker 1.9: the context leaves embedding mode for the WHOLE pull-based stream
        # (entered when the stream opens, restored in the `finally` after it is closed) — an
        # embedding-mode context streams empty deltas.
        import contextlib

        from miserver.ml.llamacpp_modes import generation_mode

        _mode = contextlib.ExitStack()
        # 2026-11-22: the request's stop (a disconnect, `max_time_s`), carried by every call.
        stop = GenerationStop(getattr(request, "max_time_s", None))
        #: The free phase's criterion (None for a tool run, whose phases carry their own).
        _criteria: list[Any] = []

        def _open_stream():
            _mode.enter_context(generation_mode(self._model))
            stop.raise_if_abandoned()
            if tool_run is not None:
                from miserver.services.llamacpp_tools import ToolGeneration, as_chat_chunks

                return as_chat_chunks(ToolGeneration(self._model, tool_run, params, stop))
            criteria = stop.criteria()
            _criteria.append(criteria)
            # SAME continuation branch as the non-streaming path. Open WebUI
            # streams, so a fix applied only to the blocking path would leave
            # the actual user-facing case broken — which is exactly how the
            # llama.cpp guards diverged once before.
            prompt = self._llamacpp_continuation_prompt(messages)
            if prompt is not None:
                return _svc._completion_chunks_as_chat(
                    self._model.create_completion(
                        prompt=prompt, stream=True, stopping_criteria=criteria, **params
                    )
                )
            # The criteria bind when the stream is created, so the carry spans the call only.
            with completions_carry(self._model, criteria):
                return self._model.create_chat_completion(
                    messages=messages, stream=True, **params
                )

        # HELD FOR THE WHOLE GENERATOR, not just the first chunk. `Llama` is not
        # thread-safe and owns a single C++ context; releasing between chunks
        # would let a second request interleave into it.
        async with watch_client(stop, client), self._admit(
            raise_refusal=False, requested_model=_svc.requested_model_name(request)
        ) as refusal:
            refusal = refusal or loaded_again(request, self)
            if refusal is not None:
                yield _svc._stream_error_event(refusal)
                yield "data: [DONE]\n\n"
                return
            # Inside the slot (032 FR-32.6.8): every chunk names what serves THIS stream.
            model_name = self._response_model_name()
            stream = None
            _pull: Optional[BlockingPull] = None
            _finished = False
            token_count = 0
            #: F-1: the generated text as llama.cpp yielded it, counted in TOKENS at the end.
            _raw_pieces: list[str] = []
            finish_reason = "stop"
            _entry_epoch = self._current_steering_epoch()
            # FR-27.8f, as in `_llamacpp_chat_completion`. Recorded in the `finally` below.
            _probe_ctx = self._probe_begin_detached(
                completion_id, "engine_unsupported",
                execution=ExecutionFacts("llamacpp", "serial"),
            )
            _probe_verdicts = None
            #: 038 FR-38.9: why the stream ended early, if it did (a disconnect unless told).
            _probe_interrupt = "client_disconnected"
            #: Feature 36: the content deltas exactly as the client receives them (no reasoning).
            _visible_reply: list[str] = []
            #: Function calling (2026-11-21): the tool run's calls and its own token counts.
            _tool_calls: list = []
            _tool_result: Any = None
            try:
                try:
                    stream = await run_in_thread(stop, _open_stream)
                except GenerationAbandoned:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise self._translate_llamacpp_error(exc) from exc

                yield self._sse(
                    ChatCompletionChunk(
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
                )

                _pull = BlockingPull(stream)
                async for raw in _pull:
                    if stop.abandoned:
                        # The client went: stop pulling (the call already ended within a token).
                        raise GenerationAbandoned(stop.abandon_reason or "abandoned")
                    choice = (raw.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    if raw.get("tool_run_result") is not None:
                        _tool_result = raw["tool_run_result"]
                        if agent is not None:
                            agent.prompt_tokens_read = _tool_result.prompt_tokens_read
                            agent.stop_sequence = _tool_result.stop_sequence
                        _tool_calls = list((choice.get("delta") or {}).get("tool_calls") or [])
                    piece = (choice.get("delta") or {}).get("content")
                    if not piece:
                        continue
                    token_count += 1
                    _raw_pieces.append(piece)

                    reasoning, content = splitter.feed(piece)
                    if reasoning is None and content is None:
                        # Withheld: a `</think>` may be splitting across chunks.
                        continue
                    if content:
                        _visible_reply.append(content)
                    yield self._sse(
                        ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=model_name,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0,
                                    delta=ChatCompletionChunkDelta(
                                        content=content, reasoning_content=reasoning
                                    ),
                                    finish_reason=None,
                                )
                            ],
                        )
                    )

                flushed_reasoning, flushed_content = splitter.flush()
                if flushed_content:
                    _visible_reply.append(flushed_content)
                if flushed_reasoning is not None or flushed_content is not None:
                    yield self._sse(
                        ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=model_name,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0,
                                    delta=ChatCompletionChunkDelta(
                                        content=flushed_content,
                                        reasoning_content=flushed_reasoning,
                                    ),
                                    finish_reason=None,
                                )
                            ],
                        )
                    )

                if _criteria and _criteria[0].fired == _STOPPED_BY_TIME:
                    # The deadline ended free generation: a length stop (llama.cpp says "stop").
                    finish_reason = "length"
                stop.log_time_stop(endpoint="chat", engine="llamacpp", request_id=completion_id,
                                   stream=True)
                if _tool_result is not None:
                    self._log_llamacpp_tool_run(tool_run, _tool_result, stop)
                if _tool_calls:
                    # OpenAI's shape: each call whole in one delta, with its index.
                    yield self._sse(
                        ChatCompletionChunk(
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
                        )
                    )
                    finish_reason = "tool_calls"

                yield self._sse(
                    ChatCompletionChunk(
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
                            prompt_tokens=self._llamacpp_prompt_tokens(messages),
                            completion_tokens=self._llamacpp_stream_completion_tokens(
                                "".join(_raw_pieces), token_count
                            ),
                        ) if _tool_result is None else ChatUsage(
                            # The tool run counted its own: the rendered prompt, every phase.
                            prompt_tokens=_tool_result.prompt_tokens,
                            completion_tokens=_tool_result.completion_tokens,
                            completion_tokens_details=(
                                CompletionTokensDetails(
                                    reasoning_tokens=_tool_result.reasoning_tokens)
                                if _tool_result.reasoning_tokens is not None else None
                            ),
                        ),
                    )
                )
                await self._rules_finish(_probe_ctx, request, reply_text="".join(_visible_reply))
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id, engine="llamacpp", entry_epoch=_entry_epoch)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx)
                async for _probe_extra in self._probe_stream_chunk(
                    _probe_verdicts, completion_id, created, model_name,
                    results=getattr(_probe_ctx, "results", None),
                ):
                    yield _probe_extra
                # FR-28.3.9: the steering chunk on every streaming engine, last before [DONE].
                _steering_report = await self._report_unrecorded_path(
                    _entry_epoch, engine="llamacpp", request_id=completion_id
                )
                yield self._steering_stream_chunk(
                    _steering_report, completion_id, created, model_name
                )
                _finished = True
                yield "data: [DONE]\n\n"

            except asyncio.CancelledError:
                _probe_interrupt = "cancelled"
                raise
            except GenerationAbandoned:
                # The client went (the watcher): nothing is sent, and the `finally` logs it.
                _probe_interrupt = "client_disconnected"
            except MiServerError as exc:
                # A tool call that failed its validation (2026-11-21): the 200 is committed, so the
                # error goes out as the same SSE event a refusal does, naming its code.
                _probe_interrupt = "generation_error"
                _finished = True  # generation ended with the error: nothing is in flight
                _svc.logger.error("llamacpp_streaming_refusal", code=exc.code, reason=exc.message[:200])
                yield _svc._stream_error_event(exc)
                yield "data: [DONE]\n\n"
            except Exception:  # noqa: BLE001
                _probe_interrupt = "generation_error"
                _finished = True  # generation ended with the error: nothing is in flight
                # The status and headers are long since committed, so this
                # cannot become an HTTP error: it has to go out as an SSE event
                # and still close the stream, exactly as the transformers path
                # does for a crashed generation thread.
                _svc.logger.exception("llamacpp_streaming_error")
                yield (
                    'data: {"error":{"message":"An internal server error '
                    'occurred during streaming","type":"server_error",'
                    '"code":"streaming_error"}}\n\n'
                )
                yield "data: [DONE]\n\n"
            finally:
                # THIS is the abort (2026-11-22). Any exit before the stream finished (a client
                # disconnect cancels this generator at an `await`, or closes it at a `yield`; an
                # error; the watcher) sets the stop, so the llama.cpp call running in the executor
                # ends within a token; the in-flight `next()` is AWAITED before the stream is
                # closed (closing a generator another thread is executing raises "generator
                # already executing", and was swallowed) and before the slot is released below.
                if not _finished and not stop.abandoned:
                    stop.abandon(_probe_interrupt)
                if _pull is not None:
                    await _pull.aclose()
                elif stream is not None:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:  # noqa: BLE001
                            _svc.logger.warning("llamacpp_stream_close_failed")
                if stop.abandoned:
                    stop.log_abandoned(endpoint="chat", engine="llamacpp",
                                       request_id=completion_id, stream=True)
                _mode.close()  # back to embedding mode, after sampling has stopped
                self._probe_mark_interrupted(_probe_ctx, _probe_verdicts, _probe_interrupt)
                # llama.cpp tokenizes internally; there are no served ids to give a context window.
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=None, detached=True,
                    reply_text="".join(_visible_reply),
                )

    def _llamacpp_prompt_tokens(self, messages: list[dict]) -> int:
        """Best-effort prompt token count for the final chunk's usage.

        llama.cpp never puts `usage` on a stream chunk, so this is measured
        here rather than reported. It tokenizes the concatenated message text,
        which is close but NOT the templated prompt llama.cpp actually consumed
        — the template adds control tokens this cannot see. Approximate and
        honest beats absent; zero would be a false measurement.
        """
        try:
            text = "\n".join(m.get("content") or "" for m in messages)
            return len(self._model.tokenize(text.encode("utf-8")))
        except Exception:  # noqa: BLE001 - usage must never fail a stream
            return 0

    def _llamacpp_stream_completion_tokens(self, text: str, chunk_count: int) -> int:
        """A llama.cpp stream's `completion_tokens`, in TOKENS (F-1, 038 window 2026-10-29).

        llama.cpp yields TEXT deltas and holds text back while it might be a stop sequence or half
        a multi-byte character, so one delta can carry several tokens: counting deltas (as this
        path did) under-reports. The delivered text is tokenized with the model's own vocabulary —
        the non-streamed path's `usage` (llama.cpp's own count, EOS excluded) for the same text.
        NOT "`length` means `max_tokens`": llama.cpp also says `length` when the context fills.
        The chunk count is the answer only when tokenizing fails.
        """
        if not text:
            return 0
        try:
            return len(self._model.tokenize(text.encode("utf-8"), add_bos=False, special=True))
        except Exception:  # noqa: BLE001 - usage must never fail a stream
            return chunk_count

    @staticmethod
    def _sse(chunk: Any) -> str:
        """Frame a chunk as an SSE `data:` line, matching the transformers path."""
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    async def _llamacpp_text_completion(
        self, request: Any, *, client: Optional[ClientWatch] = None
    ) -> Any:
        """Plain text completion through llama.cpp.

        `client` and the stop (2026-11-22), as in `_llamacpp_chat_completion`: every prompt's
        `create_completion` carries the request's stop; a disconnect ends it within a token and
        starts no further prompt, and `max_time_s` ends it (and every later prompt) as a length
        stop.

        Ollama serves `/v1/completions` from a GGUF file, so refusing it here
        made miServer strictly less capable as a general-purpose offline server for
        no reason a caller could act on — `Llama.create_completion` is right
        there. The only genuine gap was that the transformers path reaches
        through `self._tokenizer`, which is None on this engine.
        """
        from miserver.api.schemas.openai import (
            TextCompletionChoice,
            TextCompletionResponse,
        )

        prompts = request.prompt if isinstance(request.prompt, list) else [request.prompt]
        gen_config = GenerationConfig.from_request(request)
        params = self._llamacpp_params(gen_config, request)

        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        choices: list[Any] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # 2026-11-22: the request's stop (a disconnect, `max_time_s`), carried by every call.
        stop = GenerationStop(getattr(request, "max_time_s", None))

        def _complete(text: str) -> dict:
            from miserver.ml.llamacpp_modes import generation_mode

            stop.raise_if_abandoned()
            criteria = stop.criteria()
            # Suite tracker 1.9: an embedding-mode context completes with empty text.
            with generation_mode(self._model):
                raw = self._model.create_completion(
                    prompt=text, stopping_criteria=criteria, **params
                )
            stop.raise_if_abandoned()
            if criteria.fired == _STOPPED_BY_TIME:
                # llama.cpp reports a stopping criterion as "stop"; the deadline is a length stop.
                for choice in raw.get("choices") or []:
                    choice["finish_reason"] = "length"
            return raw

        # Feature 28 gave text completions the steering fields; refused here as on chat.
        self._refuse_llamacpp_steering(request)
        async with watch_client(stop, client), \
                self._admit(requested_model=_svc.requested_model_name(request)):
            _entry_epoch = self._current_steering_epoch()
            # FR-27.8f, as in `_llamacpp_chat_completion`.
            _probe_ctx = self._probe_begin_detached(
                completion_id, "engine_unsupported",
                execution=ExecutionFacts("llamacpp", "serial"),
            )
            _probe_verdicts = None
            try:
                for index, prompt_text in enumerate(prompts):
                    try:
                        raw = await run_in_thread(stop, _complete, prompt_text)
                    except GenerationAbandoned:
                        raise self._abandoned(stop, endpoint="completions", engine="llamacpp",
                                              request_id=completion_id) from None
                    choice_raw = (raw.get("choices") or [{}])[0]
                    usage_raw = raw.get("usage") or {}
                    total_prompt_tokens += int(usage_raw.get("prompt_tokens", 0))
                    total_completion_tokens += int(usage_raw.get("completion_tokens", 0))
                    choices.append(
                        TextCompletionChoice(
                            index=index,
                            text=choice_raw.get("text") or "",
                            # llama.cpp's own reason, not a default we did not observe.
                            finish_reason=choice_raw.get("finish_reason") or "stop",
                        )
                    )

                stop.log_time_stop(endpoint="completions", engine="llamacpp",
                                   request_id=completion_id)
                await self._rules_finish(_probe_ctx, request, reply_text=choices[0].text if choices else None)
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id, engine="llamacpp", entry_epoch=_entry_epoch)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx)
            finally:
                # llama.cpp tokenizes internally; there are no served ids to give a context window.
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=None, detached=True,
                    reply_text=choices[0].text if choices else None, n_choices=len(prompts),
                )
            await self._report_unrecorded_path(_entry_epoch, engine="llamacpp",
                                               request_id=completion_id)

        return TextCompletionResponse(
            id=completion_id,
            created=created,
            model=self._response_model_name(),
            choices=choices,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
        )

    async def _refuse_on_llamacpp(self, what: str) -> None:
        """Refuse an operation the llama.cpp engine cannot perform.

        Explicit refusal, never a quiet degradation. A streamed response that
        silently arrives in one chunk, or an embedding computed by a different
        method than the caller expects, is a wrong answer wearing a right
        answer's shape.
        """
        raise EngineUnsupportedError(
            f"{what} is not supported on the llama.cpp engine in this release."
        )

    async def _llamacpp_embeddings(self, request: Any) -> Any:
        """Embeddings from a GGUF model.

        Refused in the first increment on the reasoning that llama.cpp needs
        `embedding=True` at CONSTRUCTION and pools internally, so parity would
        mean quietly returning differently-computed vectors. Both halves of that
        turned out to be wrong, and measuring settled it:

          * one instance serves BOTH — but only because generation switches the context OUT of
            embedding mode (`miserver/ml/llamacpp_modes.generation_mode`). The original claim, that
            the same handle "answered create_chat_completion on the RTX 3090", did not hold for
            every model: LFM2.5-1.2B-Instruct-GGUF answered 200 with EMPTY content (suite
            tracker 1.9, reproduced on CPU 2026-10-16).
          * the pooling is not different. The transformers path mean-pools the
            last hidden layer; LLAMA_POOLING_TYPE_MEAN is the same strategy, so
            the vectors are comparable in METHOD rather than merely both being
            called embeddings.

        Feature 30: pooling is fixed at construction, so only `mean` is served (the request
        policy refuses `last` and `cls` before any load; the guard here is defence in depth).
        `normalize` is applied here, after the engine. Every input is tokenised with the
        instance's own tokenizer and checked against `_embedding_limit()` before the first
        `create_embedding` call, so the engine never truncates. Tokenising runs inside the
        slot: an unload frees the model the tokenizer belongs to.

        The load-time flag is `settings.GGUF_ENABLE_EMBEDDINGS` (default on;
        measured cost 6.7% of generation throughput). When it is off the model
        was built without embedding support and llama.cpp raises — surfaced here
        as a clear refusal naming the setting, rather than the library's error.
        """
        from miserver.api.schemas.openai import EmbeddingData, EmbeddingResponse

        texts = request.input if isinstance(request.input, list) else [request.input]
        param_for_string = isinstance(request.input, str)
        options = EmbeddingOptions(pooling=request.pooling, normalize=request.normalize)
        encoding_format = getattr(request, "encoding_format", "float") or "float"
        if options.pooling != "mean":
            raise EngineUnsupportedError(
                f"pooling '{options.pooling}' is not served on a GGUF model: llama.cpp fixes "
                "pooling when the model is loaded, and miServer loads GGUF models with mean pooling.",
                details={"param": "pooling"},
            )

        embeddings_data: list[Any] = []
        total_tokens = 0

        def _embed(text: str) -> tuple[list[float], int]:
            raw = self._model.create_embedding(text)
            vector = raw["data"][0]["embedding"]
            # With pooling enabled this is a flat vector; with pooling NONE it
            # would be per-token. Flatten defensively rather than emit a nested
            # list that a client would read as a batch.
            if vector and isinstance(vector[0], list):
                vector = [sum(col) / len(col) for col in zip(*vector)]
            used = int((raw.get("usage") or {}).get("prompt_tokens", 0))
            return vector, used

        async with self._admit(requested_model=_svc.requested_model_name(request)):
            handle = self._model
            counts = [len(handle.tokenize(text.encode("utf-8"))) for text in texts]
            self._check_embedding_lengths(
                counts, self._embedding_limit(), param_for_string=param_for_string
            )
            for index, text in enumerate(texts):
                try:
                    vector, used = await asyncio.to_thread(_embed, text)
                except Exception as exc:  # noqa: BLE001
                    # The INSTANCE says whether it was built with embeddings, not the setting:
                    # GGUF_ENABLE_EMBEDDINGS is read at load, and a change since (or a load that
                    # fell back) would word this error wrongly in either direction.
                    from miserver.ml.llamacpp_modes import has_embeddings as llamacpp_has_embeddings

                    if not llamacpp_has_embeddings(handle):
                        raise EngineUnsupportedError(
                            "This GGUF model was loaded without embedding "
                            "support. Set GGUF_ENABLE_EMBEDDINGS=true and "
                            "reload the model: llama.cpp can only enable it at "
                            "construction."
                        ) from exc
                    raise

                try:
                    values = _svc.finalize_vector(vector, options.normalize)
                except NonFiniteEmbeddingError as exc:
                    raise self._embedding_vector_invalid(
                        index, exc, param_for_string=param_for_string
                    ) from exc
                total_tokens += used
                embeddings_data.append(
                    EmbeddingData(index=index, embedding=_svc._encode_embedding(values, encoding_format))
                )

        return EmbeddingResponse(
            data=embeddings_data,
            model=self._response_model_name(),
            usage=Usage(
                prompt_tokens=total_tokens,
                completion_tokens=0,
                total_tokens=total_tokens,
            ),
        )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "LlamaCppMixin",
]
