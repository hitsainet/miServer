"""InferenceService: the CBM backend completions (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib
from typing import Any

import asyncio
import uuid
from datetime import datetime
from typing import (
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
    TextCompletionChoice,
    TextCompletionRequest,
    TextCompletionResponse,
    Usage,
)
from miserver.core.errors import (
    ContextLengthExceededError,
)
from miserver.ml.generation_config import GenerationConfig
from miserver.services.agent_requests.context import agent_context
from miserver.services.prompt_encoding import (
    encode_prompt,
    encode_rendered_chat,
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


class CbmMixin:
    """InferenceService: the CBM backend completions (moved from inference_service.py, A29)."""

    async def _cbm_chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Chat completion via ContinuousBatchingManager."""
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        # CBM holds no slot (D-13: weight operations refuse while it runs), so the served model is
        # captured once at entry, before generation, and every response field reads that capture.
        self._capture_served_model()

        # FR-27.8d: the continuous-batching manager scores nothing per request, so the request
        # says `not_scored: continuous_batching`, as the streaming CBM path already did. Detached
        # (FR-27.8h): concurrent CBM requests cannot share the runtime's single context.
        probe_ctx = self._probe_begin_detached(
            completion_id, "continuous_batching",
            execution=ExecutionFacts("cbm", "continuous_batching"),
        )
        probe_verdicts = None
        input_ids: list[int] = []
        reply_text: Optional[str] = None
        # Feature 28: the manager holds no slot and applies no per-request steering; it reads
        # global state, which can move while it generates (`changed` from this epoch).
        entry_epoch = self._current_steering_epoch()
        try:
            prompt = self._format_chat_messages(
                request.messages, request.chat_template_kwargs
            )
            input_ids = encode_rendered_chat(
                self._tokenizer, prompt, return_tensors="pt"
            )["input_ids"][0].tolist()
            gen_config = GenerationConfig.from_request(request)
            # The serial path's check; this delegation had none (hardware acceptance,
            # 2026-09-14, item 7).
            self._check_context_length(len(input_ids), gen_config.max_new_tokens)

            generated_ids, finish_reason = await self._cbm_backend.generate(
                input_ids=input_ids,
                max_new_tokens=gen_config.max_new_tokens,
                request_id=completion_id,
            )

            self._notify_monitoring(request_id=completion_id)

            text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            text, stopped = self._apply_stop_sequences(text, gen_config.stop_sequences)
            if stopped:
                finish_reason = "stop"

            model_name = self._response_model_name()
            message = self._assistant_message(text, prompt)
            reply_text = message.content
            # Before the return: the chat route reads the verdicts straight afterwards.
            await self._rules_finish(probe_ctx, request, reply_text=reply_text)
            await self._report_steering_for_results(probe_ctx, request_id=completion_id, engine="cbm", entry_epoch=entry_epoch)  # G-E
            probe_verdicts = self._probe_finish(probe_ctx)
            await self._report_unrecorded_path(entry_epoch, engine="cbm",
                                               request_id=completion_id)

            return ChatCompletionResponse(
                id=completion_id,
                created=created,
                model=model_name,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=message,
                        finish_reason=finish_reason,
                    )
                ],
                usage=Usage(
                    prompt_tokens=len(input_ids),
                    completion_tokens=len(generated_ids),
                    total_tokens=len(input_ids) + len(generated_ids),
                ),
            )
        finally:
            await self._record_probe_shielded(
                probe_ctx, probe_verdicts, full_ids=input_ids, detached=True,
                reply_text=reply_text,
            )

    async def _cbm_stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[str, None]:
        """Streaming chat completion via CBM."""
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        # CBM holds no slot (D-13: weight operations refuse while it runs), so the served model is
        # captured once at entry, before generation, and every response field reads that capture.
        self._capture_served_model()

        # ⚠ PROBES CANNOT SCORE HERE, AND MUST SAY SO (task 5.8, BR-006).
        #
        # `PROBE_FORCE_SERIAL` normally keeps continuous batching out while anything is armed —
        # but it is a SETTING, and this path does no sensing at all (its only observability call
        # is `_notify_monitoring`). Sensing gets away with relying on its flag alone; a probe
        # cannot, because "a probe never goes silently quiet" is this feature's governing
        # invariant. With the flag off and a probe armed, a verdict would simply be ABSENT — no
        # header, no chunk, no event, no reason — which is the failure the feature exists to
        # prevent, wearing the costume of a normal response.
        #
        # ⚠ DETACHED (FR-27.8h). This used `_probe_begin`, which REGISTERS the context with the
        # runtime's single slot — so a second concurrent CBM request found it occupied, got None,
        # and recorded nothing, and the first request's `_probe_record` could close the second's.
        probe_ctx = self._probe_begin_detached(
            completion_id, "continuous_batching",
            execution=ExecutionFacts("cbm", "continuous_batching"),
        )
        probe_verdicts = None
        #: 038 FR-38.9: why the stream ended early, if it did (a disconnect unless told).
        probe_interrupt = "client_disconnected"
        #: Feature 36: the content deltas as the client receives them (no reasoning).
        visible_reply: list[str] = []
        input_ids: list[int] = []
        entry_epoch = self._current_steering_epoch()

        try:
            model_name = self._response_model_name()

            prompt = self._format_chat_messages(
                request.messages, request.chat_template_kwargs
            )
            input_ids = encode_rendered_chat(
                self._tokenizer, prompt, return_tensors="pt"
            )["input_ids"][0].tolist()
            self._probe_note_prompt_length(probe_ctx, len(input_ids))
            gen_config = GenerationConfig.from_request(request)
            try:
                # The route's check_stream_admission refuses this first; after the
                # 200 a refusal is an error event and [DONE], never a cut-off stream.
                self._check_context_length(len(input_ids), gen_config.max_new_tokens)
            except ContextLengthExceededError as refusal:
                probe_interrupt = "generation_error"
                yield _svc._stream_error_event(refusal)
                yield "data: [DONE]\n\n"
                return
            _splitter = StreamingReasoningSplitter(
                self._prompt_opened_think(prompt)
            )

            # First chunk: role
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

            # Stream tokens from CBM
            token_count = 0
            async for new_token_ids in self._cbm_backend.generate_stream(
                input_ids=input_ids,
                max_new_tokens=gen_config.max_new_tokens,
                request_id=completion_id,
            ):
                # ⚠ EVERY generated id counts (F-1), including one that decodes to nothing (EOS
                # with special tokens skipped, half a multi-byte character): the non-streamed
                # path counts ids, so a stream that counted only text-bearing ids under-reported.
                token_count += len(new_token_ids)
                text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)
                if text:
                    _r, _c = _splitter.feed(text)
                    if _r is None and _c is None:
                        continue        # withheld: a closing tag may be splitting
                    if _c:
                        visible_reply.append(_c)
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

            _fr, _fc = _splitter.flush()
            if _fc:
                visible_reply.append(_fc)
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

            self._notify_monitoring(request_id=completion_id)

            # Final chunk with finish_reason
            finish_reason = self._determine_finish_reason(
                token_count, gen_config.max_new_tokens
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
                # An agent is told its token counts (058). Chat's last chunk here never carried any.
                usage=Usage(prompt_tokens=len(input_ids), completion_tokens=token_count)
                if agent_context(request) is not None else None,
            )
            yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
            # The verdict says `not_scored: continuous_batching` rather than nothing at all.
            await self._rules_finish(probe_ctx, request, reply_text="".join(visible_reply))
            await self._report_steering_for_results(probe_ctx, request_id=completion_id, engine="cbm", entry_epoch=entry_epoch)  # G-E
            probe_verdicts = self._probe_finish(probe_ctx)
            async for extra in self._probe_stream_chunk(
                probe_verdicts, completion_id, created, model_name,
                results=getattr(probe_ctx, "results", None),
            ):
                yield extra
            # FR-28.3.9: the steering chunk on every streaming engine, last before [DONE].
            steering_report = await self._report_unrecorded_path(
                entry_epoch, engine="cbm", request_id=completion_id
            )
            yield self._steering_stream_chunk(steering_report, completion_id, created, model_name)
            yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            probe_interrupt = "cancelled"
            raise
        except Exception:
            probe_interrupt = "generation_error"
            raise
        finally:
            self._probe_mark_interrupted(probe_ctx, probe_verdicts, probe_interrupt)
            # In the `finally`, so a failed or abandoned stream still records (FR-27.8c).
            # `input_ids` is a plain list here; `context_window` accepts either shape. Verdicts on
            # this path are `not_scored: continuous_batching` and so carry no top position, but
            # the ids are passed rather than dropped so this site does not become the one that
            # silently stops producing context if that ever changes.
            await self._record_probe_shielded(
                probe_ctx, probe_verdicts, full_ids=input_ids, detached=True,
                reply_text="".join(visible_reply),
            )

    async def _cbm_text_completion(
        self, request: TextCompletionRequest
    ) -> TextCompletionResponse:
        """Text completion via ContinuousBatchingManager."""
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        # CBM holds no slot (D-13: weight operations refuse while it runs), so the served model is
        # captured once at entry, before generation, and every response field reads that capture.
        self._capture_served_model()

        prompts = (
            request.prompt
            if isinstance(request.prompt, list)
            else [request.prompt]
        )

        choices: list[TextCompletionChoice] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        gen_config = GenerationConfig.from_request(request)

        # FR-27.8d, as in `_cbm_chat_completion`. Detached (FR-27.8h).
        probe_ctx = self._probe_begin_detached(
            completion_id, "continuous_batching",
            execution=ExecutionFacts("cbm", "continuous_batching"),
        )
        probe_verdicts = None
        input_ids: list[int] = []
        entry_epoch = self._current_steering_epoch()
        try:
            for i, prompt_text in enumerate(prompts):
                input_ids = encode_prompt(
                    self._tokenizer, prompt_text, rendered_chat=False,
                    add_special_tokens=request.add_special_tokens, return_tensors="pt",
                )["input_ids"][0].tolist()
                prompt_tokens = len(input_ids)
                self._check_context_length(prompt_tokens, gen_config.max_new_tokens)

                generated_ids, finish_reason = await self._cbm_backend.generate(
                    input_ids=input_ids,
                    max_new_tokens=gen_config.max_new_tokens,
                    request_id=f"{completion_id}-{i}",
                )

                self._notify_monitoring(request_id=completion_id)

                completion_text = self._tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                completion_tokens = len(generated_ids)

                completion_text, stopped = self._apply_stop_sequences(
                    completion_text, gen_config.stop_sequences
                )
                if stopped:
                    finish_reason = "stop"

                choices.append(
                    TextCompletionChoice(
                        index=i,
                        text=completion_text,
                        finish_reason=finish_reason,
                    )
                )

                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens

            model_name = self._response_model_name()
            # Before the return: the completions route reads the verdicts straight afterwards.
            await self._rules_finish(probe_ctx, request, reply_text=_svc._first_reply(choices))
            await self._report_steering_for_results(probe_ctx, request_id=completion_id, engine="cbm", entry_epoch=entry_epoch)  # G-E
            probe_verdicts = self._probe_finish(probe_ctx)
            await self._report_unrecorded_path(entry_epoch, engine="cbm",
                                               request_id=completion_id)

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
            )
        finally:
            await self._record_probe_shielded(
                probe_ctx, probe_verdicts, full_ids=input_ids, detached=True,
                reply_text=_svc._first_reply(choices), n_choices=len(choices) or 1,
            )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "CbmMixin",
]
