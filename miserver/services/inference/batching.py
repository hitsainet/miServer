"""InferenceService: batched generation and its KV-memory chunking (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import asyncio
import dataclasses
import math
import uuid
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)
from miserver.api.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)
from miserver.ml.constrained_decoding import (
    CompiledConstraint,
)
from miserver.ml.generation_config import GenerationConfig
from miserver.services.prompt_encoding import (
    encode_rendered_chat,
    encode_rendered_chats,
)
from miserver.services.inference.request_state import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    note_request_outcome,
    requested_model_name,
    SEED_SCOPE_BATCH_SHAPE,
    _seed_kwargs,
    _first_reply,
)
from miserver.services.probe_runtime import ExecutionFacts  # noqa: E402  (038 FR-38.6)


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


class BatchingMixin:
    """InferenceService: batched generation and its KV-memory chunking (moved from inference_service.py, A29)."""

    async def _generate_batch_chunk(
        self,
        prompts: list[str],
        gen_config: Any,
        completion_id: str,
        chunk_start: int,
    ) -> list[dict]:
        """Generate one chunk as a single batched forward pass.

        Returns one dict per prompt, in input order.
        """
        # LEFT PADDING IS LOAD-BEARING AND ITS FAILURE IS SILENT.
        #
        # transformers defaults to RIGHT padding. For a decoder-only model that
        # puts the pad tokens BETWEEN the prompt and the first generated token,
        # so every row shorter than the longest continues from padding and
        # produces fluent garbage — while the longest row, being unpadded, looks
        # perfect. Nothing raises. Left padding keeps every row's prompt flush
        # against the generation boundary.
        #
        # Passed per-call, never by assigning self._tokenizer.padding_side: that
        # object is shared with the streaming path, embeddings, chat formatting
        # and stop_strings, and a global mutation here would reach all of them.
        inputs = encode_rendered_chats(
            self._tokenizer,
            prompts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
        ).to(self._get_input_device())

        padded_width = inputs["input_ids"].shape[1]
        # One check on the padded width — that is the width the model actually
        # runs — rather than per prompt.
        self._check_context_length(padded_width, gen_config.max_new_tokens)

        generate_kwargs = self._build_generate_kwargs(gen_config, inputs)

        # transformers raises "assisted generate is only supported for
        # batch_size = 1". Drop the draft model for this pass rather than fail;
        # the batch speedup is far larger than the speculative one anyway.
        if generate_kwargs.pop("assistant_model", None) is not None:
            _svc.logger.info(
                "batch_speculative_disabled", batch_size=len(prompts),
                request_id=completion_id,
            )

        outputs = await asyncio.to_thread(
            self._generate_sync, generate_kwargs, **_seed_kwargs(gen_config)
        )

        self._notify_monitoring(request_id=f"{completion_id}:batch_{chunk_start}")

        attention_mask = inputs.get("attention_mask")
        pad_id = generate_kwargs.get("pad_token_id")
        eos_ids = generate_kwargs.get("eos_token_id")
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        eos_set = set(eos_ids or [])

        results: list[dict] = []
        for row_idx in range(len(prompts)):
            # True prompt length is the unpadded count, not the padded width —
            # billing the pad volume would over-report usage on every short row.
            if attention_mask is not None:
                prompt_tokens = int(attention_mask[row_idx].sum())
            else:
                prompt_tokens = padded_width

            generated_ids = self._slice_generated(outputs[row_idx], padded_width)

            # generate() runs until EVERY row finishes, filling rows that
            # stopped early with pad tokens. Without trimming here, a row that
            # stopped at 20 tokens reports the batch's length and inherits the
            # batch's finish_reason — so one long row would make every row in
            # the batch claim "length".
            trimmed = generated_ids
            for pos in range(generated_ids.shape[0]):
                tok = int(generated_ids[pos])
                if tok in eos_set or (pad_id is not None and tok == pad_id):
                    trimmed = generated_ids[:pos + 1]
                    break

            completion_text = self._tokenizer.decode(
                trimmed, skip_special_tokens=True
            )
            completion_tokens = int(trimmed.shape[0])

            completion_text, stopped_by_sequence = self._apply_stop_sequences(
                completion_text, gen_config.stop_sequences
            )

            constraint = getattr(gen_config, "constraint", None)
            if isinstance(constraint, CompiledConstraint):
                finish_reason = self._finish_constrained(constraint, trimmed, completion_text)
                self._log_constrained(constraint, completion_tokens, finish_reason)
            elif stopped_by_sequence:
                finish_reason = "stop"
            else:
                last_token_id = (
                    int(trimmed[-1]) if completion_tokens > 0 else None
                )
                finish_reason = self._determine_finish_reason(
                    completion_tokens,
                    gen_config.max_new_tokens,
                    last_token_id=last_token_id,
                )

            results.append({
                "text": completion_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            })

        return results

    def _project_kv_bytes(self, rows: int, total_len: int) -> Optional[int]:
        """Bytes of KV cache a `rows x total_len` batch would need, or None.

        None means the projection could not be made (an unknown config shape),
        and the caller must then fall back to the row cap rather than to an
        unbounded batch — an unmeasurable batch is not a safe batch.
        """
        try:
            cfg = self._model.config
            layers = getattr(cfg, "num_hidden_layers", None)
            hidden = getattr(cfg, "hidden_size", None)
            heads = getattr(cfg, "num_attention_heads", None)
            kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
            if not all(isinstance(v, int) and v > 0
                       for v in (layers, hidden, heads, kv_heads)):
                return None
            head_dim = getattr(cfg, "head_dim", None) or (hidden // heads)
            # key + value, 2 bytes per element at fp16/bf16 KV.
            return 2 * 2 * rows * total_len * layers * kv_heads * head_dim
        except Exception:
            return None

    def _loaded_gpu_indices(self) -> list[int]:
        """The cards the loaded model holds memory on; empty when none."""
        if not self._model_state.is_loaded:
            return []
        return list(getattr(self._model_state.current, "gpu_indices", None) or [])

    @staticmethod
    def _kv_fits(
        need_mb: int, gpu_indices: list[int], shares: Optional[dict[int, float]] = None
    ) -> tuple[bool, int]:
        """Whether a KV cache of `need_mb` fits on the cards the model lives on.

        This checked GPU 0 whatever card the model was on, so a batch for a
        model on the 3090 was sized by the 3080 Ti's free memory.

        The cache is allocated beside each attention layer, so each card holds
        the share of it that it holds of the layers (`shares`, from the model's
        device map — `gpu_placement.layer_share_by_index`). A split planned
        largest-free-first is deliberately uneven: an even 1/N share asked the
        3080 Ti for as much cache as the 3090 while it held a fraction of the
        layers. A card with no layers is not asked. Without shares, an even
        split.

        Returns:
            (fits, least free MB among the cards asked)
        """
        from miserver.ml.memory_utils import verify_memory_available

        if shares and any(shares.get(index, 0) > 0 for index in gpu_indices):
            asked = {
                index: math.ceil(int(need_mb) * shares[index])
                for index in gpu_indices
                if shares.get(index, 0) > 0
            }
        else:
            even_mb = -(-int(need_mb) // len(gpu_indices))  # ceiling division
            asked = {index: even_mb for index in gpu_indices}
        fits, least_free = True, None
        for index, share_mb in asked.items():
            ok, free_mb = verify_memory_available(share_mb, device=index)
            fits = fits and ok
            least_free = free_mb if least_free is None else min(least_free, free_mb)
        return fits, int(least_free or 0)

    def _chunk_batch_for_memory(
        self, prompts: list[str], max_new_tokens: int
    ) -> list[tuple[int, list[str]]]:
        """Split a batch into chunks that fit, yielding (start_index, chunk).

        Chunking rather than refusing: the caller asked for N conversations and
        gets N back either way, so the API contract does not depend on how much
        VRAM happened to be free. A slow answer beats a 500.
        """
        rows = min(len(prompts), self.MAX_BATCH_ROWS)

        try:
            gpu_indices = self._loaded_gpu_indices()
            if gpu_indices and prompts:
                from miserver.ml.gpu_placement import layer_share_by_index

                shares = layer_share_by_index(self._model, gpu_indices)
                longest = max(
                    len(encode_rendered_chat(self._tokenizer, p)["input_ids"]) for p in prompts
                )
                total_len = longest + max(int(max_new_tokens or 0), 0)
                while rows > 1:
                    projected = self._project_kv_bytes(rows, total_len)
                    if projected is None:
                        break  # unmeasurable -> keep the row cap, do not grow
                    need_mb = int(projected / (1024 * 1024) * 1.2)  # +20% slack
                    ok, available_mb = self._kv_fits(need_mb, gpu_indices, shares)
                    if ok:
                        break
                    rows -= 1
                    _svc.logger.info(
                        "batch_chunk_reduced", rows=rows,
                        needed_mb=need_mb, available_mb=available_mb,
                    )
        except Exception:
            _svc.logger.warning("batch_memory_projection_failed", exc_info=True)

        rows = max(1, rows)
        return [
            (i, prompts[i:i + rows]) for i in range(0, len(prompts), rows)
        ]

    # Batch position IS conversation index in this path: row i of the batch is
    # prompts[i], which is `messages` at 0 and `extra_messages[i-1]` after. The
    # ":batch_i" monitoring tag below therefore names the conversation. (CBM
    # borrows the same suffix for a different quantity; see its docstring.)
    async def _create_batched_chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Generate every conversation in the request in ONE forward pass.

        The weights are read once and amortised across the batch — the vLLM
        mechanism. Measured 5.59x aggregate throughput at batch 8 on
        gemma-4-12B-it. Running the same N as independent concurrent requests
        does NOT do this: each re-reads the full weights, which is why this is
        a batch and why MAX_CONCURRENT_REQUESTS stays at 1.

        The whole batch is ONE request holding ONE queue slot, so the steering
        isolation that the concurrency limit provides is untouched. Steering
        applies uniformly to every row (the delta is expanded over the batch
        dimension in sae_wrapper), which is correct for a single request.

        NOT BIT-REPRODUCIBLE AGAINST SERIAL, and this is inherent rather than a
        defect to be fixed. Measured on gemma-4-12B-it at int8 (2026-08-30):
        a prompt that is the LONGEST in its batch — and therefore receives no
        padding at all — still produces different greedy text at batch 1, 2 and
        4. Each shape is individually deterministic (repeat a shape, get the
        same bytes), so the cause is the batched GEMM's reduction order under
        bitsandbytes dequantisation: tiny FP differences flip a near-tie argmax
        and greedy decoding diverges from that token on.

        Quality is unaffected — over 8 realistic labeling prompts, 5/8 labels
        were identical and the other 3 differed only in wording between equally
        good answers ("physical floor covering" vs "household floor covering"),
        with zero parse failures on either path.

        The consequence that matters: BATCH COMPOSITION IS AN INPUT. For bulk
        labeling that is harmless. For a labeling TRIAL, where the template is
        supposed to be the only variable, it is not — vary the batching and the
        template stops being the only thing that changed. Trials must hold the
        batch size and the panel order fixed, or run serially.
        """
        conversations = [request.messages] + list(request.extra_messages or [])
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())

        # CBM has no batched path. Falling through to it would silently drop
        # every conversation after the first, so serve serially instead: slower
        # than a batch, identical in result.
        if self._use_cbm_for_request(**self._cbm_route_kwargs(request)):
            _svc.logger.info(
                "batch_serialised", reason="cbm_active",
                batch_size=len(conversations), request_id=completion_id,
            )
            return await self._serial_chat_fallback(
                request, conversations, completion_id, created
            )

        rendered = [self._chat_prompt(request, c) for c in conversations]
        prompts = [text for text, _plan in rendered]
        tool_plan = rendered[0][1] if rendered else None
        gen_config = GenerationConfig.from_request(request)
        constraint = await self._compile_constraint(request)
        if constraint is not None:
            # One matcher per row, built per chunk by _build_generate_kwargs (FR-25.10.10).
            gen_config = dataclasses.replace(gen_config, constraint=constraint)

        choices: list[ChatCompletionChoice] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        async with self._admit(requested_model=requested_model_name(request)):
            # Probes (FR-27.8a–c). A batch has no single row to score, so the request says so —
            # `not_scored: batched_request`, as the `n > 1` path does — instead of reaching
            # generation with nothing open, which left the header, the chunk and the event all
            # absent while a probe was armed. Detached: a path that never scores does not use the
            # runtime's shared slot (FR-27.8h). Recorded in the `finally`, so a failed generation
            # still leaves an event (FR-27.8c).
            _probe_ctx = self._probe_begin_detached(
                completion_id, "batched_request",
                execution=ExecutionFacts("transformers", "batched"),
            )
            _probe_verdicts = None
            _steering_snapshot = None
            try:
                _saved_steering = await self._dispatch_request_steering(
                    request, request_id=completion_id
                )

                # Sensing is refused for a batch: hit positions are absolute within
                # a row, and there is no way to attribute them back to a
                # conversation once the rows are padded to a common width. It goes
                # UNSENSED rather than mis-attributed — and it says so, because a
                # sensing path that goes quietly dark while /api/sensing/status
                # still reports armed is the failure this project has shipped
                # before.
                try:
                    if self._armed_sensing_sae() is not None:
                        _svc.logger.info(
                            "sensing_skipped", reason="batched_request",
                            batch_size=len(prompts), request_id=completion_id,
                        )
                except Exception:  # pragma: no cover - never fail a request on this
                    _svc.logger.warning("sensing_skip_log_failed", exc_info=True)

                try:
                    for chunk_start, chunk in self._chunk_batch_for_memory(
                        prompts, gen_config.max_new_tokens
                    ):
                        rows = await self._generate_batch_chunk(
                            chunk, gen_config, completion_id, chunk_start
                        )
                        for offset, row in enumerate(rows):
                            message, called = self._chat_reply(
                                row["text"], chunk[offset], constraint, tool_plan
                            )
                            choices.append(
                                ChatCompletionChoice(
                                    index=chunk_start + offset,
                                    message=message,
                                    finish_reason=(
                                        "tool_calls" if called else row["finish_reason"]
                                    ),
                                )
                            )
                            total_prompt_tokens += row["prompt_tokens"]
                            total_completion_tokens += row["completion_tokens"]
                finally:
                    # Feature 28: capture what the hooks ran under, then restore.
                    _steering_snapshot = self._finish_request_steering(_saved_steering)
                if constraint is not None:
                    note_request_outcome(constrained=constraint.header)
                if gen_config.seed is not None:
                    # Batched rows are deterministic per batch SHAPE only (FR-25.14.1): the batched
                    # GEMM's reduction order depends on the shape, and padding on the other rows.
                    note_request_outcome(seed_scope=self._seed_scope(SEED_SCOPE_BATCH_SHAPE))
                # ⚠ BEFORE the method returns: the chat route reads the ContextVar for
                # `X-miLLM-Probe-Verdicts` straight after it does (FR-27.8b).
                await self._rules_finish(_probe_ctx, request, reply_text=_first_reply(choices))
                await self._report_steering_for_results(_probe_ctx, request_id=completion_id, snapshot=_steering_snapshot)  # G-E
                _probe_verdicts = self._probe_finish(_probe_ctx)
            finally:
                await self._record_probe_shielded(
                    _probe_ctx, _probe_verdicts, full_ids=None, detached=True,
                    # Feature 36: the first conversation's reply; the rest are other rows.
                    reply_text=_first_reply(choices), n_choices=len(prompts),
                )

        # Feature 28: labelled AFTER the slot is released (the snapshot is a memory copy; the
        # reader's database reads hold no slot), before the route reads it.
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
        )

    async def _serial_chat_fallback(
        self,
        request: ChatCompletionRequest,
        conversations: list,
        completion_id: str,
        created: int,
    ) -> ChatCompletionResponse:
        """One conversation at a time, assembled into one batched-shaped response.

        Used when a batch cannot be served as a batch (CBM active, or
        speculative decoding attached — transformers rejects assisted generation
        for batch_size > 1). The contract the caller sees is identical; only the
        throughput differs.
        """
        choices: list[ChatCompletionChoice] = []
        p_tokens = 0
        c_tokens = 0
        for i, conv in enumerate(conversations):
            sub = request.model_copy(
                update={"messages": conv, "extra_messages": None, "n": 1}
            )
            resp = await self.create_chat_completion(sub)
            inner = resp.choices[0] if resp.choices else None
            choices.append(
                ChatCompletionChoice(
                    index=i,
                    message=(
                        inner.message
                        if inner
                        else ChatMessage(role="assistant", content="")
                    ),
                    finish_reason=(inner.finish_reason if inner else "stop"),
                )
            )
            if resp.usage:
                p_tokens += resp.usage.prompt_tokens
                c_tokens += resp.usage.completion_tokens

        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=self._response_model_name(),
            choices=choices,
            usage=Usage(
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=p_tokens + c_tokens,
            ),
        )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "BatchingMixin",
]
