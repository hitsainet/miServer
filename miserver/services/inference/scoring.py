"""InferenceService: text and chat scoring and next-token logits (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib

import asyncio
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
    ChatLogprobAlternative,
    ChatLogprobs,
    ChatLogprobToken,
    ChatMessage,
    CompletionLogprobs,
    TextCompletionChoice,
    TextCompletionRequest,
    TextCompletionResponse,
    Usage,
)
from miserver.core.errors import (
    EngineUnsupportedError,
    InvalidScoringRequestError,
    NoChatTemplateError,
    ScoringNumericalError,
    ScoringPrecisionUnavailableError,
    GenerationOutOfMemoryError,
    MiServerError,
)
from miserver.services.prompt_encoding import (
    encode_prompt,
)
if TYPE_CHECKING:
    from miserver.services.inference_service import ScoreSpec
from miserver import telemetry as _telemetry  # noqa: E402  (038 S2: spans; off means a direct call)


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


class ScoringMixin:
    """InferenceService: text and chat scoring and next-token logits (moved from inference_service.py, A29)."""

    async def _score_text_completion(
        self, request: TextCompletionRequest
    ) -> TextCompletionResponse:
        """One forward pass per prompt; the next token's log-probabilities in OpenAI's shape.

        What a typed-decision judge reads its answer from (see `next_token_scores`). Probe and
        sensing hooks see no open request here, so they record nothing — a judge's prompt is not
        user traffic.

        ⚠ UNSTEERED, like embeddings (review round 1, M1). A judge's whole output is a probability;
        a steering profile left on the model would bias every verdict and nothing in the response
        would say so. Scoring runs with every attached SAE suppressed.
        """
        if request.wants_float32_scores() and self._engine_is_llamacpp():
            # FR-25.15.5: named as the precision refusal it is (the route's policy refuses a GGUF
            # scoring request earlier, before any load; this is the service's own guard).
            from miserver.services.float32_scoring import refuse_if_not_castable

            refuse_if_not_castable(self._model_state.current, llamacpp=True)
        if self._engine_is_llamacpp():
            raise EngineUnsupportedError(
                "Scoring mode (logprobs / allowed_token_ids) needs the transformers engine; the "
                "loaded model runs on llama.cpp, which exposes no per-token distribution here."
            )
        prompts = request.prompt if isinstance(request.prompt, list) else [request.prompt]
        # ⚠ 038 FR-38.15 (12.5a R1): a scoring request opens no probe context, so `_probe_begin`
        # never states its span's engine and mode; it says them here (one transformers forward
        # per prompt, `pack_size=1`).
        _telemetry.note_execution(_svc.SCORING_EXECUTION)

        async with self._admit(requested_model=_svc.requested_model_name(request)):
            if request.wants_float32_scores():
                # FR-25.15: the float32 forward, or a 409 naming why not — never a native answer.
                scored = await self._score_prompts_float32(
                    prompts,
                    add_special_tokens=request.add_special_tokens,
                    allowed=request.allowed_token_ids,
                    temperature=request.temperature,
                    top_k=request.logprobs or 0,
                )
                _extension_out: list = []
            else:
                scored = await self._score_prompts(
                    prompts,
                    add_special_tokens=request.add_special_tokens,
                    allowed=request.allowed_token_ids,
                    temperature=request.temperature,
                    top_k=request.logprobs or 0,
                    activations_request=request,
                    extension_out=(_extension_out := []),
                    pack_size=1,
                )
                if request.scoring_precision == "native":
                    _svc.note_request_outcome(scoring_precision="native")
            response = self._text_scoring_response(request, prompts, scored, _extension_out)
        # X-09 (FR-28.3.1): scoring runs under `_unsteered`, so its report is the constant `none`.
        self._publish_scoring_steering_report()
        return response

    def _text_scoring_response(
        self, request: TextCompletionRequest, prompts: list[str], scored: list[tuple[Any, int]],
        extension_out: list,
    ) -> TextCompletionResponse:
        """The `/v1/completions` scoring body for `scored` — ONE builder for the synchronous path
        and a packed batch row (Feature 26), so the two cannot drift. Called inside the slot (it
        decodes with the tokenizer an unload deletes)."""
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        choices: list[TextCompletionChoice] = []
        prompt_total = 0

        def key(token_id: int) -> str:
            if request.return_tokens_as_token_ids:
                return f"token_id:{token_id}"
            return self._tokenizer.decode([token_id])

        for index, (prompt_text, (scores, prompt_tokens)) in enumerate(zip(prompts, scored, strict=True)):
            choices.append(
                TextCompletionChoice(
                    index=index,
                    text=self._tokenizer.decode([scores.chosen_id]),
                    finish_reason="length",
                    # `allowed_token_ids` alone constrains the token without asking for
                    # scores; vLLM then returns `logprobs: null`, and so does this.
                    logprobs=None if request.logprobs is None else CompletionLogprobs(
                        tokens=[key(scores.chosen_id)],
                        token_logprobs=[scores.chosen_logprob],
                        top_logprobs=[{key(t): lp for t, lp in scores.top}],
                        text_offset=[len(prompt_text)],
                    ),
                )
            )
            prompt_total += prompt_tokens

        if request.seed is not None:
            _svc.note_request_outcome(seed_scope=_svc.SEED_SCOPE_REQUEST)  # scoring is deterministic
        _extension = next((m for m in extension_out if m is not None), None)
        return TextCompletionResponse(
            # FR-25.15: what the scorer RECORDED it ran, never the request's value copied back.
            scoring_precision=_svc.get_request_outcome().get("scoring_precision"),
            millm=_extension,
            id=completion_id,
            created=created,
            model=self._response_model_name(),
            choices=choices,
            usage=Usage(
                prompt_tokens=prompt_total,
                completion_tokens=len(choices),
                total_tokens=prompt_total + len(choices),
            ),
        )

    async def _score_chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Chat scoring (FR-25.5 – FR-25.9): render each conversation's chat template with the
        generation prompt, then score it through `_score_prompts` — the scorer /v1/completions
        uses — encoded as a template render (`prompt_encoding.encode_rendered_chat`): no special
        tokens when the render already begins with the BOS (a double BOS would shift every score
        while looking plausible), the tokenizer's own BOS when the template writes none (before
        2026-10-08 this passed False unconditionally, so such a model was scored with NO BOS).

        Unsteered and unrecorded like completion scoring (FR-25.7, X-09): no probe, sensing or
        circuit-sensing context is opened, no steering is applied (the table refuses steering
        fields on a scoring request), and every attached SAE is suppressed in the worker thread.

        One choice per conversation, `index` in input order (index 0 is `messages`), scored one
        at a time under ONE admission slot (FR-25.9).
        """
        if self._engine_is_llamacpp():
            raise EngineUnsupportedError(
                "Chat scoring (logprobs / allowed_token_ids) needs the transformers engine; the "
                "loaded model runs on llama.cpp, which exposes no per-token distribution here."
            )
        conversations = [request.messages] + list(request.extra_messages or [])
        top_n = request.top_logprobs or 0
        _telemetry.note_execution(_svc.SCORING_EXECUTION)  # 038 FR-38.15 (12.5a R1), as above

        async with self._admit(requested_model=_svc.requested_model_name(request)):
            texts = self._chat_scoring_texts(request, conversations)
            scored = await self._score_prompts(
                texts,
                rendered_chat=True,
                allowed=request.allowed_token_ids,
                temperature=request.temperature,
                top_k=top_n,
                label="conversation",
                activations_request=request,
                extension_out=(_extension_out := []),
                pack_size=1,
            )
            response = self._chat_scoring_response(request, scored, _extension_out)
        # X-09 (FR-28.3.1): scoring runs under `_unsteered`, so its report is the constant `none`.
        self._publish_scoring_steering_report()
        return response

    def _chat_scoring_texts(self, request: ChatCompletionRequest, conversations: list) -> list[str]:
        """Render each conversation's chat template with the generation prompt. Inside the slot:
        an unload deletes the tokenizer (check_stream_admission's note)."""
        if not getattr(self._tokenizer, "chat_template", None):
            model_info = self.get_loaded_model_info()
            name = model_info.name if model_info else "the loaded model"
            raise NoChatTemplateError(
                f"'{name}' has no chat template, so chat scoring would score a generic "
                "format the model was never trained on. Score the rendered prompt on "
                "/v1/completions instead (T-55).",
                details={"param": "model"},
            )
        return [
            self._format_chat_messages(conversation, request.chat_template_kwargs)
            for conversation in conversations
        ]

    def _chat_scoring_response(
        self, request: ChatCompletionRequest, scored: list[tuple[Any, int]], extension_out: list
    ) -> ChatCompletionResponse:
        """The chat scoring body for `scored` — one builder for the synchronous path and a packed
        batch row (Feature 26)."""
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(datetime.now().timestamp())
        top_n = request.top_logprobs or 0
        choices: list[ChatCompletionChoice] = []
        prompt_total = 0

        def key(token_id: int, decoded: str) -> str:
            return f"token_id:{token_id}" if request.return_tokens_as_token_ids else decoded

        for index, (scores, prompt_tokens) in enumerate(scored):
            decoded = self._tokenizer.decode([scores.chosen_id])
            logprobs = None
            if request.logprobs is True:
                alternatives = []
                for token_id, lp in scores.top[:top_n]:
                    text = self._tokenizer.decode([token_id])
                    alternatives.append(ChatLogprobAlternative(
                        token=key(token_id, text), logprob=lp,
                        bytes=list(text.encode("utf-8")),
                    ))
                logprobs = ChatLogprobs(content=[ChatLogprobToken(
                    token=key(scores.chosen_id, decoded),
                    logprob=scores.chosen_logprob,
                    bytes=list(decoded.encode("utf-8")),
                    top_logprobs=alternatives,
                )])
            choices.append(ChatCompletionChoice(
                index=index,
                message=ChatMessage(role="assistant", content=decoded),
                finish_reason="length",
                logprobs=logprobs,
            ))
            prompt_total += prompt_tokens

        if request.seed is not None:
            _svc.note_request_outcome(seed_scope=_svc.SEED_SCOPE_REQUEST)  # scoring is deterministic
        _extension = next((m for m in extension_out if m is not None), None)
        return ChatCompletionResponse(
            millm=_extension,
            id=completion_id,
            created=created,
            model=self._response_model_name(),
            choices=choices,
            usage=Usage(
                prompt_tokens=prompt_total,
                completion_tokens=len(choices),
                total_tokens=prompt_total + len(choices),
            ),
        )

    async def _score_prompts(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool = True,
        rendered_chat: bool = False,
        allowed: Optional[list[int]],
        temperature: float,
        top_k: int,
        label: str = "prompt",
        activations_request: Any = None,
        extension_out: Optional[list] = None,
        pack_size: int = 1,
    ) -> list[tuple[Any, int]]:
        """THE scorer: one unsteered forward pass per text, in order; `(NextTokenScores,
        prompt_tokens)` for each. Chat and completion scoring BOTH call this, so the arithmetic
        exists once and the two agree by construction (PADR §10 "One scoring path"; FR-25.5.7).

        Must be called INSIDE `_admit()` (an unload deletes the tokenizer). Never calls
        `generate()` and never opens a probe, sensing or circuit-sensing context, so Feature 27's
        discovery test (FR-27.9) can classify it as a path that never reaches generation
        (FR-25.7.4). Feature 27 (R-04.26) attaches `return_sae_activations` capture HERE, in
        scoring mode, which is why this stays one function.

        One input at a time, never packed: bfloat16 is not batch-invariant (PADR §10 "Packed
        scoring"), and packing would break chat-vs-completion equality (FR-25.9.2).

        A failure names its index (`details["index"]`, and the message), and no partial result
        is returned (FR-25.9.4).

        Feature 26 (FTASKS 6.1): `pack_size` > 1 scores the texts in right-padded packs through
        `_score_specs_packed` — the Batch API's packed path. Every synchronous caller passes
        `pack_size=1`, which is this loop, unchanged and bit-identical. Packing is refused with
        activation capture (one request's positions cannot be attributed inside a pack).
        """
        from miserver.services.next_token_scores import next_token_scores

        if pack_size > 1 and activations_request is None:
            specs = [
                _svc.ScoreSpec(text, add_special_tokens, allowed, temperature, top_k,
                          rendered_chat=rendered_chat)
                for text in texts
            ]
            outcomes = await self._score_specs_packed(specs, max_rows=pack_size)
            for index, outcome in enumerate(outcomes):
                if isinstance(outcome, MiServerError):
                    if isinstance(outcome.details, dict):
                        outcome.details.setdefault("index", index)
                    raise outcome
            return [(o.scores, o.prompt_tokens) for o in outcomes]  # type: ignore[union-attr]

        results: list[tuple[Any, int]] = []
        for index, text in enumerate(texts):
            try:
                inputs = encode_prompt(
                    self._tokenizer, text, rendered_chat=rendered_chat,
                    add_special_tokens=add_special_tokens, return_tensors="pt",
                ).to(self._get_input_device())
                prompt_tokens = int(inputs.input_ids.shape[1])
                if prompt_tokens == 0:
                    raise InvalidScoringRequestError(
                        f"{label} {index} tokenises to nothing, so there is no position to score"
                    )
                self._check_context_length(prompt_tokens, 1)
                # Feature 27 (FR-27.3): activations in scoring mode are read UNSTEERED — every SAE
                # is suppressed in the worker, and the capture still records under suppression.
                # `last` is the last prompt position, the one whose distribution is scored.
                capture = (
                    self._activations_begin(activations_request, prompt_tokens, "unsteered")
                    if activations_request is not None and index == 0 else None
                )
                try:
                    # Suppression is entered INSIDE the worker thread
                    # (`_unsteered_next_token_logits`); around this await it would suppress
                    # nothing there.
                    logits = await asyncio.to_thread(self._unsteered_next_token_logits, inputs)
                    if capture is not None and extension_out is not None:
                        extension_out.append(self._activations_finish(capture, inputs.input_ids))
                finally:
                    self._activations_close(capture)
                # The vocabulary is what the model actually scores — its logits — not a config
                # field or an embedding matrix some wrappers do not expose (review round 1).
                vocab = int(logits.shape[-1])
                if allowed and max(allowed) >= vocab:
                    raise InvalidScoringRequestError(
                        f"allowed_token_ids contains {max(allowed)}, outside the loaded model's "
                        f"vocabulary of {vocab}"
                    )
                # NaN or +inf poisons the normaliser — over the whole vocabulary when
                # unrestricted, over the allowed ids only when restricted (log-softmax runs over
                # that set alone, so a NaN elsewhere cannot touch the answer; review round 3). A
                # -inf is how some heads mask padded vocabulary, so it is refused only where it
                # would be REPORTED.
                checked = (
                    logits if allowed is None
                    else logits[_svc.torch.tensor(allowed, dtype=_svc.torch.long)]
                )
                if bool(_svc.torch.isnan(checked).any()) or bool(_svc.torch.isposinf(checked).any()):
                    raise ScoringNumericalError(
                        "The model produced NaN or infinite logits for this prompt, so no "
                        "probability can be reported for it."
                    )
                scores = next_token_scores(
                    logits, allowed=allowed, temperature=temperature, top_k=top_k
                )
                if not all(math.isfinite(lp) for _, lp in scores.top):
                    raise ScoringNumericalError(
                        "A reported log-probability is not finite: a requested token's logit is "
                        "-inf under this model, so it has no probability to report."
                    )
            except MiServerError as exc:
                if isinstance(exc.details, dict) and "index" not in exc.details:
                    exc.details["index"] = index
                    if len(texts) > 1 and f"{label} {index}" not in exc.message:
                        exc.message = f"{exc.message} ({label} {index})"
                        exc.args = (exc.message,)
                raise
            results.append((scores, prompt_tokens))
        return results

    async def _score_prompts_float32(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool,
        allowed: Optional[list[int]],
        temperature: float,
        top_k: int,
        label: str = "prompt",
    ) -> list[tuple[Any, int]]:
        """`_score_prompts` with the forward run in float32 (Feature 25, FR-25.15; D61).

        Same encoding, the same checks and the same arithmetic (`_scores_from_logits`, the scorer
        every other path calls); only the FORWARD differs: it runs over a float32 copy of the
        resident model built for this request (`float32_scoring.Float32Copy`) and released in
        `finally`, or — for a model already loaded in float32 — the native forward, which is the
        float32 forward. The served tensors are never cast. Must be called inside `_admit()`.

        Records `scoring_precision="float32"` ONLY after every prompt scored, so the response's
        echo is evidence the float32 forward ran: any failure raises, and nothing is answered in
        another precision. A copy that cannot be built is a 409 `SCORING_PRECISION_UNAVAILABLE`
        naming the reason (`model_not_float32_castable`, `memory`, `device`, `busy`).
        """
        from miserver.core.config import settings
        from miserver.services import float32_scoring as f32
        from miserver.services.next_token_scores import next_token_scores

        loaded = self._model_state.current
        f32.refuse_if_not_castable(loaded, llamacpp=self._engine_is_llamacpp())
        if f32.already_float32(loaded.model):
            results = await self._score_prompts(
                texts, add_special_tokens=add_special_tokens, allowed=allowed,
                temperature=temperature, top_k=top_k, label=label, pack_size=1,
            )
            _svc.note_request_outcome(scoring_precision="float32")
            return results

        if not f32.try_acquire():
            raise ScoringPrecisionUnavailableError(
                "busy", "another request's float32 copy is live; retry when it finishes"
            )
        copy_ = None
        try:
            needed = f32.needed_mb(loaded.model)
            placement = f32.choose_device(
                settings.SCORING_FLOAT32_DEVICE, self._get_input_device(), needed,
                int(settings.SCORING_FLOAT32_HEADROOM_MB),
            )
            from miserver.services.adapter_service import get_adapter_state

            applied = get_adapter_state().current
            copy_ = await asyncio.to_thread(
                f32.Float32Copy.build, loaded.model, placement.device, needed,
                applied.prepared if applied is not None else None,
            )
            _svc.logger.info("float32_scoring_copy_built", device=placement.device, needed_mb=needed,
                        available_mb=placement.available_mb, prompts=len(texts))
            results: list[tuple[Any, int]] = []
            for index, text in enumerate(texts):
                try:
                    inputs = encode_prompt(
                        self._tokenizer, text, rendered_chat=False,
                        add_special_tokens=add_special_tokens, return_tensors="pt",
                    ).to(copy_.device)
                    prompt_tokens = int(inputs.input_ids.shape[1])
                    if prompt_tokens == 0:
                        raise InvalidScoringRequestError(
                            f"{label} {index} tokenises to nothing, so there is no position to "
                            "score"
                        )
                    self._check_context_length(prompt_tokens, 1)
                    logits = await asyncio.to_thread(copy_.next_token_logits, inputs)
                    scores = self._scores_from_logits(
                        logits, _svc.ScoreSpec(text, add_special_tokens, allowed, temperature, top_k),
                        next_token_scores,
                    )
                except MiServerError as exc:
                    if isinstance(exc.details, dict) and "index" not in exc.details:
                        exc.details["index"] = index
                        if len(texts) > 1 and f"{label} {index}" not in exc.message:
                            exc.message = f"{exc.message} ({label} {index})"
                            exc.args = (exc.message,)
                    raise
                results.append((scores, prompt_tokens))
        finally:
            if copy_ is not None:
                copy_.close()
            copy_ = None
            f32.release_lock()
        _svc.note_request_outcome(scoring_precision="float32")
        return results

    async def _score_specs_packed(
        self, specs: list["ScoreSpec"], *, max_rows: int, max_tokens: Optional[int] = None
    ) -> list[Any]:
        """Score many prompts in right-padded packs; one outcome per spec, in order (Feature 26).

        Each outcome is a `PackedScore` or the `MiServerError` that spec alone earned — a too-long
        prompt fails ITS row, not its neighbours. Must be called inside `_admit()`.

        ⚠ RIGHT padding, gathered at each row's own last real token (FTDD TD5). Padding after a
        causal row cannot change any earlier position, for attention, convolution and recurrent
        mixers alike; left padding would shift position ids and is unsafe for a convolution mixer
        (LFM2). The tokenizer's own `padding_side` is never touched (the reason is at the batched
        generation path). Unsteered, like the single path.

        Bounds: at most `max_rows` rows and `max_tokens` padded tokens per forward. A CUDA
        out-of-memory error halves the pack and retries; at one row it becomes that row's error
        (`_chunk_batch_for_memory` already prefers a slow answer to a 500).
        """
        from miserver.core.config import settings
        from miserver.services.next_token_scores import next_token_scores

        budget = int(max_tokens if max_tokens is not None else settings.BATCH_PACK_MAX_TOKENS)
        outcomes: list[Any] = [None] * len(specs)
        ready: list[tuple[int, list[int]]] = []
        for index, spec in enumerate(specs):
            try:
                ids = list(encode_prompt(
                    self._tokenizer, spec.text, rendered_chat=spec.rendered_chat,
                    add_special_tokens=spec.add_special_tokens,
                )["input_ids"])
                if not ids:
                    raise InvalidScoringRequestError(
                        "the prompt tokenises to nothing, so there is no position to score"
                    )
                self._check_context_length(len(ids), 1)
                ready.append((index, ids))
            except MiServerError as exc:
                outcomes[index] = exc

        packs: list[list[tuple[int, list[int]]]] = []
        current: list[tuple[int, list[int]]] = []
        for item in ready:
            longest = max([len(item[1])] + [len(i[1]) for i in current])
            if current and (len(current) >= max_rows or longest * (len(current) + 1) > budget):
                packs.append(current)
                current = []
            current.append(item)
        if current:
            packs.append(current)

        async def run(pack: list[tuple[int, list[int]]]) -> None:
            try:
                rows = await asyncio.to_thread(
                    self._unsteered_call, lambda: self._packed_next_token_logits(
                        [ids for _, ids in pack]
                    )
                )
            except GenerationOutOfMemoryError as exc:
                if len(pack) == 1:
                    outcomes[pack[0][0]] = exc
                    return
                half = len(pack) // 2
                await run(pack[:half])
                await run(pack[half:])
                return
            for (index, ids), logits in zip(pack, rows, strict=True):
                spec = specs[index]
                try:
                    outcomes[index] = _svc.PackedScore(
                        self._scores_from_logits(logits, spec, next_token_scores), len(ids)
                    )
                except MiServerError as exc:
                    outcomes[index] = exc

        for pack in packs:
            await run(pack)
        return outcomes

    def _scores_from_logits(self, logits: _svc.torch.Tensor, spec: "ScoreSpec", scorer: Any) -> Any:
        """The single path's checks and arithmetic over one row's logits (unchanged rules)."""
        vocab = int(logits.shape[-1])
        allowed = spec.allowed
        if allowed and max(allowed) >= vocab:
            raise InvalidScoringRequestError(
                f"allowed_token_ids contains {max(allowed)}, outside the loaded model's "
                f"vocabulary of {vocab}"
            )
        checked = logits if allowed is None else logits[_svc.torch.tensor(allowed, dtype=_svc.torch.long)]
        if bool(_svc.torch.isnan(checked).any()) or bool(_svc.torch.isposinf(checked).any()):
            raise ScoringNumericalError(
                "The model produced NaN or infinite logits for this prompt, so no probability "
                "can be reported for it."
            )
        scores = scorer(logits, allowed=allowed, temperature=spec.temperature, top_k=spec.top_k)
        if not all(math.isfinite(lp) for _, lp in scores.top):
            raise ScoringNumericalError(
                "A reported log-probability is not finite: a requested token's logit is -inf "
                "under this model, so it has no probability to report."
            )
        return scores

    def _packed_next_token_logits(self, rows: list[list[int]]) -> list[_svc.torch.Tensor]:
        """ONE forward over right-padded rows; each row's logits at ITS last real token.

        `logits_to_keep` is passed as the index tensor of the distinct last positions (0.5: the
        served architectures accept a tensor); a class that rejects it falls back to full
        logits, bounded by the pack token budget.
        """
        device = self._get_input_device()
        lengths = _svc.torch.tensor([len(r) for r in rows], dtype=_svc.torch.long)
        width = int(lengths.max())
        pad = self._tokenizer.pad_token_id
        if pad is None:
            pad = self._tokenizer.eos_token_id if self._tokenizer.eos_token_id is not None else 0
        input_ids = _svc.torch.full((len(rows), width), int(pad), dtype=_svc.torch.long)
        mask = _svc.torch.zeros((len(rows), width), dtype=_svc.torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = _svc.torch.tensor(r, dtype=_svc.torch.long)
            mask[i, : len(r)] = 1
        last = lengths - 1
        keep = _svc.torch.unique(last)  # sorted
        inputs = {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}
        failure: Optional[GenerationOutOfMemoryError] = None
        try:
            with _svc.torch.no_grad():
                try:
                    outputs = self._model(**inputs, use_cache=False, logits_to_keep=keep.to(device))
                    # ⚠ Row i's scored position is the index of last[i] WITHIN `keep` — never -1,
                    # which is a padding position for every row shorter than the longest
                    # (mutation control M13).
                    where = _svc.torch.searchsorted(keep, last)
                except TypeError as exc:
                    if "logits_to_keep" not in str(exc):
                        raise
                    outputs = self._model(**inputs, use_cache=False)
                    where = last
            logits = outputs.logits
            return [logits[i, int(where[i])].float().cpu() for i in range(len(rows))]
        except _svc.torch.cuda.OutOfMemoryError as exc:
            failure = _svc._scoring_oom_error(exc, {"input_ids": input_ids})
        _svc._release_generation_memory()
        _svc.logger.error("scoring_out_of_memory", packed_rows=len(rows), **failure.details)
        raise failure

    def _unsteered_next_token_logits(self, inputs: Any) -> _svc.torch.Tensor:
        """`_next_token_logits` with every attached SAE suppressed — in the worker thread itself,
        where the forward hooks run (review round 2, M-A)."""
        with self._unsteered():
            return self._next_token_logits(inputs)

    def _next_token_logits(self, inputs: Any) -> _svc.torch.Tensor:
        """The last position's logits as float32 on the CPU, from one forward pass.

        ⚠ ONLY THE LAST POSITION (review round 1, H1). A plain forward computes logits for every
        prompt position — ~2 GB at 4k tokens with a 248k vocabulary, ~16 GB at 32k — which
        `generate()` avoids by asking for one. A CUDA out-of-memory error is the same typed,
        memory-releasing refusal generation gives, not a bare 500.
        """
        failure: Optional[GenerationOutOfMemoryError] = None
        try:
            with _svc.torch.no_grad():
                try:
                    outputs = self._model(**inputs, use_cache=False, logits_to_keep=1)
                except TypeError as exc:
                    if "logits_to_keep" not in str(exc):
                        raise
                    outputs = self._model(**inputs, use_cache=False)
            return outputs.logits[0, -1].float().cpu()
        except _svc.torch.cuda.OutOfMemoryError as exc:
            failure = _svc._scoring_oom_error(exc, inputs)
        _svc._release_generation_memory()
        _svc.logger.error("scoring_out_of_memory", **failure.details)
        raise failure


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ScoringMixin",
]
