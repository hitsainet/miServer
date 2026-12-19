"""InferenceService: embeddings on the transformers path (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib

import asyncio
from typing import (
    Any,
    Optional,
)
from miserver.api.schemas.openai import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    Usage,
)
from miserver.core.errors import (
    EmbeddingInputTooLongError,
    EmbeddingVectorInvalidError,
    GenerationOutOfMemoryError,
    MiServerError,
)
from miserver.ml.embedding_pooling import (
    EmbeddingOptions,
    NonFiniteEmbeddingError,
)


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


class EmbeddingsMixin:
    """InferenceService: embeddings on the transformers path (moved from inference_service.py, A29)."""

    async def create_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Create embeddings for input text (Feature 30).

        The last hidden layer, pooled over real tokens by `request.pooling` (`mean` default,
        `last`, `cls`) and L2-normalised when `request.normalize` is true. Every input is
        tokenised WITHOUT truncation and measured before any forward pass; an input over the
        model's limit is refused naming its index (FR-30.3). Float and base64 encodings. Always
        unsteered, and no probe or sensing event is recorded.
        """
        if self._engine_is_llamacpp():
            return await self._llamacpp_embeddings(request)

        texts = request.input if isinstance(request.input, list) else [request.input]
        options = EmbeddingOptions(pooling=request.pooling, normalize=request.normalize)

        async with self._admit(requested_model=_svc.requested_model_name(request)):
            vectors, counts = self._embed_inputs(
                texts, options, param_for_string=isinstance(request.input, str)
            )
        return self._embedding_response(request, vectors, counts)

    def _embedding_response(
        self, request: Any, vectors: list[list[float]], counts: list[int]
    ) -> EmbeddingResponse:
        """THE embeddings response body — the synchronous route and a packed batch line (026 F-4)
        both build it here, so a packed line cannot drift from the single one."""
        encoding_format = getattr(request, "encoding_format", "float") or "float"
        embeddings_data = [
            EmbeddingData(index=i, embedding=_svc._encode_embedding(vector, encoding_format))
            for i, vector in enumerate(vectors)
        ]
        total_tokens = sum(counts)
        return EmbeddingResponse(
            data=embeddings_data,
            model=self._response_model_name(),
            usage=Usage(
                prompt_tokens=total_tokens,
                completion_tokens=0,
                total_tokens=total_tokens,
            ),
        )

    async def _embed_requests_packed(
        self, requests: list[Any], *, max_rows: int, max_tokens: Optional[int] = None
    ) -> list[Any]:
        """Embed several requests' inputs in right-padded packs (026 F-4); one outcome per
        request, in order: `(vectors, counts)`, or the `MiServerError` that request alone earned —
        exactly the refusal the synchronous endpoint gives it (`_check_embedding_lengths`,
        `_embedding_vector_invalid`), so one over-long row fails ITS line, not its neighbours.
        Must be called inside `_admit()`. transformers engine only.

        ⚠ RIGHT padding, and each row is pooled over ITS OWN real positions by slicing the padded
        hidden states back to the row's length before `pool_hidden`: the padded row then reaches
        the very expression a single forward does (`hidden.mean(dim=1)` for `mean`). Right
        padding cannot change an earlier position of a causal row, for attention, convolution and
        recurrent mixers alike (`_score_specs_packed` gives the reason). What packing CAN change
        is the arithmetic — bfloat16 is not batch-invariant — which is why packing is opt-in
        (`pack: true`) and the default waits on the measured cosine (026 FTASKS F-4 (5)).

        Bounds: at most `max_rows` inputs and `max_tokens` padded tokens per forward; a CUDA
        out-of-memory error halves the pack and retries, and at one input fails that input's
        request.
        """
        from miserver.core.config import settings

        budget = int(max_tokens if max_tokens is not None else settings.BATCH_PACK_MAX_TOKENS)
        limit = self._embedding_limit()
        outcomes: list[Any] = [None] * len(requests)
        # (request index, input index, ids, options)
        items: list[tuple[int, int, list[int], EmbeddingOptions]] = []
        counts_of: dict[int, list[int]] = {}
        for r_index, request in enumerate(requests):
            texts = request.input if isinstance(request.input, list) else [request.input]
            options = EmbeddingOptions(pooling=request.pooling, normalize=request.normalize)
            try:
                encoded = [
                    list(self._tokenizer(text, truncation=False)["input_ids"]) for text in texts
                ]
                counts = [len(ids) for ids in encoded]
                self._check_embedding_lengths(
                    counts, limit, param_for_string=isinstance(request.input, str)
                )
            except MiServerError as exc:
                outcomes[r_index] = exc
                continue
            counts_of[r_index] = counts
            items.extend((r_index, i, ids, options) for i, ids in enumerate(encoded))

        # ⚠ BY LENGTH, then packed: a pack is as wide as its longest member, and in input order a
        # 16-row pack of 5- to 400-token inputs is mostly padding. Each outcome is keyed by its
        # (request, input) index, so the order of the forwards changes no answer.
        items.sort(key=lambda it: len(it[2]))
        packs: list[list[tuple[int, int, list[int], EmbeddingOptions]]] = []
        current: list[tuple[int, int, list[int], EmbeddingOptions]] = []
        for item in items:
            longest = max([len(item[2])] + [len(i[2]) for i in current])
            if current and (len(current) >= max_rows or longest * (len(current) + 1) > budget):
                packs.append(current)
                current = []
            current.append(item)
        if current:
            packs.append(current)

        pooled: dict[tuple[int, int], _svc.torch.Tensor] = {}

        async def run(pack: list[tuple[int, int, list[int], EmbeddingOptions]]) -> None:
            live = [it for it in pack if not isinstance(outcomes[it[0]], MiServerError)]
            if not live:
                return
            try:
                rows = await asyncio.to_thread(
                    self._unsteered_call, lambda: self._packed_pooled_hidden(
                        [ids for _, _, ids, _ in live], [opt.pooling for _, _, _, opt in live]
                    )
                )
            except GenerationOutOfMemoryError as exc:
                if len(live) == 1:
                    outcomes[live[0][0]] = exc
                    return
                half = len(live) // 2
                await run(live[:half])
                await run(live[half:])
                return
            for (r_index, i, _ids, _opt), vector in zip(live, rows, strict=True):
                pooled[(r_index, i)] = vector

        for pack in packs:
            await run(pack)

        for r_index, request in enumerate(requests):
            if outcomes[r_index] is not None:
                continue
            options = EmbeddingOptions(pooling=request.pooling, normalize=request.normalize)
            vectors: list[list[float]] = []
            try:
                for i in range(len(counts_of[r_index])):
                    try:
                        vectors.append(_svc.finalize_vector(pooled[(r_index, i)], options.normalize))
                    except NonFiniteEmbeddingError as exc:
                        raise self._embedding_vector_invalid(
                            i, exc, param_for_string=isinstance(request.input, str)
                        ) from exc
            except MiServerError as exc:
                outcomes[r_index] = exc
                continue
            outcomes[r_index] = (vectors, counts_of[r_index])
        return outcomes

    def _hidden_states_forward(self, inputs: dict[str, Any]) -> Any:
        """A forward for its hidden states only: `logits_to_keep=1`, so the LM head projects ONE
        position instead of every one.

        ⚠ Measured on the RTX 3090 (026 F-4, Qwen2.5-7B, 10,000 inputs, 2026-10-16): with the full
        head over every position a 16-row pack ran SLOWER than one input at a time (23.8 vs 30.8
        inputs/s) — a 152k-vocabulary projection over every padded position, for logits an
        embedding never reads. The hidden states do not depend on it. A model class that rejects
        the argument gets the old full forward.
        """
        config = getattr(self._model, "config", None)
        get_encoder = getattr(self._model, "get_encoder", None)
        if getattr(config, "is_encoder_decoder", False) is True and callable(get_encoder):
            # An encoder-decoder (T5, BART, and a BART classifier such as bart-large-mnli)
            # embeds with its ENCODER. The whole model's output has no `hidden_states` — it
            # has `encoder_hidden_states` and `decoder_hidden_states` — so this path raised
            # AttributeError on every one of them, and T5 refused the forward outright for
            # want of `decoder_input_ids`. The encoder's last layer is the sentence-T5 form.
            return get_encoder()(**inputs, output_hidden_states=True)
        try:
            return self._model(**inputs, output_hidden_states=True, logits_to_keep=1)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            return self._model(**inputs, output_hidden_states=True)

    def _packed_pooled_hidden(
        self, rows: list[list[int]], modes: list[Any]
    ) -> list[_svc.torch.Tensor]:
        """ONE forward over right-padded `rows`; each row's last hidden layer pooled by ITS mode
        over ITS real positions (the padded tail sliced away, so the mask is all ones and
        `pool_hidden` takes the single forward's expression)."""
        device = self._get_input_device()
        lengths = [len(r) for r in rows]
        width = max(lengths)
        pad = self._tokenizer.pad_token_id
        if pad is None:
            pad = self._tokenizer.eos_token_id if self._tokenizer.eos_token_id is not None else 0
        input_ids = _svc.torch.full((len(rows), width), int(pad), dtype=_svc.torch.long)
        mask = _svc.torch.zeros((len(rows), width), dtype=_svc.torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = _svc.torch.tensor(r, dtype=_svc.torch.long)
            mask[i, : len(r)] = 1
        try:
            with _svc.torch.no_grad():
                outputs = self._hidden_states_forward(
                    {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}
                )
            hidden = outputs.hidden_states[-1]
            return [
                _svc.pool_hidden(hidden[i : i + 1, : lengths[i]], mask[i : i + 1, : lengths[i]],
                            modes[i])[0]
                for i in range(len(rows))
            ]
        except _svc.torch.cuda.OutOfMemoryError as exc:
            failure = _svc._scoring_oom_error(exc, {"input_ids": input_ids})
        _svc._release_generation_memory()
        _svc.logger.error("embedding_out_of_memory", packed_rows=len(rows), **failure.details)
        raise failure

    def _embed_inputs(
        self,
        texts: list[str],
        options: EmbeddingOptions,
        *,
        param_for_string: bool = False,
    ) -> tuple[list[list[float]], list[int]]:
        """Embed `texts` on the transformers engine: (vectors, full token counts).

        THE embedding body, and the entry point Feature 26's batch executor calls. Synchronous
        and takes NO slot: the caller holds one (`create_embeddings` enters `_admit()`).

        Measure, then refuse, then run. Every input is tokenised first, with `truncation=False`
        stated explicitly — before Feature 30 it was `truncation=True`, so an over-long input was
        embedded from its first N tokens and returned a 200 — and the whole set is checked
        before ANY forward. The check used to run inside the loop, so input 0 was embedded
        before input 1 was refused.

        Each forward runs under `torch.no_grad()` and `_unsteered()`, entered on THIS thread,
        the one running the forward: suppression is per-thread, and every attached SAE (a
        circuit attaches one per layer) must be inert (2026-10-04 fix). No probe context is
        opened, so the probe hook records nothing (FR-30.2.9).
        """
        tokenizer = self._tokenizer
        encoded = [tokenizer(text, return_tensors="pt", truncation=False) for text in texts]
        counts = [int(enc["input_ids"].shape[1]) for enc in encoded]
        self._check_embedding_lengths(
            counts, self._embedding_limit(), param_for_string=param_for_string
        )

        device = self._get_input_device()
        vectors: list[list[float]] = []
        for index, enc in enumerate(encoded):
            enc = enc.to(device)
            with _svc.torch.no_grad(), self._unsteered():
                outputs = self._hidden_states_forward(dict(enc))
            pooled = _svc.pool_hidden(
                outputs.hidden_states[-1], _svc._attention_mask_of(enc), options.pooling
            )[0]
            try:
                vectors.append(_svc.finalize_vector(pooled, options.normalize))
            except NonFiniteEmbeddingError as exc:
                raise self._embedding_vector_invalid(
                    index, exc, param_for_string=param_for_string
                ) from exc
        return vectors, counts

    def _embedding_limit(self) -> int | None:
        """The longest input, in tokens, this model embeds without truncation; None if unknown.

        transformers: the served context (`_served_max_context`), the same limit generation uses.
        llama.cpp: `min(n_ctx(), n_batch)`. llama-cpp-python's `embed()` cuts each input to
        `n_batch` tokens by default (its `truncate=True`), and `create_embedding` does not expose
        the flag, so an input longer than `n_batch` would be embedded from a prefix. Bounding by
        both refuses it instead. (030_FTASKS 0.1 confirms the names and the truncation on the
        backend image; FTDD TD15.)
        """
        if self._engine_is_llamacpp():
            handle = self._model
            return min(int(handle.n_ctx()), int(handle.n_batch))
        return _svc._served_max_context(getattr(self._model, "config", None))

    def _check_embedding_lengths(
        self, counts: list[int], limit: int | None, *, param_for_string: bool
    ) -> None:
        """Refuse when any input exceeds `limit`, naming every over-limit index (bounded).

        `limit` None means the model states no limit: inputs are served untruncated and
        unchecked (FTDD R3). Logs one `embedding_refused` warning carrying indices and counts,
        never input text.
        """
        if limit is None:
            return
        over = [(i, n) for i, n in enumerate(counts) if n > limit]
        if not over:
            return
        listed = over[: self.EMBEDDING_MAX_LISTED]
        omitted = len(over) - len(listed)
        parts = ", ".join(f"input {i} has {n:,} tokens" for i, n in listed)
        more = f" ({omitted} more over the limit not listed)" if omitted else ""
        param = "input" if param_for_string else f"input[{over[0][0]}]"
        _svc.logger.warning(
            "embedding_refused",
            reason="input_too_long",
            indices=[i for i, _ in listed],
            tokens=[n for _, n in listed],
            omitted=omitted,
            limit=limit,
        )
        raise EmbeddingInputTooLongError(
            f"{parts[0].upper()}{parts[1:]}{more}; this model's limit is {limit:,} tokens. "
            "Inputs are never truncated. Shorten or split them.",
            details={
                "param": param,
                "max_context_tokens": limit,
                "over_limit": [{"index": i, "tokens": n} for i, n in listed],
                "omitted": omitted,
            },
        )

    @staticmethod
    def _embedding_vector_invalid(
        index: int, exc: Exception, *, param_for_string: bool
    ) -> EmbeddingVectorInvalidError:
        param = "input" if param_for_string else f"input[{index}]"
        _svc.logger.warning("embedding_refused", reason="vector_invalid", indices=[index])
        return EmbeddingVectorInvalidError(
            f"Input {index}: {exc}", details={"param": param, "index": index}
        )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "EmbeddingsMixin",
]
