"""Memory and out-of-memory handling for the inference service (moved from inference_service.py, A29; inference_service re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import gc
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)
import torch
from miserver.core.errors import (
    GenerationOutOfMemoryError,
    MiServerError,
)


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


def _draft_torch_dtype(draft_model_id: str) -> "torch.dtype":
    """The draft model's OWN precision, by the shared rule (`ml/native_dtype.py`) over its config.

    Not the target's: forcing a bfloat16-native draft to float16 because the target is float16
    reintroduces the overflow risk the rule exists to avoid, and an FP32 target would double the
    draft's memory with no sizing for it. The draft only proposes tokens; the target verifies them.
    """
    from miserver.ml.native_dtype import resolve_for_config

    try:
        from transformers import AutoConfig

        from miserver.core.hf_credentials import hub_token

        # A Hub id is fetched with the server credential (Feature 34); a local path ignores it.
        config = AutoConfig.from_pretrained(draft_model_id, token=hub_token())
    except Exception as exc:  # noqa: BLE001 - nothing readable: the rule's default (bfloat16)
        # SAID, not silent: a custom-architecture or uncached draft then loads at bfloat16 even
        # if its checkpoint is float16.
        _svc.logger.warning("draft_dtype_config_unreadable", draft_model_id=draft_model_id, error=str(exc))
        config = None
    return resolve_for_config("FP16", config).torch_dtype


def _return_cached_draft_memory() -> None:
    """Give a discarded draft's memory back to the card. Never raises.

    Dropping the last reference returns a draft's tensors to torch's caching
    allocator, not to the card: nvidia-smi — what every placement, the pre-unload
    check and the other tenants of the node read — still counts them as used
    until the cache is emptied. A draft discarded because the model changed
    finishes AFTER the unload that emptied the cache, so nothing else would.
    Review round 4, 2026-09-14.
    """
    gc.collect()
    try:
        if _svc.torch.cuda.is_initialized():
            _svc.torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001 - a cleanup must not turn off speculation
        _svc.logger.warning("draft_memory_release_failed", error=str(e))


#: torch names the card in its message: "... GPU 1 has a total capacity of ...".
_OOM_GPU = re.compile(r"\bGPU (\d+)\b")


def _generation_oom_error(exc: BaseException, generation_kwargs: dict) -> GenerationOutOfMemoryError:
    """The typed refusal for a CUDA out-of-memory error raised by generate(): which card, and what to change.

    Holds only strings and numbers, never the exception, so raising it does not
    keep the failed pass's traceback (and the tensors its frames hold) alive.
    """
    text = str(exc)
    match = _OOM_GPU.search(text)
    device = f"cuda:{match.group(1)}" if match else None
    name = None
    if match is not None:
        try:
            name = _svc.torch.cuda.get_device_name(int(match.group(1)))
        except Exception:  # noqa: BLE001 - the index alone still names the card
            name = None
    shape = getattr(generation_kwargs.get("input_ids"), "shape", None)
    prompt_tokens = int(shape[-1]) if shape is not None and len(shape) >= 1 else None
    rows = int(shape[0]) if shape is not None and len(shape) >= 2 else None
    max_new_tokens = generation_kwargs.get("max_new_tokens")
    where = f"{device} ({name})" if device and name else (device or "a GPU")
    size = f"{prompt_tokens} prompt tokens" if prompt_tokens is not None else "its prompt"
    if rows and rows > 1:
        size += f" in each of {rows} rows"
    return GenerationOutOfMemoryError(
        f"Generation ran out of memory on {where}: this request ({size}, up to "
        f"{max_new_tokens} new tokens) needed more room for its KV cache than the card "
        "had left beside the model. Its memory has been released and the server keeps "
        "serving. Send a shorter prompt or conversation, or ask for fewer max_tokens.",
        details={
            "device": device,
            "device_name": name,
            "prompt_tokens": prompt_tokens,
            "batch_rows": rows,
            "max_new_tokens": max_new_tokens,
            "torch_message": text[:500],
        },
    )


def _scoring_oom_error(exc: BaseException, inputs: Any) -> GenerationOutOfMemoryError:
    """The out-of-memory refusal for a scoring pass, worded for scoring (review round 2, L1).

    Generation's message blames the KV cache and suggests fewer max_tokens; a scoring pass has no
    cache (`use_cache=False`) and must send max_tokens=1, so that advice would be wrong.
    """
    base = _generation_oom_error(exc, {**dict(inputs), "max_new_tokens": 1})
    tokens = base.details.get("prompt_tokens")
    size = f"{tokens} prompt tokens" if tokens is not None else "its prompt"
    device, name = base.details.get("device"), base.details.get("device_name")
    where = f"{device} ({name})" if device and name else (device or "a GPU")
    return GenerationOutOfMemoryError(
        f"Scoring ran out of memory on {where}: one forward pass over {size} needed more room than "
        "the card had left beside the model. Its memory has been released and the server keeps "
        "serving. Send a shorter prompt.",
        details={**base.details, "max_new_tokens": None, "scoring": True},
    )


def _release_generation_memory() -> None:
    """Give a failed generation's memory back: collect what its frames held, then empty torch's cache. Never raises.

    Called only after the except block that caught the out-of-memory error has
    exited: inside it, the traceback still references the frames holding the
    partial KV cache and activations, so emptying the cache there frees nothing.
    """
    gc.collect()
    try:
        _svc.torch.cuda.empty_cache()  # a no-op when CUDA was never initialised
    except Exception as e:  # noqa: BLE001 - a cleanup must not replace the refusal
        _svc.logger.warning("generation_oom_release_failed", error=str(e))


def _release_cached_gpu_memory(indices: list[int]) -> dict[str, int]:
    """Return torch's unused cached blocks to the cards, reporting what each of these got back (MiB). Never raises.

    torch.cuda.empty_cache acts on every card's allocator and creates no CUDA
    context; the before/after reads touch only the model's own cards.
    """
    try:
        before = {index: int(_svc.torch.cuda.memory_reserved(index)) for index in indices}
        _svc.torch.cuda.empty_cache()
        return {
            f"cuda:{index}": max(before[index] - int(_svc.torch.cuda.memory_reserved(index)), 0)
            // (1024 * 1024)
            for index in indices
        }
    except Exception as e:  # noqa: BLE001 - a release is housekeeping, never a failure
        _svc.logger.warning("idle_cache_release_failed", error=str(e))
        return {}


def _stream_error_event(exc: MiServerError) -> str:
    """The SSE error event for a refusal raised after a stream's 200 was committed.

    The same envelope /v1 answers with when it can still choose the status: the
    error's own OpenAI type when it names one, otherwise invalid_request_error for
    a request to change (4xx) and server_error for the rest.
    """
    import json

    from miserver.api.routes.openai.errors import ERROR_STATUS_MAP, client_safe_message
    from miserver.core.backpressure import retry_after_for

    error_type = getattr(exc, "openai_error_type", None) or (
        "invalid_request_error" if exc.status_code < 500 else "server_error"
    )
    status = ERROR_STATUS_MAP.get(exc.code, (exc.status_code, ""))[0]
    # A server fault's text may wrap an internal exception: logged with an error id, never sent
    # (the policy the non-streaming /v1 answer uses; `miserver.core.error_reference`).
    message = client_safe_message(exc, status, event="v1_stream_server_fault")
    error: dict[str, Any] = {"message": message, "type": error_type, "code": exc.code.lower()}
    # Feature 29 (FR-29.6.5): the 200 is committed, so no Retry-After HEADER is possible. A
    # refusal that /v1 answers with 503 carries the same number in the event instead.
    if status == 503:
        error["retry_after"] = retry_after_for(exc.code, exc.details)
    body = {"error": error}
    return f"data: {json.dumps(body)}\n\n"


def _served_max_context(config: Any) -> Optional[int]:
    """The longest prompt + generation a transformers model is asked to serve; None when unknown.

    Read from the TEXT config. A multimodal checkpoint (Gemma3ForConditionalGeneration
    and its kind) keeps `max_position_embeddings` in its text config only, so the
    top-level read found nothing and every request was accepted at any length,
    to run out of memory or past the model's positions. The per-card fit sizes
    the KV cache against the same field (model_loader.admitted_context). Review
    round 5, 2026-09-14.
    """
    if config is None:
        return None
    candidates = []
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            candidates.append(get_text_config(decoder=True))
        except Exception:  # noqa: BLE001 - fall back to the config itself
            pass
    candidates.append(config)
    for candidate in candidates:
        value = getattr(candidate, "max_position_embeddings", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _attention_mask_of(encoded: Any) -> torch.Tensor:
    """The attention mask of one tokenizer encoding; all ones when the tokenizer returns none
    (one unpadded sequence has no padding to mask)."""
    input_ids = encoded["input_ids"]
    try:
        mask = encoded["attention_mask"]
    except KeyError:
        return _svc.torch.ones_like(input_ids)
    return mask if isinstance(mask, _svc.torch.Tensor) else _svc.torch.ones_like(input_ids)


def _encode_embedding(vector: list[float], encoding_format: str) -> list[float] | str:
    """One embedding in the requested encoding: the floats, or little-endian float32 base64."""
    if encoding_format != "base64":
        return vector
    import base64
    import struct

    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__: list[str] = []
