"""GGUF (llama.cpp) loading: context sizing, card placement and load_gguf_model (moved from model_loader.py, A29; model_loader re-exports every name)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import gc
import re
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional
from miserver.core.config import parse_gguf_tensor_split
from miserver.core.errors import (
    GgufTensorSplitError,
    InsufficientMemoryError,
    ModelLoadError,
)
from miserver.ml.gguf_catalog import quant_label_from_path
from miserver.ml.gguf_metadata import KV_BYTES_PER_ELEMENT, gguf_kv_geometry
from miserver.ml.gpu_placement import (
    REASON_NO_GPU,
    GpuInfo,
    GpuRequest,
    Placement,
    ShardRule,
    choose_gpu,
    cpu_placement,
    memory_used_by_device,
    parse_gpu_request,
    reported_free_mb_by_index,
)


if TYPE_CHECKING:
    from miserver.ml.model_loader import LoadedModel


class _Origin:
    """Reads `miserver.ml.model_loader` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.ml.model_loader"), name)


_ml = _Origin()


#: How many layers to offload to the GPU. -1 means "all of them". A GGUF file
#: is already quantized on disk, so the whole point is that it fits; partial
#: offload is a fallback we do not attempt to guess at.
GGUF_GPU_LAYERS = -1


#: The smallest context worth loading at. Below this a model is too cramped to
#: hold a real exchange, and failing is more useful than serving a window that
#: truncates the first message.
GGUF_MIN_CONTEXT = 2048


def _is_context_related(exc: Exception) -> bool:
    """Whether shrinking the context, or dropping a capability, could help.

    The ladder and the two capability fallbacks all exist for ONE failure:
    llama.cpp declining to create a *context*. They were applied to every
    exception, which turned a single unrelated error into fifteen attempts and
    three wrong diagnoses. Observed on 2026-09-07: a model whose WEIGHTS failed
    to load ("Failed to load model from file") was retried at five context
    lengths, then blamed on the KV cache type, then on the pooling type, over
    36 seconds — and the final message said no context could be created, which
    was true and beside the point.

    Matched on llama.cpp's own wording, positively: anything unrecognised is
    treated as NOT context-related and raised at once. Failing fast on an
    unknown error is the safe direction — the cost is one honest error surfacing
    immediately instead of after a pointless retry storm.
    """
    text = str(exc).lower()
    return "llama_context" in text or "context" in text and "create" in text


def _kv_cache_kwargs(kv_type: str, flash_attention: bool) -> dict[str, Any]:
    """llama.cpp kwargs for the KV cache, or {} for the plain F16 default.

    FLASH ATTENTION IS A HARD DEPENDENCY OF A QUANTIZED CACHE, not a tuning
    knob to pair with it. MEASURED on gemma-4-31b IQ4_XS: q8_0 WITHOUT flash
    attention fails to create a context at 8192, the same length it reaches
    12288 with it. Quantizing the cache while flash attention is off is
    therefore strictly worse than not quantizing at all, so it is refused
    rather than silently shipped.
    """
    name = (kv_type or "f16").strip().lower()
    if name not in _ml._KV_CACHE_TYPES:
        _ml.logger.warning(
            "gguf_unknown_kv_cache_type",
            configured=kv_type,
            known=sorted(_ml._KV_CACHE_TYPES),
            detail="falling back to f16, llama.cpp's own default",
        )
        name = "f16"

    if name == "f16":
        # Nothing to pass: this IS the default, and flash attention alone is
        # not worth forcing on when nothing depends on it.
        return {}

    if not flash_attention:
        _ml.logger.warning(
            "gguf_kv_quantization_needs_flash_attention",
            kv_cache_type=name,
            detail=(
                "GGUF_FLASH_ATTENTION is off, and a quantized KV cache without "
                "it fails to create a context at lengths it otherwise reaches. "
                "Using f16 instead — turn flash attention on to get the larger "
                "window."
            ),
        )
        return {}

    return {
        "flash_attn": True,
        "type_k": _ml._KV_CACHE_TYPES[name],
        "type_v": _ml._KV_CACHE_TYPES[name],
    }


def declared_context(path: str) -> int | None:
    """The context the model was TRAINED for, read from the file itself.

    Loading the model onto the CPU with mmap reads the hyper-parameters without
    reading the weights and without touching VRAM: MEASURED at 1.2 s and 0 MiB
    on a 7.8 GiB file. `vocab_only` is NOT usable here — it skips the hparams
    and reports `n_ctx_train = 0`.

    Why this exists: the ladder used to start from a global config default of
    8192, so a model trained for 262144 was served an 8192 window and nothing
    said so. The declared context is a property of the FILE and the only honest
    place to start from; a config default is a guess about a model it has never
    seen.

    Returns None on any failure — this is an optimisation, not a gate, and a
    model must never fail to load because its metadata could not be read.
    """
    if _ml.llama_cpp_module is None:
        return None
    try:
        _ml.llama_cpp_module.llama_backend_init()
        params = _ml.llama_cpp_module.llama_model_default_params()
        params.n_gpu_layers = 0
        params.use_mmap = True
        model = _ml.llama_cpp_module.llama_model_load_from_file(str(path).encode(), params)
        if not model:
            return None
        try:
            trained = int(_ml.llama_cpp_module.llama_model_n_ctx_train(model))
        finally:
            _ml.llama_cpp_module.llama_model_free(model)
        return trained if trained > 0 else None
    except Exception as exc:  # noqa: BLE001
        _ml.logger.warning("gguf_declared_context_probe_failed", error=str(exc)[:200])
        return None


#: Bytes per element of a KV cache entry, by cache type (`gguf_metadata.KV_BYTES_PER_ELEMENT`).
_KV_BYTES_PER_ELEMENT = KV_BYTES_PER_ELEMENT


#: Everything on the card that is neither weights, KV cache nor recurrent state: the CUDA context,
#: llama.cpp's compute buffers (the logits buffer among them) and cuBLAS workspaces.
#:
#: REFITTED 2026-11-21 from 2048 to 1280. The 2048 was fitted to gemma-4-31b with a per-token KV
#: term that was 28% LOW (60 layers x 16 KV heads x 168, where the file says 50 sliding-window
#: layers x 16 x 256 and 10 global layers x 4 x 512), so the constant carried the missing cache.
#: With the per-layer term from the file's own metadata, the two measured loads on the RTX 3090 put
#: the rest at about 1 GiB:
#:   gemma-4-31b IQ4_XS, f16 @ 4096:   20608 - 16081 weights - 3520 KV             = 1007 MiB
#:   Qwen3.6-27B Q4_K_M, f16 @ 32768:  19206 - 16038 weights - 2048 KV - 150 state  =  970 MiB
#: 1280 keeps ~300 MiB over both, and every gemma bracket point still holds (TestThePredictor...).
#:
#: A FLOOR, not the whole story (2026-11-21, evening): part of the compute buffer grows with the
#: WINDOW (`KvGeometry.compute_bytes_per_token`: the f16 KQ mask, and flash attention's f16 copy
#: of a quantized layer), so the rest is `max(_GGUF_RUNTIME_OVERHEAD_MB, _GGUF_BASE_OVERHEAD_MB
#: + compute x n_ctx)` per card (solved in `predicted_max_context`). Below a few tens of thousands of tokens the
#: floor governs and nothing changes; at model 17's 222,208 the window's own term is ~1.1 GiB.
_GGUF_RUNTIME_OVERHEAD_MB = 1280


#: The part of the rest that does not grow with the window, per card: the two measured loads put
#: it at 1,003 MiB (gemma-4-31b, f16 @ 4096, 4 MiB of mask) and 938 MiB (Qwen3.6-27B, f16 @
#: 32768, 32 MiB of mask). 1024 keeps it above both.
_GGUF_BASE_OVERHEAD_MB = 1024


#: Fraction of the card to plan against. The last few percent go to
#: fragmentation and to whatever else holds the device; planning to 100% picks
#: a context that computes as fitting and then fails to allocate.
_VRAM_PLANNING_FRACTION = 0.94


#: `llama.cpp`'s LLAMA_MAX_SEQ, used when the binding cannot be asked (`_embedding_sequences`).
_LLAMA_MAX_SEQ = 256


#: llama-cpp-python's default `n_batch`; miServer passes none.
_LLAMA_DEFAULT_N_BATCH = 512


def _embedding_sequences() -> int:
    """How many sequences a context is sized for when it is created with `embedding=True`.

    llama-cpp-python 0.3.36 (`Llama.__init__`): with `embedding`, `n_seq_max = min(n_batch,
    llama_max_parallel_sequences())` and `kv_unified = True`. The unified KV cache is shared, so
    that costs a pure-attention model nothing; but a RECURRENT state is held per sequence, so a
    hybrid model's state is multiplied by this number. For Qwen3.6-27B that is 256 x 149.6 MiB =
    37.4 GiB, which no context length can make room for: the reason a hybrid model fails to
    create a context at every length with embeddings on, and loads without them.
    """
    limit = _LLAMA_MAX_SEQ
    if _ml.llama_cpp_module is not None:
        try:
            limit = int(_ml.llama_cpp_module.llama_max_parallel_sequences())
        except Exception:  # noqa: BLE001 - an older binding: llama.cpp's constant
            limit = _LLAMA_MAX_SEQ
    return max(1, min(_LLAMA_DEFAULT_N_BATCH, limit))


def gguf_kv_bytes_per_token(path: str, kv_cache_type: str) -> float | None:
    """KV-cache bytes one token costs this model at `kv_cache_type`. None if unknowable.

    FROM THE FILE'S METADATA FIRST (`gguf_metadata.kv_geometry`): the layers that actually hold a
    cache, each at its own K and V width. A hybrid model (Qwen3.5/3.6, `full_attention_interval`
    4) caches one layer in four, and its head width is `key_length` 256, not `n_embd // n_head`
    = 213; the old formula overstated model 17's cache 3.33x and predicted 40,960 tokens where
    32,768 at f16 loaded with 19,206 MiB in use.

    Falls back to the old llama.cpp probe, `2 x n_layer x n_head_kv x (n_embd // n_head)`, when
    the header cannot be read (an older GGUF version, a cut file).
    """
    geometry = gguf_kv_geometry(str(path))
    if geometry is not None:
        per_token = geometry.bytes_per_token(kv_cache_type)
        return per_token if per_token > 0 else None
    if _ml.llama_cpp_module is None:
        return None
    try:
        _ml.llama_cpp_module.llama_backend_init()
        params = _ml.llama_cpp_module.llama_model_default_params()
        params.n_gpu_layers = 0
        params.use_mmap = True
        model = _ml.llama_cpp_module.llama_model_load_from_file(str(path).encode(), params)
        if not model:
            return None
        try:
            n_layer = int(_ml.llama_cpp_module.llama_model_n_layer(model))
            n_head_kv = int(_ml.llama_cpp_module.llama_model_n_head_kv(model))
            n_embd = int(_ml.llama_cpp_module.llama_model_n_embd(model))
            n_head = int(_ml.llama_cpp_module.llama_model_n_head(model))
        finally:
            _ml.llama_cpp_module.llama_model_free(model)

        if min(n_layer, n_head_kv, n_embd, n_head) <= 0:
            return None
        head_dim = n_embd // n_head
        per_element = _KV_BYTES_PER_ELEMENT.get(
            (kv_cache_type or "f16").strip().lower(), 2.0
        )
        return float(2 * n_layer * n_head_kv * head_dim * per_element)
    except Exception as exc:  # noqa: BLE001
        _ml.logger.warning("gguf_kv_size_probe_failed", error=str(exc)[:200])
        return None


def predicted_max_context(
    path: str,
    kv_cache_type: str,
    free_vram_mb: int,
    weights_mb: int,
    bytes_per_token: float | None = None,
    n_cards: int = 1,
    fixed_mb: float = 0,
    compute_bytes_per_token: float = 0.0,
) -> int | None:
    """The largest context the arithmetic says will fit. None if unknowable.

    A KV cache has an exact size — there is no reason to discover it by loading
    the model repeatedly:

        bytes/token = 2 (K and V) x n_layer x n_head_kv x head_dim x bytes/element

    summed over the layers that hold a cache (`gguf_kv_bytes_per_token`). For
    gemma-4-31b that is 50 x 16 x 512 + 10 x 4 x 1024 = 450,560 elements, 880 KiB
    a token at f16, about half at q8_0 — which is why quantizing the cache doubled
    the usable window. `fixed_mb` is memory that does not grow with the context: a
    hybrid model's recurrent state (150 MiB for Qwen3.6-27B, one sequence).

    VALIDATED against every measurement taken on the RTX 3090, all four gemma
    points and the Qwen3.6-27B point predicted correctly:

        f16  @ 4096  -> 20.6 GiB   loaded (20608 MiB measured)
        f16  @ 8192  -> 23.1 GiB   failed
        q8_0 @ 12288 -> 21.9 GiB   loaded
        q8_0 @ 16384 -> 23.1 GiB   failed
        Qwen3.6-27B f16 @ 32768 -> loaded (19206 MiB measured, 2026-11-21)

    This SEEDS the ladder; it does not replace it. The overhead term is
    empirical and the compute buffer grows with batch size, so the number is a
    good starting point and not a guarantee — the load attempt is still what
    decides. Returning None simply means starting from the configured ceiling,
    as before.

    `free_vram_mb` must be the free memory of the card(s) the model will use —
    one card in single-GPU mode, their sum under a layer split — and `n_cards`
    how many cards that is. The runtime overhead is PER CARD: each card of a
    split holds its own CUDA context and compute buffers. Counting it once for a
    two-card split over-predicted the window by 2 GiB of cache, and the ladder
    then spent a full model load discovering that. `bytes_per_token` may be
    passed when the caller already probed it, saving a second metadata load.

    `compute_bytes_per_token` is the compute buffer's growth with the window, on each card
    (`KvGeometry.compute_bytes_per_token`); the rest of a card is the larger of the floor and
    the base plus that, so the answer is the tighter of the two solutions.
    MEASURED on model 17 at q8_0 (2026-11-21): 38,347 B a token of window in all, against
    34,816 B of cache + 5,120 B of compute here; the old constant-only rest let "max" probe a
    window whose compute buffer it never counted.
    """
    try:
        if bytes_per_token is None:
            bytes_per_token = _ml.gguf_kv_bytes_per_token(path, kv_cache_type)
        if not bytes_per_token:
            return None

        cards = max(int(n_cards), 1)
        budget_mb = (
            free_vram_mb * _ml._VRAM_PLANNING_FRACTION
            - weights_mb
            - max(float(fixed_mb), 0.0)
        )
        floor_budget_mb = budget_mb - _ml._GGUF_RUNTIME_OVERHEAD_MB * cards
        if floor_budget_mb <= 0:
            return None
        tokens = int(floor_budget_mb * 1024 * 1024 / bytes_per_token)
        compute = max(float(compute_bytes_per_token), 0.0)
        if compute > 0:
            window_budget_mb = budget_mb - _ml._GGUF_BASE_OVERHEAD_MB * cards
            tokens = min(tokens, int(
                window_budget_mb * 1024 * 1024 / (bytes_per_token + compute * cards)))
        # Down to a 1024 boundary: the precision is not real, and a round
        # number is easier to reason about in a log line.
        return max(0, (tokens // 1024) * 1024) or None
    except Exception as exc:  # noqa: BLE001
        _ml.logger.warning("gguf_context_prediction_failed", error=str(exc)[:200])
        return None


def _context_ladder(requested: int) -> list[int]:
    """Context lengths to try, largest first.

    Halving rather than a fixed list: the gap between "fits" and "does not" is
    model- and card-specific, and a ladder derived from what was asked for
    lands close to the largest that works.
    """
    if requested <= 0:
        # 0 means "the model's full declared context" — one attempt, no ladder,
        # because there is no meaningful halving of "whatever the file says".
        return [0]
    ladder = []
    n = int(requested)
    while n >= _ml.GGUF_MIN_CONTEXT:
        ladder.append(n)
        n //= 2
    return ladder or [_ml.GGUF_MIN_CONTEXT]


#: Context window fallback. See settings.GGUF_CONTEXT_LENGTH for why this is
#: not 0: asking for the model's full declared context OOMs on a large-context
#: model, and llama.cpp's own default of 512 truncates real conversations.
GGUF_CONTEXT_FROM_FILE = 0


def _gguf_can_offload() -> bool:
    """Whether this process can put GGUF layers on a card at all.

    BOTH halves are needed. `torch.cuda.is_available()` answers "is there a
    card", which says nothing about the llama.cpp build: the wheel on PyPI is
    CPU-only, so a CUDA box that installed it offloads nothing while torch
    happily reports a GPU. `llama_supports_gpu_offload()` is the other half.
    """
    if _ml.GGUF_GPU_LAYERS == 0 or not _ml.torch.cuda.is_available():
        return False
    if _ml.llama_supports_gpu_offload is not None:
        try:
            if not _ml.llama_supports_gpu_offload():
                return False
        except Exception:  # noqa: BLE001 - a probe must never fail a load
            pass
    return True


def _gguf_device(placement: Placement) -> str:
    """Where the GGUF weights actually landed: "cuda:N", "cuda:0, cuda:1", or "cpu".

    Reported, not requested. Answering from `GGUF_GPU_LAYERS` alone would
    assert a placement that never happened on a CPU-only wheel or a box with
    no card; answering "cuda" named no card at all on a two-GPU node.
    """
    if not _gguf_can_offload() or not placement.gpu_indices:
        return "cpu"
    return ", ".join(placement.device_labels)


def _gguf_required_mb(weights_mb: int, bytes_per_token: float | None, n_ctx: int) -> int:
    """Free memory a card needs for these weights, overhead and a KV cache of `n_ctx`.

    Scaled by the planning fraction for the same reason `predicted_max_context`
    is: planning to 100% of free memory picks a card that then fails to allocate.
    """
    kv_mb = (bytes_per_token * n_ctx / (1024 * 1024)) if bytes_per_token and n_ctx > 0 else 0
    return int((weights_mb + _ml._GGUF_RUNTIME_OVERHEAD_MB + kv_mb) / _ml._VRAM_PLANNING_FRACTION)


def _gguf_shard_rule(weights_mb: int, bytes_per_token: float | None, n_ctx: int) -> ShardRule:
    """A llama.cpp layer split: weights plus KV cache, spread over cards.

    Each card offers its free memory at the planning fraction LESS its own
    runtime overhead — the same arithmetic as the single-card check
    (`_gguf_required_mb`), applied per card. The transformers rule's flat
    reserve does not describe llama.cpp, whose per-card overhead is measured.
    """
    kv_mb = (bytes_per_token * n_ctx / (1024 * 1024)) if bytes_per_token and n_ctx > 0 else 0
    return ShardRule(
        need_mb=int(weights_mb + kv_mb),
        limit_mb=lambda gpu: int(gpu.free_mb * _ml._VRAM_PLANNING_FRACTION) - _ml._GGUF_RUNTIME_OVERHEAD_MB,
    )


def plan_gguf_placement(
    weights_mb: int,
    bytes_per_token: float | None,
    target_ctx: int,
    requested: GpuRequest = None,
    gpus: Optional[list[GpuInfo]] = None,
) -> Placement:
    """Where a GGUF model goes: one card, a layer split across cards, or the CPU.

    Auto: the most-free card that holds the weights plus the KV cache at the
    context the loader is aiming for. When no card does, a layer split over the
    cards with the most free memory, as few as hold it, each counted with its own
    runtime overhead. When even every card together does not, the split still
    names every card with room, every layer is offloaded (GGUF_GPU_LAYERS=-1)
    and the context ladder shrinks the window; a model whose weights alone
    exceed the cards does not load. There is NO partial CPU offload: operator
    decision 3 allows one for GGUF and nothing implements it (this docstring said
    the model "spills" to the CPU — review round 2, 2026-09-14). When no card has
    any room at all, the whole model runs on the CPU.

    An explicit card, or "all", is sized at the SMALLEST usable context
    instead: the context ladder shrinks the window to what the cards hold, so
    refusing cards that can serve the model at a shorter context would refuse a
    load that works. Cards that cannot hold even that are refused, never
    swapped.

    `gpus` defaults to the live inventory; the pre-unload check passes a
    projection of what the cards will have once the resident model is gone.
    """
    wanted = parse_gpu_request(requested)
    if not _gguf_can_offload():
        if wanted is not None:
            # A named card on a box (or build) that offloads nothing cannot be
            # honoured; running on the CPU instead is a silent substitution.
            #
            # choose_gpu still runs first, so an unknown card is GpuNotFoundError
            # and a full one is refused with its figures. But a card that EXISTS
            # and HAS ROOM must be refused too: this used to return choose_gpu's
            # single-card placement, the load then ran with n_gpu_layers=0 or a
            # CPU-only wheel, and the model served from the CPU under a
            # placement that said "requested_card".
            choose_gpu(
                _gguf_required_mb(weights_mb, bytes_per_token, _ml.GGUF_MIN_CONTEXT),
                requested=wanted,
                gpus=(_ml.list_gpus() if _ml.torch.cuda.is_available() else []) if gpus is None else gpus,
                shard=_gguf_shard_rule(weights_mb, bytes_per_token, _ml.GGUF_MIN_CONTEXT),
            )
            raise InsufficientMemoryError(
                f"GPU {wanted!r} was requested, but llama.cpp here offloads no layers "
                f"(GGUF_GPU_LAYERS={_ml.GGUF_GPU_LAYERS}, or a CPU-only build), so the model "
                "would run on the CPU. The requested card is not swapped for the CPU; "
                "choose Auto to run on the CPU, or enable GPU offload.",
                details={
                    "requested": wanted,
                    "gguf_gpu_layers": _ml.GGUF_GPU_LAYERS,
                    "gpu_offload": False,
                },
            )
        return cpu_placement(REASON_NO_GPU)

    gpus = _ml.list_gpus() if gpus is None else gpus
    if not gpus and wanted is None:
        return cpu_placement(REASON_NO_GPU)
    if wanted is not None:
        return choose_gpu(
            _gguf_required_mb(weights_mb, bytes_per_token, _ml.GGUF_MIN_CONTEXT),
            requested=wanted,
            gpus=gpus,
            shard=_gguf_shard_rule(weights_mb, bytes_per_token, _ml.GGUF_MIN_CONTEXT),
        )
    target = target_ctx or _ml.GGUF_MIN_CONTEXT
    placement = choose_gpu(
        _gguf_required_mb(weights_mb, bytes_per_token, target),
        gpus=gpus,
        shard=_gguf_shard_rule(weights_mb, bytes_per_token, target),
    )
    if placement.is_shard and not placement.gpu_indices:
        # Not one card has room for its own runtime overhead. A split over
        # nothing would still be handed n_gpu_layers=-1 and fail at every
        # context; GGUF may run on the CPU, so it does.
        return cpu_placement(REASON_NO_GPU, required_mb=placement.required_mb)
    return placement


def _gguf_tensor_split(
    placement: Placement, configured: Optional[list[float]] = None
) -> list[float]:
    """llama.cpp's `tensor_split` for a layer split: one proportion per CUDA index.

    llama.cpp indexes the list by DEVICE, not by the cards a load uses, and a
    layer split with no list spreads over every visible card. So the list is as
    long as the highest card used, with 0 for every card the plan left out —
    that zero is what keeps a model two cards hold off a third.

    `configured` (GGUF_TENSOR_SPLIT) names one proportion per card USED, in
    index order; without it the proportions are the plan's shares, so the cards
    with the most free memory carry the most layers.

    Raises:
        ModelLoadError: `configured` does not have one value per card used. A
            misconfigured split is not guessed at: stretched or truncated, it
            would put layers on cards nobody chose.
    """
    used = placement.gpu_indices
    if not used:
        return []
    if configured is not None:
        if len(configured) != len(used):
            raise GgufTensorSplitError(
                f"GGUF_TENSOR_SPLIT has {len(configured)} value(s) but this load "
                f"splits across {len(used)} GPU(s) ({', '.join(placement.device_labels)}). "
                "Give one proportion per card used, in index order, or leave it empty "
                "to split by free memory.",
                details={
                    "tensor_split": configured,
                    "gpu_indices": used,
                    "placement": placement.to_dict(),
                },
            )
        weights = dict(zip(used, configured))
    else:
        weights = {index: float(mb) for index, mb in placement.planned_mb_by_index.items()}
    total = sum(weights.values())
    vector = [0.0] * (max(used) + 1)
    for index, weight in weights.items():
        vector[index] = round(weight / total, 4) if total > 0 else 0.0
    return vector


def _gguf_placement_kwargs(
    placement: Placement, tensor_split: Optional[list[float]] = None
) -> dict[str, Any]:
    """llama.cpp kwargs that put the model where `placement` says.

    One card: LLAMA_SPLIT_MODE_NONE with `main_gpu` = that card, so llama.cpp
    allocates nothing on the others. Its default (layer split with main_gpu 0)
    spread every GGUF model over both cards and put its scratch buffers on the
    3080 Ti.

    A split: LLAMA_SPLIT_MODE_LAYER with a `tensor_split` naming only the cards
    the plan took (see `_gguf_tensor_split`). `tensor_split` is the operator's
    GGUF_TENSOR_SPLIT, already parsed.
    """
    if placement.is_single:
        return {"split_mode": _ml._SPLIT_MODE_NONE, "main_gpu": placement.index}
    if placement.gpu_indices:
        return {
            "split_mode": _ml._SPLIT_MODE_LAYER,
            "tensor_split": _gguf_tensor_split(placement, tensor_split),
        }
    return {}


_MISSING_LIBRARY = re.compile(r"(lib[\w.+-]+\.so[\w.]*): cannot open shared object file")


def llama_unavailable_message(error: Optional[BaseException]) -> str:
    """Why GGUF cannot be served, from the import's own failure (12.5a F6).

    ⚠ "NOT INSTALLED" ONLY WHEN IT IS NOT. llama-cpp-python raises `RuntimeError` when its
    bundled library will not load; in a container started with `NVIDIA_VISIBLE_DEVICES=void` the
    CUDA wheel is installed and `libcuda.so.1` is absent, and the old text sent the operator to
    reinstall a package that was there. Names the missing library, never the path it searched.
    """
    if error is None or (isinstance(error, ImportError)
                         and str(getattr(error, "name", "") or "").split(".")[0] == "llama_cpp"):
        return ("llama-cpp-python is not installed, so GGUF models cannot be served. "
                "Install the 'gguf' extra.")
    found = _MISSING_LIBRARY.search(str(error))
    if found is None:
        return (f"llama-cpp-python is installed but could not be loaded "
                f"({type(error).__name__}), so GGUF models cannot be served; the server log "
                f"(llama_cpp_unavailable) has the cause.")
    library = found.group(1)
    hint = (" It is the NVIDIA driver's library: a CUDA build of llama-cpp-python needs the "
            "driver's libraries in the container (they are absent under "
            "NVIDIA_VISIBLE_DEVICES=void)." if library.startswith("libcuda.so") else "")
    return (f"llama-cpp-python is installed but could not be loaded: the shared library "
            f"{library} was not found, so GGUF models cannot be served.{hint}")


#: A context ceiling of 0 (stored) or "max" (API): as large a window as fits, up to what the
#: model declares (`load_gguf_model`).
CONTEXT_CEILING_MAX = 0


@dataclass(frozen=True)
class _GgufConfig:
    """The two capability choices a llama.cpp context is created with."""

    kv: str  # "f16", or the quantized cache type (q8_0, q4_0)
    embeddings: bool

    def describe(self) -> str:
        return (f"{self.kv} cache, embeddings "
                + ("on" if self.embeddings else "disabled"))


def load_gguf_model(
    model_id: int,
    model_name: str,
    cache_path: str,
    gguf_file: str,
    gpu: GpuRequest = None,
    context_ceiling: Optional[int] = None,
    ceiling_source: str = "server",
) -> LoadedModel:
    """Load one GGUF quantization through llama.cpp.

    Deliberately NOT part of ModelLoadContext: that context is a long sequence
    of transformers-specific steps — attn-implementation probing,
    BitsAndBytesConfig, dtype selection, device_map, torch.compile with a
    three-pass soak — and a GGUF load shares none of it. Threading a branch
    through all of that would leave every step reading as if it applied.

    The returned `LoadedModel` carries `engine=ENGINE_LLAMACPP`, which is what
    every consumer branches on. `tokenizer` is None: llama.cpp tokenizes
    internally and exposes no HuggingFace-shaped tokenizer, and returning a
    half-working stand-in would let code that needs a real one fail late and
    obscurely instead of at the boundary.

    `context_ceiling`: the most context to load with, in tokens; `CONTEXT_CEILING_MAX` (0) for
    as large as fits up to what the model declares; None for the server's GGUF_CONTEXT_LENGTH.
    `ceiling_source` says where it came from ("request", "model" or "server") for the record.
    """
    if _ml.Llama is None:
        raise ModelLoadError(
            llama_unavailable_message(_ml.LLAMA_IMPORT_ERROR),
            details={"model_id": model_id, "gguf_file": gguf_file},
        )

    path = Path(cache_path) / gguf_file
    if not path.is_file():
        # A directory that looks populated but lacks the chosen file is exactly
        # what a partial download of a SPLIT quantization leaves behind.
        raise ModelLoadError(
            f"GGUF file not found: {path}",
            details={"model_id": model_id, "cache_path": cache_path, "gguf_file": gguf_file},
        )

    _ml.logger.info(
        "gguf_load_started", model_id=model_id, model_name=model_name, path=str(path)
    )
    from miserver.core.config import settings as _settings

    weights_mb = int(path.stat().st_size / (1024 * 1024))
    # The cache type that will actually be asked for: a quantized type only with flash attention
    # (see `_kv_cache_kwargs`). The prediction used to be made at GGUF_KV_CACHE_TYPE even when
    # flash attention was off and the load then ran f16, so it planned for half the real cache.
    kv_kwargs = _kv_cache_kwargs(
        _settings.GGUF_KV_CACHE_TYPE, _settings.GGUF_FLASH_ATTENTION
    )
    configured_kv = (
        (_settings.GGUF_KV_CACHE_TYPE or "f16").strip().lower() if kv_kwargs else "f16"
    )
    per_token: dict[str, float | None] = {}

    def _bytes_per_token(kv_name: str) -> float | None:
        if kv_name not in per_token:
            per_token[kv_name] = _ml.gguf_kv_bytes_per_token(str(path), kv_name)
        return per_token[kv_name]

    bytes_per_token = _bytes_per_token(configured_kv)
    geometry = gguf_kv_geometry(str(path))
    fixed_mb = geometry.recurrent_state_mb(1) if geometry is not None else 0.0

    def _compute_per_token(kv_name: str) -> float:
        """The compute buffer's growth with the window, per card (0 when the header is unread)."""
        if geometry is None:
            return 0.0
        return geometry.compute_bytes_per_token(kv_name, _LLAMA_DEFAULT_N_BATCH)
    declared = _ml.declared_context(str(path))

    # THE CEILING. GGUF_CONTEXT_LENGTH is the server's default; a model row or a load request
    # may set its own (`ceiling_source`). 0 is "max": as large as fits, up to the declared length.
    ceiling = (
        int(_settings.GGUF_CONTEXT_LENGTH) if context_ceiling is None else int(context_ceiling)
    )
    want_max = ceiling <= 0
    # The context the placement is sized for: the tighter of policy and training. "max" does not
    # make a model spread over more cards to chase a longer window: it is placed as the server
    # default would place it and then takes the longest window those cards hold. Name `gpu="all"`
    # to split it.
    placement_ceiling = (
        int(_settings.GGUF_CONTEXT_LENGTH) if want_max else ceiling
    )
    target_ctx = min(
        [bound for bound in (placement_ceiling, declared) if bound and bound > 0],
        default=0,
    )

    # WHICH CARD. Decided OUTSIDE the try below, which relabels every exception
    # as a load failure: a refused or unknown card must reach the caller as
    # itself, with the per-card figures in its details.
    placement = _ml.plan_gguf_placement(weights_mb, bytes_per_token, target_ctx, requested=gpu)
    _ml.logger.info(
        "gguf_placement",
        model_id=model_id,
        mode=placement.mode,
        reason=placement.reason,
        devices=placement.device_labels,
        required_mb=placement.required_mb,
        capacity_mb=placement.capacity_mb,
    )
    # Also outside the try: a GGUF_TENSOR_SPLIT that does not match the cards
    # used is a configuration error, and must not read as a failed load.
    placement_kwargs = _gguf_placement_kwargs(
        placement, parse_gguf_tensor_split(_settings.GGUF_TENSOR_SPLIT)
    )
    # nvidia-smi, not torch: llama.cpp never creates a torch context, and
    # reading the card through torch would create one just to measure.
    free_before = reported_free_mb_by_index(placement.gpu_indices)

    # HEADROOM AND THE DECODE CHECK (2026-11-21, after model 17's crash at 222,208 tokens).
    # The cards whose free memory every window is judged by: the model's, when it offloads.
    gate_cards = list(placement.gpu_indices) if _ml._gguf_device(placement) != "cpu" else []
    headroom_mb = max(int(_settings.GGUF_CONTEXT_HEADROOM_MB), 0)
    check_mode = (_settings.GGUF_DECODE_CHECK or "auto").strip().lower()
    #: (kv, embeddings, n_ctx) -> whether a child decoded there with the headroom kept.
    checked: dict[tuple[str, bool, int], bool] = {}
    decode_trials: list[dict[str, Any]] = []
    #: What the ladder is bounded by for the configuration being tried: the prediction, or
    #: (with none) where the ladder started. A window above it is an EXTENSION.
    bound: dict[str, int | None] = {"predicted": None, "start": None}

    try:
        # START FROM WHAT THE MODEL DECLARES, capped by the ceiling.
        #
        # The ceiling is a CEILING, not a target. Starting the ladder at
        # a fixed 8192 served an 8192 window to a model trained for 262144 and
        # said nothing — MEASURED on ByteOtter/Qwen3.8-27B-TAK-Reasoning-GGUF,
        # which declares 262144 and creates a context at 131072 on this 24 GiB
        # card. The declared value is a property of the file; a config default
        # is a guess about a model it has never seen.
        #
        # The server default is not timidity: llama.cpp allocates the whole KV cache at
        # context creation, so an unbounded window reserves the card, and this
        # GPU is shared with miWorkbench's extraction, training and steering work.
        # A per-model or per-load ceiling (or "max") is the operator choosing otherwise.

        def _predict(kv_name: str) -> int | None:
            """WHAT WILL ACTUALLY FIT at `kv_name`, computed rather than discovered.

            The ladder halving down from a configured ceiling costs one full model
            load per rung — six of them to find a number the arithmetic gives in
            milliseconds. Budgeted against the card(s) the model is placed on: the chosen
            card alone in single-GPU mode, the cards the split actually uses otherwise —
            each with its own runtime overhead. This read GPU 0, so a model placed on the
            3090 had its window sized by the 3080 Ti's free memory.
            """
            try:
                free_mb = placement.capacity_mb
                if free_mb > 0:
                    return _ml.predicted_max_context(
                        str(path),
                        kv_name,
                        free_mb,
                        weights_mb,
                        bytes_per_token=_bytes_per_token(kv_name),
                        n_cards=len(placement.gpu_indices),
                        fixed_mb=fixed_mb,
                        compute_bytes_per_token=_compute_per_token(kv_name),
                    )
            except Exception as exc:  # noqa: BLE001
                _ml.logger.warning("gguf_context_prediction_skipped", error=str(exc)[:200])
            return None

        def _start_for(kv_name: str) -> tuple[int, int | None]:
            """(where the ladder starts, the prediction) for a cache type."""
            predicted = _predict(kv_name)
            if want_max:
                # As large as fits, up to what the model was trained for. Without a declared
                # length, 0 lets llama.cpp read it from the file (n_ctx_train).
                bounds = [b for b in (declared, predicted) if b]
                start = min(bounds) if bounds else 0
            else:
                # The smallest of: what the model was trained for, what the ceiling
                # allows, and what the card can hold. Each is a real bound and the
                # tightest one governs.
                bounds = [ceiling]
                if declared:
                    bounds.append(declared)
                if predicted:
                    bounds.append(predicted)
                start = min(bounds)
            bound["predicted"], bound["start"] = predicted, start
            return start, predicted

        # EMBEDDINGS ARE OPTIONAL; SERVING THE MODEL IS NOT. Decided BEFORE the ladder when the
        # arithmetic already says they cannot fit: with `embedding=True` llama-cpp-python sizes
        # the context for `_embedding_sequences()` sequences, and a hybrid model's recurrent
        # state is held per sequence (see `_embedding_sequences`). Model 17 (Qwen3.6-27B) needs
        # 256 x 149.6 MiB = 37.4 GiB for it on a 24 GiB card; the ladder spent five loads with
        # embeddings on, then five more after blaming the q8_0 cache, before trying without.
        want_embeddings = bool(_settings.GGUF_ENABLE_EMBEDDINGS)
        embeddings_reason = (
            "on: GGUF_ENABLE_EMBEDDINGS" if want_embeddings
            else "off: GGUF_ENABLE_EMBEDDINGS is false"
        )
        if (
            want_embeddings
            and geometry is not None
            and geometry.recurrent_state_bytes_per_seq > 0
            and placement.capacity_mb > 0
        ):
            n_seq = _embedding_sequences()
            state_mb = geometry.recurrent_state_mb(n_seq)
            smallest_kv_mb = (bytes_per_token or 0) * _ml.GGUF_MIN_CONTEXT / (1024 * 1024)
            need_mb = (
                weights_mb
                + _ml._GGUF_RUNTIME_OVERHEAD_MB * max(len(placement.gpu_indices), 1)
                + state_mb
                + smallest_kv_mb
            )
            room_mb = placement.capacity_mb * _ml._VRAM_PLANNING_FRACTION
            if need_mb > room_mb:
                want_embeddings = False
                embeddings_reason = (
                    f"off: with embeddings on, llama-cpp-python sizes this hybrid model's "
                    f"recurrent state for {n_seq} parallel sequences ({int(state_mb):,} MiB), "
                    f"and the card(s) hold {int(room_mb):,} MiB in all"
                )
                _ml.logger.warning(
                    "gguf_embeddings_skipped_recurrent_state",
                    model_id=model_id,
                    sequences=n_seq,
                    recurrent_state_mb=int(state_mb),
                    need_mb=int(need_mb),
                    room_mb=int(room_mb),
                    detail=(
                        "loading WITHOUT embedding support: the recurrent state embeddings need "
                        "cannot fit at any context length. Chat and completions are unaffected."
                    ),
                )

        kv_reason = (
            f"{configured_kv}: GGUF_KV_CACHE_TYPE" if kv_kwargs
            else (
                "f16: GGUF_FLASH_ATTENTION is off, and a quantized cache needs it"
                if (_settings.GGUF_KV_CACHE_TYPE or "f16").strip().lower() != "f16"
                and not _settings.GGUF_FLASH_ATTENTION
                else "f16: GGUF_KV_CACHE_TYPE"
            )
        )
        config = _GgufConfig(kv=configured_kv, embeddings=want_embeddings)

        def _kwargs_for(cfg: _GgufConfig, n_ctx: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {
                "model_path": str(path),
                # A placement with no card offloads nothing. With CUDA and a
                # GPU-capable build but an empty inventory (nvidia-smi absent or
                # timed out), placement says CPU, and -1 here made llama.cpp spread
                # every layer over every card, main_gpu 0, while the load recorded
                # "cpu" with no per-card memory.
                "n_gpu_layers": _ml.GGUF_GPU_LAYERS if placement.gpu_indices else 0,
                "n_ctx": n_ctx,
                "verbose": False,
                **(kv_kwargs if cfg.kv != "f16" else {}),
                **placement_kwargs,
            }
            if cfg.embeddings:
                # MEAN pooling, matching what the transformers path does —
                # `hidden_states[-1].mean(dim=1)` in create_embeddings. Choosing the
                # same pooling strategy is what makes the two engines' vectors
                # comparable in method rather than merely both being "embeddings".
                #
                # One instance serves BOTH create_embedding and generation, but ONLY because every
                # generation path switches the context out of embedding mode for its duration
                # (`miserver/ml/llamacpp_modes.generation_mode`). Left in embedding mode, a chat on
                # LFM2.5-1.2B-Instruct-GGUF answered 200 with EMPTY content (suite tracker 1.9);
                # the earlier note that the 3090 "serves both" held for the model it was tried on.
                kwargs["embedding"] = True
                kwargs["pooling_type"] = _ml._POOLING_MEAN
            return kwargs

        #: Every construction, in order: what was asked and whether it loaded.
        attempts: list[dict[str, Any]] = []

        def _free_now() -> dict[int, int]:
            return reported_free_mb_by_index(gate_cards)

        def _room(free: dict[int, int]) -> bool | None:
            """Whether every card keeps `headroom_mb` free; None when a card could not be read."""
            if not gate_cards or headroom_mb <= 0:
                return True
            if any(index not in free for index in gate_cards):
                return None
            return all(free[index] >= headroom_mb for index in gate_cards)

        def _is_extension(n_ctx: int) -> bool:
            """A window above what the arithmetic predicted (or, with no prediction, above the
            window the ladder started from): one only a probe can propose."""
            limit = bound["predicted"] or bound["start"]
            return bool(limit) and n_ctx > int(limit)  # type: ignore[arg-type]

        def _needs_check(n_ctx: int) -> bool:
            if not gate_cards or check_mode == "off":
                return False
            return check_mode == "always" or _is_extension(n_ctx)

        def _forbidden(n_ctx: int) -> bool:
            """GGUF_DECODE_CHECK=off: nothing is served above the prediction unchecked."""
            return bool(gate_cards) and check_mode == "off" and _is_extension(n_ctx)

        def _trial(cfg: _GgufConfig, n_ctx: int) -> bool:
            """The decode check at `n_ctx`, in a child (`gguf_decode_check`). Never raises.

            Passes when the child created the context, decoded a full batch and one more token,
            and every card still had `headroom_mb` free while it held them. The server holds no
            instance meanwhile: the child needs the card the served model will have.
            """
            key = (cfg.kv, cfg.embeddings, n_ctx)
            if key in checked:
                return checked[key]
            kwargs = _kwargs_for(cfg, n_ctx)
            result = _ml.gguf_decode_check.run_decode_check(
                kwargs, min(_LLAMA_DEFAULT_N_BATCH, n_ctx), _free_now)
            room = _room(result.free_mb) if result.decode_ok else False
            ok = bool(result.created and result.decode_ok and room is True)
            trial = {**result.to_dict(), "kv_cache_type": cfg.kv,
                     "embeddings": cfg.embeddings, "headroom_ok": room, "ok": ok}
            decode_trials.append(trial)
            checked[key] = ok
            (_ml.logger.info if ok else _ml.logger.warning)(
                "gguf_decode_check",
                model_id=model_id,
                n_ctx=n_ctx,
                ok=ok,
                created=result.created,
                decode_ok=result.decode_ok,
                exit_code=result.exit_code,
                free_mb=trial["free_mb"],
                headroom_mb=headroom_mb,
                error=result.error,
                detail=(
                    "a child process decoded a full batch at this window with the headroom kept"
                    if ok else
                    "this window cannot serve: the load steps down rather than risk the server"
                ),
            )
            return ok

        def _construct(cfg: _GgufConfig, n_ctx: int) -> Any:
            """One llama.cpp construction. None on a CONTEXT failure; raises on any other.

            A failure the ladder cannot help with raises at once — see `_is_context_related`.
            Retrying those turns one honest error into fifteen misleading ones.

            A context that loads but leaves a card under `headroom_mb` free is ALSO a window
            that does not fit (closed, None): decoding allocates more, and a failure there
            aborts the process. A window that needs the decode check (`_needs_check`) is not
            constructed here until a child has passed it; with the check off, an extension is
            not constructed at all.
            """
            record: dict[str, Any] = {"n_ctx": n_ctx, "kv_cache_type": cfg.kv,
                                      "embeddings": cfg.embeddings, "loaded": False}
            if _forbidden(n_ctx):
                record["skipped"] = "above the prediction, and GGUF_DECODE_CHECK is off"
                attempts.append(record)
                return None
            if _needs_check(n_ctx) and not _trial(cfg, n_ctx):
                record["skipped"] = "the decode check failed at this window"
                attempts.append(record)
                return None
            attempts.append(record)
            try:
                instance = _ml.Llama(**_kwargs_for(cfg, n_ctx))
            except Exception as attempt_error:  # noqa: BLE001
                if not _is_context_related(attempt_error):
                    _ml.logger.error(
                        "gguf_load_failed_not_a_context_problem",
                        model_id=model_id,
                        n_ctx=n_ctx,
                        error=str(attempt_error)[:300],
                        detail=(
                            "the model itself did not load; smaller "
                            "contexts and capability fallbacks cannot help"
                        ),
                    )
                    raise
                _ml.logger.warning(
                    "gguf_context_attempt_failed",
                    model_id=model_id,
                    n_ctx=n_ctx,
                    kv_cache_type=cfg.kv,
                    embeddings=cfg.embeddings,
                    error=str(attempt_error)[:200],
                )
                gc.collect()
                return None
            record["loaded"] = True
            if gate_cards and headroom_mb > 0:
                free = _free_now()
                record["free_mb_after"] = {f"cuda:{i}": mb for i, mb in sorted(free.items())}
                room = _room(free)
                record["headroom_ok"] = room
                if room is False:
                    _ml.logger.warning(
                        "gguf_context_headroom_short",
                        model_id=model_id,
                        n_ctx=n_ctx,
                        free_mb=record["free_mb_after"],
                        headroom_mb=headroom_mb,
                        detail=(
                            "the context was created but leaves a card under "
                            "GGUF_CONTEXT_HEADROOM_MB free; decoding allocates more, and a "
                            "failure there aborts the server. Treated as not fitting."
                        ),
                    )
                    instance.close()
                    gc.collect()
                    return None
            return instance

        def _ladder(cfg: _GgufConfig, start: int) -> tuple[Any, int, list[int]]:
            """Walk the context ladder at `cfg`: (instance, its n_ctx, rungs tried); None = all failed.

            A context that does not fit is not a failure worth propagating: the
            model loads perfectly at a smaller one, and refusing leaves the
            operator with "Failed to create llama_context" and no indication that
            a single number stands between them and a working model. MEASURED on
            gemma-4-31b Q4_K_M (17.4 GiB) on a 24 GiB card: 8192 fails — with or
            without flash attention — 4096 loads with 1.5 GiB free, 2048 loads
            with 3.3 GiB. There is no universal default; there is only what fits.
            """
            tried: list[int] = []
            for n_ctx in _context_ladder(start):
                tried.append(n_ctx)
                instance = _construct(cfg, n_ctx)
                if instance is not None:
                    return instance, n_ctx, tried
            return None, 0, tried

        def _probe_between(
            cfg: _GgufConfig, held: Any, low: int, high: int, cap: int | None = None
        ) -> tuple[Any, int]:
            """A longer window than `low` (which `held` holds), bisecting toward `high`.

            The ladder divides by two, so the answer is only ever within a
            FACTOR OF TWO of the true ceiling. MEASURED on gemma-4-31b IQ4_XS:
            the ladder settles at 8192 while 12288 loads on the same card —
            half the usable window thrown away for the sake of a tidy sequence.

            RELEASES `held` FIRST. Every construction loads the weights onto the card again, so a
            probe made while the working instance still held its 16 GiB found no room for a
            second copy: llama.cpp then fails to load the MODEL ("Failed to load model from
            file"), which is not a context failure, so the probe raised and the whole load failed
            with it. Each probe therefore runs on the card the served model will have, and the
            best window is constructed again at the end when the last probe did not keep it.

            Bounded to three probes: each is a real model load, and the remaining gain halves
            every time while the cost does not. `cap` bounds every probe (the declared length).

            A probe ABOVE THE PREDICTION is decided by the decode check alone (`_trial`, a
            child process): "a context could be created" let model 17 settle at 222,208 tokens
            with ~60 MiB free, and its first longer prompt aborted the server. Such a probe is
            not constructed here; the window that passed is constructed once, at the end. With
            GGUF_DECODE_CHECK=off no probe goes above the prediction.
            """
            held.close()
            best = None
            settled = low
            for _ in range(3):
                mid = ((low + high) // 2 // 1024) * 1024
                if cap is not None:
                    mid = min(mid, cap)
                if mid <= low or mid >= high:
                    break
                if best is not None:
                    best.close()
                    best = None
                if _forbidden(mid):
                    high = mid
                    continue
                if _needs_check(mid):
                    if _trial(cfg, mid):
                        low = mid
                    else:
                        high = mid
                    continue
                candidate = _construct(cfg, mid)
                if candidate is None:
                    high = mid
                    continue
                best = candidate
                low = mid
            if best is None:
                best = _construct(cfg, low)
                if best is None and low != settled:
                    # The window the child passed no longer keeps the headroom in this process
                    # (something else took memory meanwhile): the window that loaded before.
                    low = settled
                    best = _construct(cfg, low)
                if best is None:
                    # The window that loaded moments ago no longer does (another tenant took
                    # memory between the probes): walk down from below it.
                    best, low, _ = _ladder(cfg, low // 2)
                    if best is None:
                        raise ModelLoadError(
                            f"A context of {low} tokens loaded and then could not be created "
                            "again after probing for a longer one: something else took memory "
                            "on the card in between. Retry the load.",
                            details={"model_id": model_id, "attempts": attempts},
                        )
            return best, low

        def _settle(cfg: _GgufConfig, start: int) -> tuple[Any, int]:
            """The ladder at `cfg`, then the bisection that recovers what halving skipped."""
            instance, n_ctx, tried = _ladder(cfg, start)
            if instance is None:
                return None, 0
            if len(tried) > 1:
                # The ladder found `n_ctx` works and the rung above it does not; the true
                # ceiling is between them. Only worth probing when that gap is wide
                # enough to matter — a 1024-token gain does not justify a model load.
                failed_above = tried[-2]
                if failed_above - n_ctx > 2048:
                    better, reached = _probe_between(cfg, instance, n_ctx, failed_above)
                    if better is not None and reached > n_ctx:
                        _ml.logger.info(
                            "gguf_context_bisected_upward",
                            model_id=model_id,
                            ladder_settled_at=n_ctx,
                            actually_reached=reached,
                            detail="halving alone would have served the smaller window",
                        )
                    return better, reached
            elif want_max and start > 0 and declared and n_ctx < declared:
                # "max": the first rung loaded, so the prediction was the binding bound and it
                # is conservative by design (the planning fraction, the overhead). Probe above
                # it toward the declared length, at most double the prediction.
                better, reached = _probe_between(
                    cfg, instance, n_ctx, min(declared, 2 * n_ctx) + 1024, cap=declared
                )
                if better is not None and reached > n_ctx:
                    _ml.logger.info(
                        "gguf_context_bisected_upward",
                        model_id=model_id,
                        ladder_settled_at=n_ctx,
                        actually_reached=reached,
                        detail="context ceiling 'max': probed above the prediction",
                    )
                return better, reached
            return instance, n_ctx

        start_ctx, predicted = _start_for(config.kv)
        _ml.logger.info(
            "gguf_context_target",
            model_id=model_id,
            declared=declared,
            ceiling="max" if want_max else ceiling,
            ceiling_source=ceiling_source,
            predicted_fit=predicted,
            starting_at=start_ctx,
            kv_cache_type=config.kv,
            embeddings=config.embeddings,
        )
        llm, n_ctx = _settle(config, start_ctx)

        # A LADDER THAT FAILS AT EVERY LENGTH WAS NEVER ABOUT LENGTH: ISOLATE THE CAUSE.
        #
        # Two capabilities can make llama.cpp refuse a context at every length: embeddings (a
        # hybrid model's per-sequence state, above; some architectures' pooling), and a quantized
        # KV cache (a build or architecture without it). The old order dropped the CACHE first,
        # with embeddings still on, and blamed it: model 17 (Qwen3.6-27B, 2026-11-21) failed ten
        # rungs, was logged "this build or architecture refuses" q8_0, and now serves an f16
        # cache — twice the memory a token, for nothing — because embeddings were the cause.
        #
        # Now each candidate changes ONE thing and is tried ONCE, at the smallest length the
        # ladder tried: same cache without embeddings first (it keeps the window), then f16 with
        # embeddings as configured, then both. The first that loads names the cause, and only
        # then is the ladder walked again with it.
        isolation: list[dict[str, Any]] = []
        failed_config = config
        if llm is None:
            floor = min(
                [a["n_ctx"] for a in attempts if a["n_ctx"] > 0], default=_ml.GGUF_MIN_CONTEXT
            )
            candidates: list[tuple[_GgufConfig, str]] = []
            if config.embeddings:
                candidates.append((_GgufConfig(config.kv, False), "embeddings"))
            if config.kv != "f16":
                candidates.append((_GgufConfig("f16", config.embeddings), "kv_cache"))
            if config.embeddings and config.kv != "f16":
                candidates.append((_GgufConfig("f16", False), "both"))
            for candidate, cause in candidates:
                probe = _construct(candidate, floor)
                isolation.append({"tried": candidate.describe(), "n_ctx": floor,
                                  "loaded": probe is not None})
                if probe is None:
                    continue
                probe.close()
                if cause in ("embeddings", "both"):
                    embeddings_reason = (
                        f"off: no context could be created with embeddings at any length down "
                        f"to {floor}; without them it loaded at {floor}"
                        + (f" with the {config.kv} cache unchanged" if cause == "embeddings"
                           else "")
                    )
                    _ml.logger.warning(
                        "gguf_retrying_without_embeddings",
                        model_id=model_id,
                        isolated_at=floor,
                        kv_cache_type=candidate.kv,
                        detail=(
                            "no context could be created with embeddings enabled; "
                            f"without them one loaded at {floor}. Retrying WITHOUT "
                            "embeddings — chat and completions will work, /v1/embeddings "
                            "will not."
                        ),
                    )
                if cause in ("kv_cache", "both"):
                    kv_reason = (
                        f"f16: no context could be created with a {config.kv} cache at any "
                        f"length down to {floor}; an f16 cache loaded at {floor}"
                        + (" with embeddings unchanged" if cause == "kv_cache" else "")
                    )
                    _ml.logger.warning(
                        "gguf_retrying_with_f16_kv_cache",
                        model_id=model_id,
                        isolated_at=floor,
                        kv_cache_type=config.kv,
                        detail=(
                            f"no context could be created with a {config.kv} cache, and an f16 "
                            f"one loaded at {floor}: this build or architecture refuses it. "
                            "Retrying at f16, which holds a SMALLER context for the same memory."
                        ),
                    )
                config = candidate
                start_ctx, predicted = _start_for(config.kv)
                llm, n_ctx = _settle(config, start_ctx)
                break

        if llm is None:
            tried = ", ".join(f"{p['tried']} at {p['n_ctx']}: failed" for p in isolation)
            short = [a for a in attempts if a.get("headroom_ok") is False]
            headroom_note = (
                f" {len(short)} of the attempts created a context but left a card under the "
                f"{headroom_mb} MiB GGUF_CONTEXT_HEADROOM_MB keeps free for decoding (smallest: "
                f"{short[-1]['n_ctx']} tokens, free {short[-1].get('free_mb_after')}); free memory "
                "on the card, or lower GGUF_CONTEXT_HEADROOM_MB knowingly."
                if short else ""
            )
            raise ModelLoadError(
                "Could not create a llama.cpp context at any context length (tried "
                f"{[a['n_ctx'] for a in attempts if a['kv_cache_type'] == failed_config.kv and a['embeddings'] == failed_config.embeddings]} "
                f"with {failed_config.describe()}). Isolation probes: "
                f"{tried or 'none apply to this configuration'}.{headroom_note} "
                "Check the backend log for llama.cpp's own diagnostic on each "
                "attempt — the cause is recorded there and is not always "
                "memory.",
                details={"model_id": model_id, "attempts": attempts, "isolation": isolation,
                         "decode_trials": decode_trials},
            )

        if _settings.GGUF_ENABLE_EMBEDDINGS and not config.embeddings:
            _ml.logger.warning(
                "gguf_embeddings_unavailable",
                model_id=model_id,
                n_ctx=n_ctx,
                reason=embeddings_reason,
                detail="loaded WITHOUT embedding support. Chat and completions are unaffected.",
            )
        if n_ctx != start_ctx:
            # The context actually obtained is RECORDED and logged. Serving a 2048
            # window while the configuration says 8192 would truncate long prompts
            # for reasons nothing on the system explains.
            _ml.logger.warning(
                "gguf_context_reduced" if n_ctx < start_ctx else "gguf_context_extended",
                model_id=model_id,
                requested=start_ctx,
                actual=n_ctx,
                detail=(
                    "the configured context did not fit; long prompts will be "
                    "truncated at the smaller window" if n_ctx < start_ctx
                    else "a longer window than predicted loaded"
                ),
            )
    except Exception as e:  # noqa: BLE001 - surfaced as a load failure
        raise ModelLoadError(
            f"Failed to load GGUF model: {e}",
            details={"model_id": model_id, "path": str(path)},
        ) from e

    load_decisions: dict[str, Any] = {
        "kv_cache_type": config.kv,
        "kv_cache_reason": kv_reason,
        "embeddings": config.embeddings,
        "embeddings_reason": embeddings_reason,
        "context": {
            "ceiling": "max" if want_max else ceiling,
            "ceiling_source": ceiling_source,
            "declared": declared,
            "predicted_fit": predicted,
            "started_at": start_ctx,
            "loaded": n_ctx,
        },
        "kv_geometry": geometry.to_dict() if geometry is not None else None,
        "attempts": attempts,
        "isolation": isolation,
    }

    size_mb = int(path.stat().st_size / (1024 * 1024))
    device = _ml._gguf_device(placement)
    gguf_gpu_indices = placement.gpu_indices if device != "cpu" else []
    # nvidia-smi reads the driver's free memory, so unlike the torch allocator
    # it DOES see llama.cpp's weights and KV cache.
    free_after = reported_free_mb_by_index(gguf_gpu_indices)
    memory_by_device_mb = memory_used_by_device(free_before, free_after, gguf_gpu_indices)
    # WHAT IS LEFT FOR DECODING, per card: the figure model 17's crash needed and nothing showed
    # (24,040 MiB "used" read as ~500 MiB spare against a 24,576 MiB card; it was ~60 MiB).
    free_mb_after_load = {f"cuda:{i}": mb for i, mb in sorted(free_after.items())}
    load_decisions["headroom"] = {
        "required_mb": headroom_mb if gate_cards else 0,
        "free_mb_after_load": free_mb_after_load,
        "ok": _room(free_after) if gate_cards else None,
    }
    served_key = (config.kv, config.embeddings, int(n_ctx))
    load_decisions["decode_check"] = {
        "mode": check_mode,
        "tokens": min(_LLAMA_DEFAULT_N_BATCH, int(n_ctx)) if n_ctx else _LLAMA_DEFAULT_N_BATCH,
        # True: a child decoded at the served window with the headroom kept. None: no check
        # covered it (at or below the prediction under "auto", or a CPU load). Never False: a
        # window that failed is not served.
        "ok": True if checked.get(served_key) else None,
        "step_downs": sum(1 for t in decode_trials if not t["ok"]),
        "trials": decode_trials,
    }
    _ml.logger.info("gguf_load_decisions", model_id=model_id, **{
        k: v for k, v in load_decisions.items() if k not in ("attempts", "kv_geometry")})
    _ml.logger.info(
        "gguf_load_complete",
        model_id=model_id,
        size_mb=size_mb,
        device=device,
        memory_by_device_mb=memory_by_device_mb,
        free_mb_after_load=free_mb_after_load,
    )

    return _ml.LoadedModel(
        model_id=model_id,
        model_name=model_name,
        model=llm,
        tokenizer=None,
        loaded_at=datetime.utcnow(),
        # The file's size on disk, not a torch measurement: llama.cpp allocates
        # outside torch, so torch.cuda.mem_get_info would not attribute it here.
        memory_used_mb=size_mb,
        # What llama.cpp ACTUALLY used, not what we asked for: with
        # n_gpu_layers=-1 on a CPU-only build (or a box with no card) the
        # weights are in host RAM, and recording "cuda" there would make
        # /api/models/status assert a placement that never happened.
        #
        # BOTH halves are needed. `torch.cuda.is_available()` answers "is there
        # a card", which says nothing about the llama.cpp build: the wheel on
        # PyPI is CPU-only, so a CUDA box that installed it offloads nothing
        # while torch happily reports a GPU. `llama_supports_gpu_offload()` is
        # the other half, and it is asked of the library that did the loading.
        device=device,
        gpu_indices=gguf_gpu_indices,
        memory_by_device_mb=memory_by_device_mb,
        placement={
            **placement.to_dict(),
            "devices": device.split(", "),
            "gpu_indices": gguf_gpu_indices,
        },
        dtype="gguf",
        attn_implementation="llama.cpp",
        # The label comes from the catalogue's parser, which reads the
        # quantization token wherever it sits in the name. The previous
        # `stem.rsplit(".")[-1]` assumed a dot before it: correct for
        # "Model.Q4_K_M.gguf", but "qwen2.5-7b-instruct-q4_k_m.gguf" is a
        # perfectly ordinary name and it yielded "5-7b-instruct-q4_k_m".
        quantization_method=f"gguf:{quant_label_from_path(gguf_file) or 'unknown'}",
        engine=_ml.ENGINE_LLAMACPP,
        # The length that CONSTRUCTED, never a probe's: a failed bisection probe once left 5120
        # reported for a model serving 4096.
        context_length=int(n_ctx),
        supports_embeddings=bool(config.embeddings),
        kv_cache_type=config.kv,
        load_decisions=load_decisions,
    )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "CONTEXT_CEILING_MAX",
    "GGUF_CONTEXT_FROM_FILE",
    "GGUF_GPU_LAYERS",
    "GGUF_MIN_CONTEXT",
    "declared_context",
    "gguf_kv_bytes_per_token",
    "llama_unavailable_message",
    "load_gguf_model",
    "plan_gguf_placement",
    "predicted_max_context",
]
