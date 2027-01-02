"""Attention-implementation choice and checkpoint inspection: quantization, weights and materialised size (moved from model_loader.py, A29; model_loader re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import os
from pathlib import Path
from typing import Any, Optional
from miserver.ml.memory_utils import MEMORY_OVERHEAD_FACTOR
from miserver.ml.native_dtype import resolve_for_config
from miserver.ml.gpu_placement import (
    BNB_MAX_MEMORY_FACTOR,
)


class _Origin:
    """Reads `miserver.ml.model_loader` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.ml.model_loader"), name)


_ml = _Origin()


#: The sub-config key that holds the language model in a composite config (a
#: vision/audio + text checkpoint such as Gemma 3/4, LLaVA, Qwen-VL): the one key
#: 128 composite configs in transformers 5.20.1 share for their text stack.
_TEXT_SUB_CONFIG_KEY = "text_config"


#: What transformers says when a model class (or a sub-model of a composite) has
#: no path for the attention implementation it was explicitly asked for.
_ATTN_UNSUPPORTED_MARKER = "does not support an attention implementation"


def _attn_implementation_for(config: Any, requested: str) -> "str | dict[str, str]":
    """The `attn_implementation` to pass `from_pretrained` for this config.

    A plain string is applied to EVERY sub-config, and an explicit request is a
    hard requirement: transformers raises instead of falling back. Gemma 4's
    audio tower has no SDPA, flash or flex path in transformers 5.20.1, so
    `"sdpa"` refused the whole multimodal checkpoint (kushalpatil/jevify-gemma4-e4b,
    2026-10-18). For a composite config the requested implementation goes to the
    text stack only, which is what miServer serves; every other tower is left
    unset, and transformers' default picks SDPA where that tower supports it and
    eager where it does not. A config with no sub-configs (Llama, Qwen, Gemma 2,
    text-only Gemma 3) gets the plain string, as before.
    """
    sub_configs = getattr(config, "sub_configs", None)
    if not isinstance(sub_configs, dict) or not sub_configs:
        return requested
    if _TEXT_SUB_CONFIG_KEY in sub_configs:
        return {_TEXT_SUB_CONFIG_KEY: requested}
    # A composite with no `text_config`: no tower is named as the text stack,
    # so every one takes the default (SDPA where supported, eager otherwise).
    _ml.logger.info(
        "attn_implementation_left_to_default",
        sub_configs=sorted(sub_configs),
        requested=requested,
        reason="composite config without a text_config; each tower takes its own default",
    )
    return {}


def _is_attn_unsupported(exc: BaseException) -> bool:
    """True when transformers refused an explicitly requested attention implementation."""
    return isinstance(exc, ValueError) and _ATTN_UNSUPPORTED_MARKER in str(exc)


def _from_pretrained_with_attn_fallback(
    model_class: Any, cache_path: str, load_kwargs: dict[str, Any], model_id: Any = None
) -> Any:
    """`model_class.from_pretrained`, retried ONCE without an explicit attention choice.

    The refusal is raised while the model is constructed, before any weight is
    read, so the retry costs no load. Without `attn_implementation` transformers
    picks SDPA for each (sub-)model that supports it and eager for each that does
    not. `load_kwargs` is updated in place so a later class fallback does not
    repeat the refused request.
    """
    try:
        return model_class.from_pretrained(cache_path, **load_kwargs)
    except ValueError as e:
        if not _is_attn_unsupported(e) or "attn_implementation" not in load_kwargs:
            raise
        refused = load_kwargs.pop("attn_implementation")
        _ml.logger.warning(
            "attn_implementation_refused_retrying_with_default",
            model_id=model_id,
            model_class=getattr(model_class, "__name__", str(model_class)),
            requested=refused,
            error=str(e).split(". ")[0],
        )
        return model_class.from_pretrained(cache_path, **load_kwargs)


def _served_attn_implementation(model: Any, fallback: str) -> str:
    """The attention implementation the served text stack actually resolved to."""
    config = getattr(model, "config", None)
    try:
        text_config = config.get_text_config() if config is not None else None
    except Exception:  # noqa: BLE001 - a config without get_text_config
        text_config = None
    for candidate in (text_config, config):
        value = getattr(candidate, "_attn_implementation", None)
        if isinstance(value, str) and value:
            return value
    return fallback


def _is_offload_refusal(exc: BaseException) -> bool:
    """Whether transformers refused a bitsandbytes device map that leaves the GPU.

    Matched on its message because it is a plain ValueError
    (`quantizer_bnb_{4,8}bit.validate_environment`, transformers 5.15.1). It is
    raised while the device map is computed, before any weight is read.
    """
    return isinstance(exc, ValueError) and "dispatched on the CPU or the disk" in str(exc)


def checkpoint_quantization_config(cache_path: Optional[str]) -> Optional[dict[str, Any]]:
    """A checkpoint's own `quantization_config`, when its config.json holds one as an object.

    None for a missing or unreadable config.json, a null value, or anything that
    is not an object — the same reading as ModelLoadContext.load's config.json
    fallback.
    """
    if not cache_path:
        return None
    import json
    import os

    try:
        with open(os.path.join(cache_path, "config.json")) as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    value = raw.get("quantization_config")
    return value if isinstance(value, dict) else None


def checkpoint_is_pre_quantized(cache_path: Optional[str]) -> bool:
    """Whether a checkpoint ships its own quantization (GPTQ, AWQ, BitNet, ...).

    Read from its config.json: a `quantization_config` OBJECT. This is what
    ModelLoadContext.load reads before it decides against bitsandbytes — its
    AutoConfig reading, and its config.json fallback, which treats a null or
    non-object value as not quantized — and the placement decision must read the
    SAME thing. Until review round 1
    (2026-09-14) no caller passed `is_pre_quantized` to it at all, so a GPTQ or
    AWQ checkpoint on a Q4 or Q8 row was planned with bitsandbytes' 0.9, which
    transformers never applies to it, and a split that fits was refused — before
    the unload and again at load.

    A path with no readable config.json is not pre-quantized: the load would
    apply the row's quantization to it.
    """
    return checkpoint_quantization_config(cache_path) is not None


def pre_quantized_max_memory_factor(quantization_config: Optional[dict[str, Any]]) -> float:
    """What transformers multiplies `max_memory` by to load a checkpoint with this quantization.

    Asked of the quantizer class transformers itself picks for the config
    (`AUTO_QUANTIZER_MAPPING`, keyed the way `AutoQuantizationConfig.from_dict`
    keys it). In transformers 5.15.1 the bitsandbytes, BitNet, torchao and quanto
    quantizers take 0.9 (`adjust_max_memory`); AWQ, GPTQ, FP8 and the rest leave
    it whole.

    Review round 1 planned EVERY pre-quantized checkpoint at 1.0, on the belief
    that only miServer's own Q4/Q8 load meets bitsandbytes. A checkpoint uploaded
    already quantized by bitsandbytes (the `-bnb-4bit` repos) or BitNet gets the
    same quantizer class from its own config, so the plan promised 10% more than
    transformers would place, and a split it accepted could map to disk. Review
    round 2, 2026-09-14.

    The class is asked WITHOUT being constructed: constructing one checks for its
    kernel package (GPTQ needs optimum), which says nothing about memory. A
    method transformers does not know gets no quantizer and loads unquantized:
    1.0. A class that cannot answer is planned at bitsandbytes' 0.9 — refusing
    early is the cheaper mistake.
    """
    if not quantization_config:
        return 1.0
    try:
        from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING
    except ImportError:
        return 1.0
    method = quantization_config.get("quant_method")
    if quantization_config.get("load_in_8bit") or quantization_config.get("load_in_4bit"):
        method = (
            "bitsandbytes_4bit" if quantization_config.get("load_in_4bit") else "bitsandbytes_8bit"
        )
    quantizer_class = AUTO_QUANTIZER_MAPPING.get(method) if isinstance(method, str) else None
    if quantizer_class is None:
        return 1.0
    probe = 1_000_000
    try:
        adjusted = quantizer_class.adjust_max_memory(object.__new__(quantizer_class), {0: probe})
        return float(adjusted[0]) / probe
    except Exception as e:  # noqa: BLE001 - a quantizer that needs its own state
        _ml.logger.warning(
            "pre_quantized_max_memory_factor_unknown", quant_method=method, error=str(e)[:200]
        )
        return BNB_MAX_MEMORY_FACTOR


#: Weight files counted by size when a checkpoint has no safetensors file (055 D20 fallback).
_NON_SAFETENSORS_WEIGHTS = ("*.bin", "*.pt", "*.pth")
#: A safetensors header longer than this is treated as damaged (never read whole into memory).
_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024


def _safetensors_data_bytes(path: Path) -> int:
    """The tensor data bytes a safetensors file declares in its header (header only; no tensor is read).

    Raises ValueError for a damaged header (short file, oversized or unparsable header, bad offsets)."""
    import json
    import struct

    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise ValueError("short file")
        (length,) = struct.unpack("<Q", head)
        if length > _MAX_SAFETENSORS_HEADER:
            raise ValueError("header too long")
        raw = handle.read(length)
    if len(raw) != length:
        raise ValueError("short header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("header is not an object")
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        if not (isinstance(start, int) and isinstance(end, int)) or end < start:
            raise ValueError("bad offsets")
        total += end - start
    return total


def _weights_root(root: Path) -> Path:
    """The directory a checkpoint's weights are read from (DEBT-055-c).

    An HF hub cache repository (`models--org--name/` with `snapshots/<revision>/`, `refs/` and `blobs/`) holds one
    folder per revision it ever fetched; reading all of them counted every revision. It is read at ONE snapshot: the
    revision `refs/main` names, else the newest snapshot folder. miServer's own downloads are flat `local_dir` folders
    and are read as they are."""
    snapshots = root / "snapshots"
    if not snapshots.is_dir():
        return root
    try:
        named = snapshots / (root / "refs" / "main").read_text(encoding="utf-8").strip()
        if named.is_dir() and named.parent == snapshots:
            return named
    except (OSError, ValueError):
        pass
    revisions = [p for p in snapshots.iterdir() if p.is_dir()]
    return max(revisions, key=lambda p: (p.stat().st_mtime, p.name)) if revisions else root


def _weight_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """Files under `root` matching `patterns`, sorted, each real file once (a hub snapshot symlinks into `blobs/`),
    none under a hidden folder (`.cache/huggingface/` holds a download's metadata and partial files)."""
    seen: set[str] = set()
    out: list[Path] = []
    for path in sorted({p for pattern in patterns for p in root.rglob(pattern)}):
        if any(part.startswith(".") for part in path.relative_to(root).parts[:-1]) or not path.is_file():
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        out.append(path)
    return out


def checkpoint_weights_bytes(cache_path: Optional[str]) -> Optional[int]:
    """The exact bytes a checkpoint's weights store, or None when it holds no weight file (055 D20, FTDD §6.5a).

    The rule shared with miWorkbench 069 (`docs/schemas/probe-head-ceiling-cases.json`): when the checkpoint has
    ANY safetensors file, the sum of the tensor data bytes their headers declare (header only); a stray `.bin` or
    `.pt` beside them is NOT added (it is another copy, not more weights). When a safetensors header is damaged,
    the safetensors files' sizes. Only when there is no safetensors file at all, the sizes of the other weight
    files. Never a parameter count times a guessed dtype width. Read at one revision, each real file once, nothing
    under a hidden folder (`_weights_root`, `_weight_files`; DEBT-055-c).
    """
    if not cache_path:
        return None
    try:
        root = Path(cache_path)
        if not root.is_dir():
            return None
        root = _weights_root(root)
        safetensors = _weight_files(root, ("*.safetensors",))
        if safetensors:
            # A repo shipping `consolidated.safetensors` beside `model*.safetensors` stores one copy twice.
            named = [p for p in safetensors if p.name.startswith("model")]
            files = named or safetensors
            try:
                return sum(_safetensors_data_bytes(p) for p in files)
            except (OSError, ValueError, KeyError, TypeError):
                return sum(p.stat().st_size for p in files)
        others = _weight_files(root, _NON_SAFETENSORS_WEIGHTS)
        if others:
            return sum(p.stat().st_size for p in others)
    except OSError:
        return None
    return None


def checkpoint_weights_mb(cache_path: Optional[str]) -> int:
    """The weights a checkpoint stores, in MB; 0 when none are found. Sizes a load (GPU placement).

    From the safetensors (or .bin) index's `total_size` when there is one, else the tensor data bytes the
    `model*.safetensors` headers declare (their file sizes when a header is damaged), else the sizes of
    `pytorch_model*.bin`. Named patterns, not every weight file: some repos ship a second copy of the same tensors
    (`consolidated.safetensors`), and a training folder's `optimizer.pt` is not weights a load places. Read at one
    revision of a hub cache, each real file once (`_weights_root`, `_weight_files`; DEBT-055-c, which moved this
    onto the header rule `checkpoint_weights_bytes` reads).
    """
    if not cache_path:
        return 0
    import json

    root = _weights_root(Path(cache_path))
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            with open(root / index_name) as handle:
                total = json.load(handle).get("metadata", {}).get("total_size")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(total, (int, float)) and not isinstance(total, bool) and total > 0:
            return int(total / (1024 * 1024))
    try:
        named = [p for p in _weight_files(root, ("model*.safetensors",)) if p.parent == root]
        if named:
            try:
                return int(sum(_safetensors_data_bytes(p) for p in named) / (1024 * 1024))
            except (OSError, ValueError, KeyError, TypeError):
                return int(sum(p.stat().st_size for p in named) / (1024 * 1024))
        bins = [p for p in _weight_files(root, ("pytorch_model*.bin",)) if p.parent == root]
        if bins:
            return int(sum(p.stat().st_size for p in bins) / (1024 * 1024))
    except OSError:
        return 0
    return 0
    import json

    root = Path(cache_path)
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            with open(root / index_name) as handle:
                total = json.load(handle).get("metadata", {}).get("total_size")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(total, (int, float)) and not isinstance(total, bool) and total > 0:
            return int(total / (1024 * 1024))
    for pattern in ("model*.safetensors", "pytorch_model*.bin"):
        try:
            sizes = [path.stat().st_size for path in root.glob(pattern) if path.is_file()]
        except OSError:
            sizes = []
        if sizes:
            return int(sum(sizes) / (1024 * 1024))
    return 0


#: Which part of a meta-device check failed decides how the failure is logged.
_STAGE_CHECKPOINT = "checkpoint"


_STAGE_ENGINE = "engine"


def _transformers_version() -> str:
    try:
        import transformers

        return str(getattr(transformers, "__version__", "unknown"))
    except ImportError:
        return "unavailable"


def _log_unverified(
    stage: str, error: BaseException, unverifiable_event: str, engine_event: str, **fields: Any
) -> None:
    """Log a meta-device check that could not run: the checkpoint's limit, or transformers'.

    The split preflight and the materialised sizing go through transformers
    PRIVATE functions (`_get_device_map`, `compute_module_sizes`,
    `get_hf_quantizer`). A checkpoint whose config no class builds on the meta
    device, or whose quantizer's package is missing, is a WARNING: that
    checkpoint cannot be verified here, and the load decides. A failure in
    transformers' own machinery, after the config, the class and the quantizer
    all built (an import that is gone, a call whose signature changed), is an
    ERROR with its own event. It happens to every checkpoint, so the check has
    gone dark for every load, and under the one shared warning it read as a run
    of odd checkpoints. Review round 4, 2026-09-14.
    """
    if stage == _STAGE_ENGINE:
        _ml.logger.error(
            engine_event,
            transformers_version=_transformers_version(),
            error_type=type(error).__name__,
            error=str(error)[:300],
            **fields,
        )
    else:
        _ml.logger.warning(unverifiable_event, error=str(error)[:300], **fields)


def checkpoint_materialised_mb(cache_path: Optional[str], trust_remote_code: bool = False) -> int:
    """What a pre-quantized checkpoint occupies once transformers has loaded it, in MB; 0 when unknown.

    The weights a checkpoint stores are not always what is loaded. transformers'
    quantizer decides in `validate_environment` whether to keep the stored
    precision, and some DEQUANTIZE to bf16: FineGrainedFP8 on a card below
    compute capability 8.9 (the RTX 3090 and 3080 Ti are 8.6), MXFP4 without the
    `kernels` package or Triton (transformers 5.15.1). So the checkpoint's config
    is built on the meta device with the quantizer the load constructs, and its
    modules are sized the way transformers sizes them for a device map
    (`compute_module_sizes`), with no weight read. The quantizer's own
    `validate_environment` reads the current card's compute capability, exactly
    as the load's does, and that initialises CUDA in this process.

    0 means unknown, never empty: no config, a method with no transformers
    quantizer, or a quantizer that cannot be constructed here (GPTQ without
    optimum — the load fails the same way). Review round 3, 2026-09-14. A
    failure in transformers' own machinery is logged apart (_log_unverified).
    """
    if not cache_path or _ml.AutoConfig is None:
        return 0
    stage = _STAGE_ENGINE  # the imports are transformers' private API
    try:
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.quantizers.auto import get_hf_quantizer

        stage = _STAGE_CHECKPOINT
        config = _ml.AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
        hf_quantizer, config, device_map = get_hf_quantizer(config, None, "sequential", True, {})
        if hf_quantizer is None:
            return 0
        materialised_dtype = resolve_for_config("FP16", config).torch_dtype
        model = _ml._meta_model(config, trust_remote_code, materialised_dtype)
        # Config, class and quantizer all built: from here a failure is transformers'.
        stage = _STAGE_ENGINE
        hf_quantizer.preprocess_model(
            model=model,
            dtype=materialised_dtype,
            device_map=device_map,
            checkpoint_files=None,
            use_kernels=False,
        )
        sizes, _ = compute_module_sizes(model, hf_quantizer)
    except Exception as e:  # noqa: BLE001 - unknown here; what the checkpoint stores is the floor
        _log_unverified(
            stage,
            e,
            unverifiable_event="checkpoint_materialised_size_unknown",
            engine_event="checkpoint_materialised_engine_failed",
            cache_path=cache_path,
        )
        return 0
    return int(sizes.get("", 0) / (1024 * 1024))


def transformers_estimate_mb(
    row_estimate_mb: int,
    cache_path: Optional[str],
    pre_quantization: Optional[dict[str, Any]],
    trust_remote_code: bool = False,
) -> int:
    """The memory a transformers load of this checkpoint is planned for, in MB.

    A row's estimate is its parameter count at its quantization LABEL
    (memory_utils.estimate_memory_mb). A pre-quantized checkpoint loads at its
    own precision whatever the label says — and the troubleshooting guide tells
    operators to download GPTQ/AWQ checkpoints as FP16 — so it is sized from the
    weights it stores, with the same runtime overhead. Label-sized, a 4-bit GPTQ
    checkpoint of a 32B model on an FP16 row was planned at ~74 GB against its
    ~19 GB of weights, and refused on a node where one card holds it. Review
    round 2, 2026-09-14.

    What it stores is a FLOOR, not the answer: transformers dequantizes some
    methods on these cards (checkpoint_materialised_mb). An FP8 checkpoint of a
    14B model stores ~15 GB and loads as 28 GB of bf16; sized from its files it
    was planned whole onto the 3090 and would run out of memory mid-load, after
    the resident model was unloaded. It is sized at the larger of the two.
    Review round 3, 2026-09-14.

    Anything else, or a checkpoint that cannot be measured either way, keeps the
    row's estimate.
    """
    if pre_quantization is None:
        return int(row_estimate_mb or 0)
    weights_mb = max(
        checkpoint_weights_mb(cache_path),
        checkpoint_materialised_mb(cache_path, trust_remote_code),
    )
    if weights_mb <= 0:
        return int(row_estimate_mb or 0)
    return int(weights_mb * MEMORY_OVERHEAD_FACTOR)


def _read_config_json(cache_path: Optional[str]) -> Optional[dict]:
    """The snapshot's config.json as a dict, or None — the dtype source when AutoConfig failed."""
    import json as _json
    import os

    if not cache_path:
        return None
    try:
        with open(os.path.join(cache_path, "config.json")) as handle:
            loaded = _json.load(handle)
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "checkpoint_is_pre_quantized",
    "checkpoint_materialised_mb",
    "checkpoint_quantization_config",
    "checkpoint_weights_bytes",
    "checkpoint_weights_mb",
    "pre_quantized_max_memory_factor",
    "transformers_estimate_mb",
]
