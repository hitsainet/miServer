"""
Model loader for miServer.

Handles loading and unloading models from GPU memory with quantization support.
"""

import contextlib
import gc
import math
import os
import re
import threading
from pathlib import Path
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Iterable, Optional

import structlog
import torch

# Defined BEFORE the optional imports below, because their failure handler logs.
# Without this the warning raises NameError inside an except block — turning a
# degraded feature into a failed module import, which is the exact outcome the
# handler exists to prevent.
logger = structlog.get_logger()

# Module-level imports allow @patch("miserver.ml.model_loader.AutoTokenizer") etc.
# in tests. The actual load path also imports these inside the function body
# to preserve the informative ImportError message when transformers is absent.
try:
    from transformers import (  # noqa: F401  (re-exported for patching)
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
except ImportError:
    AutoConfig = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    BitsAndBytesConfig = None  # type: ignore[assignment]

# Module-level so tests can @patch("miserver.ml.model_loader.Llama"). Optional at
# import time on purpose: llama-cpp-python is an EXTRA, and a deployment that
# serves no GGUF must not fail to start because it is absent. The load path
# raises a clear error instead.
#: Why `import llama_cpp` failed, or None. A load refusal names the CAUSE from it (12.5a F6):
#: an installed CUDA wheel whose driver library is absent is not a missing install.
LLAMA_IMPORT_ERROR: Optional[BaseException] = None
try:
    import llama_cpp as llama_cpp_module  # noqa: F401  (for pooling constants)
    from llama_cpp import Llama  # noqa: F401  (re-exported for patching)
except Exception as _llama_import_error:  # noqa: BLE001
    # NOT `except ImportError`. llama-cpp-python raises RUNTIMEERROR when its
    # bundled shared library will not load — verified in the running pod:
    #
    #   RuntimeError: Failed to load shared library '.../libllama.so':
    #   libcudart.so.13: cannot open shared object file
    #
    # In this image it resolves only because `import torch` above happens first
    # and pulls torch's bundled CUDA runtime into the process. That ordering is
    # an accident, not a contract. With ImportError alone, any environment
    # where it does not hold — a CPU-only container, a reordered import, a
    # mismatched wheel — makes THIS MODULE fail to import, and model_loader is
    # imported at startup, so the entire backend dies rather than one feature
    # being unavailable.
    Llama = None  # type: ignore[assignment]
    llama_cpp_module = None  # type: ignore[assignment]
    LLAMA_IMPORT_ERROR = _llama_import_error
    logger.warning(
        "llama_cpp_unavailable",
        error=str(_llama_import_error),
        error_type=type(_llama_import_error).__name__,
        detail="GGUF models will refuse to load; everything else serves normally",
    )

# Whether the installed llama.cpp WHEEL was built with GPU offload at all.
# A SEPARATE try on purpose: folding it into the block above would make a
# missing symbol set `Llama = None` and disable GGUF serving entirely, when the
# only thing lost is the ability to say which device the weights landed on.
try:
    from llama_cpp import llama_supports_gpu_offload  # noqa: F401
except Exception as _offload_probe_error:  # noqa: BLE001 - optional symbol
    # WARNS, does not merely pass. Without the probe `_gguf_device()` falls
    # back to `torch.cuda.is_available()` alone, which reports "cuda" on a
    # CUDA box running a CPU-only wheel — precisely the wrong answer that
    # function exists to prevent. A silent fallback there would have
    # /api/models/status assert a placement that never happened with nothing
    # anywhere saying the measurement was unavailable.
    llama_supports_gpu_offload = None  # type: ignore[assignment]
    logger.warning(
        "llama_cpp_offload_probe_unavailable",
        error=str(_offload_probe_error),
        error_type=type(_offload_probe_error).__name__,
        detail=(
            "GGUF device reporting falls back to torch.cuda.is_available(), "
            "which cannot see whether the llama.cpp build supports offload"
        ),
    )

from miserver.core.config import parse_gguf_tensor_split
from miserver.core.errors import (
    GgufTensorSplitError,
    InsufficientMemoryError,
    ModelLoadError,
    SplitNotHonouredError,
    UnsupportedQuantizationError,
)
from miserver.ml.gguf_catalog import quant_label_from_path
from miserver.ml import gguf_decode_check
from miserver.ml.gguf_metadata import KV_BYTES_PER_ELEMENT, gguf_kv_geometry
from miserver.ml.task_heads import TASK_HEADS
from miserver.ml.memory_utils import MEMORY_OVERHEAD_FACTOR
from miserver.ml.native_dtype import resolve_for_config, rule_quantization
from miserver.ml.working_memory import (
    ALLOCATOR_OVERHEAD_FRACTION,
    WorkingMemory,
    bnb_quantized_bytes_by_module,
    bnb_staging_mb,
    size_working_memory,
)
from miserver.ml.gpu_placement import (
    ALL,
    BNB_MAX_MEMORY_FACTOR,
    MODE_CPU,
    MODE_SINGLE,
    OFF_GPU_LABELS,
    REASON_MOST_FREE,
    REASON_NO_GPU,
    REASON_NO_SINGLE_CARD,
    REASON_REQUESTED,
    REASON_REQUESTED_ALL,
    GpuInfo,
    GpuRequest,
    Placement,
    ShardRule,
    choose_gpu,
    cpu_placement,
    find_gpu,
    free_mb_by_index,
    gpu_indices_of,
    list_gpus,
    memory_used_by_device,
    model_device_labels,
    model_input_device,
    parse_gpu_request,
    plan_shard,
    refuse_cards_left_out_of_all,
    reported_free_mb_by_index,
    shard_refusal,
    transformers_shard_rule,
)


from miserver.ml.loaded_model import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    ENGINE_TRANSFORMERS,
    ENGINE_LLAMACPP,
    _TORCH_TOUCHED_INDICES,
    torch_touched_indices,
    LoadedModel,
    LoadedModelState,
)


from miserver.ml.checkpoint_inspect import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _attn_implementation_for,
    _served_attn_implementation,
    _is_offload_refusal,
    checkpoint_quantization_config,
    checkpoint_is_pre_quantized,
    pre_quantized_max_memory_factor,
    checkpoint_weights_bytes,
    checkpoint_weights_mb,
    _STAGE_CHECKPOINT,
    _STAGE_ENGINE,
    _transformers_version,
    _log_unverified,
    checkpoint_materialised_mb,
    transformers_estimate_mb,
)



def _bitsandbytes_config(quantization: str, compute_dtype: Optional[torch.dtype] = None) -> Any:
    """The BitsAndBytesConfig miServer loads a Q4 or Q8 checkpoint with; None otherwise.

    ONE definition for the load and the split preflight, which must compute the
    map with the quantizer the load will use.

    Q8 carries no `llm_int8_enable_fp32_cpu_offload`. That flag is what lets a
    bitsandbytes device map put modules on the CPU or disk; without it
    transformers refuses such a map before reading a weight
    (quantizer_bnb_8bit.validate_environment). A transformers model runs on GPUs
    only (operator decision 3, 2026-09-13), and the flag was set on every Q8 load
    while nothing needed it.
    """
    if quantization == "Q4":
        # ⚠ THE ROW'S RESOLVED DTYPE (`ml/native_dtype.py`), never a default. This hardcoded
        # bfloat16, which is right for a bfloat16 checkpoint and casts a float16 one away from
        # itself; the compute dtype must equal the load dtype, and only the resolver knows it.
        if not isinstance(compute_dtype, torch.dtype):
            raise ValueError("Q4 needs the row's resolved load dtype as its compute dtype")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    if quantization == "Q8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def _meta_model(config: Any, trust_remote_code: bool, dtype: Optional[torch.dtype] = None) -> Any:
    """The skeleton the load would build, on the meta device: no weights, no GPU.

    The same class choice as ModelLoadContext.load: the class the config names,
    then AutoModelForCausalLM, then AutoModel.
    """
    from transformers import AutoModel

    candidates: list[Any] = []
    try:
        candidates.append(_get_auto_model_class(config))
    except Exception:  # noqa: BLE001 - fall through to the generic classes
        pass
    for generic in (AutoModelForCausalLM, AutoModel):
        if generic not in candidates:
            candidates.append(generic)
    last_error: Optional[BaseException] = None
    for model_class in candidates:
        try:
            with torch.device("meta"):
                # The dtype the LOAD will use (`ml/native_dtype.py`), so the plan sizes what loads.
                return model_class.from_config(
                    config, dtype=dtype if dtype is not None else resolve_for_config("FP16", config).torch_dtype,
                    trust_remote_code=trust_remote_code,
                )
        except Exception as e:  # noqa: BLE001
            last_error = e
    raise last_error if last_error is not None else ModelLoadError("no model class built")


def preflight_split(
    model_name: str,
    cache_path: Optional[str],
    quantization: str,
    placement: Placement,
    trust_remote_code: bool = False,
) -> Optional[dict[str, int]]:
    """Refuse a split transformers would map partly off its GPUs, before any weight is read.

    The plan is sized in MB from an estimate. transformers then maps MODULES (its
    copy of accelerate's infer_auto_device_map): it holds back room for the
    largest layer on the lowest-index card and strands the tail of every card
    but the last. The estimate's 20% overhead usually absorbs that, and nothing
    guarantees it. Swept against that inference over meta-device models (review
    round 2, 2026-09-14: 6 shapes x FP16/Q8/Q4 x 19 depths x 7 card sets, 2,394
    plans per request type): an estimate 5% over the weights put a module on
    disk under 4 accepted Auto splits and 9 "all" splits, and the production
    estimate under one Q4 "all" split near capacity. plan_shard's "all" fix
    removed that one and 7 of the 9; the rest is what a plan in MB cannot see
    (with the exact weights as the estimate, 25 Auto and 16 "all"). Both surfaced only inside
    the load — an FP16 map to disk after every weight had loaded, a bitsandbytes
    one after the resident model was unloaded.

    So the map itself is computed here, the way from_pretrained computes it: the
    checkpoint's config on the meta device, the quantizer the load would use, and
    exactly the `device_map` and `max_memory` the placement passes, through
    transformers' own `_get_device_map`. Well under a second, with no weight read
    and no per-card memory query; a quantizer's own environment check may read
    the current card's compute capability, as the load's does.

    Returns:
        MB per device of the map ("cuda:N"), or None when it cannot be computed
        here: not a split, no readable config, a class that will not build on
        meta, a quantizer whose package is missing. None never refuses — the
        load checks where the model landed, off the GPU or (for "all") on
        fewer cards. Why it is None is logged: a warning for the checkpoint, an
        ERROR when transformers' own machinery failed (_log_unverified).

    Raises:
        InsufficientMemoryError: part of the model would map to the CPU or disk.
    """
    if not placement.is_shard or not placement.gpu_indices or not cache_path or AutoConfig is None:
        return None
    stage = _STAGE_ENGINE  # the imports are transformers' private API
    try:
        from transformers.integrations.accelerate import _get_device_map, compute_module_sizes
        from transformers.quantizers.auto import get_hf_quantizer

        stage = _STAGE_CHECKPOINT
        config = AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
        # Planned at the dtype the load resolves to (`ml/native_dtype.py`): a split mapped at one
        # dtype and loaded at another is how a model spills.
        pre_quantized = checkpoint_is_pre_quantized(cache_path)
        planned_dtype = resolve_for_config(
            rule_quantization(quantization, pre_quantized), config
        ).torch_dtype
        quantization_config = (
            None if pre_quantized else _bitsandbytes_config(quantization, planned_dtype)
        )
        device_map = placement.transformers_device_map()
        hf_quantizer, config, device_map = get_hf_quantizer(
            config, quantization_config, device_map, True, {}
        )
        model = _meta_model(config, trust_remote_code, planned_dtype)
        # Config, class and quantizer all built: from here a failure is transformers'.
        stage = _STAGE_ENGINE
        if hf_quantizer is not None:
            hf_quantizer.preprocess_model(
                model=model,
                dtype=planned_dtype,
                device_map=device_map,
                checkpoint_files=None,
                use_kernels=False,
            )
        max_memory = placement.transformers_max_memory()
        mapped = _get_device_map(
            model, device_map, dict(max_memory) if max_memory else None, hf_quantizer
        )
        sizes, _ = compute_module_sizes(model, hf_quantizer, only_modules=False)
    except ValueError as e:
        if _is_offload_refusal(e):
            raise _off_gpu_refusal(
                model_name, placement, ["cpu or disk"], [], engine_message=str(e),
                before_loading=True,
            ) from e
        _log_unverified(
            stage,
            e,
            unverifiable_event="split_preflight_skipped",
            engine_event="split_preflight_engine_failed",
            model_name=model_name,
        )
        return None
    except Exception as e:  # noqa: BLE001 - unverifiable here; the load checks again
        _log_unverified(
            stage,
            e,
            unverifiable_event="split_preflight_skipped",
            engine_event="split_preflight_engine_failed",
            model_name=model_name,
        )
        return None

    mapped_mb = _mb_by_device(mapped, sizes)
    allowed = set(placement.device_labels)
    off_gpu = sorted(label for label in mapped_mb if label not in allowed)
    if off_gpu:
        raise _off_gpu_refusal(
            model_name, placement, off_gpu, sorted(mapped_mb),
            mapped_mb_by_device=mapped_mb, before_loading=True,
        )
    if placement.reason == REASON_REQUESTED_ALL:
        # "all" promises every card and is honoured or refused, never swapped.
        # The plan divides MB; transformers places whole layers in index order,
        # holding room for the largest on the lowest-index card, so a card's
        # share can hold none of them, or the first card all of them. Loaded, it
        # would have recorded "all" and run on fewer cards. Review round 3,
        # 2026-09-14. An Auto split that lands on fewer cards is fine: it only
        # ever promised to fit.
        unused = [label for label in placement.device_labels if label not in mapped_mb]
        if unused:
            raise _split_not_honoured(model_name, placement, unused, mapped_mb)
    logger.info("split_preflight_mapped", model_name=model_name, mapped_mb_by_device=mapped_mb)
    return mapped_mb


def _split_not_honoured(
    model_name: str,
    placement: Placement,
    unused: list[str],
    mapped_mb: Optional[dict[str, int]] = None,
    landed_on: Optional[list[str]] = None,
) -> SplitNotHonouredError:
    """The refusal for an "all" that leaves a card with none of the model.

    With `mapped_mb`, found by the preflight from the map before any weight was
    read; with `landed_on` instead, found where the loaded model actually is,
    because the preflight could not compute the map ahead (review round 4).
    """
    max_memory = placement.transformers_max_memory() or {}
    details: dict[str, Any] = {
        "requested": placement.requested,
        "unused_devices": unused,
        "max_memory": {f"cuda:{index}": value for index, value in sorted(max_memory.items())},
        "placement": placement.to_dict(),
        "before_loading": mapped_mb is not None,
    }
    why = (
        "A split places whole layers in index order and keeps room for the largest one free "
        "on the lowest-index card, so with this much free memory at least one card takes "
        "nothing."
    )
    if mapped_mb is not None:
        layout = ", ".join(f"{label} {mb} MB" for label, mb in sorted(mapped_mb.items()))
        details["mapped_mb_by_device"] = dict(sorted(mapped_mb.items()))
        message = (
            f"{model_name} cannot be split across every GPU as requested: transformers would "
            f"put none of it on {', '.join(unused)} ({layout}). {why} Nothing was unloaded. "
            "Choose Auto or a named card."
        )
    else:
        details["landed_on_devices"] = sorted(landed_on or [])
        message = (
            f"{model_name} was loaded to split across every GPU as requested, and transformers "
            f"put none of it on {', '.join(unused)} (it landed on "
            f"{', '.join(sorted(landed_on or [])) or 'no GPU'}). {why} The layout could not be "
            "worked out before loading, so the model served before this one was already "
            "unloaded; this load has been released. Choose Auto or a named card."
        )
    return SplitNotHonouredError(message, details=details)


def _off_gpu_refusal(
    model_name: str,
    placement: Placement,
    off_gpu: list[str],
    device_labels: list[str],
    engine_message: Optional[str] = None,
    mapped_mb_by_device: Optional[dict[str, int]] = None,
    before_loading: bool = False,
) -> InsufficientMemoryError:
    """The refusal for a transformers load that would run partly off the GPU.

    `before_loading` says the split preflight found it from the checkpoint's
    config, with no weight read and (at the pre-check) the served model still
    loaded; `mapped_mb_by_device` is the map it computed.
    """
    details: dict[str, Any] = {
        "required_mb": placement.required_mb,
        "available_mb": placement.budget_mb,
        "off_gpu": off_gpu,
        "devices": device_labels,
        "placement": placement.to_dict(),
        "before_loading": before_loading,
    }
    if mapped_mb_by_device is not None:
        details["mapped_mb_by_device"] = dict(sorted(mapped_mb_by_device.items()))
    if engine_message:
        details["engine_message"] = engine_message[:500]
    return InsufficientMemoryError(
        f"{model_name} does not fit on the GPU memory it was given "
        f"({', '.join(placement.device_labels) or 'no card'}): part of it would run from "
        f"{', '.join(off_gpu)}. A transformers model is never offloaded to the CPU or "
        "disk. Free memory on the cards, choose a smaller quantization, or serve it as GGUF.",
        details=details,
    )


from miserver.ml.transformers_loader import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _TASK_HEAD_AUTO_CLASSES,
    model_can_generate,
    _get_auto_model_class,
    ASYNC_LOAD_ENV,
    configured_expandable_segments,
    _set_allocator_settings,
    attachable_allocation,
    ModelLoadContext,
)


#: KV-cache precision names -> ggml type constants, resolved defensively: the
#: module may be absent (llama_cpp is an extra) and the constant names have
#: moved between versions. Values are the stable ggml enum numbers.
_KV_CACHE_TYPES: dict[str, int] = {
    "f16": getattr(llama_cpp_module, "GGML_TYPE_F16", 1) if llama_cpp_module else 1,
    "q8_0": getattr(llama_cpp_module, "GGML_TYPE_Q8_0", 8) if llama_cpp_module else 8,
    "q4_0": getattr(llama_cpp_module, "GGML_TYPE_Q4_0", 2) if llama_cpp_module else 2,
}


#: llama.cpp's MEAN pooling constant, resolved defensively: the module may be
#: absent (it is an extra), and the constant's name has moved between versions.
#: 1 is LLAMA_POOLING_TYPE_MEAN.
_POOLING_MEAN = getattr(llama_cpp_module, "LLAMA_POOLING_TYPE_MEAN", 1) if llama_cpp_module else 1


#: llama.cpp split modes, resolved defensively like the pooling constant: the
#: module is an extra. 0 = LLAMA_SPLIT_MODE_NONE (one GPU, `main_gpu`),
#: 1 = LLAMA_SPLIT_MODE_LAYER (layers and KV spread across GPUs).
_SPLIT_MODE_NONE = (
    getattr(llama_cpp_module, "LLAMA_SPLIT_MODE_NONE", 0) if llama_cpp_module else 0
)
_SPLIT_MODE_LAYER = (
    getattr(llama_cpp_module, "LLAMA_SPLIT_MODE_LAYER", 1) if llama_cpp_module else 1
)


# =============================================================================
# Per-card fit of a transformers load (Decision 7, 2026-09-14)
# =============================================================================


# A29: the GGUF and transformers-fit sections live in their own modules. Each reads this module's
# globals at call time (`_ml.<name>`), so a patch on `model_loader.<name>` still reaches it.
from miserver.ml.gguf_loader import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    GGUF_GPU_LAYERS,
    GGUF_MIN_CONTEXT,
    _is_context_related,
    _kv_cache_kwargs,
    declared_context,
    _KV_BYTES_PER_ELEMENT,
    _GGUF_RUNTIME_OVERHEAD_MB,
    _GGUF_BASE_OVERHEAD_MB,
    _VRAM_PLANNING_FRACTION,
    gguf_kv_bytes_per_token,
    predicted_max_context,
    GGUF_CONTEXT_FROM_FILE,
    _gguf_device,
    _gguf_shard_rule,
    plan_gguf_placement,
    _gguf_tensor_split,
    llama_unavailable_message,
    CONTEXT_CEILING_MAX,
    load_gguf_model,
)
from miserver.ml.transformers_fit import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    TRANSFORMERS_KV_BYTES,
    kv_bytes_for,
    refuse_unsupported_quantization,
    split_max_memory_factor,
    KvCacheSpec,
    kv_cache_spec,
    admitted_context,
    CardFit,
    SplitLayout,
    _mb_by_device,
    TransformersFit,
    transformers_fit,
    per_card_fit_refusal,
    FIT_REBALANCE_MAX_PASSES,
    kv_aware_shard_rule,
    _check_split_fit,
    decide_transformers_fit,
    decide_transformers_placement,
    plan_transformers_load,
)


class ModelLoader:
    """
    High-level model loading operations.

    Manages the lifecycle of loading and unloading models,
    including memory verification and cleanup.
    """

    def __init__(self) -> None:
        self.state = LoadedModelState()

    @property
    def is_loaded(self) -> bool:
        """Check if a model is currently loaded."""
        return self.state.is_loaded

    @property
    def loaded_model_id(self) -> Optional[int]:
        """Get the ID of the currently loaded model."""
        return self.state.loaded_model_id

    @property
    def is_unloading(self) -> bool:
        """Whether the loaded model is being unloaded (LoadedModelState.is_unloading)."""
        return self.state.is_unloading

    def begin_unload(self) -> None:
        """Refuse new work on the loaded model from now on; call before anything moves."""
        self.state.begin_unload()

    def cancel_unload(self) -> None:
        """Serve the loaded model again after an unload that did not happen."""
        self.state.cancel_unload()

    @property
    def current_model(self) -> Optional[LoadedModel]:
        """Get the currently loaded model."""
        return self.state.current

    @property
    def model_name(self) -> Optional[str]:
        """Human-readable name of the loaded model, or None.

        The /health route reads this to report which model is serving. It was
        never defined, so the read raised AttributeError inside the health
        check's try/except and the route reported
        `model_loader: unhealthy — "Component check failed"` with a null
        model_name for EVERY successfully loaded model. The load itself was
        fine; only the reporting was broken, which is the worst shape for a
        health signal — it cried wolf on a healthy runtime.
        """
        current = self.state.current
        return current.model_name if current is not None else None

    def load(
        self,
        model_id: int,
        model_name: str,
        cache_path: str,
        quantization: str,
        estimated_memory_mb: int,
        trust_remote_code: bool = False,
        torch_compile: bool = False,
        # See ModelLoadContext.load: "reduce-overhead" enables CUDA Graphs and
        # broke this generate path in production (2026-07-27).
        torch_compile_mode: str = "default",
        is_pre_quantized: bool = False,
        gguf_file: Optional[str] = None,
        gpu: GpuRequest = None,
        attachable: bool = False,
        context_ceiling: Optional[int] = None,
        ceiling_source: str = "server",
    ) -> LoadedModel:
        """
        Load a model into GPU memory.

        Verifies memory availability before loading.
        If another model is loaded, it should be unloaded first.

        Args:
            model_id: Database ID of the model
            model_name: Human-readable model name (e.g., "gemma-2-2b")
            cache_path: Path to the cached model files
            quantization: Quantization type ("FP16", "Q8", "Q4")
            estimated_memory_mb: Estimated memory requirement in MB
            trust_remote_code: Whether to trust remote code
            torch_compile: Whether to apply torch.compile to model.forward
            torch_compile_mode: Compilation mode ("default", "reduce-overhead", "max-autotune")
            is_pre_quantized: Whether the model is already pre-quantized (GPTQ/AWQ/etc.)
            gguf_file: Repo-relative filename of a GGUF quantization. When set,
                the model is served by llama.cpp instead of transformers, and it
                CANNOT carry SAE attachment, steering or sensing.
            gpu: None or "auto" (the most-free card that fits), a CUDA index,
                or a GPU UUID. A named card that does not fit is refused.
            attachable: an ATTACHABLE load (Feature 31, addendum D-03): the
                parameters are allocated with expandable segments off, in a
                `torch.cuda.MemPool` per card, so a trainer can attach to them
                over CUDA IPC. Off by default, so every existing load keeps
                expandable segments. A GGUF model ignores it (never attachable).
            context_ceiling: GGUF only: the most context to load with (0 = max); None for
                GGUF_CONTEXT_LENGTH. `ceiling_source` names where it came from.

        Returns:
            LoadedModel instance

        Raises:
            InsufficientMemoryError: If not enough GPU memory
            ModelLoadError: If loading fails
        """
        # A GGUF model takes a different runtime entirely. Branch BEFORE the
        # CUDA and memory checks below: those reason about torch allocations and
        # bitsandbytes quantization levels, neither of which describes a
        # llama.cpp context.
        if gguf_file:
            loaded = load_gguf_model(
                model_id=model_id,
                model_name=model_name,
                cache_path=cache_path,
                gguf_file=gguf_file,
                gpu=gpu,
                context_ceiling=context_ceiling,
                ceiling_source=ceiling_source,
            )
            self.state.set(loaded)
            return loaded

        # Check if CUDA is available
        try:
            if not torch.cuda.is_available():
                # Quantized models absolutely require CUDA
                if quantization.upper() in ("Q4", "Q8", "Q2"):
                    raise ModelLoadError(
                        f"CUDA is not available. GPU required for {quantization} quantization.",
                    )
                raise ModelLoadError(
                    "CUDA is not available. GPU required for model loading.",
                )
        except ImportError:
            raise ModelLoadError(
                "PyTorch is not installed. Install with CUDA support.",
            )

        # Decide the card, then check memory against THAT decision — the same
        # decision the pre-unload check made, now against live memory. This one
        # is authoritative: free memory can change between the two. Reading
        # GPU 0 alone refused a model needing more than 12 GB while the 3090
        # had 24 GB free.
        placement = plan_transformers_load(
            estimated_memory_mb,
            quantization,
            requested=gpu,
            gpus=list_gpus(),
            # The checkpoint's own answers, the ones ModelLoadContext.load acts
            # on. The pre-unload check reads the same file the same way.
            cache_path=cache_path,
            is_pre_quantized=is_pre_quantized,
            trust_remote_code=trust_remote_code,
        )
        logger.info(
            "model_placement",
            model_id=model_id,
            mode=placement.mode,
            reason=placement.reason,
            devices=placement.device_labels,
            required_mb=placement.required_mb,
            capacity_mb=placement.capacity_mb,
        )
        # A split's real device map, before a weight is read: an FP16 map to
        # disk was otherwise found only after every weight had loaded. Review
        # round 2, 2026-09-14.
        preflight_split(model_name, cache_path, quantization, placement, trust_remote_code)

        # Load with context manager for cleanup on failure
        with ModelLoadContext(model_id, model_name) as ctx:
            loaded = ctx.load(
                cache_path=cache_path,
                quantization=quantization,
                trust_remote_code=trust_remote_code,
                placement=placement,
                torch_compile=torch_compile,
                torch_compile_mode=torch_compile_mode,
                attachable=attachable,
            )
            self.state.set(loaded)
            return loaded

    def unload(self) -> bool:
        """
        Unload current model and free GPU memory.

        Returns:
            True if a model was unloaded, False if no model was loaded.
        """
        if not self.state.is_loaded:
            return False

        model_id = self.state.loaded_model_id
        logger.info("unloading_model", model_id=model_id)

        # ⚠ THE READ HOOKS GO WITH THE MODEL, OR NO READER SCORES AGAIN (2026-10-04; 047 FR-047.10).
        # They are forward hooks on THIS model's decoder layers, and `LayerReaders` keys its handles
        # by layer number alone. Left in place, a reload kept the stale handles, so arming any probe
        # or watchlist on the same layer of the NEW model installed nothing — while status reported
        # the hook installed and every request recorded `no_scored_tokens`, silently. Every unload
        # path ends here (explicit, forced after a timeout, replaced by another load, shutdown), so
        # this is the one place it cannot be bypassed. BOTH registries are emptied and then EVERY
        # handle of every kind is removed (M17: clearing probe subscribers only leaves a watchlist's
        # hook on the old model). `ModelService.unload_model` records the rows.
        from miserver.services.jlens_watch_runtime import JLensWatchState
        from miserver.services.layer_readers import LayerReaders
        from miserver.services.probe_runtime import ProbeRuntimeState

        disarmed = ProbeRuntimeState().disarm_all("model_unloaded")
        if disarmed:
            logger.info("probes_disarmed_by_unload", model_id=model_id, probes=disarmed)
        watch_disarmed = JLensWatchState().disarm_all("model_unloaded")
        if watch_disarmed:
            logger.info("jlens_watchlists_disarmed_by_unload", model_id=model_id,
                        watchlists=watch_disarmed)
        LayerReaders().clear("model_unloaded")

        self.state.clear()

        logger.info("model_unloaded", model_id=model_id)
        return True

    def get_memory_usage(self) -> int:
        """
        Get current GPU memory usage by the loaded model.

        Returns:
            Memory usage in MB, or 0 if no model is loaded.
        """
        if self.state.current:
            return self.state.current.memory_used_mb
        return 0


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ASYNC_LOAD_ENV",
    "CONTEXT_CEILING_MAX",
    "CardFit",
    "ENGINE_LLAMACPP",
    "ENGINE_TRANSFORMERS",
    "FIT_REBALANCE_MAX_PASSES",
    "GGUF_CONTEXT_FROM_FILE",
    "GGUF_GPU_LAYERS",
    "GGUF_MIN_CONTEXT",
    "KvCacheSpec",
    "LLAMA_IMPORT_ERROR",
    "LoadedModel",
    "LoadedModelState",
    "ModelLoadContext",
    "ModelLoader",
    "SplitLayout",
    "TRANSFORMERS_KV_BYTES",
    "TransformersFit",
    "admitted_context",
    "attachable_allocation",
    "checkpoint_is_pre_quantized",
    "checkpoint_materialised_mb",
    "checkpoint_quantization_config",
    "checkpoint_weights_bytes",
    "checkpoint_weights_mb",
    "configured_expandable_segments",
    "decide_transformers_fit",
    "decide_transformers_placement",
    "declared_context",
    "gguf_kv_bytes_per_token",
    "kv_aware_shard_rule",
    "kv_bytes_for",
    "kv_cache_spec",
    "llama_unavailable_message",
    "load_gguf_model",
    "logger",
    "model_can_generate",
    "per_card_fit_refusal",
    "plan_gguf_placement",
    "plan_transformers_load",
    "pre_quantized_max_memory_factor",
    "predicted_max_context",
    "preflight_split",
    "refuse_unsupported_quantization",
    "split_max_memory_factor",
    "torch_touched_indices",
    "transformers_estimate_mb",
    "transformers_fit",
]
