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


#: The transformers engine: a torch nn.Module tree, hookable, differentiable.
ENGINE_TRANSFORMERS = "transformers"
#: llama.cpp via llama-cpp-python: a ctypes handle onto a C++ graph. NO module
#: tree, so no forward hooks — every interpretability feature is structurally
#: impossible on it, not merely unimplemented.
ENGINE_LLAMACPP = "llamacpp"


#: Torch indices of every card a TRANSFORMERS model has been placed on in this process
#: (Feature 29, FR-29.8.4). Never shrinks: a CUDA context outlives the model that created it,
#: so a card stays "touched" after the unload. `/api/health/gpus` reads torch's allocator only
#: on these cards, so the read never creates a context on a card miServer had not used.
_TORCH_TOUCHED_INDICES: set[int] = set()


def torch_touched_indices() -> frozenset[int]:
    """The cards torch has worked on in this process (see `_TORCH_TOUCHED_INDICES`)."""
    return frozenset(_TORCH_TOUCHED_INDICES)


@dataclass
class LoadedModel:
    """Represents a model loaded in GPU memory."""

    model_id: int
    model_name: str  # Human-readable model name (e.g., "gemma-2-2b")
    model: Any  # AutoModelForCausalLM, or llama_cpp.Llama
    tokenizer: Any  # AutoTokenizer, or None for llama.cpp (it tokenizes itself)
    loaded_at: datetime
    memory_used_mb: int = 0
    num_parameters: int = 0
    device: str = "unknown"
    dtype: str = "unknown"
    attn_implementation: str = "unknown"
    quantization_method: str = "unknown"  # "bitsandbytes", "gptq", "awq", "none"
    #: The context window this model was ACTUALLY loaded with.
    #:
    #: Recorded because it is not always the one that was asked for: a context
    #: that does not fit is retried smaller, and serving a 2048 window while the
    #: configuration says 8192 would truncate long prompts for reasons nothing
    #: on the system explains. 0 means "the model's full declared context".
    context_length: int = 0
    #: Whether THIS instance can serve /v1/embeddings.
    #:
    #: Not a config switch — a fact about the load. llama.cpp takes
    #: `embedding`/`pooling_type` at CONSTRUCTION only, and some architectures
    #: refuse MEAN pooling outright, so the model is loaded without it rather
    #: than not at all. A caller must be told which it got; discovering it from
    #: a confusing runtime failure is how the capability looks broken instead of
    #: absent.
    supports_embeddings: bool = False
    #: The KV-cache type a llama.cpp context was ACTUALLY created with ("q8_0", "f16", ...);
    #: "" for a transformers load, whose cache is at the load dtype. Not GGUF_KV_CACHE_TYPE: a
    #: build or architecture that refuses the configured type is served f16.
    kv_cache_type: str = ""
    #: Why this GGUF load got the cache type, embeddings and window it got: the ceiling and where
    #: it came from, the declared length, the prediction, every construction tried and any
    #: isolation probe (`load_gguf_model`). Empty for a transformers load.
    load_decisions: dict[str, Any] = field(default_factory=dict)
    #: WHICH runtime holds this model. Defaults to transformers so every
    #: existing construction site keeps its meaning. Consumers branch on this
    #: rather than sniffing the object, because a duck-typed check would quietly
    #: pick the wrong path the day llama.cpp grows a `.config`.
    engine: str = ENGINE_TRANSFORMERS
    #: The CUDA indices this model actually holds memory on. Cleanup, KV-cache
    #: sizing and the placement report all read this rather than assuming GPU 0.
    #: Empty for a model with nothing on a card.
    gpu_indices: list[int] = field(default_factory=list)
    #: Memory the load consumed on each card ("cuda:N" -> MB), measured as the
    #: drop in free memory across the load.
    memory_by_device_mb: dict[str, int] = field(default_factory=dict)
    #: How the placement was decided (mode, reason, requested card, devices).
    placement: Optional[dict[str, Any]] = None
    #: What the resident parameter set IS when it did not come from this row as stored
    #: (Features 31-33): a `resident_identity.ResidentIdentity` set by a weights load or save.
    #: None = a plain row load, served under `model_name`. Written only through
    #: `resident_identity.set_identity` (a compare-and-set under `LoadedModelState._lock`).
    weights_identity: Optional[Any] = None
    #: Whether the parameters were allocated by an ATTACHABLE load (Feature 31, addendum D-03):
    #: expandable segments off, in a pool of their own, so CUDA IPC can share them. False for
    #: every other load, which `weight_handles.check_attachable` refuses with reason `allocator`.
    attachable_allocation: bool = False
    #: The `torch.cuda.MemPool` per card holding those parameters. Kept with the model so the
    #: pool lives exactly as long as the tensors in it; dropped with the model on unload.
    attachable_mem_pools: list[Any] = field(default_factory=list, repr=False)

    @property
    def supports_hooks(self) -> bool:
        """Whether SAE attachment, steering and sensing are possible at all.

        Not a policy switch — a statement of fact about the runtime. llama.cpp
        exposes no `nn.Module`, so `register_forward_hook` has nothing to attach
        to and no per-layer residual tensor is reachable from Python.
        """
        return self.engine == ENGINE_TRANSFORMERS


def _release_cuda_memory(gpu_indices: list[int]) -> None:
    """Synchronize, collect and release cached memory on the cards a model used.

    This read and synchronized GPU 0 only. With a model on the 3090 (index 1)
    that waited on the wrong card's stream before `empty_cache`, and logged the
    3080 Ti's memory as what the unload freed. An empty list means no card was
    used, and no card is touched.

    `empty_cache` and `ipc_collect` act on every device's allocator already;
    `synchronize`, `reset_peak_memory_stats` and `mem_get_info` act on one
    device, so they take the index.
    """
    indices = sorted(set(gpu_indices))
    if not indices:
        # Nothing torch placed on any card. Touching a card here would create a
        # CUDA context on it just to clean up nothing, and that context's
        # memory is what other tenants of the node place against.
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        return
    before: dict[int, tuple[int, int]] = {}
    for index in indices:
        before[index] = torch.cuda.mem_get_info(index)

    for index in indices:
        # Ensure all async CUDA operations on this card are complete.
        torch.cuda.synchronize(index)

    # GC first: Python must release bitsandbytes objects (which hold raw CUDA
    # allocations via cudaMalloc) before empty_cache can reclaim them.
    # Multiple passes handle circular references.
    gc.collect()
    gc.collect()

    # Now release PyTorch's cached memory blocks (every device's allocator).
    torch.cuda.empty_cache()

    # Release any IPC handles
    torch.cuda.ipc_collect()

    # Final GC pass for anything freed by empty_cache
    gc.collect()

    for index in indices:
        # reset_peak_memory_stats is safe and clears internal bookkeeping.
        torch.cuda.reset_peak_memory_stats(index)

    for index in indices:
        free_before, total = before[index]
        free_after, _ = torch.cuda.mem_get_info(index)
        used_before = (total - free_before) / (1024 * 1024)
        used_after = (total - free_after) / (1024 * 1024)
        # Allocated vs reserved is what tells a live reference (allocated stays high) from memory
        # the allocator could not hand back (reserved stays high). This line once reported
        # "freed 10 MB" for a 17 GB model and could not say which.
        logger.info(
            "gpu_memory_cleanup",
            device=f"cuda:{index}",
            used_before_mb=int(used_before),
            used_after_mb=int(used_after),
            freed_mb=int(used_before - used_after),
            torch_allocated_mb=int(torch.cuda.memory_allocated(index) / (1024 * 1024)),
            torch_reserved_mb=int(torch.cuda.memory_reserved(index) / (1024 * 1024)),
        )


class LoadedModelState:
    """
    Singleton managing the currently loaded model.

    Thread-safe for access from executor threads.
    Only one model can be loaded at a time to manage GPU memory.
    """

    _instance: Optional["LoadedModelState"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "LoadedModelState":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._loaded: Optional[LoadedModel] = None
                    cls._instance._unloading = False
        return cls._instance

    @property
    def current(self) -> Optional[LoadedModel]:
        """Get the currently loaded model."""
        return self._loaded

    @property
    def is_loaded(self) -> bool:
        """Check if a model is currently loaded."""
        return self._loaded is not None

    @property
    def is_unloading(self) -> bool:
        """Whether the loaded model is being unloaded: no request may start on it.

        Set by `begin_unload` BEFORE anything is moved. `clear()` moves the weights
        to the CPU while `current` still names the model, so a request that asked
        only "is it loaded?" ran on a half-moved model and failed with a device
        mismatch (hardware acceptance, 2026-09-14, item 11).
        """
        return self._loaded is not None and bool(getattr(self, "_unloading", False))

    @property
    def loaded_model_id(self) -> Optional[int]:
        """Get the ID of the currently loaded model."""
        return self._loaded.model_id if self._loaded else None

    def begin_unload(self) -> None:
        """Mark the loaded model as being unloaded, before any of it moves."""
        with self._lock:
            self._unloading = self._loaded is not None

    def cancel_unload(self) -> None:
        """Take the mark back: an unload that did not happen leaves the model serving."""
        with self._lock:
            self._unloading = False

    def set(self, model: LoadedModel) -> None:
        """Set the currently loaded model.

        A CHOKEPOINT for the resident parameter set (Features 31-33): the base epoch advances
        and the base-replaced callbacks run BEFORE the slot changes, with no lock held, so a
        raising callback aborts the set with the old state intact.
        """
        from miserver.services.resident_identity import (
            begin_chokepoint_replacement,
            log_identity_change,
        )

        begin_chokepoint_replacement("model_load", model.model_id)
        with self._lock:
            previous = self._loaded
            self._loaded = model
            self._unloading = False
            # llama.cpp's memory is not torch's, and a torch read on its cards would only
            # create a context there; record transformers placements alone (FR-29.8.4).
            if model.engine == ENGINE_TRANSFORMERS:
                _TORCH_TOUCHED_INDICES.update(model.gpu_indices)
        log_identity_change(previous, model, "model_load")

    def clear(self) -> None:
        """Clear the currently loaded model and free GPU memory.

        A CHOKEPOINT for the resident parameter set (Features 31-33): with a model resident,
        the base epoch advances and the base-replaced callbacks run BEFORE any weight is moved
        or freed, with no lock held. A raising callback aborts the unload with the model
        intact (callers' error paths are unchanged: an unload that raises leaves it resident).
        This runs in the unload worker's executor thread; callbacks must be thread-safe.
        """
        from miserver.services.resident_identity import (
            begin_chokepoint_replacement,
            log_identity_change,
        )

        resident = self._loaded
        if resident is not None:
            begin_chokepoint_replacement("model_unload", resident.model_id)
        with self._lock:
            # Read before the slot is emptied: cleanup must act on the cards
            # this model used, and the record of which those were goes with it.
            # llama.cpp's memory is not torch's: torch calls on its cards would
            # only create a torch context there, so a GGUF model records none.
            gpu_indices = (
                list(self._loaded.gpu_indices)
                if self._loaded and self._loaded.engine == ENGINE_TRANSFORMERS
                else []
            )
            if self._loaded:
                try:
                    # Move model to CPU first to release GPU tensors before deleting.
                    # bitsandbytes models don't support .to("cpu"), so we skip on error.
                    if self._loaded.model is not None:
                        # llama.cpp holds its weights in a C++ context that
                        # Python's garbage collector cannot reach. It must be
                        # CLOSED explicitly, and nothing below would do it:
                        # `.to("cpu")` does not exist on a Llama (the except
                        # swallows it), `del` drops only the handle, and
                        # torch.cuda.empty_cache() knows nothing about an
                        # allocation torch never made. On a single shared 24 GB
                        # card a load/unload cycle that silently retains VRAM is
                        # the failure that takes the node down.
                        close = getattr(self._loaded.model, "close", None)
                        if callable(close):
                            try:
                                close()
                            except Exception as e:  # noqa: BLE001
                                logger.warning("engine_close_failed", error=str(e))
                        try:
                            self._loaded.model.to("cpu")
                        except Exception:
                            pass
                        del self._loaded.model
                    if self._loaded.tokenizer is not None:
                        del self._loaded.tokenizer
                except Exception as e:
                    logger.warning("error_clearing_model", error=str(e))
                finally:
                    self._loaded = None

            try:
                if torch.cuda.is_available():
                    _release_cuda_memory(gpu_indices)
            except ImportError:
                gc.collect()
        if resident is not None:
            log_identity_change(resident, None, "model_unload")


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
    logger.info(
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
        logger.warning(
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
        logger.warning(
            "pre_quantized_max_memory_factor_unknown", quant_method=method, error=str(e)[:200]
        )
        return BNB_MAX_MEMORY_FACTOR


def checkpoint_weights_mb(cache_path: Optional[str]) -> int:
    """The weights a checkpoint stores, in MB; 0 when none are found.

    From the safetensors (or .bin) index's `total_size` when there is one, else
    the size of the `model*.safetensors` files, else `pytorch_model*.bin`. Named
    patterns, not every weight file: some repos ship a second copy of the same
    tensors (`consolidated.safetensors`).
    """
    if not cache_path:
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
        logger.error(
            engine_event,
            transformers_version=_transformers_version(),
            error_type=type(error).__name__,
            error=str(error)[:300],
            **fields,
        )
    else:
        logger.warning(unverifiable_event, error=str(error)[:300], **fields)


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
    if not cache_path or AutoConfig is None:
        return 0
    stage = _STAGE_ENGINE  # the imports are transformers' private API
    try:
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.quantizers.auto import get_hf_quantizer

        stage = _STAGE_CHECKPOINT
        config = AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
        hf_quantizer, config, device_map = get_hf_quantizer(config, None, "sequential", True, {})
        if hf_quantizer is None:
            return 0
        materialised_dtype = resolve_for_config("FP16", config).torch_dtype
        model = _meta_model(config, trust_remote_code, materialised_dtype)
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


def _registry_class_for_seq2seq_named(config: Any) -> Any:
    """The class the load would SETTLE on for a seq2seq-named architecture, or None to keep Seq2Seq.

    `AutoModelForSeq2SeqLM.from_pretrained` accepts a config only when its type is in
    transformers' seq-to-seq mapping (or remote code maps the Auto class); anything else raises
    "Unrecognized configuration class", and `ModelLoadContext.load` then tried
    AutoModelForCausalLM, then AutoModel. This answers that chain from the same registries
    without the failed attempts, so the class a model ends up with is unchanged:

      * in the seq-to-seq mapping (T5, mT5, BART, Pegasus, ...)  -> None (Seq2Seq loads)
      * else in the causal-LM mapping (Gemma 3/4, Mllama, ...)  -> AutoModelForCausalLM
      * else (LLaVA, PaliGemma, Qwen2-VL, SmolVLM, ...)         -> AutoModel

    `config.is_encoder_decoder` alone is not the test: BART is encoder-decoder AND in the
    causal mapping, and what decides acceptance is the mapping. A model_type transformers does
    not know (custom code), or remote code that maps either Auto class, keeps the old choice —
    the registry cannot speak for it.
    """
    from transformers import AutoModel, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES,
    )

    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str) or model_type not in CONFIG_MAPPING_NAMES:
        return None
    auto_map = getattr(config, "auto_map", None)
    if isinstance(auto_map, dict) and (
        "AutoModelForSeq2SeqLM" in auto_map or "AutoModelForCausalLM" in auto_map
    ):
        return None
    if model_type in MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES:
        return None
    if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return AutoModelForCausalLM
    return AutoModel


# Architecture-name suffix of a task head -> the Auto class that builds THAT head.
#
# Encoder classifiers (NLI, zero-shot, sentiment) first: without a branch for them they fell
# through to AutoModelForCausalLM and the load died with "Unrecognized configuration class ...
# for this kind of AutoModel: AutoModelForCausalLM" and a 200-line dump of every config
# transformers knows (p-christ/ModernBERT-large-nli: ModernBertForSequenceClassification,
# num_labels=3). Each head gets its own class: the head's weights load only into the class
# that declares them, and any other class drops them and initialises its own at random.
#
# These models DO NOT GENERATE. Loading them correctly is necessary but not sufficient — the
# generation endpoints refuse them separately (`openai.errors.non_generative_task`: the row's tag, else its config.json),
# and the load skips the compile soak and continuous batching for them (`can_generate`).
#
# The table itself lives in `miserver.ml.task_heads` (torch-free), because the generation endpoints
# derive the SAME refusal from it for rows with no Hub pipeline tag (a local folder).
_TASK_HEAD_AUTO_CLASSES: tuple[tuple[str, str], ...] = tuple(
    (suffix, auto_class_name) for suffix, auto_class_name, _tag in TASK_HEADS
)


def model_can_generate(model: Any) -> bool:
    """False only when transformers says this model cannot generate (a task-head model).

    `PreTrainedModel.can_generate()` is False for every class that is not a GenerationMixin —
    BartForSequenceClassification, ModernBertForSequenceClassification, *ForTokenClassification,
    *ForQuestionAnswering. Anything that does not answer (a stand-in, a llama.cpp handle) is
    treated as generative, which is what every caller assumed before this check existed.
    """
    probe = getattr(model, "can_generate", None)
    if not callable(probe):
        return True
    try:
        return probe() is not False
    except Exception:  # noqa: BLE001 - an unanswerable probe changes nothing
        return True


def _get_auto_model_class(config: Any) -> Any:
    """
    Determine the appropriate Auto model class based on model config.

    Inspects the config's architectures field to pick the right class.
    Falls back to AutoModelForCausalLM -> AutoModel.

    Args:
        config: HuggingFace model config object

    Returns:
        The appropriate Auto model class.
    """
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

    architectures = getattr(config, "architectures", []) or []
    model_type = getattr(config, "model_type", "") or ""

    # TASK HEADS FIRST: the architecture names the head the checkpoint was saved with, and the
    # head is what makes the model the thing it is. These checks used to run AFTER the seq-to-seq
    # model_type rule, so facebook/bart-large-mnli (architectures
    # ["BartForSequenceClassification"], model_type "bart") loaded as AutoModelForSeq2SeqLM: the
    # load SUCCEEDED, the classification head's weights were dropped as unused, and an LM head
    # tied to the embeddings stood in its place — a model that loads and is not the model. The
    # same held for T5/mT5/MBart/PLBart classifiers and BART/T5/MBart QA heads. Token
    # classification, multiple choice and QA had no class of their own (token and multiple
    # choice went to AutoModelForSequenceClassification, a different and randomly initialised
    # head; QA fell through to AutoModelForCausalLM).
    for arch in architectures:
        for suffix, auto_class_name in _TASK_HEAD_AUTO_CLASSES:
            if isinstance(arch, str) and arch.endswith(suffix):
                logger.info("auto_model_class_task_head", architecture=arch,
                            model_class=auto_class_name)
                return getattr(transformers, auto_class_name)

    seq2seq_indicators = [
        "ConditionalGeneration",
        "Seq2Seq",
        "EncoderDecoder",
        "ForConditionalGeneration",
    ]
    seq2seq_model_types = {"t5", "bart", "mbart", "pegasus", "marian", "blenderbot"}

    for arch in architectures:
        if any(indicator in arch for indicator in seq2seq_indicators):
            # The name suffix is NOT the class: Gemma 3/4, LLaVA, PaliGemma, Qwen2-VL are all
            # `*ForConditionalGeneration` and decoder-only. Seq2Seq was tried, refused with
            # "Unrecognized configuration class", and the load fell back with a misleading
            # `model_class_fallback_to_causal_lm` warning. Go straight to where it landed.
            settled = _registry_class_for_seq2seq_named(config)
            if settled is not None:
                logger.info("auto_model_class_by_registry", architecture=arch,
                            model_class=settled.__name__)
                return settled
            logger.info("auto_model_class_seq2seq", architecture=arch)
            return AutoModelForSeq2SeqLM

    if model_type.lower() in seq2seq_model_types:
        logger.info("auto_model_class_seq2seq_by_type", model_type=model_type)
        return AutoModelForSeq2SeqLM

    # Default: causal LM (GPT-style)
    return AutoModelForCausalLM


def _patch_granite_hybrid_mamba_mask(model: Any) -> None:
    """
    Patch GraniteMoEHybrid models so _update_mamba_mask tolerates attention-only caches.

    The model class unconditionally calls has_previous_state() on the cache, which
    raises ValueError when no LinearAttention layers exist. Some granite-4.0-micro
    configs have layers_block_type empty and layer_types all "attention", yet still
    route through GraniteMoeHybridForCausalLM — making this path unreachable-but-taken.

    We wrap _update_mamba_mask to catch the ValueError and fall back to the
    attention_mask, which is the correct behavior when the model has no mamba layers.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    if "granitemoehybrid" not in model_type.lower():
        return

    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "_update_mamba_mask"):
        return

    original = inner._update_mamba_mask

    def _safe_update_mamba_mask(attention_mask, past_key_values):
        try:
            return original(attention_mask, past_key_values)
        except ValueError:
            # No LinearAttention layers in cache — this model instance has no mamba
            # layers despite the hybrid class. Return the attention_mask unmodified.
            return attention_mask

    inner._update_mamba_mask = _safe_update_mamba_mask
    logger.info("patched_granite_hybrid_mamba_mask", model_type=model_type)


# --- Attachable load (Feature 31, addendum D-03) ---------------------------------------------
#
# miServer runs the CUDA allocator with expandable segments (`miserver/__init__.py`; an unload otherwise
# left the whole model RESERVED), and an expandable segment cannot be shared with another process
# here. (Older torch refused the export: "Tensors allocated with expandable_segments:True cannot
# be shared between processes". torch 2.14 exports it, and the CONSUMER's rebuild then fails with
# "pidfd_getfd: Operation not permitted" in the pod, which has no ptrace capability: measured on
# the node 2026-10-16.) So a trainer can attach only to parameters allocated with them OFF. The setting is
# process-wide and has no getter, so it is turned off around the parameter allocation and put back
# to what the environment configured. The parameters also go into a `torch.cuda.MemPool` of their
# own on each card: a legacy IPC handle maps the WHOLE segment, so a segment shared with
# activations or KV blocks would expose user requests to the consumer (031 review D2).
#
# `use_mem_pool` routes only the CURRENT thread's allocations. transformers 5 materialises the
# weights on a thread pool of its own (`core_model_loading`, four workers) unless
# `HF_DEACTIVATE_ASYNC_LOAD` is true, so on the node (2026-10-16, transformers 5.19, torch 2.14)
# every parameter of LFM2.5-1.2B landed in the DEFAULT pool, interleaved with whatever else that
# pool holds, while the MemPool kept a 2,234 MB segment reserved and empty: no isolation, and
# twice the parameters' memory on the card for as long as the model stayed loaded. The block
# therefore turns transformers' async loading off as well (the loads are serialised by the load
# slot, so the process-wide variable is not raced) and puts the previous value back.
ASYNC_LOAD_ENV = "HF_DEACTIVATE_ASYNC_LOAD"


def configured_expandable_segments(environ: Any = None) -> str:
    """The `expandable_segments:<value>` the environment configured, for restoring after an
    attachable load. Reads the variable `cuda_allocator.allocator_env` edits (the newer name when
    set). With the option absent torch's default applies, which is off."""
    from miserver.core.cuda_allocator import NEW_NAME, OLD_NAME, OPTION

    env = os.environ if environ is None else environ
    name = NEW_NAME if env.get(NEW_NAME) else OLD_NAME
    for part in (env.get(name) or "").split(","):
        key, _, value = part.strip().partition(":")
        if key.strip() == OPTION and value.strip():
            return f"{OPTION}:{value.strip()}"
    return f"{OPTION}:False"


def _set_allocator_settings(value: str) -> None:
    """torch's process-wide allocator setter (the non-deprecated name in torch 2.10)."""
    torch._C._accelerator_setAllocatorSettings(value)


@contextlib.contextmanager
def attachable_allocation(gpu_indices: Iterable[int]) -> Any:
    """Allocate inside the block with expandable segments off, in a fresh `torch.cuda.MemPool`
    on each card in `gpu_indices`; yields the pools (keep them with the model). The configured
    setting is restored on exit, whether the block raised or not."""
    from miserver.core.cuda_allocator import OPTION

    restore = configured_expandable_segments()
    _set_allocator_settings(f"{OPTION}:False")
    previous_async = os.environ.get(ASYNC_LOAD_ENV)
    os.environ[ASYNC_LOAD_ENV] = "1"
    pools: list[Any] = []
    try:
        with contextlib.ExitStack() as stack:
            if hasattr(torch.cuda, "MemPool"):
                for index in sorted(set(gpu_indices)):
                    pool = torch.cuda.MemPool()
                    stack.enter_context(torch.cuda.use_mem_pool(pool, device=index))
                    pools.append(pool)
            logger.info(
                "attachable_allocation_started",
                gpu_indices=sorted(set(gpu_indices)),
                mem_pools=len(pools),
            )
            yield pools
    finally:
        if previous_async is None:
            os.environ.pop(ASYNC_LOAD_ENV, None)
        else:
            os.environ[ASYNC_LOAD_ENV] = previous_async
        _set_allocator_settings(restore)
        logger.info("attachable_allocation_restored", setting=restore)


class ModelLoadContext:
    """
    Context manager for safe model loading.

    Ensures cleanup on any failure during the loading process.
    """

    def __init__(self, model_id: int, model_name: str) -> None:
        self.model_id = model_id
        self.model_name = model_name
        self.model: Any = None
        self.tokenizer: Any = None
        #: The cards a failed load may have allocated on, for cleanup.
        self.gpu_indices: list[int] = []

    def __enter__(self) -> "ModelLoadContext":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            logger.error(
                "model_load_failed",
                model_id=self.model_id,
                error=str(exc_val),
            )
            # Clean up on failure
            if self.model is not None:
                try:
                    self.model.to("cpu")
                except Exception:
                    pass
                del self.model
            if self.tokenizer is not None:
                del self.tokenizer

            try:
                if torch.cuda.is_available():
                    _release_cuda_memory(self.gpu_indices)
            except Exception:
                gc.collect()

        return False  # Don't suppress exception

    def load(
        self,
        cache_path: str,
        quantization: str,
        trust_remote_code: bool = False,
        placement: Optional[Placement] = None,
        torch_compile: bool = False,
        # "default", NOT "reduce-overhead". reduce-overhead enables CUDA Graphs,
        # which broke this generate path in production on 2026-07-27: every
        # request after the first failed with "accessing tensor output of
        # CUDAGraphs that has been overwritten by a subsequent run".
        torch_compile_mode: str = "default",
        attachable: bool = False,
    ) -> LoadedModel:
        """
        Load model with quantization config.

        Args:
            cache_path: Path to the cached model files
            quantization: Quantization type ("FP16", "Q8", "Q4")
            trust_remote_code: Whether to trust remote code
            placement: Where the model goes, from `choose_gpu`. None resolves
                it here (every card when CUDA is present, else the CPU), so no
                entry point can skip placement and land on GPU 0 by default.
            attachable: allocate the parameters with `attachable_allocation`
                (Feature 31, addendum D-03), so a trainer can attach to them.

        Returns:
            LoadedModel instance
        """
        if placement is None:
            placement = (
                choose_gpu(0) if torch.cuda.is_available() else cpu_placement()
            )
        self.gpu_indices = placement.gpu_indices
        # AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig are
        # imported at module level so test patches on 'miserver.ml.model_loader.*'
        # apply correctly. If transformers is absent the module itself fails to load.
        if AutoTokenizer is None:
            raise ModelLoadError(
                "Required packages not installed. Install torch and transformers.",
                details={"missing_package": "transformers"},
            )

        logger.info(
            "model_load_started",
            model_id=self.model_id,
            cache_path=cache_path,
            quantization=quantization,
        )

        # Validate that quantization requiring CUDA actually has CUDA available
        if quantization.upper() in ("Q4", "Q8", "Q2") and not torch.cuda.is_available():
            raise ModelLoadError(
                f"Quantization type {quantization} requires CUDA, but no GPU is available.",
                details={"quantization": quantization},
            )

        # Detect best attention implementation
        attn_impl = "sdpa"  # PyTorch native SDPA (default in transformers 4.36+)
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
            logger.info("flash_attention_available", version=getattr(flash_attn, "__version__", "unknown"))
        except ImportError:
            logger.info("flash_attention_not_available_using_sdpa")

        # Detect if model is already pre-quantized (GPTQ/AWQ/BitNet/etc.)
        quant_method = "none"
        is_pre_quantized = False
        config = None
        try:
            config = AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
            pre_quant_config = getattr(config, "quantization_config", None)
            if pre_quant_config is not None:
                if isinstance(pre_quant_config, dict):
                    quant_method = pre_quant_config.get("quant_method", "unknown")
                else:
                    quant_method = getattr(pre_quant_config, "quant_method", "unknown")
                # Any model with a native quantization config should not have
                # bitsandbytes applied on top
                is_pre_quantized = True
                logger.info("pre_quantized_model_detected", quant_method=quant_method)
        except Exception as e:
            # Also check config.json directly as fallback
            import os, json as _json
            config_path = os.path.join(cache_path, "config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path) as f:
                        raw_config = _json.load(f)
                    if "quantization_config" in raw_config:
                        quant_method = raw_config["quantization_config"].get("quant_method", "unknown")
                        is_pre_quantized = True
                        logger.info("pre_quantized_detected_from_json", quant_method=quant_method)
                except Exception:
                    pass
            logger.warning("config_load_for_quant_detection_failed", error=str(e))

        # THE CHECKPOINT'S OWN PRECISION (`ml/native_dtype.py`, the rule miWorkbench shares).
        #
        # This was `torch.bfloat16` for every row — FP16- and FP32-labelled alike — on the
        # reasoning that bfloat16 checkpoints overflow float16. That reasoning stands for a
        # bfloat16 checkpoint, which the rule still loads at bfloat16. What it got wrong: a
        # checkpoint PUBLISHED in float16 was cast to bfloat16, an FP32 row was not float32, and
        # the precision was recorded nowhere — while miWorkbench, which fits every probe and SAE
        # served here, cast everything to float16. A probe then failed parity here by 0.251.
        resolved_dtype = resolve_for_config(
            rule_quantization(quantization, is_pre_quantized),
            config if config is not None else _read_config_json(cache_path),
        )
        quantization_config = None
        torch_dtype = resolved_dtype.torch_dtype

        if is_pre_quantized:
            # Model is already quantized (GPTQ/AWQ) — skip bitsandbytes
            logger.info("skipping_bnb_for_pre_quantized", quant_method=quant_method)
        else:
            # Shared with preflight_split, which must compute the device map
            # with the quantizer this load uses.
            quantization_config = _bitsandbytes_config(quantization, torch_dtype)
            if quantization_config is not None:
                quant_method = "bitsandbytes"

        # Load tokenizer first (small, quick)
        logger.debug("loading_tokenizer", model_id=self.model_id)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                cache_path,
                trust_remote_code=trust_remote_code,
            )
        except (ImportError, ValueError, OSError) as e:
            # Fall back for models with custom tokenizer classes (e.g. LiquidAI
            # TokenizersBackend) — use PreTrainedTokenizerFast if tokenizer.json exists
            import os
            tokenizer_json = os.path.join(cache_path, "tokenizer.json")
            if os.path.exists(tokenizer_json):
                from transformers import PreTrainedTokenizerFast
                logger.warning(
                    "tokenizer_fallback_to_fast",
                    model_id=self.model_id,
                    error=str(e),
                )
                self.tokenizer = PreTrainedTokenizerFast(
                    tokenizer_file=tokenizer_json,
                )
                # Load special tokens from tokenizer_config.json if available
                import json as _json
                tokenizer_config_path = os.path.join(cache_path, "tokenizer_config.json")
                if os.path.exists(tokenizer_config_path):
                    try:
                        with open(tokenizer_config_path) as f:
                            tok_config = _json.load(f)
                        special_token_keys = [
                            "bos_token", "eos_token", "unk_token",
                            "pad_token", "sep_token", "cls_token",
                            "mask_token",
                        ]
                        special_tokens = {}
                        for key in special_token_keys:
                            val = tok_config.get(key)
                            if val is not None:
                                # Value can be a string or a dict with "content" key
                                if isinstance(val, dict):
                                    val = val.get("content", None)
                                if val is not None:
                                    special_tokens[key] = val
                        if special_tokens:
                            self.tokenizer.add_special_tokens(special_tokens)
                            logger.info(
                                "loaded_special_tokens_from_config",
                                tokens=list(special_tokens.keys()),
                            )
                    except Exception as tok_err:
                        logger.warning(
                            "failed_to_load_special_tokens",
                            error=str(tok_err),
                        )
            elif trust_remote_code:
                logger.warning(
                    "tokenizer_trust_remote_code_fallback",
                    model_id=self.model_id,
                    error=str(e),
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    cache_path,
                    trust_remote_code=False,
                )
            else:
                raise

        # Validate eos_token is set (critical for generation)
        if self.tokenizer.eos_token is None:
            logger.warning(
                "tokenizer_missing_eos_token",
                model_id=self.model_id,
                msg="eos_token is None after loading — generation may not terminate properly",
            )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model (large, slow)
        logger.debug("loading_model_weights", model_id=self.model_id, attn_impl=attn_impl)

        # The device map comes from the placement decision, the same for every
        # quantization. A model that fits one card goes on that card whole
        # ({"": "cuda:N"}): device_map="auto" spread every model across both
        # cards, paying a cross-card copy on every forward pass for a model the
        # 3090 could hold alone.
        #
        # A split carries max_memory for EVERY quantization, GPU indices only.
        # Phase 1 passed "auto" with no max_memory for FP16, so accelerate took
        # every card and then the CPU; and bitsandbytes got a "cpu" entry,
        # which was never needed as staging (transformers 5.15.1 quantizes each
        # weight on its target device) and only let a model that did not fit
        # run from host RAM. See Placement.transformers_device_map.
        is_bitsandbytes = quantization_config is not None
        load_kwargs = {
            "quantization_config": quantization_config,
            "torch_dtype": torch_dtype,
            "device_map": placement.transformers_device_map(),
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        # Per sub-config for a composite (vision/audio + text) config: a plain
        # string is a hard requirement on every tower, and one tower without
        # SDPA (Gemma 4's audio) refused the whole checkpoint.
        requested_attn = _attn_implementation_for(config, attn_impl)
        if requested_attn != {}:
            load_kwargs["attn_implementation"] = requested_attn
        max_memory = placement.transformers_max_memory()
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
            logger.info(
                "split_load_memory_map",
                model_id=self.model_id,
                device_map=load_kwargs["device_map"],
                max_memory={str(k): v for k, v in max_memory.items()},
                planned_mb_by_device=placement.to_dict()["planned_mb_by_device"],
                bitsandbytes=is_bitsandbytes,
            )

        free_before = free_mb_by_index(placement.gpu_indices)

        # Auto-detect the appropriate model class
        ModelClass = AutoModelForCausalLM  # default
        if config is not None:
            try:
                ModelClass = _get_auto_model_class(config)
                if ModelClass is not AutoModelForCausalLM:
                    logger.info(
                        "using_auto_model_class",
                        model_class=ModelClass.__name__,
                    )
            except Exception as e:
                logger.warning("auto_model_class_detection_failed", error=str(e))

        # An ATTACHABLE load (Feature 31, addendum D-03) allocates the parameters with the
        # allocator's expandable segments off, in a pool of their own, so CUDA IPC can share
        # them and a shared segment holds nothing but parameters. Only `from_pretrained` runs
        # inside it: the compile warm-up below allocates activations, which must not land there.
        attachable_pools: Optional[list[Any]]
        allocation: Any = contextlib.nullcontext(None)
        if attachable:
            if placement.gpu_indices and torch.cuda.is_available():
                allocation = attachable_allocation(placement.gpu_indices)
            else:
                logger.warning(
                    "attachable_load_without_gpu",
                    model_id=self.model_id,
                    reason="no CUDA card in the placement; the load is not attachable",
                )
        with allocation as attachable_pools:
            try:
                try:
                    self.model = _from_pretrained_with_attn_fallback(
                        ModelClass, cache_path, load_kwargs, self.model_id
                    )
                except (ImportError, OSError) as e:
                    if trust_remote_code:
                        # Custom model code may reference missing .py files or removed
                        # transformers internals. Fall back to built-in implementation
                        # (e.g. BitNet auto_map references local .py but class is now
                        # built into transformers).
                        logger.warning(
                            "trust_remote_code_fallback",
                            model_id=self.model_id,
                            error=str(e),
                        )
                        load_kwargs["trust_remote_code"] = False
                        self.model = _from_pretrained_with_attn_fallback(
                            ModelClass, cache_path, load_kwargs, self.model_id
                        )
                    else:
                        raise
                except Exception as e:
                    if _is_offload_refusal(e):
                        # The placement did not hold the model. Another model class
                        # computes the same device map and is refused the same way,
                        # so the fallbacks below would only repeat it twice.
                        raise
                    # If the chosen ModelClass fails, try AutoModelForCausalLM as fallback,
                    # and then AutoModel as a last resort
                    if ModelClass is not AutoModelForCausalLM:
                        logger.warning(
                            "model_class_fallback_to_causal_lm",
                            original_class=ModelClass.__name__,
                            error=str(e),
                        )
                        try:
                            self.model = _from_pretrained_with_attn_fallback(
                                AutoModelForCausalLM, cache_path, load_kwargs, self.model_id
                            )
                        except Exception as causal_lm_error:
                            if _is_offload_refusal(causal_lm_error):
                                # The same refusal one class later: AutoModel would
                                # compute the same map. And when AutoModel fails for
                                # its own reason, that error replaced this one.
                                # Review round 1, 2026-09-14.
                                raise
                            from transformers import AutoModel
                            logger.warning(
                                "model_class_fallback_to_auto_model",
                                error=str(e),
                            )
                            self.model = _from_pretrained_with_attn_fallback(
                                AutoModel, cache_path, load_kwargs, self.model_id
                            )
                    else:
                        raise
            except ValueError as e:
                if _is_offload_refusal(e):
                    raise _off_gpu_refusal(
                        self.model_name, placement, ["cpu or disk"], [], engine_message=str(e)
                    ) from e
                raise

        # Workaround for GraniteMoEHybrid models whose config has no mamba layers
        # (layers_block_type empty, all layer_types == "attention") but whose model
        # class still unconditionally calls _update_mamba_mask during forward().
        # This fails because has_previous_state() on the DynamicCache raises when
        # no LinearAttention layers exist. Patch _update_mamba_mask on the inner
        # model so it tolerates attention-only caches.
        _patch_granite_hybrid_mamba_mask(self.model)

        # What the text stack resolved to, not what was asked for: a refused
        # request was retried with transformers' default (see above).
        attn_impl = _served_attn_implementation(self.model, attn_impl)

        # Where the model ACTUALLY landed, from its device map and its tensors.
        # hf_device_map comes first because device_map="auto" models always
        # have model.device == "cpu" (the dispatch device), which is misleading.
        device_labels = model_device_labels(self.model)
        gpu_indices = gpu_indices_of(device_labels)

        # REFUSE a transformers model that did not land entirely on GPUs. A
        # GPU-only max_memory does not guarantee it: accelerate always adds
        # "disk" as a last device (`_init_infer_auto_device_map`), and
        # transformers 5.15.1 serves safetensors "disk" entries straight from
        # the checkpoint with no offload folder and no error. The model would
        # load and answer, hours slower, with nothing saying why. bitsandbytes
        # refuses such a map itself (handled above); FP16 only shows it here.
        # The context manager's exit releases what was loaded.
        off_gpu = [label for label in device_labels if label in OFF_GPU_LABELS]
        if off_gpu and placement.mode != MODE_CPU:
            raise _off_gpu_refusal(self.model_name, placement, off_gpu, device_labels)

        # REFUSE an "all" that landed on fewer cards than it names. preflight_split
        # refuses that before any weight is read, but it SKIPS whenever it cannot
        # compute the map (no readable config, a class that will not build on the
        # meta device, a quantizer whose package is missing), and nothing here
        # checked for "all": such a load recorded "all" and ran on fewer cards.
        # Review round 4, 2026-09-14. Auto is not checked: it only promised to fit.
        if placement.reason == REASON_REQUESTED_ALL:
            unused = [label for label in placement.device_labels if label not in device_labels]
            if unused:
                raise _split_not_honoured(
                    self.model_name, placement, unused, landed_on=device_labels
                )

        # Memory used, per card: the drop in free memory (mem_get_info sees
        # bitsandbytes allocations too) on every card the model now occupies.
        # This read "total minus free" on GPU 0 only — the wrong card for a
        # model on the 3090, and it charged the model for whatever else the
        # card was holding.
        measured = sorted(set(gpu_indices) | set(placement.gpu_indices))
        memory_by_device_mb: dict[str, int] = {}
        if torch.cuda.is_available() and measured:
            try:
                free_after = free_mb_by_index(measured)
                memory_by_device_mb = memory_used_by_device(
                    free_before, free_after, gpu_indices or placement.gpu_indices
                )
            except Exception:
                # Fallback to the torch allocator's count on each card.
                memory_by_device_mb = {
                    f"cuda:{index}": int(torch.cuda.memory_allocated(index) / (1024 * 1024))
                    for index in (gpu_indices or placement.gpu_indices)
                }
        memory_used_mb = sum(memory_by_device_mb.values())

        # Get model properties
        num_parameters = 0
        try:
            num_parameters = self.model.num_parameters()
        except Exception:
            pass

        device_str = ", ".join(device_labels) if device_labels else "unknown"

        # THE RESOLVED DTYPE, not `model.dtype`. On a bitsandbytes model `model.dtype` reports
        # whichever parameter transformers checks first — not the precision the activations
        # flow in — and this string is what the admin UI shows and what probe identity compares
        # against a definition's `model.load_dtype`.
        dtype_str = resolved_dtype.name

        # Apply torch.compile for faster decoding.
        # bitsandbytes quantization is incompatible with torch.compile (CUDA kernel
        # registration conflicts). The model_service auto-detection already avoids
        # passing torch_compile=True for bitsandbytes, but we guard here too.
        if torch_compile and not model_can_generate(self.model):
            # A classifier (any task head) has no `generate`: the soak below would fail on its
            # first call, log `torch_compile_soak_failed_reverted_to_eager` as an ERROR on every
            # load of a healthy classifier, and have compiled for nothing. Nothing here decodes.
            logger.info("torch_compile_skipped_not_generative",
                        model_class=type(self.model).__name__)
        elif torch_compile and quant_method == "bitsandbytes":
            logger.warning(
                "torch_compile_skipped_bitsandbytes_incompatible",
                quantization=quantization,
            )
        elif torch_compile and len(device_labels) > 1:
            # A model split across devices runs through accelerate's per-module
            # dispatch hooks, which move activations between cards inside the
            # forward pass. A compiled graph over that breaks at every hook and
            # gains nothing, and the split is only known here, after
            # from_pretrained — model_service resolves the setting before the
            # load and cannot see it. Single-card loads (the normal case now)
            # still compile.
            logger.warning(
                "torch_compile_skipped_model_split_across_devices",
                devices=device_labels,
                placement_mode=placement.mode,
            )
        elif torch_compile:
            try:
                # CRITICAL for SAE steering: TorchDynamo's default
                # skip_nnmodule_hook_guards=True means the compiled graph is NOT
                # re-guarded when a forward hook is later registered on a
                # submodule.  miServer registers the SAE steering/monitoring hook on
                # an inner decoder layer *after* the model is compiled (at SAE
                # attach time), so with the default the cached graph would keep
                # running the un-hooked path and steering would silently no-op.
                # Setting this to False makes hook registration invalidate the
                # relevant cached graph (one-time ~recompile on the first forward
                # after attach/detach), guaranteeing the hook actually fires.
                try:
                    import torch._dynamo as _dynamo

                    _dynamo.config.skip_nnmodule_hook_guards = False
                    logger.info("dynamo_hook_guards_enabled_for_sae_steering")
                except Exception as _e:  # pragma: no cover - version drift
                    logger.warning(
                        "dynamo_hook_guard_config_failed",
                        error=str(_e),
                        hint="SAE steering may not take effect under torch.compile",
                    )

                logger.info("torch_compile_starting", mode=torch_compile_mode)
                # Kept so the soak below can UNDO the compile. Without a way
                # back, a compiled path that fails at generate time leaves the
                # server returning 500 for every request.
                _uncompiled_forward = self.model.forward
                self.model.forward = torch.compile(
                    self.model.forward,
                    mode=torch_compile_mode,
                    fullgraph=False,  # Allow hooks and dynamic control flow (SAE hooks)
                )
                logger.info("torch_compile_complete", mode=torch_compile_mode)

                # Eagerly trigger JIT compilation with a dummy decode-shaped
                # forward pass so the first real inference request doesn't pay
                # the ~20 s warmup cost.  seq_len=1 covers the hot decode path
                # (one new token per step).  Failure never blocks model loading.
                try:
                    import time as _time
                    logger.info("torch_compile_warmup_starting")
                    _t0 = _time.monotonic()

                    # Where the input embeddings live — the same answer the
                    # inference path uses. This kept its own shorter key list,
                    # which named no nested multimodal layout, so the two could
                    # disagree about one model.
                    _input_device = model_input_device(self.model) or (
                        device_labels[0] if device_labels else "cpu"
                    )

                    # SOAK, not a single call.
                    #
                    # One warmup pass is what let the CUDA-Graphs breakage ship
                    # looking clean on 2026-07-27: compile succeeded, the single
                    # warmup succeeded, and then EVERY subsequent request failed
                    # because the graph's output tensor had been overwritten by
                    # the following run. That class of fault is invisible until
                    # the second pass, so run several and read the outputs.
                    _SOAK_PASSES = 3
                    # Exercise the path that ACTUALLY broke: cached, multi-token
                    # generation. The original warmup was a single uncached
                    # seq_len=1 forward, which does not resemble decoding and
                    # would not have reproduced the CUDA-Graphs fault even if it
                    # had been run twice. A safety net that misses the failing
                    # path is not a safety net.
                    with torch.no_grad():
                        _prompt = torch.zeros(
                            1, 8, dtype=torch.long, device=_input_device
                        )
                        _mask = torch.ones_like(_prompt)
                        for _pass in range(_SOAK_PASSES):
                            _gen = self.model.generate(
                                input_ids=_prompt,
                                attention_mask=_mask,
                                max_new_tokens=4,
                                do_sample=False,
                                use_cache=True,
                            )
                            # Read the result back. A CUDA-Graphs violation
                            # raises on ACCESS, not on the call, so a soak that
                            # never touches the output still passes.
                            _ = int(_gen[0, -1].item())

                    logger.info(
                        "torch_compile_warmup_complete",
                        elapsed_s=round(_time.monotonic() - _t0, 1),
                        soak_passes=_SOAK_PASSES,
                    )
                except Exception as e:
                    # Do NOT keep serving a compiled path that just failed its
                    # soak — that is the 500-for-every-request outcome. Fall
                    # back to eager, which is slower and correct.
                    self.model.forward = _uncompiled_forward
                    logger.error(
                        "torch_compile_soak_failed_reverted_to_eager",
                        error=str(e),
                        mode=torch_compile_mode,
                        hint="serving uncompiled; compile is disabled for this load",
                    )

            except Exception as e:
                logger.warning("torch_compile_failed_continuing_without", error=str(e))

        logger.info(
            "model_load_complete",
            model_id=self.model_id,
            memory_used_mb=memory_used_mb,
            num_parameters=num_parameters,
            device=device_str,
            dtype=dtype_str,
            attn_implementation=attn_impl,
            quantization_method=quant_method,
        )

        return LoadedModel(
            model_id=self.model_id,
            model_name=self.model_name,
            model=self.model,
            tokenizer=self.tokenizer,
            loaded_at=datetime.utcnow(),
            memory_used_mb=memory_used_mb,
            num_parameters=num_parameters,
            device=device_str,
            dtype=dtype_str,
            attn_implementation=attn_impl,
            quantization_method=quant_method,
            # The transformers path computes embeddings from hidden states at
            # request time, so there is no construction-time flag to refuse and
            # no architecture that can decline it.
            supports_embeddings=True,
            gpu_indices=gpu_indices,
            memory_by_device_mb=memory_by_device_mb,
            placement={**placement.to_dict(), "devices": device_labels, "gpu_indices": gpu_indices},
            attachable_allocation=attachable_pools is not None,
            attachable_mem_pools=list(attachable_pools or []),
        )


#: How many layers to offload to the GPU. -1 means "all of them". A GGUF file
#: is already quantized on disk, so the whole point is that it fits; partial
#: offload is a fallback we do not attempt to guess at.
GGUF_GPU_LAYERS = -1

#: The smallest context worth loading at. Below this a model is too cramped to
#: hold a real exchange, and failing is more useful than serving a window that
#: truncates the first message.
GGUF_MIN_CONTEXT = 2048


#: KV-cache precision names -> ggml type constants, resolved defensively: the
#: module may be absent (llama_cpp is an extra) and the constant names have
#: moved between versions. Values are the stable ggml enum numbers.
_KV_CACHE_TYPES: dict[str, int] = {
    "f16": getattr(llama_cpp_module, "GGML_TYPE_F16", 1) if llama_cpp_module else 1,
    "q8_0": getattr(llama_cpp_module, "GGML_TYPE_Q8_0", 8) if llama_cpp_module else 8,
    "q4_0": getattr(llama_cpp_module, "GGML_TYPE_Q4_0", 2) if llama_cpp_module else 2,
}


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
    if name not in _KV_CACHE_TYPES:
        logger.warning(
            "gguf_unknown_kv_cache_type",
            configured=kv_type,
            known=sorted(_KV_CACHE_TYPES),
            detail="falling back to f16, llama.cpp's own default",
        )
        name = "f16"

    if name == "f16":
        # Nothing to pass: this IS the default, and flash attention alone is
        # not worth forcing on when nothing depends on it.
        return {}

    if not flash_attention:
        logger.warning(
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
        "type_k": _KV_CACHE_TYPES[name],
        "type_v": _KV_CACHE_TYPES[name],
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
    if llama_cpp_module is None:
        return None
    try:
        llama_cpp_module.llama_backend_init()
        params = llama_cpp_module.llama_model_default_params()
        params.n_gpu_layers = 0
        params.use_mmap = True
        model = llama_cpp_module.llama_model_load_from_file(str(path).encode(), params)
        if not model:
            return None
        try:
            trained = int(llama_cpp_module.llama_model_n_ctx_train(model))
        finally:
            llama_cpp_module.llama_model_free(model)
        return trained if trained > 0 else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("gguf_declared_context_probe_failed", error=str(exc)[:200])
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
    if llama_cpp_module is not None:
        try:
            limit = int(llama_cpp_module.llama_max_parallel_sequences())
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
    if llama_cpp_module is None:
        return None
    try:
        llama_cpp_module.llama_backend_init()
        params = llama_cpp_module.llama_model_default_params()
        params.n_gpu_layers = 0
        params.use_mmap = True
        model = llama_cpp_module.llama_model_load_from_file(str(path).encode(), params)
        if not model:
            return None
        try:
            n_layer = int(llama_cpp_module.llama_model_n_layer(model))
            n_head_kv = int(llama_cpp_module.llama_model_n_head_kv(model))
            n_embd = int(llama_cpp_module.llama_model_n_embd(model))
            n_head = int(llama_cpp_module.llama_model_n_head(model))
        finally:
            llama_cpp_module.llama_model_free(model)

        if min(n_layer, n_head_kv, n_embd, n_head) <= 0:
            return None
        head_dim = n_embd // n_head
        per_element = _KV_BYTES_PER_ELEMENT.get(
            (kv_cache_type or "f16").strip().lower(), 2.0
        )
        return float(2 * n_layer * n_head_kv * head_dim * per_element)
    except Exception as exc:  # noqa: BLE001
        logger.warning("gguf_kv_size_probe_failed", error=str(exc)[:200])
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
            bytes_per_token = gguf_kv_bytes_per_token(path, kv_cache_type)
        if not bytes_per_token:
            return None

        cards = max(int(n_cards), 1)
        budget_mb = (
            free_vram_mb * _VRAM_PLANNING_FRACTION
            - weights_mb
            - max(float(fixed_mb), 0.0)
        )
        floor_budget_mb = budget_mb - _GGUF_RUNTIME_OVERHEAD_MB * cards
        if floor_budget_mb <= 0:
            return None
        tokens = int(floor_budget_mb * 1024 * 1024 / bytes_per_token)
        compute = max(float(compute_bytes_per_token), 0.0)
        if compute > 0:
            window_budget_mb = budget_mb - _GGUF_BASE_OVERHEAD_MB * cards
            tokens = min(tokens, int(
                window_budget_mb * 1024 * 1024 / (bytes_per_token + compute * cards)))
        # Down to a 1024 boundary: the precision is not real, and a round
        # number is easier to reason about in a log line.
        return max(0, (tokens // 1024) * 1024) or None
    except Exception as exc:  # noqa: BLE001
        logger.warning("gguf_context_prediction_failed", error=str(exc)[:200])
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
    while n >= GGUF_MIN_CONTEXT:
        ladder.append(n)
        n //= 2
    return ladder or [GGUF_MIN_CONTEXT]


#: Context window fallback. See settings.GGUF_CONTEXT_LENGTH for why this is
#: not 0: asking for the model's full declared context OOMs on a large-context
#: model, and llama.cpp's own default of 512 truncates real conversations.
GGUF_CONTEXT_FROM_FILE = 0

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


def _gguf_can_offload() -> bool:
    """Whether this process can put GGUF layers on a card at all.

    BOTH halves are needed. `torch.cuda.is_available()` answers "is there a
    card", which says nothing about the llama.cpp build: the wheel on PyPI is
    CPU-only, so a CUDA box that installed it offloads nothing while torch
    happily reports a GPU. `llama_supports_gpu_offload()` is the other half.
    """
    if GGUF_GPU_LAYERS == 0 or not torch.cuda.is_available():
        return False
    if llama_supports_gpu_offload is not None:
        try:
            if not llama_supports_gpu_offload():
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
    return int((weights_mb + _GGUF_RUNTIME_OVERHEAD_MB + kv_mb) / _VRAM_PLANNING_FRACTION)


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
        limit_mb=lambda gpu: int(gpu.free_mb * _VRAM_PLANNING_FRACTION) - _GGUF_RUNTIME_OVERHEAD_MB,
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
                _gguf_required_mb(weights_mb, bytes_per_token, GGUF_MIN_CONTEXT),
                requested=wanted,
                gpus=(list_gpus() if torch.cuda.is_available() else []) if gpus is None else gpus,
                shard=_gguf_shard_rule(weights_mb, bytes_per_token, GGUF_MIN_CONTEXT),
            )
            raise InsufficientMemoryError(
                f"GPU {wanted!r} was requested, but llama.cpp here offloads no layers "
                f"(GGUF_GPU_LAYERS={GGUF_GPU_LAYERS}, or a CPU-only build), so the model "
                "would run on the CPU. The requested card is not swapped for the CPU; "
                "choose Auto to run on the CPU, or enable GPU offload.",
                details={
                    "requested": wanted,
                    "gguf_gpu_layers": GGUF_GPU_LAYERS,
                    "gpu_offload": False,
                },
            )
        return cpu_placement(REASON_NO_GPU)

    gpus = list_gpus() if gpus is None else gpus
    if not gpus and wanted is None:
        return cpu_placement(REASON_NO_GPU)
    if wanted is not None:
        return choose_gpu(
            _gguf_required_mb(weights_mb, bytes_per_token, GGUF_MIN_CONTEXT),
            requested=wanted,
            gpus=gpus,
            shard=_gguf_shard_rule(weights_mb, bytes_per_token, GGUF_MIN_CONTEXT),
        )
    target = target_ctx or GGUF_MIN_CONTEXT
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
        return {"split_mode": _SPLIT_MODE_NONE, "main_gpu": placement.index}
    if placement.gpu_indices:
        return {
            "split_mode": _SPLIT_MODE_LAYER,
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
    if Llama is None:
        raise ModelLoadError(
            llama_unavailable_message(LLAMA_IMPORT_ERROR),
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

    logger.info(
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
            per_token[kv_name] = gguf_kv_bytes_per_token(str(path), kv_name)
        return per_token[kv_name]

    bytes_per_token = _bytes_per_token(configured_kv)
    geometry = gguf_kv_geometry(str(path))
    fixed_mb = geometry.recurrent_state_mb(1) if geometry is not None else 0.0

    def _compute_per_token(kv_name: str) -> float:
        """The compute buffer's growth with the window, per card (0 when the header is unread)."""
        if geometry is None:
            return 0.0
        return geometry.compute_bytes_per_token(kv_name, _LLAMA_DEFAULT_N_BATCH)
    declared = declared_context(str(path))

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
    placement = plan_gguf_placement(weights_mb, bytes_per_token, target_ctx, requested=gpu)
    logger.info(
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
    gate_cards = list(placement.gpu_indices) if _gguf_device(placement) != "cpu" else []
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
                    return predicted_max_context(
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
                logger.warning("gguf_context_prediction_skipped", error=str(exc)[:200])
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
            smallest_kv_mb = (bytes_per_token or 0) * GGUF_MIN_CONTEXT / (1024 * 1024)
            need_mb = (
                weights_mb
                + _GGUF_RUNTIME_OVERHEAD_MB * max(len(placement.gpu_indices), 1)
                + state_mb
                + smallest_kv_mb
            )
            room_mb = placement.capacity_mb * _VRAM_PLANNING_FRACTION
            if need_mb > room_mb:
                want_embeddings = False
                embeddings_reason = (
                    f"off: with embeddings on, llama-cpp-python sizes this hybrid model's "
                    f"recurrent state for {n_seq} parallel sequences ({int(state_mb):,} MiB), "
                    f"and the card(s) hold {int(room_mb):,} MiB in all"
                )
                logger.warning(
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
                "n_gpu_layers": GGUF_GPU_LAYERS if placement.gpu_indices else 0,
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
                kwargs["pooling_type"] = _POOLING_MEAN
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
            result = gguf_decode_check.run_decode_check(
                kwargs, min(_LLAMA_DEFAULT_N_BATCH, n_ctx), _free_now)
            room = _room(result.free_mb) if result.decode_ok else False
            ok = bool(result.created and result.decode_ok and room is True)
            trial = {**result.to_dict(), "kv_cache_type": cfg.kv,
                     "embeddings": cfg.embeddings, "headroom_ok": room, "ok": ok}
            decode_trials.append(trial)
            checked[key] = ok
            (logger.info if ok else logger.warning)(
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
                instance = Llama(**_kwargs_for(cfg, n_ctx))
            except Exception as attempt_error:  # noqa: BLE001
                if not _is_context_related(attempt_error):
                    logger.error(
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
                logger.warning(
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
                    logger.warning(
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
                        logger.info(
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
                    logger.info(
                        "gguf_context_bisected_upward",
                        model_id=model_id,
                        ladder_settled_at=n_ctx,
                        actually_reached=reached,
                        detail="context ceiling 'max': probed above the prediction",
                    )
                return better, reached
            return instance, n_ctx

        start_ctx, predicted = _start_for(config.kv)
        logger.info(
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
                [a["n_ctx"] for a in attempts if a["n_ctx"] > 0], default=GGUF_MIN_CONTEXT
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
                    logger.warning(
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
                    logger.warning(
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
            logger.warning(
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
            logger.warning(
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
    device = _gguf_device(placement)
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
    logger.info("gguf_load_decisions", model_id=model_id, **{
        k: v for k, v in load_decisions.items() if k not in ("attempts", "kv_geometry")})
    logger.info(
        "gguf_load_complete",
        model_id=model_id,
        size_mb=size_mb,
        device=device,
        memory_by_device_mb=memory_by_device_mb,
        free_mb_after_load=free_mb_after_load,
    )

    return LoadedModel(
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
        engine=ENGINE_LLAMACPP,
        # The length that CONSTRUCTED, never a probe's: a failed bisection probe once left 5120
        # reported for a model serving 4096.
        context_length=int(n_ctx),
        supports_embeddings=bool(config.embeddings),
        kv_cache_type=config.kv,
        load_decisions=load_decisions,
    )


# =============================================================================
# Per-card fit of a transformers load (Decision 7, 2026-09-14)
# =============================================================================

#: The KV cache of a transformers load holds tensors at the model's load dtype: 2 bytes an element
#: for a 16-bit load (bfloat16 or float16), 4 for an FP32 row, which now really loads float32
#: (`ml/native_dtype.py`). Nothing on the transformers path quantizes the cache: KV_CACHE_MODE is
#: "dynamic" or "static", and GGUF_KV_CACHE_TYPE (q8_0) applies to llama.cpp alone.
TRANSFORMERS_KV_BYTES = 2


def kv_bytes_for(load_dtype: str) -> int:
    """Bytes per KV element at a load dtype: 4 for float32, else 2."""
    return 4 if load_dtype == "float32" else 2

#: Layer types as transformers' DynamicCache reads them (transformers 5.15.1,
#: cache_utils.get_layer_types_and_kwargs and DYNAMIC_LAYER_TYPE_MAPPING), with
#: the legacy names configuration_utils remaps ("attention", "mamba"). A type
#: not listed here is not sized: the load falls back to the slack.
_KV_FULL_LAYERS = frozenset({"full_attention", "attention", "hybrid"})
#: Sliding and chunked layers keep only their window of tokens
#: (DynamicSlidingWindowLayer); the value names the config field holding it.
_KV_WINDOWED_LAYERS = {
    "sliding_attention": "sliding_window",
    "hybrid_sliding": "sliding_window",
    "chunked_attention": "attention_chunk_size",
}
#: Layers with no per-token cache. Their convolution or recurrent state is fixed
#: in size and NOT counted: it cannot be derived exactly from every config.
_KV_FREE_LAYERS = frozenset({"conv", "linear_attention", "mamba", "moe", "mlp"})
#: Config fields meaning a token's cache is not 2 x key-value heads x head_dim a
#: layer: multi-head latent attention, layers reusing another's cache (whose
#: donor layer also keeps a full-length copy outside the cache), and
#: cross-attention to an encoder.
#:
#: NOT `attention_k_eq_v` (Gemma 4's global layers use their keys as values). The
#: cache still stores keys and values as two tensors, shaped by the layer's own
#: override (per_layer_config), so the formula holds; listed here, every
#: checkpoint declaring it fell back to the slack. Measured against transformers
#: 5.15.1's DynamicCache by test_kv_spec_against_real_cache. Review round 5.
_KV_UNSIZED_FIELDS = (
    "kv_lora_rank",
    "num_kv_shared_layers",
    "cross_attention_layers",
)


def refuse_unsupported_quantization(
    quantization: str, is_pre_quantized: bool, estimated_memory_mb: int
) -> None:
    """Refuse Q2 on a transformers checkpoint that is not already quantized.

    bitsandbytes has no 2-bit mode, so ModelLoadContext.load gives it no
    quantization config and it loads unquantized at 16 bits. See decide_transformers_placement.
    """
    if quantization.upper() == "Q2" and not is_pre_quantized:
        raise UnsupportedQuantizationError(
            "Q2 cannot be loaded as a transformers model: bitsandbytes has no 2-bit "
            "mode, so this checkpoint would load unquantized at 16 bits, eight times "
            "the memory its Q2 estimate assumes. Load it as Q4, Q8 or FP16, or serve a "
            "Q2 GGUF of the model.",
            details={
                "quantization": quantization,
                "estimated_memory_mb": estimated_memory_mb,
                "loads_as": "16-bit (the checkpoint's own precision)",
            },
        )


def split_max_memory_factor(
    quantization: str, is_pre_quantized: bool, pre_quantized_factor: float
) -> float:
    """What transformers multiplies a split's `max_memory` by for this load.

    Only Q4 and Q8 get a BitsAndBytesConfig in ModelLoadContext.load, and only
    for a checkpoint that is not already quantized. A pre-quantized checkpoint
    gets the quantizer its own config names, with that quantizer's factor.
    """
    if is_pre_quantized:
        return pre_quantized_factor
    if quantization.upper() in ("Q4", "Q8"):
        return BNB_MAX_MEMORY_FACTOR
    return 1.0


def _architecture_name(config: Any) -> str:
    architectures = getattr(config, "architectures", None) or []
    if architectures and isinstance(architectures[0], str):
        return architectures[0]
    return str(getattr(config, "model_type", None) or type(config).__name__)


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class KvCacheSpec:
    """What one token of KV cache costs each decoder layer, as transformers allocates it.

    `bytes_per_token[i]` is 2 x key-value heads x head_dim x TRANSFORMERS_KV_BYTES
    for a layer with a cache and 0 for one without; `token_cap[i]` is a sliding
    or chunked layer's window — all the tokens it keeps — or None.
    """

    architecture: str
    bytes_per_token: tuple[int, ...]
    token_cap: tuple[Optional[int], ...]
    #: The longest context the model serves: its text config's
    #: `max_position_embeddings`, which InferenceService._check_context_length
    #: enforces on every request. None when the config does not say.
    max_context: Optional[int] = None

    @property
    def num_layers(self) -> int:
        return len(self.bytes_per_token)

    def mb(self, layers: Iterable[int], tokens: int) -> int:
        """The cache of these decoder layers holding `tokens` tokens, in MB, rounded up."""
        total = 0
        for index in layers:
            cap = self.token_cap[index]
            total += self.bytes_per_token[index] * (min(tokens, cap) if cap else tokens)
        return math.ceil(total / (1024 * 1024))


def _layer_config(text: Any, index: int) -> Any:
    """Decoder layer `index`'s config with its own overrides (Gemma 4's global layers)."""
    if not getattr(text, "is_heterogeneous", False):
        return text
    return text.per_layer_config[index]


def kv_cache_spec(config: Any, kv_bytes: int = TRANSFORMERS_KV_BYTES) -> tuple[Optional[KvCacheSpec], str]:
    """The KV cache a model's config says transformers allocates; (None, why) when unsure.

    Mirrors DynamicCache: `layer_types` when the config has it, else every layer
    sliding when `sliding_window` is set, chunked when `attention_chunk_size` is,
    full otherwise. An attention layer costs 2 x key-value heads x head_dim x 2
    bytes a token (keys and values, bfloat16), read per layer so a layer with
    its own head_dim or key-value heads is sized as it is. A sliding or chunked
    layer keeps at most its window. A linear-attention, Mamba or convolution
    layer contributes nothing per token.

    Not derivable, so (None, reason) and the load keeps the 20% slack: an
    encoder-decoder, a config with a field that changes what a token costs
    (_KV_UNSIZED_FIELDS), a layer type transformers may cache in a way this does
    not model, or fields missing.
    """
    architecture = _architecture_name(config)
    if getattr(config, "is_encoder_decoder", False):
        return None, "it is an encoder-decoder model"
    get_text_config = getattr(config, "get_text_config", None)
    text = get_text_config(decoder=True) if callable(get_text_config) else config
    for field_name in _KV_UNSIZED_FIELDS:
        if getattr(text, field_name, None):
            return None, (
                f"its config sets {field_name}, so a token's cache is not "
                "2 x key-value heads x head_dim a layer"
            )
    num_layers = getattr(text, "num_hidden_layers", None)
    if not _positive_int(num_layers):
        return None, "its config has no num_hidden_layers"
    layer_types = getattr(text, "layer_types", None)
    if layer_types is None:
        if getattr(text, "sliding_window", None) is not None:
            layer_types = ["sliding_attention"] * num_layers
        elif getattr(text, "attention_chunk_size", None) is not None:
            layer_types = ["chunked_attention"] * num_layers
        else:
            layer_types = ["full_attention"] * num_layers
    layer_types = list(layer_types)
    if len(layer_types) != num_layers:
        return None, f"its layer_types names {len(layer_types)} layers of {num_layers}"

    bytes_per_token: list[int] = []
    token_cap: list[Optional[int]] = []
    for index, layer_type in enumerate(layer_types):
        if layer_type in _KV_FREE_LAYERS:
            bytes_per_token.append(0)
            token_cap.append(None)
            continue
        if layer_type not in _KV_FULL_LAYERS and layer_type not in _KV_WINDOWED_LAYERS:
            return None, f"layer {index} is a {layer_type!r} layer, which miServer does not size"
        layer = _layer_config(text, index)
        heads = getattr(layer, "num_attention_heads", None)
        kv_heads = getattr(layer, "num_key_value_heads", None) or heads
        head_dim = getattr(layer, "head_dim", None)
        if not _positive_int(head_dim):
            hidden = getattr(layer, "hidden_size", None)
            if not (_positive_int(hidden) and _positive_int(heads) and hidden % heads == 0):
                return None, (
                    f"layer {index} has no head_dim, and hidden_size is not a multiple "
                    "of num_attention_heads"
                )
            head_dim = hidden // heads
        if not _positive_int(kv_heads):
            return None, f"layer {index} has no num_key_value_heads or num_attention_heads"
        cap: Optional[int] = None
        if layer_type in _KV_WINDOWED_LAYERS:
            window_field = _KV_WINDOWED_LAYERS[layer_type]
            window = getattr(layer, window_field, None)
            if not _positive_int(window):
                return None, f"layer {index} is a {layer_type!r} layer with no {window_field}"
            cap = int(window)
        bytes_per_token.append(2 * int(kv_heads) * int(head_dim) * kv_bytes)
        token_cap.append(cap)
    max_context = getattr(text, "max_position_embeddings", None)
    return KvCacheSpec(
        architecture,
        tuple(bytes_per_token),
        tuple(token_cap),
        max_context=int(max_context) if _positive_int(max_context) else None,
    ), ""


def admitted_context(spec: KvCacheSpec, configured: int) -> int:
    """The context a load's KV cache is sized at: TRANSFORMERS_MIN_CONTEXT, or less.

    Never more than the model serves. Every request is refused past the text
    config's `max_position_embeddings` (InferenceService._check_context_length),
    so a cache sized beyond it holds tokens no request can send. Sized at the
    setting, OLMo-2-13B and Vicuna-13B (4,096 each) were refused at 8,192 for
    memory their 8k cache would need, on cards that serve everything they can
    take. Review round 5, 2026-09-14.
    """
    if spec.max_context is not None:
        return min(int(configured), spec.max_context)
    return int(configured)


@dataclass(frozen=True)
class CardFit:
    """One card of a transformers load: its free memory, and what it must hold."""

    index: int
    name: str
    free_mb: int
    weights_mb: int
    kv_mb: int
    context_mb: int
    layers: int
    #: A request's working memory here: its prefill's transient peak and the caching
    #: allocator's share (working_memory.WorkingMemory.card_mb). Hardware acceptance,
    #: 2026-09-14: without it OLMo-2-13B was admitted with 11 MiB to spare and ran out.
    working_mb: int = 0
    #: What a bitsandbytes on-the-fly quantization leaves stranded on this card
    #: (working_memory.bnb_staging_mb).
    staging_mb: int = 0

    @property
    def need_mb(self) -> int:
        return self.weights_mb + self.kv_mb + self.working_mb + self.staging_mb + self.context_mb

    @property
    def short_mb(self) -> int:
        return max(self.need_mb - self.free_mb, 0)

    @property
    def fits(self) -> bool:
        return self.need_mb <= self.free_mb

    def describe(self, tokens: int) -> str:
        verdict = (
            f"{self.short_mb} MiB short" if not self.fits
            else f"{self.free_mb - self.need_mb} MiB to spare"
        )
        staging = (
            f", {self.staging_mb} MiB left behind by quantizing its weights as they load"
            if self.staging_mb
            else ""
        )
        return (
            f"cuda:{self.index} ({self.name}) has {self.free_mb} MiB free for {self.weights_mb} "
            f"MiB of weights, {self.kv_mb} MiB of KV cache at {tokens} tokens over its "
            f"{self.layers} layers, {self.working_mb} MiB of working memory for a "
            f"{tokens}-token request{staging} and a {self.context_mb} MiB CUDA context — {verdict}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": f"cuda:{self.index}",
            "name": self.name,
            "free_mb": self.free_mb,
            "weights_mb": self.weights_mb,
            "kv_mb": self.kv_mb,
            "working_mb": self.working_mb,
            "staging_mb": self.staging_mb,
            "context_mb": self.context_mb,
            "layers": self.layers,
            "need_mb": self.need_mb,
            "short_mb": self.short_mb,
        }


@dataclass(frozen=True)
class SplitLayout:
    """Where transformers' own device map puts a split: MB and decoder layers per device."""

    weights_mb: dict[str, int]
    layers: dict[str, tuple[int, ...]]
    off_gpu: tuple[str, ...] = ()
    #: bitsandbytes' own refusal of a map leaving the GPU, when it raised one.
    engine_message: Optional[str] = None
    #: The devices running what comes before the decoder layers (the embeddings, and
    #: generate's sampling on the input device) and after them (final norm, lm_head).
    input_devices: frozenset[str] = frozenset()
    output_devices: frozenset[str] = frozenset()
    #: The bfloat16 bytes of the weights bitsandbytes quantizes as they load, per device.
    quantized_bytes: dict[str, int] = field(default_factory=dict)


def _device_map_label(device: Any) -> str:
    return f"cuda:{device}" if isinstance(device, int) and not isinstance(device, bool) else str(device)


def _mapped_device(name: str, mapped: dict[str, Any]) -> Any:
    """The device a module lands on: its own map entry, or its nearest mapped ancestor's."""
    best, device = -1, None
    for key, value in mapped.items():
        if key == "" or name == key or name.startswith(key + "."):
            if len(key) > best:
                best, device = len(key), value
    return device


def _mb_by_device(mapped: dict[str, Any], sizes: dict[str, int]) -> dict[str, int]:
    """MiB per device of a device map: the bytes of the modules mapped there, rounded up once.

    Flooring each module's MiB and then summing lost up to a MiB a module: on
    gemma-3-12b-it's two-card map the cards summed to 23,248 MiB of a 23,274 MiB
    model, 26 MiB the fit asked of no card. Review round 5, 2026-09-14.
    """
    total_bytes: dict[str, int] = {}
    for name, device in mapped.items():
        label = _device_map_label(device)
        total_bytes[label] = total_bytes.get(label, 0) + int(sizes.get(name, 0))
    return {label: math.ceil(size / (1024 * 1024)) for label, size in total_bytes.items()}


def _layer_device_labels(name: str, mapped: dict[str, Any]) -> set[str]:
    """Every device holding part of the module `name`: its own entry or nearest ancestor's, else its children's.

    A class with no `_no_split_modules` (BioGPT) lets transformers put one decoder
    layer's submodules on two cards: then neither the layer nor an ancestor is in
    the map, only its children, and the layer resolved to no device — its KV
    cache was counted on no card. Keys and values follow their projections, so
    the layer's cache may sit on any card holding part of it, and it is counted
    on each. Review round 5, 2026-09-14.
    """
    device = _mapped_device(name, mapped)
    if device is not None:
        return {_device_map_label(device)}
    prefix = name + "."
    return {_device_map_label(value) for key, value in mapped.items() if key.startswith(prefix)}


def _decoder_layer_names(model: Any, num_layers: int) -> Optional[list[str]]:
    """The module names of a model's decoder layers, in order; None when they cannot be found."""
    names = {id(module): name for name, module in model.named_modules()}
    try:
        decoder = model.get_decoder()
    except Exception:  # noqa: BLE001 - fall back to the one "layers" list of that length
        decoder = None
    layers = getattr(decoder, "layers", None)
    if isinstance(layers, torch.nn.ModuleList) and len(layers) == num_layers and id(layers) in names:
        prefix = names[id(layers)]
    else:
        found = [
            name
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.ModuleList)
            and name.rsplit(".", 1)[-1] == "layers"
            and len(module) == num_layers
        ]
        if len(found) != 1:
            return None
        prefix = found[0]
    return [f"{prefix}.{index}" for index in range(num_layers)]


@dataclass(frozen=True)
class TransformersFit:
    """A checkpoint sized for the per-card fit: its weights as loaded and its KV cache.

    `weights_mb` is what transformers materialises, measured on the meta device
    with the quantizer the load uses (bitsandbytes for Q4/Q8, the checkpoint's own
    for a pre-quantized one). `model`, `hf_quantizer` and `sizes` are kept to
    compute a split's layout the way from_pretrained does.
    """

    architecture: str
    weights_mb: int
    kv: KvCacheSpec
    min_context: int
    context_mb: int
    model: Any = field(repr=False, compare=False)
    hf_quantizer: Any = field(repr=False, compare=False)
    sizes: dict[str, int] = field(repr=False, compare=False)
    #: A request's transient peaks at `min_context` tokens (working_memory.size_working_memory).
    working: Optional[WorkingMemory] = field(default=None, repr=False, compare=False)
    #: The bfloat16 bytes of each weight bitsandbytes quantizes as it loads, by module name.
    quantized_bytes: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def kv_mb(self, layers: Optional[Iterable[int]] = None) -> int:
        return self.kv.mb(range(self.kv.num_layers) if layers is None else layers, self.min_context)

    def working_mb(
        self, layers: Iterable[int], *, holds_input: bool = True, holds_output: bool = True
    ) -> int:
        """A request's working memory on a card holding these layers (WorkingMemory.card_mb)."""
        on_card = tuple(layers)
        if self.working is None:
            return 0
        return self.working.card_mb(
            on_card, holds_input=holds_input, holds_output=holds_output, kv_mb=self.kv_mb(on_card)
        )

    @property
    def single_card_mb(self) -> int:
        """What one card holding the whole model needs."""
        everything = range(self.kv.num_layers)
        return (
            self.weights_mb + self.kv_mb() + self.working_mb(everything)
            + bnb_staging_mb(self.quantized_bytes.values()) + self.context_mb
        )

    def card(
        self,
        gpu: GpuInfo,
        weights_mb: int,
        layers: Iterable[int],
        *,
        holds_input: bool = True,
        holds_output: bool = True,
        quantized_bytes: Optional[int] = None,
    ) -> CardFit:
        """One card's figures. By default it holds the whole model: its input, output and every quantized weight."""
        on_card = tuple(layers)
        staged = self.quantized_bytes.values() if quantized_bytes is None else [quantized_bytes]
        return CardFit(
            index=gpu.index,
            name=gpu.name,
            free_mb=gpu.free_mb,
            weights_mb=weights_mb,
            kv_mb=self.kv_mb(on_card),
            context_mb=self.context_mb,
            layers=len(on_card),
            working_mb=self.working_mb(on_card, holds_input=holds_input, holds_output=holds_output),
            staging_mb=bnb_staging_mb(staged),
        )

    def layout(self, placement: Placement) -> Optional[SplitLayout]:
        """transformers' own device map for this split; None when it cannot be computed here."""
        names = _decoder_layer_names(self.model, self.kv.num_layers)
        if names is None:
            logger.error(
                "transformers_fit_layers_not_found",
                architecture=self.architecture,
                num_layers=self.kv.num_layers,
            )
            return None
        try:
            from transformers.integrations.accelerate import _get_device_map

            max_memory = placement.transformers_max_memory()
            mapped = _get_device_map(
                self.model,
                placement.transformers_device_map(),
                dict(max_memory) if max_memory else None,
                self.hf_quantizer,
            )
        except ValueError as e:
            if _is_offload_refusal(e):
                return SplitLayout({}, {}, ("cpu or disk",), engine_message=str(e))
            _log_unverified(
                _STAGE_ENGINE, e, unverifiable_event="transformers_fit_layout_unknown",
                engine_event="transformers_fit_engine_failed", architecture=self.architecture,
            )
            return None
        except Exception as e:  # noqa: BLE001 - judged by the slack instead
            _log_unverified(
                _STAGE_ENGINE, e, unverifiable_event="transformers_fit_layout_unknown",
                engine_event="transformers_fit_engine_failed", architecture=self.architecture,
            )
            return None
        weights = _mb_by_device(mapped, self.sizes)
        layers: dict[str, list[int]] = {}
        for index, name in enumerate(names):
            devices = _layer_device_labels(name, mapped)
            if not devices:
                logger.error(
                    "transformers_fit_layer_not_mapped", architecture=self.architecture, layer=name
                )
                return None
            for label in sorted(devices):
                layers.setdefault(label, []).append(index)
        allowed = set(placement.device_labels)
        module_names = {id(module): name for name, module in self.model.named_modules()}

        def devices_of(getter: str, fallback_layer: str) -> set[str]:
            try:
                module = getattr(self.model, getter)()
            except Exception:  # noqa: BLE001 - a model without it: the layer beside it
                module = None
            name = module_names.get(id(module)) if module is not None else None
            found = _layer_device_labels(name, mapped) if name is not None else set()
            return found or _layer_device_labels(fallback_layer, mapped)

        quantized: dict[str, int] = {}
        for module_name, nbytes in self.quantized_bytes.items():
            for label in _layer_device_labels(module_name, mapped):
                quantized[label] = quantized.get(label, 0) + nbytes
        return SplitLayout(
            weights_mb=weights,
            layers={label: tuple(indices) for label, indices in layers.items()},
            off_gpu=tuple(sorted(label for label in weights if label not in allowed)),
            input_devices=frozenset(devices_of("get_input_embeddings", names[0])),
            # The final norm runs beside the last layer; the lm_head wherever it is mapped.
            output_devices=frozenset(
                devices_of("get_output_embeddings", names[-1]) | _layer_device_labels(names[-1], mapped)
            ),
            quantized_bytes=quantized,
        )


def _fit_falls_back(
    architecture: str,
    reason: str,
    error: Optional[BaseException] = None,
    stage: Optional[str] = None,
) -> None:
    """Say that a transformers load is judged by the 20% slack instead of per card.

    The level says whether anything went WRONG. A checkpoint this sizer does not model (Gemma
    4's shared KV layers, an MLA cache, an encoder-decoder) is a PLANNED fallback: the slack is
    the designed judge for it, so it is a warning — at error it fired on every Gemma 4 load and
    taught operators to ignore the level. A fallback because transformers' own sizing RAISED
    (`error` given) is an error: that is the version-drift signal, not a design limit.
    """
    fields: dict[str, Any] = {
        "architecture": architecture,
        "reason": reason,
        "slack_factor": MEMORY_OVERHEAD_FACTOR,
    }
    if error is not None:
        fields.update(stage=stage, error_type=type(error).__name__, error=str(error)[:300])
        if stage == _STAGE_ENGINE:
            fields["transformers_version"] = _transformers_version()
    log = logger.error if error is not None else logger.warning
    log("transformers_fit_falls_back_to_slack", **fields)


def transformers_fit(
    cache_path: Optional[str],
    quantization: str,
    is_pre_quantized: bool,
    trust_remote_code: bool = False,
) -> Optional[TransformersFit]:
    """Size a checkpoint for the per-card fit; None (logged loudly) to keep the slack.

    Reads TRANSFORMERS_MIN_CONTEXT and TRANSFORMERS_CUDA_CONTEXT_MB when called,
    so both call sites of a load judge it with the settings in force.
    """
    from miserver.core.config import settings

    if not cache_path or AutoConfig is None:
        _fit_falls_back("unknown", "there is no checkpoint config to read")
        return None
    architecture = "unknown"
    stage = _STAGE_ENGINE  # the imports are transformers' private API
    try:
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.quantizers.auto import get_hf_quantizer

        stage = _STAGE_CHECKPOINT
        config = AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
        architecture = _architecture_name(config)
        fit_dtype = resolve_for_config(rule_quantization(quantization, is_pre_quantized), config)
        kv, reason = kv_cache_spec(config, kv_bytes=kv_bytes_for(fit_dtype.name))
        if kv is None:
            _fit_falls_back(architecture, reason)
            return None
        quantization_config = (
            None if is_pre_quantized else _bitsandbytes_config(quantization, fit_dtype.torch_dtype)
        )
        hf_quantizer, config, device_map = get_hf_quantizer(
            config, quantization_config, "sequential", True, {}
        )
        if is_pre_quantized and hf_quantizer is None:
            _fit_falls_back(architecture, "its quantization method has no transformers quantizer")
            return None
        model = _meta_model(config, trust_remote_code, fit_dtype.torch_dtype)
        # Config, class and quantizer all built: from here a failure is transformers'.
        stage = _STAGE_ENGINE
        if hf_quantizer is not None:
            hf_quantizer.preprocess_model(
                model=model,
                dtype=fit_dtype.torch_dtype,
                device_map=device_map,
                checkpoint_files=None,
                use_kernels=False,
            )
        sizes, _ = compute_module_sizes(model, hf_quantizer, only_modules=False)
    except Exception as e:  # noqa: BLE001 - unsized here; the slack judges it
        _fit_falls_back(
            architecture,
            "its model could not be built on the meta device here"
            if stage == _STAGE_CHECKPOINT
            else "transformers' own sizing failed",
            error=e,
            stage=stage,
        )
        return None
    weights_mb = math.ceil(sizes.get("", 0) / (1024 * 1024))
    if weights_mb <= 0:
        _fit_falls_back(architecture, "its model sizes to no weights")
        return None
    min_context = admitted_context(kv, int(settings.TRANSFORMERS_MIN_CONTEXT))
    # What a request needs beside the weights and the KV cache: its prefill's
    # activations and the caching allocator's share, traced from this model
    # (miserver/ml/working_memory.py). Hardware acceptance, 2026-09-14: without it
    # OLMo-2-13B was admitted with 11 MiB to spare and a 3,879-token request ran
    # cuda:0 out of memory.
    try:
        working = size_working_memory(
            model,
            config,
            _decoder_layer_names(model, kv.num_layers),
            min_context,
            "FP16" if is_pre_quantized else quantization,
            architecture,
        )
    except Exception as e:  # noqa: BLE001 - not even an estimate: the slack judges it
        _fit_falls_back(architecture, "its working memory could not be sized", error=e, stage=_STAGE_ENGINE)
        return None
    return TransformersFit(
        architecture=architecture,
        weights_mb=weights_mb,
        kv=kv,
        min_context=min_context,
        context_mb=int(settings.TRANSFORMERS_CUDA_CONTEXT_MB),
        model=model,
        hf_quantizer=hf_quantizer,
        sizes=dict(sizes),
        working=working,
        quantized_bytes=bnb_quantized_bytes_by_module(model, hf_quantizer),
    )


def per_card_fit_refusal(
    fit: TransformersFit,
    cards: list[CardFit],
    detail: str,
    requested: Any,
    gpus: Iterable[GpuInfo],
    placement: Optional[Placement] = None,
    off_gpu_mb: Optional[dict[str, int]] = None,
    mapped_mb_by_device: Optional[dict[str, int]] = None,
) -> InsufficientMemoryError:
    """The refusal of a transformers load that does not fit per card, naming every card."""
    off_gpu_mb = dict(sorted((off_gpu_mb or {}).items()))
    listing = "; ".join(card.describe(fit.min_context) for card in cards) or "no card takes any of it"
    details: dict[str, Any] = {
        "required_mb": sum(card.need_mb for card in cards) + sum(off_gpu_mb.values()),
        "available_mb": sum(card.free_mb for card in cards),
        "short_devices": [f"cuda:{card.index}" for card in cards if not card.fits],
        "per_card": [card.to_dict() for card in cards],
        "architecture": fit.architecture,
        "weights_mb": fit.weights_mb,
        "kv_mb": fit.kv_mb(),
        "min_context_tokens": fit.min_context,
        "model_max_context_tokens": fit.kv.max_context,
        "cuda_context_mb": fit.context_mb,
        "working_memory": fit.working.to_dict() if fit.working is not None else None,
        "requested": requested,
        "gpus": [gpu.to_dict() for gpu in gpus],
        "before_loading": True,
    }
    if off_gpu_mb:
        details["off_gpu"] = sorted(off_gpu_mb)
        details["off_gpu_mb_by_device"] = off_gpu_mb
    if placement is not None:
        details["placement"] = placement.to_dict()
    if mapped_mb_by_device is not None:
        details["mapped_mb_by_device"] = dict(sorted(mapped_mb_by_device.items()))
    return InsufficientMemoryError(
        f"Not enough GPU memory for this {fit.architecture} model with a "
        f"{fit.min_context}-token context on each card it uses: {listing}. {detail}",
        details=details,
    )


#: How many times a split may be re-planned around its KV cache before it is refused.
#: Each pass is one map inference on the meta model (milliseconds). A card's limit
#: only ever falls, so a map never repeats and the search ends on its own; this
#: bounds it anyway. Review round 5, 2026-09-14.
FIT_REBALANCE_MAX_PASSES = 32


def kv_aware_shard_rule(
    fit: TransformersFit, max_memory_factor: float, lowered_mb: Optional[dict[int, int]] = None
) -> ShardRule:
    """How the per-card fit sizes a split: weights, KV cache and a request's working memory against each card's free memory.

    `lowered_mb` holds the limits the rebalance has cut for cards that were
    short; every other card keeps its free memory less its CUDA context and the
    part of a request's working memory every card needs alike — the transient
    peak of the phases it may run and the allocator's share of it — so
    transformers' map does not pack weights into the room a prefill needs. The
    need includes the whole KV cache with the allocator's share of it, and what a
    bitsandbytes load leaves stranded, so Auto takes enough cards for all of it.
    The slack's rule (free less SHARD_RESERVE_MB, need = weights) is kept for
    checkpoints the fit cannot size.
    """
    lowered = dict(lowered_mb or {})
    everything = range(fit.kv.num_layers)
    transient = (
        fit.working.transient_mb(everything, holds_input=True, holds_output=True)
        if fit.working is not None
        else 0
    )
    every_card_mb = fit.context_mb + transient + math.ceil(ALLOCATOR_OVERHEAD_FRACTION * transient)
    kv_mb = fit.kv_mb()
    allocator_kv_mb = math.ceil(ALLOCATOR_OVERHEAD_FRACTION * kv_mb) if fit.working is not None else 0
    return ShardRule(
        need_mb=(
            fit.weights_mb + kv_mb + allocator_kv_mb + bnb_staging_mb(fit.quantized_bytes.values())
        ),
        limit_mb=lambda gpu: lowered.get(gpu.index, max(gpu.free_mb - every_card_mb, 0)),
        max_memory_factor=max_memory_factor,
        fill_in_index_order=True,
    )


def _check_split_fit(
    fit: TransformersFit,
    plan: Callable[[ShardRule], Placement],
    max_memory_factor: float = 1.0,
) -> Placement:
    """A split whose every card holds its weights, its layers' KV cache and its CUDA context — re-planned until it does.

    Each pass plans the split (`plan`, the Auto or "all" planner) under
    kv_aware_shard_rule and computes transformers' own map for it. When every
    card fits, that placement is the answer. When a card is short, its limit is
    cut by its shortfall — doubled while the map does not move on that card —
    and the split is planned again, so layers move to the cards with room.
    Review round 5, 2026-09-14: round 4 refused OLMo-2-13B-shaped splits with
    cuda:0 hundreds of MiB short while cuda:1 had gigabytes spare.

    Deterministic, bounded and never overcommitting: limits only fall, so the
    search cannot cycle; it stops after FIT_REBALANCE_MAX_PASSES; and a placement
    is returned only when transformers' map for exactly that placement fits every
    card. A split that moving layers cannot fix — the cards together are short, or
    a cut would leave a card nothing — is refused with the last on-GPU figures.
    """
    lowered: dict[int, int] = {}
    steps: dict[int, int] = {}
    seen_weights: dict[int, int] = {}
    last_on_gpu: Optional[tuple[Placement, list[CardFit]]] = None
    for attempt in range(1, FIT_REBALANCE_MAX_PASSES + 1):
        placement = plan(kv_aware_shard_rule(fit, max_memory_factor, lowered))
        if not placement.gpu_indices:
            raise shard_refusal(placement, fit.weights_mb, "No GPU has memory to spare for it.")
        layout = fit.layout(placement)
        if layout is None:
            # The map could not be computed here (logged by layout): this split is
            # judged by the slack Decision 7 replaced, and says so. By the slack's OWN
            # plan — each card's free memory less SHARD_RESERVE_MB, times the
            # quantizer's factor — not by this fit's budget (free less the CUDA
            # context), which admitted splits the slack refuses. Review round 5.
            _fit_falls_back(fit.architecture, "the layout of its split could not be worked out here")
            slack = plan(transformers_shard_rule(fit.weights_mb, max_memory_factor=max_memory_factor))
            need = int(fit.weights_mb * MEMORY_OVERHEAD_FACTOR)
            if slack.budget_mb < need:
                raise shard_refusal(
                    slack,
                    need,
                    "Its layout could not be worked out here, so it was judged by the 20% slack. "
                    "A transformers model is never offloaded to the CPU or disk.",
                )
            return slack
        if layout.engine_message is not None and last_on_gpu is None:
            raise _off_gpu_refusal(
                fit.architecture, placement, list(layout.off_gpu), [],
                engine_message=layout.engine_message, before_loading=True,
            )
        if placement.reason == REASON_REQUESTED_ALL and not layout.off_gpu:
            # "all" is honoured or refused, never narrowed. A card the map leaves
            # empty — its budget holds no layer, or a cut left it none — is refused
            # here from the layout, rather than accepted and caught by the preflight.
            unused = [label for label in placement.device_labels if label not in layout.weights_mb]
            if unused:
                raise _split_not_honoured(fit.architecture, placement, unused, layout.weights_mb)
        by_index = {gpu.index: gpu for gpu in placement.gpus}
        cards = [
            fit.card(
                by_index[index],
                layout.weights_mb[label],
                layout.layers.get(label, ()),
                holds_input=label in layout.input_devices,
                holds_output=label in layout.output_devices,
                quantized_bytes=layout.quantized_bytes.get(label, 0),
            )
            for index in placement.gpu_indices
            if (label := f"cuda:{index}") in layout.weights_mb
        ]
        off_gpu_mb = {label: layout.weights_mb.get(label, 0) for label in layout.off_gpu}
        off_gpu = bool(off_gpu_mb) or layout.engine_message is not None
        short = [card for card in cards if not card.fits]
        if not off_gpu and not short:
            logger.info(
                "transformers_fit_split_accepted",
                architecture=fit.architecture,
                per_card=[card.to_dict() for card in cards],
                min_context_tokens=fit.min_context,
                working_memory=fit.working.to_dict() if fit.working is not None else None,
                passes=attempt,
                lowered_limits_mb={f"cuda:{index}": mb for index, mb in sorted(lowered.items())},
            )
            # Each card's working memory travels with the placement to the loaded
            # model, so what attaches later leaves it free (sae_service).
            return replace(
                placement,
                working_mb_by_device=tuple((f"cuda:{card.index}", card.working_mb) for card in cards),
            )

        if off_gpu:
            if last_on_gpu is None:
                where = (
                    f"{sum(off_gpu_mb.values())} MiB would be placed on {', '.join(off_gpu_mb)}, "
                    "and a transformers model is never offloaded. "
                )
                raise per_card_fit_refusal(
                    fit, cards, where + _FIT_REFUSAL_ADVICE, requested=placement.requested,
                    gpus=placement.gpus, placement=placement, off_gpu_mb=off_gpu_mb,
                    mapped_mb_by_device=layout.weights_mb,
                )
            # Moving layers off a short card left the others no room: the cards
            # together are short. The figures are the last split that stayed on them.
            previous, previous_cards = last_on_gpu
            raise _rebalance_refusal(
                fit, previous, previous_cards, attempt,
                "Moving layers off the short card leaves the other cards without room for them.",
            )

        last_on_gpu = (placement, cards)
        limits = dict(placement.limits)
        progress = False
        for card in short:
            if seen_weights.get(card.index) == card.weights_mb:
                step = steps[card.index] * 2  # the map did not move on this card
            else:
                step = card.short_mb
            seen_weights[card.index] = card.weights_mb
            # Recorded whether or not the cut is taken. A card whose cut would leave
            # it nothing keeps its weights while another card is cut, so the next
            # pass doubles ITS step; recorded only on a cut, that read raised
            # KeyError and a load due a refusal with figures failed as a bare 500
            # (Llama-2-7B-32K Q8 at 32,768 tokens on 3,000 / 16,000 MB). Review
            # round 6, 2026-09-14.
            steps[card.index] = step
            cut = limits[card.index] - step
            if cut > 0:
                lowered[card.index] = cut
                progress = True
        if not progress:
            raise _rebalance_refusal(
                fit, placement, cards, attempt,
                "A short card cannot give up any more of the model.",
            )
    previous, previous_cards = last_on_gpu  # type: ignore[misc]
    raise _rebalance_refusal(
        fit, previous, previous_cards, FIT_REBALANCE_MAX_PASSES,
        f"The split did not settle within {FIT_REBALANCE_MAX_PASSES} re-plans.",
    )


_FIT_REFUSAL_ADVICE = (
    "Free memory on the cards, lower TRANSFORMERS_MIN_CONTEXT, choose a smaller "
    "quantization, or serve it as GGUF."
)


def _rebalance_refusal(
    fit: TransformersFit, placement: Placement, cards: list[CardFit], passes: int, why: str
) -> InsufficientMemoryError:
    """The refusal of a split no re-plan fits, with the figures of the last split that stayed on the GPUs."""
    refusal = per_card_fit_refusal(
        fit, cards, f"{why} {_FIT_REFUSAL_ADVICE}", requested=placement.requested,
        gpus=placement.gpus, placement=placement,
    )
    refusal.details["rebalance_passes"] = passes
    return refusal


def decide_transformers_fit(
    fit: TransformersFit,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    max_memory_factor: float = 1.0,
) -> Placement:
    """Where a transformers load goes when every card can be judged on its own.

    Decision 7 (user, 2026-09-14) replaced the 20% slack on the weight estimate
    here. A load is accepted only when each card it uses has room, beside its
    weights, for its CUDA context (TRANSFORMERS_CUDA_CONTEXT_MB) and the KV cache
    of the layers it holds at TRANSFORMERS_MIN_CONTEXT tokens:

      * one card (Auto's choice or a named card): the whole model on that card;
      * a split (Auto's, when no card holds it, or "all"): the layout
        transformers' own device map computes from the plan's `max_memory`.

    The slack grew with the weights, not with what a card needs. On 11,500 and
    23,500 MB free it refused Qwen2.5-14B at FP16, whose map leaves both cards
    room for about 8k tokens, and accepted OLMo-2-13B, whose cuda:0 cannot hold
    an 8k cache — and it split models one card holds (a 7B at FP16 on a card with
    17 GB free: weights 14.5 GB x 1.2 > 17 GB). A split with a short card is
    re-planned with that card's limit cut, so layers move to cards with room
    (review round 5; _check_split_fit); a split no re-plan fits is refused naming
    the short card and its figures.
    """
    inventory = list(gpus)
    wanted = parse_gpu_request(requested)
    if not inventory:
        raise InsufficientMemoryError(
            "No GPU is visible to miServer.",
            details={"required_mb": fit.single_card_mb, "available_mb": 0, "gpus": []},
        )
    everything = range(fit.kv.num_layers)

    if wanted == ALL:

        def plan_all(rule: ShardRule) -> Placement:
            placement = plan_shard(
                inventory, rule, REASON_REQUESTED_ALL, fit.single_card_mb, requested=ALL,
                every_card=True,
            )
            refuse_cards_left_out_of_all(placement, inventory, rule)
            return placement

        return _check_split_fit(fit, plan_all, max_memory_factor)

    if wanted is not None:
        card = find_gpu(inventory, wanted)
        judged = fit.card(card, fit.weights_mb, everything)
        if not judged.fits:
            raise per_card_fit_refusal(
                fit,
                [judged],
                "The requested card is not swapped for another one; choose a different "
                "card or Auto.",
                requested=wanted,
                gpus=inventory,
            )
        return Placement(
            mode=MODE_SINGLE,
            reason=REASON_REQUESTED,
            required_mb=judged.need_mb,
            gpus=tuple(inventory),
            index=card.index,
            requested=wanted,
            working_mb_by_device=((f"cuda:{card.index}", judged.working_mb),),
        )

    # Most free first; on a tie the lower index, so the choice is stable.
    best = max(inventory, key=lambda gpu: (gpu.free_mb, -gpu.index))
    judged = fit.card(best, fit.weights_mb, everything)
    if judged.fits:
        return Placement(
            mode=MODE_SINGLE,
            reason=REASON_MOST_FREE,
            required_mb=judged.need_mb,
            gpus=tuple(inventory),
            index=best.index,
            working_mb_by_device=((f"cuda:{best.index}", judged.working_mb),),
        )
    return _check_split_fit(
        fit,
        lambda rule: plan_shard(inventory, rule, REASON_NO_SINGLE_CARD, fit.single_card_mb),
        max_memory_factor,
    )


def decide_transformers_placement(
    estimated_memory_mb: int,
    quantization: str,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    is_pre_quantized: bool = False,
    pre_quantized_max_memory_factor: float = 1.0,
) -> Placement:
    """Where a transformers load goes, or why it cannot go anywhere.

    Call sites that plan a real load go through `plan_transformers_load`, which
    reads every checkpoint-dependent argument here from the checkpoint itself.

    ONE decision for both checks that run it: the pre-unload check in
    ModelService (against a projection of the cards with the resident model's
    memory given back) and the authoritative check in ModelLoader.load (against
    live memory, after the unload). Two copies of this rule could disagree, and
    the pre-check would then refuse loads the loader accepts or wave through
    loads it refuses.

    A model that fits one card goes on the most-free such card (or the
    requested card, which choose_gpu refuses if it does not fit), so it fits by
    construction. A split is checked against its planned budgets — each card's
    free memory less SHARD_RESERVE_MB, and for bitsandbytes less the 0.9
    transformers applies itself — which are exactly the `max_memory` the load
    passes, so the check and the load cannot disagree about what a card holds.

    EVERY quantization is checked. Q4, Q2 and pre-quantized models used to skip
    the check because bitsandbytes could offload to the CPU; offload is gone
    (operator decision 3), so a skipped check only moved the refusal into the
    load, after the resident model had been unloaded.

    `is_pre_quantized` must be `checkpoint_is_pre_quantized(<the checkpoint>)` at
    BOTH call sites — the reading ModelLoadContext.load acts on — and
    `pre_quantized_max_memory_factor` what that checkpoint's own quantizer
    applies: 1.0 for GPTQ or AWQ, but 0.9 for a checkpoint quantized by
    bitsandbytes or BitNet, which meets the same quantizer class miServer's own Q4/Q8
    load does (review round 2, 2026-09-14). `plan_transformers_load` reads both.

    Q2 on a checkpoint that is not already quantized is REFUSED (review round 1,
    2026-09-14). bitsandbytes has no 2-bit mode, so ModelLoadContext.load gives
    it no quantization config and it loads in bfloat16: 2 bytes a parameter
    against the 0.25 its estimate (memory_utils.BYTES_PER_PARAM) was sized for.
    Planned at 0.25 it went whole onto a card with an eighth of the room it
    needs and ran out of memory mid-load, after the unload. Planned at bf16 it
    would load — under a row label, a size estimate and a UI badge that all say
    2-bit. Neither is honest, so it stops here, before the unload. A
    pre-quantized checkpoint on a Q2 row (BitNet and the like) loads at its own
    precision and is not refused.

    Raises:
        GpuNotFoundError: the requested card is not visible.
        InsufficientMemoryError: the requested card lacks room, no GPU is
            visible, or no split across the cards holds the model.
        UnsupportedQuantizationError: Q2 on a checkpoint that is not pre-quantized.
    """
    refuse_unsupported_quantization(quantization, is_pre_quantized, estimated_memory_mb)
    max_memory_factor = split_max_memory_factor(
        quantization, is_pre_quantized, pre_quantized_max_memory_factor
    )
    placement = choose_gpu(
        estimated_memory_mb,
        requested=requested,
        gpus=gpus,
        shard=transformers_shard_rule(estimated_memory_mb, max_memory_factor=max_memory_factor),
    )
    if placement.is_shard and placement.required_mb > 0 and placement.budget_mb < estimated_memory_mb:
        raise shard_refusal(
            placement,
            estimated_memory_mb,
            "No single GPU holds it either. A transformers model is never "
            "offloaded to the CPU or disk: free memory on the cards, choose a "
            "smaller quantization, or serve it as GGUF.",
        )
    if placement.is_shard and not placement.gpu_indices:
        raise shard_refusal(
            placement,
            estimated_memory_mb,
            "No GPU has memory to spare for a model of unknown size.",
        )
    return placement


def plan_transformers_load(
    estimated_memory_mb: int,
    quantization: str,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    cache_path: Optional[str],
    is_pre_quantized: bool = False,
    trust_remote_code: bool = False,
) -> Placement:
    """`decide_transformers_placement` for a real checkpoint, with what it needs read from it.

    THE entry point for both checks that plan a transformers load — the
    pre-unload check in ModelService and the authoritative one in
    ModelLoader.load — so they read the checkpoint the same way. Three readings
    go into the decision: whether it ships its own quantization
    (`checkpoint_is_pre_quantized`), the `max_memory` factor that quantization's
    transformers quantizer applies (`pre_quantized_max_memory_factor`), and the
    memory it is sized at (`transformers_estimate_mb`). Round 1 made the two
    call sites share the first; the other two would otherwise have needed that
    care twice more.

    `cache_path` must be the resolved path the load opens
    (ModelService.resolve_cache_path). `is_pre_quantized` lets a caller that
    already knows say so; the checkpoint is read either way.

    Fit is judged PER CARD (Decision 7, 2026-09-14; decide_transformers_fit):
    the checkpoint is sized as it loads and each card must hold its weights, its
    CUDA context and its layers' KV cache at TRANSFORMERS_MIN_CONTEXT. Only a
    checkpoint that cannot be sized that way — its KV cache not derivable from
    its config, or its model not buildable on the meta device — is judged by the
    20% slack (decide_transformers_placement), and that is logged naming the
    architecture (transformers_fit_falls_back_to_slack): a warning for a design
    limit, an error when transformers' sizing raised.
    """
    pre_quantization = checkpoint_quantization_config(cache_path)
    pre_quantized = is_pre_quantized or pre_quantization is not None
    refuse_unsupported_quantization(quantization, pre_quantized, estimated_memory_mb)
    fit = transformers_fit(
        cache_path, quantization, pre_quantized, trust_remote_code=trust_remote_code
    )
    if fit is not None:
        return decide_transformers_fit(
            fit,
            requested=requested,
            gpus=gpus,
            max_memory_factor=split_max_memory_factor(
                quantization, pre_quantized, pre_quantized_max_memory_factor(pre_quantization)
            ),
        )
    return decide_transformers_placement(
        transformers_estimate_mb(
            estimated_memory_mb, cache_path, pre_quantization, trust_remote_code=trust_remote_code
        ),
        quantization,
        requested=requested,
        gpus=gpus,
        is_pre_quantized=pre_quantized,
        pre_quantized_max_memory_factor=pre_quantized_max_memory_factor(pre_quantization),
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
