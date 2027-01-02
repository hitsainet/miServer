"""The loaded-model record and its process-wide singleton state (moved from model_loader.py, A29; model_loader re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from miserver.core.errors import ModelBusyError


class _Origin:
    """Reads `miserver.ml.model_loader` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.ml.model_loader"), name)


_ml = _Origin()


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
    #: 055 FTDD §6.5a: the model's stored tensor bytes (`checkpoint_store.tensor_bytes`, each tied tensor once);
    #: 0 when not measured (llama.cpp, or a failure). The probe-head ceiling's `served_model` source.
    parameter_bytes: int = 0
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
        if _ml.torch.cuda.is_initialized():
            _ml.torch.cuda.empty_cache()
        return
    before: dict[int, tuple[int, int]] = {}
    for index in indices:
        before[index] = _ml.torch.cuda.mem_get_info(index)

    for index in indices:
        # Ensure all async CUDA operations on this card are complete.
        _ml.torch.cuda.synchronize(index)

    # GC first: Python must release bitsandbytes objects (which hold raw CUDA
    # allocations via cudaMalloc) before empty_cache can reclaim them.
    # Multiple passes handle circular references.
    gc.collect()
    gc.collect()

    # Now release PyTorch's cached memory blocks (every device's allocator).
    _ml.torch.cuda.empty_cache()

    # Release any IPC handles
    _ml.torch.cuda.ipc_collect()

    # Final GC pass for anything freed by empty_cache
    gc.collect()

    for index in indices:
        # reset_peak_memory_stats is safe and clears internal bookkeeping.
        _ml.torch.cuda.reset_peak_memory_stats(index)

    for index in indices:
        free_before, total = before[index]
        free_after, _ = _ml.torch.cuda.mem_get_info(index)
        used_before = (total - free_before) / (1024 * 1024)
        used_after = (total - free_after) / (1024 * 1024)
        # Allocated vs reserved is what tells a live reference (allocated stays high) from memory
        # the allocator could not hand back (reserved stays high). This line once reported
        # "freed 10 MB" for a 17 GB model and could not say which.
        _ml.logger.info(
            "gpu_memory_cleanup",
            device=f"cuda:{index}",
            used_before_mb=int(used_before),
            used_after_mb=int(used_after),
            freed_mb=int(used_before - used_after),
            torch_allocated_mb=int(_ml.torch.cuda.memory_allocated(index) / (1024 * 1024)),
            torch_reserved_mb=int(_ml.torch.cuda.memory_reserved(index) / (1024 * 1024)),
        )


def _reset_jlens_ledger() -> None:
    """A load or unload ends every J-Lens run on the old weights: the write ledger starts empty (2026-12-22 defect).

    056 task 5.5a: the barrier ledger too — a barrier run on the old weights is never reported against the new ones.
    """
    from miserver.services.jlens_write_ledger import LEDGER

    LEDGER.reset()
    from miserver.services.barrier_steer_ledger import LEDGER as BARRIER_LEDGER

    BARRIER_LEDGER.close()


#: How long an unload waits for reads of the model made without a slot (`reading`). No new one starts meanwhile, and the
#: longest measured was under a second: this is a stop for a read that hangs.
_READERS_TIMEOUT_S = 60.0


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
                    cls._instance._readers = 0
                    cls._instance._depth = threading.local()
                    cls._instance._closing = False
                    cls._instance._reading = threading.Condition()
        return cls._instance

    @contextmanager
    def reading(self) -> Iterator[LoadedModel]:
        """Keep the loaded model open while the block runs. For native reads made without a slot.

        An unload waits for slots alone, and `Llama.close()` frees the vocabulary: tokenizing a prompt or parsing a
        grammar on it then ends the whole process (058 review: a token count during an unload). May be nested: a
        thread that reads already may read again while an unload waits, and no other may start.

        Raises:
            ModelBusyError: no model is loaded, or an unload waits to close it.
        """
        depth = getattr(self._depth, "value", 0)
        with self._reading:
            model = self._loaded
            if model is None or (self._closing and not depth):
                raise ModelBusyError("The model was unloaded while this request was being prepared. Try again once a "
                                     "model is loaded.", details={"unloading": True})
            self._readers += 1
        self._depth.value = depth + 1
        try:
            yield model
        finally:
            self._depth.value = depth
            with self._reading:
                self._readers -= 1
                self._reading.notify_all()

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
        from miserver.services.resident_identity import mark_served_weights_changed

        mark_served_weights_changed("model_load")
        _reset_jlens_ledger()

    def clear(self) -> None:
        """Clear the currently loaded model and free GPU memory.

        A CHOKEPOINT for the resident parameter set (Features 31-33): with a model resident,
        the base epoch advances and the base-replaced callbacks run BEFORE any weight is moved
        or freed, with no lock held. A raising callback aborts the unload with the model
        intact (callers' error paths are unchanged: an unload that raises leaves it resident).
        This runs in the unload worker's executor thread; callbacks must be thread-safe.

        Raises:
            ModelBusyError: a read of the model did not end in time. The model stays: closing it then would end the
                process.
        """
        from miserver.services.resident_identity import (
            begin_chokepoint_replacement,
            log_identity_change,
        )

        resident = self._loaded
        with self._reading:
            # Before the wait, or requests that overlap would keep the count above zero for good.
            self._closing = True
        try:
            with self._reading:
                if not self._reading.wait_for(lambda: self._readers == 0, _READERS_TIMEOUT_S):
                    _ml.logger.error("model_unload_gave_up", readers=self._readers, waited_s=_READERS_TIMEOUT_S)
                    self._unloading = False
                    raise ModelBusyError("The model is still being read, so it was not unloaded. Try again.")
            if resident is not None:
                begin_chokepoint_replacement("model_unload", resident.model_id)
            self._close()
        finally:
            with self._reading:
                self._closing = False
        if resident is not None:
            log_identity_change(resident, None, "model_unload")

    def _close(self) -> None:
        """Free the model and empty the slot. Only `clear` calls this: nothing reads the model any more."""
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
                                _ml.logger.warning("engine_close_failed", error=str(e))
                        try:
                            self._loaded.model.to("cpu")
                        except Exception:
                            pass
                        del self._loaded.model
                    if self._loaded.tokenizer is not None:
                        del self._loaded.tokenizer
                except Exception as e:
                    _ml.logger.warning("error_clearing_model", error=str(e))
                finally:
                    self._loaded = None
                    from miserver.services.resident_identity import clear_loaded_at

                    clear_loaded_at()
                    _reset_jlens_ledger()

            try:
                if _ml.torch.cuda.is_available():
                    _release_cuda_memory(gpu_indices)
            except ImportError:
                gc.collect()


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ENGINE_LLAMACPP",
    "ENGINE_TRANSFORMERS",
    "LoadedModel",
    "LoadedModelState",
    "torch_touched_indices",
]
