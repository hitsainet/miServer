"""Per-layer read hooks, shared by every reader of a layer (ENH-016 047, FR-047.10; FTDD §6.2, FTID §3.1).

Two kinds of reader read a decoder layer's residual during a served request: armed **probes** (Feature 24) and
armed J-Lens **watchlists** (047). Both read through the same hook, `ProbeHooker` (`ml/probe_hooker.py`): PREPENDED,
so they read the pre-steering residual, and returning `None`, so the model's output is untouched. This module owns
those hooks; `ProbeRuntimeState` and `JLensWatchState` own only what they score.

**One hook per layer, whoever reads it.** A layer one probe already hooks gains no second hook when a watchlist arms
on it; the last subscriber to leave removes the hook. Installing one hook per subscriber would multiply the per-pass
dispatch cost by the number of readers (M16).

**Every unload removes every handle** (`clear`, called from `model_loader.unload`). The handles are forward hooks on
THAT model's modules and are keyed by layer number alone: a handle left behind makes a later subscribe on the same
layer of a reloaded model install nothing, so the reader is "armed" and never reads (M17; the 2026-10-04 probe
defect, now for both kinds).

**Dispatch reads the open request context once per pass** and hands the hidden states to the probe side and to the
watch side, each guarded on its own, so a watch failure never loses a probe's observation and the reverse.

The subscriber sets are copy-on-write frozensets: `dispatch` runs on the generation thread while an arm or a disarm
may run on another, and iterating a set that another thread mutates raises.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import torch
from torch.utils.hooks import RemovableHandle

from miserver.ml.probe_hooker import ProbeHooker

logger = logging.getLogger(__name__)

#: The reader kinds. A subscriber is `(kind, key)`: `("probe", probe_id)` or `("jlens_watch", watchlist_id)`.
PROBE = "probe"
JLENS_WATCH = "jlens_watch"
KINDS = (PROBE, JLENS_WATCH)


def _guarded(kind: str, layer: int, fn: Callable[..., Any], *args: Any) -> None:
    """Run one reader's observation; a failure is logged by class and never reaches the other reader."""
    try:
        fn(*args)
    except Exception as exc:  # an observer never breaks the other observer, nor generation
        logger.warning("layer_reader_failed kind=%s layer=%s error=%s", kind, layer, type(exc).__name__)


class LayerReaders:
    """Process-wide owner of the per-layer read hooks. Singleton (the `ProbeRuntimeState` lock pattern)."""

    _instance: Optional["LayerReaders"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "LayerReaders":
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._handles = {}
                instance._subs = {}
                instance._hooker = ProbeHooker()
                instance._mutex = threading.RLock()
                cls._instance = instance
        return cls._instance

    # --- subscription ---------------------------------------------------------------------------------------------

    def subscribe(self, model: Any, layer: int, kind: str, key: str) -> None:
        """Add `(kind, key)` as a reader of `layer`, installing the layer's one hook if it has none."""
        if kind not in KINDS:
            raise ValueError(f"unknown reader kind {kind!r}")
        layer = int(layer)
        with self._mutex:
            if layer not in self._handles:
                # Installed BEFORE the subscriber is visible: a failed install leaves nothing subscribed.
                self._handles[layer] = self._hooker.install(
                    model, layer, lambda hidden, _layer=layer: self.dispatch(_layer, hidden)
                )
                logger.info("layer_reader_hooked layer=%s kind=%s", layer, kind)
            self._subs[layer] = frozenset(self._subs.get(layer, frozenset()) | {(kind, str(key))})

    def unsubscribe(self, layer: int, kind: str, key: str) -> bool:
        """Remove one reader; the layer's hook goes with its last reader. False when it was not subscribed."""
        layer = int(layer)
        with self._mutex:
            subs = self._subs.get(layer, frozenset())
            entry = (kind, str(key))
            if entry not in subs:
                return False
            remaining = subs - {entry}
            if remaining:
                self._subs[layer] = frozenset(remaining)
            else:
                self._subs.pop(layer, None)
                self._remove_handle(layer)
            return True

    def clear(self, reason: str) -> dict[str, list[str]]:
        """Remove EVERY handle and every subscription, whatever its kind (an unload). Returns the keys by kind.

        Each registry's `disarm_all` removes only what it subscribed; this is what removes anything else (a
        subscription its registry no longer holds), so no handle can outlive the model it hooks.
        """
        with self._mutex:
            by_kind: dict[str, list[str]] = {}
            for layer in sorted(self._subs):
                for kind, key in sorted(self._subs[layer]):
                    keys = by_kind.setdefault(kind, [])
                    if key not in keys:
                        keys.append(key)
            self._subs.clear()
            for layer in list(self._handles):
                self._remove_handle(layer)
        if by_kind:
            logger.info("layer_readers_cleared reason=%s %s", reason,
                        " ".join(f"{k}={len(v)}" for k, v in sorted(by_kind.items())))
        return by_kind

    def _remove_handle(self, layer: int) -> None:
        handle: Optional[RemovableHandle] = self._handles.pop(layer, None)
        if handle is not None:
            self._hooker.remove(handle)
            logger.info("layer_reader_unhooked layer=%s", layer)

    # --- reads ----------------------------------------------------------------------------------------------------

    def handles(self) -> dict[int, Any]:
        """The installed hooks by layer (a copy)."""
        with self._mutex:
            return dict(self._handles)

    def subscribers(self, layer: int) -> frozenset:
        return self._subs.get(int(layer), frozenset())

    def kinds_at(self, layer: int) -> set[str]:
        return {kind for kind, _ in self._subs.get(int(layer), frozenset())}

    def layers(self, kind: Optional[str] = None) -> set[int]:
        return {layer for layer, subs in self._subs.items() if kind is None or any(s[0] == kind for s in subs)}

    # --- the hook's callback --------------------------------------------------------------------------------------

    def dispatch(self, layer: int, hidden: torch.Tensor) -> None:
        """One forward pass's hidden states at `layer`, handed to each kind that reads it.

        The probe side goes through `ProbeRuntimeState._on_activations` (looked up per call, as before), the watch
        side through the open request context's `watch`. Both are guarded separately.
        """
        kinds = self.kinds_at(layer)
        if not kinds:
            return
        from miserver.services.probe_runtime import ProbeRuntimeState

        state = ProbeRuntimeState()
        if PROBE in kinds:
            _guarded(PROBE, layer, state._on_activations, layer, hidden)
        if JLENS_WATCH in kinds:
            context = state.current_request()
            watch = getattr(context, "watch", None) if context is not None else None
            if watch is not None:
                _guarded(JLENS_WATCH, layer, watch.observe, layer, hidden)

    # --- tests ----------------------------------------------------------------------------------------------------

    @classmethod
    def reset_for_tests(cls) -> None:
        with cls._lock:
            if cls._instance is not None:
                cls._instance.clear("reset_for_tests")
            cls._instance = None
