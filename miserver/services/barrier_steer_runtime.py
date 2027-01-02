"""The barrier steering runtime (056 FTDD §6.4–6.5, FTID §3.5): which compositions are installed where, their hook
handles, the inert flag, the last-hook ordering, and the breaker.

Process-wide singleton (`RUNTIME`, also `BarrierSteerRuntime.instance()`). `install`/`rebuild`/`remove` run under the
caller's `hold_admission()` (the arming service's), so no forward is in flight while a handle changes.

- **Ordering.** `pin_last()` runs at every non-holder admission and moves each barrier hook to the END of its module's
  `_forward_hooks` (an SAE attach or J-Lens activation after the barrier appended after it). It never raises; the
  hook's own check fails the request `not_last` if the order is still wrong.
- **Inert before removal.** `remove()` sets the inert flag first, so a forward racing the removal is identity.
- **Breaker.** `after_request(snapshot)`: per armed layer that evaluated positions or failed, a failed or non-finite
  request counts one, a clean one resets the count; at the composition's `breaker_failures` the registered callback
  (`set_breaker_callback(fn(layer, probe_ids))`, the arming service's disarm-or-alert) is called once and the count
  resets. The callback never runs inside the admission slot; it is the arming service's job to schedule its disarm.
- **Cost.** `observed_ms_per_position()`: host milliseconds per evaluated position over the last 100 requests.

Tests: `tests/unit/services/test_barrier_steer_runtime.py`, `tests/unit/services/test_barrier_steer_order.py`.
"""

from __future__ import annotations

import collections
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

from torch import nn

from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.ml.barrier_steer_hooker import Composition, make_hook
from miserver.ml.layer_resolution import layer_device, reset_dynamo_for_hook_change
from miserver.services.barrier_steer_ledger import (
    LEDGER,
    BarrierRequestSnapshot,
    BarrierSteerLedger,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArmedBarrier:
    probe_id: str
    layer: int
    alpha: float
    merge_rule: str


@dataclass
class _Installed:
    composition: Composition
    module: nn.Module
    handle: Any
    inert: bool = False
    breaker_count: int = 0


def build_composition(model: nn.Module, layer: int, heads: Iterable[tuple[str, BarrierProbeHead, float]], *,
                      merge_rule: str, qp_iters: int, fail_mode: str, breaker_failures: int,
                      kappa: float | None = None, delta: float | None = None) -> Composition:
    """The composition for `layer` with every head placed on LAYER ℓ's DEVICE (its module's parameters, FR-056.19a:
    a split model computes the barrier where the residual lives). κ and δ default to the first head's (the arming
    gate refuses a mismatch before this is called); α is the minimum."""
    items = list(heads)
    if not items:
        raise ValueError("a composition needs at least one head")
    device = layer_device(model, layer)
    placed = tuple((pid, head.to(device=device)) for pid, head, _ in items)
    alphas = tuple(float(a) for _, _, a in items)
    first = items[0][1]
    return Composition(
        layer=int(layer), heads=placed,
        kappa=float(first.kappa if kappa is None else kappa), delta=float(first.delta if delta is None else delta),
        merge_rule=merge_rule, alpha=min(alphas), qp_iters=int(qp_iters), fail_mode=fail_mode,
        breaker_failures=int(breaker_failures), alphas=alphas,
    )


class BarrierSteerRuntime:
    _instance: BarrierSteerRuntime | None = None

    def __init__(self, ledger: BarrierSteerLedger | None = None) -> None:
        self._lock = threading.RLock()
        self._ledger = ledger or LEDGER
        self._layers: dict[int, _Installed] = {}
        self._breaker_callback: Callable[[int, tuple[str, ...]], Any] | None = None
        self._ms_per_position: collections.deque[float] = collections.deque(maxlen=100)

    @classmethod
    def instance(cls) -> BarrierSteerRuntime:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── install / rebuild / remove (caller holds admission) ───────────────────────────────────

    def install(self, layer: int, composition: Composition, module: nn.Module) -> Any:
        """Install `composition` at `layer` on `module` (replacing any composition there) and return the handle."""
        layer = int(layer)
        if composition.layer != layer:
            raise ValueError(f"composition is for layer {composition.layer}, not {layer}")
        with self._lock:
            old = self._layers.get(layer)
            if old is not None:
                self._detach(old)
            entry = _Installed(composition=composition, module=module, handle=None)
            self._layers[layer] = entry
            try:
                entry.handle = make_hook(module, layer, self, self._ledger)
            except Exception:
                self._layers.pop(layer, None)
                raise
        logger.info("barrier_steer_hook_installed layer=%s probe_ids=%s merge_rule=%s alpha=%s",
                    layer, ",".join(composition.probe_ids), composition.merge_rule, composition.alpha)
        return entry.handle

    def rebuild(self, layer: int, composition: Composition | None) -> None:
        """Swap the layer's composition in place (the handle and its position stay); None removes the layer."""
        layer = int(layer)
        if composition is None:
            self.remove(layer)
            return
        with self._lock:
            entry = self._layers.get(layer)
            if entry is None:
                raise KeyError(f"no barrier is installed at layer {layer}")
            entry.composition = composition
            entry.breaker_count = 0

    def _detach(self, entry: _Installed) -> None:
        entry.inert = True
        if entry.handle is not None:
            entry.handle.remove()
        reset_dynamo_for_hook_change()

    def remove(self, layer: int) -> bool:
        with self._lock:
            entry = self._layers.pop(int(layer), None)
            if entry is None:
                return False
            self._detach(entry)
        logger.info("barrier_steer_hook_removed layer=%s", layer)
        return True

    def remove_all(self, reason: str) -> int:
        with self._lock:
            layers = list(self._layers)
            for layer in layers:
                self._detach(self._layers.pop(layer))
        if layers:
            logger.info("barrier_steer_hooks_removed count=%s reason=%s", len(layers), reason)
        return len(layers)

    # ── reads (the hook calls `composition` and `inert` per forward: dict lookups only) ───────

    def composition(self, layer: int) -> Composition | None:
        entry = self._layers.get(layer)
        return None if entry is None else entry.composition

    def inert(self, layer: int) -> bool:
        entry = self._layers.get(layer)
        return entry is None or entry.inert

    def any_armed(self) -> bool:
        return bool(self._layers)

    def layers(self) -> list[int]:
        return sorted(self._layers)

    def armed_snapshot(self) -> tuple[ArmedBarrier, ...]:
        with self._lock:
            out: list[ArmedBarrier] = []
            for layer in sorted(self._layers):
                comp = self._layers[layer].composition
                alphas = comp.alphas or (comp.alpha,) * len(comp.heads)
                out.extend(ArmedBarrier(pid, layer, float(a), comp.merge_rule)
                           for (pid, _), a in zip(comp.heads, alphas, strict=True))
            return tuple(out)

    def installed_order(self, layer: int) -> list[int]:
        """The hook ids of layer ℓ's module in execution order (the order tests read this)."""
        entry = self._layers.get(int(layer))
        return [] if entry is None else list(entry.module._forward_hooks)

    def handle_id(self, layer: int) -> int | None:
        entry = self._layers.get(int(layer))
        return None if entry is None or entry.handle is None else int(entry.handle.id)

    # ── ordering ──────────────────────────────────────────────────────────────────────────────

    def pin_last(self) -> bool:
        """Move every barrier hook to the end of its module's forward hooks. True when anything moved. Never raises."""
        moved = False
        try:
            with self._lock:
                for entry in self._layers.values():
                    hooks = entry.module._forward_hooks
                    hid = entry.handle.id if entry.handle is not None else None
                    if hid is None or hid not in hooks:
                        continue
                    if next(reversed(hooks)) != hid:
                        hooks.move_to_end(hid)  # type: ignore[attr-defined]  # an OrderedDict at runtime
                        moved = True
            if moved:
                reset_dynamo_for_hook_change()
        except Exception as exc:  # noqa: BLE001 - the in-hook check fails the request loudly instead
            logger.error("barrier_steer_pin_last_failed error=%s", type(exc).__name__)
        return moved

    # ── after a request ───────────────────────────────────────────────────────────────────────

    def set_breaker_callback(self, fn: Callable[[int, tuple[str, ...]], Any] | None) -> None:
        self._breaker_callback = fn

    def after_request(self, snapshot: BarrierRequestSnapshot | None) -> list[int]:
        """Breaker counting from one request's snapshot. Returns the layers whose breaker tripped."""
        if snapshot is None:
            return []
        if snapshot.positions > 0:
            self._ms_per_position.append(snapshot.elapsed_ms / snapshot.positions)
        tripped: list[tuple[int, tuple[str, ...]]] = []
        with self._lock:
            for member in snapshot.members:
                entry = self._layers.get(member.layer)
                if entry is None or (member.evaluated == 0 and not member.failed):
                    continue
                if member.failed or member.nonfinite > 0:
                    entry.breaker_count += 1
                else:
                    entry.breaker_count = 0
                if entry.breaker_count >= entry.composition.breaker_failures:
                    entry.breaker_count = 0
                    tripped.append((member.layer, entry.composition.probe_ids))
        for layer, probe_ids in tripped:
            logger.error("barrier_steer_breaker_tripped layer=%s probe_ids=%s", layer, ",".join(probe_ids))
            if self._breaker_callback is not None:
                try:
                    self._breaker_callback(layer, probe_ids)
                except Exception as exc:  # noqa: BLE001 - a breaker callback must not break the request's close
                    logger.error("barrier_steer_breaker_callback_failed layer=%s error=%s", layer,
                                 type(exc).__name__)
        return [layer for layer, _ in tripped]

    def observed_ms_per_position(self) -> float | None:
        if not self._ms_per_position:
            return None
        return sum(self._ms_per_position) / len(self._ms_per_position)

    def with_composition(self, layer: int, **changes: Any) -> Composition | None:
        """A copy of the layer's composition with `changes` (e.g. new settings for a rebuild)."""
        comp = self.composition(layer)
        return None if comp is None else replace(comp, **changes)


RUNTIME = BarrierSteerRuntime.instance()

__all__ = ["RUNTIME", "ArmedBarrier", "BarrierSteerRuntime", "build_composition"]
