"""Test rig for the 056 inference/reporting/capture tests, over the REAL barrier modules.

Nothing here replaces a module. It instruments the live singletons so a test can read what production did:
- `LEDGER` (the real `barrier_steer_ledger.LEDGER`): `open` is wrapped to record each call's arguments in
  `open_calls`; the real `open` still runs and the real `opens` counter is read.
- `RUNTIME` (the real `barrier_steer_runtime.RUNTIME`): `pin_last` / `after_request` are wrapped to count and record,
  then call the real methods. `armed_snapshot` / `any_armed` answer from `RUNTIME.armed` — the ONE seam: the real one reads
  installed compositions, which would install a real steering hook on the toy model and change its text.
- `SCOPE`: a spy around the REAL `barrier_steer_arming.scoped_probe_ids` (the one scope read at dispatch); `arm()` sets the real arming state (`_ARMED`,
  `_ACTIVE_SCOPE`) so the real scope rule decides. `SCOPE.value = False` clears the active profile (out of scope).
- `FakeBarrierHook`: a forward hook that folds one position per forward into the REAL ledger via `accumulate` and
  `add_time`, gated by the real `scope_open()` and the real `barrier_steer_hooker.is_suppressed()`.

`install()` / `reset()` are called by the tests' autouse fixtures; `reset()` removes every instrument.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from miserver.ml import barrier_steer_hooker
from miserver.services import barrier_steer_arming as arming
from miserver.services.barrier_steer_ledger import LEDGER, BarrierMember, BarrierRequestSnapshot
from miserver.services.barrier_steer_runtime import RUNTIME, ArmedBarrier

__all__ = ["LEDGER", "RUNTIME", "SCOPE", "ArmedBarrier", "BarrierMember", "BarrierRequestSnapshot",
           "FakeBarrierHook", "arm", "install", "reset"]

_REAL_SCOPED = arming.scoped_probe_ids
_REAL_OPEN = type(LEDGER).open
_REAL_PIN = type(RUNTIME).pin_last
_REAL_AFTER = type(RUNTIME).after_request


class _Scope:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    @property
    def value(self) -> bool:
        return arming._ACTIVE_SCOPE is not None

    @value.setter
    def value(self, on: bool) -> None:
        arming._ACTIVE_SCOPE = (arming.ActiveScope(profile_id="pf_rig", name="rig",
                                                    barrier_ids=frozenset(arming._ARMED)) if on else None)

    def __call__(self, request: Any = None, now: Any = None) -> frozenset[str]:
        self.calls.append(request)
        return _REAL_SCOPED(request, now)


SCOPE = _Scope()


def install() -> None:
    LEDGER.open_calls = []  # type: ignore[attr-defined]

    def _open(*, in_scope: bool, armed: tuple, n_prompt: int | None, comparison: str | None = None) -> None:
        LEDGER.open_calls.append({"in_scope": in_scope, "armed": tuple(armed), "n_prompt": n_prompt})  # type: ignore[attr-defined]
        _REAL_OPEN(LEDGER, in_scope=in_scope, armed=armed, n_prompt=n_prompt, comparison=comparison)

    def _pin() -> bool:
        RUNTIME.pins += 1  # type: ignore[attr-defined]
        return _REAL_PIN(RUNTIME)

    def _after(snapshot: Any) -> list[int]:
        RUNTIME.after.append(snapshot)  # type: ignore[attr-defined]
        return _REAL_AFTER(RUNTIME, snapshot)

    LEDGER.open = _open  # type: ignore[method-assign]
    RUNTIME.armed = []  # type: ignore[attr-defined]
    RUNTIME.pins = 0  # type: ignore[attr-defined]
    RUNTIME.after = []  # type: ignore[attr-defined]
    RUNTIME.armed_snapshot = lambda: tuple(RUNTIME.armed)  # type: ignore[attr-defined,method-assign]
    RUNTIME.any_armed = lambda: bool(RUNTIME.armed)  # type: ignore[attr-defined,method-assign]
    RUNTIME.pin_last = _pin  # type: ignore[method-assign]
    RUNTIME.after_request = _after  # type: ignore[method-assign]
    SCOPE.calls = []
    arming.scoped_probe_ids = SCOPE  # type: ignore[assignment]


def reset() -> None:
    LEDGER.close()
    LEDGER.opens = 0
    for name in ("open", "open_calls"):
        LEDGER.__dict__.pop(name, None)
    for name in ("armed", "pins", "after", "armed_snapshot", "any_armed", "pin_last", "after_request"):
        RUNTIME.__dict__.pop(name, None)
    RUNTIME._ms_per_position.clear()  # type: ignore[attr-defined]
    arming.scoped_probe_ids = _REAL_SCOPED
    arming.reset_for_tests()
    SCOPE.calls = []


def arm(pid: str, layer: int = 0, alpha: float = 0.05, merge: str = "lse", *, in_scope: bool = True) -> None:
    """Arm one barrier in the runtime snapshot AND the real arming state, with an active profile naming it."""
    RUNTIME.armed = [ArmedBarrier(probe_id=pid, layer=layer, alpha=alpha, merge_rule=merge)]  # type: ignore[attr-defined]
    arming._ARMED[pid] = arming.ArmEntry(probe_id=pid, name=pid, layer=layer, alpha=alpha, kappa=100.0, delta=0.0,
                                         merge_rule=merge, k=1, head=None)
    SCOPE.value = in_scope


class FakeBarrierHook:
    """Records one position per forward into the real ledger while its scope is open and the thread is not
    suppressed. `violate`: generated positions (0-based; the prefill's last prompt position is -1) at which it
    reports B < 0 and a step; `fail_at`: the position at which it fails like the real hook under fail mode `refuse`
    (records the failure, raises `BarrierSteerFailedError`). It never changes the hidden state."""

    def __init__(self, model: Any, layer: int = 0, violate: tuple[int, ...] = (), fail_at: int | None = None) -> None:
        self.fail_at = fail_at
        self.layer = layer
        self.violate = set(violate)
        self.calls = 0
        self._pos = -1
        self.handle = model.model.layers[layer].register_forward_hook(self._hook)

    def _hook(self, _module: Any, _inp: Any, out: Any) -> None:
        if not LEDGER.scope_open() or barrier_steer_hooker.is_suppressed():
            return
        self.calls += 1
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] > 1:
            self._pos = -1
        pos = self._pos
        self._pos += 1
        if pos == self.fail_at:  # the real hook's `_fail` under fail mode `refuse`: record, then raise
            from miserver.core.errors import BarrierSteerFailedError

            LEDGER.fail(self.layer, "nonfinite")
            raise BarrierSteerFailedError("barrier steering failed for this request",
                                          details={"layer": self.layer, "code": "nonfinite"})
        hit = pos in self.violate
        rows = int(hidden.shape[0])
        flag = torch.full((rows,), hit, dtype=torch.bool)
        step = SimpleNamespace(B=torch.full((rows,), -0.25 if hit else 0.5), violated=flag, steered=flag,
                               degenerate=torch.zeros(rows, dtype=torch.bool),
                               nonfinite=torch.zeros(rows, dtype=torch.bool), kkt=torch.zeros(rows))
        LEDGER.accumulate(self.layer, step, b_after=torch.full((rows,), 0.0 if hit else 0.5),
                          step_norm=torch.full((rows,), 0.125 if hit else 0.0), position=pos)
        LEDGER.add_time(self.layer, 1.0)

    def remove(self) -> None:
        self.handle.remove()
