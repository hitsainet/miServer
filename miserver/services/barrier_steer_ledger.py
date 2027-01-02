"""The per-request ledger of barrier steering (056 FTDD §6.6, FTID §3.4, IC-056-1).

One process-wide ledger (`LEDGER`) under a `threading.Lock`: hooks run in the forward's worker thread, admission is
one slot, and routing is serial while a barrier is armed. Separate from the J-Lens ledger so the two features'
failures stay apart (BRD A3).

- `open(in_scope, armed, n_prompt)` at dispatch; `close()` in `_admit`'s `finally` (drops every `prev` tensor).
  A hook called with no open scope is identity (the weights holder, parity, capacity, anything bypassing dispatch).
- `armed` is the barriers that ACT on the request: the dispatch passes only those the active profile names (D28).
  `acting()` answers their ids and each hook narrows its layer's composition to them, so an armed barrier the profile
  does not name neither steers nor is reported, even beside one it does (056 review r2, R2-1).
- Counters live ON THE LAYER'S DEVICE as tensors (no host read in the hook); `snapshot()` stacks them per device and
  copies ONCE per device, then caches the answer until the next `open`/`close` (the header, the body object and the
  results read one copy).
- `fail(layer, code)` records the first code per layer per request and answers True only that first time (the hook
  logs then); `failed(layer)` makes the hook identity for the rest of the request.
- Violated positions (for D38 capture) are generated-position indices: 0 is the last prompt position (the state that
  chooses the first reply token), 1 the first generated token's position, and so on.

Tests: `tests/unit/services/test_barrier_steer_ledger.py`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class BarrierMember:
    """One armed layer's account of one request (one member of the header / body object / results)."""

    probe_ids: tuple[str, ...]
    layer: int
    alpha: float
    merge_rule: str
    evaluated: int = 0
    violated: int = 0
    steered: int = 0
    grad_degenerate: int = 0
    nonfinite: int = 0
    b_min_before: float | None = None
    b_min_after: float | None = None
    max_step_norm: float | None = None
    qp_kkt_max: float | None = None
    failed: bool = False
    failure: str | None = None
    violated_positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class BarrierRequestSnapshot:
    members: tuple[BarrierMember, ...]
    comparison: str | None = None
    #: Host wall time spent in the hooks and the positions they evaluated (for `observed_ms_per_position`).
    elapsed_ms: float = 0.0
    positions: int = 0


# counter slots, in the stacked vector's order
_SUMS = ("evaluated", "violated", "steered", "grad_degenerate", "nonfinite")
_MINS = ("b_min_before", "b_min_after")
_MAXS = ("max_step_norm", "qp_kkt_max")


@dataclass
class _LayerState:
    offset: int = 0
    prev: Tensor | None = None
    acc: Tensor | None = None            # (9,) float64 on the layer's device: sums, mins (+inf), maxs (−inf)
    positions: list[tuple[int, Tensor]] = field(default_factory=list)   # (generated index, any-row-violated)
    failure: str | None = None
    elapsed_ms: float = 0.0
    calls: int = 0


class BarrierSteerLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scope = False
        self._armed: tuple[Any, ...] = ()
        self._acting: frozenset[str] = frozenset()
        self._n_prompt: int | None = None
        self._comparison: str | None = None
        self._layers: dict[int, _LayerState] = {}
        self._snapshot: BarrierRequestSnapshot | None = None
        self._snapshot_taken = False
        self.opens = 0

    # ── request scope ─────────────────────────────────────────────────────────────────────────

    def _reset(self) -> None:
        self._layers = {}
        self._snapshot = None
        self._snapshot_taken = False
        self._n_prompt = None
        self._comparison = None
        self._armed = ()
        self._acting = frozenset()

    def open(self, *, in_scope: bool, armed: tuple[Any, ...], n_prompt: int | None,
             comparison: str | None = None) -> None:
        with self._lock:
            self._reset()
            self._armed = tuple(armed)
            self._acting = frozenset(str(a.probe_id) for a in self._armed if hasattr(a, "probe_id"))
            self._scope = bool(in_scope) and bool(self._armed)
            self._n_prompt = None if n_prompt is None else int(n_prompt)
            self._comparison = comparison
            self.opens += 1

    def close(self) -> None:
        with self._lock:
            self._reset()
            self._scope = False

    def next_generation(self) -> None:
        """Another `generate()` begins inside the SAME request (a completion's second prompt, `n` > 1): positions,
        the prompt length and `prev` start again, while the request's counts, failures and time carry on, so the one
        header still accounts for every prompt. Before any forward has run it changes nothing (a prompt length given
        at `open` stands). Called by the two places `InferenceService` runs `generate()`."""
        with self._lock:
            if not any(state.offset for state in self._layers.values()):
                return
            self._n_prompt = None
            for state in self._layers.values():
                state.offset = 0
                state.prev = None

    def scope_open(self) -> bool:
        return self._scope

    def acting(self) -> frozenset[str]:
        """The ids of the barriers that act on this request (one object per `open`, so a hook can cache on it)."""
        return self._acting

    @property
    def n_prompt(self) -> int | None:
        return self._n_prompt

    def n_prompt_or_define(self, length: int) -> int:
        """The request's prompt length; the first forward defines it when dispatch did not (the J-Lens rule)."""
        with self._lock:
            if self._n_prompt is None:
                self._n_prompt = int(length)
            return self._n_prompt

    # ── per layer ─────────────────────────────────────────────────────────────────────────────

    def _state(self, layer: int) -> _LayerState:
        state = self._layers.get(layer)
        if state is None:
            state = self._layers[layer] = _LayerState()
        return state

    def offset(self, layer: int) -> int:
        with self._lock:
            return self._state(layer).offset

    def advance(self, layer: int, length: int) -> None:
        with self._lock:
            self._state(layer).offset += int(length)

    def prev(self, layer: int) -> Tensor | None:
        with self._lock:
            return self._state(layer).prev

    def set_prev(self, layer: int, value: Tensor) -> None:
        with self._lock:
            self._state(layer).prev = value

    def fail(self, layer: int, code: str) -> bool:
        """Record `code`; True the first time this layer fails in this request (log then)."""
        with self._lock:
            state = self._state(layer)
            if state.failure is not None:
                return False
            state.failure = code
            self._snapshot_taken = False
            return True

    def failed(self, layer: int) -> bool:
        with self._lock:
            state = self._layers.get(layer)
            return state is not None and state.failure is not None

    def failure(self, layer: int) -> str | None:
        with self._lock:
            state = self._layers.get(layer)
            return None if state is None else state.failure

    def add_time(self, layer: int, ms: float) -> None:
        with self._lock:
            state = self._state(layer)
            state.elapsed_ms += float(ms)
            state.calls += 1

    def accumulate(self, layer: int, step: Any, *, b_after: Tensor, step_norm: Tensor, position: int) -> None:
        """Fold one steered position's `Step` (rows in parallel) into the layer's device counters. No host read."""
        finite_b = torch.isfinite(step.B)
        dev = step.B.device
        inf = torch.full((), float("inf"), dtype=torch.float64, device=dev)    # a fill, never a host→device copy
        part = torch.stack([
            torch.full((), float(step.B.shape[0]), dtype=torch.float64, device=dev),
            step.violated.sum().to(torch.float64),
            step.steered.sum().to(torch.float64),
            step.degenerate.sum().to(torch.float64),
            step.nonfinite.sum().to(torch.float64),
            torch.where(finite_b, step.B.to(torch.float64), inf).min(),
            torch.where(torch.isfinite(b_after), b_after.to(torch.float64), inf).min(),
            torch.where(torch.isfinite(step_norm), step_norm.to(torch.float64), -inf).max(),
            step.kkt.to(torch.float64).max(),
        ])
        with self._lock:
            state = self._state(layer)
            if state.acc is None:
                state.acc = torch.cat([torch.zeros(5, dtype=torch.float64, device=dev),
                                       torch.full((2,), float("inf"), dtype=torch.float64, device=dev),
                                       torch.full((2,), float("-inf"), dtype=torch.float64, device=dev)])
            acc = state.acc
            state.acc = torch.cat([acc[:5] + part[:5], torch.minimum(acc[5:7], part[5:7]),
                                   torch.maximum(acc[7:], part[7:])])
            state.positions.append((int(position), step.violated.any()))
            self._snapshot_taken = False

    # ── the request's account ─────────────────────────────────────────────────────────────────

    def snapshot(self) -> BarrierRequestSnapshot | None:
        """None when nothing is armed or the request was out of scope. One stack and one copy per device; cached."""
        with self._lock:
            if self._snapshot_taken:
                return self._snapshot
            self._snapshot_taken = True
            if not self._scope:
                self._snapshot = None
                return None
            by_layer: dict[int, list[Any]] = {}
            for armed in self._armed:
                by_layer.setdefault(int(armed.layer), []).append(armed)
            # one host copy per device
            per_device: dict[str, list[tuple[int, Tensor]]] = {}
            for layer, state in self._layers.items():
                if state.acc is None:
                    continue
                flags = [flag.to(torch.float64).reshape(1) for _, flag in state.positions]
                vector = torch.cat([state.acc, *flags])
                per_device.setdefault(str(vector.device), []).append((layer, vector))
            host: dict[int, list[float]] = {}
            for items in per_device.values():
                sizes = [v.shape[0] for _, v in items]
                flat = torch.cat([v for _, v in items]).cpu().tolist()
                start = 0
                for (layer, _), size in zip(items, sizes, strict=True):
                    host[layer] = flat[start:start + size]
                    start += size
            members = []
            elapsed, positions = 0.0, 0
            for layer in sorted(by_layer):
                group = by_layer[layer]
                state = self._layers.get(layer) or _LayerState()
                elapsed += state.elapsed_ms
                values = host.get(layer)
                kwargs: dict[str, Any] = {}
                if values is not None:
                    sums = [int(round(x)) for x in values[:5]]
                    kwargs = dict(zip(_SUMS, sums, strict=True))
                    for name, x in zip(_MINS + _MAXS, values[5:9], strict=True):
                        kwargs[name] = None if x in (float("inf"), float("-inf")) else float(x)
                    kwargs["violated_positions"] = tuple(
                        index for (index, _), flag in zip(state.positions, values[9:], strict=True) if flag > 0)
                    positions += sums[0]
                members.append(BarrierMember(
                    probe_ids=tuple(a.probe_id for a in group), layer=layer,
                    alpha=min(float(a.alpha) for a in group), merge_rule=str(group[0].merge_rule),
                    failed=state.failure is not None, failure=state.failure, **kwargs))
            self._snapshot = BarrierRequestSnapshot(members=tuple(members), comparison=self._comparison,
                                                    elapsed_ms=elapsed, positions=positions)
            return self._snapshot

    def record_violated_positions(self, layer: int) -> tuple[int, ...]:
        """The generated-position indices at which `layer` saw a violation in this request (reads the snapshot)."""
        snap = self.snapshot()
        if snap is None:
            return ()
        for member in snap.members:
            if member.layer == layer:
                return member.violated_positions
        return ()

    @property
    def comparison(self) -> str | None:
        return self._comparison


LEDGER = BarrierSteerLedger()

__all__ = ["LEDGER", "BarrierMember", "BarrierRequestSnapshot", "BarrierSteerLedger"]
