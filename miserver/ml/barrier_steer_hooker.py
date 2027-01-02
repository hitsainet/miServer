"""The barrier steering hook (056 FTDD §6.3, FTID §3.2–3.3): `mi.barrier-steer/1` on the residual after block ℓ.

Invariants, each held by a test in `tests/unit/ml/test_barrier_steer_hooker.py` (and the order tests in
`tests/unit/services/test_barrier_steer_order.py`):

- **Out of place.** The hook clones the block's output and writes only the one position it steers; a read hook that
  ran first keeps the exact tensor it saw (M5), and every other position stays bit-identical (M6).
- **One position per call** (the paper's Algorithm 1, PD-056-4): the LAST prompt position (ḣ = 0 there: prev = h),
  then each generated position. A prefill chunk before the last prompt position is untouched; a forward that holds
  more than one position past the prompt fails `multi_position` (never a silent misapplication).
- **Last at its module.** The barrier corrects the SUM of every write at the layer, so it must run last;
  `BarrierSteerRuntime.pin_last()` keeps it there at every admission and the hook checks it on each call: not last
  → `not_last`, loudly (M16).
- **Identity when it must not act**: no composition, the runtime's inert flag, `suppressed()` (entered by
  `_unsteered()` in the forward's own thread), no open request scope, or this layer already failed in the request.
- **Only the barriers that act.** The layer's composition is narrowed to the ledger's `acting()` ids (the barriers the
  active profile names, D28): an armed barrier the profile does not name never steers, beside a named one at another
  layer or composed with one at this layer (056 review r2, R2-1).
- **A failure is never a silent steer.** Any exception → the ledger's code, one log line, the input returned for the
  rest of the request (M22); under fail mode `refuse` (read into the `Composition` at install, never per call) it
  raises `BarrierSteerFailedError` after recording.
- **No host read** in a call: the trigger, λ and the selection are masks; the counters are device tensors (M47).
- **float64 inside, cast back once**, as the producer's reference computes; an unsteered row is the ORIGINAL slice
  (bit-identical), and B_after is computed on the cast value the model will see (M11).
- Registered with `register_forward_hook(hook)` and **no** prepend; `reset_dynamo_for_hook_change()` after install.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from miserver.core.errors import BarrierSteerFailedError
from miserver.ml.barrier_probe_head import BarrierProbeHead, compose
from miserver.ml.barrier_steer_math import steer
from miserver.ml.jlens_write_hooker import _hidden_of, select_positions
from miserver.ml.layer_resolution import reset_dynamo_for_hook_change

logger = logging.getLogger(__name__)

FAIL_MODES: tuple[str, ...] = ("flag", "refuse")


# ── suppression: per-thread, entered by InferenceService._unsteered() ──────────────────────────────
class _Suppress(threading.local):
    depth: int = 0


_SUPPRESS = _Suppress()


@contextlib.contextmanager
def suppressed() -> Iterator[None]:
    """Every barrier steering hook is identity for forwards run IN THIS THREAD while open."""
    _SUPPRESS.depth += 1
    try:
        yield
    finally:
        _SUPPRESS.depth -= 1


def is_suppressed() -> bool:
    return _SUPPRESS.depth > 0


@dataclass(frozen=True)
class Composition:
    """Every barrier armed to steer at one layer, composed (FR-056.5): K concatenated across heads, one κ/δ/merge
    rule, α the MIN of the armed alphas. Heads live on the layer's device. Settings are read into it at install."""

    layer: int
    heads: tuple[tuple[str, BarrierProbeHead], ...]
    kappa: float
    delta: float
    merge_rule: str
    alpha: float
    qp_iters: int
    fail_mode: str = "refuse"
    breaker_failures: int = 3
    #: Each head's own armed α (for the armed snapshot); `alpha` is their minimum.
    alphas: tuple[float, ...] = ()
    compute_dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        if not self.heads:
            raise ValueError("a composition needs at least one head")
        if self.fail_mode not in FAIL_MODES:
            raise ValueError(f"fail_mode must be one of {FAIL_MODES}")
        if not 0 < self.alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")

    @property
    def probe_ids(self) -> tuple[str, ...]:
        return tuple(pid for pid, _ in self.heads)

    def only(self, probe_ids: frozenset[str]) -> Composition | None:
        """This composition narrowed to the heads in `probe_ids` (D28 is per barrier, 056 review r2, R2-1): itself when
        every head is kept, None when none is, else the kept heads with α the minimum of THEIR armed alphas (a
        composition built without per-head alphas keeps its composed α)."""
        kept = [i for i, (pid, _) in enumerate(self.heads) if pid in probe_ids]
        if len(kept) == len(self.heads):
            return self
        if not kept:
            return None
        if len(self.alphas) != len(self.heads):
            return dataclasses.replace(self, heads=tuple(self.heads[i] for i in kept))
        alphas = tuple(self.alphas[i] for i in kept)
        return dataclasses.replace(self, heads=tuple(self.heads[i] for i in kept), alphas=alphas, alpha=min(alphas))

    @property
    def k(self) -> int:
        return sum(head.k for _, head in self.heads)

    @property
    def device(self) -> torch.device:
        return self.heads[0][1].device

    def _heads(self) -> list[BarrierProbeHead]:
        return [head.to(dtype=self.compute_dtype) for _, head in self.heads]

    def value_and_grad(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """(R, d) -> (b (R, K), G (R, K, d)), each head through its own standardisation, concatenated along K."""
        parts = [head.value_and_grad(h) for head in self._heads()]
        return torch.cat([b for b, _ in parts], -1), torch.cat([g for _, g in parts], 1)

    def value(self, h: Tensor) -> Tensor:
        return torch.cat([head.value(h) for head in self._heads()], -1)

    def composed(self, h: Tensor) -> Tensor:
        """B over every constraint of the layer (the reported b before/after)."""
        return compose(self.value(h), self.kappa, self.delta)


def steer_rows(comp: Composition, h: Tensor, prev: Tensor | None) -> tuple[Any, Tensor, Tensor, Tensor]:
    """The hook's arithmetic at one position of R rows, and nothing else: `h` (R, d) in the model's dtype, `prev`
    (R, d) in the compute dtype (None: ḣ = 0, the last prompt position). Returns `(step, out, out_c, hc)`: the step,
    the new rows cast back ONCE to `h`'s dtype, that cast value in the compute dtype (what B_after and the next ḣ
    read), and `h` in the compute dtype.

    ⚠ ONE COPY OF THE RULE AS SERVED. The hook calls it, and so does the steer-parity check
    (`services/barrier_steer_parity.py`, amendment 2026-12-28), which runs miWorkbench's sidecar cases through it: a
    change here that moves a served h′ moves the parity verdict with it."""
    hc = h.to(comp.compute_dtype)
    prev_c = hc if prev is None else prev                                 # ḣ = 0 at the last prompt position
    b, G = comp.value_and_grad(hc)
    step = steer(hc, prev_c, b, G, kappa=comp.kappa, delta=comp.delta, alpha=comp.alpha,
                 merge_rule=comp.merge_rule, qp_iters=comp.qp_iters)
    # `steer` returns h itself (float64-exact) on every unsteered row, so the cast back is bit-identical (M2).
    out = step.h_new.to(h.dtype)
    return step, out, out.to(comp.compute_dtype), hc


def _fail(ledger: Any, layer: int, code: str, length: int, comp: Composition) -> None:
    if ledger.fail(layer, code):
        logger.error("barrier_steer_hook_failed probe_ids=%s layer=%s code=%s",
                     ",".join(comp.probe_ids), layer, code)
    ledger.advance(layer, length)
    if comp.fail_mode == "refuse":
        raise BarrierSteerFailedError(
            "barrier steering failed for this request",
            details={"layer": layer, "probe_ids": list(comp.probe_ids), "code": code,
                     "fix": "Retry; if it repeats, disarm the barrier and read the server log."},
        )


def make_hook(module: nn.Module, layer: int, runtime: Any, ledger: Any) -> RemovableHandle:
    """Register the barrier steering hook on `module` (layer ℓ's decoder block) and return its handle.

    `runtime` answers `composition(layer)` and `inert(layer)`; `ledger` is the request ledger (IC-056-1)."""
    own_id: list[int] = []
    #: The last (installed composition, acting ids, narrowed composition): narrowed once per request, not per call.
    narrowed: list[Any] = [None, None, None]

    def hook(_m: nn.Module, _inputs: Any, output: Any) -> Any:
        comp = runtime.composition(layer)
        if (comp is None or runtime.inert(layer) or is_suppressed() or not ledger.scope_open()
                or ledger.failed(layer)):
            return None
        acting = ledger.acting()
        if narrowed[0] is not comp or narrowed[1] is not acting:
            narrowed[:] = [comp, acting, comp.only(acting)]
        comp = narrowed[2]
        if comp is None:
            return None
        started = time.perf_counter()
        hidden, is_tuple = _hidden_of(output)
        if hidden is None:
            _fail(ledger, layer, "unrecognised_output", 0, comp)
            return None
        length = int(hidden.shape[-2])
        hooks = module._forward_hooks
        if not hooks or next(reversed(hooks)) != own_id[0]:
            _fail(ledger, layer, "not_last", length, comp)
            return None
        try:
            off = ledger.offset(layer)
            n_prompt = ledger.n_prompt_or_define(length)
            if off <= n_prompt - 1 < off + length:
                if off + length > n_prompt:          # the same forward also holds positions past the prompt
                    _fail(ledger, layer, "multi_position", length, comp)
                    return None
                pos, first = n_prompt - 1 - off, True
            else:
                sel = select_positions("generated", off, length, n_prompt)
                if sel.stop - sel.start == 0:        # an earlier prefill chunk: untouched
                    ledger.advance(layer, length)
                    return None
                if length > 1:
                    _fail(ledger, layer, "multi_position", length, comp)
                    return None
                pos, first = sel.start, False
            sl = hidden[..., pos, :]
            h = sl.reshape(-1, sl.shape[-1])                                  # (R, d), model dtype
            prev = None if first else ledger.prev(layer)                      # ḣ = 0 at the last prompt position
            if not first and (prev is None or prev.shape != h.shape):
                _fail(ledger, layer, "row_count_changed", length, comp)
                return None
            step, out, out_c, hc = steer_rows(comp, h, prev)
            b_after = comp.composed(out_c)                                    # on the CAST value
            new = hidden.clone()
            new[..., pos, :] = out.reshape(sl.shape)
            ledger.set_prev(layer, out_c)
            ledger.accumulate(layer, step, b_after=b_after, step_norm=(out_c - hc).norm(dim=-1),
                              position=off + pos - (n_prompt - 1))
            ledger.advance(layer, length)
            ledger.add_time(layer, (time.perf_counter() - started) * 1000.0)
            return (new, *output[1:]) if is_tuple else new
        except BarrierSteerFailedError:
            raise
        except Exception as exc:  # noqa: BLE001 - never a silent steer; never a broken generation in flag mode
            _fail(ledger, layer, f"exception:{type(exc).__name__}", length, comp)
            return None

    handle = module.register_forward_hook(hook)
    own_id.append(handle.id)
    reset_dynamo_for_hook_change()
    return handle


__all__ = ["FAIL_MODES", "Composition", "is_suppressed", "make_hook", "steer_rows", "suppressed"]
