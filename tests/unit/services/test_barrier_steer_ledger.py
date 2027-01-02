"""056 FTASKS 4.1: `BarrierSteerLedger` (IC-056-1) — scope, offsets, prev, device accumulators, fail-once, and a
snapshot that copies ONCE per device and is cached until the next open/close."""

from __future__ import annotations

import pytest
import torch

from miserver.ml.barrier_steer_math import steer
from miserver.services.barrier_steer_ledger import LEDGER, BarrierSteerLedger
from miserver.services.barrier_steer_runtime import ArmedBarrier

ARMED = (ArmedBarrier("bp_a", 3, 0.5, "lse"), ArmedBarrier("bp_b", 3, 0.3, "lse"), ArmedBarrier("bp_c", 5, 1.0, "qp"))


def a_step(rows=2, violated=True):
    h = torch.zeros(rows, 4, dtype=torch.float64)
    b = torch.full((rows, 1), -1.0 if violated else 1.0, dtype=torch.float64)
    G = torch.ones(rows, 1, 4, dtype=torch.float64)
    return steer(h, h, b, G, kappa=10.0, delta=0.0, alpha=0.5, merge_rule="lse", qp_iters=10)


def test_the_module_ledger_exists():
    assert isinstance(LEDGER, BarrierSteerLedger)


def test_scope_needs_in_scope_and_something_armed():
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=(), n_prompt=3)
    assert not ledger.scope_open() and ledger.snapshot() is None
    ledger.open(in_scope=False, armed=ARMED, n_prompt=3)
    assert not ledger.scope_open() and ledger.snapshot() is None
    ledger.open(in_scope=True, armed=ARMED, n_prompt=3)
    assert ledger.scope_open() and ledger.opens == 3


def test_close_drops_prev_and_offsets():
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=ARMED, n_prompt=3)
    ledger.set_prev(3, torch.ones(2, 4))
    ledger.advance(3, 7)
    ledger.close()
    assert ledger.prev(3) is None and ledger.offset(3) == 0 and not ledger.scope_open()


def test_n_prompt_defined_by_the_first_forward_when_unset():
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=ARMED, n_prompt=None)
    assert ledger.n_prompt_or_define(9) == 9 and ledger.n_prompt_or_define(1) == 9


def test_fail_is_true_once():
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=ARMED, n_prompt=3)
    assert ledger.fail(3, "not_last") is True
    assert ledger.fail(3, "multi_position") is False
    assert ledger.failure(3) == "not_last" and ledger.failed(3) and not ledger.failed(5)


def test_snapshot_members_counters_and_composed_alpha():
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=ARMED, n_prompt=3, comparison="cmp-1")
    step = a_step()
    ledger.accumulate(3, step, b_after=torch.tensor([-0.2, 0.1], dtype=torch.float64),
                      step_norm=torch.tensor([0.5, 0.25], dtype=torch.float64), position=0)
    ledger.accumulate(3, a_step(violated=False), b_after=torch.tensor([1.0, 1.0], dtype=torch.float64),
                      step_norm=torch.zeros(2, dtype=torch.float64), position=1)
    snap = ledger.snapshot()
    assert snap.comparison == "cmp-1"
    m3, m5 = snap.members
    assert (m3.layer, m3.probe_ids, m3.alpha, m3.merge_rule) == (3, ("bp_a", "bp_b"), 0.3, "lse")
    assert (m3.evaluated, m3.violated, m3.steered, m3.grad_degenerate, m3.nonfinite) == (4, 2, 2, 0, 0)
    assert m3.b_min_before == pytest.approx(-1.0) and m3.b_min_after == pytest.approx(-0.2)
    assert m3.max_step_norm == pytest.approx(0.5) and m3.violated_positions == (0,)
    assert (m5.layer, m5.evaluated, m5.b_min_before, m5.failed) == (5, 0, None, False)


def test_a_snapshot_taken_twice_copies_once(monkeypatch):
    ledger = BarrierSteerLedger()
    ledger.open(in_scope=True, armed=ARMED, n_prompt=3)
    for layer in (3, 5):
        ledger.accumulate(layer, a_step(), b_after=torch.zeros(2, dtype=torch.float64),
                          step_norm=torch.zeros(2, dtype=torch.float64), position=0)
    copies = []
    orig = torch.Tensor.cpu

    def spy(self, *a, **k):
        copies.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", spy)
    first = ledger.snapshot()
    second = ledger.snapshot()
    assert first is second
    assert len(copies) == 1, "one host copy for the one device holding both layers"
