"""056 FTASKS 1.2–1.4: the update rules beyond the vendored cases.

1.2 `compose`/`lse`: a three-row batch (safe, violated, recovering), the soft-minimum bound, the closed form against a
    one-constraint QP, a degenerate gradient, a non-finite input.  NCs M1, M3, M4, M12, M13.
1.3 `top2`: one constructed case per active set {i}, {j}, {i, j}; a degenerate Gram; branch-free (a tensor
    `__bool__`/`item` spy sees zero calls).  NC M7.
1.4 `qp`: against an exhaustive active-set enumeration for K ≤ 4 in float64; the sweep cap read from the argument.
    NCs M8, M44.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from miserver.ml.barrier_steer_math import compose, steer
from miserver.ml import barrier_steer_math as bsm

D = torch.float64


def run(h, prev, b, G, rule="lse", alpha=0.5, kappa=20.0, delta=0.0, iters=200):
    return steer(h, prev, b, G, kappa=kappa, delta=delta, alpha=alpha, merge_rule=rule, qp_iters=iters)


# ── 1.2 compose and lse ──────────────────────────────────────────────────────────────────────────

def test_soft_minimum_bound():
    b = torch.randn(50, 4, dtype=D)
    for kappa in (1.0, 20.0, 100.0):
        B, pi = compose(b, 0.1, kappa)
        x = b - 0.1
        assert bool((x.min(-1).values + 1e-12 >= B).all())
        assert bool((x.min(-1).values - math.log(4) / kappa - 1e-12 <= B).all())
        assert torch.allclose(pi.sum(-1), torch.ones(50, dtype=D))


def test_lse_three_rows_safe_violated_recovering():
    """One K = 1 barrier b = gᵀh (∇b = g): row 0 safe, row 1 violated and falling, row 2 violated but recovering."""
    g = torch.tensor([1.0, 0.0, 0.0], dtype=D)
    h = torch.tensor([[0.5, 1.0, 2.0], [-0.2, 1.0, 2.0], [-0.2, 0.0, 0.0]], dtype=D)
    prev = torch.tensor([[0.4, 1.0, 2.0], [-0.1, 1.0, 2.0], [-0.9, 0.0, 0.0]], dtype=D)
    b = (h @ g).unsqueeze(-1)
    G = g.expand(3, 1, 3).clone()
    step = run(h, prev, b, G, alpha=0.5, kappa=1.0)
    assert step.violated.tolist() == [False, True, True]
    assert step.steered.tolist() == [False, True, False]
    assert torch.equal(step.h_new[0], h[0]) and torch.equal(step.h_new[2], h[2])
    # row 1: v = −0.1, B = −0.2, c = −0.1 − 0.1 = −0.2, λ = 0.2 → h′ = h + 0.2 g
    assert torch.allclose(step.h_new[1], h[1] + 0.2 * g)
    # first-order: gᵀ(h′ − prev) + αB = 0 (the constraint is met exactly, active)
    assert float(g @ (step.h_new[1] - prev[1]) + 0.5 * step.B[1]) == pytest.approx(0.0, abs=1e-12)


def test_the_boundary_b_zero_is_not_violated():
    g = torch.tensor([1.0, 0.0], dtype=D)
    h = torch.tensor([[0.0, 1.0]], dtype=D)
    step = run(h, h - 1, (h @ g).unsqueeze(-1), g.expand(1, 1, 2).clone(), kappa=1.0)
    assert not bool(step.violated[0]) and torch.equal(step.h_new, h)


def test_lse_closed_form_equals_a_one_constraint_qp():
    torch.manual_seed(3)
    for _ in range(20):
        d = 6
        gB = torch.randn(d, dtype=D)
        v = torch.randn(d, dtype=D)
        B = -abs(float(torch.randn(1)))
        h = torch.randn(1, d, dtype=D)
        prev = h - v
        step = run(h, prev, torch.tensor([[B]], dtype=D), gB.view(1, 1, d), kappa=5.0)
        # the QP: min ‖u − v‖² s.t. gᵀu + αB ≥ 0 — closed form by projection
        c = float(gB @ v) + 0.5 * B
        u = v if c >= 0 else v - c / float(gB @ gB) * gB
        assert torch.allclose(step.h_new[0], prev[0] + u, atol=1e-12)


def test_a_degenerate_gradient_is_identity_and_counted():
    h = torch.tensor([[1.0, 2.0]], dtype=D)
    for rule in ("lse", "top2", "qp"):
        step = run(h, h - 1, torch.tensor([[-0.5]], dtype=D), torch.zeros(1, 1, 2, dtype=D), rule=rule)
        assert bool(step.violated[0]) and not bool(step.steered[0]) and bool(step.degenerate[0]), rule
        assert torch.equal(step.h_new, h)


def test_a_nonfinite_row_is_identity_and_flagged():
    """Row 1: a NaN gradient; row 2: a finite B = −1e308 with ‖∇B‖ = 1e-5 (usable), whose projection overflows to an
    infinite λ and h′ — only the finiteness mask stops it (M13)."""
    h = torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], dtype=D)
    G = torch.tensor([[[1.0, 0.0]], [[float("nan"), 0.0]], [[1e-5, 0.0]]], dtype=D)
    step = run(h, h + 1, torch.tensor([[-0.5], [-0.5], [-1e308]], dtype=D), G, kappa=1.0)
    assert step.nonfinite.tolist() == [False, True, True]
    assert step.steered.tolist() == [True, False, False]
    assert torch.equal(step.h_new[1:], h[1:])
    assert bool(torch.isfinite(step.h_new).all())


# ── 1.3 top2 ─────────────────────────────────────────────────────────────────────────────────────

def _top2(G, b, v, alpha=1.0):
    h = torch.zeros(1, G.shape[-1], dtype=D)
    return run(h, h - v, b, G, rule="top2", alpha=alpha, kappa=50.0)


def test_top2_active_set_i():
    G = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]], dtype=D)
    step = _top2(G, torch.tensor([[-1.0, -0.5, 3.0]], dtype=D), torch.tensor([[0.0, 1.0]], dtype=D))
    assert step.lam[0].tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_top2_active_set_j():
    G = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]], dtype=D)
    step = _top2(G, torch.tensor([[-0.5, -1.0, 3.0]], dtype=D), torch.tensor([[1.0, 0.0]], dtype=D))
    assert step.lam[0].tolist() == pytest.approx([0.0, 1.0, 0.0])


def test_top2_active_set_pair_and_not_the_largest():
    """Two violated orthogonal constraints → both active; the third (largest margin, M7's pick) is unused."""
    G = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]], dtype=D)
    step = _top2(G, torch.tensor([[-1.0, -2.0, 3.0]], dtype=D), torch.zeros(1, 2, dtype=D))
    assert step.lam[0].tolist() == pytest.approx([1.0, 2.0, 0.0])
    assert step.h_new[0].tolist() == pytest.approx([1.0, 2.0])


def test_top2_degenerate_gram_takes_the_single_constraint():
    G = torch.tensor([[[1.0, 0.0], [2.0, 0.0]]], dtype=D)
    step = _top2(G, torch.tensor([[-1.0, -1.0]], dtype=D), torch.zeros(1, 2, dtype=D))
    assert bool(step.steered[0])
    # {i}: λ_0 = 1 gives u = (1, 0): residual of j = 2 − 1 ≥ 0; {j}: λ_1 = 0.25 gives the same u, distance equal → i
    assert step.lam[0].tolist() == pytest.approx([1.0, 0.0])


class _Spy:
    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        for name in ("__bool__", "item", "tolist", "cpu"):
            orig = getattr(torch.Tensor, name)

            def wrap(self_t, *a, _n=name, _o=orig, **k):
                self.calls.append(_n)
                return _o(self_t, *a, **k)

            monkeypatch.setattr(torch.Tensor, name, wrap)


@pytest.mark.parametrize("rule", ["lse", "top2", "qp"])
def test_the_rules_are_branch_free(monkeypatch, rule):
    torch.manual_seed(0)
    h, prev = torch.randn(4, 6, dtype=D), torch.randn(4, 6, dtype=D)
    b, G = torch.randn(4, 3, dtype=D) - 1, torch.randn(4, 3, 6, dtype=D)
    spy = _Spy(monkeypatch)
    run(h, prev, b, G, rule=rule, iters=5)
    assert spy.calls == []


# ── 1.4 qp ───────────────────────────────────────────────────────────────────────────────────────

def exhaustive(G, s):
    """min ½‖Gᵀλ‖² + sᵀλ, λ ≥ 0 by enumerating active sets (the primal: nearest u = Gᵀλ with Gu' + s ≥ 0)."""
    K = G.shape[0]
    best = None
    for n in range(K + 1):
        for S in itertools.combinations(range(K), n):
            lam = torch.zeros(K, dtype=D)
            if S:
                idx = list(S)
                GS = G[idx]
                try:
                    lam_s = torch.linalg.solve(GS @ GS.T, -s[idx])
                except RuntimeError:
                    continue
                if bool((lam_s < -1e-12).any()):
                    continue
                lam[idx] = lam_s
            u = G.T @ lam
            if bool(((G @ u + s) < -1e-9).any()):
                continue
            cost = float(u @ u)
            if best is None or cost < best[0] - 1e-12:
                best = (cost, u)
    return best[1]


@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_qp_matches_exhaustive_enumeration(K):
    torch.manual_seed(K)
    rows, d = 6, 7
    G = torch.randn(rows, K, d, dtype=D)
    b = torch.randn(rows, K, dtype=D) - 0.8
    h, prev = torch.randn(rows, d, dtype=D), torch.randn(rows, d, dtype=D)
    alpha = 0.5
    step = run(h, prev, b, G, rule="qp", alpha=alpha, kappa=1e6, iters=200)
    for r in range(rows):
        if not bool(step.steered[r]):
            continue
        v = h[r] - prev[r]
        s = G[r] @ v + alpha * b[r]
        u = exhaustive(G[r], s)
        assert torch.allclose(step.h_new[r], prev[r] + v + u, atol=1e-6), (K, r)
        assert float(step.kkt[r]) < 1e-6


def test_the_sweep_cap_is_the_argument():
    """M8: a constant in place of `iters` survives no change of the argument."""
    torch.manual_seed(11)
    G = torch.randn(1, 3, 5, dtype=D)
    G[0, 1] = G[0, 0] + 0.05 * torch.randn(5, dtype=D)    # nearly parallel: Hildreth needs many sweeps
    b = torch.tensor([[-1.0, -1.2, -0.3]], dtype=D)
    h = torch.zeros(1, 5, dtype=D)
    one = run(h, h, b, G, rule="qp", iters=1)
    many = run(h, h, b, G, rule="qp", iters=200)
    assert int(one.sweeps[0]) == 1
    assert int(many.sweeps[0]) > 1
    assert not torch.allclose(one.lam, many.lam)


def test_qp_gives_no_multiplier_to_a_constraint_satisfied_within_tolerance():
    """The reference skips a constraint with λ = 0 and residual ≥ −1e-7: no rounding-sized multiplier, so the active
    set is exactly the violated constraint."""
    G = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=D)
    h = torch.zeros(1, 2, dtype=D)
    step = run(h, h, torch.tensor([[-1.0, -5e-8]], dtype=D), G, rule="qp", alpha=1.0, kappa=1e9)
    assert bool(step.steered[0])
    assert float(step.lam[0, 0]) == pytest.approx(1.0) and float(step.lam[0, 1]) == 0.0


def test_qp_reports_the_kkt_gap_of_a_capped_solve():
    """056 review LOW-1: with the sweep cap below convergence the KKT residual is reported, not zero; a row that needs
    no change reports 0."""
    torch.manual_seed(7)
    d, K = 6, 3
    base = torch.randn(d, dtype=torch.float64)
    G1 = torch.stack([base + 0.05 * torch.randn(d, dtype=torch.float64) for _ in range(K)])  # nearly parallel
    G = torch.stack([G1, G1])
    h = torch.randn(2, d, dtype=torch.float64)
    x = torch.tensor([[-1.0, -0.8, -1.2], [1.0, 1.0, 1.0]], dtype=torch.float64)
    u, need, lam, _deg, sweeps, converged, kkt = bsm.qp_step(h, h.clone(), x, G, 0.5, 1)
    assert need.tolist() == [True, False] and not bool(converged[0]) and int(sweeps[0]) == 1
    Q = G[0] @ G[0].T
    residual = 0.5 * x[0] + Q @ lam[0]
    expected = torch.minimum(lam[0], residual).abs().amax()
    assert float(kkt[0]) > bsm.QP_TOL and torch.allclose(kkt[0], expected)
    assert float(kkt[1]) == 0.0
