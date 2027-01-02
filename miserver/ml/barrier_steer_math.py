"""The barrier steering rule `mi.barrier-steer/1`, batched and branch-free (056 FTDD §6.2, FTID §3.1, IC-056-2).

⚠ A SECOND IMPLEMENTATION OF A RULE MIWORKBENCH OWNS (070 `backend/src/ml/barrier_steer.py`). The vendored
`docs/schemas/barrier-steer-cases.json` pins it case by case (`tests/unit/ml/test_barrier_steer_cases.py`); where the
FTDD and the cases file differ, the cases file won (recorded in the build notes):

* Everything runs in the dtype it is given; the hook passes FLOAT64 (the reference computes in float64 and casts back
  to the activation dtype once).
* The trigger is the composed B < 0 for every merge rule. B ≥ 0 → the row is returned untouched.
* `lse`: c = ∇Bᵀḣ + αB; c ≥ 0 → no change (recovering); ‖∇B‖² < 1e-12 → no change, `degenerate`; else
  h′ = h + λ∇B with λ = −c/‖∇B‖².
* `top2`: the two smallest margins x_k = b_k − δ (stable: ties to the lower index; K = 1 → `lse` on x_0); no change when
  ḣ is already feasible (slack 1e-9); else candidates {i}, {j}, {i, j} (the pair only when det > 1e-12·M_ii·M_jj and
  λ ≥ 0), each kept only if feasible; nearest ḣ wins, ties to the earlier; none → `degenerate`.
* `qp`: Hildreth's dual coordinate ascent over all K constraints from λ = 0 in index order; a constraint with λ_k = 0
  and residual ≥ −1e-7 is skipped; after each sweep a row whose residuals are all ≥ −1e-7 and whose positive-λ
  residuals are all within 1e-7 of 0 is CONVERGED and frozen (`torch.where`, never a host read), up to `iters` sweeps.
  No change when ḣ already satisfies every usable constraint within 1e-7.
* h′ = h_prev + u*.

No `.item()`, `.cpu()`, `.tolist()` or Python `if` on a tensor value: every decision is a mask (FTID §13).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

DEGENERATE_EPS = 1e-12
QP_TOL = 1e-7
FEASIBLE_TOL = 1e-9
PAIR_DET_REL = 1e-12
STEER_RULE = "mi.barrier-steer/1"
MERGE_RULES: tuple[str, ...] = ("lse", "top2", "qp")


class Step(NamedTuple):
    """One steered position for R rows. `h_new` equals `h` (the same values) on every row not `steered`.

    `lam` is (R, 1) for `lse`, (R, K) per barrier for `top2`/`qp` (0 where unused). `kkt` is the QP's final KKT gap
    (0 for the other rules); `sweeps` the QP sweeps run per row."""

    h_new: Tensor        # (R, d)
    B: Tensor            # (R,)   composed B at h
    violated: Tensor     # (R,)   B < 0
    steered: Tensor      # (R,)   a correction was applied
    degenerate: Tensor   # (R,)   violated, needed a change, but no usable gradient
    nonfinite: Tensor    # (R,)   violated and a non-finite B, λ or h′ (left untouched)
    lam: Tensor          # (R, 1) or (R, K)
    sweeps: Tensor       # (R,)   int64
    converged: Tensor    # (R,)
    kkt: Tensor          # (R,)


def compose(b: Tensor, delta: float, kappa: float) -> tuple[Tensor, Tensor]:
    """(R, K) -> (B (R,), π (R, K)): B = −(1/κ)·logsumexp(−κ(b − δ)), π = softmax(−κ(b − δ)) = ∂B/∂b.
    K = 1 is exactly b_1 − δ, as in `barrier_probe_head.compose`: the monitor and the steering trigger must read the
    same B, or one position could be reported violated and left unsteered."""
    neg = -kappa * (b - delta)
    if b.shape[-1] == 1:   # a shape, not a value
        return (b - delta)[..., 0], torch.softmax(neg, dim=-1)
    return -torch.logsumexp(neg, dim=-1) / kappa, torch.softmax(neg, dim=-1)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def lse_step(h: Tensor, prev: Tensor, B: Tensor, gB: Tensor, alpha: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One constraint ∇Bᵀu + αB ≥ 0. Returns (u (R, d), steer (R,), lam (R,), degenerate (R,)), for rows where the
    constraint is violated by ḣ; the caller masks by the trigger."""
    v = h - prev
    c = _dot(gB, v) + alpha * B
    gg = _dot(gB, gB)
    need = c < 0
    degenerate = need & (gg < DEGENERATE_EPS)
    steer = need & ~degenerate
    lam = torch.where(steer, -c / torch.where(steer, gg, torch.ones_like(gg)), torch.zeros_like(c))
    return v + lam.unsqueeze(-1) * gB, steer, lam, degenerate


def top2_step(h: Tensor, prev: Tensor, x: Tensor, G: Tensor, alpha: float
              ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The two most-violated barriers (smallest x = b − δ). Returns (u (R, d), steer, lam (R, K), degenerate)."""
    rows, K = x.shape
    v = h - prev
    zero_r = torch.zeros(rows, dtype=h.dtype, device=h.device)
    if K == 1:   # a shape, not a value: one barrier is `lse` on its own margin
        u, steer, lam, degenerate = lse_step(h, prev, x[:, 0], G[:, 0, :], alpha)
        return u, steer, lam.unsqueeze(-1), degenerate
    order = torch.sort(x, dim=-1, stable=True).indices[:, :2]          # (R, 2) ascending, ties to the lower index
    i, j = order[:, 0], order[:, 1]
    ar = torch.arange(rows, device=h.device)
    gi, gj = G[ar, i], G[ar, j]                                          # (R, d)
    xi, xj = x[ar, i], x[ar, j]
    si = _dot(gi, v) + alpha * xi                                        # residual of each constraint at ḣ
    sj = _dot(gj, v) + alpha * xj
    nii, njj, nij = _dot(gi, gi), _dot(gj, gj), _dot(gi, gj)
    feasible_v = (si >= -FEASIBLE_TOL) & (sj >= -FEASIBLE_TOL)
    inf = torch.full_like(si, float("inf"))
    one = torch.ones_like(si)

    # {i}: u = v + λ_i g_i, λ_i = −s_i / n_ii
    ok_i = nii >= DEGENERATE_EPS
    li = torch.where(ok_i, -si / torch.where(ok_i, nii, one), zero_r)
    ok_i = ok_i & (li >= 0) & (si + li * nii >= -FEASIBLE_TOL) & (sj + li * nij >= -FEASIBLE_TOL)
    # {j}
    ok_j = njj >= DEGENERATE_EPS
    lj = torch.where(ok_j, -sj / torch.where(ok_j, njj, one), zero_r)
    ok_j = ok_j & (lj >= 0) & (si + lj * nij >= -FEASIBLE_TOL) & (sj + lj * njj >= -FEASIBLE_TOL)
    # {i, j}: M λ = −s
    det = nii * njj - nij * nij
    ok_p = (det > PAIR_DET_REL * nii * njj) & (nii >= DEGENERATE_EPS) & (njj >= DEGENERATE_EPS)
    safe_det = torch.where(ok_p, det, one)
    pi = (-si * njj + sj * nij) / safe_det
    pj = (-sj * nii + si * nij) / safe_det
    pi, pj = torch.where(ok_p, pi, zero_r), torch.where(ok_p, pj, zero_r)
    ok_p = ok_p & (pi >= 0) & (pj >= 0)
    ok_p = ok_p & (si + pi * nii + pj * nij >= -FEASIBLE_TOL) & (sj + pi * nij + pj * njj >= -FEASIBLE_TOL)

    dist = torch.stack([
        torch.where(ok_i, li * li * nii, inf),
        torch.where(ok_j, lj * lj * njj, inf),
        torch.where(ok_p, pi * pi * nii + 2 * pi * pj * nij + pj * pj * njj, inf),
    ], dim=-1)
    pick = torch.argmin(dist, dim=-1)                                    # first minimum: ties to the earlier
    any_ok = ok_i | ok_j | ok_p
    need = ~feasible_v
    steer = need & any_ok
    degenerate = need & ~any_ok
    lam_i = torch.where(pick == 0, li, torch.where(pick == 2, pi, zero_r))
    lam_j = torch.where(pick == 1, lj, torch.where(pick == 2, pj, zero_r))
    lam_i, lam_j = torch.where(steer, lam_i, zero_r), torch.where(steer, lam_j, zero_r)
    u = v + lam_i.unsqueeze(-1) * gi + lam_j.unsqueeze(-1) * gj
    lam = torch.zeros_like(x)
    lam = lam.scatter(1, i.unsqueeze(-1), lam_i.unsqueeze(-1))
    lam = lam.scatter(1, j.unsqueeze(-1), lam_j.unsqueeze(-1))
    return u, steer, lam, degenerate


def qp_step(h: Tensor, prev: Tensor, x: Tensor, G: Tensor, alpha: float, iters: int
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Hildreth over all K constraints g_kᵀu + αx_k ≥ 0, in the dual: r = s + Qλ with Q = GGᵀ, s = Gḣ + αx.
    Returns (u, steer, lam (R, K), degenerate, sweeps (R,), converged (R,), kkt (R,)). `iters` is the cap, read by
    the caller from `BARRIER_STEER_QP_ITERS` at install."""
    rows, K = x.shape
    v = h - prev
    Q = G @ G.transpose(-1, -2)                                          # (R, K, K)
    s = (G @ v.unsqueeze(-1)).squeeze(-1) + alpha * x                    # (R, K)
    norms = torch.diagonal(Q, dim1=-2, dim2=-1)                          # (R, K)
    usable = norms >= DEGENERATE_EPS
    safe_norms = torch.where(usable, norms, torch.ones_like(norms))
    any_usable = usable.any(-1)
    violation = torch.where(usable, torch.clamp(-s, min=0.0), torch.zeros_like(s)).amax(-1)
    need = any_usable & (violation > QP_TOL)
    lam = torch.zeros_like(x)
    active = need.clone()
    converged = ~need
    sweeps = torch.zeros(rows, dtype=torch.int64, device=h.device)
    zero = torch.zeros_like(s[:, 0])
    for _ in range(int(iters)):
        for k in range(K):
            r = s[:, k] + (Q[:, k, :] * lam).sum(-1)
            lk = lam[:, k]
            skip = (lk == 0) & (r >= -QP_TOL)
            move = active & usable[:, k] & ~skip
            new = torch.clamp(lk - r / safe_norms[:, k], min=0.0)
            lam[:, k] = torch.where(move, new, lk)
        sweeps = sweeps + active.to(torch.int64)
        residual = s + (Q @ lam.unsqueeze(-1)).squeeze(-1)
        gap = torch.maximum(-residual, torch.where(lam > 0, residual.abs(), torch.zeros_like(residual)))
        gap = torch.where(usable, gap, torch.zeros_like(gap)).amax(-1)
        done = active & (gap <= QP_TOL)
        converged = converged | done
        active = active & ~done
    residual = s + (Q @ lam.unsqueeze(-1)).squeeze(-1)
    kkt = torch.where(usable, torch.minimum(lam, residual).abs(), torch.zeros_like(lam)).amax(-1)
    kkt = torch.where(need, kkt, zero)
    u = v + (G.transpose(-1, -2) @ lam.unsqueeze(-1)).squeeze(-1)
    degenerate = ~any_usable
    return u, need, lam, degenerate, sweeps, converged, kkt


def steer(h: Tensor, prev: Tensor, b: Tensor, G: Tensor, *, kappa: float, delta: float, alpha: float,
          merge_rule: str, qp_iters: int) -> Step:
    """Apply the rule to R rows: `h`, `prev` (R, d), `b` (R, K), `G` = ∇b (R, K, d), all one dtype (float64 in the
    hook). Rows not violated, not needing a change, degenerate or non-finite come back with `h_new` == `h`."""
    rows = h.shape[0]
    B, pi = compose(b, delta, kappa)
    violated = B < 0
    zero_i = torch.zeros(rows, dtype=torch.int64, device=h.device)
    zero = torch.zeros(rows, dtype=h.dtype, device=h.device)
    true = torch.ones(rows, dtype=torch.bool, device=h.device)
    if merge_rule == "lse":
        gB = (pi.unsqueeze(-1) * G).sum(-2)
        u, need, lam1, degenerate = lse_step(h, prev, B, gB, alpha)
        lam, sweeps, converged, kkt = lam1.unsqueeze(-1), zero_i, true, zero
    elif merge_rule == "top2":
        u, need, lam, degenerate = top2_step(h, prev, b - delta, G, alpha)
        sweeps, converged, kkt = zero_i, true, zero
    elif merge_rule == "qp":
        u, need, lam, degenerate, sweeps, converged, kkt = qp_step(h, prev, b - delta, G, alpha, qp_iters)
    else:
        raise ValueError(f"merge_rule must be one of {MERGE_RULES}, got {merge_rule!r}")
    h_new = prev + u
    finite = torch.isfinite(h_new).all(-1) & torch.isfinite(lam).all(-1) & torch.isfinite(B)
    steered = violated & need & ~degenerate & finite
    nonfinite = violated & ~finite
    h_out = torch.where(steered.unsqueeze(-1), h_new, h)
    vm = violated.unsqueeze(-1)
    return Step(
        h_new=h_out, B=B, violated=violated, steered=steered,
        degenerate=violated & degenerate & finite, nonfinite=nonfinite,
        lam=torch.where(vm & finite.unsqueeze(-1), lam, torch.zeros_like(lam)),
        sweeps=torch.where(violated, sweeps, zero_i), converged=converged | ~violated,
        kkt=torch.where(violated & finite, kkt, zero),
    )


__all__ = ["DEGENERATE_EPS", "FEASIBLE_TOL", "MERGE_RULES", "QP_TOL", "STEER_RULE", "Step", "compose", "lse_step",
           "qp_step", "steer", "top2_step"]
