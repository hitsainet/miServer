"""056 FTASKS 1.5: every case of miWorkbench 070's vendored `barrier-steer-cases.json` reproduces through the batched,
branch-free `barrier_steer_math.steer` (B_t, trigger, steered, λ, active set, h′, B′, degenerate, QP sweeps) at rel
1e-5 / abs 1e-6; and the vendored file is miWorkbench's byte for byte (skips loudly without the sibling, fails under
the cross-repo switch). The cases also run AS ONE BATCH, so a row never leaks into another.

NCs (FTDD §10): M1 (trigger B ≤ 0) → `b-zero-exact-identity`; M3 (−αB) and M4 (λ unclamped) → the lse cases; M7 (top2
takes the two largest) → the top2 cases; M44 (QP drops ḣ) → the qp cases.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.ml.barrier_steer_math import steer
from tests.support.sibling_repos import cross_repo_checks_required, workbench_repo

VENDORED = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "barrier-steer-cases.json"
CASES = json.loads(VENDORED.read_text())
QP_ITERS = 200


def run(case: dict):
    head = BarrierProbeHead.from_tensors(case["params"], case["tensors"], eps=case["eps"]).to(dtype=torch.float64)
    h = torch.tensor([case["h_t"]], dtype=torch.float64)
    prev = torch.tensor([case["h_prev"]], dtype=torch.float64)
    b, G = head.value_and_grad(h)
    step = steer(h, prev, b, G, kappa=case["kappa"], delta=case["delta"], alpha=case["alpha"],
                 merge_rule=case["merge_rule"], qp_iters=QP_ITERS)
    return head, h, step


def close(got, want, what):
    want = torch.as_tensor(want, dtype=torch.float64)
    assert torch.allclose(torch.as_tensor(got, dtype=torch.float64), want, rtol=1e-5, atol=1e-6), what


def test_the_rule_and_kind():
    assert CASES["kind"] == "mi.barrier-steer-cases/1" and CASES["rule"] == "mi.barrier-steer/1"
    rules = {c["merge_rule"] for c in CASES["cases"]}
    assert rules == {"lse", "top2", "qp"}


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_every_case_reproduces(case):
    head, h, step = run(case)
    e = case["expected"]
    close(step.B[0], e["B_t"], "B_t")
    assert bool(step.violated[0]) is e["violated"]
    assert bool(step.steered[0]) is e["steered"]
    assert bool(step.degenerate[0]) is e["degenerate_gradient"]
    close(step.h_new[0], e["h_new"], "h_new")
    if not e["steered"]:
        assert torch.equal(step.h_new, h), "an unsteered row is returned bit-identical"
    else:
        close(head.composed(step.h_new)[0], e["B_new"], "B_new")
    lam = step.lam[0]
    if e["lambda"]:
        close(lam, e["lambda"], "lambda")
        positive = [k for k in range(lam.shape[0]) if float(lam[k]) > 0]
        want_active = [] if e["active_set"] == [] else ([0] if e["active_set"] == ["B"] else e["active_set"])
        assert positive == want_active
    else:
        assert torch.equal(lam, torch.zeros_like(lam))
    if case["merge_rule"] == "qp":
        assert int(step.sweeps[0]) == e["qp_sweeps"]
        assert bool(step.converged[0]) is e["qp_converged"]


@pytest.mark.parametrize("rule", ["lse", "top2", "qp"])
def test_the_cases_as_one_batch(rule):
    """Rows sharing one head run together; each row equals its own single-row answer (no cross-row leak)."""
    groups: dict[str, list[dict]] = {}
    for c in CASES["cases"]:
        if c["merge_rule"] == rule:
            groups.setdefault(json.dumps(c["tensors"], sort_keys=True) + json.dumps(c["params"], sort_keys=True)
                              + str((c["alpha"], c["kappa"], c["delta"])), []).append(c)
    batched = [g for g in groups.values() if len(g) > 1]
    assert batched, "the file has at least one head with two cases per rule"
    for group in batched:
        head = BarrierProbeHead.from_tensors(group[0]["params"], group[0]["tensors"],
                                             eps=group[0]["eps"]).to(dtype=torch.float64)
        h = torch.tensor([c["h_t"] for c in group], dtype=torch.float64)
        prev = torch.tensor([c["h_prev"] for c in group], dtype=torch.float64)
        b, G = head.value_and_grad(h)
        step = steer(h, prev, b, G, kappa=group[0]["kappa"], delta=group[0]["delta"], alpha=group[0]["alpha"],
                     merge_rule=rule, qp_iters=QP_ITERS)
        for r, c in enumerate(group):
            close(step.h_new[r], c["expected"]["h_new"], c["name"])


def test_the_vendored_file_is_miworkbenchs_byte_for_byte():
    theirs = workbench_repo() / "docs" / "schemas" / "barrier-steer-cases.json"
    if not theirs.exists():
        if cross_repo_checks_required():
            pytest.fail(f"cross-repo checks required but miWorkbench's case file is not at {theirs}")
        pytest.skip(f"miWorkbench's barrier-steer-cases.json not at {theirs} (070 not checked out there)")
    assert hashlib.sha256(VENDORED.read_bytes()).hexdigest() == hashlib.sha256(theirs.read_bytes()).hexdigest()
