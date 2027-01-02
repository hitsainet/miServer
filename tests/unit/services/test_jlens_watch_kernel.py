"""ENH-016 047 task 2.2 (FR-047.4): the one scoring kernel on golden activations, CPU, float32.

The cases are the vendored `docs/schemas/jlens-handoff-cases.json` (miWorkbench 051, byte-identical). The runner reads the file's own
`golden_relative_tolerance` and runs every scoring case: the count run equals the file's, and both aggregations are
covered on activations where the maximum and the mean differ.

Negative controls (0xcc/reviews/047_controls_2026-12-10.md): M4 (the control-mean subtraction dropped), M49 (`max`
hard-wired in `window_score`), M50 (the final norm applied under `/1`), M51 (the runner's loop body dropped).
The spy that the LIVE context calls `layer_logits` once per watched layer per pass (task 2.3, NC M5) needs the live
context of P2 and lands there.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from miserver.services import jlens_watch_kernel as k
from miserver.services.jlens_watch_registry import DEFINITIONS, REFERENCE_DEFINITION_ID
from tests.support.jlens_watch_fixtures import scoring_cases_file

REF = DEFINITIONS[REFERENCE_DEFINITION_ID]


class _ScaledRMSNorm(torch.nn.Module):
    """A norm a model would offer: RMS normalisation with a non-unit weight, so applying it changes every score."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 2.0, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


def _close(got: float, expected: float, rel: float) -> bool:
    # Relative to the expected magnitude, with the same figure as an absolute floor for values near zero (a
    # difference of two logits can cancel to ~0, where a purely relative bound is meaningless).
    return math.isclose(got, expected, rel_tol=rel, abs_tol=rel)


def test_every_golden_case_reproduces_within_the_files_tolerance():
    data = scoring_cases_file()
    rel = float(data["golden_relative_tolerance"])
    cases = data["scoring_cases"]
    assert cases, "the cases file holds no scoring case: the runner would assert nothing"
    ran, aggregations, failures = 0, set(), []
    for case in cases:
        definition = DEFINITIONS[case["definition_id"]]
        # Offer a real norm: `/1` must not apply it (M50).
        got = k.score_case(case, definition, model_norm=_ScaledRMSNorm(int(case["d_model"])))
        expected = case["expected"]
        per = got["per_position"]
        assert list(per.shape) == [len(expected["per_position"]), len(expected["per_position"][0])], case["name"]
        for p, row in enumerate(expected["per_position"]):
            for c, value in enumerate(row):
                if not _close(float(per[p, c]), value, rel):
                    failures.append((case["name"], "position", p, c, float(per[p, c]), value))
        assert set(got["windows"]) == set(expected["windows"]), case["name"]
        for window, values in expected["windows"].items():
            score = got["windows"][window]
            if values is None:
                assert score is None, (case["name"], window)
                continue
            for c, value in enumerate(values):
                if not _close(float(score[c]), value, rel):
                    failures.append((case["name"], window, c, float(score[c]), value))
        aggregations.add(case["window_aggregation"])
        ran += 1
    assert not failures, failures[:10]
    assert ran == len(cases)
    assert aggregations == {"mean", "max"}


@pytest.mark.parametrize("aggregation", ["mean", "max"])
def test_the_cases_maximum_and_mean_differ_so_a_hard_wired_aggregation_is_caught(aggregation):
    """M49's precondition: under each aggregation, at least one case's other aggregation gives another number."""
    other = {"mean": "max", "max": "mean"}[aggregation]
    differs = False
    for case in scoring_cases_file()["scoring_cases"]:
        if case["window_aggregation"] != aggregation:
            continue
        per = torch.tensor(case["expected"]["per_position"], dtype=torch.float64)
        wrong = k.AGGREGATIONS[other](per)
        right = torch.tensor(case["expected"]["windows"]["all"], dtype=torch.float64)
        differs |= bool((wrong - right).abs().max() > 1e-3)
    assert differs


def test_the_norm_changes_the_score_and_slash_1_applies_none():
    torch.manual_seed(0)
    d = 8
    h, J, W = torch.randn(5, d), torch.eye(d) + 0.3 * torch.randn(d, d), torch.randn(4, d)
    norm = _ScaledRMSNorm(d)
    raw = k.layer_logits(J, h, None, W)
    normed = k.layer_logits(J, h, norm, W)
    assert (raw - normed).abs().max() > 1e-2
    assert k.resolve_norm(REF, norm) is None

    class _WithNorm:
        final_norm = True

    assert k.resolve_norm(_WithNorm(), norm) is norm


def test_the_first_piece_of_a_multi_piece_token_is_read():
    W_U = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    rows = k.unembedding_rows(W_U, [[7, 2], [3]], [[9]])
    assert rows.dtype == torch.float32
    assert torch.equal(rows, W_U[[7, 3, 9]])


def test_position_scores_subtract_the_control_mean_then_average_layers():
    z0 = torch.tensor([[1.0, 2.0, 10.0, 20.0]])  # two concepts, two controls
    z1 = torch.tensor([[3.0, 4.0, 0.0, 2.0]])
    s = k.position_scores([z0, z1], n_concepts=2)
    assert torch.allclose(s, torch.tensor([[((1 - 15) + (3 - 1)) / 2, ((2 - 15) + (4 - 1)) / 2]]))
    assert torch.allclose(k.position_scores([z0, z1], 2, uses_controls=False), torch.tensor([[2.0, 3.0]]))


def test_window_score_applies_the_carried_aggregation_and_none_for_an_empty_window():
    s = torch.tensor([[1.0, -1.0], [3.0, 5.0], [8.0, 0.0]])
    mask = torch.tensor([True, True, False])
    assert torch.equal(k.window_score(s, mask, "mean"), torch.tensor([2.0, 2.0]))
    assert torch.equal(k.window_score(s, mask, "max"), torch.tensor([3.0, 5.0]))
    assert k.window_score(s, torch.zeros(3, dtype=torch.bool), "max") is None
    with pytest.raises(ValueError):
        k.window_score(s, mask, "median")


def test_the_lens_dtype_is_kept_and_the_result_is_float32():
    torch.manual_seed(1)
    d = 8
    J = (torch.eye(d) + 0.1 * torch.randn(d, d)).to(torch.bfloat16)
    z = k.layer_logits(J, torch.randn(3, d), None, torch.randn(2, d))
    assert z.dtype == torch.float32 and z.shape == (3, 2)


class _Shapes(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[str, tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor):
                self.shapes.append((str(func), tuple(t.shape)))
        return out


def test_no_tensor_of_n_vocab_rows_is_made():
    """FR-047.4: only the concept and control rows of W_U are used; no `n_vocab`-row product exists."""
    n_vocab, d, T = 1009, 8, 6  # a vocabulary size no other dimension shares
    torch.manual_seed(2)
    W_U, J, h = torch.randn(n_vocab, d), torch.randn(d, d), torch.randn(T, d)
    with _Shapes() as spy:
        rows = k.unembedding_rows(W_U, [[17, 4], [9], [500]], [[2], [1000]])
        z = k.layer_logits(J, h, None, rows)
        scores = k.position_scores([z], n_concepts=3)
        k.window_score(scores, torch.ones(T, dtype=torch.bool), "max")
    assert spy.shapes, "the spy saw no operation: it would assert nothing"
    assert not [s for s in spy.shapes if n_vocab in s[1]], spy.shapes


def test_layer_logits_takes_no_unembedding_bias():
    """ENH-018 049 (FR-049.18, F-16): the reference definition excludes the unembedding bias, so the kernel has no
    argument through which one could be added (it used to take `b_rows`, gathered at arming from `lm_head.bias`)."""
    import inspect

    assert list(inspect.signature(k.layer_logits).parameters) == ["J", "h", "final_norm", "W_rows"]
