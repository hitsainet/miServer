"""ENH-018 049 (FR-049.21, .22; F-13, M10): one named parity rule, inclusive, called by both gates.

The watchlist caller's spy is in `test_jlens_watch_arming.py::TestParity` (it needs the real arm on a tiny model).
"""

from __future__ import annotations

import math

import pytest

from miserver.core.config import settings
from miserver.services import parity_rule
from miserver.services.probe_parity import ParityReport, VectorResult


def _up(x: float) -> float:
    return math.nextafter(x, math.inf)


@pytest.mark.parametrize("kind,doc,kw", [
    ("probe", 0.05, {"dtype_matched": False}),
    ("probe", 0.05, {"dtype_matched": True, "threshold": 40.0}),
    ("watchlist", 0.003, {}),
])
def test_boundary_inclusive(kind, doc, kw):
    """A difference exactly at the gate passes; one ulp above fails (M10: `<=` to `<` fails the first)."""
    gate = parity_rule.gate_tolerance(kind, doc, **kw)
    assert parity_rule.passes(gate, gate) is True
    assert parity_rule.passes(_up(gate), gate) is False


def test_the_floors_by_kind():
    assert parity_rule.floor("watchlist") == 0.0
    assert parity_rule.gate_tolerance("watchlist", 0.003) == 0.003
    assert parity_rule.floor("probe", dtype_matched=False) == settings.PROBE_PARITY_SCORE_TOLERANCE
    assert parity_rule.floor("probe", dtype_matched=True, threshold=1.0) == settings.PROBE_PARITY_MATCHED_DTYPE_FLOOR
    assert parity_rule.floor("probe", dtype_matched=True, threshold=100.0) == pytest.approx(
        settings.PROBE_PARITY_MATCHED_RELATIVE_FLOOR * 100.0)
    assert parity_rule.gate_tolerance("probe", 0.5, dtype_matched=False) == 0.5  # more slack is honoured
    with pytest.raises(ValueError):
        parity_rule.floor("circuit")


def _report(diff: float, *, expected=1.0, threshold=1.0, tolerance=0.05, matched=False) -> ParityReport:
    return ParityReport(tolerance=tolerance, threshold=threshold, dtype={"matched": matched},
                        vectors=[VectorResult(index=0, combined_diff=diff, expected_score=expected)])


def test_the_probe_gate_is_inclusive_at_its_tolerance():
    gate = settings.PROBE_PARITY_SCORE_TOLERANCE
    assert _report(gate).passed is True
    assert _report(_up(gate)).passed is False


def test_the_probe_gate_calls_the_rule(monkeypatch):
    """Spy: the probe gate's verdict and tolerance come from `parity_rule` (inline them and the counts fail)."""
    calls: dict[str, list] = {"passes": [], "gate_tolerance": []}
    real_passes, real_gate = parity_rule.passes, parity_rule.gate_tolerance

    def passes(worst, tolerance):
        calls["passes"].append((worst, tolerance))
        return real_passes(worst, tolerance)

    def gate_tolerance(kind, doc, **kw):
        calls["gate_tolerance"].append((kind, doc, kw))
        return real_gate(kind, doc, **kw)

    monkeypatch.setattr(parity_rule, "passes", passes)
    monkeypatch.setattr(parity_rule, "gate_tolerance", gate_tolerance)
    report = _report(0.07, threshold=40.0, tolerance=0.05, matched=True)
    assert report.passed is True
    assert calls["passes"] == [(0.07, pytest.approx(max(0.1, 0.006 * 40.0)))]
    assert calls["gate_tolerance"][0] == ("probe", 0.05, {"dtype_matched": True, "threshold": 40.0})


def test_verdicts_within_tolerance_counts_the_boundary_vector():
    """FR-049.22: a vector at bar + 0.05 under a 0.125 gate counts; one beyond does not; the exact boundary
    (bar - 0.125, representable) counts (a `<` count misses it)."""
    report = ParityReport(tolerance=0.125, threshold=2.0, dtype={"matched": False}, vectors=[
        VectorResult(index=0, combined_diff=0.0, expected_score=2.05),
        VectorResult(index=1, combined_diff=0.0, expected_score=1.0),
        VectorResult(index=2, combined_diff=0.0, expected_score=1.875),
    ])
    assert report.verdicts_within_tolerance == 2
    details = report.as_details()
    assert details["verdicts_within_tolerance"] == 2
    assert details["parity_rule"] == "miserver.parity-rule/1"


def test_no_bar_reports_no_flip_count():
    assert _report(0.0, threshold=None).verdicts_within_tolerance is None
