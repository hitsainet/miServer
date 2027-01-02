"""055 FTASKS 6.2 (FR-055.20): the capacity reading gains one line per nonlinear architecture, each measured through
`probe_cost.measure` on a head of that type's DEFAULT shape at the served width.

M13 (FTDD §10): drop the `mlp` or the `barrier_mlp` line → `test_capacity_lines_per_architecture` red. The
`barrier_mlp` half joined 2026-12-28 (070's paper head, rule `max`), with the estimator reading a nonlinear head's own
line (`probe_limits.estimated_cost`).
"""

from __future__ import annotations

import pytest
import torch

from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.ml.mlp_probe_head import MlpProbeHead
from miserver.ml.probe_architectures import DEFAULT_PARAMS
from miserver.services import probe_capacity_measure as pcm
from miserver.services import probe_cost
from miserver.services.probe_cost import ProbeCost
from tests.unit.f25_fixtures import word_model


def test_synthetic_mlp_probe_has_the_default_shape():
    armed = pcm.synthetic_probe("mean", d_model=16, layer=1, architecture="mlp")
    assert isinstance(armed.head, MlpProbeHead)
    widths = [w.shape[0] for w, _ in armed.head.layers]
    assert widths == [*DEFAULT_PARAMS["mlp"]["hidden_widths"], 1]
    assert armed.head.layers[0][0].shape[1] == 16
    assert armed.head.activation == DEFAULT_PARAMS["mlp"]["activation"]
    assert armed.rule == "mean" and armed.probe_id == "capacity-mlp"


def test_synthetic_linear_probe_is_unchanged():
    armed = pcm.synthetic_probe("attention", d_model=16, layer=1)
    assert armed.probe_id == "capacity-attention" and armed.head.attention_query is not None


def test_capacity_lines_per_architecture(monkeypatch):
    """The reading has the rule lines and the `mlp` line; each is ONE `measure` call; the method names it."""
    calls: list[tuple[str, str]] = []

    def measure(armed, *, device, d_model, k, dtype=torch.float32, first_on_layer=True):
        calls.append((armed.probe_id, type(armed.head).__name__))
        own = 0.5 if isinstance(armed.head, MlpProbeHead) else 0.9 if isinstance(armed.head, BarrierProbeHead) else 0.1
        return ProbeCost(decode_ms=own, prefill_ms_per_1k=own, layer_fixed_ms=0.01,
                         layer_fixed_prefill_ms_per_1k=0.01, layer=armed.layer, device=str(device), k=k,
                         measured_at="t")

    monkeypatch.setattr(probe_cost, "measure", measure)
    monkeypatch.setattr(pcm, "_clock", lambda fn, devices: (fn(), 1.0)[1])
    reading = pcm.measure_resident(word_model(), prefill_tokens=8, context_tokens=4, steps=2, repeats=1, k=1)
    assert set(reading.lines) == {"mean", "max", "attention", "mlp", "barrier_mlp"}
    assert sorted(calls) == sorted([("capacity-mean", "ProbeHead"), ("capacity-max", "ProbeHead"),
                                    ("capacity-attention", "ProbeHead"), ("capacity-mlp", "MlpProbeHead"),
                                    ("capacity-barrier_mlp", "BarrierProbeHead")])
    assert reading.lines["mlp"]["decode_own_ms"] == 0.5
    assert reading.lines["barrier_mlp"]["decode_own_ms"] == 0.9
    assert "mlp (rule mean)" in reading.method and "barrier_mlp (rule max)" in reading.method


def test_the_synthetic_mlp_line_really_scores(monkeypatch):
    """The real `measure` (timer stubbed to run the closure) scores the default-shape MLP through `observe`."""
    ran = []
    monkeypatch.setattr(probe_cost, "_timer", lambda fn, k, dev: (fn(), ran.append(1), 0.2)[2])
    armed = pcm.synthetic_probe("mean", d_model=16, layer=1, architecture="mlp")
    cost = probe_cost.measure(armed, device="cpu", d_model=16, k=1)
    assert len(ran) == 4 and cost.layer == 1


def test_synthetic_barrier_probe_has_the_default_shape():
    """070's paper head: K = 4, d → 2048 → 1024 → 512 → 256 → 1, LayerNorm, exact GELU; rule `max`."""
    armed = pcm.synthetic_probe("max", d_model=16, layer=1, architecture="barrier_mlp")
    assert isinstance(armed.head, BarrierProbeHead)
    params = DEFAULT_PARAMS["barrier_mlp"]
    assert armed.head.k == params["k"] == 4
    assert [w.shape[1] for w in armed.head.weights] == [*params["per_barrier"]["hidden_widths"], 1]
    assert armed.head.weights[0].shape[2] == 16 and armed.head.norms is not None
    assert armed.head.activation == params["per_barrier"]["activation"]
    assert armed.rule == "max" and armed.probe_id == "capacity-barrier_mlp"


def test_the_synthetic_barrier_line_really_scores(monkeypatch):
    ran = []
    monkeypatch.setattr(probe_cost, "_timer", lambda fn, k, dev: (fn(), ran.append(1), 0.2)[2])
    armed = pcm.synthetic_probe("max", d_model=16, layer=1, architecture="barrier_mlp")
    cost = probe_cost.measure(armed, device="cpu", d_model=16, k=1)
    assert len(ran) == 4 and cost.layer == 1


def _measurement(lines):
    from types import SimpleNamespace

    return SimpleNamespace(lines=lines, dense=lines.get("mean"), measured_at=None)


def _line(own):
    return {"decode_own_ms": own, "decode_fixed_ms": 0.01, "prefill_own_ms_per_1k": own,
            "prefill_fixed_ms_per_1k": 0.01}


@pytest.mark.parametrize(("architecture", "rule", "expected"), [
    ("mlp", "mean", 0.5), ("barrier_mlp", "max", 0.9), ("linear", "max", 0.2), (None, "mean", 0.1),
])
def test_the_estimate_prices_a_nonlinear_head_at_its_own_line(architecture, rule, expected):
    """055 debt (2026-12-28): an unmeasured MLP or barrier probe is priced at its architecture's line, not the linear
    line of its rule (which under-stated it by the head's own cost)."""
    from miserver.services.probe_limits import estimated_cost

    m = _measurement({"mean": _line(0.1), "max": _line(0.2), "mlp": _line(0.5), "barrier_mlp": _line(0.9)})
    assert estimated_cost(m, rule, 3, "cpu", architecture).decode_ms == expected


def test_a_measurement_before_the_architecture_line_falls_back_to_the_rule_line():
    from miserver.services.probe_limits import estimated_cost

    m = _measurement({"mean": _line(0.1), "max": _line(0.2)})
    assert estimated_cost(m, "max", 3, "cpu", "barrier_mlp").decode_ms == 0.2


def test_the_preview_passes_each_probes_architecture_to_the_estimate():
    """The wiring: `probe_limits.preview`'s one `estimated_cost` call carries the probe's `architecture_type`."""
    import ast
    import inspect

    from miserver.services import probe_limits

    tree = ast.parse(inspect.getsource(probe_limits.preview))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "estimated_cost"]
    assert len(calls) == 1 and len(calls[0].args) == 5
    fifth = calls[0].args[4]
    assert isinstance(fifth, ast.Call) and getattr(fifth.func, "id", None) == "getattr"
    assert [a.value for a in fifth.args[1:] if isinstance(a, ast.Constant)] == ["architecture_type", None]


@pytest.mark.parametrize("architecture", ["kernel"])
def test_an_unbuilt_architecture_is_refused(architecture):
    with pytest.raises(ValueError):
        pcm.synthetic_probe("mean", d_model=16, layer=1, architecture=architecture)
