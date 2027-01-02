"""ENH-018 049 (FR-049.17): the `sensing` group of miWorkbench 057's steering case file, run against BOTH services.

One rule, theta = max(floor, epsilon * max_activation), floor 0.01 (miWorkbench's capture floor). A cluster member
without a usable max_activation refuses SENSING_THRESHOLD_MISSING naming it; a circuit edge with such an endpoint is
reported `no_activation_threshold`. The vendored file is pinned byte-identical by `test_steering_contracts_sync.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from miserver.core.config import Settings, settings
from miserver.core.errors import SensingThresholdMissing
from miserver.services.circuit_sensing_service import CircuitSensingService
from miserver.services.sensing_service import SensingService

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "steering-document-cases.json")
                   .read_text())
SENSING = [c for c in CASES["cases"] if c["group"] == "sensing"]
TOL = CASES["tolerance"]


def _expect(case: dict) -> dict:
    e = case["expect"]
    return e.get("miserver", e)


def _profile(max_activation, epsilon, floor):
    member = {"feature_idx": 7, "strength": 1.0}
    if max_activation is not None:
        member["max_activation"] = max_activation
    return SimpleNamespace(id="prof_case", cluster_meta={
        "members": [member], "sensing": {"epsilon": epsilon, "theta_floor": floor}})


def test_the_group_is_present():
    assert {c["id"] for c in SENSING} >= {"sensing_max_1", "sensing_max_0_05", "sensing_max_missing",
                                         "sensing_max_0"}


def test_the_shared_values_are_the_configured_defaults():
    """The file's epsilon and floor are miServer's defaults for both services (not only the cases' inputs)."""
    shared = CASES["sensing"]
    fields = Settings.model_fields
    assert fields["SENSING_THETA_FLOOR"].default == shared["floor"]
    assert fields["CIRCUIT_SENSING_THETA_FLOOR"].default == shared["floor"]
    assert fields["SENSING_EPSILON"].default == shared["epsilon"]
    assert fields["CIRCUIT_SENSING_EPSILON"].default == shared["epsilon"]
    assert shared["missing_max_activation"] == "refuse"


@pytest.mark.parametrize("case", SENSING, ids=lambda c: c["id"])
def test_cluster_sensing_answers_the_case(case):
    inp, exp = case["input"], _expect(case)
    profile = _profile(inp["max_activation"], inp["epsilon"], inp["floor"])
    if exp["outcome"] == "refused":
        with pytest.raises(SensingThresholdMissing) as e:
            SensingService().build_config(profile)
        assert e.value.code == exp["code"]
        assert e.value.details["members"] == [7]
        return
    config = SensingService().build_config(profile)
    assert config.thresholds.tolist() == pytest.approx([exp["theta"]], rel=TOL["rtol"], abs=TOL["atol"])


@pytest.mark.parametrize("case", SENSING, ids=lambda c: c["id"])
def test_circuit_edge_theta_answers_the_case(case):
    inp, exp = case["input"], _expect(case)
    theta = CircuitSensingService._theta(inp["max_activation"], inp["epsilon"], inp["floor"])
    if exp["outcome"] == "refused":
        assert theta == float("inf")
        assert exp.get("circuit_edge_report") == "no_activation_threshold"
        return
    assert theta == pytest.approx(exp["theta"], rel=TOL["rtol"], abs=TOL["atol"])


def test_the_default_floor_serves_the_0_05_case_without_an_override():
    """With no document override the configured floor alone gives the 0.05 case its 0.01 (floor 0.0 gave 0.005)."""
    profile = SimpleNamespace(id="p", cluster_meta={"members": [
        {"feature_idx": 7, "strength": 1.0, "max_activation": 0.05}]})
    assert SensingService().build_config(profile).thresholds.tolist() == pytest.approx([0.01])
    assert settings.SENSING_THETA_FLOOR == pytest.approx(0.01)
