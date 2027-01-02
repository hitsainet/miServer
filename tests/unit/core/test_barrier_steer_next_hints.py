"""056 11.1 (FR-056.46): each barrier-steering refusal names the tool that resolves it as `error.next`, and the
published `next-tool-hints.json` carries every one.

The gate walk (`tests/unit/services/test_barrier_steer_arming.py`) asserts the hint each REAL raise site sends, site
overrides included; `tests/unit/api/test_barrier_steer_routes.py` asserts it reaches the envelope. This file holds the
class defaults, which every raise site without its own `next_tool=` inherits.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miserver.core import errors, next_tools

ROOT = Path(__file__).resolve().parents[3]

CLASS_HINTS = {
    "BarrierSteerDisabledError": "miserver_set_environment",
    "BarrierSteerScopeUndefinedError": None,
    "BarrierSteerNotSteerableError": "miserver_arm_probe",
    "BarrierSteerAcceptanceMissingError": "start_barrier_acceptance",
    "BarrierSteerAcceptanceStaleError": "start_barrier_acceptance",
    "BarrierSteerAlphaOutOfRangeError": "miserver_arm_barrier_steering",
    "BarrierSteerParityRequiredError": "miserver_probe_parity",
    "BarrierSteerCompositionMismatchError": "miserver_barrier_steering_status",
    "BarrierSteerLimitError": "miserver_disarm_barrier_steering",
    "BarrierSteerArmedError": "miserver_disarm_barrier_steering",
    "BarrierSteerFailedError": None,  # a /v1 503: the OpenAI shape never carries `error.next`
}


def test_every_barrier_refusal_class_is_listed():
    found = {name for name, cls in vars(errors).items()
             if isinstance(cls, type) and issubclass(cls, errors.BarrierSteerError) and cls is not errors.BarrierSteerError}
    assert found == set(CLASS_HINTS), found ^ set(CLASS_HINTS)


@pytest.mark.parametrize("name", sorted(CLASS_HINTS))
def test_each_refusal_class_names_its_fix(name):
    cls = getattr(errors, name)
    assert cls("m").next_tool == CLASS_HINTS[name]
    if CLASS_HINTS[name] is not None:
        assert cls.__dict__.get("next_tool") == CLASS_HINTS[name], "a class-level hint (both walkers read it)"


def test_every_barrier_hint_is_published():
    published = set(json.loads((ROOT / "docs" / "schemas" / "next-tool-hints.json").read_text())["next_tools"])
    wanted = {h for h in CLASS_HINTS.values() if h} | {
        "miserver_upload_probe_weights",  # gate 8, part steer_parity_file (a site override)
        "miserver_preview_barrier_steering",  # the operator's arm without its confirm token
    }
    assert wanted <= published == next_tools.ALL
