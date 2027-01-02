"""056 finding C: the admin UI's example answers are the server's own shapes.

The page read `scope.profile_name`, a top-level `comparison` and `disarm_reason`; the server sends `scope.profile`,
`scope.comparison` and `reason`. Its tests rendered a hand-written stand-in with the page's names, so they passed while
the live page said "No active profile names a steering barrier". The UI tests now render
`admin-ui/src/test/fixtures/barrierSteering.json`, and this file checks it against the server: every key in it is one the
schema declares, and every key the live routes answer is in it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from miserver.api.schemas.barrier_steer import (
    BarrierSteerCaptures,
    BarrierSteeringStatus,
    BarrierSteerPreview,
)
from tests.unit.approval_fixtures import harness  # noqa: F401
from tests.unit.barrier_steer_fixtures import make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

FIXTURE = json.loads((Path(__file__).resolve().parents[3] / "admin-ui/src/test/fixtures/barrierSteering.json").read_text())
PID = "pr_barrier0001"


def _undeclared(given: Any, declared: Any, at: str) -> list[str]:
    """Keys of `given` the schema's dump does not carry (pydantic drops an unknown key silently)."""
    if isinstance(given, dict) and isinstance(declared, dict):
        out = [f"{at}.{k}" for k in given if k not in declared]
        return out + [p for k in given if k in declared for p in _undeclared(given[k], declared[k], f"{at}.{k}")]
    if isinstance(given, list) and isinstance(declared, list):
        return [p for i, (g, d) in enumerate(zip(given, declared, strict=True)) for p in _undeclared(g, d, f"{at}[{i}]")]
    return []


@pytest.mark.parametrize(("part", "schema"), [("status", BarrierSteeringStatus), ("preview", BarrierSteerPreview),
                                              ("captures", BarrierSteerCaptures)])
def test_every_key_the_ui_renders_is_one_the_server_declares(part, schema):
    given = FIXTURE[part]
    assert _undeclared(given, schema.model_validate(given).model_dump(), part) == []


@pytest.mark.asyncio
async def test_the_fixture_has_every_key_the_live_routes_answer(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    preview = harness.client.get(f"/api/probes/{PID}/steer/preview", params={"alpha": 0.2}).json()["data"]
    assert preview["refusal"] is None
    assert set(FIXTURE["preview"]) == set(preview)
    assert set(FIXTURE["preview"]["facts"]) == set(preview["facts"])
    armed = harness.client.post(f"/api/probes/{PID}/steer",
                                json={"alpha": 0.2, "confirm_token": preview["confirm_token"]})
    assert armed.status_code == 200, armed.text
    live = harness.client.get("/api/probes/steering").json()["data"]
    assert set(FIXTURE["status"]) == set(live)
    assert set(FIXTURE["status"]["scope"]) == set(live["scope"])
    assert set(FIXTURE["status"]["layers"][0]) == set(live["layers"][0])
    assert set(FIXTURE["status"]["layers"][0]["barriers"][0]) == set(live["layers"][0]["barriers"][0])
    harness.client.post(f"/api/probes/{PID}/steer/disarm")
    (gone,) = harness.client.get("/api/probes/steering").json()["data"]["recent_disarms"]
    assert set(FIXTURE["status"]["recent_disarms"][0]) == set(gone)
