"""ENH-016 047 P3 (FTASKS 4.6, 4.7, 4.9): the arm, disarm and delete routes on the LIVE app.

An agent's arm on a blocking lens with no standing `watch` override answers `202` pending `jlens_ungated_use` and arms
nothing; once approved, the override carries that approval's id and the watchlist is armed (M48: remove the route's
`when` gate and the agent's arm is refused instead of waiting). The route's `x-approval-when` marker is read from the
live OpenAPI. These tests call `create_app()`, so removing a route or its registration turns them red.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from miserver.api.dependencies import get_inference_service
from miserver.db.models.jlens_lens import JLensOverride
from miserver.services import jlens_mount
from miserver.services.jlens_watch_runtime import JLensWatchState
from miserver.services.layer_readers import LayerReaders
from tests.support.jlens_mount_fixtures import RecordingInference
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.services.test_jlens_watch_arming import LENS_ID, world  # noqa: F401 - fixture

AGENT = {"X-miLLM-Agent": "agent:test-bot"}
MARKER = "state:jlens_lens_blocking_no_watch_override"


def _app(world, inference=None):
    return app_with_db(world.db, {get_inference_service: lambda: inference or RecordingInference()})


async def test_the_operator_arms_disarms_and_deletes_through_the_routes(world):
    await world.add_lens("go")
    wl = await world.add_watchlist()
    inference = RecordingInference()
    async with client_for(_app(world, inference)) as c:
        r = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={"windows": ["all"]})
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        assert (data["watchlist_id"], data["windows"], data["layers"], data["layers_placed_now"]) == (
            wl.id, ["all"], [0, 1], [0, 1])
        assert (data["lens_id"], data["lens_gate"], data["ungated_override"], data["identity_check"]) == (
            LENS_ID, "go", False, "match")
        assert len(data["cost_lines"]) == 2 and data["parity"]["passed"] is True
        # Parity and the cost measurement each ran in one admission slot.
        assert inference.calls == 2
        assert JLensWatchState().get(wl.id) is not None
        busy = await c.delete(f"/api/jlens/watchlists/{wl.id}")
        assert busy.status_code == 409 and busy.json()["error"]["code"] == "JLENS_IN_USE"
        off = await c.post(f"/api/jlens/watchlists/{wl.id}/disarm")
        assert off.status_code == 200 and off.json()["data"]["armed"] is False
        assert LayerReaders().handles() == {} and jlens_mount.placed_count(LENS_ID) == 0
        gone = await c.delete(f"/api/jlens/watchlists/{wl.id}")
        assert gone.status_code == 200 and gone.json()["data"] == {"watchlist_id": wl.id, "events_removed": 0}
        missing = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={})
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "WATCHLIST_NOT_FOUND"


async def test_an_operator_arm_on_an_ungated_lens_names_the_override(world):
    await world.add_lens(None)
    wl = await world.add_watchlist()
    async with client_for(_app(world)) as c:
        r = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={})
        assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_UNGATED", r.text
        ok = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={"acknowledge_ungated": True, "reason": "pilot"})
        assert ok.status_code == 200, ok.text
        data = ok.json()["data"]
        assert data["ungated_override"] is True and data["lens_gate"] == "ungated"
        approval = (await c.get(f"/api/approvals/{data['override_approval_id']}")).json()["data"]
        assert (approval["action"], approval["decided_by"]) == ("jlens_ungated_use", "operator")


async def test_an_agents_arm_waits_then_arms_under_its_approval(world):
    """M48: the arm route's `when` gate."""
    await world.add_lens(None)
    wl = await world.add_watchlist()
    async with client_for(_app(world)) as c:
        r = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={"reason": "agent pilot"}, headers=AGENT)
        assert r.status_code == 202, r.text
        assert r.headers.get("X-miLLM-Approval") == "pending"
        approval_id = r.json()["data"]["approval_id"]
        assert JLensWatchState().armed() == [] and LayerReaders().handles() == {}
        async with world.db() as s:
            assert (await s.execute(select(JLensOverride))).scalars().all() == []
        ok = await c.post(f"/api/approvals/{approval_id}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
    armed = JLensWatchState().get(wl.id)
    assert armed is not None and armed.extra["override_approval_id"] == approval_id
    async with world.db() as s:
        (override,) = (await s.execute(select(JLensOverride))).scalars().all()
    assert (override.approval_id, override.requested_by, override.use_class) == (approval_id, "agent:test-bot",
                                                                                 "watch")
    assert (await world.row(wl.id)).override_approval_id == approval_id


@pytest.mark.parametrize("decision", ["go", "go_at_larger_scale"])
async def test_an_agents_arm_on_an_open_lens_runs_at_once(world, decision):
    await world.add_lens(decision)
    wl = await world.add_watchlist()
    async with client_for(_app(world)) as c:
        r = await c.post(f"/api/jlens/watchlists/{wl.id}/arm", json={}, headers=AGENT)
    assert r.status_code == 200, r.text
    assert r.json()["data"]["lens_gate"] == decision


async def test_the_arm_routes_marker_is_published(world):
    async with client_for(_app(world)) as c:
        spec = (await c.get("/openapi.json")).json()
    op = spec["paths"]["/api/jlens/watchlists/{watchlist_id}/arm"]["post"]
    assert op.get("x-approval-when") == MARKER
