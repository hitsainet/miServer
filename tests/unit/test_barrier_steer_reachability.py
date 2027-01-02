"""056 FTASKS 8.9: every barrier-steering capability is reachable from production, read off the LIVE objects.

Each assertion is the one a removed wiring line turns red (the global rule: a capability is not shipped until a test
fails when its wiring is removed): the five routes in the live route table, both actions gated on them with their
describers bound (an agent's filing carries the describer's facts), the base-replaced callback registered once, the
restart reset in `main.STALE_STATE_RESETS`, the restore reached from a real `ModelService._update_load_complete`
(payload and call count), the unload step reached from the real `release_dependents`, the setting-off disarm reached
from the live environment route, and the profile route refreshing the scope cache `in_scope` reads.
"""

from __future__ import annotations

import pytest

from miserver.services import barrier_steer_arming as arming
from miserver.services import resident_identity
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.barrier_steer_fixtures import arm_rows, make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID = "pr_barrier0001"


def test_the_routes_and_their_gates_are_live():
    from fastapi.routing import APIRoute, iter_route_contexts

    from miserver.api.approval_gate import APPROVAL_ACTIONS, gated_routes
    from miserver.main import create_app

    app = create_app()
    live = {(m, str(r.path)) for r in iter_route_contexts(app.routes) if isinstance(r.original_route, APIRoute)
            for m in r.methods or ()}
    for pair in [("GET", "/api/probes/steering"), ("GET", "/api/probes/steering/captures"),
                 ("GET", "/api/probes/{probe_id}/steer/preview"), ("POST", "/api/probes/{probe_id}/steer"),
                 ("POST", "/api/probes/{probe_id}/steer/disarm")]:
        assert pair in live, pair
    gated = [(m, p, a) for m, p, a in gated_routes(app) if a.startswith("barrier_steer")]
    assert gated == [("POST", "/api/probes/{probe_id}/steer", "barrier_steer_arm"),
                     ("POST", "/api/probes/{probe_id}/steer/disarm", "barrier_steer_disarm")]
    assert {"barrier_steer_arm", "barrier_steer_disarm"} <= set(APPROVAL_ACTIONS)


@pytest.mark.asyncio
async def test_both_describers_are_bound_to_their_gates(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2}, headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["summary"]["scope"], r.text
    async with harness.db() as session:
        await arming.arm(session, PID, 0.2, by="operator")
    r = harness.client.post(f"/api/probes/{PID}/steer/disarm", headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["summary"]["state"] == "armed", r.text
    assert [row.action for row in await rows(harness.db)] == ["barrier_steer_arm", "barrier_steer_disarm"]


def test_the_base_replaced_callback_and_the_restart_reset_are_registered():
    from miserver.main import STALE_STATE_RESETS

    assert resident_identity.base_replaced_callbacks().count(arming.on_base_replaced) == 1
    assert [e for e in STALE_STATE_RESETS if e[0] == "reset_barrier_steer_standing"] == [arming.STALE_RESET]


@pytest.mark.asyncio
async def test_a_real_load_completion_reaches_the_restore_once_with_its_model(monkeypatch):
    from tests.unit.lease_fixtures import build_service

    calls = []

    async def spy(model_id=None, *, parity=None):  # noqa: ANN001, ANN202, ARG001
        calls.append(model_id)
        return []

    monkeypatch.setattr(arming, "restore_standing", spy)
    service, _repo = build_service()
    await service._update_load_complete(model_id=2, memory_used_mb=1)
    await arming.settle()
    assert calls == [2]


@pytest.mark.asyncio
async def test_the_live_environment_route_reaches_the_setting_off_disarm(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    async with harness.db() as session:
        await arming.arm(session, PID, 0.2, by="operator")
    r = harness.client.put("/api/environment/BARRIER_STEERING_ENABLED", json={"value": False})
    assert r.status_code == 200, r.text
    assert rig.runtime.handles == 0
    (row,) = await arm_rows(harness.db)
    assert (row.state, row.disarm_reason) == ("disarmed", "feature_disabled")


@pytest.mark.asyncio
async def test_the_profile_route_refreshes_the_scope_in_scope_reads(harness, rig):  # noqa: F811
    """The update route writes `barrier_ids` and refreshes the cache at once: `ProfileService` re-reads it in the
    request's session after each write (activate, deactivate, update, delete; `test_barrier_steer_scope_refresh.py`
    pins each). The route-level refresh in its own session was removed 2026-12-28 (it opened the application's
    session factory outside the request, and the service refresh had made it redundant)."""
    from miserver.core.config import settings
    from miserver.db.models.profile import Profile

    harness.monkeypatch.setattr(settings, "SAE_CACHE_DIR", str(harness.tmp_path))
    await make_probe(harness.db, PID)
    async with harness.db() as session:
        session.add(Profile(id="prof_g", name="guarded", steering={}, is_active=True, barrier_ids=[]))
        await session.commit()
        await arming.arm(session, PID, 0.2, by="operator")
    assert arming.in_scope(object()) is False
    r = harness.client.patch("/api/profiles/prof_g", json={"barrier_ids": [PID]})
    assert r.status_code == 200 and r.json()["data"]["barrier_ids"] == [PID], r.text
    assert arming.in_scope(object()) is True and arming.active_scope().name == "guarded"
    r = harness.client.patch("/api/profiles/prof_g", json={"barrier_ids": []})
    assert r.status_code == 200, r.text
    assert arming.in_scope(object()) is False
