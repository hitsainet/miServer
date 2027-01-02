"""056 FTASKS 2.1, 2.5, 2.6, 3.1a, 3.3, 3.3a, 3.7, 6.7, 8.1, 8.12 through the LIVE app (`create_app`).

Routes: the five in the live table, `/steering` and `/steering/captures` declared before `/{probe_id}` (a probe whose
id is `steering` cannot shadow them); an agent's arm files exactly one `barrier_steer_arm` row `{probe_id, alpha}` and
arms nothing until approved, when the replay re-runs the gates; a refusing describer files nothing; the operator's arm
needs the confirm token (D35); an agent's disarm files one `barrier_steer_disarm` row `{probe_id}`.
Settings: every BARRIER_STEER_* key is a runtime key and a guard key and not operator-only; an agent's write of each
files one `guard_setting_write` row `{key, value}` and changes nothing until approved (T-CAP-4 for the capture keys);
the 24 h cap and the past-time refusal on the time boxes.
"""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime, timedelta

import pytest

from miserver.core.config import settings
from miserver.services import barrier_steer_arming as arming
from miserver.services import runtime_settings as rs
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.barrier_steer_fixtures import arm_rows, make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID = "pr_barrier0001"
BARRIER_KEYS = sorted(k for k in rs.RUNTIME_KEYS if k.startswith("BARRIER_STEER"))
ROUTES = {("GET", "/api/probes/steering"), ("GET", "/api/probes/steering/captures"),
          ("GET", "/api/probes/{probe_id}/steer/preview"), ("POST", "/api/probes/{probe_id}/steer"),
          ("POST", "/api/probes/{probe_id}/steer/disarm")}


def _live_routes(app):  # noqa: ANN001, ANN202
    from fastapi.routing import APIRoute, iter_route_contexts

    out = []
    for route in iter_route_contexts(app.routes):
        if isinstance(route.original_route, APIRoute):
            for method in route.methods or ():
                out.append((method, str(route.path)))
    return out


# ── 8.1 the live route table and its order ──────────────────────────────────────────────────────────────────────


def test_the_routes_are_in_the_live_table_and_the_reads_precede_the_probe_id_route():
    from miserver.api.approval_gate import gated_routes
    from miserver.main import create_app

    app = create_app()
    live = _live_routes(app)
    assert ROUTES <= set(live)
    index = {pair: i for i, pair in reversed(list(enumerate(live)))}
    by_id = index[("GET", "/api/probes/{probe_id}")]
    assert index[("GET", "/api/probes/steering")] < by_id
    assert index[("GET", "/api/probes/steering/captures")] < by_id
    gated = {(m, p, a) for m, p, a in gated_routes(app) if a.startswith("barrier_steer")}
    assert gated == {("POST", "/api/probes/{probe_id}/steer", "barrier_steer_arm"),
                     ("POST", "/api/probes/{probe_id}/steer/disarm", "barrier_steer_disarm")}


@pytest.mark.asyncio
async def test_a_probe_named_steering_cannot_shadow_the_status_route(harness, rig):  # noqa: F811
    await make_probe(harness.db, "steering")
    r = harness.client.get("/api/probes/steering")
    assert r.status_code == 200, r.text
    assert "enabled" in r.json()["data"] and "layers" in r.json()["data"]


# ── 2.5 the approval actions ────────────────────────────────────────────────────────────────────────────────────


def test_both_actions_are_registered_never_batch_approved_and_in_the_check_names():
    from miserver.api.approval_gate import APPROVAL_ACTIONS
    from miserver.db.models.approval import APPROVAL_ACTION_NAMES

    for name in ("barrier_steer_arm", "barrier_steer_disarm"):
        assert name in APPROVAL_ACTIONS and name in APPROVAL_ACTION_NAMES
        assert APPROVAL_ACTIONS[name].batch_kind is None


# ── 3.3 / 3.3a the arm route ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_agent_arm_files_one_row_with_probe_and_alpha_then_the_replay_arms(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2}, headers=AGENT)
    assert r.status_code == 202, r.text
    data = r.json()["data"]
    assert data["action"] == "barrier_steer_arm" and data["status"] == "pending"
    assert set(data["summary"]) >= {"probe", "alpha", "alpha_composed", "scope", "parity", "acceptance"}
    (row,) = await rows(harness.db)
    assert row.action == "barrier_steer_arm" and row.payload == {"probe_id": PID, "alpha": 0.2}
    assert rig.runtime.handles == 0 and await arm_rows(harness.db) == []
    approved = harness.client.post(f"/api/approvals/{data['approval_id']}/approve")
    assert approved.status_code == 202 and approved.json()["data"]["status"] == "executed", approved.text
    assert rig.runtime.handles == 1
    (arm,) = await arm_rows(harness.db)
    assert (arm.armed_by, arm.approval_id, arm.decided_by, arm.alpha) == (
        "agent", data["approval_id"], data["approval_id"], 0.2)
    assert len(await rows(harness.db)) == 1


@pytest.mark.asyncio
async def test_a_refusing_describer_files_nothing(harness, rig, monkeypatch):  # noqa: F811
    """NC M25: the gates run at filing; a refusal answers its own code and stores no row."""
    await make_probe(harness.db, PID)
    monkeypatch.setattr(settings, "BARRIER_STEERING_ENABLED", False)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2}, headers=AGENT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "BARRIER_STEER_DISABLED", r.text
    # 11.1 (FR-056.46): the envelope names the fix's tool, the same as `details.next`
    assert r.json()["error"]["next"] == r.json()["error"]["details"]["next"] == "miserver_set_environment", r.text
    assert await rows(harness.db) == []


@pytest.mark.asyncio
async def test_scope_undefined_refuses_operator_filing_and_replay(harness, rig, monkeypatch):  # noqa: F811
    """FTASKS 3.1a (NC M29a): with SCOPE_ENFORCED false, the operator, an agent's filing and the replay all refuse."""
    await make_probe(harness.db, PID)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2}, headers=AGENT)
    approval_id = r.json()["data"]["approval_id"]
    monkeypatch.setattr(arming, "SCOPE_ENFORCED", False)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2}, headers=AGENT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "BARRIER_STEER_SCOPE_UNDEFINED"
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2, "confirm_token": "x"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "BARRIER_STEER_SCOPE_UNDEFINED"
    replay = harness.client.post(f"/api/approvals/{approval_id}/approve")
    assert replay.json()["data"]["status"] == "failed", replay.text
    assert rig.runtime.handles == 0 and await arm_rows(harness.db) == []
    assert len(await rows(harness.db)) == 1


@pytest.mark.asyncio
async def test_the_operator_arm_needs_the_confirm_token(harness, rig):  # noqa: F811
    """FTASKS 3.3a (D35, NC M24b)."""
    await make_probe(harness.db, PID)
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2})
    assert r.status_code == 422 and r.json()["error"]["details"]["field"] == "confirm_token", r.text
    assert r.json()["error"]["next"] == r.json()["error"]["details"]["next"] == "miserver_preview_barrier_steering"
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2, "confirm_token": "0" * 32})
    assert r.status_code == 422, r.text
    assert rig.runtime.handles == 0 and await arm_rows(harness.db) == []
    preview = harness.client.get(f"/api/probes/{PID}/steer/preview", params={"alpha": 0.2}).json()["data"]
    assert preview["refusal"] is None and preview["facts"]["alpha"] == 0.2
    r = harness.client.post(f"/api/probes/{PID}/steer", json={"alpha": 0.2, "confirm_token": preview["confirm_token"]})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["decided_by"] == "operator" and r.json()["data"]["changed"] is True
    (arm,) = await arm_rows(harness.db)
    assert (arm.armed_by, arm.decided_by) == ("operator", "operator")
    assert await rows(harness.db) == []  # the operator's confirm files no approval


# ── 3.7 the disarm route (NC M41) ───────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_agent_disarm_files_one_row_and_the_operator_disarms_at_once(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    async with harness.db() as session:
        await arming.arm(session, PID, 0.2, by="operator")
    r = harness.client.post(f"/api/probes/{PID}/steer/disarm", headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "barrier_steer_disarm", r.text
    (row,) = await rows(harness.db)
    assert row.payload == {"probe_id": PID}
    assert rig.runtime.handles == 1
    approved = harness.client.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve")
    assert approved.json()["data"]["status"] == "executed", approved.text
    assert rig.runtime.handles == 0
    (arm,) = await arm_rows(harness.db)
    assert (arm.state, arm.disarm_reason) == ("disarmed", "agent_approved")
    again = harness.client.post(f"/api/probes/{PID}/steer/disarm")
    assert again.status_code == 200 and again.json()["data"]["changed"] is False


@pytest.mark.asyncio
async def test_the_operator_disarm_is_immediate(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    async with harness.db() as session:
        await arming.arm(session, PID, 0.2, by="operator")
    r = harness.client.post(f"/api/probes/{PID}/steer/disarm")
    assert r.status_code == 200 and r.json()["data"] == {"probe_id": PID, "changed": True, "state": "disarmed",
                                                          "reason": "operator"}
    assert rig.runtime.handles == 0 and await rows(harness.db) == []


# ── 6.7 delete refused through the route ────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_route_refuses_an_armed_barrier(harness, rig):  # noqa: F811
    await make_probe(harness.db, PID)
    async with harness.db() as session:
        await arming.arm(session, PID, 0.2, by="operator")
    r = harness.client.delete(f"/api/probes/{PID}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "BARRIER_STEER_ARMED", r.text
    assert r.json()["error"]["next"] == r.json()["error"]["details"]["next"] == "miserver_disarm_barrier_steering"


# ── 8.12 the captures route (NC M58, route half) ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_captures_route_answers_one_fixture_row(harness, rig, monkeypatch):  # noqa: F811
    calls = []
    row = {"id": 1, "probe_id": PID, "request_id": "req-1", "created_at": "2026-12-28T00:00:00+00:00",
           "captured_under": "barrier", "layer": 2, "alpha": 0.1, "prompt": "p", "reply": "r",
           "violated_positions": [3, 4], "evaluated": 10, "steered": 2}

    async def list_captures(session, probe_id, limit):  # noqa: ANN001, ANN202, ARG001
        calls.append((probe_id, limit))
        return [row]

    module = sys.modules.get("miserver.services.barrier_steer_capture")
    if module is None:  # the inference half builds it in parallel; a stand-in with the agreed name
        module = types.ModuleType("miserver.services.barrier_steer_capture")
        monkeypatch.setitem(sys.modules, "miserver.services.barrier_steer_capture", module)
        import miserver.services as services_pkg

        monkeypatch.setattr(services_pkg, "barrier_steer_capture", module, raising=False)
    monkeypatch.setattr(module, "list_captures", list_captures, raising=False)
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [PID])
    r = harness.client.get("/api/probes/steering/captures", params={"probe_id": PID, "limit": 5})
    assert r.status_code == 200, r.text
    from miserver.api.schemas.barrier_steer import BarrierSteerCaptures

    data = BarrierSteerCaptures.model_validate(r.json()["data"])
    assert [c.model_dump() for c in data.captures] == [row]
    assert data.capture_active.probe_ids == [PID] and data.retention_days == 7
    assert calls == [(PID, 5)]
    assert harness.client.get("/api/probes/steering/captures", params={"limit": 201}).status_code in (400, 422)


# ── 2.1 / 2.6 / 5.7 the settings (NCs M45, M54, M57) ────────────────────────────────────────────────────────────


def test_every_barrier_key_is_a_runtime_guard_key_and_not_operator_only():
    from miserver.core.config import Settings

    config_keys = sorted(k for k in Settings.model_fields if k.startswith("BARRIER_STEER"))
    assert BARRIER_KEYS == config_keys and len(config_keys) == 12
    for key in config_keys:
        assert key in rs.GUARD_KEYS and key not in rs.AGENT_REFUSED_KEYS, key
        assert "approval" in rs.RUNTIME_SPECS[key].description, key
    fresh = Settings()
    assert (fresh.BARRIER_STEERING_ENABLED, fresh.BARRIER_STEER_CAPTURE_PROBE_IDS, fresh.BARRIER_STEER_CAPTURE_UNTIL,
            fresh.BARRIER_STEER_CAPTURE_RETENTION_DAYS) == (False, [], None, 7)


def _soon(hours: float = 2.0) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).isoformat()


VALUES = {
    "BARRIER_STEERING_ENABLED": True, "BARRIER_STEER_MAX_ARMED": 4, "BARRIER_STEER_MAX_CONSTRAINTS": 8,
    "BARRIER_STEER_BREAKER_FAILURES": 5, "BARRIER_STEER_FAIL_MODE": "flag", "BARRIER_STEER_BREAKER_DISARMS": True,
    "BARRIER_STEER_QP_ITERS": 64, "BARRIER_STEER_COMPARISON_UNTIL": "soon",
    "BARRIER_STEER_COMPARISON_LABEL": "eval-7", "BARRIER_STEER_CAPTURE_PROBE_IDS": [PID],
    "BARRIER_STEER_CAPTURE_UNTIL": "soon", "BARRIER_STEER_CAPTURE_RETENTION_DAYS": 3,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["key", "save"])
@pytest.mark.parametrize("key", sorted(VALUES))
async def test_an_agent_write_of_each_key_waits_then_applies(harness, key, route):  # noqa: F811
    """T-CAP-4 for the capture keys; 2.1 and 5.7 for the others: one pending `guard_setting_write` row `{key, value}`,
    the setting unchanged; approving applies it; the operator's write files none."""
    h = harness
    value = _soon() if VALUES[key] == "soon" else VALUES[key]
    before = getattr(settings, key)
    if route == "key":
        r = h.client.put(f"/api/environment/{key}", json={"value": value}, headers=AGENT)
    else:
        r = h.client.put("/api/environment", json={"values": {key: value}}, headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "guard_setting_write", r.text
    assert getattr(settings, key) == before
    (row,) = await rows(h.db)
    if route == "key":
        assert row.payload["key"] == key and row.payload["body"]["value"] == value
    else:
        assert row.payload["body"]["values"] == {key: value}
    approved = h.client.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve")
    assert approved.json()["data"]["status"] == "executed", approved.text
    shown = rs._jsonable(getattr(settings, key))
    if VALUES[key] == "soon":
        assert datetime.fromisoformat(shown) == datetime.fromisoformat(value)
    else:
        assert shown == value
    assert len(await rows(h.db)) == 1


@pytest.mark.asyncio
async def test_an_agent_reset_of_a_barrier_key_waits(harness):  # noqa: F811
    h = harness
    assert h.client.put("/api/environment/BARRIER_STEER_MAX_ARMED", json={"value": 3}).status_code == 200
    assert await rows(h.db) == []  # the operator's write files none
    r = h.client.delete("/api/environment/BARRIER_STEER_MAX_ARMED", headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "guard_setting_write", r.text
    assert settings.BARRIER_STEER_MAX_ARMED == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["BARRIER_STEER_CAPTURE_UNTIL", "BARRIER_STEER_COMPARISON_UNTIL"])
async def test_the_time_boxes_refuse_past_and_beyond_24_hours(harness, key):  # noqa: F811
    """FR-056.53 / FR-056.40a (NC M57): now + 24 h 1 min refused and nothing changes; now + 23 h accepted; the past and
    a bare time without an offset refused."""
    h = harness
    for bad in (_soon(24 + 1 / 60), _soon(-1), "2026-12-28T10:00:00", "not a time"):
        r = h.client.put(f"/api/environment/{key}", json={"value": bad})
        assert r.status_code == 422, (bad, r.text)
        assert getattr(settings, key) is None
    good = _soon(23)
    r = h.client.put(f"/api/environment/{key}", json={"value": good})
    assert r.status_code == 200, r.text
    assert getattr(settings, key) == datetime.fromisoformat(good)
    assert h.client.put(f"/api/environment/{key}", json={"value": None}).status_code == 200
    assert getattr(settings, key) is None


@pytest.mark.asyncio
async def test_the_capture_list_is_validated(harness):  # noqa: F811
    h = harness
    for bad in ("pr_x", [""], [1], ["x" * 65]):
        assert h.client.put("/api/environment/BARRIER_STEER_CAPTURE_PROBE_IDS", json={"value": bad}).status_code == 422
    r = h.client.put("/api/environment/BARRIER_STEER_CAPTURE_PROBE_IDS", json={"value": [PID, PID, " pr_y "]})
    assert r.status_code == 200 and settings.BARRIER_STEER_CAPTURE_PROBE_IDS == [PID, "pr_y"], r.text
    listing = {row["key"]: row for row in h.client.get("/api/environment").json()["data"]["settings"]}
    assert listing["BARRIER_STEER_CAPTURE_PROBE_IDS"]["value"] == [PID, "pr_y"]
    assert listing["BARRIER_STEER_CAPTURE_PROBE_IDS"]["type"] == "list"


@pytest.mark.asyncio
async def test_a_stored_time_box_reloads_at_startup(harness):  # noqa: F811
    h = harness
    good = _soon(5)
    assert h.client.put("/api/environment/BARRIER_STEER_CAPTURE_UNTIL", json={"value": good}).status_code == 200
    rs._forget_for_tests()
    settings.BARRIER_STEER_CAPTURE_UNTIL = None
    result = await rs.load_runtime_overrides_on_startup(h.db)
    assert "BARRIER_STEER_CAPTURE_UNTIL" in result["applied"]
    assert settings.BARRIER_STEER_CAPTURE_UNTIL == datetime.fromisoformat(good)
