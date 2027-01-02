"""055 FTASKS 3.8 / 3.8a (FR-055.7b, suite D36): `PROBE_HEAD_MAX_BYTES` and the `guard_setting_write` approval.

Through the LIVE app: the override is unset by default; an agent's write on any of the three environment routes files
exactly one `guard_setting_write` row `{key, value}` and changes nothing; approving it applies it; the operator's write
files none; the action is in the live gate table. Clearing returns the next import to the derived ceiling.
"""

from __future__ import annotations

import pytest

from miserver.core.config import settings
from miserver.services import probe_head_ceiling as ceiling_module
from miserver.services import runtime_settings as rs
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

KEY = "PROBE_HEAD_MAX_BYTES"
BASE = "/api/environment"
MIB = 1024 * 1024


def test_the_override_is_unset_by_default_and_a_runtime_key():
    from miserver.core.config import Settings

    assert Settings().PROBE_HEAD_MAX_BYTES is None
    assert KEY in rs.RUNTIME_KEYS and KEY in rs.GUARD_KEYS and KEY not in rs.AGENT_REFUSED_KEYS
    assert "PROBE_HEADS_ROOT" in rs.NEVER_WRITABLE and "PROBE_HEADS_ROOT" not in rs.RUNTIME_KEYS
    assert "PROBE_HEAD_UPLOAD_CHUNK" not in rs.RUNTIME_KEYS


def test_the_action_is_in_the_live_gate_table_on_all_three_routes():
    from miserver.api.approval_gate import APPROVAL_ACTIONS, gated_routes
    from miserver.db.models.approval import APPROVAL_ACTION_NAMES
    from miserver.main import create_app

    assert "guard_setting_write" in APPROVAL_ACTIONS and "guard_setting_write" in APPROVAL_ACTION_NAMES
    live = {(m, p) for m, p, a in gated_routes(create_app()) if a == "guard_setting_write"}
    assert live == {("PUT", "/api/environment"), ("PUT", "/api/environment/{key}"),
                    ("DELETE", "/api/environment/{key}")}


@pytest.mark.asyncio
async def test_an_agent_write_waits_then_applies_once(harness):  # noqa: F811
    h = harness
    r = h.client.put(f"{BASE}/{KEY}", json={"value": 16 * MIB, "reason": "bigger heads"}, headers=AGENT)
    assert r.status_code == 202, r.text
    data = r.json()["data"]
    assert data["action"] == "guard_setting_write" and data["status"] == "pending"
    assert "Ceiling derived from the served model" in data["summary"]
    assert settings.PROBE_HEAD_MAX_BYTES is None  # nothing applied
    (row,) = await rows(h.db)
    assert row.action == "guard_setting_write"
    assert row.payload["key"] == KEY and row.payload["body"]["value"] == 16 * MIB
    approved = h.client.post(f"/api/approvals/{data['approval_id']}/approve")
    assert approved.status_code == 202 and approved.json()["data"]["status"] == "executed", approved.text
    assert settings.PROBE_HEAD_MAX_BYTES == 16 * MIB
    assert len(await rows(h.db)) == 1


@pytest.mark.asyncio
async def test_an_agent_save_and_reset_wait_too(harness):  # noqa: F811
    h = harness
    r = h.client.put(BASE, json={"values": {KEY: 16 * MIB}}, headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "guard_setting_write", r.text
    assert h.client.put(f"{BASE}/{KEY}", json={"value": 16 * MIB}).status_code == 200  # the operator
    r = h.client.delete(f"{BASE}/{KEY}", headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "guard_setting_write", r.text
    assert settings.PROBE_HEAD_MAX_BYTES == 16 * MIB
    assert len(await rows(h.db)) == 2


@pytest.mark.asyncio
async def test_the_operator_writes_at_once_and_clearing_returns_to_the_derived_ceiling(harness, monkeypatch):  # noqa: F811
    h = harness
    monkeypatch.setattr(ceiling_module, "_served", lambda: None)
    assert h.client.put(f"{BASE}/{KEY}", json={"value": 16 * MIB}).status_code == 200
    assert await rows(h.db) == []
    async with h.db() as session:
        assert (await ceiling_module.resolve({"hf_id": "x/y"}, session)).source == "override"
    assert h.client.delete(f"{BASE}/{KEY}").status_code == 200
    assert settings.PROBE_HEAD_MAX_BYTES is None
    async with h.db() as session:
        assert await ceiling_module.resolve({"hf_id": "x/y"}, session) is None


@pytest.mark.asyncio
async def test_below_the_v1_cap_is_refused(harness):  # noqa: F811
    r = harness.client.put(f"{BASE}/{KEY}", json={"value": 1024})
    assert r.status_code == 422, r.text
    assert settings.PROBE_HEAD_MAX_BYTES is None


@pytest.mark.asyncio
async def test_a_near_miss_spelling_still_waits(harness):  # noqa: F811
    """Review 2026-12-27 (g_gen, an equivalent mutant: keys are exact, so a near-miss is the route's 404 whether or not
    the predicate reads it generously). Pinned: an agent's near-miss spelling never applies anything."""
    h = harness
    for spelling in ("probe_head_max_bytes", " PROBE_HEAD_MAX_BYTES "):
        r = h.client.put(BASE, json={"values": {spelling: 16 * MIB}}, headers=AGENT)
        assert r.status_code in (202, 404), r.text
    assert settings.PROBE_HEAD_MAX_BYTES is None


@pytest.mark.asyncio
async def test_an_agent_write_of_the_definition_bound_waits(harness):  # noqa: F811
    """Review F2: PROBE_DEFINITION_MAX_BYTES is a guard setting too: an agent's write files one `guard_setting_write`
    row with its payload and changes nothing until approved; the operator's write applies at once."""
    h = harness
    key = "PROBE_DEFINITION_MAX_BYTES"
    assert key in rs.RUNTIME_KEYS and key in rs.GUARD_KEYS and key not in rs.AGENT_REFUSED_KEYS
    before = settings.PROBE_DEFINITION_MAX_BYTES
    r = h.client.put(f"{BASE}/{key}", json={"value": 128 * MIB, "reason": "bigger definitions"}, headers=AGENT)
    assert r.status_code == 202 and r.json()["data"]["action"] == "guard_setting_write", r.text
    assert before == settings.PROBE_DEFINITION_MAX_BYTES
    (row,) = await rows(h.db)
    assert row.payload["key"] == key and row.payload["body"]["value"] == 128 * MIB
    approved = h.client.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve")
    assert approved.status_code == 202 and approved.json()["data"]["status"] == "executed", approved.text
    assert settings.PROBE_DEFINITION_MAX_BYTES == 128 * MIB
    assert h.client.put(f"{BASE}/{key}", json={"value": 64 * MIB}).status_code == 200
    assert settings.PROBE_DEFINITION_MAX_BYTES == 64 * MIB and len(await rows(h.db)) == 1
