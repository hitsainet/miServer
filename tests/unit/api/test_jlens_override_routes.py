"""ENH-016 046 P4 (FTASKS 4.2, 4.4, 4.7, 4.8): the override and revoke routes on the LIVE app.

Every override names a real `apr_` id that `GET /api/approvals/{id}` returns: the operator's own grant writes a
decided approval (M14); an agent's grant answers 202 and, once approved, records with the approval's id. An agent's
revocation answers 202 (M16 route side). Wiring: these tests call the live app, so removing the router's
registration turns them red (control W-router).
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from miserver.db.models.approval import ApprovalRequest
from miserver.db.models.jlens_lens import JLensOverride
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.services.test_jlens_gate import lens_row

AGENT = {"X-miLLM-Agent": "agent:test-bot"}
BODY = {"use_class": "watch", "reason": "pilot on a no-go lens"}


async def _app(app_db, decision="no_go"):
    row = lens_row(decision)
    async with app_db() as session:
        session.add(row)
        await session.commit()
    return app_with_db(app_db), row


async def test_the_operator_grant_names_a_real_decided_approval(app_db):
    app, row = await _app(app_db)
    async with client_for(app) as c:
        r = await c.post(f"/api/jlens/lenses/{row.id}/override", json=BODY)
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        assert data["approval_id"].startswith("apr_") and data["requested_by"] == "operator"
        assert data["use_class"] == "watch" and data["lens_sha256"] == row.lens_sha256
        a = await c.get(f"/api/approvals/{data['approval_id']}")
        assert a.status_code == 200, a.text
        approval = a.json()["data"]
        assert (approval["action"], approval["status"], approval["decided_by"]) == (
            "jlens_ungated_use", "executed", "operator")
        again = await c.post(f"/api/jlens/lenses/{row.id}/override", json={**BODY, "reason": "again"})
        assert again.json()["data"]["id"] == data["id"]
    async with app_db() as session:
        assert len((await session.execute(select(ApprovalRequest))).scalars().all()) == 1


async def test_an_open_gate_refuses_409_for_operator_and_agent(app_db):
    app, row = await _app(app_db, "go")
    async with client_for(app) as c:
        for headers in ({}, AGENT):
            r = await c.post(f"/api/jlens/lenses/{row.id}/override", json=BODY, headers=headers)
            assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_OVERRIDE_NOT_NEEDED", r.text
    async with app_db() as session:
        assert (await session.execute(select(ApprovalRequest))).scalars().all() == []


async def test_a_missing_lens_is_404(app_db):
    app, _ = await _app(app_db)
    async with client_for(app) as c:
        r = await c.post("/api/jlens/lenses/jl_ffffffffffff/override", json=BODY, headers=AGENT)
        assert r.status_code == 404 and r.json()["error"]["code"] == "JLENS_NOT_FOUND"


async def test_an_agent_grant_waits_then_records_with_the_approvals_id(app_db):
    app, row = await _app(app_db)
    async with client_for(app) as c:
        r = await c.post(f"/api/jlens/lenses/{row.id}/override", json=BODY, headers=AGENT)
        assert r.status_code == 202, r.text
        approval_id = r.json()["data"]["approval_id"]
        async with app_db() as session:
            assert (await session.execute(select(JLensOverride))).scalars().all() == []
        ok = await c.post(f"/api/approvals/{approval_id}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
    async with app_db() as session:
        (override,) = (await session.execute(select(JLensOverride))).scalars().all()
    assert (override.approval_id, override.requested_by) == (approval_id, "agent:test-bot")


async def test_the_operator_revokes_and_the_answer_lists_the_stops(app_db):
    from miserver.services import jlens_gate

    app, row = await _app(app_db)
    before = list(jlens_gate._ON_REVOKED)
    jlens_gate.register_on_revoked(lambda lens_id, use_class, override: [f"{use_class} use of {lens_id} stopped"])
    try:
        async with client_for(app) as c:
            granted = (await c.post(f"/api/jlens/lenses/{row.id}/override", json=BODY)).json()["data"]
            r = await c.delete(f"/api/jlens/lenses/{row.id}/override/watch")
            assert r.status_code == 200, r.text
            data = r.json()["data"]
            assert data["override"]["id"] == granted["id"] and data["override"]["ended_reason"] == "revoked"
            assert data["override"]["ended_approval_id"].startswith("apr_")
            assert data["uses_stopped"] == [f"watch use of {row.id} stopped"] and data["failures"] == []
            a = await c.get(f"/api/approvals/{data['override']['ended_approval_id']}")
            assert a.json()["data"]["action"] == "jlens_override_revoke"
            gone = await c.delete(f"/api/jlens/lenses/{row.id}/override/watch")
            assert gone.status_code == 404 and gone.json()["error"]["code"] == "JLENS_OVERRIDE_NOT_FOUND"
    finally:
        jlens_gate._ON_REVOKED[:] = before


async def test_an_agent_revocation_waits_for_the_operator(app_db):
    app, row = await _app(app_db)
    async with client_for(app) as c:
        await c.post(f"/api/jlens/lenses/{row.id}/override", json=BODY)
        r = await c.delete(f"/api/jlens/lenses/{row.id}/override/watch", headers=AGENT)
        assert r.status_code == 202, r.text
        async with app_db() as session:
            (standing,) = (await session.execute(select(JLensOverride))).scalars().all()
            assert standing.ended_at is None
        ok = await c.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
    async with app_db() as session:
        (ended,) = (await session.execute(select(JLensOverride))).scalars().all()
    assert ended.ended_approval_id == r.json()["data"]["approval_id"]


async def test_r1_an_operator_revoke_with_nothing_standing_records_no_approval(app_db, monkeypatch):
    """GT-route-revoke-404: the 404 comes before any operator decision is made. The row would roll back with the
    refused transaction anyway; the `resolved` event would not: the Approvals view would hear of an `apr_` id that
    never exists."""
    from miserver.services import approval_service

    resolved: list = []
    monkeypatch.setattr(approval_service, "_emit_resolved", lambda *a: resolved.append(a))
    app, row = await _app(app_db)
    async with client_for(app) as c:
        r = await c.delete(f"/api/jlens/lenses/{row.id}/override/watch")
    assert r.status_code == 404 and r.json()["error"]["code"] == "JLENS_OVERRIDE_NOT_FOUND"
    async with app_db() as session:
        rows = (await session.execute(select(ApprovalRequest).where(
            ApprovalRequest.action == "jlens_override_revoke"))).scalars().all()
    assert rows == [] and resolved == []
