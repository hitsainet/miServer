"""ENH-014 PW1's two gated deletes (train PW1-S; BRD D7; FPRD FR-14, FR-25; migration 044), through the live app.

`test_approval_gate_coverage.py` holds the shared rows (an agent's call waits and nothing runs; the operator's runs).
This file holds what is particular to these two actions:
- the session delete's card shows counts and ids, never the users' text, and approving runs the delete ONCE: the
  session, its turns and its text then go, and the stored result says what went;
- an unknown session is refused 404 before anything is filed;
- a batch RESULT file waits for the operator and its bytes stay; an uploaded INPUT file is deleted at once for an
  agent (the predicate reads the stored row's purpose); approving the result file's delete removes the bytes;
- neither action is in an "Approve all" batch;
- the gate's asynchronous predicate fails closed: one that raises gates the call.
"""

from __future__ import annotations

import pytest

from miserver.api import approval_gate
from miserver.api.approval_gate import APPROVAL_ACTIONS, APPROVAL_HEADER, adecide, batch_actions
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.parity_wave1_fixtures import (
    SESSION_ID,
    USER_TEXT,
    file_status,
    seed_batch_file,
    seed_session,
    session_counts,
)


async def test_an_agents_session_delete_waits_and_the_card_holds_no_text(harness):  # noqa: F811
    h = harness
    await seed_session(h.db)
    r = h.client.delete(f"/api/probes/sessions/{SESSION_ID}", params={"events": "keep"}, headers=AGENT)
    assert r.status_code == 202, r.text
    assert r.headers[APPROVAL_HEADER] == "pending"
    summary = r.json()["data"]["summary"]
    assert summary["Turns it deletes"] == 2 and summary["Recorded texts it deletes"] == 1
    assert summary["Session"] == SESSION_ID
    assert USER_TEXT not in r.text
    assert await session_counts(h.db) == (1, 2, 1), "nothing may be deleted before the operator decides"


async def test_approving_the_session_delete_runs_it_once(harness):  # noqa: F811
    h = harness
    await seed_session(h.db)
    filed = h.client.delete(f"/api/probes/sessions/{SESSION_ID}", params={"events": "delete"}, headers=AGENT)
    approval_id = filed.json()["data"]["approval_id"]
    decided = h.client.post(f"/api/approvals/{approval_id}/approve", json={})
    assert decided.status_code in (200, 202) and decided.json()["data"]["status"] == "executed", decided.text
    assert await session_counts(h.db) == (0, 0, 0)
    (stored,) = await rows(h.db)
    assert stored.status == "executed", stored.error
    assert stored.result["turns"] == 2 and stored.result["transcripts"] == 1
    again = h.client.post(f"/api/approvals/{approval_id}/approve", json={})
    assert again.status_code == 409, again.text  # decided once; never runs twice


async def test_an_unknown_session_is_refused_before_anything_is_filed(harness):  # noqa: F811
    h = harness
    r = h.client.delete("/api/probes/sessions/ps_nosuchsession", headers=AGENT)
    assert r.status_code == 404, r.text
    assert r.json()["error"]["code"] == "PROBE_SESSION_NOT_FOUND"
    assert await rows(h.db) == []


async def test_an_agents_delete_of_a_result_file_waits_and_the_bytes_stay(harness):  # noqa: F811
    h = harness
    await seed_batch_file(h, "batch_output")
    r = h.client.delete(f"/v1/files/{h.holder['file_id']}", headers=AGENT)
    assert r.status_code == 202, r.text
    summary = r.json()["data"]["summary"]
    assert summary["File"] == h.holder["file_id"] and "generated text" in summary["Kind"]
    assert "generated text" not in summary.get("File name", "")
    assert h.holder["file_path"].exists()
    assert await file_status(h, h.holder["file_id"]) == "processed"
    approval_id = r.json()["data"]["approval_id"]
    decided = h.client.post(f"/api/approvals/{approval_id}/approve", json={})
    assert decided.status_code in (200, 202) and decided.json()["data"]["status"] == "executed", decided.text
    assert await file_status(h, h.holder["file_id"]) == "deleted"
    assert not h.holder["file_path"].exists()


async def test_an_agents_delete_of_an_input_file_runs_at_once(harness):  # noqa: F811
    h = harness
    await seed_batch_file(h, "batch")
    r = h.client.delete(f"/v1/files/{h.holder['file_id']}", headers=AGENT)
    assert r.status_code == 200, r.text
    assert APPROVAL_HEADER not in r.headers
    assert r.json() == {"id": h.holder["file_id"], "object": "file", "deleted": True}
    assert await rows(h.db) == []
    assert await file_status(h, h.holder["file_id"]) == "deleted"


async def test_an_agents_delete_of_an_unknown_file_is_the_routes_404(harness):  # noqa: F811
    r = harness.client.delete("/v1/files/file-nosuch", headers=AGENT)
    assert r.status_code == 404, r.text
    assert await rows(harness.db) == []


def test_neither_action_is_in_an_approve_all_batch():
    for action in ("probe_session_delete", "batch_output_delete"):
        assert APPROVAL_ACTIONS[action].batch_kind is None
    for kind in approval_gate.BATCH_KINDS:
        assert not {"probe_session_delete", "batch_output_delete"} & batch_actions(kind)


async def test_an_async_predicate_that_raises_gates_and_one_that_answers_decides():
    async def raises(values, session):
        raise RuntimeError("cannot read the row")

    async def no(values, session):
        return False

    def sync_raises(values):
        raise RuntimeError("x")

    assert await adecide(raises, {}, None, "k") is True  # type: ignore[arg-type]
    assert await adecide(no, {}, None, "k") is False  # type: ignore[arg-type]
    assert await adecide(sync_raises, {}, None, "k") is True  # type: ignore[arg-type]
    assert await adecide(None, {}, None, "k") is True  # type: ignore[arg-type]


@pytest.mark.parametrize("action", ["probe_session_delete", "batch_output_delete"])
def test_the_actions_route_lists_each_new_action_with_its_route(harness, action):  # noqa: F811
    data = harness.client.get("/api/approvals/actions").json()["data"]
    listed = {a["action"]: a for a in data["actions"]}
    want = {"probe_session_delete": ["DELETE /api/probes/sessions/{session_id}"],
            "batch_output_delete": ["DELETE /v1/files/{file_id}"]}[action]
    assert listed[action]["routes"] == want


async def test_an_agents_delete_of_a_deleted_result_file_is_refused_before_filing(harness):  # noqa: F811
    """PW1-S-b review (control A6b survived): the card runs the route's own refusals first (`deletable_file`), so an
    agent never files a delete that could only fail: a result file already deleted answers the route's refusal and
    no approval is stored."""
    from miserver.core.batch_values import FileStatus
    from miserver.db.models.batch import BatchFile

    h = harness
    await seed_batch_file(h, "batch_output")
    async with h.db() as session:
        row = await session.get(BatchFile, h.holder["file_id"])
        row.status = FileStatus.DELETED.value
        await session.commit()
    r = h.client.delete(f"/v1/files/{h.holder['file_id']}", headers=AGENT)
    assert r.status_code not in (200, 202), r.text
    assert APPROVAL_HEADER not in r.headers
    assert "already deleted" in r.text, r.text
    assert await rows(h.db) == []


async def test_an_approved_replay_naming_an_operator_only_key_is_still_refused(harness):  # noqa: F811
    """PW1-S-b review (control K2 survived): a `telemetry_write` filed before the key check existed (an older server)
    names an operator-only key beside a telemetry key. Approving it replays the save with the agent as the executing
    actor, and `environment._refuse_agent_keys` refuses it there too: the request fails, and NEITHER key is written."""
    from sqlalchemy import func, select

    from miserver.core.config import settings
    from miserver.db.models.env_override import EnvOverride
    from miserver.services import runtime_settings as rs

    h = harness
    for key in ("TELEMETRY_TRACES_SAMPLER_RATIO", "APPROVAL_TTL_HOURS"):
        h.monkeypatch.setattr(settings, key, getattr(settings, key))
    body = {"values": {"TELEMETRY_TRACES_SAMPLER_RATIO": 0.5, "APPROVAL_TTL_HOURS": 48}}
    real = rs.refuse_agent_keys
    h.monkeypatch.setattr(rs, "refuse_agent_keys", lambda keys: None)  # the filing an older server allowed
    filed = h.client.put("/api/environment", json=body, headers=AGENT)
    assert filed.status_code == 202, filed.text
    h.monkeypatch.setattr(rs, "refuse_agent_keys", real)
    decided = h.client.post(f"/api/approvals/{filed.json()['data']['approval_id']}/approve", json={})
    assert decided.json()["data"]["status"] == "failed", decided.text
    (stored,) = await rows(h.db)
    assert stored.error["code"] == "settings_operator_only", stored.error
    assert stored.error["details"]["keys"] == ["APPROVAL_TTL_HOURS"], stored.error
    async with h.db() as session:
        written = (await session.execute(select(func.count()).select_from(EnvOverride))).scalar_one()
    assert written == 0
