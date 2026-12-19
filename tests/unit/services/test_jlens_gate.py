"""ENH-016 046 P4 (FTASKS 4.7, 4.8): the gate state miServer reads, overrides and revocation.

NCs (0xcc/reviews/046_controls_2026-12-09.md): M10 (the bound-digest comparison dropped), M11 (the record bound to
the SHIPPED digest), M13 (miWorkbench's override used), M14 (an operator grant without a real approval), M15 (the
race: a second standing row), M16 (a raising callback stops the others or the revocation).
"""

from __future__ import annotations

import hashlib

import pytest
from sqlalchemy import select

from miserver.core.errors import JLensOverrideNotFoundError, JLensOverrideNotNeededError
from miserver.db.models.jlens_lens import JLensLens, JLensOverride
from miserver.services import jlens_gate
from tests.support import jlens_fixtures as fx

pytestmark = pytest.mark.usefixtures("app_db")

SHIPPED = hashlib.sha256(b"the shipped lens file").hexdigest()
LOCAL = hashlib.sha256(b"miWorkbench's local lens file").hexdigest()


def lens_row(decision=None, *, bound=LOCAL, source="handoff", workbench_override=None, lens_id="jl_0000000000a1",
             local=LOCAL):
    """A row as a handoff import leaves it: the SHIPPED digest in `lens_sha256`, the LOCAL one apart (R1). The two
    always differ, so nothing passes by their agreeing."""
    doc = fx.handoff(shipped=SHIPPED, local=LOCAL, gate_decision=decision, gate_digest=bound,
                     override=workbench_override)
    return JLensLens(id=lens_id, slug="tiny", source=source, import_status="imported", lens_sha256=SHIPPED,
                     workbench_lens_sha256=local if source == "handoff" else None,
                     gate=doc["gate"] if source == "handoff" else None,
                     workbench_override=workbench_override, mounted=False, stale=False, file_changed=False)


@pytest.mark.parametrize("decision, expected, blocking", [
    ("go", "go", False), ("go_at_larger_scale", "go_at_larger_scale", False), ("no_go", "no_go", True),
    (None, "ungated", True)])
def test_each_gate_state_on_its_handoff(decision, expected, blocking):
    state = jlens_gate.state(lens_row(decision))
    assert state == expected and jlens_gate.is_blocking(state) is blocking


@pytest.mark.parametrize("decision", ["go", "go_at_larger_scale", "no_go"])
def test_another_digests_record_reads_ungated(decision):
    assert jlens_gate.state(lens_row(decision, bound="9" * 64)) == "ungated"


@pytest.mark.parametrize("decision", ["go", "go_at_larger_scale", "no_go"])
def test_a_record_bound_to_the_shipped_digest_reads_ungated(decision):
    """R1: the gate binds miWorkbench's LOCAL digest; one bound to the shipped digest names other bytes."""
    assert SHIPPED != LOCAL
    assert jlens_gate.state(lens_row(decision, bound=SHIPPED)) == "ungated"


@pytest.mark.parametrize("decision", ["go", "no_go"])
def test_the_bound_digest_is_the_gate_blocks_top_level_lens_sha256_only(decision):
    """miWorkbench 051-A (settled 2026-12-09): the bound digest is `gate.lens_sha256`; there is no `gate.bound`. A
    record carrying the LOCAL digest only under `bound` (the shape the FPRD first read) binds to nothing."""
    row = lens_row(decision)
    assert jlens_gate.state(row) == decision
    row.gate = {**{k: v for k, v in row.gate.items() if k != "lens_sha256"}, "bound": {"lens_sha256": LOCAL}}
    assert jlens_gate.state(row) == "ungated"


def test_a_bare_import_reads_ungated():
    assert jlens_gate.state(lens_row(source="local")) == "ungated"


def test_miworkbenchs_override_is_shown_never_used():
    row = lens_row("no_go", workbench_override={"approval_id": "x", "decided_in": "miworkbench", "use_class": "watch"})
    assert jlens_gate.state(row) == "no_go" and jlens_gate.is_blocking("no_go")


async def _add(app_db, row):
    async with app_db() as session:
        session.add(row)
        await session.commit()


async def test_an_open_gate_refuses_an_override(app_db):
    row = lens_row("go")
    await _add(app_db, row)
    async with app_db() as session:
        with pytest.raises(JLensOverrideNotNeededError):
            await jlens_gate.record_override(session, row, "watch", reason="r", approval_id="apr_x",
                                             requested_by="operator")
        assert (await session.execute(select(JLensOverride))).scalars().all() == []


async def test_a_second_grant_answers_the_standing_override(app_db):
    row = lens_row("no_go")
    await _add(app_db, row)
    async with app_db() as session:
        first = await jlens_gate.record_override(session, row, "watch", reason="r", approval_id="apr_1",
                                                 requested_by="operator")
        second = await jlens_gate.record_override(session, row, "watch", reason="r2", approval_id="apr_2",
                                                  requested_by="operator")
        assert second.id == first.id and second.approval_id == "apr_1"
        other = await jlens_gate.record_override(session, row, "intervene", reason="r", approval_id="apr_3",
                                                 requested_by="operator")
        assert other.id != first.id


async def test_a_race_lost_at_the_index_answers_the_winner(app_db, monkeypatch):
    """Both grants pass the pre-check (forced); the partial unique index decides (M15)."""
    row = lens_row("no_go")
    await _add(app_db, row)
    async with app_db() as session:
        winner = await jlens_gate.record_override(session, row, "watch", reason="r", approval_id="apr_1",
                                                  requested_by="operator")
    real = jlens_gate.standing_override
    calls = {"n": 0}

    async def first_none(session, sha, use_class):
        calls["n"] += 1
        return None if calls["n"] == 1 else await real(session, sha, use_class)

    monkeypatch.setattr(jlens_gate, "standing_override", first_none)
    async with app_db() as session:
        loser = await jlens_gate.record_override(session, row, "watch", reason="r", approval_id="apr_2",
                                                 requested_by="operator")
    assert loser.id == winner.id
    async with app_db() as session:
        standing = (await session.execute(select(JLensOverride).where(JLensOverride.ended_at.is_(None)))).scalars()
        assert [o.id for o in standing] == [winner.id]


# --- 4.8 revocation ---------------------------------------------------------------------------------------------


@pytest.fixture
def callbacks():
    before = list(jlens_gate._ON_REVOKED)
    yield
    jlens_gate._ON_REVOKED[:] = before


async def test_revoke_runs_every_callback_once_and_stands_when_one_raises(app_db, callbacks):
    row = lens_row("no_go")
    await _add(app_db, row)
    async with app_db() as session:
        granted = await jlens_gate.record_override(session, row, "watch", reason="r", approval_id="apr_1",
                                                   requested_by="operator")
    seen: list[tuple] = []

    def raising(lens_id, use_class, override):
        seen.append(("raising", lens_id, use_class, override.id))
        raise RuntimeError("boom")

    def recording(lens_id, use_class, override):
        seen.append(("recording", lens_id, use_class, override.id))
        return ["watchlist wl_1 disarmed"]

    jlens_gate.register_on_revoked(raising)
    jlens_gate.register_on_revoked(recording)
    jlens_gate.register_on_revoked(recording)  # registered once
    async with app_db() as session:
        report = await jlens_gate.revoke(session, row, "watch", approval_id="apr_9")
    assert seen == [("raising", row.id, "watch", granted.id), ("recording", row.id, "watch", granted.id)]
    assert report.uses_stopped == ["watchlist wl_1 disarmed"]
    assert report.failures == [{"callback": raising.__qualname__, "error": "RuntimeError"}]
    async with app_db() as session:
        ended = await session.get(JLensOverride, granted.id)
    assert (ended.ended_reason, ended.ended_approval_id) == ("revoked", "apr_9") and ended.ended_at is not None


async def test_revoking_nothing_standing_is_not_found(app_db):
    row = lens_row("no_go")
    await _add(app_db, row)
    async with app_db() as session:
        with pytest.raises(JLensOverrideNotFoundError):
            await jlens_gate.revoke(session, row, "watch", approval_id=None)


# --- 4.9 the actions pin ----------------------------------------------------------------------------------------


def test_the_three_jlens_actions_are_registered_and_never_batched():
    from miserver.api.approval_gate import APPROVAL_ACTIONS, BATCH_KINDS, batch_actions
    from miserver.db.models.approval import APPROVAL_ACTION_NAMES

    jlens = {"jlens_mount", "jlens_ungated_use", "jlens_override_revoke"}
    assert jlens <= set(APPROVAL_ACTIONS) and jlens <= set(APPROVAL_ACTION_NAMES)
    assert all(APPROVAL_ACTIONS[a].batch_kind is None for a in jlens)
    assert not any(jlens & batch_actions(kind) for kind in BATCH_KINDS)


def test_the_override_routes_are_gated_in_the_live_app():
    """Read from the live app's routes (`gated_routes`), never the source: the two P4 routes wait for the operator
    on an agent's call with their own actions (M14's registry side)."""
    from miserver.api.approval_gate import gated_routes
    from miserver.main import create_app

    gated = {(method, path): action for method, path, action in gated_routes(create_app())}
    assert gated[("POST", "/api/jlens/lenses/{lens_id}/override")] == "jlens_ungated_use"
    assert gated[("DELETE", "/api/jlens/lenses/{lens_id}/override/{use_class}")] == "jlens_override_revoke"


# --- review 046 round 1 (0xcc/reviews/046_review_2026-12-09.md) -------------------------------------------------


def test_r1_a_record_with_no_digest_on_a_row_with_no_local_digest_reads_ungated():
    """GT-workbench-null survived: with neither side naming a digest, `None == None` must not bind the record."""
    row = lens_row("go")
    row.workbench_lens_sha256 = None
    row.gate = {k: v for k, v in row.gate.items() if k != "lens_sha256"}
    assert jlens_gate.state(row) == "ungated"


@pytest.mark.parametrize("decision", ["maybe", "GO", "", "ungated"])
def test_r1_a_decision_outside_the_three_reads_ungated(decision):
    """GT-decision-any survived: a stored record carrying any other decision reads ungated, never its raw value."""
    row = lens_row("go")
    row.gate = {**row.gate, "decision": decision}
    assert jlens_gate.gate_decision(row.gate) is None and jlens_gate.state(row) == "ungated"
