"""ENH-008 L9: migration 037 (`approval_requests`) goes up and comes down on PostgreSQL, its CHECK
constraints refuse a status or an action outside the lists, and those lists equal the model's.
ENH-006 D76: migration 038 adds `telemetry_write` to the action list; 037 keeps the six it shipped.
ENH-006 D79: migration 039 adds the nullable `batch_id` ("Approve all settings changes").
2026-11-21: migration 042 adds `model_context_write` (and `models.context_ceiling`).

The list comparison needs no database and always runs. The round trip skips loudly when no
PostgreSQL is reachable (and fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import importlib.util
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import create_async_engine

from miserver.db.models.approval import APPROVAL_ACTION_NAMES, APPROVAL_STATUSES
from tests.schema.test_schema_guards import PG_BASE
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available, _query
from tests.support.env_flags import flag
from tests.support.package_root import package_path

VERSIONS = package_path("db", "migrations", "versions")
MIGRATION = VERSIONS / "037_approval_requests.py"
MIGRATION_038 = VERSIONS / "038_approval_telemetry_write.py"
MIGRATION_039 = VERSIONS / "039_approval_batch_id.py"
MIGRATION_042 = VERSIONS / "042_model_context_ceiling.py"
MIGRATION_044 = VERSIONS / "044_parity_wave1_approval_actions.py"
MIGRATION_045 = VERSIONS / "045_jlens_lenses.py"
MIGRATION_047 = VERSIONS / "047_jlens_profiles.py"
MIGRATION_050 = VERSIONS / "050_adapter_approval_actions.py"
MIGRATION_051 = VERSIONS / "051_probe_architecture.py"
MIGRATION_052 = VERSIONS / "052_barrier_steering.py"
#: The six actions 037 shipped with (ENH-008), written out: 037 is a record and never changes.
ACTIONS_037 = ("model_load", "model_unload", "model_delete",
               "probe_limits_write", "capacity_measure", "code_rule_import")
#: 038's seven, written out for the same reason.
ACTIONS_038 = ACTIONS_037 + ("telemetry_write",)
#: 042's eight, written out for the same reason.
ACTIONS_042 = ACTIONS_038 + ("model_context_write",)
#: 044's ten, written out for the same reason.
ACTIONS_044 = ACTIONS_042 + ("probe_session_delete", "batch_output_delete")
#: 045's thirteen, written out for the same reason.
ACTIONS_045 = ACTIONS_044 + ("jlens_mount", "jlens_ungated_use", "jlens_override_revoke")
#: 047's fourteen, written out for the same reason.
ACTIONS_047 = ACTIONS_045 + ("jlens_intervention_activate",)
#: 050's sixteen, written out for the same reason.
ACTIONS_050 = ACTIONS_047 + ("adapter_apply", "adapter_remove")
#: 051's seventeen (055 FTASKS 3.8a, D36: an agent's write of a guard setting).
ACTIONS_051 = ACTIONS_050 + ("guard_setting_write",)
#: 052's nineteen (056 FTASKS 2.3: barrier steering arm/disarm).
ACTIONS_052 = ACTIONS_051 + ("barrier_steer_arm", "barrier_steer_disarm")

#: Actions added by migrations after 050 (055's 051: `guard_setting_write`); 050's list does not hold them.
LATER_ACTIONS = frozenset(ACTIONS_052) - frozenset(ACTIONS_050)


def _migration(path: Path = MIGRATION):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_check_lists_equal_the_model_tuples():
    m = _migration()
    assert (m.revision, m.down_revision) == ("037", "036")
    assert tuple(m.STATUSES) == APPROVAL_STATUSES
    assert tuple(m.ACTIONS) == ACTIONS_037
    m38 = _migration(MIGRATION_038)
    assert (m38.revision, m38.down_revision) == ("038", "037")
    assert tuple(m38.PREVIOUS) == ACTIONS_037
    assert tuple(m38.ACTIONS) == ACTIONS_038
    m42 = _migration(MIGRATION_042)
    assert (m42.revision, m42.down_revision) == ("042", "041")
    assert tuple(m42.PREVIOUS) == ACTIONS_038
    assert tuple(m42.ACTIONS) == ACTIONS_042
    m44 = _migration(MIGRATION_044)
    assert (m44.revision, m44.down_revision) == ("044", "043")
    assert tuple(m44.PREVIOUS) == ACTIONS_042
    assert tuple(m44.ACTIONS) == ACTIONS_044
    m45 = _migration(MIGRATION_045)
    assert (m45.revision, m45.down_revision) == ("045", "044")
    assert tuple(m45.PREVIOUS) == ACTIONS_044
    assert tuple(m45.ACTIONS) == ACTIONS_045
    m47 = _migration(MIGRATION_047)
    assert (m47.revision, m47.down_revision) == ("047", "046")  # rebased onto 047's watchlists migration
    assert tuple(m47.PREVIOUS) == ACTIONS_045
    assert tuple(m47.ACTIONS) == ACTIONS_047
    m50 = _migration(MIGRATION_050)
    assert (m50.revision, m50.down_revision) == ("050", "049")
    assert tuple(m50.PREVIOUS) == ACTIONS_047
    assert tuple(m50.ACTIONS) == ACTIONS_050
    m51 = _migration(MIGRATION_051)
    assert (m51.revision, m51.down_revision) == ("051", "050")
    assert tuple(m51.PREVIOUS) == ACTIONS_050
    assert tuple(m51.ACTIONS) == ACTIONS_051
    # 055 3.8a: the registry entry, describer and gated routes added `guard_setting_write` with it.
    m52 = _migration(MIGRATION_052)
    assert (m52.revision, m52.down_revision) == ("052", "051")
    assert tuple(m52.PREVIOUS) == ACTIONS_051
    assert tuple(m52.ACTIONS) == ACTIONS_052
    # 056 2.3: the model list equals 052's ADDED on top of 051 (M48).
    assert APPROVAL_ACTION_NAMES == ACTIONS_052
    assert (m42.TABLE, m42.COLUMN) == ("models", "context_ceiling")
    m39 = _migration(MIGRATION_039)
    assert (m39.revision, m39.down_revision) == ("039", "038")
    assert (m39.TABLE, m39.COLUMN) == ("approval_requests", "batch_id")


def test_the_model_column_matches_039():
    from miserver.db.models.approval import ApprovalRequest

    column = ApprovalRequest.__table__.c.batch_id
    assert column.nullable is True and column.type.length == 40


def test_the_action_registry_equals_the_check_list():
    from miserver.api.approval_gate import APPROVAL_ACTIONS

    assert tuple(APPROVAL_ACTIONS) == APPROVAL_ACTION_NAMES


async def _exec(db: str, sql: str) -> None:
    engine = create_async_engine(f"{PG_BASE}/{db}")
    try:
        async with engine.begin() as conn:
            await conn.execute(sa.text(sql))
    finally:
        await engine.dispose()


@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"approvals_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


_COLUMNS = ("SELECT column_name, data_type, is_nullable, character_maximum_length FROM "
            "information_schema.columns WHERE table_name = 'approval_requests' "
            "ORDER BY column_name")

_ROW = ("INSERT INTO approval_requests (id, action, executor_key, summary, payload, "
        "request_digest, requested_by, status, expires_at) VALUES ('{id}', '{action}', 'k', "
        "'{{}}', '{{}}', '{digest}', 'agent:x', '{status}', NOW())")


def _row(status: str = "pending", action: str = "model_load") -> str:
    return _ROW.format(id="apr_" + uuid.uuid4().hex, action=action, digest="0" * 64,
                       status=status)


def test_037_creates_the_table_refuses_bad_values_and_comes_down(fresh_db):
    _alembic(fresh_db, "upgrade", "036")
    assert asyncio.run(_query(fresh_db, _COLUMNS)) == []

    _alembic(fresh_db, "upgrade", "037")
    columns = {c[0]: c[1:] for c in asyncio.run(_query(fresh_db, _COLUMNS))}
    assert columns["id"] == ("character varying", "NO", 40)
    assert columns["secret_payload"] == ("json", "YES", None)
    assert columns["reason"] == ("character varying", "YES", 1000)
    assert columns["expires_at"] == ("timestamp with time zone", "NO", None)
    assert len(columns) == 16
    indexes = asyncio.run(_query(
        fresh_db, "SELECT indexname FROM pg_indexes WHERE tablename = 'approval_requests' "
                  "ORDER BY indexname"))
    assert indexes == [("approval_requests_pkey",), ("ix_approval_requests_status_created_at",)]
    for status in APPROVAL_STATUSES:
        asyncio.run(_exec(fresh_db, _row(status=status)))
    for action in ACTIONS_037:
        asyncio.run(_exec(fresh_db, _row(action=action)))
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="telemetry_write")))  # 038's, not yet
    with pytest.raises(Exception, match="ck_approval_requests_status"):
        asyncio.run(_exec(fresh_db, _row(status="approved")))
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="steer")))

    # The startup reset's statement is valid SQL on PostgreSQL (its JSON literal included).
    from miserver.main import STALE_STATE_RESETS

    (reset,) = [s for name, s, _ in STALE_STATE_RESETS if name == "failed_interrupted_approvals"]
    asyncio.run(_exec(fresh_db, reset))
    left = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests "
                                        "WHERE status = 'executing'"))
    assert left == [(0,)]
    codes = asyncio.run(_query(fresh_db, "SELECT error->>'code' FROM approval_requests "
                                         "WHERE error IS NOT NULL"))
    assert codes == [("interrupted_by_restart",)]

    _alembic(fresh_db, "downgrade", "036")
    assert asyncio.run(_query(fresh_db, _COLUMNS)) == []
    _alembic(fresh_db, "upgrade", "037")


def test_038_accepts_telemetry_write_and_its_downgrade_removes_those_rows(fresh_db):
    """ENH-006 D76: after 038 the seventh action is accepted (and an unknown one still refused);
    the downgrade deletes the `telemetry_write` rows, restores 037's list, and keeps the rest."""
    _alembic(fresh_db, "upgrade", "038")
    for action in ACTIONS_038:
        asyncio.run(_exec(fresh_db, _row(action=action)))
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="steer")))
    _alembic(fresh_db, "downgrade", "037")
    left = asyncio.run(_query(fresh_db, "SELECT action FROM approval_requests ORDER BY action"))
    assert sorted(a for (a,) in left if a != "model_load") == sorted(
        a for a in ACTIONS_037 if a != "model_load")
    assert all(a != "telemetry_write" for (a,) in left)
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="telemetry_write")))
    _alembic(fresh_db, "upgrade", "038")


def test_039_adds_a_nullable_batch_id_and_its_downgrade_keeps_the_rows(fresh_db):
    """ENH-006 D79: after 039 a row may carry a batch id (and existing rows have none); the
    downgrade drops the column and keeps every request."""
    _alembic(fresh_db, "upgrade", "039")
    columns = {c[0]: c[1:] for c in asyncio.run(_query(fresh_db, _COLUMNS))}
    assert columns["batch_id"] == ("character varying", "YES", 40)
    before = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests"))
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests "
                                        "WHERE batch_id IS NOT NULL")) == [(0,)]
    asyncio.run(_exec(fresh_db, _row(action="telemetry_write")))
    asyncio.run(_exec(fresh_db, "UPDATE approval_requests SET batch_id = 'bat_" + "0" * 32
                      + "' WHERE action = 'telemetry_write'"))
    _alembic(fresh_db, "downgrade", "038")
    assert "batch_id" not in {c[0] for c in asyncio.run(_query(fresh_db, _COLUMNS))}
    after = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests"))
    assert after[0][0] == before[0][0] + 1
    _alembic(fresh_db, "upgrade", "039")


_MODEL_COLUMN = ("SELECT data_type, is_nullable FROM information_schema.columns "
                 "WHERE table_name = 'models' AND column_name = 'context_ceiling'")


def test_the_model_column_matches_042():
    from miserver.db.models.model import Model

    column = Model.__table__.c.context_ceiling
    assert column.nullable is True and isinstance(column.type, sa.Integer)


def test_042_adds_the_ceiling_and_the_action_and_its_downgrade_removes_both(fresh_db):
    """Every row keeps NULL (the server default: nothing loads differently); the eighth action is
    accepted; the downgrade deletes those requests, restores 038's list and drops the column."""
    _alembic(fresh_db, "upgrade", "041")
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="model_context_write")))
    assert asyncio.run(_query(fresh_db, _MODEL_COLUMN)) == []
    _alembic(fresh_db, "upgrade", "042")
    assert asyncio.run(_query(fresh_db, _MODEL_COLUMN)) == [("integer", "YES")]
    asyncio.run(_exec(fresh_db, _row(action="model_context_write")))
    _alembic(fresh_db, "downgrade", "041")
    assert asyncio.run(_query(fresh_db, _MODEL_COLUMN)) == []
    left = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests "
                                        "WHERE action = 'model_context_write'"))
    assert left == [(0,)]
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="model_context_write")))
    _alembic(fresh_db, "upgrade", "042")


def test_044_accepts_the_two_delete_actions_and_its_downgrade_removes_those_rows(fresh_db):
    """ENH-014 PW1: 043 refuses both names; 044 accepts them; the downgrade deletes their requests and restores 042's
    list (an older action's row survives)."""
    _alembic(fresh_db, "upgrade", "043")
    for action in ("probe_session_delete", "batch_output_delete"):
        with pytest.raises(Exception, match="ck_approval_requests_action"):
            asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "upgrade", "044")
    for action in ACTIONS_044:
        asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "downgrade", "043")
    gone = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action IN "
                                        "('probe_session_delete', 'batch_output_delete')"))
    assert gone == [(0,)]
    kept = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action = 'model_context_write'"))
    assert kept[0][0] >= 1
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="probe_session_delete")))
    _alembic(fresh_db, "upgrade", "044")


def test_045_accepts_the_three_jlens_actions_and_its_downgrade_removes_those_rows(fresh_db):
    """ENH-016 046 (M38): 044 refuses the three J-Lens names; 045 accepts them; the downgrade deletes their requests
    and restores 044's list (an older action's row survives)."""
    added = ("jlens_mount", "jlens_ungated_use", "jlens_override_revoke")
    _alembic(fresh_db, "upgrade", "044")
    for action in added:
        with pytest.raises(Exception, match="ck_approval_requests_action"):
            asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "upgrade", "045")
    for action in ACTIONS_045:
        asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "downgrade", "044")
    gone = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action IN "
                                        "('jlens_mount', 'jlens_ungated_use', 'jlens_override_revoke')"))
    assert gone == [(0,)]
    kept = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action = 'batch_output_delete'"))
    assert kept[0][0] >= 1
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="jlens_mount")))
    _alembic(fresh_db, "upgrade", "045")


def test_047_accepts_the_intervention_action_and_its_downgrade_removes_those_rows(fresh_db):
    """ENH-016 048 (1.1): 045 refuses `jlens_intervention_activate`; 047 accepts it; the downgrade deletes its
    requests and restores 045's list."""
    _alembic(fresh_db, "upgrade", "045")
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="jlens_intervention_activate")))
    _alembic(fresh_db, "upgrade", "047")
    for action in ACTIONS_047:
        asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "downgrade", "045")
    gone = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action = "
                                        "'jlens_intervention_activate'"))
    assert gone == [(0,)]
    kept = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action = 'jlens_mount'"))
    assert kept[0][0] >= 1
    _alembic(fresh_db, "upgrade", "047")


def test_050_accepts_the_adapter_actions_and_its_downgrade_removes_those_rows(fresh_db):
    """2026-12-23 (miForge 024 11.2): 049 refuses `adapter_apply`; 050 accepts both adapter actions; the downgrade
    deletes their requests and restores 047's list."""
    _alembic(fresh_db, "upgrade", "049")
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="adapter_apply")))
    _alembic(fresh_db, "upgrade", "050")
    for action in APPROVAL_ACTION_NAMES:
        if action in LATER_ACTIONS:
            continue  # added by a later migration; 050 refuses it by design
        asyncio.run(_exec(fresh_db, _row(action=action)))
    _alembic(fresh_db, "downgrade", "049")
    gone = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action IN "
                                        "('adapter_apply', 'adapter_remove')"))
    assert gone == [(0,)]
    kept = asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action = "
                                        "'jlens_intervention_activate'"))
    assert kept[0][0] >= 1
    _alembic(fresh_db, "upgrade", "050")


_STEER_PARITY_COLUMNS = ("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'probes' "
                         "AND column_name LIKE 'steer_parity_%'")


def test_052_creates_the_barrier_tables_and_accepts_the_actions_and_comes_down(fresh_db):
    """056 FTASKS 2.3/2.7 (M48): 051 refuses `barrier_steer_arm`; 052 adds the three tables (arms, captures, events), profiles.barrier_ids and the
    two actions (captures hold the only Text columns); the downgrade removes the rows, the column and both tables."""
    _alembic(fresh_db, "upgrade", "051")
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _row(action="barrier_steer_arm")))
    _alembic(fresh_db, "upgrade", "052")
    for action in ("barrier_steer_arm", "barrier_steer_disarm"):
        asyncio.run(_exec(fresh_db, _row(action=action)))
    tables = {r[0] for r in asyncio.run(_query(
        fresh_db, "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'barrier_steer_%'"))}
    assert tables == {"barrier_steer_arms", "barrier_steer_captures", "barrier_steer_events"}
    text_cols = {r[0] for r in asyncio.run(_query(
        fresh_db, "SELECT column_name FROM information_schema.columns WHERE table_name = 'barrier_steer_captures' "
                  "AND data_type = 'text'"))}
    assert text_cols == {"prompt", "reply"}
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM information_schema.columns WHERE "
                                        "table_name = 'profiles' AND column_name = 'barrier_ids'")) == [(1,)]
    # Amendment 2026-12-28: the steer-parity sidecar's columns on probes, its state CHECK and its digest index.
    assert set(asyncio.run(_query(fresh_db, _STEER_PARITY_COLUMNS))) == {
        ("steer_parity_bytes", "bigint"), ("steer_parity_refusal", "jsonb"), ("steer_parity_sha256", "character varying"),
        ("steer_parity_state", "character varying")}
    check = asyncio.run(_query(fresh_db, "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                                         "WHERE conname = 'ck_probes_steer_parity_state'"))
    assert len(check) == 1 and "'ready'" in check[0][0] and "'awaiting_sidecar'" in check[0][0]
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM pg_indexes WHERE "
                                        "indexname = 'ix_probes_steer_parity_sha256'")) == [(1,)]
    _alembic(fresh_db, "downgrade", "051")
    assert asyncio.run(_query(fresh_db, _STEER_PARITY_COLUMNS)) == []
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM pg_constraint "
                                        "WHERE conname = 'ck_probes_steer_parity_state'")) == [(0,)]
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM approval_requests WHERE action LIKE 'barrier_steer%'")
                       ) == [(0,)]
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM information_schema.tables WHERE "
                                        "table_name LIKE 'barrier_steer_%'")) == [(0,)]
    _alembic(fresh_db, "upgrade", "052")
