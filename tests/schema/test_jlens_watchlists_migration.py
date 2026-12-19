"""ENH-016 047 task 1.6: migration 046 (`jlens_watchlists`, `jlens_watch_events`) on PostgreSQL 16.

- upgrade to 046, downgrade to 045 (both tables gone, 045's untouched), upgrade again;
- `entry_sha256` is unique; the aggregation and disarm-reason CHECKs refuse unknown values;
- the partial unique index `uq_jlens_watch_events_batch_line` refuses a second row for one batch line and window and
  admits any number of live rows (no batch id);
- a watchlist delete removes its events (`ON DELETE CASCADE`, IC-047-4);
- the ORM models' columns and nullability equal the migration's.

Skips loudly without PostgreSQL (fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from miserver.db.models.jlens_watchlist import JLensWatchEvent, JLensWatchlist
from tests.schema.test_approvals_migration import _exec
from tests.schema.test_schema_guards import PG_BASE
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available, _query
from tests.support.env_flags import flag


@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"jwatch_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def _watchlist(wid: str, sha: str, aggregation: str = "mean", disarmed: str | None = None) -> str:
    reason = f"'{disarmed}'" if disarmed else "NULL"
    return (
        "INSERT INTO jlens_watchlists (id, name, entry, entry_sha256, definition_id, definition_version, "
        "window_aggregation, lens_slug, lens_sha256, lens_local_sha256, layers, n_concepts, n_controls, "
        "calibration_scope, judge_warnings, disarmed_reason) VALUES "
        f"('{wid}', 'n', '{{}}', '{sha}', 'jlens.concept_minus_mean_control_logit/1', 1, '{aggregation}', 's', "
        f"'{'a' * 64}', '{'b' * 64}', '[0, 1]', 3, 2, 'all', '[]', {reason})"
    )


def _event(wid: str, batch: str | None = None, line: int | None = None, window: str = "all") -> str:
    b = f"'{batch}'" if batch else "NULL"
    ln = str(line) if line is not None else "NULL"
    return (
        "INSERT INTO jlens_watch_events (watchlist_id, result, result_id, event_time, origin, \"window\", outcome, "
        f"n_fired, provisional, stale, batch_id, batch_line) VALUES ('{wid}', '{{}}', '{uuid.uuid4()}', NOW(), "
        f"'{'batch' if batch else 'live'}', '{window}', 'completed', 0, false, false, {b}, {ln})"
    )


def test_046_round_trip_constraints_and_cascade(fresh_db):
    _alembic(fresh_db, "upgrade", "046")
    asyncio.run(_exec(fresh_db, _watchlist("jw_000000000001", "1" * 64)))
    with pytest.raises(Exception, match="entry_sha256|unique"):
        asyncio.run(_exec(fresh_db, _watchlist("jw_000000000002", "1" * 64)))
    with pytest.raises(Exception, match="ck_jlens_watchlists_aggregation"):
        asyncio.run(_exec(fresh_db, _watchlist("jw_000000000003", "3" * 64, aggregation="median")))
    with pytest.raises(Exception, match="ck_jlens_watchlists_disarmed_reason"):
        asyncio.run(_exec(fresh_db, _watchlist("jw_000000000004", "4" * 64, disarmed="bored")))
    asyncio.run(_exec(fresh_db, _watchlist("jw_000000000005", "5" * 64, disarmed="restart")))

    for _ in range(3):
        asyncio.run(_exec(fresh_db, _event("jw_000000000001")))
    asyncio.run(_exec(fresh_db, _event("jw_000000000001", "batch_1", 0)))
    asyncio.run(_exec(fresh_db, _event("jw_000000000001", "batch_1", 0, window="prompt")))
    with pytest.raises(Exception, match="uq_jlens_watch_events_batch_line"):
        asyncio.run(_exec(fresh_db, _event("jw_000000000001", "batch_1", 0)))
    with pytest.raises(Exception, match="ck_jlens_watch_events_origin"):
        asyncio.run(_exec(fresh_db, _event("jw_000000000001").replace("'live'", "'replay'")))
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM jlens_watch_events")) == [(5,)]
    asyncio.run(_exec(fresh_db, "DELETE FROM jlens_watchlists WHERE id = 'jw_000000000001'"))
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM jlens_watch_events")) == [(0,)]

    _alembic(fresh_db, "downgrade", "045")
    tables = asyncio.run(_query(fresh_db, "SELECT table_name FROM information_schema.tables "
                                          "WHERE table_name LIKE 'jlens_%' ORDER BY table_name"))
    assert tables == [("jlens_lenses",), ("jlens_overrides",)]
    _alembic(fresh_db, "upgrade", "046")


def test_the_orm_columns_equal_the_migration(fresh_db):
    # At head, not 046: later migrations add columns the ORM declares (048: `serving_math_version`, ENH-018 049).
    _alembic(fresh_db, "upgrade", "head")
    for model in (JLensWatchlist, JLensWatchEvent):
        rows = asyncio.run(_query(fresh_db, "SELECT column_name, is_nullable FROM information_schema.columns "
                                            f"WHERE table_name = '{model.__tablename__}'"))
        db = {name: nullable == "YES" for name, nullable in rows}
        orm = {c.name: bool(c.nullable) for c in model.__table__.columns}
        assert db == orm, model.__tablename__
        indexes = {name for (name,) in asyncio.run(_query(
            fresh_db, f"SELECT indexname FROM pg_indexes WHERE tablename = '{model.__tablename__}'"))}
        assert {i.name for i in model.__table__.indexes} <= indexes, model.__tablename__


def test_the_restart_reset_runs_on_postgresql(fresh_db):
    """047 FR-047.26 (task 8.4): `main.STALE_STATE_RESETS`' watchlist entry, verbatim, on PostgreSQL 16: an armed row
    is disarmed with `restart` (the check constraint admits it), an idle row keeps its own reason."""
    from miserver.main import STALE_STATE_RESETS

    _alembic(fresh_db, "upgrade", "046")
    asyncio.run(_exec(fresh_db, _watchlist("jw_00000000000a", "a1" * 32)))
    asyncio.run(_exec(fresh_db, _watchlist("jw_00000000000b", "b1" * 32, disarmed="operator")))
    asyncio.run(_exec(fresh_db, "UPDATE jlens_watchlists SET armed = true WHERE id = 'jw_00000000000a'"))
    (sql,) = [s for name, s, _ in STALE_STATE_RESETS if name == "reset_armed_jlens_watchlists"]
    asyncio.run(_exec(fresh_db, sql))
    rows = asyncio.run(_query(fresh_db, "SELECT id, armed, disarmed_reason FROM jlens_watchlists ORDER BY id"))
    assert rows == [("jw_00000000000a", False, "restart"), ("jw_00000000000b", False, "operator")]


def test_the_counts_aggregate_runs_on_postgresql(fresh_db):
    """047 task 8.7 (`GET /api/jlens/watchlists`' counts): `jlens_watch_store.counts` — `count`, `SUM(CASE fires)`,
    `max(event_time)` — on PostgreSQL 16, through the store's own query, not a copy: a fired, an unfired and a
    `fires IS NULL` row count 3 total and 1 fired; another watchlist's rows are not counted; none reads 0, 0, null."""
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from miserver.services import jlens_watch_store

    _alembic(fresh_db, "upgrade", "046")
    asyncio.run(_exec(fresh_db, _watchlist("jw_00000000c0a1", "c1" * 32)))
    asyncio.run(_exec(fresh_db, _watchlist("jw_00000000c0a2", "c2" * 32)))
    asyncio.run(_exec(fresh_db, _watchlist("jw_00000000c0a3", "c3" * 32)))
    for wid, fires, minute in (("jw_00000000c0a1", "false", 1), ("jw_00000000c0a1", "true", 3),
                               ("jw_00000000c0a1", "NULL", 2), ("jw_00000000c0a2", "true", 9)):
        asyncio.run(_exec(fresh_db, _event(wid).replace("NOW()", f"TIMESTAMPTZ '2026-12-10 09:0{minute}:00+00'")
                          .replace("n_fired, provisional", "fires, n_fired, provisional")
                          .replace("'completed', 0,", f"'completed', {fires}, 0,")))

    async def _counts() -> list[dict]:
        engine = create_async_engine(f"{PG_BASE}/{fresh_db}")
        try:
            async with AsyncSession(engine) as session:
                return [await jlens_watch_store.counts(session, w)
                        for w in ("jw_00000000c0a1", "jw_00000000c0a2", "jw_00000000c0a3")]
        finally:
            await engine.dispose()

    a, b, c = asyncio.run(_counts())
    assert (a["results_total"], a["results_fired"]) == (3, 1)
    assert a["last_result_at"].isoformat().startswith("2026-12-10T09:03")
    assert (b["results_total"], b["results_fired"]) == (1, 1)
    assert c == {"results_total": 0, "results_fired": 0, "last_result_at": None}
