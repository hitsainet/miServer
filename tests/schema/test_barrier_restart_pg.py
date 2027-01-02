"""056 finding D on PostgreSQL 16: `main.STALE_STATE_RESETS`' profile entry, verbatim. A profile that names steering
barriers and holds no feature steering stays active across a restart (it is what puts a restored barrier in scope);
every other active profile is switched off. The JSONB casts are the reason for a run on PostgreSQL."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from tests.schema.test_approvals_migration import _exec
from tests.schema.test_schema_guards import PG_BASE  # noqa: F401 - the same server the helpers use
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available, _query
from tests.support.env_flags import flag

ROWS = [("prof_guard", "{}", '["pr_1"]', True), ("prof_both", '{"3": 5.0}', '["pr_1"]', False),
        ("prof_steer", '{"3": 5.0}', "[]", False), ("prof_empty", "{}", "[]", False)]



@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"bguard_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def test_the_restart_keeps_only_a_barrier_only_profile_active(fresh_db):
    from miserver.main import STALE_STATE_RESETS

    _alembic(fresh_db, "upgrade", "head")
    (sql,) = [s for name, s, _ in STALE_STATE_RESETS if name == "deactivated_stale_profiles"]
    kept = {}
    for pid, steering, barriers, _ in ROWS:  # one at a time: `idx_single_active_profile` allows one active row
        asyncio.run(_exec(fresh_db, "INSERT INTO profiles (id, name, steering, barrier_ids, is_active) VALUES "
                                    f"('{pid}', '{pid}', '{steering}'::jsonb, '{barriers}'::jsonb, true)"))
        asyncio.run(_exec(fresh_db, sql))
        ((kept[pid],),) = asyncio.run(_query(fresh_db, f"SELECT is_active FROM profiles WHERE id = '{pid}'"))
        asyncio.run(_exec(fresh_db, "DELETE FROM profiles"))
    assert kept == {pid: active for pid, _, _, active in ROWS}
