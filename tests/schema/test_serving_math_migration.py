"""ENH-018 049 task 10.1: migration 048 (`serving_math_version`, `steering_scope`) on PostgreSQL 16.

Upgrade to 048: the four event tables gain a nullable `serving_math_version` (old rows stay null, E1); `profiles` and
`circuits` gain `steering_scope` NOT NULL with server default `all`. Downgrade to 047 drops the six columns; upgrade
again. Skips loudly without PostgreSQL (fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from tests.schema.test_schema_guards import PG_BASE
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available, _query
from tests.support.env_flags import flag

EVENTS = ("sensing_events", "circuit_edge_sensing_events", "jlens_watch_events", "probe_events", "batches")
SCOPED = ("profiles", "circuits")


@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"smv_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def _cols(db: str, column: str) -> dict[str, tuple[str, str | None]]:
    rows = asyncio.run(_query(db, "SELECT table_name, is_nullable, column_default FROM information_schema.columns "
                                  f"WHERE column_name = '{column}'"))
    return {r[0]: (r[1], r[2]) for r in rows}


def test_048_round_trip(fresh_db):
    _alembic(fresh_db, "upgrade", "048")
    versions = _cols(fresh_db, "serving_math_version")
    assert set(EVENTS) <= set(versions) and all(versions[t][0] == "YES" for t in EVENTS)
    scopes = _cols(fresh_db, "steering_scope")
    assert set(SCOPED) <= set(scopes)
    assert all(scopes[t][0] == "NO" and "all" in (scopes[t][1] or "") for t in SCOPED)
    _alembic(fresh_db, "downgrade", "047")
    assert not set(EVENTS) & set(_cols(fresh_db, "serving_math_version"))
    assert not set(SCOPED) & set(_cols(fresh_db, "steering_scope"))
    _alembic(fresh_db, "upgrade", "048")
