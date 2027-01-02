"""The shared database fixtures that code under test opens sessions on give each session its own connection.

An in-memory `sqlite+aiosqlite:///:memory:` engine gets a `StaticPool`: every session runs on ONE connection, and
a transaction belongs to the connection, not the session. A session that closes (an implicit ROLLBACK; under
SQLAlchemy 2.1 it can run as its own task) while another has flushed and not committed rolls that write back, and
the writer's commit then commits nothing. Production (PostgreSQL, a pooled connection per session) cannot do this.
It made "one event row per request" flaky in `test_g1_weights_provisional.py` (`e78c6c6a`) and lost the rule
runner's revision in 2026-11 (`rule_runner_resource_limit_2026-11-21.md`). Record:
`0xcc/reviews/test_races_2026-12-28.md`.

Each case flushes a write, lets a second session open, read and close, and then commits: the row must be there.
Pointing a fixture back at an in-memory engine turns its case red (control TR-D1 in the record).
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

pytestmark = pytest.mark.asyncio


async def _nested_close_keeps_the_write(factory, key: str) -> None:
    from miserver.db.models.app_setting import AppSetting

    async with factory() as writer:
        writer.add(AppSetting(key=key, value="kept"))
        await writer.flush()
        async with factory() as other:
            await other.execute(select(AppSetting))
        await writer.commit()
    async with factory() as reader:
        assert (await reader.get(AppSetting, key)) is not None, (
            "a committed write was rolled back by another session's close: the fixture shares one connection")


async def test_app_db_isolates_sessions(app_db):
    await _nested_close_keeps_the_write(app_db, "isolation_app_db")


async def test_the_f28_db_fixture_isolates_sessions(db):  # noqa: F811
    await _nested_close_keeps_the_write(db, "isolation_f28_db")


async def test_the_f28_db_fixture_is_the_application_factory(db):  # noqa: F811
    """The wiring: the isolated factory is the one the application opens (`bind`), in `miserver.db.base` and in
    the copy `get_db` holds."""
    import miserver.api.dependencies as deps
    import miserver.db.base as base

    assert base.async_session_factory is db
    assert deps.async_session_factory is db


async def test_the_shared_test_engine_names_a_lost_write(test_engine):
    """`tests/conftest.py`'s `test_engine` stays in memory (one connection, fast), so the same nested close DOES
    lose the write there; its guard must catch it and fail the test. Asserted here on the guard the fixture
    installed (`ACTIVE`), whose violation is then cleared so this test's own teardown passes. Removing the guard
    from the fixture turns this red (control TR-D3)."""
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from miserver.db.models.app_setting import AppSetting
    from tests.support.shared_connection_guard import ACTIVE

    guard = ACTIVE.get(id(test_engine.sync_engine))
    assert guard is not None, "test_engine has no SharedConnectionGuard"
    factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as writer:
        writer.add(AppSetting(key="isolation_shared", value="lost"))
        await writer.flush()
        async with factory() as other:
            await other.execute(select(AppSetting))
        await writer.commit()
    async with factory() as reader:
        assert (await reader.get(AppSetting, "isolation_shared")) is None, "the in-memory engine kept it"
    assert guard.violations, "the guard saw no lost write"
    guard.violations.clear()
