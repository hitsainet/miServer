"""The unit suite never opens the application's own session factory against the workstation's database
(DEBT_TASKS 6.3, DEBT-043-c; `tests/support/session_factory_guard.py`).

Control: drop `session_factory_guard.install()` from `tests/conftest.py` -> red.

DEBT-043-d (DEBT_TASKS 6.4): every open of the sandbox is recorded with the test that made it, and the
`_no_unpatched_factory_open` fixture fails that test (controls in `0xcc/reviews/train_s1_2026-11-28.md` §2: the
recorder's listener removed, the fixture's failure dropped, `app_db.bind` binding only the base, each red).
"""

from __future__ import annotations

import time

import pytest

from tests.unit.f28_fixtures import db  # noqa: F401 - fixture


def test_the_factory_and_its_copies_are_bound_to_the_sandbox():
    import miserver.api.dependencies as deps
    import miserver.db as db
    import miserver.db.base as base
    from miserver.core.config import settings
    from tests.support.session_factory_guard import SANDBOX_URL

    url = base.async_session_factory.kw["bind"].url
    assert url.render_as_string(hide_password=False) == SANDBOX_URL
    assert (url.host, url.port) == ("127.0.0.1", 1)
    assert base.engine is base.async_session_factory.kw["bind"]
    assert deps.async_session_factory is base.async_session_factory, "dependencies kept the real factory"
    assert db.async_session_factory is base.async_session_factory
    assert settings.DATABASE_URL != SANDBOX_URL, "the settings must be untouched"


@pytest.mark.asyncio
@pytest.mark.opens_unpatched_factory
async def test_an_unpatched_open_is_refused_at_once():
    import sqlalchemy
    from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

    import miserver.db.base as base

    started = time.monotonic()
    with pytest.raises((OSError, OperationalError, InterfaceError, DBAPIError)):
        async with base.async_session_factory() as session:
            await session.execute(sqlalchemy.text("select 1"))
    assert time.monotonic() - started < 10


@pytest.mark.asyncio
@pytest.mark.opens_unpatched_factory
async def test_an_unpatched_open_is_recorded_against_the_test_that_made_it():
    import sqlalchemy

    import miserver.db.base as base
    from tests.support import session_factory_guard as guard

    before = len(guard.OPENS)
    with pytest.raises(Exception):
        async with base.async_session_factory() as session:
            await session.execute(sqlalchemy.text("select 1"))
    new = guard.OPENS[before:]
    assert len(new) == 1, new
    assert new[0]["test"].startswith(
        "tests/unit/test_session_factory_is_sandboxed.py::test_an_unpatched_open_is_recorded_against_the_test_that_made_it"
    )
    assert any("test_session_factory_is_sandboxed.py" in frame for frame in new[0]["frames"]), new[0]["frames"]
    cursor, failure = guard.unpatched_opens_since(before)
    assert cursor == len(guard.OPENS)
    assert failure is not None and failure.startswith("1 unpatched open(s)") and "app_db" in failure
    assert guard.unpatched_opens_since(cursor) == (cursor, None)


def test_the_guard_fixture_runs_for_every_test(request):
    """The live fixture set of an ordinary test, not the conftest's text."""
    assert "_no_unpatched_factory_open" in request.fixturenames


def _drive_guard_fixture(marker):
    """Run the conftest fixture's body over one recorded open; the cursor moves past it, so this test's own guard
    sees nothing new."""
    from types import SimpleNamespace

    import tests.conftest as conftest
    from tests.support import session_factory_guard as guard

    body = conftest._no_unpatched_factory_open._get_wrapped_function()
    steps = body(SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda name: marker)))
    next(steps)
    guard.OPENS.append({"test": "planted", "frames": ["miserver/planted.py:1 planted_open"]})
    try:
        next(steps)
    except StopIteration:
        return None
    raise AssertionError("the fixture yielded twice")


def test_the_guard_fixture_fails_a_test_that_opened_the_sandbox():
    with pytest.raises(pytest.fail.Exception, match=r"1 unpatched open\(s\).*planted_open"):
        _drive_guard_fixture(None)


def test_the_marker_exempts_a_deliberate_open():
    assert _drive_guard_fixture(object()) is None


@pytest.mark.asyncio
async def test_app_db_binds_the_base_and_every_module_copy(app_db):
    import sqlalchemy

    import miserver.api.dependencies as deps
    import miserver.db as db
    import miserver.db.base as base
    from tests.support import session_factory_guard as guard

    assert base.async_session_factory is app_db
    assert deps.async_session_factory is app_db, "get_db would still open the sandbox"
    assert db.async_session_factory is app_db
    before = len(guard.OPENS)
    async for session in deps.get_db():
        assert (await session.execute(sqlalchemy.text("select count(*) from profiles"))).scalar() == 0
    assert len(guard.OPENS) == before


def test_the_f28_db_harness_binds_every_module_copy(db):  # noqa: F811
    """`tests/unit/f28_fixtures.db` used to patch `miserver.db.base` only, so `get_db` (which holds a module copy)
    still opened the sandbox under a test that believed it had a database."""
    import miserver.api.dependencies as deps
    import miserver.db.base as base

    assert base.async_session_factory is db
    assert deps.async_session_factory is db
