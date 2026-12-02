"""A real, empty SQLite database behind the application's own session factory (DEBT_TASKS 6.4, DEBT-043-d).

A test that drives code which opens `miserver.db.base.async_session_factory` itself (the detailed health
endpoint, unload teardown, the lease and weights routes, `get_db`) must give that code a database of its own.
Unpatched, the open reaches `session_factory_guard`'s sandbox, is refused, and the `_no_unpatched_factory_open`
fixture in `tests/conftest.py` fails the test: the code under test usually caught the refusal, so the test was
exercising a database-failure path it never stated.

`bind(monkeypatch, factory)` points the factory at `factory` in `miserver.db.base` AND in every `miserver` module
that copied it at import (`from miserver.db.base import async_session_factory`, as `miserver.api.dependencies`
does for `get_db`): patching `miserver.db.base` alone leaves those copies on the sandbox.

The `app_db` fixture (registered in `tests/conftest.py`) is the usual way in:
`pytestmark = pytest.mark.usefixtures("app_db")`, or take `app_db` as an argument to seed rows through it. The
database is a file in `tmp_path` with every table created and no rows, and its engine has no pool, so a
connection is opened on whatever event loop asks (a `TestClient` runs the app on its own loop).
"""

from __future__ import annotations

import shutil
import sys
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool


def _foreign_keys_on(engine: Any) -> None:
    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):  # noqa: ANN001
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def bind(monkeypatch: Any, factory: Any) -> None:
    """Point the application's session factory at `factory` everywhere it is held, for this test only."""
    import miserver.db.base as base

    current = base.async_session_factory
    monkeypatch.setattr(base, "async_session_factory", factory)
    for name, module in list(sys.modules.items()):
        if module is None or module is base or not name.startswith("miserver"):
            continue
        if module.__dict__.get("async_session_factory") is current:
            monkeypatch.setattr(module, "async_session_factory", factory)


def create_schema(path: Any) -> None:
    """A new SQLite file at `path` holding every table and no rows."""
    import miserver.db.models  # noqa: F401  (every table on the metadata)
    from miserver.db.base import Base

    sync = create_engine(f"sqlite:///{path}")
    _foreign_keys_on(sync)
    Base.metadata.create_all(sync)
    sync.dispose()


def make(path: Any, template: Any = None) -> tuple[Any, Any]:
    """(async engine, session factory) on a SQLite file at `path` holding every table: a copy of `template`
    (built once by `create_schema`; creating every table per test costs about 0.4 s), else built here."""
    if template is not None:
        shutil.copyfile(template, path)
    else:
        create_schema(path)
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}", poolclass=NullPool)
    _foreign_keys_on(engine.sync_engine)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False,
                                 autocommit=False, autoflush=False)
    return engine, factory
