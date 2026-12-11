"""ENH-016 047 task 1.6: migration 046 upgrades and downgrades on SQLite (the PostgreSQL 16 round trip is
`tests/schema/test_jlens_watchlists_migration.py`). The revision runs alone through Alembic's operations against an
empty SQLite database (it creates two tables and references nothing older), so this needs no server.
"""

from __future__ import annotations

import importlib.util

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.support.package_root import package_path

PATH = package_path("db", "migrations", "versions", "046_jlens_watchlists.py")


def _revision():
    spec = importlib.util.spec_from_file_location("rev046", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_046_upgrades_and_downgrades_on_sqlite():
    rev = _revision()
    assert (rev.revision, rev.down_revision) == ("046", "045")
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn:
        ops = Operations(MigrationContext.configure(conn))
        rev.op = ops
        rev.upgrade()
        inspector = sa.inspect(conn)
        assert {"jlens_watchlists", "jlens_watch_events"} <= set(inspector.get_table_names())
        indexes = {i["name"]: i for i in inspector.get_indexes("jlens_watch_events")}
        assert indexes["uq_jlens_watch_events_batch_line"]["unique"]
        conn.execute(sa.text("PRAGMA foreign_keys=ON"))
        rev.downgrade()
        assert not {"jlens_watchlists", "jlens_watch_events"} & set(sa.inspect(conn).get_table_names())
