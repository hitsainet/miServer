"""ENH-018 049 task 10.1: migration 048 upgrades and downgrades on SQLite (the PostgreSQL round trip runs in
`tests/schema/test_serving_math_migration.py`). The six tables are created bare: 048 only adds columns to them."""

from __future__ import annotations

import importlib.util

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.support.package_root import package_path

PATH = package_path("db", "migrations", "versions", "048_serving_math_version.py")
EVENTS = ("sensing_events", "circuit_edge_sensing_events", "jlens_watch_events", "probe_events", "batches")
SCOPED = ("profiles", "circuits")


def _revision():
    spec = importlib.util.spec_from_file_location("rev048", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _columns(conn, table):
    return {c["name"]: c for c in sa.inspect(conn).get_columns(table)}


def test_048_upgrades_and_downgrades_on_sqlite():
    rev = _revision()
    assert (rev.revision, rev.down_revision) == ("048", "047")
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn:
        for table in EVENTS + SCOPED:
            conn.execute(sa.text(f"CREATE TABLE {table} (id VARCHAR(32) PRIMARY KEY)"))
        conn.execute(sa.text("INSERT INTO profiles (id) VALUES ('old')"))
        ops = Operations(MigrationContext.configure(conn))
        rev.op = ops
        rev.upgrade()
        for table in EVENTS:
            col = _columns(conn, table)["serving_math_version"]
            assert col["nullable"] is True
        for table in SCOPED:
            col = _columns(conn, table)["steering_scope"]
            assert col["nullable"] is False
        # An existing row reads the server default; nothing is backfilled on the event tables.
        assert conn.execute(sa.text("SELECT steering_scope FROM profiles")).scalar_one() == "all"
        rev.downgrade()
        for table in EVENTS:
            assert "serving_math_version" not in _columns(conn, table)
        for table in SCOPED:
            assert "steering_scope" not in _columns(conn, table)


def test_the_models_declare_the_migrated_columns():
    from miserver.db.base import Base
    import miserver.db.models  # noqa: F401

    for table in EVENTS:
        assert "serving_math_version" in Base.metadata.tables[table].c
    for table in SCOPED:
        assert Base.metadata.tables[table].c.steering_scope.server_default.arg == "all"
