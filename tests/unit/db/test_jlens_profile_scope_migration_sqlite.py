"""Migration 049 (2026-12-19): `jlens_profiles.scope`, default `block_output` for every stored profile, checked."""

from __future__ import annotations

import importlib.util

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.support.package_root import package_path

PATH = package_path("db", "migrations", "versions", "049_jlens_profile_scope.py")


def _revision():
    spec = importlib.util.spec_from_file_location("rev049", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_049_upgrades_and_downgrades_on_sqlite():
    rev = _revision()
    assert (rev.revision, rev.down_revision) == ("049", "048")
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE jlens_profiles (id VARCHAR(32) PRIMARY KEY)"))
        conn.execute(sa.text("INSERT INTO jlens_profiles (id) VALUES ('jp_old')"))
        rev.op = Operations(MigrationContext.configure(conn))
        rev.upgrade()
        assert conn.execute(sa.text("SELECT scope FROM jlens_profiles")).scalar_one() == "block_output"
        with pytest.raises(sa.exc.IntegrityError):
            with conn.begin_nested():
                conn.execute(sa.text("INSERT INTO jlens_profiles (id, scope) VALUES ('jp_bad', 'stream')"))
        rev.downgrade()
        assert "scope" not in {c["name"] for c in sa.inspect(conn).get_columns("jlens_profiles")}


def test_the_model_declares_the_column_and_its_check():
    from miserver.db.models.jlens_profile import JLensProfile

    col = JLensProfile.__table__.c.scope
    assert col.nullable is False and col.server_default is not None
    assert "ck_jlens_profiles_scope" in {c.name for c in JLensProfile.__table__.constraints}
