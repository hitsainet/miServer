"""ENH-016 048 task 1.1: migration 047 (`jlens_profiles`, owner-kinded `circuit_layer_claims`) on PostgreSQL 16.

- an existing circuit claim written at 045 reads `owner_kind = 'circuit'` after the upgrade;
- a J-Lens claim row is admitted; one with `composed = true` is refused (`ck_claim_jlens_never_composed`); a row
  naming both owners or neither is refused (`ck_claim_one_owner`);
- the partial unique index decides a J-Lens row against a circuit row on one layer, as it does for two circuits;
- the downgrade REFUSES while a J-Lens claim row exists, and with it gone restores 045 (round trip);
- the ORM columns of both tables equal the migration's.

Skips loudly without PostgreSQL (fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid

import pytest

from miserver.db.models.circuit_layer_claim import CircuitLayerClaim
from miserver.db.models.jlens_profile import JLensProfile
from tests.schema.test_approvals_migration import _exec
from tests.schema.test_schema_guards import PG_BASE
from tests.schema.test_weights_origin_migration import REPO, _admin, _alembic, _pg_available, _query
from tests.support.env_flags import flag


@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"jlens_prof_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


_CIRCUIT = ("INSERT INTO circuits (id, name, circuit_meta, layers, is_active) VALUES "
            "('{id}', '{id}', '{{}}', '[]', true)")
_LENS = ("INSERT INTO jlens_lenses (id, lens_sha256, source, import_status, mounted, stale) VALUES "
         "('jl_000000000001', '" + "c" * 64 + "', 'local', 'imported', false, false)")
_PROFILE = ("INSERT INTO jlens_profiles (id, name, lens_id, lens_sha256, primitive, direction_basis, positions, layers, "
            "layers_stated, tokens, document_path, document_sha256, direction_check) VALUES ('{id}', 'p', "
            "'jl_000000000001', '" + "c" * 64 + "', 'coordinate_swap', 'unembedding_row_mean_unit', 'all', '[3]', "
            "true, '[]', '/x', '" + "d" * 64 + "', 'pass')")


def _claim(*, layer: int, circuit: str | None = None, profile: str | None = None, kind: str | None = None,
           composed: bool = False) -> str:
    cols = ["layer", "composed"]
    vals = [str(layer), "true" if composed else "false"]
    if kind is not None:
        cols.append("owner_kind")
        vals.append(f"'{kind}'")
    if circuit is not None:
        cols.append("circuit_id")
        vals.append(f"'{circuit}'")
    if profile is not None:
        cols.append("jlens_profile_id")
        vals.append(f"'{profile}'")
    return f"INSERT INTO circuit_layer_claims ({', '.join(cols)}) VALUES ({', '.join(vals)})"


def test_047_round_trip_owner_kind_checks_and_refusing_downgrade(fresh_db):
    _alembic(fresh_db, "upgrade", "046")
    asyncio.run(_exec(fresh_db, _CIRCUIT.format(id="c_old")))
    asyncio.run(_exec(fresh_db, _claim(layer=1, circuit="c_old")))

    _alembic(fresh_db, "upgrade", "047")
    assert asyncio.run(_query(fresh_db, "SELECT owner_kind, circuit_id, jlens_profile_id FROM circuit_layer_claims")) \
        == [("circuit", "c_old", None)]

    asyncio.run(_exec(fresh_db, _LENS))
    asyncio.run(_exec(fresh_db, _PROFILE.format(id="jp_000000000001")))
    with pytest.raises(Exception, match="ck_claim_jlens_never_composed"):
        asyncio.run(_exec(fresh_db, _claim(layer=3, profile="jp_000000000001", kind="jlens_profile", composed=True)))
    with pytest.raises(Exception, match="ck_claim_one_owner"):
        asyncio.run(_exec(fresh_db, _claim(layer=3, circuit="c_old", profile="jp_000000000001",
                                           kind="jlens_profile")))
    with pytest.raises(Exception, match="ck_claim_one_owner"):
        asyncio.run(_exec(fresh_db, _claim(layer=3, kind="jlens_profile")))
    with pytest.raises(Exception, match="ck_claim_one_owner"):
        asyncio.run(_exec(fresh_db, _claim(layer=3, profile="jp_000000000001")))  # default kind 'circuit'
    asyncio.run(_exec(fresh_db, _claim(layer=3, profile="jp_000000000001", kind="jlens_profile")))
    # The unchanged partial unique index decides J-Lens against circuit on one layer.
    asyncio.run(_exec(fresh_db, _CIRCUIT.format(id="c_new")))
    with pytest.raises(Exception, match="uq_circuit_layer_claim_live"):
        asyncio.run(_exec(fresh_db, _claim(layer=3, circuit="c_new")))
    with pytest.raises(Exception, match="ck_jlens_profiles_clamp_basis"):
        asyncio.run(_exec(fresh_db, _PROFILE.format(id="jp_000000000002").replace("'coordinate_swap'", "'clamp'")))

    result = subprocess.run([sys.executable, "-m", "alembic", "downgrade", "046"], cwd=REPO, capture_output=True,
                            text=True, env={**os.environ, "DATABASE_URL": f"{PG_BASE}/{fresh_db}"}, timeout=600)
    assert result.returncode != 0 and "refusing to downgrade 047" in result.stderr

    asyncio.run(_exec(fresh_db, "DELETE FROM circuit_layer_claims WHERE owner_kind = 'jlens_profile'"))
    _alembic(fresh_db, "downgrade", "046")
    assert asyncio.run(_query(fresh_db, "SELECT table_name FROM information_schema.tables "
                                        "WHERE table_name = 'jlens_profiles'")) == []
    assert asyncio.run(_query(fresh_db, "SELECT is_nullable FROM information_schema.columns WHERE "
                                        "table_name = 'circuit_layer_claims' AND column_name = 'circuit_id'")) \
        == [("NO",)]
    _alembic(fresh_db, "upgrade", "047")


def test_the_orm_columns_equal_the_migration(fresh_db):
    # The ORM models the HEAD schema, so compare at head: comparing at 047 went red when 049 added
    # `jlens_profiles.scope` (2026-12-19, f096b2c9).
    _alembic(fresh_db, "upgrade", "head")
    for model in (JLensProfile, CircuitLayerClaim):
        rows = asyncio.run(_query(fresh_db, "SELECT column_name, is_nullable FROM information_schema.columns "
                                            f"WHERE table_name = '{model.__tablename__}'"))
        db = {name: nullable == "YES" for name, nullable in rows}
        orm = {c.name: bool(c.nullable) for c in model.__table__.columns}
        assert db == orm, model.__tablename__
    # 049: scope is NOT NULL with server default 'block_output', so every stored profile keeps block scope.
    assert asyncio.run(_query(fresh_db, "SELECT is_nullable, column_default FROM information_schema.columns "
                                        "WHERE table_name = 'jlens_profiles' AND column_name = 'scope'")) \
        == [("NO", "'block_output'::character varying")]
