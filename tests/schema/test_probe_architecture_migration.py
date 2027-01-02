"""055 FTASKS 7.1 / 7.3: migration 051 adds the seven architecture columns to `probes` (with the backfill and the
`head_state` CHECK), widens the approvals action CHECK with `guard_setting_write` (3.8a), and its downgrade refuses
while a non-linear probe exists.

The SQLite half always runs (the Python backfill); the PostgreSQL half (the SQL backfill, the production dialect) skips
loudly without a server and fails under `MISERVER_REQUIRE_PG=1` (the `Schema guards (PostgreSQL 16)` CI job).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.schema.test_probe_sessions_migration import _exec, fresh_db  # noqa: F401
from tests.schema.test_weights_origin_migration import _alembic, _query
from tests.support.package_root import package_path

MIGRATION = package_path("db", "migrations", "versions", "051_probe_architecture.py")
COLUMNS = {"definition_kind", "architecture_type", "capabilities", "parameter_count",
           "head_sha256", "head_bytes", "head_state"}
LINEAR = {"streamable": True, "differentiable": True, "steerable": False}


def _module():
    spec = importlib.util.spec_from_file_location("m051", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _definition(n: int, query: int | None = None) -> dict:
    head = {"weights": [0.1] * n, "norm_mean": [0.0] * n, "norm_std": [1.0] * n}
    if query is not None:
        head["attention_query"] = [0.5] * query
    return {"name": "x", "head": head}


SEEDED = {"pr_w8": _definition(8), "pr_aq": _definition(4, query=4), "pr_nohead": {"name": "x"}}
EXPECTED_COUNT = {"pr_w8": 9, "pr_aq": 9, "pr_nohead": None}


def test_the_migration_names_its_place_and_literal_lists():
    m = _module()
    assert (m.revision, m.down_revision) == ("051", "050")
    assert set(m.COLUMNS) == COLUMNS
    assert m.HEAD_STATES == ("ready", "awaiting_weights")
    assert m.LINEAR_CAPABILITIES == LINEAR


def test_the_model_columns_match_the_migration():
    from miserver.db.models.probe import HEAD_STATES, Probe

    table = Probe.__table__
    assert COLUMNS <= set(table.c.keys())
    assert HEAD_STATES == _module().HEAD_STATES
    assert table.c.head_state.server_default.arg == "ready" and not table.c.head_state.nullable
    assert table.c.architecture_type.server_default.arg == "linear"
    assert table.c.definition_kind.server_default.arg == "mistudio.probe-definition/v1"
    assert any(ix.name == "ix_probes_head_sha256" for ix in table.indexes)


# ── SQLite ───────────────────────────────────────────────────────────────────────


def _run(engine, step: str) -> None:
    with engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            getattr(_module(), step)()


@pytest.fixture
def sqlite_050(tmp_path):
    """A SQLite database in the 050 shape: the ORM schema with 051 taken off by its own downgrade."""
    from miserver.db.base import Base
    import miserver.db.models  # noqa: F401 - every table

    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    Base.metadata.create_all(engine)
    _run(engine, "downgrade")
    yield engine
    engine.dispose()


def _seed_sqlite(conn) -> None:
    for probe_id, definition in SEEDED.items():
        conn.execute(sa.text(
            "INSERT INTO probes (id, name, definition, hf_id, d_model, n_layers, layer, rule, scope, rung, basis, "
            "streamable, armed, threshold_revision, detector_digest_source, created_at, updated_at) VALUES "
            "(:id, :id, :d, 'm', 8, 2, 0, 'mean', 'all', 2, 'residual', 1, 0, 1, 'unknown', CURRENT_TIMESTAMP, "
            "CURRENT_TIMESTAMP)"), {"id": probe_id, "d": json.dumps(definition)})


def test_sqlite_upgrade_backfills_and_downgrade_refuses_a_nonlinear_row(sqlite_050):
    engine = sqlite_050
    with engine.begin() as conn:
        _seed_sqlite(conn)
    _run(engine, "upgrade")
    with engine.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT id, definition_kind, architecture_type, capabilities, parameter_count, head_state "
            "FROM probes ORDER BY id")).all()
    for probe_id, kind, arch, caps, count, state in rows:
        assert (kind, arch, state) == ("mistudio.probe-definition/v1", "linear", "ready")
        assert json.loads(caps) == LINEAR
        assert count == EXPECTED_COUNT[probe_id], probe_id
    with engine.begin() as conn, pytest.raises(sa.exc.IntegrityError):
        conn.execute(sa.text("UPDATE probes SET head_state = 'half_there' WHERE id = 'pr_w8'"))

    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE probes SET architecture_type = 'mlp' WHERE id = 'pr_w8'"))
    with pytest.raises(RuntimeError, match="1 probe"):
        _run(engine, "downgrade")
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE probes SET architecture_type = 'linear' WHERE id = 'pr_w8'"))
    # Review 2026-12-27: a v2 linear head (weights by reference) is not readable by the v1 runtime either.
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE probes SET definition_kind = 'mistudio.probe-definition/v2', "
                             "head_sha256 = :s WHERE id = 'pr_w8'"), {"s": "a" * 64})
    with pytest.raises(RuntimeError, match="1 probe"):
        _run(engine, "downgrade")
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE probes SET definition_kind = 'mistudio.probe-definition/v1' WHERE id = 'pr_w8'"))
    with pytest.raises(RuntimeError, match="1 probe"):
        _run(engine, "downgrade")
    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE probes SET head_sha256 = NULL WHERE id = 'pr_w8'"))
    _run(engine, "downgrade")
    with engine.connect() as conn:
        columns = {row[1] for row in conn.execute(sa.text("PRAGMA table_info(probes)")).all()}
    assert not (COLUMNS & columns)


# ── PostgreSQL (the production dialect; skipped loudly without a server) ─────────


def _pg_probe(probe_id: str, definition: dict) -> str:
    return (
        "INSERT INTO probes (id, name, definition, hf_id, d_model, n_layers, layer, rule, scope, "
        f"rung) VALUES ('{probe_id}', '{probe_id}', '{json.dumps(definition)}'::jsonb, 'm', 8, 2, "
        "0, 'mean', 'all', 2)"
    )


def _approval(action: str) -> str:
    return ("INSERT INTO approval_requests (id, action, executor_key, summary, payload, request_digest, "
            f"requested_by, status, expires_at) VALUES ('apr_{action}', '{action}', 'k', '{{}}', '{{}}', "
            f"'{'0' * 64}', 'agent:x', 'pending', NOW())")


def test_pg_051_backfills_checks_and_refuses_its_downgrade_while_an_mlp_exists(fresh_db):  # noqa: F811
    _alembic(fresh_db, "upgrade", "050")
    for probe_id, definition in SEEDED.items():
        asyncio.run(_exec(fresh_db, _pg_probe(probe_id, definition)))
    with pytest.raises(Exception, match="ck_approval_requests_action"):
        asyncio.run(_exec(fresh_db, _approval("guard_setting_write")))  # 051's, not yet

    _alembic(fresh_db, "upgrade", "051")
    rows = asyncio.run(_query(fresh_db, "SELECT id, definition_kind, architecture_type, capabilities, "
                                        "parameter_count, head_state, head_sha256, head_bytes FROM probes"))
    for probe_id, kind, arch, caps, count, state, sha, nbytes in rows:
        assert (kind, arch, state, sha, nbytes) == ("mistudio.probe-definition/v1", "linear", "ready", None, None)
        assert (json.loads(caps) if isinstance(caps, str) else caps) == LINEAR
        assert count == EXPECTED_COUNT[probe_id], probe_id
    with pytest.raises(Exception, match="ck_probes_head_state"):
        asyncio.run(_exec(fresh_db, "UPDATE probes SET head_state = 'half_there' WHERE id = 'pr_w8'"))
    asyncio.run(_exec(fresh_db, _approval("guard_setting_write")))

    asyncio.run(_exec(fresh_db, "UPDATE probes SET architecture_type = 'mlp' WHERE id = 'pr_w8'"))
    with pytest.raises(AssertionError, match="1 probe"):
        _alembic(fresh_db, "downgrade", "050")
    asyncio.run(_exec(fresh_db, "UPDATE probes SET architecture_type = 'linear' WHERE id = 'pr_w8'"))
    _alembic(fresh_db, "downgrade", "050")
    left = asyncio.run(_query(fresh_db, "SELECT action FROM approval_requests"))
    assert left == []
    columns = asyncio.run(_query(fresh_db, "SELECT column_name FROM information_schema.columns "
                                           "WHERE table_name = 'probes'"))
    assert not (COLUMNS & {c for (c,) in columns})
