"""ENH-016 048 task 4.5 on PostgreSQL: a restart leaves no active J-Lens profile row and no live claim.

The real `main.lifespan` runs against a database migrated from empty with Alembic (the schema guards' fixture), holding
an active profile and its live claim as a killed process leaves them. SQLite's run is in
`tests/unit/services/test_jlens_profile_lifecycle.py`; this one proves the reset statement and the claim release are
valid PostgreSQL (`is_active = true`, `CURRENT_TIMESTAMP` into a `timestamptz`). Negative control M23 (the reset entry
removed) turns it red. Skips without a server; `MISERVER_REQUIRE_PG=1` makes that a failure.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.schema.test_schema_guards import PG_BASE, migrated_db  # noqa: F401 - fixture


def test_a_restart_leaves_no_active_profile_and_no_claim_on_postgresql(migrated_db, monkeypatch):  # noqa: F811
    import miserver.main as main
    from tests.support import app_db as harness

    async def run() -> tuple:
        engine = create_async_engine(f"{PG_BASE}/{migrated_db}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as conn:
                await conn.execute(sa.text(
                    "INSERT INTO jlens_lenses (id, source, import_status) VALUES ('jl_pg', 'local', 'imported')"))
                await conn.execute(sa.text(
                    "INSERT INTO jlens_profiles (id, name, lens_id, lens_sha256, primitive, direction_basis, "
                    "positions, layers, tokens, document_path, document_sha256, is_active, layers_stated, direction_check) VALUES "
                    "('jp_pg', 'p', 'jl_pg', :sha, 'additive', 'unembedding_row_mean_unit', 'all', '[2]', '[]', '/x', :sha, "
                    "true, true, 'pass')"), {"sha": "a" * 64})
                await conn.execute(sa.text(
                    "INSERT INTO circuit_layer_claims (owner_kind, jlens_profile_id, layer, composed) VALUES "
                    "('jlens_profile', 'jp_pg', 2, false)"))
            harness.bind(monkeypatch, factory)
            monkeypatch.setattr(main, "start_batch_api", AsyncMock())
            monkeypatch.setattr(main, "stop_batch_api", AsyncMock())
            monkeypatch.setattr(main, "disarm_probes_on_startup", AsyncMock(return_value=[]))
            monkeypatch.setattr(main.settings, "AUTO_LOAD_MODEL", None, raising=False)
            async with main.lifespan(MagicMock()):
                pass
            async with engine.connect() as conn:
                row = (await conn.execute(sa.text(
                    "SELECT is_active, deactivated_reason, deactivated_at IS NOT NULL FROM jlens_profiles "
                    "WHERE id = 'jp_pg'"))).one()
                live = (await conn.execute(sa.text(
                    "SELECT count(*) FROM circuit_layer_claims WHERE released_at IS NULL"))).scalar_one()
            return tuple(row), live
        finally:
            await engine.dispose()

    row, live = asyncio.run(run())
    assert row == (False, "restart", True)
    assert live == 0
