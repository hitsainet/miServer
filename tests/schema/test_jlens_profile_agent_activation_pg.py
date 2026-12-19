"""049-C D1: an approved AI-agent activation of a J-Lens profile, run end to end on PostgreSQL 16.

`jlens_profiles.activated_by` is String(16) with `ck_jlens_profiles_activated_by` (`operator` or `agent`). The route
once stored the agent's name (`agent:miworkbench-mcp`, 21 characters): SQLite accepted it, PostgreSQL refused the
approved activation ("value too long for type character varying(16)"). Here the live route, the approval queue and the
real activation run against a migrated PostgreSQL database, so the column length and the check are really exercised.

Skips loudly without PostgreSQL (fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid

import pytest
import torch
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from miserver.api.dependencies import get_inference_service
from miserver.core.config import settings
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services import jlens_gate, jlens_mount, jlens_store
from miserver.services.jlens_runtime import JLensRuntime
from tests.schema.test_schema_guards import PG_BASE
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available
from tests.support import app_db as harness
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf
from tests.support.env_flags import flag
from tests.unit.batch_fixtures import app_with_db, client_for

AGENT = {"X-miLLM-Agent": "agent:miworkbench-mcp"}  # the live caller's name: 21 characters
IDENTITY = {"repo_id": mf.REPO, "revision": "a" * 40, "quantization": "FP32"}


class Slot:
    @contextlib.asynccontextmanager
    async def hold_admission(self):
        yield


@pytest.fixture(scope="module")
def pg_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — the activated_by column needs a real server")
    name = f"jlens_agent_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        _alembic(name, "upgrade", "head")
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


@pytest.fixture
async def pg(pg_db, tmp_path, monkeypatch):
    engine = create_async_engine(f"{PG_BASE}/{pg_db}")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    harness.bind(monkeypatch, factory)
    monkeypatch.setattr(settings, "JLENS_ROOT", str(tmp_path / "jroot"))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    JLensRuntime().reset()
    yield factory
    for p in JLensRuntime().installed():
        for h in p.handles.values():
            h.remove()
    JLensRuntime().reset()
    jlens_mount.reset_for_tests()
    mf.clear()
    await engine.dispose()


@pytest.mark.opens_unpatched_factory
async def test_an_approved_agent_activation_stores_agent_on_postgres(pg, tmp_path, monkeypatch):
    loaded = mf.install()
    row = await mf.import_lens(pg, tmp_path / "jroot", identity=IDENTITY)
    monkeypatch.setattr(jlens_gate, "state", lambda _row: "go")
    pf.mount_host(row.id, row.lens_sha256, {L: torch.zeros(1) for L in (0, 1, 2, 3)})
    W = loaded.model.get_output_embeddings().weight.detach()
    doc = pf.profile(shipped=row.lens_sha256, local="1" * 64, layers=[2],
                     directions=[pf.direction("w40", [40], [2], [pf.mean_row_unit(W, [40])])])
    app = app_with_db(pg, {get_inference_service: lambda: Slot()})
    async with client_for(app) as c:
        imported = await c.post("/api/jlens/profiles/import", json=doc)
        assert imported.status_code == 200, imported.text
        pid = imported.json()["data"]["id"]
        r = await c.post(f"/api/jlens/profiles/{pid}/activate", json={"acknowledge_layer_budget": True},
                         headers=AGENT)
        assert r.status_code == 202, r.text
        approval_id = r.json()["data"]["approval_id"]
        ok = await c.post(f"/api/approvals/{approval_id}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
        approval = (await c.get(f"/api/approvals/{approval_id}")).json()["data"]
    async with pg() as s:
        stored = await s.get(JLensProfile, pid)
    assert stored.is_active is True and stored.activated_by == "agent"
    assert approval["requested_by"] == "agent:miworkbench-mcp"  # the name stays on the approval record
