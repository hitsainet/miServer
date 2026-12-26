"""ENH-016 046 task 4.6: migration 045 (`jlens_lenses`, `jlens_overrides`) on PostgreSQL 16.

- upgrade, downgrade, upgrade;
- the partial unique index `uq_jlens_override_standing` refuses a second STANDING override for one lens and use class
  and admits any number of ENDED ones (the database decides a race between two grants, PD-046-6; M15);
- the CHECKs refuse a blank reason, an unknown use class and an unknown end reason;
- both startup resets (`main.STALE_STATE_RESETS`) are valid SQL here, the JSON literal included;
- the ORM model's columns equal the migration's.

Skips loudly without PostgreSQL (fails under `MISERVER_REQUIRE_PG=1`).
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
import sqlalchemy as sa

from miserver.db.models.jlens_lens import JLensLens, JLensOverride
from tests.schema.test_approvals_migration import _exec
from tests.schema.test_weights_origin_migration import _admin, _alembic, _pg_available, _query
from tests.schema.test_schema_guards import PG_BASE
from tests.support.env_flags import flag


@pytest.fixture(scope="module")
def fresh_db():
    if not asyncio.run(_pg_available()):
        message = f"PostgreSQL is not reachable at {PG_BASE}"
        if flag("REQUIRE_PG") == "1":
            pytest.fail(f"{message} and MISERVER_REQUIRE_PG=1 — this guard did NOT run")
        pytest.skip(f"{message} — a migration round trip needs a real server")
    name = f"jlens_{uuid.uuid4().hex[:8]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield name
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def _override(sha: str, use_class: str = "watch", *, ended: bool = False, reason: str = "operator reason",
              ended_reason: str | None = None) -> str:
    end = "NOW()" if ended else "NULL"
    er = f"'{ended_reason}'" if ended_reason else ("'revoked'" if ended else "NULL")
    return (
        "INSERT INTO jlens_overrides (id, lens_sha256, use_class, approval_id, approved_at, reason, decided_in, "
        f"requested_by, ended_at, ended_reason) VALUES ('jo_{uuid.uuid4().hex[:12]}', '{sha}', '{use_class}', "
        f"'apr_{uuid.uuid4().hex}', NOW(), '{reason}', 'miserver', 'operator', {end}, {er})"
    )


_LENS = ("INSERT INTO jlens_lenses (id, lens_sha256, source, import_status, mounted, stale) VALUES "
         "('{id}', '{sha}', 'local', '{status}', {mounted}, {mounted})")


def test_045_round_trip_index_checks_and_resets(fresh_db):
    _alembic(fresh_db, "upgrade", "045")
    sha = "a" * 64
    asyncio.run(_exec(fresh_db, _override(sha, ended=True)))
    asyncio.run(_exec(fresh_db, _override(sha, ended=True)))
    asyncio.run(_exec(fresh_db, _override(sha)))
    with pytest.raises(Exception, match="uq_jlens_override_standing"):
        asyncio.run(_exec(fresh_db, _override(sha)))
    asyncio.run(_exec(fresh_db, _override(sha, "intervene")))
    with pytest.raises(Exception, match="ck_jlens_overrides_reason"):
        asyncio.run(_exec(fresh_db, _override("b" * 64, reason="   ")))
    with pytest.raises(Exception, match="ck_jlens_overrides_use_class"):
        asyncio.run(_exec(fresh_db, _override("b" * 64, "steer")))
    with pytest.raises(Exception, match="ck_jlens_overrides_ended_reason"):
        asyncio.run(_exec(fresh_db, _override("b" * 64, ended=True, ended_reason="expired")))

    asyncio.run(_exec(fresh_db, _LENS.format(id="jl_000000000001", sha="c" * 64, status="imported", mounted="true")))
    asyncio.run(_exec(fresh_db, _LENS.format(id="jl_000000000002", sha="d" * 64, status="importing", mounted="false")))
    with pytest.raises(Exception, match="jlens_lenses_lens_sha256_key|unique"):
        asyncio.run(_exec(fresh_db, _LENS.format(id="jl_000000000003", sha="c" * 64, status="imported",
                                                 mounted="false")))
    from miserver.main import STALE_STATE_RESETS

    for name in ("reset_mounted_jlens_lenses", "reset_importing_jlens_lenses"):
        (sql,) = [s for n, s, _ in STALE_STATE_RESETS if n == name]
        asyncio.run(_exec(fresh_db, sql))
    assert asyncio.run(_query(fresh_db, "SELECT count(*) FROM jlens_lenses WHERE mounted OR stale")) == [(0,)]
    assert asyncio.run(_query(fresh_db, "SELECT import_status, import_error->>'code' FROM jlens_lenses "
                                        "WHERE id = 'jl_000000000002'")) == [("failed", "interrupted")]

    _alembic(fresh_db, "downgrade", "044")
    tables = asyncio.run(_query(fresh_db, "SELECT table_name FROM information_schema.tables "
                                          "WHERE table_name LIKE 'jlens_%'"))
    assert tables == []
    _alembic(fresh_db, "upgrade", "045")


def test_the_orm_columns_equal_the_migration(fresh_db):
    _alembic(fresh_db, "upgrade", "045")
    for model in (JLensLens, JLensOverride):
        rows = asyncio.run(_query(fresh_db, "SELECT column_name, is_nullable FROM information_schema.columns "
                                            f"WHERE table_name = '{model.__tablename__}'"))
        db = {name: nullable == "YES" for name, nullable in rows}
        orm = {c.name: bool(c.nullable) for c in model.__table__.columns}
        assert db == orm, model.__tablename__


def test_the_standing_index_is_partial_in_the_model_too():
    index = next(i for i in JLensOverride.__table__.indexes if i.name == "uq_jlens_override_standing")
    assert index.unique
    assert str(index.dialect_options["postgresql"]["where"]) == "ended_at IS NULL"
    assert str(index.dialect_options["sqlite"]["where"]) == "ended_at IS NULL"
    assert [c.name for c in index.columns] == ["lens_sha256", "use_class"]
    assert isinstance(JLensLens.__table__.c.size_bytes.type, sa.BigInteger)


def test_two_concurrent_grants_leave_one_standing_row(fresh_db):
    """FTASKS 4.7 / M15: two grants that BOTH pass the pre-check race to the insert on PostgreSQL; the partial unique
    index lets one win, the loser rolls back and answers the winner's row."""
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from miserver.services import jlens_gate
    from tests.unit.services.test_jlens_gate import lens_row

    _alembic(fresh_db, "upgrade", "head")

    async def run() -> tuple[list, list]:
        engine = create_async_engine(f"{PG_BASE}/{fresh_db}")
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        row = lens_row("no_go", lens_id="jl_00000000race")
        async with factory() as session:
            session.add(row)
            await session.commit()
        real = jlens_gate.standing_override
        prechecks = {"n": 0}

        async def blind_once(session, sha, use_class):  # both grants pass the pre-check
            prechecks["n"] += 1
            return None if prechecks["n"] <= 2 else await real(session, sha, use_class)

        jlens_gate.standing_override = blind_once
        try:
            async def grant(approval_id: str):
                async with factory() as session:
                    return await jlens_gate.record_override(session, row, "watch", reason="r",
                                                            approval_id=approval_id, requested_by="operator")

            got = await asyncio.gather(grant("apr_a"), grant("apr_b"))
        finally:
            jlens_gate.standing_override = real
        async with factory() as session:
            standing = (await session.execute(sa.select(JLensOverride).where(
                JLensOverride.ended_at.is_(None)))).scalars().all()
        await engine.dispose()
        return [o.id for o in got], [o.id for o in standing]

    got, standing = asyncio.run(run())
    assert len(standing) == 1 and got == standing * 2
