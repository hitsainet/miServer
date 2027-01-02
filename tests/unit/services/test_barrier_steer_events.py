"""056 TD-056-2 (FTDD §4): every barrier steering event is a durable row in `barrier_steer_events`.

Each record site is driven through the service it belongs to (arm, re-arm, disarm, setting off, base replaced,
breaker, restore refused) and read back from the database, not from the in-memory `EVENTS` cache: the cache is
cleared first, as a restart clears it. One test reads the SQLite file from a separate Python process.
Negative controls (the 056 controls record): each `_persist_event` / `_store_events` call removed → its test red.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from miserver.core.config import settings
from miserver.services import barrier_steer_arming as arming
from miserver.services import resident_identity
from tests.unit.barrier_steer_fixtures import make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID, PID2 = "pr_barrier0001", "pr_barrier0002"


async def _durable(rig) -> list[dict]:  # noqa: ANN001, F811
    """The record as a fresh process sees it: the cache cleared, a new session."""
    arming.EVENTS.clear()
    async with rig.db() as session:
        return list(reversed(await arming.list_events(session, 200)))  # oldest first


def _brief(events: list[dict]) -> list[tuple]:
    return [(e["action"], tuple(e["probe_ids"]), e["layer"], e["reason"], e["alpha"]) for e in events]


@pytest.mark.asyncio
async def test_arm_rearm_and_disarm_are_each_one_row_with_their_facts(rig):  # noqa: F811
    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
        await arming.arm(session, PID, 0.2, by="operator")
        await arming.arm(session, PID, 0.2, by="operator")  # same α: no event
        await arming.disarm(session, PID, "operator")
        await arming.disarm(session, PID, "operator")  # unarmed: no event
    events = await _durable(rig)
    assert _brief(events) == [("armed", (PID,), 2, None, 0.1), ("armed", (PID,), 2, None, 0.2),
                              ("disarmed", (PID,), 2, "operator", None)]
    assert events[0]["details"] == {"by": "operator"}
    assert events[1]["details"] == {"by": "operator", "old_alpha": 0.1}


@pytest.mark.asyncio
async def test_setting_off_records_a_disarm_per_barrier(rig):  # noqa: F811
    from miserver.services import runtime_settings as rs

    await make_probe(rig.db, PID, layer=1)
    await make_probe(rig.db, PID2, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
        await arming.arm(session, PID2, 0.1, by="operator")
        await rs.save_changes(session, {"BARRIER_STEERING_ENABLED": False})
    disarms = [e for e in await _durable(rig) if e["action"] == "disarmed"]
    assert sorted((e["probe_ids"][0], e["reason"]) for e in disarms) == [
        (PID, "feature_disabled"), (PID2, "feature_disabled")]


@pytest.mark.asyncio
async def test_a_base_replacement_is_recorded_with_its_cause(rig):  # noqa: F811
    await make_probe(rig.db, PID, layer=1)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    resident_identity.fire_base_replaced("checkpoint_load")
    await arming.settle()
    [event] = [e for e in await _durable(rig) if e["action"] == "disarmed"]
    assert (event["probe_ids"], event["layer"], event["reason"], event["details"]) == (
        [PID], 1, "base_replaced", {"replacement": "checkpoint_load"})


@pytest.mark.asyncio
async def test_a_breaker_trip_is_recorded_naming_every_barrier_at_its_layer(rig):  # noqa: F811
    await make_probe(rig.db, PID, layer=1)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    arming.on_breaker(1, (PID, PID2))
    await arming.settle()
    [trip] = [e for e in await _durable(rig) if e["action"] == "breaker_tripped"]
    assert (trip["probe_ids"], trip["layer"], trip["details"]) == (
        [PID, PID2], 1, {"disarms": bool(settings.BARRIER_STEER_BREAKER_DISARMS)})


@pytest.mark.asyncio
async def test_a_refused_restore_is_recorded(rig):  # noqa: F811
    from sqlalchemy import text

    from miserver.main import STALE_STATE_RESETS

    await make_probe(rig.db, PID, layer=1)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    arming._ARMED.clear()
    rig.runtime.compositions.clear()
    sql = next(e[1] for e in STALE_STATE_RESETS if e[0] == "reset_barrier_steer_standing")
    async with rig.db() as session:
        await session.execute(text(sql))
        await session.commit()

    async def _fails(*args):  # noqa: ANN002, ANN202, ARG001
        return False

    await arming.restore_standing(1, parity=_fails)
    [refused] = [e for e in await _durable(rig) if e["action"] == "restore_refused"]
    assert (refused["probe_ids"], refused["reason"]) == ([PID], "restore_parity_failed")


@pytest.mark.asyncio
async def test_the_status_answer_reads_the_durable_record(rig):  # noqa: F811
    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    arming.EVENTS.clear()
    async with rig.db() as session:
        answer = await arming.status(session)
    assert [(e["action"], e["probe_ids"]) for e in answer["recent_events"]] == [("armed", [PID])]


@pytest.mark.asyncio
async def test_the_retention_pass_keeps_the_newest_events(rig):  # noqa: F811
    for n in range(5):
        await arming._store_events(arming._event(f"pr_{n}", n, "breaker_tripped"))
    async with rig.db() as session:
        assert await arming.prune_barrier_steer_events(session, keep=2) == 3
        await session.commit()
    assert [e["probe_ids"] for e in await _durable(rig)] == [["pr_3"], ["pr_4"]]


@pytest.mark.asyncio
async def test_the_probe_retention_pass_trims_the_event_record(rig, monkeypatch):  # noqa: F811
    """The wiring (056 review r2, D-E8 survived): `run_retention_pass` calls the trim once with its session and counts
    the rows it removed. The test above calls the trim itself; the pass's own expected dict reads 0 either way."""
    from miserver.services import probe_sessions

    for n in range(4):
        await arming._store_events(arming._event(f"pr_{n}", n, "breaker_tripped"))
    real, calls = arming.prune_barrier_steer_events, []

    async def keep_one(db):  # noqa: ANN001
        calls.append(db)
        return await real(db, keep=1)

    monkeypatch.setattr(arming, "prune_barrier_steer_events", keep_one)
    async with rig.db() as session:
        removed = await probe_sessions.run_retention_pass(session)
        assert calls == [session]
    assert removed["barrier_events"] == 3
    assert [e["probe_ids"] for e in await _durable(rig)] == [["pr_3"]]


@pytest.mark.asyncio
async def test_the_event_list_answers_at_most_200_newest_first(rig):  # noqa: F811
    """056 review r2 (D-E-cap survived): the service caps the list, whatever limit it is handed."""
    await arming._store_events(*[arming._event(f"pr_{n}", 0, "breaker_tripped") for n in range(201)])
    async with rig.db() as session:
        listed = await arming.list_events(session, 10_000)
        assert len(listed) == 200
        assert listed[0]["probe_ids"] == ["pr_200"] and listed[-1]["probe_ids"] == ["pr_1"]
        assert len(await arming.list_events(session, 0)) == 1


@pytest.mark.asyncio
async def test_an_event_survives_into_a_separate_process(app_db, tmp_path):
    item = arming._event(PID, 3, "breaker_tripped", disarms=False)
    await arming._store_events(item)
    arming.EVENTS.clear()
    code = ("import json, sqlite3, sys; c = sqlite3.connect(sys.argv[1]); "
            "print(json.dumps(c.execute('SELECT action, probe_ids, layer FROM barrier_steer_events').fetchall()))")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "app.db")], capture_output=True, text=True,
                         check=True).stdout
    assert json.loads(out) == [["breaker_tripped", json.dumps([PID]), 3]]
