"""FPRD 056 §5: `barrier_steer_arms.counters` holds lifetime totals, updated when a request finishes. Until 2026-12-30
the column was read by the status answer and the disarm approval and written by nothing."""

from __future__ import annotations

import pytest

from miserver.services import barrier_steer_arming as arming
from miserver.services import inference_service
from miserver.services.barrier_steer_ledger import BarrierMember, BarrierRequestSnapshot
from tests.unit.barrier_steer_fixtures import arm_rows, make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID = "pr_barrier0001"


def _ran(evaluated=10, violated=3, steered=2, failed=False) -> BarrierRequestSnapshot:
    return BarrierRequestSnapshot(members=(BarrierMember(
        probe_ids=(PID,), layer=2, alpha=0.1, merge_rule="lse", evaluated=evaluated, violated=violated,
        steered=steered, failed=failed, failure="not_last" if failed else None),))


async def _status_counters(rig) -> dict:  # noqa: F811
    async with rig.db() as session:
        answer = await arming.status(session)
    return answer["layers"][0]["barriers"][0]["counters"]


@pytest.mark.asyncio
async def test_finished_requests_add_up_in_the_row_the_status_and_the_disarm_approval(rig):  # noqa: F811
    from miserver.services import approval_facts

    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    assert await _status_counters(rig) == dict.fromkeys(arming.COUNTER_KEYS, 0)
    inference_service._barrier_after_request(_ran())
    inference_service._barrier_after_request(_ran(evaluated=5, violated=1, steered=1))
    want = {"requests": 2, "evaluated": 15, "violated": 4, "steered": 3, "failures": 0}
    assert await _status_counters(rig) == want  # before the save too
    await arming.settle()
    inference_service._barrier_after_request(_ran(evaluated=0, violated=0, steered=0, failed=True))
    inference_service._barrier_after_request(None)  # out of scope: nothing ran
    inference_service._barrier_after_request(_ran(evaluated=0, violated=0, steered=0))  # in scope, never evaluated
    await arming.settle()
    want |= {"requests": 3, "failures": 1}
    assert arming._UNSAVED == {}
    [row] = await arm_rows(rig.db)
    assert row.counters == want == await _status_counters(rig)
    async with rig.db() as session:
        assert (await approval_facts.barrier_steer_disarm({"probe_id": PID}, session))["counters"] == want


@pytest.mark.asyncio
async def test_a_failed_save_keeps_the_counts_for_the_next_one(rig, monkeypatch):  # noqa: F811
    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    real = arming._row

    async def broken(session, probe_id):
        raise RuntimeError("database away")

    monkeypatch.setattr(arming, "_row", broken)
    inference_service._barrier_after_request(_ran())
    await arming.settle()
    monkeypatch.setattr(arming, "_row", real)
    inference_service._barrier_after_request(_ran())
    await arming.settle()
    [row] = await arm_rows(rig.db)
    assert row.counters["requests"] == 2 and row.counters["evaluated"] == 20


@pytest.mark.asyncio
async def test_the_totals_read_the_same_at_every_moment_of_a_save(rig, monkeypatch):  # noqa: F811
    """A row read on either side of a save's commit, with the save's own step done or not (2027-01-01: CI read exactly
    double, from a row read after the commit while the saved counts were still held as unsaved)."""
    from sqlalchemy.ext.asyncio import AsyncSession

    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    real, rows, seen = AsyncSession.commit, [], []

    async def read():
        async with rig.db() as session:
            rows.append(await arming._row(session, PID))

    async def commit(self):
        await read()
        await real(self)
        await read()
        seen.extend(arming.counters_of(PID, row)["requests"] for row in rows)

    for so_far in (1, 2):  # the first save of the process, and a later one
        rows.clear(), seen.clear()
        with monkeypatch.context() as m:
            m.setattr(AsyncSession, "commit", commit)
            inference_service._barrier_after_request(_ran())
            await arming.settle()
        stored = [row.counters["requests"] if row.counters else 0 for row in rows]
        assert stored == [so_far - 1, so_far], "the rows do not straddle the commit: this test proves nothing"
        seen += [arming.counters_of(PID, row)["requests"] for row in rows]
        assert seen == [so_far] * 4


@pytest.mark.asyncio
async def test_a_new_row_for_the_same_probe_starts_from_its_own_totals(rig):  # noqa: F811
    await make_probe(rig.db, PID, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    inference_service._barrier_after_request(_ran())
    await arming.settle()
    [row] = await arm_rows(rig.db)
    row.id, row.counters = row.id + 1, None
    assert arming.counters_of(PID, row) == dict.fromkeys(arming.COUNTER_KEYS, 0)
