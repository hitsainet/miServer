"""Recording J-Lens watch results through the REAL app (ENH-016 047 P4: tasks 5.4, 5.5, 5.8, 5.9; FR-047.15,
FR-047.16).

The 038 harness (`tests/support/capture_pre038_goldens.py`): `create_app`, a tiny real Llama, a real SQLite database
with foreign keys on, the socket captured. A watchlist is armed over the fixture lens (mounted after the harness loads
the model) and its row exists, so the events' foreign key holds.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md`, P4): M26 (the probe-only early return), M27 (prune
across watchlists), the watch rows' `add_all`, the watch results in the not-persisted list.
"""

from __future__ import annotations

import jsonschema
import pytest
from sqlalchemy import delete, select

from miserver.api.schemas.probe_result import strict_schema
from miserver.db.models.jlens_watchlist import JLensWatchEvent, JLensWatchlist
from miserver.db.models.probe import ProbeEvent
from miserver.services.jlens_watch_runtime import JLensWatchState
from tests.support import capture_pre038_goldens as cap
from tests.support.jlens_watch_fixtures import (
    GO_EXTRA,
    armed_watchlist,
    insert_watchlist_row,
    mount_fixture_lens,
    unmount_fixture_lens,
)

pytestmark = pytest.mark.asyncio
STRICT = jsonschema.Draft202012Validator(strict_schema())
WID = "jw_0123456789ab"
WID2 = "jw_00000000000b"


async def _watch(h: cap.Harness, *watchlists: tuple[str, tuple[str, ...]]) -> None:
    mount_fixture_lens()
    for wid, windows in watchlists or ((WID, ("all", "prompt")),):
        async with h.factory() as session:
            await insert_watchlist_row(session, wid)
        JLensWatchState().arm(armed_watchlist(h.model, watchlist_id=wid, windows=windows, extra=GO_EXTRA), h.model)


@pytest.fixture(autouse=True)
def _unmount():
    yield
    unmount_fixture_lens()
    JLensWatchState.reset_for_tests()


async def _rows(h: cap.Harness, model, **where) -> list:
    async with h.factory() as session:
        q = select(model)
        for key, value in where.items():
            q = q.where(getattr(model, key) == value)
        return list((await session.execute(q.order_by(model.id))).scalars().all())


async def test_a_watch_only_request_records_its_results():
    """FR-047.15 AC: no probe armed, one watchlist: its events are written (M26)."""
    async with cap.Harness() as h:
        await _watch(h)
        response = h.post_chat(cap.BODY, {})
        assert response.status_code == 200, response.text
        rid = response.json()["id"]
        rows = await _rows(h, JLensWatchEvent, request_id=rid)
        assert [(r.watchlist_id, r.window, r.origin) for r in rows] == [(WID, "all", "live"), (WID, "prompt", "live")]
        body = {e["result_id"]: e for e in response.json()["millm_probe_verdicts"]}
        for row in rows:
            stored = {**row.result, "source_event_id": row.id}
            STRICT.validate(stored)
            assert row.result["persistence"] == "persisted"
            # every column a projection of the stored object, and the object the client received
            finalized = {k: v for k, v in row.result.items() if k != "persistence"}
            assert finalized == body[row.result_id]
            assert (row.outcome, row.reason, row.fires, row.n_fired) == (
                row.result["outcome"], row.result["reason"], row.result["fires"], row.result["n_fired"])
            assert row.max_score == max(c["score"] for c in row.result["concepts"])
        assert await _rows(h, ProbeEvent) == [], "a watch-only request writes no probe event"


async def test_a_probe_and_a_watchlist_write_in_one_commit(monkeypatch):
    """FR-047.15 AC: one request, one probe and one watchlist: both kinds are pending in the SAME session when the
    probe events' commit runs, so one commit makes both durable."""
    from miserver.db.repositories.probe_repository import ProbeEventRepository

    seen: list[tuple[int, int]] = []
    real = ProbeEventRepository.create_many

    async def spy(self, events):
        pending = list(self.session.new)
        seen.append((sum(isinstance(o, JLensWatchEvent) for o in pending), len(events)))
        return await real(self, events)

    monkeypatch.setattr(ProbeEventRepository, "create_many", spy)
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        await _watch(h)
        response = h.post_chat(cap.BODY, {})
        assert response.status_code == 200
        rid = response.json()["id"]
        probes = await _rows(h, ProbeEvent, request_id=rid)
        watch = await _rows(h, JLensWatchEvent, request_id=rid)
        assert probes and len(watch) == 2
        assert seen == [(2, len(probes))], "the watch rows were not in the probe events' commit"


async def test_a_failed_watch_insert_leaves_every_result_not_persisted_and_the_request_200():
    """FR-047.15 AC: a forced failure of the watch insert (its watchlist row gone, so the foreign key refuses) leaves
    the probe AND watch results `not_persisted`, writes neither, and the request succeeds."""
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        await _watch(h)
        async with h.factory() as session:
            await session.execute(delete(JLensWatchlist).where(JLensWatchlist.id == WID))
            await session.commit()
        response = h.post_chat(cap.BODY, {})
        assert response.status_code == 200, response.text
        rid = response.json()["id"]
        assert await _rows(h, ProbeEvent, request_id=rid) == []
        assert await _rows(h, JLensWatchEvent, request_id=rid) == []
        import miserver.services.probe_event_service as pes

        lost = pes.shared_state().last_not_persisted
        kinds = sorted((getattr(r, "kind", "probe"), r.persistence) for r in lost)
        assert ("jlens", "not_persisted") in kinds and ("probe", "not_persisted") in kinds
        assert {r.persistence for r in lost} == {"not_persisted"}
        assert not h.socket, "a failed write never reaches the socket"


async def test_retention_is_per_watchlist(monkeypatch):
    """FR-047.16 AC: with the cap at 3, a fourth event prunes the oldest of THAT watchlist only (M27): two watchlists
    recording on every request each keep their own newest three, and a third that recorded once keeps its one."""
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "PROBE_MAX_EVENTS_PER_PROBE", 3)
    async with cap.Harness() as h:
        await _watch(h, (WID, ("all",)), (WID2, ("all",)), ("jw_00000000000c", ("all",)))
        rids = [h.post_chat(cap.BODY, {}).json()["id"]]
        JLensWatchState().disarm("jw_00000000000c")
        rids += [h.post_chat(cap.BODY, {}).json()["id"] for _ in range(3)]
        for wid in (WID, WID2):
            kept = [r.request_id for r in await _rows(h, JLensWatchEvent, watchlist_id=wid)]
            assert kept == rids[1:], f"{wid}: its newest three, the oldest pruned"
        third = [r.request_id for r in await _rows(h, JLensWatchEvent, watchlist_id="jw_00000000000c")]
        assert third == rids[:1], "another watchlist's only event survived"


async def test_batch_rows_do_not_evict_live_rows(monkeypatch):
    """FR-047.16 AC (IC-047-8): batch rows have their own cap; a batch never evicts the live history."""
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "PROBE_MAX_EVENTS_PER_PROBE", 2)
    monkeypatch.setattr(settings, "PROBE_MAX_BATCH_EVENTS_PER_PROBE", 1)
    async with cap.Harness() as h:
        await _watch(h, (WID, ("all",)))
        live = [h.post_chat(cap.BODY, {}).json()["id"] for _ in range(2)]
        await h.batch_line(cap.BODY)
        rows = await _rows(h, JLensWatchEvent, watchlist_id=WID)
        assert sorted(r.request_id for r in rows if r.origin == "live") == sorted(live)
        batch = [r for r in rows if r.origin == "batch"]
        assert len(batch) == 1 and batch[0].batch_id is not None
        assert not any(m.get("results") and any(e.get("origin") == "batch" for e in m["results"])
                       for m in h.socket_messages), "batch rows are not emitted"


async def test_a_rerun_batch_line_records_its_watch_results_once_and_reexports_nothing():
    """IC-047-8, as probe events (I-38.4): a batch line run again after a crash skips the watch results already
    recorded for (watchlist, batch, line, window); the second run is neither a failed write nor a second export."""
    import miserver.services.probe_event_service as pes

    async with cap.Harness() as h:
        await _watch(h, (WID, ("all", "prompt")))
        await h.batch_line(cap.BODY)
        first = [(r.window, r.result_id) for r in await _rows(h, JLensWatchEvent, watchlist_id=WID)]
        assert len(first) == 2
        pes.shared_state().last_not_persisted = []
        await h.batch_line(cap.BODY)
        assert [(r.window, r.result_id) for r in await _rows(h, JLensWatchEvent, watchlist_id=WID)] == first
        assert pes.shared_state().last_not_persisted == [], "the re-run hit the unique index: a failed write"
