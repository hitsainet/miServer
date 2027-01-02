"""`GET /api/jlens/watchlists` and `GET /api/jlens/watchlists/{watchlist_id}` on the LIVE app (ENH-016 047 tasks 8.7,
8.8; FPRD §7, FTDD §5): the admin UI's (P7) and MCP's reads of the stored watchlists.

The world is P3's (`test_jlens_watch_arming.world`): a watchlist imported and armed through the real path, its results
recorded as rows. The app is `app_with_db` over the same database, so removing a route (or the router registration)
turns these red (controls W-list, W-detail in `0xcc/reviews/047_controls_2026-12-10.md` §P6); every answer passes the
app's live answers-contract check.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from miserver.db.models.jlens_watchlist import JLensWatchEvent
from miserver.services.jlens_watch_runtime import JLensWatchState
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.services.test_jlens_watch_arming import LENS_ID, SHIPPED, world  # noqa: F401 - world is a fixture


@pytest.fixture(autouse=True)
def _clean():
    yield
    JLensWatchState.reset_for_tests()


async def _event(world, wid: str, i: int, fires: bool) -> None:
    when = datetime(2026, 12, 10, 9, 0, tzinfo=UTC) + timedelta(minutes=i)
    async with world.db() as session:
        session.add(JLensWatchEvent(watchlist_id=wid, result={"kind": "jlens"}, result_id=f"r-{wid}-{i}",
                                    event_time=when, origin="live", window="all", outcome="completed",
                                    fires=fires, n_fired=int(fires)))
        await session.commit()


async def _two(world):
    """`a` armed (GO lens) with three results, one fired; `b` imported only."""
    await world.add_lens("go")
    a = await world.add_watchlist(name="a")
    b = await world.add_watchlist(name="b", layers=(2,))
    await world.arm(a.id)
    for i, fires in enumerate((False, True, False)):
        await _event(world, a.id, i, fires)
    return a.id, b.id


async def test_the_list_carries_each_watchlist_with_its_state_and_counts(world):
    a, b = await _two(world)
    async with client_for(app_with_db(world.db)) as c:
        r = await c.get("/api/jlens/watchlists")
    assert r.status_code == 200, r.text
    items = {x["watchlist_id"]: x for x in r.json()["data"]}
    assert set(items) == {a, b}
    assert (items[a]["armed"], items[a]["lens_id"], items[a]["stale"]) == (True, LENS_ID, False)
    assert (items[a]["results_total"], items[a]["results_fired"]) == (3, 1)
    assert items[a]["last_result_at"].startswith("2026-12-10T09:02")
    assert (items[b]["armed"], items[b]["results_total"], items[b]["last_result_at"]) == (False, 0, None)
    assert all("entry" not in x for x in items.values()), "token text only on the detail"


async def test_the_list_filters_and_pages(world):
    a, b = await _two(world)
    async with client_for(app_with_db(world.db)) as c:
        armed = (await c.get("/api/jlens/watchlists", params={"armed": "true"})).json()["data"]
        idle = (await c.get("/api/jlens/watchlists", params={"armed": "false"})).json()["data"]
        on_lens = (await c.get("/api/jlens/watchlists", params={"lens_sha256": SHIPPED})).json()["data"]
        other = (await c.get("/api/jlens/watchlists", params={"lens_sha256": "0" * 64})).json()["data"]
        first = (await c.get("/api/jlens/watchlists", params={"limit": 1})).json()
        second = (await c.get("/api/jlens/watchlists",
                              params={"limit": 1, "cursor": first["meta"]["next"]})).json()
    assert [x["watchlist_id"] for x in armed] == [a] and [x["watchlist_id"] for x in idle] == [b]
    assert {x["watchlist_id"] for x in on_lens} == {a, b} and other == []
    assert {first["data"][0]["watchlist_id"], second["data"][0]["watchlist_id"]} == {a, b}
    assert second["meta"]["next"] is None


async def test_the_detail_is_the_stored_row_with_gate_stale_cost_and_parity(world):
    a, _b = await _two(world)
    row = await world.row(a)
    async with client_for(app_with_db(world.db)) as c:
        r = await c.get(f"/api/jlens/watchlists/{a}")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["entry"] == row.entry and d["entry_sha256"] == row.entry_sha256
    assert (d["armed"], d["armed_windows"], d["lens_gate"], d["ungated_override"]) == (
        True, row.armed_windows, "go", False)
    assert d["identity_check"] == JLensWatchState().get(a).extra["identity_check"]
    assert d["last_cost"] == row.last_cost and d["parity"] == row.parity and d["parity"]["passed"] is True
    assert (d["stale"], d["stale_reason"], d["results_total"], d["results_fired"]) == (False, None, 3, 1)


async def test_an_unknown_watchlist_is_404(world):
    async with client_for(app_with_db(world.db)) as c:
        r = await c.get("/api/jlens/watchlists/jw_000000000000")
    assert r.status_code == 404 and r.json()["error"]["code"] == "WATCHLIST_NOT_FOUND", r.text
