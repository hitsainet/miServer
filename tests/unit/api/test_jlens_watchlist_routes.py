"""ENH-016 047 tasks 1.4 and 1.5 (FR-047.2): `POST /api/jlens/watchlists/import` on the LIVE app, the stored row,
and the watchlists in `GET /api/jlens/status` (the names miForge reads: `watchlist_id`, `name`, `armed`, `lens_id`).

Wiring: these tests call the live app (`app_with_db`), so removing the route or the router registration turns them
red; control W-import in 0xcc/reviews/047_controls_2026-12-10.md.
"""

from __future__ import annotations

from sqlalchemy import select

from miserver.db.models.jlens_watchlist import JLensWatchlist
from miserver.services.jlens_watch_registry import canonical_sha256
from tests.support.jlens_watch_fixtures import complete_entry, reference_document
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.services.test_jlens_gate import lens_row

URL = "/api/jlens/watchlists/import"


async def _rows(app_db):
    async with app_db() as session:
        return (await session.execute(select(JLensWatchlist).order_by(JLensWatchlist.created_at))).scalars().all()


async def test_the_complete_fixture_imports_and_reads_back_equal(app_db):
    body = complete_entry()
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=body)
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["watchlist_id"].startswith("jw_") and len(data["watchlist_id"]) == 15
    scoring = body["scoring"]
    assert data["name"] == body["document"]["name"]
    assert (data["definition_id"], data["window_aggregation"]) == (scoring["definition_id"], "mean")
    assert data["lens_sha256"] == scoring["lens"]["shipped_lens_sha256"]
    assert data["lens_local_sha256"] == scoring["lens"]["lens_sha256"]
    assert data["lens_id"] is None  # imported before its lens
    assert (data["layers"], data["n_concepts"], data["n_controls"]) == ([0, 1], 3, 2)
    assert (data["calibration_scope"], data["judge_warnings"], data["armed"]) == ("all", ["judge_same_family"], False)
    assert data["entry_sha256"] == canonical_sha256(body)
    (row,) = await _rows(app_db)
    assert row.entry == body and row.entry_sha256 == canonical_sha256(body)
    assert row.id == data["watchlist_id"] and row.armed is False


async def test_the_reference_document_is_refused_naming_the_block(app_db):
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=reference_document())
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "WATCHLIST_UNSCORABLE"
    assert {"control_set.token_ids", "definition_id", "window_aggregation"} <= set(error["details"]["missing"])
    assert await _rows(app_db) == []


async def test_an_unknown_definition_is_422_naming_it(app_db):
    body = complete_entry()
    body["scoring"]["definition_id"] = "jlens.other/1"
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=body)
    assert r.status_code == 422 and r.json()["error"]["code"] == "WATCHLIST_DEFINITION_UNKNOWN", r.text
    assert r.json()["error"]["details"]["definition_id"] == "jlens.other/1"


async def test_median_is_unsupported_and_a_mismatch_is_named(app_db):
    async with client_for(app_with_db(app_db)) as c:
        body = complete_entry()
        body["scoring"]["window_aggregation"] = "median"
        r = await c.post(URL, json=body)
        assert r.status_code == 422 and r.json()["error"]["details"]["unsupported"] == ["window_aggregation"]
        body = complete_entry()
        body["scoring"]["window_aggregation"] = "max"
        r = await c.post(URL, json=body)
        assert r.status_code == 422
        assert r.json()["error"]["details"]["mismatch"] == ["window_aggregation", "calibration.window_aggregation"]
    assert await _rows(app_db) == []


async def test_an_absent_aggregation_stores_mean(app_db):
    body = complete_entry()
    del body["scoring"]["window_aggregation"]
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=body)
    assert r.status_code == 200, r.text
    (row,) = await _rows(app_db)
    assert row.window_aggregation == "mean"


async def test_a_name_conflict_fails_or_renames_and_the_same_entry_is_409(app_db):
    first = complete_entry()
    second = complete_entry()
    second["scoring"]["concepts"][0]["threshold"] = 0.75  # a different entry under the same name
    async with client_for(app_with_db(app_db)) as c:
        assert (await c.post(URL, json=first)).status_code == 200
        r = await c.post(URL, params={"on_conflict": "fail"}, json=second)
        assert r.status_code == 409, r.text
        assert r.json()["error"]["code"] == "WATCHLIST_CONFLICT"
        assert r.json()["error"]["details"]["reason"] == "name"
        r = await c.post(URL, params={"on_conflict": "rename"}, json=second)
        assert r.status_code == 200 and r.json()["data"]["name"] == first["document"]["name"] + " (2)", r.text
        for mode in ("rename", "fail"):
            r = await c.post(URL, params={"on_conflict": mode}, json=complete_entry())
            assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "same_entry", r.text
        bad = await c.post(URL, params={"on_conflict": "replace"}, json=complete_entry())
        assert bad.status_code == 422
    assert len(await _rows(app_db)) == 2


async def test_the_body_is_capped(app_db, monkeypatch):
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "PROBE_MAX_IMPORT_BYTES", 512)
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=complete_entry())
    assert r.status_code == 422 and r.json()["error"]["details"]["code"] == "PAYLOAD_TOO_LARGE", r.text


async def test_layers_the_imported_lens_has_not_fitted_are_refused(app_db):
    body = complete_entry()
    lens = lens_row("go")
    lens.lens_sha256 = body["scoring"]["lens"]["shipped_lens_sha256"]
    lens.fitted_layers = [1]
    async with app_db() as session:
        session.add(lens)
        await session.commit()
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post(URL, json=body)
    assert r.status_code == 422, r.text
    details = r.json()["error"]["details"]
    assert (details["layers"], details["fitted"], details["lens_id"]) == ([0], [1], lens.id)


async def test_status_lists_watchlists_with_the_names_miforge_reads(app_db):
    body = complete_entry()
    lens = lens_row("go")
    lens.lens_sha256 = body["scoring"]["lens"]["shipped_lens_sha256"]
    lens.fitted_layers = [0, 1]
    other = complete_entry()
    other["document"]["name"] = "second"
    other["scoring"]["lens"]["shipped_lens_sha256"] = "c" * 64
    async with app_db() as session:
        session.add(lens)
        await session.commit()
    async with client_for(app_with_db(app_db)) as c:
        a = (await c.post(URL, json=body)).json()["data"]
        b = (await c.post(URL, json=other)).json()["data"]
        assert a["lens_id"] == lens.id and b["lens_id"] is None
        r = await c.get("/api/jlens/status")
    assert r.status_code == 200, r.text
    # Ordered by (created_at, id): on SQLite both imports can share one CURRENT_TIMESTAMP second, so the
    # random id decides; compare in import order by name (review R047-1, the test failed about 1 run in 3).
    watchlists = sorted(r.json()["data"]["watchlists"], key=lambda w: w["name"] != body["document"]["name"])
    # `b`'s lens is not imported: it is listed with `lens_id: null` (046 R1-9, nullable in revision 7).
    assert watchlists == [
        {"watchlist_id": a["watchlist_id"], "name": body["document"]["name"], "armed": False, "lens_id": lens.id,
         "stale": False, "stale_reason": None},
        {"watchlist_id": b["watchlist_id"], "name": "second", "armed": False, "lens_id": None,
         "stale": False, "stale_reason": None},
    ]
