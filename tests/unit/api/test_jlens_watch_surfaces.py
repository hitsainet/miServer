"""Every surface of a J-Lens watch result (ENH-016 047 P4: tasks 6.1 to 6.6; FR-047.17 to FR-047.20).

Through the REAL app (the 038 harness, `tests/support/capture_pre038_goldens.py`): a tiny real Llama, SQLite with
foreign keys, the socket captured. For one request the stored row, the socket message, the events list, the event
detail, the body field, the terminal chunk and the telemetry record carry the SAME object per (watchlist, window),
and each validates against the strict schema.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md`, P4): M28 (text in the watch summary), M29 (`fired_only`
ignored), M30 (`jlens` dropped from the contract-only kinds), the header exclusion, the stream chunk guard, the
socket's request id.
"""

from __future__ import annotations

import json

import jsonschema
import pytest

from miserver.api.schemas.probe_result import strict_schema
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
#: A watchlist name standing in for concept-token text: it must reach no surface.
TOKEN_SENTINEL = "SENTINEL-CONCEPT-TOKEN"
PROMPT_SENTINEL = "w1 w2 w3"


@pytest.fixture(autouse=True)
def _unmount():
    yield
    unmount_fixture_lens()
    JLensWatchState.reset_for_tests()


async def _watch(h, wid=WID, windows=("all", "prompt"), thresholds=(0.0, 0.5, -0.5), seed=7):
    from miserver.services import jlens_mount

    if jlens_mount.get("jl_fixture") is None:
        mount_fixture_lens()
    async with h.factory() as session:
        await insert_watchlist_row(session, wid, name=TOKEN_SENTINEL)
    armed = armed_watchlist(h.model, watchlist_id=wid, windows=windows, thresholds=thresholds, seed=seed,
                            extra={**GO_EXTRA, "judge_warnings": ["judge_is_subject"]})
    object.__setattr__(armed, "name", TOKEN_SENTINEL)
    JLensWatchState().arm(armed, h.model)


def _jlens(entries):
    return [e for e in entries if e.get("kind") == "jlens"]


def _contract(item: dict) -> dict:
    """The stored object's keys only (drops the socket/list `kind`-dup, `id`, `created_at` and the list's 049 version fields)."""
    return {k: v for k, v in item.items() if k not in ("id", "created_at", "persistence", "source_event_id",
                                                      "serving_math_version", "computed_before")}


# ── 6.3: the socket (FR-047.17) ─────────────────────────────────────────────────────────────────────────────────────


async def test_a_watch_only_request_emits_one_message_with_its_request_id_and_no_text():
    async with cap.Harness() as h:
        await _watch(h)
        response = h.post_chat(cap.BODY, {})
        assert response.status_code == 200
        rid = response.json()["id"]
        assert len(h.socket_messages) == 1, "one probe:results message per request"
        message = h.socket_messages[0]
        assert message["request_id"] == rid
        assert [(e["kind"], e["watchlist_id"], e["window"]) for e in message["results"]] == [
            ("jlens", WID, "all"), ("jlens", WID, "prompt")]
        for entry in message["results"]:
            STRICT.validate({k: v for k, v in entry.items() if k not in ("id", "created_at")})
            assert entry["source_event_id"] == entry["id"] and entry["persistence"] == "persisted"
        blob = json.dumps(h.socket_messages)
        assert PROMPT_SENTINEL not in blob and TOKEN_SENTINEL not in blob


# ── 6.4: the events API (FR-047.18) ─────────────────────────────────────────────────────────────────────────────────


async def test_each_filter_narrows_and_the_detail_equals_the_stored_object():
    async with cap.Harness() as h:
        # Watchlist 1 never fires (thresholds out of reach); watchlist 2 always does.
        await _watch(h, WID, windows=("all",), thresholds=(1e9, 1e9, 1e9))
        await _watch(h, WID2, windows=("all",), thresholds=(-1e9, -1e9, -1e9), seed=3)
        rids = [h.post_chat(cap.BODY, {}).json()["id"] for _ in range(3)]
        everything = h.client.get("/api/jlens/watch-events").json()
        assert len(everything["data"]) == 6 and everything["meta"]["next"] is None
        assert [e["id"] for e in everything["data"]] == sorted((e["id"] for e in everything["data"]), reverse=True)

        mine = h.client.get("/api/jlens/watch-events", params={"watchlist_id": WID}).json()["data"]
        assert {e["watchlist_id"] for e in mine} == {WID} and len(mine) == 3
        fired = h.client.get("/api/jlens/watch-events", params={"fired_only": "true"}).json()["data"]
        assert {e["watchlist_id"] for e in fired} == {WID2} and all(e["fires"] for e in fired) and len(fired) == 3

        first = h.client.get("/api/jlens/watch-events", params={"limit": 4}).json()
        second = h.client.get("/api/jlens/watch-events", params={"limit": 4, "cursor": first["meta"]["next"]}).json()
        assert len(first["data"]) == 4 and len(second["data"]) == 2 and second["meta"]["next"] is None
        assert {e["id"] for e in first["data"]} | {e["id"] for e in second["data"]} == {e["id"] for e in everything["data"]}

        stamp = everything["data"][2]["event_time"]
        since = h.client.get("/api/jlens/watch-events", params={"since": stamp}).json()["data"]
        until = h.client.get("/api/jlens/watch-events", params={"until": stamp}).json()["data"]
        assert since and until and len(since) + len(until) >= 6
        assert all(e["event_time"] >= stamp for e in since) and all(e["event_time"] <= stamp for e in until)

        from miserver.db.models.jlens_watchlist import JLensWatchEvent
        from sqlalchemy import select

        async with h.factory() as session:
            rows = {r.id: r for r in (await session.execute(select(JLensWatchEvent))).scalars().all()}
        for entry in everything["data"]:
            detail = h.client.get(f"/api/jlens/watch-events/{entry['id']}").json()["data"]
            assert detail == entry
            assert _contract(detail) == _contract(rows[entry["id"]].result)
            assert detail["serving_math_version"] == "049.2" and detail["computed_before"] is None  # F2
            STRICT.validate({k: v for k, v in detail.items()
                             if k not in ("id", "created_at", "serving_math_version", "computed_before")})
        assert h.client.get("/api/jlens/watch-events/999999").status_code == 404
        assert rids


async def test_a_clear_needs_a_scope():
    async with cap.Harness() as h:
        await _watch(h, WID, windows=("all",))
        await _watch(h, WID2, windows=("all",), seed=3)
        h.post_chat(cap.BODY, {})
        refused = h.client.delete("/api/jlens/watch-events")
        assert refused.status_code == 422
        assert len(h.client.get("/api/jlens/watch-events").json()["data"]) == 2, "a refused clear removed nothing"
        one = h.client.delete("/api/jlens/watch-events", params={"watchlist_id": WID}).json()["data"]
        assert one == {"removed": 1, "watchlist_id": WID}
        left = h.client.get("/api/jlens/watch-events").json()["data"]
        assert [e["watchlist_id"] for e in left] == [WID2]
        assert h.client.delete("/api/jlens/watch-events", params={"all": "true"}).json()["data"]["removed"] == 1


# ── 6.5 / 6.6: the response surfaces and their agreement (FR-047.19, FR-047.20) ─────────────────────────────────────


async def test_the_header_is_unchanged_and_body_and_chunk_carry_one_entry_per_window(monkeypatch):
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        plain = h.post_chat(cap.BODY, {})
        plain_header = plain.headers.get("X-miLLM-Probe-Verdicts")
        assert plain_header
        await _watch(h)
        watched = h.post_chat(cap.BODY, {})
        assert watched.headers.get("X-miLLM-Probe-Verdicts") == plain_header, "PD-047-T7: header unchanged"
        body = watched.json()["millm_probe_verdicts"]
        jl = _jlens(body)
        assert [(e["watchlist_id"], e["window"]) for e in jl] == [(WID, "all"), (WID, "prompt")]
        for e in jl:
            STRICT.validate(e)
            assert "not_scored_reason" not in e and "name" not in e, "contract object only (M30)"
        assert len(body) == len(plain.json()["millm_probe_verdicts"]) + 2

        chunk = cap._stream_chunk(h.stream_chat(cap.BODY, {}))
        assert chunk is not None
        assert [(e["watchlist_id"], e["window"]) for e in _jlens(chunk["millm_probe_verdicts"])] == [
            (WID, "all"), (WID, "prompt")]


async def test_a_watch_only_stream_carries_its_chunk():
    async with cap.Harness() as h:
        await _watch(h)
        chunk = cap._stream_chunk(h.stream_chat(cap.BODY, {}))
        assert chunk is not None, "a watch-only stream lost its terminal chunk"
        assert [e["window"] for e in chunk["millm_probe_verdicts"]] == ["all", "prompt"]


async def test_every_surface_carries_the_same_object(monkeypatch):
    """The 038 equality, extended to `jlens` (FR-047.20): stored row, socket, events list, detail, body field and the
    telemetry record are one object per (watchlist, window); judge warnings ride every result (M31)."""
    from miserver import telemetry

    exported: list = []
    monkeypatch.setattr(telemetry, "any_signal_on", lambda: True)
    monkeypatch.setattr(telemetry, "emit_results", lambda records: exported.extend(records))
    async with cap.Harness() as h:
        await _watch(h)
        response = h.post_chat(cap.BODY, {})
        rid = response.json()["id"]
        body = {e["result_id"]: e for e in _jlens(response.json()["millm_probe_verdicts"])}
        assert len(body) == 2
        for e in body.values():
            assert e["judge_warnings"] == ["judge_is_subject"]
        socket = {e["result_id"]: e for e in h.socket}
        listed = {e["result_id"]: e for e in h.client.get(
            "/api/jlens/watch-events", params={"watchlist_id": WID}).json()["data"] if e["request_id"] == rid}
        details = {k: h.client.get(f"/api/jlens/watch-events/{v['id']}").json()["data"] for k, v in listed.items()}
        telem = {r["result_id"]: r for r in exported if r.get("kind") == "jlens"}
        for name, surface in (("socket", socket), ("list", listed), ("detail", details), ("telemetry", telem)):
            assert set(surface) == set(body), name
            for result_id, item in surface.items():
                assert _contract(item) == _contract(body[result_id]), name
                assert item["persistence"] == "persisted" and item["source_event_id"] >= 1, name
