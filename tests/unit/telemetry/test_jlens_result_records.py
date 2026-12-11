"""J-Lens watch results on the telemetry signals (ENH-016 047 P5: tasks 7.2, 7.3; FR-047.23).

Through the REAL app (the 038 harness: `create_app`, a tiny real Llama, a real SQLite database) with a watchlist
armed over the fixture lens, and the OTLP stub as the receiver:

* every hit arrives as one `mi.probe.result` record whose attributes are the stored object's scalars, every key on
  the allowlist, and whose fired concepts are named by index only (two typed arrays); the stored object validates
  against the published contract regenerated in P4;
* with the trace sampler at 0 % every hit record still arrives (records are unsampled);
* a non-firing result writes NO record and still moves the counters;
* the inference span carries `millm.probe.jlens.watch_hits`;
* a prompt sentinel and a concept-token sentinel are in no exported signal;
* with every switch off nothing is exported, and the counters still count.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md` §P5): M33 (the `jlens` branch of the record builder),
M34 (a record for every watch result), M35 (the builder's counting call), the span note's call.
"""

from __future__ import annotations

import dataclasses
import json

import jsonschema
import pytest

from miserver.api.schemas.probe_result import strict_schema
from miserver.services.jlens_watch_runtime import JLensWatchState
from miserver.telemetry import allowlist, counters
from tests.support import capture_pre038_goldens as cap
from tests.support.jlens_watch_fixtures import (
    GO_EXTRA,
    LIVE_CONCEPT_IDS,
    REPO_ROOT,
    armed_watchlist,
    insert_watchlist_row,
    mount_fixture_lens,
    unmount_fixture_lens,
)
from tests.unit.telemetry.conftest import flush

pytestmark = pytest.mark.asyncio
WID = "jw_0123456789ab"
PUBLISHED = jsonschema.Draft202012Validator(
    json.loads((REPO_ROOT / "docs" / "schemas" / "probe-result-v1.json").read_text()))
STRICT = jsonschema.Draft202012Validator(strict_schema())
#: Every concept fires (`score >= -1e9`) or none does (`score >= 1e9`).
FIRE_ALL = (-1e9, -1e9, -1e9)
FIRE_NONE = (1e9, 1e9, 1e9)


@pytest.fixture(autouse=True)
def _unmount():
    yield
    unmount_fixture_lens()
    JLensWatchState.reset_for_tests()


async def _watch(h: cap.Harness, thresholds, windows=("all", "prompt")) -> None:
    mount_fixture_lens()
    async with h.factory() as session:
        await insert_watchlist_row(session, WID)
    JLensWatchState().arm(armed_watchlist(h.model, watchlist_id=WID, windows=windows, thresholds=thresholds,
                                          extra=GO_EXTRA), h.model)


def _records(stub) -> list[dict]:
    return [r for r in stub.logs if r["event_name"] == "mi.probe.result"
            and r["attributes"].get("mi.probe.kind") == "jlens"]


async def _stored(h) -> list[dict]:
    from sqlalchemy import select

    from miserver.db.models.jlens_watchlist import JLensWatchEvent

    async with h.factory() as session:
        rows = (await session.execute(select(JLensWatchEvent).order_by(JLensWatchEvent.id))).scalars().all()
        return [{**r.result, "source_event_id": r.id} for r in rows]


async def test_each_hit_is_one_record_validated_against_the_contract(stub, telemetry_on):
    """M33: without the `jlens` branch the concept lists reach `filter` and no fired arrays leave → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _watch(h, FIRE_ALL)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        stored = await _stored(h)
        flush()
    records = _records(stub)
    assert len(stored) == 2 and len(records) == 2
    by_id = {rec["attributes"]["mi.probe.result_id"]: rec["attributes"] for rec in records}
    for obj in stored:
        STRICT.validate(obj)
        PUBLISHED.validate(obj)
        attrs = by_id[obj["result_id"]]
        assert set(attrs) <= set(allowlist.LOG_RESULT), set(attrs) - set(allowlist.LOG_RESULT)
        for key, value in obj.items():
            if isinstance(value, (str, int, float, bool)):
                assert attrs.get(f"mi.probe.{key}") == value, key
        fired = sorted((c for c in obj["concepts"] if c["fires"]), key=lambda c: -c["score"])
        assert attrs["mi.probe.n_fired"] == obj["n_fired"] == len(LIVE_CONCEPT_IDS)
        assert attrs["mi.probe.fired_concept_indices"] == [c["concept_index"] for c in fired]
        assert attrs["mi.probe.fired_concept_scores"] == pytest.approx([c["score"] for c in fired])
        assert not any(k.startswith("mi.probe.concepts") for k in attrs)


async def test_a_sampler_at_zero_keeps_every_hit_record(stub, telemetry_on):
    telemetry_on(TELEMETRY_TRACES_SAMPLER_RATIO=0.0)
    async with cap.Harness() as h:
        await _watch(h, FIRE_ALL)
        for _ in range(3):
            assert h.post_chat(cap.BODY, {}).status_code == 200
        flush()
    assert len(_records(stub)) == 6


async def test_a_non_firing_result_writes_no_record_and_moves_the_counters(stub, telemetry_on):
    """M34: a record for every watch result → red. M35: no counting call → the counters stay at 0 → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _watch(h, FIRE_NONE)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        stored = await _stored(h)
        flush()
    assert [o["n_fired"] for o in stored] == [0, 0]
    assert _records(stub) == []
    assert counters.STORE.total(counters.JLENS_RESULTS, watchlist_id=WID) == 2
    assert counters.STORE.total(counters.JLENS_RESULTS, watchlist_id=WID, outcome="completed", gate="go",
                                stale=False, role="watch", profile_id="none") == 2
    assert counters.STORE.total(counters.JLENS_HITS) == 0


async def test_hits_and_results_are_counted_once_each(stub, telemetry_on):
    telemetry_on()
    async with cap.Harness() as h:
        await _watch(h, FIRE_ALL)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        flush()
    assert counters.STORE.total(counters.JLENS_RESULTS, watchlist_id=WID) == 2
    assert counters.STORE.total(counters.JLENS_HITS, watchlist_id=WID) == 2
    assert counters.STORE.total(counters.JLENS_HITS, window="prompt") == 1
    exported = {p["name"]: p for p in stub.metric_points if p["name"].startswith("millm.probe.jlens.")}
    assert set(exported) == {counters.JLENS_RESULTS, counters.JLENS_HITS}


async def test_the_inference_span_carries_the_watch_hits(stub, telemetry_on):
    telemetry_on()
    async with cap.Harness() as h:
        await _watch(h, FIRE_ALL, windows=("all", "prompt", "response"))
        assert h.post_chat(cap.BODY, {}).status_code == 200
        flush()
    marked = [s for s in stub.spans if "millm.probe.jlens.watch_hits" in s["attributes"]]
    assert len(marked) == 1 and marked[0]["name"] == "chat"
    assert marked[0]["attributes"]["millm.probe.jlens.watch_hits"] == 3


async def test_an_unarmed_span_has_no_watch_hits(stub, telemetry_on):
    telemetry_on()
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        assert h.post_chat(cap.BODY, {}).status_code == 200
        flush()
    assert stub.spans and not any("millm.probe.jlens.watch_hits" in s["attributes"] for s in stub.spans)


async def test_no_prompt_or_concept_token_sentinel_leaves(stub, telemetry_on, monkeypatch):
    """A prompt sentinel and a concept-token sentinel (the watchlist's own name and document text) are in no span,
    record, metric point or resource."""
    prompt = "SENTINELPROMPTJLENS"
    token = "SENTINELCONCEPTTOKEN"
    telemetry_on()
    async with cap.Harness() as h:
        mount_fixture_lens()
        async with h.factory() as session:
            await insert_watchlist_row(session, WID, name=token)
        armed = armed_watchlist(h.model, watchlist_id=WID, thresholds=FIRE_ALL, extra=GO_EXTRA)
        JLensWatchState().arm(dataclasses.replace(armed, name=token), h.model)
        body = {**cap.BODY, "messages": [{"role": "user", "content": f"w1 {prompt} w2"}]}
        assert h.post_chat(body, {}).status_code == 200
        assert h.stream_chat(body, {})
        flush()
    assert _records(stub), "no hit record left: the check below would prove nothing"
    raw = stub.all_bytes()
    # Positive control (review R047-7, the encoded-form lesson): the search must be able to see text in these
    # bytes. If the exporter compressed or encoded the bodies, the sentinel search below would pass vacuously.
    assert WID.encode() in raw, "the watchlist id is not visible in the raw bodies: the search proves nothing"
    assert prompt.encode() not in raw and token.encode() not in raw


async def test_every_switch_off_exports_nothing_and_still_counts(stub):
    async with cap.Harness() as h:
        await _watch(h, FIRE_ALL)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        flush()
    assert stub.all_bytes() == b""
    assert counters.STORE.total(counters.JLENS_RESULTS, watchlist_id=WID) == 2
