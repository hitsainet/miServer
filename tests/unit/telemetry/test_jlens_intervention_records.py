"""J-Lens intervention results on the socket and the telemetry signals (ENH-016 048 P5: tasks 5.1 to 5.4; FR-048.14).

Through the REAL app (the 038 harness: `create_app`, a tiny real Llama, a real SQLite database) with one intervention
profile installed in `JLensRuntime` and a forward hook on layer 1 that writes the request ledger exactly as the write
hook does (`LEDGER.record(profile_id, layer, positions)`); the write hook itself and activation are P3's
(`tests/unit/ml/test_jlens_write_hooker.py`, `tests/unit/services/test_jlens_profile_activation.py`). The OTLP stub
is the receiver:

* the result's record validates against the published `probe-result-v1.json` and every attribute is on the allowlist;
* with the trace sampler at 0 % the record still arrives (records are unsampled);
* nothing armed still sends ONE `probe:results` message carrying the intervention result (the results-only path),
  and with a probe armed the intervention result joins that request's one message;
* the counter carries `role=intervention` and the profile id, admitted only while the profile is active;
* the inference span carries `millm.probe.jlens.profile_id`;
* a prompt sentinel is in no exported signal and no socket payload;
* `requests_served` and `last_served_at` move once per request;
* a profile whose hook changed nothing has no result.

Negative controls (`0xcc/reviews/048_controls_2026-12-10.md` §P5): M27 (the intervention branch of the builder),
M28 (the record emit), M31 (the results-only path gated on "something armed"), M31b (the `_publish` summary line),
M31c (the counting call), M31d (the span note), M31e (the `requests_served` call).
"""

from __future__ import annotations

import json

import jsonschema
import pytest

from miserver.api.schemas.probe_result import strict_schema
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from miserver.services.jlens_write_ledger import LEDGER
from miserver.telemetry import allowlist, counters
from tests.support import capture_pre038_goldens as cap
from tests.support.jlens_watch_fixtures import REPO_ROOT
from tests.unit.telemetry.conftest import flush

pytestmark = pytest.mark.asyncio
PID = "jp_0123456789ab"
LENS_ID = "jl_fixture"
SHA = "ab" * 32
PUBLISHED = jsonschema.Draft202012Validator(
    json.loads((REPO_ROOT / "docs" / "schemas" / "probe-result-v1.json").read_text()))
STRICT = jsonschema.Draft202012Validator(strict_schema())


@pytest.fixture(autouse=True)
def _clean():
    JLensRuntime().reset()
    LEDGER.reset()
    yield
    JLensRuntime().reset()
    LEDGER.reset()


async def _install(h: cap.Harness, *, writes: bool = True, row: bool = True):
    """The profile as activation leaves it: installed (gate go, identity match) and, when `writes`, a hook on layer 1
    that changes every position it sees. `row`: its `jlens_profiles` row (and the lens row it names)."""
    if row:
        from miserver.db.models.jlens_lens import JLensLens
        from miserver.db.models.jlens_profile import JLensProfile

        async with h.factory() as session:
            session.add(JLensLens(id=LENS_ID, slug="fixture", lens_sha256=SHA, source="local", import_status="imported"))
            await session.flush()
            session.add(JLensProfile(
                id=PID, name="swap-demo", lens_id=LENS_ID, lens_sha256=SHA, primitive="additive",
                direction_basis="unembedding_row_mean_unit", positions="all", layers=[1], layers_stated=True,
                tokens=[], document_path="/dev/null", document_sha256="cd" * 32, is_active=True))
            await session.commit()
    JLensRuntime().install(InstalledProfile(
        profile_id=PID, name="swap-demo", layers=(1,), primitive="additive", lens_id=LENS_ID, lens_sha256=SHA,
        gate="go", identity_check="match"))
    if writes:
        layer = h.model.model.layers[1]
        return layer.register_forward_hook(lambda m, i, o: LEDGER.record(PID, 1, int(i[0].shape[1])))
    return None


def _records(stub) -> list[dict]:
    return [r["attributes"] for r in stub.logs if r["event_name"] == "mi.probe.result"
            and r["attributes"].get("mi.probe.role") == "intervention"]


def _interventions(sent) -> list[dict]:
    return [r for p in sent for r in p["results"] if r.get("kind") == "jlens" and r.get("role") == "intervention"]


async def test_nothing_armed_still_sends_one_message_with_the_result(stub, telemetry_on):
    """M31: gate the results-only path on "something armed" (as `_probe_begin` does) → no message → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    assert len(sent) == 1
    [obj] = _interventions(sent)
    assert sent[0]["request_id"] == obj["request_id"] and obj["request_id"]
    STRICT.validate(obj)
    PUBLISHED.validate(obj)
    assert (obj["profile_id"], obj["lens_id"], obj["lens_sha256"], obj["primitive"], obj["layers"]) == \
        (PID, LENS_ID, SHA, "additive", [1])
    assert (obj["lens_gate"], obj["ungated_override"], obj["identity_check"], obj["stale"]) == \
        ("go", False, "match", False)
    assert obj["steering_ref"] == {"kind": "jlens", "id": PID}
    assert obj["concepts"] == [] and obj["n_concepts"] == 0 and obj["outcome"] == "completed"
    assert obj["n_scored_tokens"] >= 1


async def test_the_record_validates_against_the_contract_and_the_allowlist(stub, telemetry_on):
    """M27: drop the intervention branch (no result built) → no record → red. M28: drop the record emit → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    [obj] = _interventions(sent)
    [attrs] = _records(stub)
    assert set(attrs) <= set(allowlist.LOG_RESULT), set(attrs) - set(allowlist.LOG_RESULT)
    for key, value in obj.items():
        if isinstance(value, (str, int, float, bool)):
            assert attrs.get(f"mi.probe.{key}") == value, key
    assert attrs["mi.probe.kind"] == "jlens" and attrs["mi.probe.profile_id"] == PID


async def test_a_sampler_at_zero_keeps_every_record(stub, telemetry_on):
    telemetry_on(TELEMETRY_TRACES_SAMPLER_RATIO=0.0)
    async with cap.Harness() as h:
        await _install(h)
        for _ in range(3):
            assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    assert len(_records(stub)) == 3


async def test_with_a_probe_armed_the_result_joins_the_requests_one_message(stub, telemetry_on):
    """M31b: drop the intervention summaries from `_publish` → the probe's message lacks it → red. M31f: drop the
    `note_served` call of the record path → `requests_served` stays 0 → red."""
    from miserver.db.models.jlens_profile import JLensProfile

    telemetry_on()
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        await _install(h)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        async with h.factory() as session:
            assert (await session.get(JLensProfile, PID)).requests_served == 1
        flush()
    assert len(sent) == 1
    kinds = sorted(r.get("kind", "probe") for r in sent[0]["results"])
    assert "probe" in kinds and len(_interventions(sent)) == 1
    assert len(_records(stub)) == 1


async def test_the_counter_names_the_role_and_the_profile(stub, telemetry_on):
    """M31c: drop the builder's counting call → 0 → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    assert counters.STORE.total(counters.JLENS_RESULTS, role="intervention", profile_id=PID, gate="go",
                                outcome="completed", watchlist_id="none") == 1
    assert counters.STORE.total(counters.JLENS_HITS) == 0


async def test_a_profile_not_active_is_never_its_own_series(stub, telemetry_on):
    """Admitted only while active: the same result built after the profile went inert folds into overflow."""
    from miserver.services import jlens_results
    from miserver.services.probe_result import shared_fields

    JLensRuntime().install(InstalledProfile(profile_id=PID, name="p", layers=(1,), primitive="additive",
                                            lens_id=LENS_ID, lens_sha256=SHA, gate="go", identity_check="match"))
    JLensRuntime().disable(PID)
    before = counters.STORE.series_overflow
    [r] = jlens_results.intervention(shared_fields(None), {PID: 3})
    assert r.profile_id == PID
    assert counters.STORE.total(counters.JLENS_RESULTS, profile_id=PID) == 0
    assert counters.STORE.series_overflow == before + 1


async def test_the_inference_span_carries_the_profile_ids(stub, telemetry_on):
    """M31d: drop the span note → red."""
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    marked = [s for s in stub.spans if "millm.probe.jlens.profile_id" in s["attributes"]]
    assert len(marked) == 1 and marked[0]["name"] == "chat"
    assert marked[0]["attributes"]["millm.probe.jlens.profile_id"] == PID


async def test_no_prompt_sentinel_leaves(stub, telemetry_on):
    prompt = "SENTINELPROMPTINTERVENE"
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h)
        body = {**cap.BODY, "messages": [{"role": "user", "content": f"w1 {prompt} w2"}]}
        assert h.post_chat(body, {}).status_code == 200
        assert h.stream_chat(body, {})
        sent = h.socket_messages
        flush()
    assert len(_records(stub)) == 2 and len(_interventions(sent)) == 2, "nothing left: the check proves nothing"
    raw = stub.all_bytes()
    # Positive control (review R048-7, the encoded-form lesson, as 047's R047-7): the search must be able to see
    # text in these bytes and in the socket payloads, or the sentinel checks below pass vacuously.
    assert PID.encode() in raw, "the profile id is not visible in the raw bodies: the search proves nothing"
    assert PID in json.dumps(sent)
    assert prompt.encode() not in raw
    assert prompt not in json.dumps(sent)


async def test_requests_served_moves_once_per_request(stub):
    """M31e: drop the `note_served` call → 0 → red."""
    from miserver.db.models.jlens_profile import JLensProfile

    async with cap.Harness() as h:
        await _install(h)
        for _ in range(2):
            assert h.post_chat(cap.BODY, {}).status_code == 200
        async with h.factory() as session:
            row = await session.get(JLensProfile, PID)
    assert row.requests_served == 2 and row.last_served_at is not None


async def test_the_profile_read_carries_its_counters_since_activation(stub):
    """G-G (2026-12-19 demo): GET /api/jlens/profiles/{id} (and the list) carry `counters` {requests_steered,
    positions_changed}, counted at the intervention result's counting point.
    Controls (2026-12-19): drop `runtime.count(...)` in `jlens_results.intervention` -> 0 -> red; drop
    `counters=_counters(row)` in `_fields` -> null -> red."""
    async with cap.Harness() as h:
        await _install(h)
        positions = 0
        for _ in range(2):
            assert h.post_chat(cap.BODY, {}).status_code == 200
            positions += _interventions(h.socket_messages[-1:])[0]["n_scored_tokens"]
        one = h.client.get(f"/api/jlens/profiles/{PID}").json()["data"]
        listed = h.client.get("/api/jlens/profiles").json()["data"]
    assert positions >= 2
    assert one["counters"] == {"requests_steered": 2, "positions_changed": positions}
    [row] = [p for p in (listed if isinstance(listed, list) else listed["profiles"]) if p["id"] == PID]
    assert row["counters"] == one["counters"]
    JLensRuntime().disable(PID)  # deactivated: the hooks are inert and the answer carries null
    assert JLensRuntime().counters(PID) is None


async def test_a_profile_that_changed_nothing_has_no_result(stub, telemetry_on):
    telemetry_on()
    async with cap.Harness() as h:
        await _install(h, writes=False)
        assert h.post_chat(cap.BODY, {}).status_code == 200
        sent = h.socket_messages
        flush()
    assert sent == [] and _records(stub) == []
    assert counters.STORE.total(counters.JLENS_RESULTS, role="intervention") == 0
