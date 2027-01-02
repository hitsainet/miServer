"""056 P5 inference integration and P7 reporting (FTASKS 5.1–5.6, 7.1–7.5; FPRD FR-056.18–.22, .34–.39).

Through the REAL app (the 038 harness: `create_app`, a tiny real Llama, a real SQLite database) with one barrier armed
in the runtime and a forward hook on layer 0 that records into the request ledger exactly when the real barrier hook
would (the request scope open, the thread not suppressed). ledger, runtime, hooker and `in_scope` are the stand-ins of `tests/support/barrier_standins.py`; every assertion reads
the LIVE module object (`LEDGER.opens`, `RUNTIME.pins`, `in_scope` calls), so the same tests bind to the real ones.

Negative controls: `<scratch>/miServer-056-inference/controls.md` (M17, M19, M20, M38, M39, M40, M42, M43, …).
"""

from __future__ import annotations

import base64
import json
from unittest.mock import MagicMock, patch

import jsonschema
import pytest
import torch

from miserver.api.schemas.probe_result import strict_schema, wire
from miserver.ml.generation_config import GenerationConfig
from miserver.services import barrier_steer_results
from miserver.telemetry import allowlist, counters
from tests.support import barrier_rig as bs
from tests.support import capture_pre038_goldens as cap
from tests.support.jlens_watch_fixtures import REPO_ROOT
from tests.unit.telemetry.conftest import stub, telemetry_on  # noqa: F401 - fixtures

pytestmark = pytest.mark.usefixtures("barrier_counts_in_memory")

PID = "pb_barrier_a"
STRICT = jsonschema.Draft202012Validator(strict_schema())
PUBLISHED = jsonschema.Draft202012Validator(
    json.loads((REPO_ROOT / "docs" / "schemas" / "probe-result-v1.json").read_text()))
SENTINEL = "ZQX-SENTINEL-7781"


def _ledger():
    from miserver.services.barrier_steer_ledger import LEDGER

    return LEDGER


def _runtime():
    from miserver.services.barrier_steer_runtime import RUNTIME

    return RUNTIME


@pytest.fixture(autouse=True)
def _clean():
    bs.reset()
    bs.install()
    counters.STORE.reset()
    yield
    bs.reset()


def _arm(pid: str = PID, layer: int = 0, alpha: float = 0.05, merge: str = "lse") -> None:
    bs.arm(pid, layer, alpha, merge)


def _members(header: str) -> list[str]:
    return [m.strip() for m in header.split(",") if m.strip().startswith("barrier")]


# ── 5.1 / 5.6: the ledger is opened ONCE per request, with the armed set and `in_scope` read once ──────────────

async def test_dispatch_opens_the_ledger_once_with_the_armed_snapshot_and_one_scope_read():
    """M38 (open removed) → opens 0 and nothing steered → red. 5.6: `in_scope` consulted exactly once, with the
    request it decides."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        r = h.post_chat(cap.BODY, {})
        hook.remove()
    assert r.status_code == 200, r.text
    led = _ledger()
    assert led.opens == 1
    assert led.open_calls == [{"in_scope": True, "armed": tuple(_runtime().armed), "n_prompt": None}]
    assert len(bs.SCOPE.calls) == 1
    assert [m["content"] for m in bs.SCOPE.calls[0].model_dump()["messages"]] == ["w1 w2 w3"]
    assert hook.calls >= 2  # prefill + decode steps ran under the open scope
    assert _members(r.headers["X-miLLM-Steering"]) == [
        f'barrier;probe="{PID}";layer=0;alpha=0.05;merge=lse;evaluated={hook.calls};violated=1;steered=1']


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
async def test_out_of_scope_is_never_steered(stream):
    """5.6 / D28: `in_scope` false → the hook is identity (no ledger entry), no member, no body object."""
    async with cap.Harness() as h:
        _arm()
        bs.SCOPE.value = False
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        out = h.stream_chat(cap.BODY, {}) if stream else h.post_chat(cap.BODY, {})
        hook.remove()
    assert hook.calls == 0
    assert len(bs.SCOPE.calls) == 1
    text = out if stream else out.text
    assert "miserver_barrier" not in text and "barrier;" not in text
    if not stream:
        assert _members(out.headers["X-miLLM-Steering"]) == []


async def test_nothing_armed_reads_no_scope():
    async with cap.Harness() as h:
        r = h.post_chat(cap.BODY, {})
    assert r.status_code == 200
    assert bs.SCOPE.calls == [] and _ledger().opens == 1
    assert "miserver_barrier" not in r.text


async def test_explicit_unsteered_request_is_still_guarded():
    """FR-056.21 (PD-056-8): `steering: {features: []}` is steered by the barrier and reports ONLY barrier members.
    M42 (the open moved after the explicit-unsteered return) → nothing steered → red."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(0,))
        r = h.post_chat({**cap.BODY, "steering": {"features": []}}, {})
        hook.remove()
    assert r.status_code == 200, r.text
    members = [m.strip() for m in r.headers["X-miLLM-Steering"].split(",")]
    assert members and all(m.startswith("barrier;") for m in members), members
    assert hook.calls >= 1 and ";steered=1" in members[0]


# ── 5.2 / 5.5 / 5.5a: admission pins, closes and resets ─────────────────────────────────────────────────────────

async def test_admission_pins_last_then_closes_the_scope_and_hands_the_snapshot_to_the_breaker():
    """5.2 (M15): one `pin_last()` per admission. 5.5 (M43): after the request the scope is CLOSED (a weights-holder
    generation after it is not steered) and `after_request` received this request's snapshot, once."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        assert h.post_chat(cap.BODY, {}).status_code == 200
        assert _runtime().pins == 1
        assert _ledger().scope_open() is False
        [snap] = _runtime().after
        assert snap is not None and snap.members[0].steered == 1
        # A generation that bypasses dispatch (as the weights holder's does) now runs out of scope.
        before = hook.calls
        with torch.no_grad():
            h.model(input_ids=torch.tensor([[1, 2, 3]]))
        hook.remove()
    assert hook.calls == before


async def test_a_request_raising_mid_generation_still_closes_the_scope():
    """5.5 (M43): the close is in `_admit`'s `finally`."""
    from miserver.services.inference_service import InferenceService

    async with cap.Harness() as h:
        _arm()
        with patch.object(InferenceService, "_generate_sync", side_effect=RuntimeError("boom")), \
                pytest.raises(RuntimeError, match="boom"):
            h.post_chat(cap.BODY, {})
        assert _ledger().opens == 1 and _ledger().scope_open() is False
        assert len(_runtime().after) == 1


async def test_a_llamacpp_shaped_admission_resets_the_ledger():
    """5.5a: the admission itself closes any scope left open (llama.cpp never reaches the dispatch)."""
    async with cap.Harness() as h:
        _arm()
        _ledger().open(in_scope=True, armed=tuple(_runtime().armed), n_prompt=None)
        assert _ledger().scope_open()
        async with h.svc._admit():
            assert _ledger().scope_open() is False
            assert barrier_steer_results.snapshot_now() is None


async def test_a_load_resets_the_ledger():
    """5.5a: `LoadedModelState.set` / `.clear` close the scope (a run on the old weights is never reported)."""
    from miserver.ml.model_loader import LoadedModelState

    async with cap.Harness() as h:
        _arm()
        bs.arming.reset_for_tests()  # the load must not run the platform's base-replaced disarm (no row to write)
        _ledger().open(in_scope=True, armed=tuple(_runtime().armed), n_prompt=None)
        LoadedModelState().set(LoadedModelState().current)
        assert _ledger().scope_open() is False
        _ledger().open(in_scope=True, armed=tuple(_runtime().armed), n_prompt=None)
        LoadedModelState().clear()
        assert _ledger().scope_open() is False
        del h


# ── 5.3: serial routing and no draft while armed ─────────────────────────────────────────────────────────────

class _CBM:
    is_running = True

    def sampling_params_match(self, *_a):
        return True


async def test_any_armed_barrier_routes_serial_with_its_reason():
    """M19: the CBM clause removed → CBM chosen → red."""
    async with cap.Harness() as h:
        svc = h.svc
        svc._cbm_backend = _CBM()
        assert svc._use_cbm_for_request() is True
        _arm()
        with patch("miserver.services.inference_service.logger") as log:
            assert svc._use_cbm_for_request() is False
        reasons = [c.kwargs.get("reason") for c in log.info.call_args_list
                   if c.args and c.args[0] == "cbm_routing_fallback_to_serial"]
        assert reasons == ["barrier_steering_armed"]
        _runtime().armed = []
        assert svc._use_cbm_for_request() is True


def _spec_kwargs(svc):
    ids = {"input_ids": torch.tensor([[0, 7, 9]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    svc._speculative_model_id = "draft"
    svc._draft_model = MagicMock()
    svc._speculative_num_tokens = 3
    inputs = MagicMock()
    inputs.items.return_value = list(ids.items())
    inputs.__getitem__ = lambda _s, k: ids[k]
    with patch.object(svc, "_get_input_device", return_value="cpu"), \
            patch("miserver.services.inference_service.logger") as log:
        return svc._build_generate_kwargs(GenerationConfig(), inputs), log


async def test_any_armed_barrier_drops_the_draft_with_its_log():
    """M20: the speculative clause removed → the draft stays → red."""
    async with cap.Harness() as h:
        kw, _ = _spec_kwargs(h.svc)
        assert kw.get("num_assistant_tokens") == 3
        _arm()
        kw, log = _spec_kwargs(h.svc)
    assert "assistant_model" not in kw and "num_assistant_tokens" not in kw
    assert [c.args[0] for c in log.info.call_args_list].count("speculative_disabled_for_barrier_steering") == 1


# ── 5.4: `_unsteered()` suppresses the barrier ────────────────────────────────────────────────────────────────

async def test_unsteered_enters_the_barrier_suppression():
    """FR-056.20 (M17): inside `_unsteered()` the LIVE hooker reports suppressed; scoring under it records nothing."""
    from miserver.ml import barrier_steer_hooker

    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(-1, 0))
        _ledger().open(in_scope=True, armed=tuple(_runtime().armed), n_prompt=None)
        assert barrier_steer_hooker.is_suppressed() is False
        with h.svc._unsteered():
            assert barrier_steer_hooker.is_suppressed() is True
            with torch.no_grad():
                h.model(input_ids=torch.tensor([[1, 2, 3]]))
        assert hook.calls == 0
        _ledger().close()
        hook.remove()


# ── 7.1 / 7.2: the header member, the body object and the terminal chunk ─────────────────────────────────────

BODY_KEYS = {"barriers", "evaluated", "violated", "steered", "min_b_before", "min_b_after", "max_step_norm",
             "grad_degenerate", "nonfinite", "qp_kkt_max", "failed", "failure", "provisional"}


def _check_body_object(obj: dict, evaluated: int) -> None:
    assert set(obj) == BODY_KEYS
    assert obj["barriers"] == [{"probe_id": PID, "layer": 0, "alpha": 0.05, "merge_rule": "lse"}]
    assert (obj["evaluated"], obj["violated"], obj["steered"]) == (evaluated, 1, 1)
    assert obj["min_b_before"] == -0.25 and obj["min_b_after"] == 0.0 and obj["max_step_norm"] == 0.125
    assert obj["failed"] is False and obj["failure"] is None and isinstance(obj["provisional"], bool)


async def test_body_object_and_terminal_chunk_report_what_ran():
    """FR-056.36: the non-streaming body carries `miserver_barrier` beside the verdicts; the stream's terminal
    steering chunk carries the same object; the header has the member (IC-056-3)."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        r = h.post_chat(cap.BODY, {})
        n_chat = hook.calls
        text = h.stream_chat(cap.BODY, {})
        n_stream = hook.calls - n_chat
        hook.remove()
    _check_body_object(r.json()["miserver_barrier"], n_chat)
    chunks = [json.loads(line[6:]) for line in text.splitlines()
              if line.startswith("data: {") and "millm_steering" in line]
    assert len(chunks) == 1
    _check_body_object(chunks[0]["miserver_barrier"], n_stream)
    assert _members(chunks[0]["millm_steering"]) == [
        f'barrier;probe="{PID}";layer=0;alpha=0.05;merge=lse;evaluated={n_stream};violated=1;steered=1']


async def test_armed_but_never_ran_reports_nothing():
    """FR-056.35 (M39): a barrier armed and in scope whose hook evaluated no generated position (here: no hook on
    the model, as on a llama.cpp path) has NO member and NO body object — report what ran, never what is armed."""
    async with cap.Harness() as h:
        _arm()
        r = h.post_chat(cap.BODY, {})
    assert r.headers["X-miLLM-Steering"] == "none"
    assert "miserver_barrier" not in r.json()


def test_header_member_serialisation():
    from miserver.core.steering_state import SteeringItem, serialize_steering_header

    item = SteeringItem(kind="barrier", probe_id="p1", layer=12, alpha=0.05, merge="qp", evaluated=40, violated=3,
                        steered=3, failed=True, provisional=True)
    jl = SteeringItem(kind="jlens", jlens_id="j1", primitive="additive", layers=1, gate="go")
    assert serialize_steering_header([item, jl]) == (
        'jlens;id="j1";primitive=additive;layers=1;gate=go, '
        'barrier;probe="p1";layer=12;alpha=0.05;merge=qp;evaluated=40;violated=3;steered=3;failed;provisional')
    with pytest.raises(ValueError):
        serialize_steering_header([SteeringItem(kind="barrier", probe_id="p1", layer=1, alpha=0.1, merge="max",
                                                evaluated=1, violated=0, steered=0)])


# ── 7.3: the `probe-result-v1` result ────────────────────────────────────────────────────────────────────────

def _barrier_results(sent: list[dict]) -> list[dict]:
    return [r for p in sent for r in p["results"] if r.get("kind") == "barrier"]


async def test_results_only_path_sends_one_valid_barrier_result():
    """FR-056.37: nothing else armed → one `probe:results` message with the barrier result; it validates against the
    strict and the published schema; it is never stored as a row."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        assert h.post_chat(cap.BODY, {}).status_code == 200
        hook.remove()
        sent = h.socket_messages
    [obj] = _barrier_results(sent)
    STRICT.validate(obj)
    PUBLISHED.validate(obj)
    assert (obj["kind"], obj["role"], obj["probe_id"], obj["layer"], obj["alpha"], obj["merge_rule"]) == \
        ("barrier", "intervention", PID, 0, 0.05, "lse")
    assert obj["counts"]["violated"] == 1 and obj["counts"]["steered"] == 1
    assert "rows" not in obj and obj["request_id"]


async def test_with_a_probe_armed_the_barrier_result_joins_the_requests_message():
    async with cap.Harness() as h:
        await h.arm([cap.ALPHA])
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(1,))
        r = h.post_chat(cap.BODY, {})
        hook.remove()
        sent = h.socket_messages
    assert r.status_code == 200
    assert len(sent) == 1
    kinds = sorted(x.get("kind", "probe") for x in sent[0]["results"])
    assert "probe" in kinds and kinds.count("barrier") == 1
    [obj] = _barrier_results(sent)
    STRICT.validate(obj)
    # The body field carries it as the contract object ALONE (no legacy keys); the verdicts header never names it.
    [entry] = [v for v in r.json()["millm_probe_verdicts"] if v.get("kind") == "barrier"]
    assert set(entry) == set(obj), sorted(set(entry) ^ set(obj))
    assert "barrier" not in r.headers.get("X-miLLM-Probe-Verdicts", "")


# ── 7.4: counters and the allowlist ──────────────────────────────────────────────────────────────────────────

async def test_counters_over_a_decode_with_two_violations():
    """FR-056.38: violations at generated positions 2 and 4 → `steered` = 2 (counted once, in the builder)."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        r = h.post_chat({**cap.BODY, "max_tokens": 6}, {})
        hook.remove()
    assert r.status_code == 200
    dims = {"probe_id": PID, "layer": 0, "merge_rule": "lse", "role": "intervention"}
    assert counters.STORE.total(counters.BARRIER_STEERED, **dims) == 2
    assert counters.STORE.total(counters.BARRIER_VIOLATED, **dims) == 2
    assert counters.STORE.total(counters.BARRIER_EVALUATED, **dims) == hook.calls
    assert counters.STORE.total(counters.BARRIER_STEP_NORM, le="+Inf", **dims) == 1
    assert "millm_probe_barrier_steered_total" in "\n".join(counters.STORE.render_prometheus())


def test_the_allowlist_admits_a_barrier_record_and_its_dimensions_whole():
    from miserver.services.probe_result import shared_fields

    snap = bs.BarrierRequestSnapshot(members=(bs.BarrierMember(
        probe_ids=(PID,), layer=3, alpha=0.05, merge_rule="top2", evaluated=5, violated=2, steered=2,
        b_min_before=-0.5, b_min_after=0.0, max_step_norm=0.3, qp_kkt_max=None, failed=True,
        failure="exception:RuntimeError", violated_positions=(2, 4)),))
    [res] = barrier_steer_results.build(shared_fields(None), snap)
    STRICT.validate(wire(res))
    flat = allowlist.flatten(wire(res), allowlist.RESULT_PREFIX)
    kept, dropped = allowlist.filter("log_result", flat)
    assert dropped == 0 or not dropped, flat
    assert kept["mi.probe.failure"] == "exception:RuntimeError" and kept["mi.probe.counts.steered"] == 2
    kept, dropped = allowlist.filter("metric", {"probe_id": PID, "layer": 3, "merge_rule": "top2",
                                                "role": "intervention", "code": "not_last", "le": "0.1"})
    assert not dropped and len(kept) == 6
    _, dropped = allowlist.filter("metric", {"code": "exception: some message"})
    assert dropped


# ── 7.5: no text leaves through any barrier surface ─────────────────────────────────────────────────────────

def _forms(text: str) -> list[str]:
    raw = text.encode()
    return [text, base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode(),
            json.dumps(text)[1:-1], "".join(f"\\u{ord(c):04x}" for c in text)]


def _float_arrays_longer_than(node, n: int) -> list:
    if isinstance(node, dict):
        return [x for v in node.values() for x in _float_arrays_longer_than(v, n)]
    if isinstance(node, list):
        if len(node) > n and all(isinstance(v, float) for v in node):
            return [node]
        return [x for v in node for x in _float_arrays_longer_than(v, n)]
    return []


async def test_no_prompt_or_reply_sentinel_in_any_barrier_signal(caplog, stub, telemetry_on):  # noqa: F811
    """FR-056.39 (M40: the result builder adds the prompt → red). Header, body object, stream chunks,
    `probe:results`, counter dimensions and exported records: the sentinel prompt and the actual reply in plain,
    base64 (std and URL-safe) and JSON-escaped forms, and no float array longer than 8."""
    import logging

    from tests.unit.telemetry.conftest import flush

    caplog.set_level(logging.DEBUG)
    telemetry_on()
    body = {**cap.BODY, "messages": [{"role": "user", "content": f"w1 {SENTINEL} w2"}]}
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=(0, 1))
        r = h.post_chat(body, {})
        stream = h.stream_chat(body, {})
        hook.remove()
        sent = h.socket_messages
    flush()
    reply = r.json()["choices"][0]["message"]["content"]
    assert len(_barrier_results(sent)) == 2, "nothing left: the check proves nothing"
    assert PID in json.dumps(sent) and PID.encode() in stub.all_bytes(), "the search cannot see ids"
    surfaces = {
        "header": r.headers["X-miLLM-Steering"],
        "body_object": json.dumps(r.json()["miserver_barrier"]),
        "stream_steering_chunk": "".join(line for line in stream.splitlines() if "millm_steering" in line),
        "socket": json.dumps(sent),
        "counters": "\n".join(counters.STORE.render_prometheus()),
        "telemetry": stub.all_bytes().decode("latin-1"),
        "logs": caplog.text,
    }
    for secret in (SENTINEL, reply):
        for name, text in surfaces.items():
            for form in _forms(secret):
                assert form not in text, f"{secret!r} ({form!r}) leaked through {name}"
    for obj in [r.json()["miserver_barrier"], *_barrier_results(sent)]:
        assert not _float_arrays_longer_than(obj, 8)


# ── 4.7 (FR-056.27): fail mode `refuse` — 503 BARRIER_STEER_FAILED with no text; a stream ends in the error chunk ──

async def test_refuse_answers_503_with_no_text():
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, fail_at=1)
        r = h.post_chat(cap.BODY, {})
        hook.remove()
    assert r.status_code == 503, r.text
    body = r.json()
    assert body["error"]["code"].upper() == "BARRIER_STEER_FAILED", body
    assert "choices" not in body and "w1" not in r.text
    assert _ledger().scope_open() is False


async def test_refuse_mid_stream_ends_with_the_error_chunk():
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, fail_at=1)
        out = h.stream_chat(cap.BODY, {})
        hook.remove()
    events = [e[len("data: "):] for e in out.split("\n\n") if e.startswith("data: ")]
    assert events[-1] == "[DONE]" or "BARRIER_STEER_FAILED" in events[-1], events[-3:]
    payloads = [json.loads(e) for e in events if e != "[DONE]"]
    errors = [p for p in payloads if "error" in p]
    assert len(errors) == 1 and errors[0]["error"]["code"] == "barrier_steer_failed", payloads[-2:]
    assert payloads.index(errors[0]) == len(payloads) - 1  # nothing generated after it
    assert _ledger().scope_open() is False


# ── 7.6 (FR-056.43): observed ms per evaluated position, last 100 requests, in the status answer ─────────────────

async def test_status_reports_observed_ms_per_position_over_the_last_100_requests():
    """M47a (the after-request hand-off removed, or the window not bounded) → red. One real request first: its
    snapshot's hook time reaches `GET /api/probes/steering` through `after_request`; then 120 more requests' snapshots
    — only the last 100 count."""
    async with cap.Harness() as h:
        _arm()
        hook = bs.FakeBarrierHook(h.model, 0, violate=())
        assert h.post_chat(cap.BODY, {}).status_code == 200
        hook.remove()
        first = h.client.get("/api/probes/steering").json()["data"]["observed_ms_per_position"]
        assert first == pytest.approx(1.0)  # the rig's hook records 1 ms per evaluated position
        for i in range(120):  # request i: 1 position, i ms
            _runtime().after_request(bs.BarrierRequestSnapshot(members=(), elapsed_ms=float(i), positions=1))
        observed = h.client.get("/api/probes/steering").json()["data"]["observed_ms_per_position"]
    assert observed == pytest.approx(sum(range(20, 120)) / 100)


@pytest.mark.usefixtures("app_db")  # TD-056-2: the trip is written to barrier_steer_events
def test_a_tripped_breaker_counts_once_per_barrier_through_the_wired_callback():
    """FR-056.38: the runtime's breaker callback (registered by `wire_breaker` when `barrier_steer_arming` is imported) counts one
    `breaker_trips` per barrier on the layer. M-brk (the count removed) → red."""
    from miserver.services import barrier_steer_arming as arming
    from miserver.telemetry.counters import BARRIER_BREAKER_TRIPS

    _arm()
    # the import-time wiring, not a call made here
    assert _runtime()._breaker_callback is arming.on_breaker
    _runtime()._breaker_callback(0, (PID,))
    series = counters.STORE.snapshot().get(BARRIER_BREAKER_TRIPS, {})
    assert sum(series.values()) == 1, series
    [key] = series
    assert dict(key)["probe_id"] == PID and dict(key)["merge_rule"] == "lse"
