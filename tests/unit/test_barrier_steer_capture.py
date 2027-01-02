"""056 D38: operator-enabled capture of steered text (FTASKS 6.8, 7.7, 7.8; FPRD FR-056.55–FR-056.61).

Mandatory tests: T-CAP-1 (the sentinel never leaves through anything but the capture row), T-CAP-2 (defaults → zero
rows), T-CAP-3 (retention: one pass, and the REAL lifespan's `probe-retention` task), T-CAP-5 (frozen clock across
UNTIL). T-CAP-4 (agent write → one `guard_setting_write` row) is the platform agent's (`runtime_settings.py`).

Through the REAL app (the 038 harness, foreign keys ON) with a real probe row (the capture's foreign key) armed as a
monitor, and that id armed as a steering barrier in the runtime; the barrier hook is the recorder of
`tests/support/barrier_rig.py`, folding into the REAL ledger.

Negative controls: `<scratch>/miServer-056-inference/controls.md` (M49–M53, M55, M56).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import func, select

from miserver.core.config import settings
from miserver.db.models.barrier_steer_capture import BarrierSteerCapture
from miserver.services import barrier_steer_capture as capmod
from tests.support import barrier_rig as bs
from tests.support import capture_pre038_goldens as cap
from tests.unit.batch_fixtures import batch_db  # noqa: F401 - fixture
from tests.unit.telemetry.conftest import stub, telemetry_on  # noqa: F401 - fixtures

pytestmark = pytest.mark.usefixtures("barrier_counts_in_memory")

SENTINEL = "ZQX-SENTINEL-7781"
T0 = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    bs.reset()
    bs.install()
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [])
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_UNTIL", None)
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_RETENTION_DAYS", 7)
    yield
    bs.reset()


def _runtime():
    from miserver.services.barrier_steer_runtime import RUNTIME

    return RUNTIME


async def _setup(h, *, monitor: bool = True) -> str:
    """A real probe row (the capture's foreign key), armed as a monitor unless `monitor` is False; its id armed as a
    steering barrier."""
    if monitor:
        [row] = await h.arm([cap.ALPHA])
    else:
        from miserver.db.repositories.probe_repository import ProbeRepository
        from miserver.services.probe_service import ProbeService

        async with h.factory() as session:
            row = await ProbeService(ProbeRepository(session)).import_definition(
                cap._definition(cap.ALPHA), raw_bytes=1, on_conflict="rename", origin="file")
    bs.arm(row.id)
    return row.id


async def _rows(h) -> list[dict]:
    async with h.factory() as s:
        return await capmod.list_captures(s, limit=200)


def _body(content: str = f"w1 {SENTINEL} w2", **over) -> dict:
    return {**cap.BODY, "messages": [{"role": "user", "content": content}], "max_tokens": 6, **over}


# ── FR-056.55: the decision ────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("listed,boxed,expect", [
    (False, False, None), (True, False, "barrier"), (False, True, "time_box"), (True, True, "barrier")])
def test_capture_decision_four_ways(monkeypatch, listed, boxed, expect):
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", ["p1"] if listed else [])
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_UNTIL", T0 + timedelta(hours=1) if boxed else None)
    assert capmod.decide(["p1"], T0).get("p1") == expect
    assert capmod.capture_active(["p1"], T0) == (frozenset({"p1"}) if expect else frozenset())


async def test_the_decision_is_read_once_per_request_at_admission(monkeypatch):
    calls = []
    real = capmod.decide

    def spy(ids, now):
        calls.append(tuple(ids))
        return real(ids, now)

    monkeypatch.setattr(capmod, "decide", spy)
    async with cap.Harness() as h:
        pid = await _setup(h)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [pid])
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        assert h.post_chat(_body(), {}).status_code == 200
        hook.remove()
    assert calls == [(pid,)]


async def test_out_of_scope_is_never_captured(monkeypatch):
    """FR-056.55: out of scope, the capture decision is not even taken (nothing pending), whatever the settings."""
    calls = []
    real = capmod.decide
    monkeypatch.setattr(capmod, "decide", lambda ids, now: calls.append(tuple(ids)) or real(ids, now))
    async with cap.Harness() as h:
        pid = await _setup(h)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [pid])
        bs.SCOPE.value = False
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        assert h.post_chat(_body(), {}).status_code == 200
        hook.remove()
        assert await _rows(h) == []
    assert calls == []


# ── T-CAP-2 (FR-056.56): off by default ───────────────────────────────────────────────────────────────────

async def test_t_cap_2_defaults_write_nothing():
    """M50 (`capture_active` ignores the settings) → a row appears → red."""
    async with cap.Harness() as h:
        await _setup(h)
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        r = h.post_chat(_body(), {})
        h.stream_chat(_body(), {})
        hook.remove()
        assert r.json()["miserver_barrier"]["steered"] == 2, "the decode was not steered: the check proves nothing"
        async with h.factory() as s:
            assert (await s.execute(select(func.count()).select_from(BarrierSteerCapture))).scalar_one() == 0


# ── FR-056.58: what a row holds; stream and non-stream write the same row ──────────────────────────────────

async def test_a_captured_decode_writes_one_row_and_the_stream_writes_the_same(monkeypatch):
    async with cap.Harness() as h:
        pid = await _setup(h)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [pid])
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        r = h.post_chat(_body(), {})
        text = h.stream_chat(_body(), {})
        hook.remove()
        rows = await _rows(h)
    reply = r.json()["choices"][0]["message"]["content"]
    streamed = "".join(json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                       for line in text.splitlines() if line.startswith("data: {") and '"delta"' in line)
    assert len(rows) == 2
    new, old = rows  # newest first
    assert old["probe_id"] == pid and old["captured_under"] == "barrier" and old["layer"] == 0
    assert old["violated_positions"] == [2, 4] and old["steered"] == 2 and old["evaluated"] >= 5
    assert json.loads(old["prompt"]) == [{"role": "user", "content": f"w1 {SENTINEL} w2"}]
    assert old["reply"] == reply and new["reply"] == streamed == reply
    keep = ("probe_id", "captured_under", "layer", "alpha", "prompt", "reply", "violated_positions", "evaluated",
            "steered")
    assert {k: new[k] for k in keep} == {k: old[k] for k in keep}


async def test_no_violation_writes_nothing(monkeypatch):
    async with cap.Harness() as h:
        pid = await _setup(h)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [pid])
        hook = bs.FakeBarrierHook(h.model, 0, violate=())
        assert h.post_chat(_body(), {}).status_code == 200
        hook.remove()
        assert await _rows(h) == []


# ── T-CAP-5 (FR-056.57): the time box lapses on its own ──────────────────────────────────────────────────────

async def test_t_cap_5_frozen_clock_across_until(monkeypatch):
    """M55 (the `now < UNTIL` comparison removed) → the second request still writes → red."""
    async with cap.Harness() as h:
        await _setup(h)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_UNTIL", T0 + timedelta(hours=1))
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        monkeypatch.setattr(capmod, "_now", lambda: T0 + timedelta(minutes=59))
        assert h.post_chat(_body(), {}).status_code == 200
        first = await _rows(h)
        monkeypatch.setattr(capmod, "_now", lambda: T0 + timedelta(minutes=61))
        assert h.post_chat(_body(), {}).status_code == 200
        second = await _rows(h)
        hook.remove()
    assert len(first) == 1 and first[0]["captured_under"] == "time_box"
    assert len(second) == 1
    assert T0 + timedelta(hours=1) == settings.BARRIER_STEER_CAPTURE_UNTIL  # lapsed, never rewritten


# ── T-CAP-1 (FR-056.60): the text never leaves through anything else ─────────────────────────────────────────

def _forms(text: str) -> list[str]:
    raw = text.encode()
    return [text, base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode(),
            base64.b64encode(raw).decode().rstrip("="), json.dumps(text)[1:-1],
            "".join(f"\\u{ord(c):04x}" for c in text)]


class _SioRecorder:
    def __init__(self) -> None:
        self.sent: list = []

    async def emit(self, event, data=None, **kw):
        self.sent.append((event, data, kw))


#: The read routes a client polls (`GET /api/probes/steering` joins at merge: the platform agent's route).
GET_SURFACES = ("/api/probes/status", "/api/probes/events", "/api/sensing/status", "/api/jlens/status",
                "/api/probes", "/api/probes/steering")
#: FR-056.59: the ONE reader of captured text (positive control: it must carry the sentinel).
CAPTURES_ROUTE = "/api/probes/steering/captures"


async def test_t_cap_1_the_sentinel_is_only_in_the_capture_row(monkeypatch, caplog, stub, telemetry_on):  # noqa: F811
    """M49 (the capture's prompt added to the `probe:results` payload) and M56 (the writer logs the reply at DEBUG)
    → each red. Socket sends (every event), logs at DEBUG for every logger, the exported telemetry, the result
    payloads, the steering header, the body object and the read routes, in plain, base64 (std, URL-safe, unpadded)
    and JSON-escaped form; zero hits, while the capture row holds the sentinel."""
    from miserver.sockets.progress import progress_emitter
    from tests.unit.telemetry.conftest import flush

    caplog.set_level(logging.DEBUG)
    sio = _SioRecorder()
    monkeypatch.setattr(progress_emitter, "_sio", sio)
    telemetry_on()
    async with cap.Harness() as h:
        # No monitor armed: a monitor's own decoded context (`GET /api/probes/events/{id}`, Feature 24) is its
        # documented text surface, not the capture's.
        pid = await _setup(h, monitor=False)
        monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [pid])
        hook = bs.FakeBarrierHook(h.model, 0, violate=(2, 4))
        r = h.post_chat(_body(), {})
        stream = h.stream_chat(_body(), {})
        hook.remove()
        reads = {}
        for path in GET_SURFACES:
            resp = h.client.get(path)
            assert resp.status_code == 200, (path, resp.text)
            reads[path] = resp.text
        captured = h.client.get(CAPTURES_ROUTE).json()["data"]["captures"]
        events = json.loads(reads["/api/probes/events"]).get("data") or []
        if isinstance(events, dict):
            events = events.get("events") or events.get("items") or []
        for ev in events:
            reads[f"event {ev.get('id')}"] = h.client.get(f"/api/probes/events/{ev.get('id')}").text
        rows = await _rows(h)
        await asyncio.sleep(0)
        socket = json.dumps(h.socket_messages) + json.dumps([(e, d) for e, d, _ in sio.sent], default=str)
    flush()
    reply = r.json()["choices"][0]["message"]["content"]
    # Positive controls: the capture ran and holds the text; the scanned surfaces carry the request.
    assert len(rows) == 2 and SENTINEL in rows[0]["prompt"] and rows[1]["reply"] == reply
    # ... and its one reader returns it (newest first: the stream's row, then the chat's)
    assert len(captured) == 2 and all(SENTINEL in c["prompt"] for c in captured)
    assert reply in [c["reply"] for c in captured]
    assert pid in socket and pid.encode() in stub.all_bytes()
    body = r.json()
    surfaces = {
        "socket": socket,
        # Every logger at DEBUG but `aiosqlite`: the TEST database's driver logs each statement's parameters at DEBUG
        # (production runs asyncpg, which does not); the production engine's own echo hides them (below).
        "logs": json.dumps([[rec.name, rec.getMessage(), str(rec.args)] for rec in caplog.records
                            if not rec.name.startswith("aiosqlite")]),
        "telemetry": stub.all_bytes().decode("latin-1"),
        "steering_header": r.headers["X-miLLM-Steering"],
        "verdicts_header": r.headers.get("X-miLLM-Probe-Verdicts", ""),
        "body_object": json.dumps(body["miserver_barrier"]),
        "result_payloads": json.dumps(body.get("millm_probe_verdicts")),
        "stream_extension_chunks": "".join(line for line in stream.splitlines()
                                           if "millm_steering" in line or "millm_probe_verdicts" in line),
        **{f"GET {k}": v for k, v in reads.items()},
    }
    for secret in (SENTINEL, reply):
        for name, text in surfaces.items():
            for form in _forms(secret):
                assert form not in text, f"{secret!r} as {form!r} leaked through {name}"


def test_no_broadcasting_exporting_or_telemetry_module_holds_the_capture():
    """FTDD §6.12: the capture model and its reader are reachable from no module that broadcasts, exports or records
    telemetry — read from the LIVE module objects (every global of each), not their source."""
    import importlib
    import types

    banned = {id(BarrierSteerCapture), id(capmod), id(capmod.list_captures), id(capmod.write_captures)}
    names = ["miserver.sockets.progress", "miserver.services.probe_event_service", "miserver.services.probe_result",
             "miserver.services.barrier_steer_results", "miserver.api.provenance", "miserver.telemetry",
             "miserver.telemetry.counters", "miserver.telemetry.allowlist", "miserver.telemetry.pipeline",
             "miserver.services.jlens_results", "miserver.api.schemas.probe_result"]
    for name in names:
        mod = importlib.import_module(name)
        for attr, value in vars(mod).items():
            assert id(value) not in banned, f"{name}.{attr} holds the capture"
            if isinstance(value, types.ModuleType):
                assert value.__name__ not in ("miserver.services.barrier_steer_capture",
                                              "miserver.db.models.barrier_steer_capture"), f"{name}.{attr}"


# ── T-CAP-3 (FR-056.61): retention ─────────────────────────────────────────────────────────────────────────

async def _probe_row(factory) -> str:
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.services.probe_service import ProbeService
    from tests.unit.probe_fixtures import probe_definition

    async with factory() as db:
        row = await ProbeService(ProbeRepository(db)).import_definition(
            probe_definition(), raw_bytes=1, on_conflict="fail", origin="file")
        return row.id


def _capture(pid: str, created: datetime) -> BarrierSteerCapture:
    return BarrierSteerCapture(probe_id=pid, request_id="r", captured_under="barrier", layer=0, alpha=0.05,
                               prompt=SENTINEL, reply="x", violated_positions=[1], evaluated=3, steered=1,
                               created_at=created)


@pytest.mark.parametrize("days,survivors", [(7, ["1d"]), (10, ["1d", "8d"])])
async def test_t_cap_3a_one_pass_removes_only_the_aged_row(batch_db, monkeypatch, days, survivors):  # noqa: F811
    """M51 (the prune call removed from `run_retention_pass`) and M53 (the age comparison inverted) → red."""
    from miserver.services import probe_sessions

    monkeypatch.setattr(probe_sessions, "_now", lambda: T0)
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_RETENTION_DAYS", days)
    pid = await _probe_row(batch_db)
    async with batch_db() as db:
        db.add_all([_capture(pid, T0 - timedelta(days=8)), _capture(pid, T0 - timedelta(days=1))])
        await db.commit()
        db.expunge_all()
    async with batch_db() as db:
        removed = await probe_sessions.run_retention_pass(db)
    async with batch_db() as db:
        left = (await db.execute(select(BarrierSteerCapture.created_at))).scalars().all()
    ages = sorted(f"{(T0 - (c if c.tzinfo else c.replace(tzinfo=UTC))).days}d" for c in left)
    assert ages == sorted(survivors)
    assert removed["barrier_captures"] == 2 - len(survivors)


async def test_t_cap_3b_the_real_lifespan_purges_an_aged_row(monkeypatch, batch_db):  # noqa: F811
    """M52 (`asyncio.create_task(probe_retention_loop(), …)` removed from the lifespan) → red. No patched loop: the
    real `probe_retention_loop` and the real `run_retention_pass` against the test database."""
    import miserver.db.base as db_base
    import miserver.main as main

    monkeypatch.setattr(db_base, "async_session_factory", batch_db)
    monkeypatch.setattr(main, "start_batch_api", AsyncMock())
    monkeypatch.setattr(main, "stop_batch_api", AsyncMock())
    monkeypatch.setattr(main, "disarm_probes_on_startup", AsyncMock(return_value=[]))
    monkeypatch.setattr(main.settings, "AUTO_LOAD_MODEL", None, raising=False)
    monkeypatch.setattr(main, "setup_logging", lambda: None)
    pid = await _probe_row(batch_db)
    async with batch_db() as db:
        db.add(_capture(pid, datetime.now(UTC) - timedelta(days=30)))
        await db.commit()

    async def count() -> int:
        async with batch_db() as db:
            return (await db.execute(select(func.count()).select_from(BarrierSteerCapture))).scalar_one()

    assert await count() == 1
    async with main.lifespan(MagicMock()):
        assert [t for t in asyncio.all_tasks() if t.get_name() == "probe-retention" and not t.done()]
        for _ in range(100):
            if await count() == 0:
                break
            await asyncio.sleep(0.05)
        assert await count() == 0


def test_the_production_engine_never_logs_bound_parameters():
    """FR-056.60: with `DEBUG` on, SQLAlchemy's echo logs each statement; `hide_parameters` keeps the captured text
    (and every other stored user text) out of those records."""
    import subprocess
    import sys

    # The test session rebinds `db_base.engine` to a sandbox (`session_factory_guard`); read the production engine
    # as the app builds it, in a fresh interpreter (no connection is made).
    out = subprocess.run([sys.executable, "-c", "import miserver.db.base as b; "
                          "print(b.engine.sync_engine.hide_parameters, b.engine.sync_engine.echo)"],
                         capture_output=True, text=True, check=True, env={**__import__("os").environ, "DEBUG": "true"})
    assert out.stdout.split()[-2:] == ["True", "True"], out.stdout


# ── review 2026-12-28 MEDIUM-1: one capture write per request; no decision carries over ──────────────────────────


def _recording_writes(monkeypatch):
    from types import SimpleNamespace

    from miserver.services import barrier_steer_results

    member = SimpleNamespace(violated=1, violated_positions=(3,), probe_ids=("pr_a",), layer=2, alpha=0.1,
                             evaluated=4, steered=1)
    monkeypatch.setattr(barrier_steer_results, "snapshot_now", lambda: SimpleNamespace(members=(member,)))
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", ["pr_a"])
    calls: list[dict] = []

    async def _write(snapshot, prompt_text, reply_text, *, request_id=None, decided=None, session_factory=None):
        calls.append({"prompt": prompt_text, "request_id": request_id, "decided": dict(decided or {})})
        return 1 if decided else 0

    monkeypatch.setattr(capmod, "write_captures", _write)
    return calls


@pytest.mark.asyncio
async def test_two_finishes_after_one_begin_write_the_text_once(monkeypatch):
    from types import SimpleNamespace

    calls = _recording_writes(monkeypatch)
    capmod.begin(SimpleNamespace(prompt=SENTINEL), ["pr_a"], request_id="req-1")
    assert capmod.pending()
    first = await capmod.finish(reply_text="r")
    assert not capmod.pending()
    second = await capmod.finish(reply_text="r", request_id="req-other")
    assert (first, second) == (1, 0)
    assert [c for c in calls if c["decided"]] == [
        {"prompt": SENTINEL, "request_id": "req-1", "decided": {"pr_a": "barrier"}}]
    assert calls[1] == {"prompt": "", "request_id": "req-other", "decided": {}}


@pytest.mark.asyncio
async def test_a_decision_does_not_carry_into_the_next_request(monkeypatch):
    from types import SimpleNamespace

    calls = _recording_writes(monkeypatch)
    capmod.begin(SimpleNamespace(prompt=SENTINEL), ["pr_a"], request_id="req-1")
    capmod.begin(SimpleNamespace(prompt="next"), [], request_id="req-2")  # nothing armed in scope
    assert not capmod.pending()
    assert await capmod.finish(reply_text="r") == 0
    assert len(calls) == 1 and calls[0]["decided"] == {} and SENTINEL not in calls[0]["prompt"]


# ── review LOW-3: the service caps the list itself (not only the route's Query(le=200)) ──────────────────────────


@pytest.mark.asyncio
async def test_list_captures_caps_the_limit_in_the_service():
    from unittest.mock import MagicMock

    seen: list = []

    class _Session:
        async def execute(self, q):  # noqa: ANN001, ANN202
            seen.append(q)
            result = MagicMock()
            result.scalars.return_value.all.return_value = []
            return result

    assert await capmod.list_captures(_Session(), limit=10_000) == []
    (q,) = seen
    assert q._limit_clause.value == capmod.MAX_LIST == 200


# ── review LOW-4: a batched request (several prompts) is not captured ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_batched_request_is_not_captured_and_a_single_one_is(monkeypatch):
    from types import SimpleNamespace

    calls = _recording_writes(monkeypatch)
    capmod.begin(SimpleNamespace(prompt=[SENTINEL, "two"]), ["pr_a"], request_id="req-b")
    assert await capmod.finish(reply_text="r", n_rows=2) == 0 and not capmod.pending()
    capmod.begin(SimpleNamespace(prompt=SENTINEL), ["pr_a"], request_id="req-s")
    assert await capmod.finish(reply_text="r", n_rows=1) == 1
    assert [c["decided"] for c in calls] == [{}, {"pr_a": "barrier"}]


@pytest.mark.asyncio
async def test_the_record_site_passes_the_row_count_to_the_capture(monkeypatch):
    """The wiring: `_record_probe_shielded` hands `n_choices` to `finish` as `n_rows` (payload and call count)."""
    from types import SimpleNamespace

    from miserver.services.inference.probes import ProbeSensingMixin
    from miserver.services import jlens_results

    seen: list[dict] = []

    async def _done():
        return 0

    def _finish(**kw):
        seen.append(kw)
        return _done()

    class _Stop(Exception):
        pass

    def _stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(capmod, "pending", lambda: True)
    monkeypatch.setattr(capmod, "finish", _finish)
    monkeypatch.setattr(jlens_results, "build_without_context", _stop)
    fake = SimpleNamespace(_probe_request_id=lambda: "req-9", _spawn_tracked=lambda coro: asyncio.ensure_future(coro))
    with pytest.raises(_Stop):
        await ProbeSensingMixin._record_probe_shielded(fake, None, None, full_ids=None, reply_text="r", n_choices=3)
    assert seen == [{"request_id": "req-9", "reply_text": "r", "n_rows": 3}]
