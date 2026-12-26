"""The readout leaves no text behind (ENH-016 046 FR-046.20; FTASKS 6.4; NC M27).

THE privacy test of the J-Lens readout. Two sentinels, each made only of letters outside hexadecimal (g to z), so a
substring cannot collide with an id or a digest by chance:

* ``PROMPT_SENTINEL`` is a word of the readout's prompt: the tiny model's vocabulary names one id with it, so the
  answer's ``positions[].token`` carries it back;
* ``TOP_SENTINEL`` is a planted top token: the vocabulary entry of the id the fixture unembedding ranks first at
  the sentinel's position (``logit`` type). The ids are unchanged by the renaming, so the model computes the same
  numbers and the answer's ``top_tokens`` carries the sentinel.

The run goes through the LIVE app (``create_app()``) and the REAL ``InferenceService`` (its admission and its queue
span), with every telemetry signal exporting to the in-process OTLP receiver. It makes a served readout, a refused
readout (``JLENS_LAYER_NOT_FITTED``) and a request the schema refuses (422), each carrying the prompt sentinel, then
requires both sentinels IN the served answer (so the scan below is not vacuous) and in NONE of:

* every log record at every level: structlog's events (``capture_logs``, which sees an event whatever the level),
  the standard library's records at DEBUG (``caplog``), and the process's standard output and error (``capfd``);
* the telemetry receiver's raw bytes (spans, logs, metrics), with a lifecycle record planted so the receiver is
  proved to have received something;
* every row of every table in the database (read from ``sqlite_master``, not from the ORM's list);
* every socket emission (a recording server in place of the emitter's).

Controls (recorded in 0xcc/reviews/046_controls_2026-12-09.md): M27 (the readout body logged at DEBUG in the route),
the top tokens logged, the prompt written to the lens row, the prompt in a socket emission, a prompt word as the
model attribute of an allowlisted inference span; each turns this test red. (A span under a name outside the span
allowlist, or a value the model-name pattern refuses, is dropped by the telemetry pipeline itself and never reaches
the receiver: those two variants stay green, by the pipeline's design.)
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
import structlog
import structlog.testing
from sqlalchemy import text as sql
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from miserver import telemetry
from miserver.api.dependencies import get_inference_service
from miserver.core.config import settings
from miserver.services import jlens_mount, jlens_readout, jlens_store
from miserver.services.inference_service import InferenceService
from miserver.sockets.progress import progress_emitter
from miserver.telemetry import allowlist, counters
from tests.support import jlens_mount_fixtures as mf
from tests.support.otlp_stub import OtlpStub
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.weights_fixtures import VOCAB_SIZE

PROMPT_SENTINEL = "qzvkwmrt"
TOP_SENTINEL = "xsplurgv"
#: The word of the plain vocabulary the prompt sentinel replaces (same id, so the model computes the same numbers).
REPLACED = "w11"
READOUT_PROMPT = f"w10 {PROMPT_SENTINEL} w12 w13"
PLAIN_PROMPT = READOUT_PROMPT.replace(PROMPT_SENTINEL, REPLACED)


def _tokenizer(renames: dict[str, str]) -> PreTrainedTokenizerFast:
    """`weights_fixtures.tiny_tokenizer` with some words renamed in place (ids unchanged)."""
    words = ["<unk>", "<s>", "</s>"] + [f"w{i}" for i in range(VOCAB_SIZE - 3)]
    words = [renames.get(w, w) for w in words]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>")


class _RecordingSio:
    """Stands in for the Socket.IO server: every emission, whatever the event, is kept."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, object]] = []

    async def emit(self, event: str, data: object = None, **kwargs: object) -> None:
        self.sent.append((event, data))


def _telemetry_on(endpoint: str) -> None:
    telemetry.configure(settings.model_copy(update={
        "TELEMETRY_TRACES_ENABLED": True, "TELEMETRY_METRICS_ENABLED": True, "TELEMETRY_LOGS_ENABLED": True,
        "TELEMETRY_ENDPOINT": endpoint, "TELEMETRY_ALLOW_PLAINTEXT": True, "TELEMETRY_METRIC_INTERVAL_S": 3600.0,
        "TELEMETRY_RETRY_HORIZON_S": 2.0, "TELEMETRY_EXPORT_TIMEOUT_S": 2.0}))


def _telemetry_off() -> None:
    telemetry.shutdown(0.5)
    telemetry.configure(settings)
    counters.STORE.reset(series_cap=settings.TELEMETRY_SERIES_CAP)
    allowlist.reset_for_tests()


def _leaks(blob: str, sentinel: str) -> list[str]:
    """The sentinel whole, or any substring of 5 or more of its characters, found in `blob` (case folded)."""
    lowered, s = blob.lower(), sentinel.lower()
    return sorted({s[i:j] for i in range(len(s)) for j in range(i + 5, len(s) + 1) if s[i:j] in lowered})


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()
    mf.clear()


@pytest.fixture
def stub():
    s = OtlpStub().start()
    _telemetry_on(s.endpoint)
    yield s
    _telemetry_off()
    s.stop()


@pytest.fixture
async def h(app_db, jroot, tmp_path, monkeypatch, stub):
    loaded = mf.install()
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    case = mf.find_semantic_case(loaded.model, loaded.tokenizer, mf.host_of(p))
    monkeypatch.setattr(jlens_readout, "READOUT_CASES", mf.write_cases(tmp_path / "cases.json", default=case))
    mf.arm_acceptance(monkeypatch, tmp_path / "eval-sets", loaded.model, loaded.tokenizer, mf.host_of(p))
    inference = InferenceService()
    app = app_with_db(app_db, {get_inference_service: lambda: inference})
    sio = _RecordingSio()  # after `create_app()`, which binds the emitter to its own server
    monkeypatch.setattr(progress_emitter, "_sio", sio)
    return SimpleNamespace(app=app, db=app_db, row=row, loaded=loaded, sio=sio, stub=stub, p=p)


def _plant_top_sentinel(h) -> int:
    """The id the fixture unembedding ranks first at the sentinel's position (`logit`, the first fitted layer),
    renamed `TOP_SENTINEL` in the served tokenizer together with the prompt sentinel. Returns that id."""
    ids = jlens_readout.encode(h.loaded.tokenizer, PLAIN_PROMPT, True)
    position = ids.index(h.loaded.tokenizer.convert_tokens_to_ids(REPLACED))
    layer = mf.FITTED[0]
    hidden = jlens_readout.capture(h.loaded.model, ids, [layer])
    from miserver.ml import jlens_lens

    math = jlens_lens.readout_math(lambda x: mf.host_of(h.p)[x], hidden, jlens_lens.final_norm(h.loaded.model),
                                   jlens_lens.unembedding(h.loaded.model), 1, {"logit": [layer]})
    top = int(math["logit"][layer][0][position][0])
    word = h.loaded.tokenizer.convert_ids_to_tokens(top)
    assert word.startswith("w") and word != REPLACED and top not in ids, word
    h.loaded.tokenizer = _tokenizer({REPLACED: PROMPT_SENTINEL, word: TOP_SENTINEL})
    return top


async def _all_rows(db) -> str:
    out = []
    async with db() as session:
        names = [r[0] for r in (await session.execute(
            sql("SELECT name FROM sqlite_master WHERE type = 'table'"))).all()]
        for name in names:
            rows = (await session.execute(sql(f'SELECT * FROM "{name}"'))).all()
            out.append(name + json.dumps([list(r) for r in rows], default=str))
    assert "jlens_lenses" in names and "approval_requests" in names, names
    return "\n".join(out)


async def test_the_readout_text_reaches_the_answer_and_no_other_surface(h, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    logging.getLogger().setLevel(logging.DEBUG)
    with structlog.testing.capture_logs() as events:
        async with client_for(h.app) as c:
            mounted = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={"place_all": True})
            assert mounted.status_code == 200, mounted.text
            _plant_top_sentinel(h)
            served = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": READOUT_PROMPT,
                                                              "types": ["logit", "jacobian"], "top_n": 8})
            refused = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": READOUT_PROMPT,
                                                               "layers": [0], "types": ["jacobian"]})
            invalid = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": READOUT_PROMPT,
                                                               "top_n": 0})
            unmounted = await c.post(f"/api/jlens/lenses/{h.row.id}/unmount")
        await jlens_mount.settle()
        telemetry.emit_lifecycle(None, "import")  # so the receiver is proved to receive
        telemetry.shutdown(5.0)
    assert served.status_code == 200, served.text
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "JLENS_LAYER_NOT_FITTED"
    assert invalid.status_code == 422 and unmounted.status_code == 200

    # The sentinels ARE in the answer: the scan below is not vacuous.
    data = served.json()["data"]
    assert [e["token"] for e in data["positions"]].count(PROMPT_SENTINEL) == 1
    tops = [t for e in data["positions"] for r in e["results"] for layer in r["top_tokens"] for t in layer]
    assert TOP_SENTINEL in tops
    # Every surface was live: events and records were captured, sockets emitted, the receiver received.
    assert any(e.get("event") == "jlens_readout" for e in events)
    assert [event for event, _ in h.sio.sent].count("jlens:changed") >= 2  # mount, unmount
    assert h.stub.wait_for(lambda s: bool(s.raw), 5.0) and h.stub.logs

    out, err = capfd.readouterr()
    surfaces = {
        "structlog events": json.dumps(events, default=str),
        "log records": "\n".join(f"{r.name} {r.getMessage()} {json.dumps(r.__dict__, default=str)}"
                                 for r in caplog.records),
        "stdout": out,
        "stderr": err,
        "telemetry": h.stub.all_bytes().decode("utf-8", "replace"),
        "tables": await _all_rows(h.db),
        "sockets": json.dumps(h.sio.sent, default=str),
    }
    for name, blob in surfaces.items():
        for sentinel in (PROMPT_SENTINEL, TOP_SENTINEL):
            assert not _leaks(blob, sentinel), (name, sentinel, _leaks(blob, sentinel))


#: Every log event a readout may emit, with its EXACT keys (review 046 R1-1). The prompt can leave in an encoded form
#: a text search cannot see: its token ids (`token_ids` is itself an input form) or the ranked ids of the answer. A new
#: key or a new event during a readout fails here and must be reviewed for that.
READOUT_EVENTS: dict[str, set[str]] = {
    "request_queued": {"event", "log_level", "max_pending", "pending"},
    "request_slot_acquired": {"event", "log_level", "pending"},
    "request_slot_released": {"event", "log_level", "pending"},
    "jlens_readout": {"event", "log_level", "lens_id", "sha", "layers", "positions", "duration_ms"},
    "api_error": {"event", "log_level", "error_code", "error_message", "status_code", "path", "method", "details"},
}


def _id_forms(ids: list[int]) -> list[str]:
    """A token-id sequence as a log or a row would spell it."""
    return [", ".join(map(str, ids)), ",".join(map(str, ids)), " ".join(map(str, ids))]


async def test_the_readout_leaves_no_encoded_form_behind(h, capfd):
    """The prompt as token ids (read by text AND sent as `token_ids`) and the answer's ranked ids reach no event,
    record, row, socket or telemetry byte; every event a readout emits carries exactly its known keys."""
    async with client_for(h.app) as c:
        assert (await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={"place_all": True})).status_code == 200
        _plant_top_sentinel(h)
        ids = jlens_readout.encode(h.loaded.tokenizer, READOUT_PROMPT, True)
        assert len(ids) >= 4, ids  # a sequence long enough not to collide with a count or a layer list
        with structlog.testing.capture_logs() as events:
            by_text = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": READOUT_PROMPT,
                                                               "types": ["logit", "jacobian"], "top_n": 8})
            by_ids = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "token_ids": ids,
                                                              "types": ["logit", "jacobian"], "top_n": 8})
            refused = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "token_ids": ids,
                                                               "layers": [0], "types": ["jacobian"]})
        await jlens_mount.settle()
        telemetry.emit_lifecycle(None, "import")
        telemetry.shutdown(5.0)
    assert by_text.status_code == 200 and by_ids.status_code == 200, (by_text.text, by_ids.text)
    assert refused.status_code == 400
    answer = by_ids.json()["data"]
    assert [e["id"] for e in answer["positions"]] == ids  # the encoded prompt IS in the answer
    ranked = [str(t) for e in answer["positions"] for r in e["results"] for t in r["top_tokens"][0]]
    assert TOP_SENTINEL in ranked

    names = [e.get("event") for e in events]
    assert "jlens_readout" in names and "api_error" in names, names
    for event in events:
        allowed = READOUT_EVENTS.get(event.get("event"))
        assert allowed is not None, ("an event no review has read", event.get("event"), sorted(event))
        assert set(event) == allowed, (event.get("event"), sorted(set(event) ^ allowed))

    out, err = capfd.readouterr()
    blobs = {"events": json.dumps(events, default=str), "stdout": out, "stderr": err,
             "telemetry": h.stub.all_bytes().decode("utf-8", "replace"), "tables": await _all_rows(h.db),
             "sockets": json.dumps(h.sio.sent, default=str)}
    for name, blob in blobs.items():
        for form in _id_forms(ids):
            assert form not in blob, (name, form)
        for sentinel in (PROMPT_SENTINEL, TOP_SENTINEL):
            assert not _leaks(blob, sentinel), (name, sentinel)
