"""056 FTASKS 0.5 / 7.2 (FR-056.36): an unarmed server's chat body, headers and stream chunks are byte-identical to the
baseline recorded on the base commit (6c37c89c) before any 056 inference code existed.

Volatile values (completion id, `created`) are normalised; everything else is compared exactly. Recorded once with
`MISERVER_WRITE_BARRIER_BASELINE=1`; never regenerate it to make this test pass.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.support.env_flags import flag
from tests.unit.f25_fixtures import clear_loaded, make_client, make_service, model_row, word_model, word_tokenizer

pytestmark = pytest.mark.usefixtures("app_db")

BASELINE = Path(__file__).resolve().parents[2] / "fixtures" / "barrier" / "unarmed_chat_baseline.json"
BODY = {"model": "tiny", "messages": [{"role": "user", "content": "w1 w2"}], "max_tokens": 3, "temperature": 0.0}
_ID = re.compile(r'"(chatcmpl-|cmpl-)[^"]*"')
_CREATED = re.compile(r'"created": ?\d+')
_KEEP_HEADERS = ("x-millm-steering", "x-millm-model", "content-type")


def _norm(text: str) -> str:
    return _CREATED.sub('"created":0', _ID.sub('"ID"', text))


@pytest.fixture
def client():
    svc = make_service(word_model(), word_tokenizer())
    c, _ = make_client(svc, model_row())
    yield c
    clear_loaded()


def _record(client) -> dict:
    r = client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200, r.text
    s = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert s.status_code == 200, s.text
    return {
        "body": _norm(r.text),
        "headers": {k: r.headers.get(k) for k in _KEEP_HEADERS},
        "stream": _norm(s.text),
    }


def test_unarmed_chat_is_byte_identical_to_the_base_commit(client):
    got = _record(client)
    if flag("WRITE_BARRIER_BASELINE") == "1":
        BASELINE.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(BASELINE.read_text())
    assert got == want
    assert "miserver_barrier" not in got["body"] and "miserver_barrier" not in got["stream"]
    assert "barrier" not in (got["headers"]["x-millm-steering"] or "")
