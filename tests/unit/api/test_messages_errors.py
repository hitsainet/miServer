"""Refusals in the form of the endpoint that gives them (058 FR-058.16 to .18). M-8 to M-11."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from miserver.core.errors import ModelBusyError
from miserver.services.agent_requests.stats import STATS
from tests.support.agent_api import Rig
from tests.unit.f25_fixtures import clear_loaded, model_row

pytestmark = pytest.mark.usefixtures("app_db")
CHAT = "/v1/chat/completions"


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    STATS.clear()
    yield
    clear_loaded()
    STATS.clear()


@pytest.fixture
def rig(monkeypatch):
    return Rig(monkeypatch, "gguf", "a", window=256)


def refused(answer, status: int, kind: str) -> dict:
    assert answer.status_code == status, answer.text
    body = answer.json()
    assert set(body) == {"type", "error", "request_id"} and body["type"] == "error"
    assert set(body["error"]) == {"type", "message"} and body["error"]["type"] == kind
    assert body["request_id"] == answer.headers["request-id"] and body["request_id"].startswith("req_")
    return body["error"]


def counted() -> dict:
    [row] = STATS.snapshot()["endpoints"]
    return {row["requests"]: row["errors"]}


@pytest.mark.parametrize("stream", [True, False])
def test_a_prompt_that_is_too_long_says_so_in_the_words_the_client_looks_for(rig, stream):
    """057 M-10: a stream too is refused before it starts."""
    error = refused(rig.post(messages=[{"role": "user", "content": "long " * 90}], stream=stream), 400,
                    "invalid_request_error")
    assert re.fullmatch(r"prompt is too long: \d+ tokens > \d+ maximum", error["message"])
    assert counted() == {1: {"agent_prompt_too_long": 1}}


def test_another_model(rig):
    assert "'other' is not loaded" in refused(rig.post(model="other"), 404, "not_found_error")["message"]
    assert counted() == {1: {"agent_model_unknown": 1}}


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_no_model_tells_the_client_not_to_wait(rig, path):
    clear_loaded()
    answer = rig.post(path)
    refused(answer, 503, "api_error")
    assert answer.headers["x-should-retry"] == "false" and "retry-after" not in answer.headers
    assert bool(STATS.snapshot()["endpoints"]) is (path == "/v1/messages")


def test_busy_is_529_with_whole_seconds(rig, monkeypatch):
    monkeypatch.setattr(type(rig.service.request_queue), "pending_count", property(lambda q: q.max_pending))
    answer = rig.post()
    refused(answer, 529, "overloaded_error")
    assert int(answer.headers["retry-after"]) >= 1 and counted() == {1: {"queue_full": 1}}


@pytest.mark.parametrize("stream", [True, False])
def test_a_failure_after_the_start(rig, monkeypatch, stream):
    async def busy(self, request, *, client=None):
        raise ModelBusyError("Loaded again. Send it again.")
        yield

    monkeypatch.setattr(type(rig.service), "stream_chat_completion", busy)
    answer = rig.post(stream=stream)
    if stream:
        assert answer.status_code == 200 and answer.text.rstrip().endswith(
            '{"type": "error", "error": {"type": "overloaded_error", "message": "Loaded again. Send it again."}}')
    else:
        refused(answer, 529, "overloaded_error")
        assert int(answer.headers["retry-after"]) >= 1
    assert counted() == {1: {"model_busy": 1}}


def test_a_body_that_is_not_valid(rig):
    assert "max_tokens" in refused(rig.post(max_tokens=0), 400, "invalid_request_error")["message"]
    answer = rig.client.post("/v1/messages", content=b"{", headers={"content-type": "application/json"})
    refused(answer, 400, "invalid_request_error")
    assert counted() == {2: {"invalid_parameter": 2}}


def test_a_field_that_is_not_served_and_a_block_that_is_not_known(rig):
    assert "'top_k'" in refused(rig.post(top_k=5), 400, "invalid_request_error")["message"]
    error = refused(rig.post(messages=[{"role": "user", "content": [{"type": "audio"}]}]), 400, "invalid_request_error")
    assert "'audio'" in error["message"] and "messages.0.content.0" in error["message"]


def test_a_model_that_writes_no_text(rig):
    row = model_row(gguf_files=["m.gguf"])
    row.architecture = "feature-extraction"
    rig.models.get_model.return_value = row
    assert "cannot produce text" in refused(rig.post(), 400, "invalid_request_error")["message"]


def test_a_path_or_method_that_does_not_exist(rig):
    refused(rig.client.get("/v1/messages"), 405, "invalid_request_error")
    refused(rig.client.post("/v1/messages/batches", json={}), 404, "not_found_error")
    assert STATS.snapshot()["endpoints"] == []


def test_an_unexpected_failure_keeps_its_text_to_itself(rig):
    rig.models.get_model.side_effect = RuntimeError("SECRET")
    client = TestClient(rig.client.app, raise_server_exceptions=False)
    answer = client.post("/v1/messages", json={"model": "tiny", "messages": [{"role": "user", "content": "Hi"}]})
    error = refused(answer, 500, "api_error")
    assert "SECRET" not in answer.text and "error id" in error["message"]


def test_chat_keeps_its_own_form(rig):
    for answer in (rig.post(CHAT, max_tokens=0), rig.post(CHAT, seed=1, top_logprobs=3, logprobs=True)):
        assert answer.status_code == 400 and answer.json()["error"]["code"] and "request_id" not in answer.json()
    assert rig.client.get(CHAT).json() == {"detail": "Method Not Allowed"}
    assert rig.client.post("/v1/messagesfoo", json={}).json() == {"detail": "Not Found"}
