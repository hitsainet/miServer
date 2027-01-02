"""`/v1/messages` and its token count through the real application, on both engines (058). M-1, M-6, M-7, M-12."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
import structlog

from miserver.api.routes.agents.errors import is_anthropic_route
from miserver.core.config import settings
from miserver.services.agent_requests.stats import STATS
from tests.support.agent_api import ENGINES, TOOL, Rig, calls, recorded, says
from tests.support.anthropic_order import check, parse
from tests.unit.f25_fixtures import clear_loaded

pytestmark = pytest.mark.usefixtures("app_db")
COUNT = "/v1/messages/count_tokens"
RECORDED = recorded("claude-code")


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    STATS.clear()
    yield
    clear_loaded()
    STATS.clear()


def content(message: dict) -> list[dict]:
    return [{k: v for k, v in block.items() if k != "id"} for block in message["content"]]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name, body", RECORDED, ids=[n for n, _ in RECORDED])
def test_a_recorded_request_is_answered_the_same_way_streamed_and_whole(monkeypatch, engine, name, body):
    rig = Rig(monkeypatch, engine, *calls(engine, "Bash", command="echo hi", description="say hi") * 2)
    counted = rig.client.post(COUNT, json={k: v for k, v in body.items() if k not in ("stream", "max_tokens")})
    streamed = rig.client.post("/v1/messages?beta=true", json=body, headers={"anthropic-beta": "anything-2030"})
    assert streamed.status_code == 200, streamed.text
    events = parse(streamed.text)
    check(events)
    answer = rig.client.post("/v1/messages", json={**body, "stream": False})
    assert answer.status_code == 200, answer.text
    message = answer.json()
    # The last request of a session holds the same answer, so both forms are compared through one collector.
    called = [e["content_block"]["name"] for e in events if e["type"] == "content_block_start"
             and e["content_block"]["type"] == "tool_use"]
    assert called == ["Bash"] and [b["type"] for b in content(message)][-1] == "tool_use"
    assert content(message)[-1]["input"] == {"command": "echo hi", "description": "say hi"}
    assert message["stop_reason"] == "tool_use" and message["miserver"]["backend"]
    tokens = events[0]["message"]["usage"]["input_tokens"]
    assert counted.json() == {"input_tokens": tokens} and message["usage"]["input_tokens"] == tokens  # M-12
    assert "metadata" in streamed.headers["X-miLLM-Ignored-Fields"]
    assert rig.models.load_model_and_wait.call_count == 0
    assert STATS.snapshot()["endpoints"] == [{"endpoint": "messages", "requests": 2, "errors": {}}]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_clients_note_about_itself_does_not_change_the_prompt(monkeypatch, engine):
    rig = Rig(monkeypatch, engine, "a", "b")
    for version in "12":
        note = {"type": "text", "text": f"x-anthropic-billing-header: v={version}"}
        assert rig.post(system=[note, {"type": "text", "text": "Rules"}], max_tokens=5).status_code == 200
    first, second = rig.prompts()
    assert first == second and "Rules" in first


@pytest.mark.parametrize("engine", ENGINES)
def test_a_long_tool_name_is_the_clients_own_in_the_answer(monkeypatch, engine):
    long = "mcp__inventory__" + "x" * 90
    from miserver.services.agent_requests.tools import shown_name

    rig = Rig(monkeypatch, engine, *calls(engine, shown_name(long), text="hi"))
    message = rig.post(tools=[{**TOOL, "name": long}]).json()
    assert content(message)[-1] == {"type": "tool_use", "name": long, "input": {"text": "hi"}}


# --- tool search -----------------------------------------------------------------------------

SEARCH = {"name": "ToolSearch", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}
DEFERRED = {**TOOL, "defer_loading": True}
ASK = {"role": "user", "content": "Write hi"}
SEARCHED = [ASK, {"role": "assistant", "content": [
    {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {"query": "write"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
        {"type": "tool_reference", "tool_name": "Write"}, {"type": "tool_reference", "tool_name": "Gone"}]}]}]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_deferred_tool_is_hidden_until_a_result_refers_to_it(monkeypatch, engine):
    script = calls(engine, "Write", text="hi")
    hidden = Rig(monkeypatch, engine, *script)
    before = hidden.post(tools=[SEARCH, DEFERRED], messages=[ASK]).json()
    first = hidden.prompts()[0]
    if engine == "transformers":  # no grammar: the model wrote a call of a tool it was not offered. M-6
        assert all(b["type"] != "tool_use" for b in before["content"])
    clear_loaded()
    loaded = Rig(monkeypatch, engine, *script)
    after = loaded.post(tools=[SEARCH, DEFERRED], messages=SEARCHED).json()
    assert content(after)[-1] == {"type": "tool_use", "name": "Write", "input": {"text": "hi"}}
    second = loaded.prompts()[0]
    shared = first[:first.index("Write hi")]
    assert "Write text." not in first and second.startswith(shared)  # M-7: the start is still the same
    assert second[len(shared):].count("Write text.") == 1 and "Tool Gone is not available." in second


@pytest.mark.parametrize("engine", ENGINES)
def test_only_hidden_tools_are_refused(monkeypatch, engine):
    answer = Rig(monkeypatch, engine, "a").post(tools=[DEFERRED])
    assert answer.status_code == 400 and "still to be loaded" in answer.json()["error"]["message"]


# --- settings --------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_stop_sequence_ends_the_answer_and_is_named(monkeypatch, engine, stream):
    answer = Rig(monkeypatch, engine, *says(engine, "one END two")).post(stop_sequences=["END"], stream=stream, max_tokens=50)
    assert answer.status_code == 200, answer.text
    if stream:
        events = parse(answer.text)
        text = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
        ending = next(e["delta"] for e in events if e["type"] == "message_delta")
    else:
        ending = answer.json()
        text = ending["content"][-1]["text"]
    assert text.strip() == "one" and (ending["stop_reason"], ending["stop_sequence"]) == ("stop_sequence", "END")


def test_llama_cpp_is_not_given_the_stop_string(monkeypatch):
    """It would cut the text itself and report the model's own end: the client could not be told which."""
    rig = Rig(monkeypatch, "gguf", *says("gguf", "one END two"))
    given, real = [], rig.llama.create_completion
    monkeypatch.setattr(rig.llama, "create_completion", lambda *a, **k: given.append(k) or real(*a, **k))
    assert rig.post(stop_sequences=["END"], max_tokens=50).json()["stop_sequence"] == "END"
    assert given and not [k for k in given if k.get("stop")]


@pytest.mark.parametrize("engine", ENGINES)
def test_stop_sequences_with_tools_are_refused(monkeypatch, engine):
    """One inside a call's arguments would end the call there, and half of it would be sent as text."""
    rig = Rig(monkeypatch, engine, "a")
    refused = rig.post(stop_sequences=["END"], tools=[TOOL])
    assert refused.status_code == 400 and "stop_sequences" in refused.json()["error"]["message"]
    assert rig.post(stop_sequences=["END"], tools=[TOOL], tool_choice={"type": "none"}, max_tokens=5).status_code == 200


def test_an_output_limit_that_does_not_fit_is_reported_and_strict_mode_refuses_it(monkeypatch):
    rig = Rig(monkeypatch, "gguf", "a", window=8192)
    answer = rig.post(max_tokens=32000)
    assert answer.headers["X-miLLM-Ignored-Fields"] == '"max_tokens"'
    assert answer.json()["miserver"]["ignored_fields"] == '"max_tokens"'
    strict = rig.post(max_tokens=32000, headers={"X-miLLM-Strict": "true"})
    assert strict.status_code == 400 and "max_tokens" in strict.json()["error"]["message"]


def test_a_name_the_operator_mapped_means_the_loaded_model(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_MODEL_NAMES", ["claude-x"])
    rig = Rig(monkeypatch, "gguf", "a")
    assert rig.post(model="claude-x").json()["model"] == "tiny"
    assert rig.post(model="claude-y").status_code == 404 and rig.models.load_model_and_wait.call_count == 0


def test_credentials_and_metadata_reach_no_log(monkeypatch):
    rig = Rig(monkeypatch, "gguf", "a")
    with structlog.testing.capture_logs() as logs:
        rig.post(metadata={"user_id": "MARKER"}, headers={
            "x-api-key": "MARKER", "authorization": "Bearer MARKER", "anthropic-beta": "MARKER"})
        rig.post(metadata={"user_id": "MARKER"}, top_k=1, headers={"x-api-key": "MARKER"})
    assert logs and "MARKER" not in repr(logs)


# --- counting --------------------------------------------------------------------------------


def test_counting_builds_no_grammar_takes_no_slot_and_answers_for_a_prompt_that_is_too_long(monkeypatch):
    rig = Rig(monkeypatch, "gguf", window=64)
    built, build = [], type(rig.service)._llamacpp_call_grammar
    monkeypatch.setattr(type(rig.service), "_llamacpp_call_grammar",
                        lambda *a, **k: built.append(1) or build(*a, **k))
    # A tool's first sight builds its grammar once, to learn whether it can be offered at all. That is remembered.
    assert rig.post(COUNT, tools=[TOOL]).status_code == 200 and len(built) <= 1
    built.clear()
    counted = rig.post(COUNT, messages=[{"role": "user", "content": "long " * 100}], tools=[TOOL])
    assert counted.status_code == 200 and counted.json()["input_tokens"] > 500
    assert rig.llama.records == [] and built == [] and rig.service.request_queue.pending_count == 0
    too_long = rig.post(messages=[{"role": "user", "content": "long " * 100}])
    assert too_long.status_code == 400


def test_counting_while_a_request_generates(monkeypatch):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "x" * 1500))
    alone = rig.post(COUNT).json()
    answers = []
    thread = threading.Thread(target=lambda: answers.append(rig.post(max_tokens=2000)))
    thread.start()
    assert rig.llama.started.wait(5) or rig.llama.records
    counts = [rig.post(COUNT).json() for _ in range(20)]
    thread.join(30)
    assert counts == [alone] * 20 and answers[0].json()["content"][-1]["text"].strip() == "x" * 1500


# --- leaving ---------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [True, False])
def test_a_client_that_leaves_stops_the_model(monkeypatch, stream):
    """A real server and a real socket: the test client never disconnects part-way."""
    import socket

    import uvicorn

    rig = Rig(monkeypatch, "gguf", "forever", "next")
    server = uvicorn.Server(uvicorn.Config(rig.client.app, port=0, log_level="error", lifespan="off"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    try:
        until(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        body = json.dumps({"model": "tiny", "messages": [ASK], "max_tokens": 5000, "stream": stream}).encode()
        with socket.create_connection(("127.0.0.1", port)) as s:
            s.sendall(b"POST /v1/messages HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: "
                      + str(len(body)).encode() + b"\r\n\r\n" + body)
            assert rig.llama.started.wait(10)
        until(lambda: rig.llama.records[0]["ended_at"] is not None)
        assert not rig.llama.records[0]["capped"]
        until(lambda: rig.service.request_queue.pending_count == 0)
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_events_are_closed_before_the_response_ends():
    """Held by this test, the events are out of the garbage collector's reach: only the response can close them."""
    from miserver.api.routes.agents.client import EventStream

    closed = []

    async def events():
        try:
            while True:
                yield "event: ping\n\n"
        finally:
            closed.append(True)

    async def gone(message):
        if message["type"] == "http.response.body":
            raise OSError("the client left")

    async def run():
        lines = events()
        with pytest.raises(Exception):
            await EventStream(lines, {})({"type": "http", "asgi": {"spec_version": "2.4"}}, None, gone)
        assert closed == [True]

    asyncio.run(run())


def until(ready) -> None:
    end = time.monotonic() + 10
    while not ready():
        assert time.monotonic() < end, "nothing happened in 10 seconds"
        time.sleep(0.01)


@pytest.mark.parametrize("path, ours", [
    ("/v1/messages", True), ("/v1/messages/count_tokens", True), ("/v1/messagesfoo", False), ("/v1/models", False)])
def test_the_error_form_goes_by_whole_path_segments(path, ours):
    from starlette.requests import Request

    assert is_anthropic_route(Request({"type": "http", "path": path, "headers": [], "query_string": b"",
                                       "server": ("x", 80), "scheme": "http"})) is ours
