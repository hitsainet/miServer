"""`/v1/responses` through the real application, on both engines (059). M-1, M-6, M-11."""

from __future__ import annotations

import asyncio
import json

import pytest
import structlog
from fastapi import Response
from fastapi.testclient import TestClient

from miserver.api.probe_request_meta import ORIGIN_HEADER, SESSION_HEADER
from miserver.api.request_policy import IGNORED_FIELDS_HEADER as HEADER
from miserver.api.request_policy import Endpoint, Engine, evaluate
from miserver.api.routes.agents import serve
from miserver.api.schemas.openai import TextCompletionRequest as CompletionRequest
from miserver.core.config import settings
from miserver.services.agent_requests.stats import STATS
from miserver.services.agent_requests.stream import Failed
from miserver.services.request_queue import QueueFullError
from tests.support.agent_api import ENGINES, Rig, calls, recorded, says
from tests.support.responses_order import check, parse
from tests.unit.f25_fixtures import clear_loaded

pytestmark = pytest.mark.usefixtures("app_db")
#: A user message with an image is refused: `test_a_picture_in_the_users_own_message`.
WITH_PICTURE = [(n, b) for n, b in recorded("codex") if n.startswith("image")]
RECORDED = [(n, b) for n, b in recorded("codex") if not n.startswith("image")]
WRITE = {"type": "function", "name": "Write", "description": "Write text.", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    STATS.clear()
    yield
    clear_loaded()
    STATS.clear()


def without_ids(response: dict) -> dict:
    """What a second answer to the same request has too. How much of the prompt was read again is not."""
    usage = {k: v for k, v in response["usage"].items() if k != "input_tokens_details"}
    return {**{k: v for k, v in response.items() if k not in ("id", "created_at", "miserver")}, "usage": usage,
            "output": [{k: v for k, v in item.items() if k not in ("id", "call_id")} for item in response["output"]]}


def refused(answer, status: int, code: str) -> dict:
    assert answer.status_code == status, answer.text
    error = answer.json()["error"]
    assert error["code"] == code, error
    return error


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name, body", RECORDED, ids=[n for n, _ in RECORDED])
def test_a_recorded_request_is_answered_the_same_way_streamed_and_whole(monkeypatch, engine, name, body):
    offers = bool(body.get("tools"))
    replies = calls(engine, "exec_command", cmd="echo hi") if offers else says(engine, "Done.")
    rig = Rig(monkeypatch, engine, *replies * 2)
    streamed = rig.client.post("/v1/responses", json=body, headers={"originator": "codex"})
    assert streamed.status_code == 200, streamed.text
    events = parse(streamed.text)
    check(events)
    answer = rig.client.post("/v1/responses", json={**body, "stream": False})
    assert answer.status_code == 200, answer.text
    response = answer.json()
    assert without_ids(events[-1]["response"]) == without_ids(response)
    last = response["output"][-1]
    if offers:
        assert (last["name"], json.loads(last["arguments"])) == ("exec_command", {"cmd": "echo hi"})
    else:
        assert last["content"][0]["text"] == "Done."
    assert response["status"] == "completed" and response["store"] is False and response["miserver"]["backend"]
    assert "client_metadata" in streamed.headers[HEADER] and "store" not in streamed.headers[HEADER]
    assert rig.models.load_model_and_wait.call_count == 0
    assert STATS.snapshot()["endpoints"] == [{"endpoint": "responses", "requests": 2, "errors": {}}]


def test_a_picture_in_the_users_own_message(monkeypatch):
    for _, body in WITH_PICTURE:
        error = refused(Rig(monkeypatch, "gguf").client.post("/v1/responses", json=body), 400, "agent_content_unsupported")
        assert error["param"] == "input[3].content[1]"
    assert len(WITH_PICTURE) == 2


@pytest.mark.parametrize("engine", ENGINES)
def test_a_call_goes_back_to_the_namespace_it_came_from(monkeypatch, engine):
    tools = [{"type": "namespace", "name": n, "tools": [WRITE]} for n in ("one", "two")]
    rig = Rig(monkeypatch, engine, *calls(engine, "two__Write", text="x"))
    call = rig.respond(tools=tools).json()["output"][-1]
    assert (call["namespace"], call["name"]) == ("two", "Write")


def test_with_no_limit_the_answer_gets_the_rest_of_the_window(monkeypatch):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "a") * 2, window=5000)
    free, asked = (rig.respond(**more).json() for more in ({}, {"max_output_tokens": 7}))
    assert free["max_output_tokens"] == 5000 - free["usage"]["input_tokens"] - 1
    assert asked["max_output_tokens"] == 7


def test_what_the_client_asked_for_reaches_the_engine(monkeypatch):
    seen, real = [], serve.agent_events
    monkeypatch.setattr(serve, "agent_events", lambda prepared, *a, **k: seen.append(prepared) or real(prepared, *a, **k))
    Rig(monkeypatch, "transformers", "a").respond(
        temperature=0.3, top_p=0.4, max_output_tokens=9, instructions="Be brief.", tools=[WRITE],
        tool_choice={"type": "function", "name": "Write"}, parallel_tool_calls=False)
    request = seen[0].request
    assert (request.temperature, request.top_p, request.max_tokens) == (0.3, 0.4, 9)
    assert request.messages[0].role == "system" and request.messages[0].content == "Be brief."
    assert request.tool_choice.function.name == "Write" and request.parallel_tool_calls is False


@pytest.mark.parametrize("field, value, fine", [
    ("store", True, False), ("previous_response_id", "resp_1", None), ("conversation", "conv_1", None),
    ("background", True, False), ("prompt", {"id": "pmpt_1"}, None), ("truncation", "auto", "disabled"),
    ("max_tool_calls", 2, None)])
def test_what_this_server_does_not_keep_or_do_is_refused_by_name(monkeypatch, field, value, fine):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "a"))
    error = refused(rig.respond(**{field: value}), 400, "field_not_honoured")
    assert error["param"] == field
    answer = rig.respond(**{field: fine})
    assert answer.status_code == 200 and HEADER not in answer.headers, answer.text


@pytest.mark.parametrize("stream", [True, False])
def test_an_answer_in_a_json_form_is_refused(monkeypatch, stream):
    form = {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}}
    assert refused(Rig(monkeypatch, "gguf").respond(text=form, stream=stream), 400, "field_not_honoured")["param"] == "text.format"


@pytest.mark.parametrize("body, code", [
    ({"input": [{"type": "item_reference", "id": "x"}]}, "agent_content_unsupported"),
    ({"input": [{"type": "additional_tools", "tools": []}]}, "agent_content_unsupported"),
    ({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:x"}]}]},
     "agent_content_unsupported"),
    ({"input": [{"role": "user", "content": [{"type": "input_file", "filename": "a.csv"}]}]}, "agent_content_unsupported"),
    ({"tools": [{"type": "web_search"}]}, "agent_no_usable_tools"), ({"input": 4}, "invalid_parameter")])
def test_a_refusal_is_counted_and_has_the_openai_form(monkeypatch, body, code):
    refused(Rig(monkeypatch, "gguf").respond(**body), 400, code)
    assert STATS.snapshot()["endpoints"] == [{"endpoint": "responses", "requests": 1, "errors": {code: 1}}]


def test_a_file_that_is_no_pdf_is_not_called_one(monkeypatch):
    """In a result, where a PDF becomes a note."""
    def result(name):
        return [{"role": "user", "content": "Look"},
                {"type": "function_call", "call_id": "c", "name": "view", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": [{"type": "input_file", "filename": name}]}]

    rig = Rig(monkeypatch, "gguf", *says("gguf", "a"))
    error = refused(rig.respond(input=result("a.csv")), 400, "agent_content_unsupported")
    assert error["param"] == "input[2].output[0]" and "other than PDF" in error["message"]
    assert rig.respond(input=result("a.pdf")).status_code == 200 and "PDF omitted" in rig.prompts()[-1]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_prompt_that_is_too_long_has_the_code_the_client_compacts_on(monkeypatch, engine, stream):
    """057 M-10: a stream too is refused before it starts."""
    answer = Rig(monkeypatch, engine, window=40).respond(input="word " * 200, stream=stream)
    error = refused(answer, 400, "context_length_exceeded")
    assert "maximum" in error["message"]
    assert STATS.snapshot()["endpoints"][0]["errors"] == {"agent_prompt_too_long": 1}


def test_the_models_it_will_not_answer_with(monkeypatch):
    rig = Rig(monkeypatch, "gguf")
    refused(rig.client.post("/v1/responses", json={"model": "gpt-9", "input": "Hi"}), 404, "model_not_found")
    clear_loaded()
    answer = rig.respond()
    refused(answer, 503, "agent_no_model")
    assert "retry-after" not in answer.headers


def test_a_full_queue_says_when_to_come_back(monkeypatch):
    async def full(*_args):
        raise QueueFullError("The queue is full.")

    monkeypatch.setattr(serve, "prepare", full)
    answer = Rig(monkeypatch, "gguf").respond()
    refused(answer, 503, "queue_full")
    assert int(answer.headers["retry-after"]) > 0


@pytest.mark.parametrize("failed, kind", [
    (Failed("QUEUE_FULL", "Busy.", 503, 4), "server_error"), (Failed("internal_error", "No."), "server_error"),
    (Failed("context_length_exceeded", "No.", 400), "invalid_request_error")])
def test_a_failure_after_the_start(monkeypatch, failed, kind):
    async def events(*_args, **_more):
        yield failed

    monkeypatch.setattr(serve, "agent_events", events)
    rig = Rig(monkeypatch, "gguf")
    ending = parse(rig.respond(stream=True).text)[-1]
    assert ending["type"] == "response.failed"
    answer = rig.respond()
    error = refused(answer, failed.status, failed.code.lower())
    assert error["type"] == kind and answer.headers.get("retry-after") == (str(failed.retry_after) if failed.retry_after else None)
    assert answer.headers["X-miLLM-Backend"]


def test_an_unexpected_fault_is_counted_and_keeps_its_text(monkeypatch):
    async def broken(*_args):
        raise RuntimeError("secret path")

    monkeypatch.setattr(serve, "prepare", broken)
    answer = TestClient(Rig(monkeypatch, "gguf").client.app, raise_server_exceptions=False).post(
        "/v1/responses", json={"model": "tiny", "input": "Hi"})
    assert answer.status_code == 500 and "secret" not in answer.text
    assert STATS.snapshot()["endpoints"][0]["errors"] == {"internal_error": 1}


def test_an_output_limit_that_does_not_fit_is_reported_under_its_own_name(monkeypatch):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "a"), window=5000)
    assert "max_output_tokens" in rig.respond(max_output_tokens=9000).headers[HEADER]
    assert rig.respond({"X-miLLM-Strict": "true"}, max_output_tokens=9000).status_code == 400


def test_an_image_in_a_result_is_reported_and_the_session_goes_on(monkeypatch):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "a"))
    answer = rig.respond(input=[
        {"role": "user", "content": "Look"}, {"type": "function_call", "call_id": "c", "name": "view", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "image_url": "data:x"}]}])
    assert answer.status_code == 200 and "input[2].output[0]" in answer.headers[HEADER]
    assert "image omitted" in rig.prompts()[-1]


def test_a_tool_that_is_left_out_is_named(monkeypatch):
    answer = Rig(monkeypatch, "gguf", *says("gguf", "a")).respond(tools=[WRITE, {"type": "web_search"}], tool_choice="none")
    assert answer.status_code == 200 and "tools[1]" in answer.headers[HEADER], answer.text


def test_the_probe_session_is_the_clients(monkeypatch):
    seen, real = [], serve.resolve_request_meta

    async def meta(messages, session, **more):
        seen.append((session, more["origin"]))
        return await real(messages, session, **more)

    monkeypatch.setattr(serve, "resolve_request_meta", meta)
    Rig(monkeypatch, "gguf", *says("gguf", "a")).respond({SESSION_HEADER: "s-1", ORIGIN_HEADER: "judge"})
    assert seen == [(serve.parse_session_header("s-1"), serve.parse_origin_header("judge"))]


def test_the_text_of_a_completion_is_not_reported_as_unused():
    """`prompt` is a stored prompt here and the text itself on /v1/completions."""
    body = CompletionRequest(model="tiny", prompt="Hi")
    for engine in Engine:
        assert evaluate(body, Endpoint.COMPLETIONS, engine, strict=True).unused == []


@pytest.mark.parametrize("more, level", [({}, "info"), ({"new_field": 1}, "warning")])
def test_the_usual_fields_are_no_warning_and_no_value_is_logged(monkeypatch, more, level):
    usual = {"include": ["x"], "prompt_cache_key": "MARK", "client_metadata": {"a": "MARK"}, "service_tier": "auto",
             "reasoning": {"summary": "auto"}, "text": {"verbosity": "low"}}
    with structlog.testing.capture_logs() as logs:
        answer = Rig(monkeypatch, "gguf", *says("gguf", "a")).respond(**usual, **more)
    assert answer.status_code == 200, answer.text
    lines = [line for line in logs if line["event"] == "request_fields_unused"]
    assert [line["log_level"] for line in lines] == [level] and "MARK" not in json.dumps(logs, default=str)


def test_a_name_the_operator_mapped_means_the_loaded_model(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_MODEL_NAMES", ["gpt-9"])
    answer = Rig(monkeypatch, "gguf", *says("gguf", "a")).client.post("/v1/responses", json={"model": "gpt-9", "input": "Hi"})
    assert answer.status_code == 200 and answer.json()["model"] == "tiny"


def test_nothing_is_written_to_the_database(monkeypatch, app_db):
    """`app_db` is the live test database: the same rows before and after every recording."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    written = []

    def watch(_conn, _cursor, statement, *_more):
        if statement.lstrip().split(" ", 1)[0].upper() in ("INSERT", "UPDATE", "DELETE"):
            written.append(statement)

    event.listen(Engine, "before_cursor_execute", watch)
    try:
        for _, body in RECORDED:
            clear_loaded()
            rig = Rig(monkeypatch, "gguf", *says("gguf", "a") if not body.get("tools") else calls("gguf", "exec_command", cmd="x"))
            assert rig.client.post("/v1/responses", json=body).status_code == 200
    finally:
        event.remove(Engine, "before_cursor_execute", watch)
    assert not written


@pytest.mark.parametrize("sent", [b"\xff", b"[" * 200_000 + b"]" * 200_000, b'{"input": ' + b"1" * 6000 + b"}"])
def test_a_body_that_cannot_be_read_has_the_openai_form_and_is_counted(monkeypatch, sent):
    answer = Rig(monkeypatch, "gguf").client.post("/v1/responses", content=sent, headers={"content-type": "application/json"})
    refused(answer, 400, "http_error")
    assert STATS.snapshot()["endpoints"] == [{"endpoint": "responses", "requests": 1, "errors": {"http_error": 1}}]


def test_another_method_is_told_which_one_to_use(monkeypatch):
    answer = Rig(monkeypatch, "gguf").client.get("/v1/responses")
    refused(answer, 405, "http_error")
    assert answer.headers["allow"] == "POST" and STATS.snapshot()["endpoints"] == []


@pytest.mark.parametrize("field, value", [
    ("temperature", 2.1), ("temperature", -0.1), ("top_p", 1.1), ("top_p", -0.1), ("max_output_tokens", 0),
    ("tools", [{**WRITE, "name": "n" * 257}])])
def test_a_value_out_of_range_is_refused(monkeypatch, field, value):
    error = refused(Rig(monkeypatch, "gguf").respond(**{field: value}), 400, "invalid_parameter")
    assert error["param"].startswith(field)


def test_an_effort_that_was_changed_is_reported_under_its_own_name(monkeypatch):
    real = serve.prepare

    async def prepare(*args):
        prepared = await real(*args)
        prepared.adjusted.append(("reasoning_effort", "low"))
        return prepared

    monkeypatch.setattr(serve, "prepare", prepare)
    answer = Rig(monkeypatch, "gguf", *says("gguf", "a")).respond()
    assert answer.headers[HEADER] == '"reasoning.effort"'


def test_an_answer_nobody_reads_on_is_closed_to_its_source(monkeypatch):
    """At once, not when the garbage collector finds it: the model works on until then."""
    kept, closed = [], []

    async def events(*_args, **_more):
        try:
            while True:
                yield Failed("internal_error", "No.")
        finally:
            closed.append(True)

    monkeypatch.setattr(serve, "agent_events", events)
    monkeypatch.setattr(serve, "EventStream", lambda lines, headers: kept.append(lines) or Response())
    Rig(monkeypatch, "gguf").respond(stream=True)

    async def read_one():
        await anext(kept[0])
        assert not closed
        await kept[0].aclose()
        assert closed

    asyncio.run(read_one())
