"""What the route hands on, field by field, and what it says it did not use (058 protocol review, 2027-01-02).

Each of these could be dropped without any other test noticing, and without the client being told.
"""

from __future__ import annotations

import json
import re
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from miserver.api.routes.agents import errors as agent_errors
from miserver.api.probe_request_meta import ORIGIN_HEADER, SESSION_HEADER
from miserver.api.routes.agents import serve
from miserver.core.errors import MiServerError
from miserver.services.agent_requests.stats import STATS
from miserver.services.agent_requests.tools import shown_name
from tests.support.agent_api import ENGINES, TOOL, Rig, calls, says
from tests.unit.f25_fixtures import clear_loaded

pytestmark = pytest.mark.usefixtures("app_db")
COUNT = "/v1/messages/count_tokens"
HEADER = "X-miLLM-Ignored-Fields"
OTHER = {**TOOL, "name": "Other"}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    STATS.clear()
    yield
    clear_loaded()
    STATS.clear()


@pytest.fixture
def handed_on(monkeypatch) -> list:
    """(the prepared request, what else `agent_events` was given)."""
    seen, real = [], serve.agent_events

    def spy(prepared, inference, **more):
        seen.append((prepared.request, more))
        return real(prepared, inference, **more)

    monkeypatch.setattr(serve, "agent_events", spy)
    return seen


# --- what the engine is asked ----------------------------------------------------------------


def test_the_sampling_settings_reach_the_engine(monkeypatch, handed_on):
    Rig(monkeypatch, "transformers", "a").post(temperature=0.25, top_p=0.5, max_tokens=5)
    [(request, _)] = handed_on
    assert (request.temperature, request.top_p) == (0.25, 0.5)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("choice, asked, parallel", [
    (None, "auto", True),
    ({"type": "auto", "disable_parallel_tool_use": True}, "auto", False),
    ({"type": "any"}, "required", True),
    ({"type": "tool", "name": "Other"}, {"type": "function", "function": {"name": "Other"}}, True),
])
def test_the_choice_of_tool_reaches_the_engine(monkeypatch, handed_on, engine, choice, asked, parallel):
    rig = Rig(monkeypatch, engine, *calls(engine, "Other", text="x"))
    rig.post(tools=[TOOL, OTHER], max_tokens=200, **({"tool_choice": choice} if choice else {}))
    [(request, _)] = handed_on
    sent = request.tool_choice
    assert (sent if isinstance(sent, (str, dict, type(None))) else sent.model_dump()) == asked
    assert request.parallel_tool_calls is parallel
    assert [t.function.name if hasattr(t, "function") else t["function"]["name"] for t in request.tools] == ["Write", "Other"]


@pytest.mark.parametrize("engine", ENGINES)
def test_no_tool_is_shown_when_the_client_wants_none_called(monkeypatch, handed_on, engine):
    rig = Rig(monkeypatch, engine, *says(engine, "one"))
    rig.post(tools=[TOOL], tool_choice={"type": "none"}, max_tokens=50)
    assert not handed_on[0][0].tools and "Write text." not in rig.prompts()[0]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("body, said", [
    ({"tools": [TOOL], "tool_choice": {"type": "tool", "name": "Gone"}}, "'Gone', which the request does not offer"),
    ({"tool_choice": {"type": "any"}}, "requires a call, and the request has no tools"),
])
def test_a_call_that_cannot_be_made_is_refused(monkeypatch, engine, body, said):
    answer = Rig(monkeypatch, engine, "a").post(**body)
    assert answer.status_code == 400 and said in answer.json()["error"]["message"]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_call_that_breaks_the_clients_schema_is_delivered_and_counted(monkeypatch, engine):
    """057 FR-057.11: the check reads the schema the client sent, not the one the grammar holds."""
    bounded = {**TOOL, "input_schema": {"type": "object", "properties": {"text": {"type": "string", "maxLength": 1}}}}
    answer = Rig(monkeypatch, engine, *calls(engine, "Write", text="hi")).post(tools=[bounded], max_tokens=200)
    assert answer.json()["content"][-1]["input"] == {"text": "hi"}
    assert STATS.snapshot()["mismatches"] == [{"tool": "Write", "keyword": "maxLength", "count": 1}]


def test_an_earlier_call_is_shown_under_the_name_the_model_knows(monkeypatch):
    long = "mcp__inventory__" + "x" * 90
    rig = Rig(monkeypatch, "gguf", *says("gguf", "one"))
    rig.post(tools=[{**TOOL, "name": long}], max_tokens=50, messages=[
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": long, "input": {"text": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "done"}]}])
    assert long not in rig.prompts()[0] and rig.prompts()[0].count(shown_name(long)) >= 2


def test_probe_bookkeeping_is_done_as_for_chat(monkeypatch, handed_on):
    asked, before = [], object()

    async def meta(messages, session, **more):
        asked.append((session, more["origin"]))
        return "meta"

    async def pre_generation(*_args, **_more):
        return before

    monkeypatch.setattr(serve, "resolve_request_meta", meta)
    monkeypatch.setattr(serve, "pre_generation", pre_generation)
    monkeypatch.setattr(serve, "response_headers", lambda m: {"x-of": m})
    answer = Rig(monkeypatch, "gguf", *says("gguf", "one")).post(
        max_tokens=50, headers={SESSION_HEADER: "s-1", ORIGIN_HEADER: "judge"})
    assert asked == [(serve.parse_session_header("s-1"), serve.parse_origin_header("judge"))]
    assert answer.headers["x-of"] == "meta" and handed_on[0][1]["pre"] is before


# --- what the client is told -----------------------------------------------------------------


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("display, shown", [("omitted", False), ("updates", True), (None, True)])
def test_reasoning_is_left_out_when_the_client_asks_for_that(monkeypatch, stream, display, shown):
    thinking = {"type": "adaptive", **({"display": display} if display else {})}
    answer = Rig(monkeypatch, "gguf", "private plan\n</think>\n\none").post(thinking=thinking, stream=stream, max_tokens=99)
    assert answer.status_code == 200, answer.text
    if stream:
        sent = [json.loads(line[6:]) for line in answer.text.splitlines() if line.startswith("data: ")]
        kinds = [e["content_block"]["type"] for e in sent if e["type"] == "content_block_start"]
        text = "".join(e["delta"].get("thinking", "") for e in sent if e["type"] == "content_block_delta")
    else:
        kinds = [b["type"] for b in answer.json()["content"]]
        text = answer.json()["content"][0]["thinking"]
    assert kinds == ["thinking", "text"] and text.strip() == ("private plan" if shown else "")


IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}


@pytest.mark.parametrize("path", ["/v1/messages", COUNT])
@pytest.mark.parametrize("body, place", [
    ({"tools": [TOOL, {"type": "web_search_20250305", "name": "web_search"}]}, "tools.1"),
    ({"tools": [TOOL, {"name": "Odd", "input_schema": "text"}]}, "tools.1"),
    ({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [
        {"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": "a"}]},
        {"role": "user", "content": "Go"}]}, "messages.1.content.0"),
    ({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [
        {"type": "tool_use", "id": "a", "name": "Write", "input": {"text": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [IMAGE]}]}]},
     "messages.2.content.0.content.0"),
    ({"output_config": {"effort": "high"}}, "output_config.effort"),
])
def test_what_is_not_used_is_named_and_logged(monkeypatch, path, body, place):
    logged = MagicMock(wraps=serve.report_unused)
    monkeypatch.setattr(serve, "report_unused", logged)
    answer = Rig(monkeypatch, "gguf", "a", "b", "c").post(path, **body)
    assert answer.status_code == 200, answer.text
    assert place in answer.headers[HEADER] and place in logged.call_args.args[0].unused


@pytest.mark.parametrize("kind", ["enabled", "disabled"])
def test_a_thinking_switch_the_template_does_not_read_is_named(monkeypatch, kind):
    rig = Rig(monkeypatch, "transformers", "a")
    assert "enable_thinking" not in rig.service._tokenizer.chat_template
    assert '"thinking"' in rig.post(thinking={"type": kind}, max_tokens=5).headers[HEADER]


def test_a_reasoning_budget_is_named_as_the_client_named_it(monkeypatch):
    answer = Rig(monkeypatch, "gguf", *says("gguf", "one")).post(
        thinking={"type": "enabled", "budget_tokens": 2000}, max_tokens=50)
    assert "thinking.budget_tokens" in answer.headers[HEADER] and "max_reasoning_tokens" not in answer.headers[HEADER]


@pytest.mark.parametrize("field", ["mcp_servers", "container"])
def test_a_service_of_the_vendor_is_refused_by_name(monkeypatch, field):
    answer = Rig(monkeypatch, "gguf", "a").post(**{field: [{"name": "x"}] if field == "mcp_servers" else "c-1"})
    assert answer.status_code == 400 and field in answer.json()["error"]["message"]


# --- refusals in words the client acts on ----------------------------------------------------


def test_the_words_of_a_refusal_are_the_ones_the_client_searches_for(monkeypatch):
    """Both patterns are in Claude Code 2.1.358. It then asks again without the part that was refused."""
    rig = Rig(monkeypatch, "gguf", "a")
    said = rig.post(output_config={"effort": "high", "format": {"type": "json_schema"}}).json()["error"]["message"]
    assert "output_config.format: Extra inputs are not permitted" in said
    said = rig.post(messages=[{"role": "user", "content": "Hi"}, {"role": "system", "content": [
        {"type": "tool_addition", "tool": {}}]}]).json()["error"]["message"]
    assert re.search(r"(Input tag ')(?:([^']*)' found using 'type' does not match any of the expected tags: "
                     r"('[\w.-]{1,64}'(?:, '[\w.-]{1,64}')*|<tags\.\d{1,4}>)$)", said).group(2) == "tool_addition"
    assert said.startswith("messages.1.content.0: ")


@pytest.mark.parametrize("path", ["/v1/messages", COUNT])
def test_a_level_of_effort_the_template_refuses_is_left_out(monkeypatch, path):
    rig = Rig(monkeypatch, "gguf", *says("gguf", "one"))
    template = rig.llama.metadata["tokenizer.chat_template"]
    rig.llama.metadata["tokenizer.chat_template"] = (
        "{%- if reasoning_effort is defined and reasoning_effort != 'high' %}"
        "{{- raise_exception('reasoning_effort must be high') }}{%- endif %}" + template)
    seen, real = [], type(rig.service)._llamacpp_tool_run
    monkeypatch.setattr(type(rig.service), "_llamacpp_tool_run", lambda self, request, **k: seen.append(
        request.chat_template_kwargs) or real(self, request, **k))
    answer = rig.post(path, output_config={"effort": "medium"})
    assert answer.status_code == 200 and "output_config.effort" in answer.headers[HEADER], answer.text
    # Only the level is left out. What else was asked of the template stays.
    assert rig.post(path, output_config={"effort": "medium"}, thinking={"type": "disabled"}).status_code == 200
    assert seen[-1] == {"enable_thinking": False}
    accepted = rig.post(COUNT, output_config={"effort": "high"})
    assert accepted.status_code == 200 and HEADER not in accepted.headers


@pytest.mark.parametrize("body, said", [
    ({"messages": [{"role": "user", "content": []}]}, "the conversation has no content"),
    ({"tools": [TOOL], "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "On"}]},
     "the last message is a partial assistant turn"),
])
def test_a_refusal_of_the_engine_speaks_of_this_request(monkeypatch, body, said):
    answer = Rig(monkeypatch, "gguf", "a").post(**body)
    message = answer.json()["error"]["message"]
    assert answer.status_code == 400 and said in message and "chat/completions" not in message


def test_an_internal_fault_keeps_its_text_to_itself(monkeypatch):
    class Fault(MiServerError):
        code = "X_TEST_FAULT"
        status_code = 500

    async def prepare(*_):
        raise Fault("secret path /srv/key")

    monkeypatch.setattr(serve, "prepare", prepare)
    answer = Rig(monkeypatch, "gguf", "a").post()
    assert answer.status_code == 500 and answer.json()["error"]["type"] == "api_error" and "secret" not in answer.text


def test_the_id_a_user_reads_leads_to_the_code_in_the_log(monkeypatch):
    logged = MagicMock()
    monkeypatch.setattr(agent_errors, "logger", logged)
    answer = Rig(monkeypatch, "gguf", "a").post(model="other")
    line = logged.info.call_args.kwargs
    assert (line["request_id"], line["code"]) == (answer.json()["request_id"], "agent_model_unknown")


# --- text that is not whole ------------------------------------------------------------------

HALF = "a \ud83d b"


@pytest.mark.parametrize("path", ["/v1/messages", COUNT])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("body", [
    {"messages": [{"role": "user", "content": HALF}]},
    {"system": HALF},
    {"tools": [{**TOOL, "description": HALF}]},
    {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [
        {"type": "tool_use", "id": "a", "name": "Write", "input": {HALF: [HALF]}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": HALF}]}]},
], ids=["message", "system", "tool", "call"])
def test_half_a_character_does_not_end_the_session(monkeypatch, engine, path, body):
    """Tool output cut at a byte limit. It stays in the client's history, so an error would come back for ever."""
    rig = Rig(monkeypatch, engine, *(says(engine, "one") * 2))
    answer = TestClient(rig.client.app, raise_server_exceptions=False).post(
        path, content=json.dumps({"model": "tiny", "messages": [{"role": "user", "content": "Hi"}], **body}),
        headers={"content-type": "application/json"})
    assert answer.status_code == 200, answer.text


def test_half_a_character_in_the_models_name_is_an_ordinary_refusal(monkeypatch):
    rig = Rig(monkeypatch, "gguf", "a")
    answer = TestClient(rig.client.app, raise_server_exceptions=False).post(
        "/v1/messages", content=json.dumps({"model": HALF, "messages": [{"role": "user", "content": "Hi"}]}),
        headers={"content-type": "application/json"})
    assert answer.status_code == 404 and answer.json()["error"]["type"] == "not_found_error"


@pytest.mark.parametrize("stream", [True, False])
def test_a_call_the_client_could_not_read_is_mended(monkeypatch, stream):
    wrote = '<tool_call>\n{"name": "Write", "arguments": {"text": "a \\ud83d", "n": [NaN, 1e999, 1.5]}}\n</tool_call>'
    answer = Rig(monkeypatch, "transformers", wrote).post(tools=[TOOL], stream=stream, max_tokens=500)
    assert answer.status_code == 200, answer.text
    if stream:
        sent = [json.loads(line[6:]) for line in answer.text.splitlines() if line.startswith("data: ")]
        text = "".join(e["delta"].get("partial_json", "") for e in sent if e["type"] == "content_block_delta")
        got = json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
    else:
        got = answer.json()["content"][-1]["input"]
    assert got == {"text": "a \ufffd", "n": [None, None, 1.5]}


@pytest.mark.parametrize("engine", ENGINES)
def test_arguments_this_server_returned_as_text_may_be_sent_back(monkeypatch, engine):
    answer = Rig(monkeypatch, engine, "a", "b").post(COUNT, tools=[TOOL], messages=[
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "Write", "input": "{not json"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "failed"}]}])
    assert answer.status_code == 200, answer.text


def test_a_request_nested_too_deeply_is_refused(monkeypatch):
    rig = Rig(monkeypatch, "gguf")
    deep = '{"a":' * 3000 + "1" + "}" * 3000
    answer = TestClient(rig.client.app, raise_server_exceptions=False).post(
        COUNT, headers={"content-type": "application/json"},
        content='{"model": "tiny", "messages": [{"role": "user", "content": "Hi"}], "metadata": %s}' % deep)
    assert answer.status_code == 400 and "nested too deeply" in answer.text


def test_a_tuple_in_a_call_holds_no_number_json_lacks():
    from miserver.services.tool_calls import _arguments_json

    assert json.loads(_arguments_json({"x": (float("inf"), 2, [float("nan")])})) == {"x": [None, 2, [None]]}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_session_goes_on_after_the_model_read_a_pdf(monkeypatch, engine):
    """The request Claude Code 2.1.358 sends after its Read tool opened a PDF (D14)."""
    rig = Rig(monkeypatch, engine, *says(engine, "one"))
    answer = rig.post(max_tokens=50, messages=[
        {"role": "user", "content": "Read a.pdf"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.pdf"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "PDF file read: a.pdf (523 bytes)"},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}}]}]}])
    assert answer.status_code == 200, answer.text
    assert "messages.2.content.0.content.1" in answer.headers[HEADER]
    assert "PDF omitted: this model cannot read PDF files" in rig.prompts()[0] and "JVBERi0x" not in rig.prompts()[0]
