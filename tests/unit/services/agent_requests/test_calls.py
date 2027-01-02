"""Every finished call is checked, counted and delivered as written (057 FR-057.11, FR-057.12)."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
import urllib.request

import pytest
import structlog

from miserver.services.agent_requests import Finished, Report, ToolCall, agent_events, calls, prepare
from miserver.services.agent_requests.calls import Mismatch, check_call
from miserver.services.agent_requests.stats import STATS
from tests.unit.f25_fixtures import clear_loaded
from tests.unit.services.agent_requests.test_prepare import HF_USER, Window, agent, gguf
from tests.unit.services.agent_requests.test_stream import FORCED, Scripted, chunk, of, ready
from tests.unit.services.test_gguf_tool_calls import FakeLlamaCpp
from tests.unit.services.test_tool_calls import served

pytestmark = pytest.mark.usefixtures("app_db")
BOUNDED = {"type": "object", "properties": {"text": {"type": "string", "maxLength": 1}}, "required": ["text"]}
SLOW = "a" * 5000 + "!"
DRAFT = "https://json-schema.org/draft/2020-12/schema"
TOO_LONG = [{"tool": "files.Write", "keyword": "maxLength", "count": 1}]


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


def prop(schema: dict, **more) -> dict:
    return {"type": "object", "properties": {"x": schema}, **more}


# --- one call --------------------------------------------------------------------------------


@pytest.mark.parametrize("schema, arguments, expected", [
    (prop({"type": "integer"}), {"x": 1}, None),
    (prop({"type": "integer", "minimum": 3}), {"x": 1}, Mismatch("minimum", "/properties/x/minimum")),
    (prop({"pattern": "^a+$"}), {"x": "aab"}, Mismatch("pattern", "/properties/x/pattern")),
    (prop({"pattern": "^a+$"}), {"x": "aaa"}, None),
    (prop({"pattern": "^a+$"}), {"x": 5}, None),
    (prop({}, additionalProperties=False), {"y": 1}, Mismatch("additionalProperties", "/additionalProperties")),
    (prop({}, required=["x"]), {}, Mismatch("required", "/required")),
    ({"patternProperties": {"^n": {"type": "integer"}}}, {"n1": "t", "m": "t"},
     Mismatch("type", "/patternProperties/^n/type")),
    ({"patternProperties": {"^n": {}}, "additionalProperties": False}, {"n1": 1}, None),
    ({"patternProperties": {"^n": {}}, "additionalProperties": False}, {"m": 1},
     Mismatch("additionalProperties", "/additionalProperties")),
    ({"properties": {"x": {}}, "unevaluatedProperties": False}, {"y": 1},
     Mismatch("unevaluatedProperties", "/unevaluatedProperties")),
    ({"$defs": {"n": {"type": "integer"}}, **prop({"$ref": "#/$defs/n"})}, {"x": "t"}, True),
    # The draft is the schema's own: a boolean `exclusiveMinimum` is draft 4's.
    (prop({"minimum": 1, "exclusiveMinimum": True}, **{"$schema": "http://json-schema.org/draft-04/schema#"}),
     {"x": 1}, Mismatch("minimum", "/properties/x/minimum")),
])
def test_what_a_call_breaks(schema, arguments, expected):
    found = check_call(schema, json.dumps(arguments))
    assert (found.keyword == "type") if expected is True else (found == expected)


@pytest.mark.parametrize("text", ["[1]", '"x"', "null", "{", "", "[" * 100_000])
def test_arguments_that_are_not_an_object(text):
    assert check_call({}, text) == Mismatch("not_an_object")


@pytest.mark.parametrize("schema", [
    None, prop({"type": "no-such-type"}), prop({"pattern": "("}), prop({"minimum": "3"}), prop({"$ref": "#"}),
    prop({"$ref": "#/$defs/none"}), {"$schema": []}], ids=repr)
def test_a_schema_that_cannot_be_read_is_counted_and_never_raises(schema):
    arguments = '{"x": 1}' if "pattern" not in str(schema) else '{"x": "t"}'
    if schema == prop({"$ref": "#"}):
        arguments = '{"x": 1}'
        schema = {"$ref": "#"}  # follows itself for ever
    assert check_call(schema, arguments) == Mismatch("schema_unreadable")


def test_a_remote_reference_is_never_fetched(monkeypatch):
    fetched = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: fetched.append(a) or (_ for _ in ()).throw(OSError()))
    assert check_call(prop({"$ref": "https://example.com/s.json"}), '{"x": 1}') == Mismatch("schema_unreadable")
    assert fetched == []


def test_the_path_is_the_schemas_and_never_a_name_the_model_chose():
    found = check_call({"additionalProperties": {"type": "integer"}}, '{"secret": "t"}')
    assert found == Mismatch("type", "/additionalProperties/type")


# --- time ------------------------------------------------------------------------------------


@pytest.mark.parametrize("schema, arguments, expected", [
    (prop({"pattern": "^(a+)+$"}), {"x": SLOW}, Mismatch("pattern_not_checked", "/properties/x/pattern")),
    ({"patternProperties": {"^(a+)+$": {}}}, {SLOW: 1}, Mismatch("pattern_not_checked", "/patternProperties")),
    ({"patternProperties": {"^(a+)+$": {}}, "additionalProperties": False}, {SLOW: 1},
     Mismatch("pattern_not_checked", "/patternProperties")),
    ({"patternProperties": {"^(a+)+$": {}}, "unevaluatedProperties": False}, {SLOW: 1}, True),
    (prop({"items": {"pattern": "^(a+)+$"}}), {"x": [SLOW] * 200}, Mismatch("check_not_finished")),
    ({"$defs": {str(i): {"allOf": [{"$ref": f"#/$defs/{i + 1}"}] * 2} for i in range(40)} | {"40": {}},
      "$ref": "#/$defs/0"}, {}, Mismatch("check_not_finished")),
    # The library would check a part that names its draft with its own class, which has no limit.
    (prop({"$schema": DRAFT, "pattern": "^(a+)+$"}), {"x": SLOW},
     Mismatch("pattern_not_checked", "/properties/x/pattern")),
    ({"$schema": DRAFT, "properties": {"x": {"pattern": "^(a+)+$"}, "c": {"$ref": "#"}}}, {"c": {"x": SLOW}}, True),
    (prop({"items": {"anyOf": [{"const": i} for i in range(3000)]}}), {"x": [{"a": 1}] * 3000},
     Mismatch("check_not_finished")),
    (prop({"items": {"enum": [{"a": i} for i in range(5000)]}}), {"x": [{"b": 1}] * 5000},
     Mismatch("check_not_finished")),
    (prop({"uniqueItems": True}), {"x": [{"a": i} for i in range(5000)]}, None),
], ids=["pattern", "pattern property", "additional", "unevaluated", "many", "references", "own draft",
        "root draft", "choices", "values", "unique"])
def test_no_schema_and_text_can_hold_the_check_for_long(schema, arguments, expected):  # M-17
    """A test that hangs here has lost a time limit. The limit is half a second; the rest is room for a busy machine."""
    begun = time.monotonic()
    found = check_call(schema, json.dumps(arguments))
    assert time.monotonic() - begun < 5
    assert found.keyword == "pattern_not_checked" if expected is True else found == expected


@pytest.mark.parametrize("pattern", [
    "((a{1000}){1000}){10}", "(" * 22 + "a" + "){1,3}" * 22, "(?:(?=(a{999}){999}))b", "(a{9}|(b{999}){999})",
    r"((\\p{1000}){1000}){10}", "((a{1000,}){1000}){10}"])
def test_a_pattern_that_would_fill_the_memory_is_never_compiled(pattern, monkeypatch):
    import regex

    monkeypatch.setattr(regex, "search", lambda *a, **k: pytest.fail("compiled"))
    for schema, value in ((prop({"pattern": pattern}), {"x": "b"}), ({"patternProperties": {pattern: {}}}, {"x": 1})):
        assert check_call(schema, json.dumps(value)).keyword == "pattern_not_checked"


@pytest.mark.parametrize("pattern, text, fits", [
    ("^[a-z]{1,65535}$", "abc", True), (r"^\p{L}+$", "é", True), (r"^[\p{L}\d]{2,40}$", "!", False),
    (r"^(\d{1,3}\.){3}\d{1,3}$", "10.0.0.1", True), ("^([a-z]{1,20}/){0,50}$", "a/b/", True)])
def test_an_ordinary_pattern_is_checked(pattern, text, fits):
    assert (check_call(prop({"pattern": pattern}), json.dumps({"x": text})) is None) is fits


@pytest.mark.parametrize("items, unique", [
    ([1, 1.0], False), ([1, True], True), ([0, False], True), ([{"a": 1, "b": [2]}, {"b": [2.0], "a": 1}], False),
    ([["a"], "a"], True), ([[1], [True]], True), ([None, None], False), ([{}, []], True), (["a", "b"], True)])
def test_unique_items_agrees_with_the_library(items, unique):
    from jsonschema import Draft202012Validator

    assert Draft202012Validator({"uniqueItems": True}).is_valid(items) is unique
    found = check_call(prop({"uniqueItems": True}), json.dumps({"x": items}))
    assert found == (None if unique else Mismatch("uniqueItems", "/properties/x/uniqueItems"))


def test_the_calls_of_one_answer_share_one_time_limit():
    slow = prop({"items": {"pattern": "^(a+)+$"}})
    begun = time.monotonic()
    calls.check_calls([("t", slow, json.dumps({"x": [SLOW] * 200}))] * 6)
    assert time.monotonic() - begun < 1.5
    assert STATS.snapshot()["mismatches"] == [{"tool": "t", "keyword": "check_not_finished", "count": 6}]


def test_a_slow_pattern_does_not_hold_the_interpreter():
    """The search gives up the lock, so the event loop's thread runs while it lasts."""
    gaps, stop = [], threading.Event()

    def beat() -> None:
        last = time.monotonic()
        while not stop.wait(0.001):
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    thread = threading.Thread(target=beat)
    thread.start()
    try:
        check_call(prop({"items": {"pattern": "^(a+)+$"}}), json.dumps({"x": [SLOW] * 200}))
    finally:
        stop.set()
        thread.join()
    assert len([g for g in gaps if g < 0.02]) > 100


def test_a_property_the_schema_forbids_has_a_keyword():
    assert check_call(prop(False), '{"x": 1}') == Mismatch("false_schema", "/properties")


def test_a_long_tool_name_is_cut_where_it_is_counted():
    calls.check_calls([("t" * 500, prop({"type": "integer"}), '{"x": "s"}')])
    assert STATS.snapshot()["mismatches"][0]["tool"] == "t" * 128


# --- in an answer ----------------------------------------------------------------------------


async def answer(monkeypatch, engine: str, value: str = "hi"):
    if engine == "gguf":
        FakeLlamaCpp(monkeypatch)
        call = f"\n<function=files__Write>\n<parameter=text>\n{value}\n</parameter>\n</function>\n</tool_call>"
        service, over = gguf(Window(script=[call])), FORCED
    else:
        reply = f'<tool_call>\n{{"name": "files__Write", "arguments": {{"text": "{value}"}}}}\n</tool_call>'
        service, over = served("hermes", reply), {"messages": HF_USER}
    request = agent(**over)
    request._agent.full_schemas["files__Write"] = BOUNDED
    return [e async for e in agent_events(await prepare(request, 500, service), service)]


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_a_call_that_breaks_the_schema_arrives_unchanged_and_adds_one(monkeypatch, engine):  # M-7
    with structlog.testing.capture_logs() as logs:
        events = await answer(monkeypatch, engine)
    [call] = of(events, ToolCall)
    assert (call.name, json.loads(call.arguments)) == ("Write", {"text": "hi"})
    assert of(events, Finished)[0].reason == "tool_calls" and isinstance(events[-1], Report)
    assert STATS.snapshot()["mismatches"] == TOO_LONG
    assert [e for e in logs if e["event"] == "agent_call_mismatch"] == [{
        "event": "agent_call_mismatch", "log_level": "info", "tool": "files.Write", "keyword": "maxLength",
        "schema_path": "/properties/text/maxLength"}]


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_a_call_that_fits_adds_nothing(monkeypatch, engine):
    assert of(await answer(monkeypatch, engine, "h"), ToolCall)
    assert STATS.snapshot()["mismatches"] == []


async def test_gguf_delivers_a_call_the_chat_rule_would_refuse(monkeypatch):
    """The schema the run holds is the tool's own, so chat's check, if it ran, would refuse this call."""
    from tests.unit.services.agent_requests.test_prepare import TEXT

    monkeypatch.setitem(TEXT["properties"]["text"], "maxLength", 1)
    events = await answer(monkeypatch, "gguf")
    assert of(events, ToolCall) and isinstance(events[-1], Report)


async def test_every_call_of_an_answer_is_checked():
    service = Scripted(chunk({"tool_calls": [
        {"index": i, "id": str(i), "function": {"name": "files__Write", "arguments": a}}
        for i, a in enumerate(['{"text": "x"}', '{"text": 1}', "[]"])]}), chunk(finish="tool_calls"))
    events = [e async for e in agent_events(ready(), service)]
    assert len(of(events, ToolCall)) == 3
    assert [m["keyword"] for m in STATS.snapshot()["mismatches"]] == ["type", "not_an_object"]


# --- privacy ---------------------------------------------------------------------------------

MARKER = 'zq"7\\é-private'


def forms(text: str) -> set[str]:
    """Plain, JSON-escaped once and twice, and the base64 of each at every alignment."""
    escaped = json.dumps(text)[1:-1]
    plain = {text, escaped, json.dumps(escaped)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1], repr(text)[1:-1]}
    encoded = set()
    for form in plain:
        for pad in range(3):
            whole = base64.b64encode(b"x" * pad + form.encode()).decode()
            encoded.add(whole[4 if pad else 0:-4])
    return plain | encoded


@pytest.mark.parametrize("value", [MARKER, "zqprivate77"], ids=["escaped", "plain"])
async def test_nothing_a_model_or_client_wrote_is_counted_logged_or_reported(monkeypatch, capfd, value):  # M-8
    """Barrier capture is off, as it is by default: when on, it stores an agent's text as it stores chat's."""
    from miserver import telemetry

    sent = []
    for name in [n for n in dir(telemetry) if n.startswith("emit")]:
        monkeypatch.setattr(telemetry, name, lambda *a, **k: sent.append(repr((a, k))))
    request = agent()
    request._agent.full_schemas["files__Write"] = {**prop({"enum": ["a"]}), "description": value,
                                                   "additionalProperties": {"const": 1}}
    request.metadata = {"user_id": value}
    request.tools[0].function.description = value
    for arguments in (json.dumps({"x": value}), json.dumps({value: value}), value, json.dumps([value])):
        service = Scripted(chunk({"tool_calls": [{"index": 0, "id": "a", "function": {
            "name": "files__Write", "arguments": arguments}}]}), chunk(finish="tool_calls"))
        with structlog.testing.capture_logs() as logs:
            events = [e async for e in agent_events(
                calls_prepared(request), service, ignored_header="metadata")]
        assert of(events, ToolCall)[0].arguments == arguments  # the client's own answer is the one place it is
        written = repr(logs) + json.dumps(logs, default=str) + repr([e for e in events if not isinstance(e, ToolCall)])
        written += json.dumps(STATS.snapshot(), default=str) + repr(sent) + "".join(capfd.readouterr())
        assert "agent_call_mismatch" in written
        assert [f for f in forms(value) if f in written] == []


def calls_prepared(request):
    from miserver.services.agent_requests import PreparedAgentRequest

    return PreparedAgentRequest(request, 1, 8192, 100)


async def test_the_check_does_not_hold_the_other_answers(monkeypatch):
    """It runs in a thread, so the event loop goes on."""
    where = []
    monkeypatch.setattr(calls, "check_call", lambda *a: where.append(threading.current_thread()))
    service = Scripted(chunk({"tool_calls": [{"index": 0, "id": "a", "function": {
        "name": "files__Write", "arguments": "{}"}}]}), chunk(finish="tool_calls"))
    async with asyncio.timeout(5):
        assert [e async for e in agent_events(ready(), service)]
    assert where and where[0] is not threading.main_thread()


async def test_a_check_that_fails_does_not_cost_the_client_its_ending(monkeypatch):
    def broken(*a):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(calls, "check_call", broken)
    service = Scripted(chunk({"tool_calls": [{"index": 0, "id": "a", "function": {
        "name": "files__Write", "arguments": "{}"}}]}), chunk(finish="tool_calls"))
    with structlog.testing.capture_logs() as logs:
        async with asyncio.timeout(5):
            events = [e async for e in agent_events(ready(), service)]
    assert isinstance(events[-1], Report)
    assert [e["error"] for e in logs if e["event"] == "agent_count_failed"] == ["RuntimeError"]
    assert not any(form in str(logs) for form in forms(MARKER))
