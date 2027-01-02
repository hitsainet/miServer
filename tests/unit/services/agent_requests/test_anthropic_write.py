"""An agent's events as an Anthropic message (058 FR-058.4 to .6, .10, .12 to .14). M-4, M-5, M-13, M-14."""

from __future__ import annotations

from typing import Any

import pytest

from miserver.services.agent_requests import (
    Failed,
    Finished,
    KeepAlive,
    ReasoningDelta,
    Report,
    Started,
    TextDelta,
    ToolCall,
)
from miserver.services.agent_requests.anthropic_write import AnthropicWriter, collect, sse
from miserver.services.agent_requests.prepare import PreparedAgentRequest
from tests.support.anthropic_order import check, parse
from tests.unit.services.agent_requests.test_prepare import agent

DONE = Finished("stop", {"completion_tokens": 7})


def writer(omit: bool = False, stop: str | None = None) -> AnthropicWriter:
    request = agent()
    request._agent.stop_sequence = stop
    return AnthropicWriter(PreparedAgentRequest(request, 50, 8192, 100), omit_thinking=omit)


async def written(*events: Any, **how: Any) -> tuple[list[dict], dict]:
    async def source():
        for event in (Started(), *events):
            yield event

    wire = [w async for w in writer(**how).write(source())]
    check(wire)
    assert parse("".join(map(sse, wire))) == wire
    return wire, await collect(writer(**how).write(source()))


def deltas(wire: list[dict], kind: str) -> list[dict]:
    return [e["delta"] for e in wire if e["type"] == "content_block_delta" and e["delta"]["type"] == kind]


async def test_thinking_text_and_a_call():
    wire, message = await written(
        ReasoningDelta("H"), KeepAlive(), ReasoningDelta("m"), TextDelta("\n\n"), TextDelta("I'll "), TextDelta("write"),
        ToolCall("x", "Write", "files", '{"text": "é"}'), ToolCall("y", "Write", "files", ""),
        Finished("tool_calls", {"completion_tokens": 7}), Report({"backend": "serial"}))
    start = wire[0]["message"]
    assert start["model"] == "tiny" and start["usage"]["input_tokens"] == 50 and start["id"].startswith("msg_")
    assert deltas(wire, "signature_delta") == [{"type": "signature_delta", "signature": ""}]
    ids = [b.pop("id") for b in message["content"] if b["type"] == "tool_use"]
    assert len(set(ids)) == 2 and all(i.startswith("toolu_") for i in ids)
    assert message["content"] == [
        {"type": "thinking", "thinking": "Hm", "signature": ""}, {"type": "text", "text": "I'll write"},
        {"type": "tool_use", "name": "Write", "input": {"text": "é"}}, {"type": "tool_use", "name": "Write", "input": {}}]
    assert message["stop_reason"] == "tool_use" and message["miserver"] == {"backend": "serial"}
    assert message["usage"] == {"input_tokens": 50, "output_tokens": 7, "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": 0}
    assert wire[-1] == {"type": "message_stop", "miserver": {"backend": "serial"}}


async def test_the_keep_alive_is_an_event():
    """057 FR-057.19: a client's idle timer does not count a comment."""
    wire, _ = await written(KeepAlive(), ReasoningDelta("a"), KeepAlive(), TextDelta("b"), DONE, Report())
    assert wire[1] == {"type": "ping"} and [e["type"] for e in wire].count("ping") == 2


async def test_omitted_thinking_has_a_block_and_no_text():
    wire, message = await written(ReasoningDelta("secret"), TextDelta("Hi"), DONE, Report(), omit=True)
    assert deltas(wire, "thinking_delta") == [] and "secret" not in str(wire)
    assert message["content"] == [{"type": "thinking", "thinking": "", "signature": ""}, {"type": "text", "text": "Hi"}]
    assert "miserver" not in message


@pytest.mark.parametrize("events, content", [
    ([TextDelta("\n\n"), ToolCall("x", "W", None, "{}")], ["tool_use"]),
    ([ToolCall("x", "W", None, "{}"), TextDelta("\n")], ["tool_use"]),
    ([], ["text"]), ([TextDelta(" \n")], ["text"]), ([ReasoningDelta("Hm")], ["thinking", "text"])])
async def test_blank_text_is_not_sent_and_a_message_is_never_empty(events, content):
    wire, message = await written(*events, DONE, Report())
    assert [b["type"] for b in message["content"]] == content and deltas(wire, "text_delta") == []


@pytest.mark.parametrize("reason, stop, want", [
    ("stop", None, ("end_turn", None)), ("stop", "END", ("stop_sequence", "END")),
    ("length", None, ("max_tokens", None)), ("tool_calls", None, ("tool_use", None))])
async def test_why_it_stopped(reason, stop, want):
    _, message = await written(TextDelta("a"), Finished(reason), Report(), stop=stop)
    assert (message["stop_reason"], message["stop_sequence"]) == want


@pytest.mark.parametrize("failed, kind", [
    (Failed("x", "No.", 500), "api_error"), (Failed("queue_full", "No.", 503, 4), "overloaded_error"),
    (Failed("agent_no_model", "No.", 503), "api_error"), (Failed("x", "No.", 400), "invalid_request_error")])
async def test_a_failure_is_the_last_event(failed, kind):
    async def source():
        for event in (Started(), TextDelta("a"), failed):
            yield event

    one = writer()
    wire = [w async for w in one.write(source())]
    check(wire)
    assert wire[-1] == {"type": "error", "error": {"type": kind, "message": "No."}} and one.failure is failed


async def test_arguments_that_are_not_json_arrive_as_written():
    _, message = await written(ToolCall("x", "W", None, '{"a": '), DONE, Report())
    assert message["content"][0]["input"] == '{"a": '


START = {"type": "message_start", "message": {}}


def _block(kind: str, index: int = 0) -> dict:
    return {"type": "content_block_start", "index": index, "content_block": {"type": kind}}


def _delta(kind: str) -> dict:
    return {"type": "content_block_delta", "index": 0, "delta": {"type": kind}}


STOP = {"type": "content_block_stop", "index": 0}
ENDING = [{"type": "message_delta"}, {"type": "message_stop"}]


@pytest.mark.parametrize("broken, words", [
    ([START, _block("text"), STOP, *ENDING, {"type": "ping"}], "after the ending"),
    ([START, _block("text"), _block("text", 1)], "inside another"),
    ([START, _block("text"), _delta("thinking_delta")], "wrong type"),
    ([START, _block("text", 1)], "skipped"),
    ([START, _block("text"), STOP, *ENDING, {"type": "error"}], "after the ending"),
    ([START, _block("text"), STOP, ENDING[0]], "no ending"),
    ([START, *ENDING], "no content")])
def test_the_order_checker_refuses(broken, words):
    with pytest.raises(AssertionError, match=words):
        check(broken)
