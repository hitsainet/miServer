"""An agent's events as an OpenAI response (059 FR-059.3, .8, .10 to .14). M-2, M-4, M-5, M-7, M-8, M-9."""

from __future__ import annotations

import copy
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
from miserver.services.agent_requests.prepare import PreparedAgentRequest
from miserver.services.agent_requests.responses_write import ResponsesWriter, collect, sse
from tests.support.responses_order import check, parse
from tests.unit.services.agent_requests.test_prepare import agent

DONE = Finished("stop", {"completion_tokens": 7})
NAMED = {"type": "function", "function": {"name": "files__Write"}}


def writer(read: int | None = None, tools: bool = True, **request: Any) -> ResponsesWriter:
    made = agent(tools, **request)
    made._agent.prompt_tokens_read = read
    return ResponsesWriter(PreparedAgentRequest(made, 50, 8192, 100))


async def written(*events: Any, **how: Any) -> tuple[list[dict], dict]:
    async def source():
        for event in (Started(), *events):
            yield event

    one = writer(**how)
    # Copied as they come: an event must not change after it was sent.
    sent = [(w, copy.deepcopy(w)) async for w in one.write(source())]
    wire = [w for w, _ in sent]
    assert wire == [w for _, w in sent]
    check(wire)
    assert parse("".join(map(sse, wire))) == wire
    assert one.failure is next((e for e in events if isinstance(e, Failed)), None)

    async def again():
        for w in wire:
            yield w

    return wire, await collect(again())


def kinds(wire: list[dict]) -> list[str]:
    return [e["type"].removeprefix("response.") for e in wire]


async def test_reasoning_text_and_calls():
    wire, response = await written(
        ReasoningDelta("H"), ReasoningDelta("m"), TextDelta("\n\n"), TextDelta("I'll "), TextDelta("write"),
        ToolCall("x", "Write", "files", '{"text": "é"}'), ToolCall("y", "run", None, " "),
        Finished("tool_calls", {"completion_tokens": 7}), Report({"backend": "serial"}))
    text = ["output_item.added", "content_part.added", "{0}.delta", "{0}.delta", "{0}.done", "content_part.done",
            "output_item.done"]
    call = ["output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done"]
    assert kinds(wire) == ["created", "in_progress", *(k.format("reasoning_text") for k in text),
                           *(k.format("output_text") for k in text), *call, *call, "completed"]
    assert all(e["item"]["status"] == "in_progress" for e in wire if e["type"] == "response.output_item.added")
    assert {e["content_index"] for e in wire if "content_index" in e} == {0}

    output = copy.deepcopy(response["output"])
    assert [item.pop("id").split("_")[0] for item in output] == ["rs", "msg", "fc", "fc"]
    calls = [item.pop("call_id") for item in output[2:]]
    assert len(set(calls)) == 2 and all(c.startswith("call_") for c in calls)
    assert output == [
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Hm"}],
         "encrypted_content": None, "status": "completed"},
        {"type": "message", "role": "assistant", "status": "completed", "content": [
            {"type": "output_text", "text": "I'll write", "annotations": [], "logprobs": []}]},
        {"type": "function_call", "name": "Write", "namespace": "files", "arguments": '{"text": "é"}',
         "status": "completed"},
        {"type": "function_call", "name": "run", "arguments": "{}", "status": "completed"}]
    assert next(e for e in wire if e["type"].endswith("arguments.done"))["name"] == "Write"


async def test_the_response_states_the_settings_as_used():
    wire, response = await written(TextDelta("Hi"), DONE, Report({"backend": "serial"}), temperature=0.5, top_p=0.9,
                                   tool_choice=NAMED, parallel_tool_calls=False)
    assert response["id"].startswith("resp_") and response["created_at"] > 1_700_000_000
    assert {k: v for k, v in response.items() if k not in ("id", "created_at", "output")} == {
        "object": "response", "status": "completed", "model": "tiny", "error": None, "incomplete_details": None,
        "max_output_tokens": 100, "temperature": 0.5, "top_p": 0.9, "parallel_tool_calls": False, "store": False,
        "tool_choice": {"type": "function", "name": "Write", "namespace": "files"},
        "usage": {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57}, "miserver": {"backend": "serial"}}
    first = wire[0]["response"]
    assert (first["status"], first["output"], first["usage"]) == ("in_progress", [], None)
    assert first["store"] is False and "miserver" not in first


@pytest.mark.parametrize("how, choice", [
    ({}, "auto"), ({"tool_choice": "required"}, "required"), ({"tools": False}, "none")])
async def test_the_tool_choice_that_applied(how, choice):
    _, response = await written(DONE, Report(), **how)
    assert response["tool_choice"] == choice and response["parallel_tool_calls"] is True
    assert response["output"] == [] and "miserver" not in response


async def test_the_keep_alive_is_an_event_with_a_number_of_its_own():
    wire, _ = await written(
        KeepAlive(), ReasoningDelta("a"), KeepAlive(), KeepAlive(), ReasoningDelta("b"), DONE, Report())
    alive = [e for e in wire if e["type"] == "response.in_progress"]
    assert len(alive) == 4 and len({e["sequence_number"] for e in alive}) == 4
    assert all(e["response"] == alive[0]["response"] for e in alive)
    assert [line[:6] for line in sse(alive[1]).splitlines()[:2]] == ["event:", "data: "]


@pytest.mark.parametrize("read, used, want", [
    (None, {}, {}), (None, {"completion_tokens_details": None}, {}),
    (8, {}, {"input_tokens_details": {"cached_tokens": 42}}), (50, {}, {"input_tokens_details": {"cached_tokens": 0}}),
    (90, {}, {"input_tokens_details": {"cached_tokens": 0}}),
    (None, {"completion_tokens_details": {"reasoning_tokens": 3}}, {"output_tokens_details": {"reasoning_tokens": 3}})])
async def test_usage_states_only_what_was_measured(read, used, want):
    _, response = await written(TextDelta("a"), Finished("stop", {"completion_tokens": 7, **used}), Report(), read=read)
    assert response["usage"] == {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57, **want}


@pytest.mark.parametrize("last", [TextDelta("ab"), ReasoningDelta("ab")])
async def test_a_cut_answer_is_incomplete(last):
    wire, response = await written(ToolCall("x", "W", None, "{}"), last, Finished("length"), Report())
    assert wire[-1]["type"] == "response.incomplete" and response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"} and response["error"] is None
    assert [item["status"] for item in response["output"]] == ["completed", "incomplete"]


@pytest.mark.parametrize("events, types", [
    ([TextDelta("\n\n"), ToolCall("x", "W", None, "{}"), TextDelta("\n")], ["function_call"]),
    ([TextDelta(" \n")], []), ([ReasoningDelta("Hm"), TextDelta("\n")], ["reasoning"])])
async def test_blank_text_is_not_sent(events, types):
    _, response = await written(*events, DONE, Report())
    assert [item["type"] for item in response["output"]] == types


async def test_blank_text_before_a_call_does_not_join_the_text_after_it():
    _, response = await written(TextDelta(" "), ToolCall("x", "W", None, "{}"), TextDelta("Hi"), DONE, Report())
    assert response["output"][1]["content"][0]["text"] == "Hi"


@pytest.mark.parametrize("failed, code, said", [
    # Codex waits for the time the message names, and only with this code.
    (Failed("queue_full", "No.", 503, 4), "rate_limit_exceeded", "No. Please try again in 4s."),
    (Failed("agent_no_model", "No.", 503), "agent_no_model", "No."),
    (Failed("context_length_exceeded", "No.", 400), "context_length_exceeded", "No."),
    (Failed("internal_error", "No."), "internal_error", "No.")])
async def test_a_failure_is_the_last_event(failed, code, said):
    wire, response = await written(ToolCall("x", "W", None, "{}"), TextDelta("a"), failed)
    assert wire[-1]["type"] == "response.failed" and response["status"] == "failed"
    assert response["error"] == {"code": code, "message": said} and response["usage"] is None
    assert [item["type"] for item in response["output"]] == ["function_call"]


# --- the order checker -----------------------------------------------------------------------


@pytest.fixture
async def good() -> list[dict]:
    wire, _ = await written(
        ReasoningDelta("Hm"), TextDelta("a"), TextDelta("b"), ToolCall("x", "W", None, "{}"), DONE, Report())
    return wire


def at(wire: list[dict], kind: str) -> int:
    return next(i for i, e in enumerate(wire) if e["type"] == f"response.{kind}")


def without(wire: list[dict], kind: str) -> list[dict]:
    """The stream with one event gone, and its numbers made good again."""
    gone = at(wire, kind)
    return [{**e, "sequence_number": i} for i, e in enumerate([*wire[:gone], *wire[gone + 1:]])]


async def test_the_order_checker_refuses_a_skipped_number(good):
    gone = at(good, "output_text.delta")
    with pytest.raises(AssertionError, match="has number"):
        check([*good[:gone], *good[gone + 1:]])


@pytest.mark.parametrize("kind, words", [
    ("created", "wrong beginning"), ("output_item.added", "not open"), ("content_part.added", "before the part"),
    ("output_text.delta", "not the done text"), ("reasoning_text.done", "not its text"),
    ("function_call_arguments.done", "its text is not"), ("content_part.done", "its part is not"),
    ("output_item.done", "inside another"), ("completed", "no ending")])
async def test_the_order_checker_refuses_a_missing_event(good, kind, words):
    with pytest.raises(AssertionError, match=words):
        check(without(good, kind))


@pytest.mark.parametrize("after", ["completed", "in_progress"])
async def test_the_order_checker_refuses_anything_after_the_ending(good, after):
    with pytest.raises(AssertionError, match="after the ending"):
        check([*good, {**good[at(good, after)], "sequence_number": len(good)}])


async def test_the_order_checker_compares_the_output(good):
    good[-1] = {**good[-1], "response": {**good[-1]["response"], "output": good[-1]["response"]["output"][1:]}}
    with pytest.raises(AssertionError, match="not the finished items"):
        check(good)
