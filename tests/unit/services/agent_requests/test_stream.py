"""An agent's answer as events (057 FR-057.18 to FR-057.21, FR-057.27). Interval and failures are shortened, not faked."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
import structlog

from miserver.core.errors import ModelBusyError
from miserver.services.agent_requests import (
    Failed,
    Finished,
    KeepAlive,
    ReasoningDelta,
    Report,
    Started,
    TextDelta,
    ToolCall,
    agent_events,
    prepare,
)
from miserver.services.agent_requests.prepare import PreparedAgentRequest
from tests.unit.f25_fixtures import clear_loaded, make_client, model_row
from tests.unit.services.agent_requests.test_prepare import HF_USER, Window, agent, gguf
from tests.unit.services.test_gguf_tool_calls import NO_THINK, FakeLlamaCpp
from tests.unit.services.test_tool_calls import served

pytestmark = pytest.mark.usefixtures("app_db")
GOLDENS = Path(__file__).resolve().parents[3] / "fixtures" / "goldens" / "pre057"
STREAMS = sorted(p for p in GOLDENS.glob("*_stream.json") if json.loads(p.read_text())["body"][0].startswith("data:"))
CALL = "\n<function=files__Write>\n<parameter=text>\nhi\n</parameter>\n</function>\n</tool_call>"
FORCED = {"tool_choice": "required", "chat_template_kwargs": NO_THINK}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


class Scripted:
    """An inference service whose stream is the given lines. An exception in the list is raised there."""

    def __init__(self, *lines: Any) -> None:
        self.lines, self.closed = lines, False

    async def stream_chat_completion(self, request, *, client=None):
        try:
            for line in self.lines:
                if isinstance(line, BaseException):
                    raise line
                yield line
        finally:
            self.closed = True


def ready(**over: Any) -> PreparedAgentRequest:
    return PreparedAgentRequest(agent(**over), 1, 8192, 100)


def chunk(delta: dict | None = None, finish: str | None = None, **more: Any) -> str:
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}], **more}) + "\n\n"


def of(events: list, kind: type) -> list:
    return [e for e in events if isinstance(e, kind)]


def endings(events: list) -> list:
    return of(events, (Report, Failed))  # type: ignore[arg-type]


# --- chunks to events ------------------------------------------------------------------------


@pytest.mark.parametrize("path", STREAMS, ids=lambda p: p.stem)
async def test_chats_recorded_stream_gives_the_same_answer_as_chats_recorded_whole_answer(path):
    """The lines are what the real generators sent, so a stand-in's form cannot drift from them."""
    whole = json.loads("".join(json.loads((GOLDENS / path.name.replace("_stream", "_whole")).read_text())["body"]))
    message, usage = whole["choices"][0]["message"], whole["usage"]
    events = [e async for e in agent_events(ready(), Scripted(*json.loads(path.read_text())["body"]))]
    assert isinstance(events[0], Started) and endings(events) == [events[-1]] and isinstance(events[-1], Report)
    assert "".join(e.text for e in of(events, TextDelta)).strip() == (message.get("content") or "").strip()
    assert "".join(e.text for e in of(events, ReasoningDelta)).strip() == (message.get("reasoning_content") or "").strip()
    assert [(c.name, c.arguments) for c in of(events, ToolCall)] == [
        (c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []]
    [finished] = of(events, Finished)
    assert finished.reason == whole["choices"][0]["finish_reason"]
    assert finished.usage["completion_tokens"] == usage["completion_tokens"]


async def test_a_call_split_over_chunks_is_one_event_with_the_clients_name():
    service = Scripted(
        chunk({"tool_calls": [{"index": 1, "id": "b", "function": {"name": "other", "arguments": "{}"}}]}),
        chunk({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "files__Write", "arguments": '{"te'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'xt": "x"}'}}]}), chunk(finish="tool_calls"))
    events = [e async for e in agent_events(ready(), service)]
    assert of(events, ToolCall) == [ToolCall("a", "Write", "files", '{"text": "x"}'), ToolCall("b", "other", None, "{}")]


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_a_real_engines_call_arrives_under_the_clients_name(monkeypatch, engine):
    if engine == "gguf":
        FakeLlamaCpp(monkeypatch)
        service, over = gguf(Window(script=[CALL])), FORCED
    else:
        reply = '<tool_call>\n{"name": "files__Write", "arguments": {"text": "hi"}}\n</tool_call>'
        service, over = served("hermes", reply), {"messages": HF_USER}
    events = [e async for e in agent_events(await prepare(agent(**over), 500, service), service)]
    [call] = of(events, ToolCall)
    assert (call.namespace, call.name, json.loads(call.arguments)) == ("files", "Write", {"text": "hi"}) and call.id
    assert of(events, Finished)[0].reason == "tool_calls" and isinstance(events[-1], Report)


# --- the start, and silence ------------------------------------------------------------------


async def until(events: Any, kind: type) -> list:
    out = []
    async with asyncio.timeout(10):
        async for event in events:
            out.append(event)
            if isinstance(event, kind):
                return out
    raise AssertionError(f"no {kind.__name__} in {out}")


async def test_the_first_event_and_keep_alives_come_while_another_request_holds_the_slot():
    llama = Window(script=["forever", "mine"])
    service = gguf(llama)
    other = agent_events(await prepare(agent(False, chat_template_kwargs=NO_THINK), None, service), service)
    await until(other, TextDelta)
    mine = agent_events(await prepare(agent(False), None, service), service, keepalive_s=0.02)
    assert isinstance(await asyncio.wait_for(anext(mine), 1), Started)
    assert [type(await asyncio.wait_for(anext(mine), 1)) for _ in range(2)] == [KeepAlive, KeepAlive]
    assert len(llama.records) == 1
    await other.aclose()
    assert isinstance((await until(mine, Report))[-1], Report) and llama.max_busy == 1


@pytest.mark.parametrize("silence", ["reading the prompt", "a withheld call"])
async def test_keep_alives_come_during(monkeypatch, silence):
    FakeLlamaCpp(monkeypatch)
    calls = silence == "a withheld call"
    service = gguf(Window(script=[CALL if calls else "hi"], prefill_s=0.3))
    request = agent(**FORCED) if calls else agent(False)
    events = [e async for e in agent_events(await prepare(request, 500, service), service, keepalive_s=0.03)]
    first = next(i for i, e in enumerate(events) if isinstance(e, (ToolCall, TextDelta, ReasoningDelta)))
    assert len(of(events[:first], KeepAlive)) >= 3


async def test_no_keep_alive_is_sent_while_events_flow():
    service = gguf(Window(script=["x" * 200]))
    events = [e async for e in agent_events(await prepare(agent(False), 500, service), service, keepalive_s=5)]
    assert not of(events, KeepAlive)


# --- the ending ------------------------------------------------------------------------------


ERROR = 'data: {"error": {"message": "no", "type": "invalid_request_error", "code": "context_length_exceeded"}}\n\n'


@pytest.mark.parametrize("lines, code, status", [
    ([RuntimeError("secret")], "internal_error", 500),
    ([ModelBusyError("busy")], "model_busy", 503),
    ([ERROR, "data: [DONE]\n\n"], "context_length_exceeded", 400),
    ([chunk({"content": "a"}), RuntimeError("secret")], "internal_error", 500),
    ([chunk({"content": "a"}), ERROR, chunk({"content": "late"}), "data: [DONE]\n\n"], "context_length_exceeded", 400),
    ([chunk({"content": "a"})], "stream_ended_early", 500),
    ([], "stream_ended_early", 500),
    ([chunk({"content": "a"}), chunk(finish="stop"), RuntimeError("secret")], "internal_error", 500),
    (["data: not json\n\n"], "internal_error", 500),
], ids=["at the start", "a refusal", "an error chunk", "part-way", "an error chunk part-way", "no finish", "nothing",
        "after the finish", "an unreadable chunk"])
async def test_a_failure_at_any_stage_gives_one_ending(lines, code, status):
    unhandled: list = []
    asyncio.get_running_loop().set_exception_handler(lambda _l, c: unhandled.append(c))
    service = Scripted(*lines)
    with structlog.testing.capture_logs() as logs:
        events = [e async for e in agent_events(ready(), service)]
    assert endings(events) == [events[-1]]
    assert (events[-1].code, events[-1].status) == (code, status)
    assert "secret" not in str(events) + str(logs)  # an exception may quote what it was given
    assert not any(e.get("exc_info") for e in logs) and "late" not in str(events) and service.closed
    await asyncio.sleep(0)
    assert unhandled == []


async def test_a_stream_stopped_from_outside_still_ends():
    service = Scripted(chunk({"content": "a"}), asyncio.CancelledError())
    async with asyncio.timeout(5):
        events = [e async for e in agent_events(ready(), service, keepalive_s=0.02)]
    assert endings(events) == [events[-1]] and events[-1].code == "stream_ended_early"


async def test_a_report_that_cannot_be_built_does_not_fail_a_complete_answer(monkeypatch):
    monkeypatch.setattr("miserver.api.provenance.report_fields", lambda *a, **k: 1 / 0)
    events = [e async for e in agent_events(ready(), Scripted(chunk({"content": "a"}), chunk(finish="stop")))]
    assert events[-1] == Report({})


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
def test_the_report_states_what_chats_headers_state(engine):
    """M-13: built in the task that reads the events, it has no served model and no steering."""
    body = {"model": "tiny", "messages": HF_USER, "max_tokens": 20}
    service = gguf(Window(script=["hi", "hi"])) if engine == "gguf" else served("hermes", "hi")
    client, _ = make_client(service, model_row(gguf_files=["m.gguf"] if engine == "gguf" else None))
    answer = client.post("/v1/chat/completions", json=body)
    assert answer.status_code == 200, answer.text
    sent = {re.sub("-", "_", k.lower().removeprefix("x-millm-")): v
            for k, v in answer.headers.items() if k.lower().startswith("x-millm-")}

    async def run() -> list:
        return [e async for e in agent_events(await prepare(agent(False, messages=HF_USER), 20, service), service,
                                              ignored_header="top_k")]

    *_, report = asyncio.run(run())
    assert report.fields.pop("ignored_fields") == "top_k"
    assert report.fields == sent and {"model", "steering", "backend"} <= set(sent)
    assert sent["steering"] == "none" and sent["model"].startswith('"tiny"' if '"' in sent["model"] else "tiny")


# --- leaving ---------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["closed", "cancelled"])
@pytest.mark.parametrize("phase", ["text", "call"])
async def test_leaving_frees_the_slot_only_after_the_engine_has_stopped(monkeypatch, how, phase):
    """M-11. The first step cannot be interrupted, as a prompt being read cannot."""
    FakeLlamaCpp(monkeypatch)
    llama = Window(script=["forever", "next"], prefill_s=0.3)
    service = gguf(llama)
    request = agent(**FORCED) if phase == "call" else agent(False)
    events = agent_events(await prepare(request, 5000, service), service)

    async def read() -> None:
        async for _ in events:
            pass

    reader = asyncio.create_task(read())
    assert await asyncio.to_thread(llama.in_prefill.wait, 5)
    if how == "cancelled":
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
    else:
        reader.cancel()
        await asyncio.wait({reader})
        await events.aclose()
    [record] = llama.records
    assert record["ended_at"] is not None and not record["capped"]
    after = [e async for e in agent_events(await prepare(agent(False), 50, service), service)]
    assert isinstance(after[-1], Report) and llama.max_busy == 1


async def test_closing_between_events_stops_the_engine():
    llama = Window(script=["forever"])
    service = gguf(llama)
    events = agent_events(await prepare(agent(False, chat_template_kwargs=NO_THINK), None, service), service)
    await until(events, TextDelta)
    await asyncio.wait_for(events.aclose(), 5)
    assert llama.records[0]["ended_at"] is not None and not llama.records[0]["capped"]
    assert not service._request_queue._semaphore.locked()


async def test_closing_before_the_model_is_asked_starts_nothing():
    service = Scripted(chunk(finish="stop"))
    events = agent_events(ready(), service)
    assert isinstance(await anext(events), Started)
    await events.aclose()
    assert service.closed is False


# --- what the caller set ---------------------------------------------------------------------


async def test_the_engine_sees_what_the_endpoint_set_whichever_task_reads():
    """Probe sessions and traces travel in context variables. Lost ones would be silent."""
    import contextvars

    var: contextvars.ContextVar[str] = contextvars.ContextVar("set_by_endpoint", default="lost")

    class Sees(Scripted):
        async def stream_chat_completion(self, request, *, client=None):
            yield chunk({"content": var.get()})
            yield chunk(finish="stop")

    def call() -> Any:
        var.set("kept")
        return agent_events(ready(), Sees())

    events = contextvars.copy_context().run(call)

    async def read() -> list:
        return [e async for e in events]

    assert var.get() == "lost"
    assert of(await asyncio.create_task(read()), TextDelta) == [TextDelta("kept")]


async def test_a_refusal_keeps_its_retry_delay():
    service = Scripted(ModelBusyError("unloading", details={"retry_after_seconds": 7}))
    *_, last = [e async for e in agent_events(ready(), service)]
    assert isinstance(last, Failed) and last.status == 503 and isinstance(last.retry_after, int) and last.retry_after > 0


def test_the_silence_a_client_waits_through_is_fifteen_seconds():
    """PD-057-2."""
    import inspect

    assert inspect.signature(agent_events).parameters["keepalive_s"].default == 15.0
