"""The agent counters (057 FR-057.12, FR-057.29, FR-057.30)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from miserver.core.errors import ModelBusyError
from miserver.services import llamacpp_tools as lt
from miserver.services.agent_requests import Report, TextDelta, agent_events, prepare
from miserver.services.agent_requests.stats import MAX_TOOLS, STATS, AgentStats
from tests.unit.f25_fixtures import clear_loaded
from tests.unit.services.agent_requests.test_prepare import HF_USER, Window, agent, gguf
from tests.unit.services.agent_requests.test_stream import CALL, FORCED, Scripted, chunk, ready, until
from tests.unit.services.test_gguf_tool_calls import NO_THINK, FakeLlamaCpp
from tests.unit.services.test_tool_calls import served

pytestmark = pytest.mark.usefixtures("app_db")
NOT_MEASURED = {"read": None, "reused": None}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


def test_tools_beyond_the_limit_are_counted_together():
    stats = AgentStats()
    for i in range(MAX_TOOLS + 5):
        stats.mismatch(f"t{i}", "type")
    stats.mismatch("t0", "type")
    found = {m["tool"]: m["count"] for m in stats.snapshot()["mismatches"]}
    assert len(found) == MAX_TOOLS + 1 and found["other"] == 5 and found["t0"] == 2


def test_counting_from_several_threads_loses_nothing():
    stats = AgentStats()

    def work(_):
        for i in range(500):
            stats.request("messages")
            stats.error("messages", "busy")
            stats.mismatch(f"t{i % 3}", "type")
            stats.prompt(10, 4)
            stats.snapshot()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    got = stats.snapshot()
    assert got["endpoints"] == [{"endpoint": "messages", "requests": 4000, "errors": {"busy": 4000}}]
    assert sum(m["count"] for m in got["mismatches"]) == 4000
    assert got["prompt_tokens"] == {"total": 40000, "read": 16000, "reused": 24000}


def test_a_snapshot_is_a_copy():
    stats = AgentStats()
    stats.error("messages", "busy")
    stats.snapshot()["endpoints"][0]["errors"]["busy"] = 9
    assert stats.snapshot()["endpoints"][0]["errors"] == {"busy": 1}


def test_what_was_not_measured_is_none_and_never_zero():
    stats = AgentStats()
    stats.prompt(100, None)
    assert stats.snapshot()["prompt_tokens"] == {"total": 100, **NOT_MEASURED}
    stats.prompt(50, 0)
    assert stats.snapshot()["prompt_tokens"] == {"total": 150, "read": 0, "reused": 50}
    stats.prompt(50, 120)  # a phase read the prompt again: nothing was reused, and it takes nothing from the rest
    assert stats.snapshot()["prompt_tokens"] == {"total": 200, "read": 120, "reused": 50}


# --- from an answer --------------------------------------------------------------------------


async def test_requests_and_errors_are_counted_by_endpoint():
    for lines in ([chunk({"content": "x"}), chunk(finish="stop")], [ModelBusyError("later")], []):
        [e async for e in agent_events(ready(), Scripted(*lines))]
    [only] = STATS.snapshot()["endpoints"]
    assert only["endpoint"] == "messages" and only["requests"] == 3
    assert only["errors"] == {"model_busy": 1, "stream_ended_early": 1}


async def test_an_answer_the_client_leaves_is_a_request_and_not_an_error():
    service = gguf(Window(script=["forever"]))
    events = agent_events(await prepare(agent(False, chat_template_kwargs=NO_THINK), None, service), service)
    await until(events, TextDelta)
    await events.aclose()
    assert STATS.snapshot()["endpoints"] == [{"endpoint": "messages", "requests": 1, "errors": {}}]


class Counter:
    """llama.cpp's own counter, moved by `step` at each completion."""

    def __init__(self, monkeypatch, llama, *steps):
        self.n, steps = 1, list(steps)
        original = llama.create_completion

        def completion(*args, stream=False, **kw):
            out = original(*args, stream=stream, **kw)
            if not stream:
                self.n += steps.pop(0)
                return out

            def chunks():  # a stream reads its prompt when it is first pulled, not when it is made
                self.n += steps.pop(0)
                yield from out
            return chunks()

        llama.create_completion = completion
        monkeypatch.setattr(lt, "_read_counter", lambda _: self.n)


@pytest.mark.parametrize("script, steps, read", [
    ([CALL], [7], 7), (["thinking</think>", CALL], [40, 2], 42), ([CALL], [-1], None),
    (["thinking</think>", CALL], [-1, 5], None)],
    ids=["one phase", "two phases", "counter went back", "then forward"])
async def test_tokens_read_are_summed_over_the_phases(monkeypatch, script, steps, read):
    FakeLlamaCpp(monkeypatch)
    llama = Window(script=script)
    Counter(monkeypatch, llama, *steps)
    service = gguf(llama)
    over = FORCED if len(script) == 1 else {"tool_choice": "required"}
    prepared = await prepare(agent(**over), 500, service)
    events = [e async for e in agent_events(prepared, service)]
    assert isinstance(events[-1], Report)
    expected = NOT_MEASURED if read is None else {"read": read, "reused": prepared.prompt_tokens - read}
    assert STATS.snapshot()["prompt_tokens"] == {"total": prepared.prompt_tokens, **expected}


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_a_counter_that_cannot_be_read_gives_none(monkeypatch, engine):  # M-14
    if engine == "gguf":
        FakeLlamaCpp(monkeypatch)
        service, over = gguf(Window(script=[CALL])), FORCED
    else:
        service, over = served("hermes", "hello"), {"messages": HF_USER}
    prepared = await prepare(agent(**over), 500, service)
    [e async for e in agent_events(prepared, service)]
    assert STATS.snapshot()["prompt_tokens"] == {"total": prepared.prompt_tokens, **NOT_MEASURED}


def test_the_counter_is_llama_cpps_own(monkeypatch):
    import sys

    fake = SimpleNamespace(llama_perf_context=lambda ctx: SimpleNamespace(n_p_eval={"c": 12}[ctx]))
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    assert lt._read_counter(SimpleNamespace(_ctx=SimpleNamespace(ctx="c"))) == 12
    assert lt._read_counter(SimpleNamespace()) is None
