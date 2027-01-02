"""The prompt is counted, and the answer limited, before anything is sent (057 FR-057.7, FR-057.15 to FR-057.17)."""

from __future__ import annotations

from typing import Any

import pytest
import structlog

from miserver.core.errors import FieldNotHonouredError, ModelBusyError
from miserver.ml.model_loader import ENGINE_LLAMACPP, LoadedModelState
from miserver.services.agent_requests import (
    AgentChatRequest,
    AgentContext,
    ClientTool,
    Failed,
    Finished,
    agent_events,
    build_tools,
    prepare,
)
from miserver.services.agent_requests.errors import AgentNoModelError, AgentPromptTooLongError
from miserver.services.agent_requests.prepare import fit
from miserver.services.request_queue import QueueFullError
from tests.unit.f25_fixtures import clear_loaded, make_service
from tests.unit.services.test_gguf_abandoned_generation import ForeverLlama
from tests.unit.services.test_gguf_tool_calls import NO_THINK, USER, FakeLlamaCpp
from tests.unit.services.test_tool_calls import USER as HF_USER
from tests.unit.services.test_tool_calls import served

pytestmark = pytest.mark.usefixtures("app_db")
TEXT = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


class Window(ForeverLlama):
    """A GGUF model with a context window."""

    def __init__(self, n_ctx: int = 8192, script: list[str] | None = None, **kw: Any):
        super().__init__(script=script, **kw)
        self.window = n_ctx

    def n_ctx(self) -> int:
        return self.window


def gguf(llama: Window):
    service = make_service(llama, None)
    LoadedModelState().current.engine = ENGINE_LLAMACPP
    return service


def agent(tools: bool = True, **over: Any) -> AgentChatRequest:
    built = build_tools([ClientTool("Write", TEXT, "Write text.", "files")] if tools else [])
    context = AgentContext(endpoint="messages", visible=built.visible, full_schemas=built.full_schemas,
                           names=built.names)
    body = {"model": "tiny", "messages": USER, **({"tools": built.chat_tools} if tools else {}), **over}
    return AgentChatRequest.build(context, **body)


def window_whose_maximum_is(tokens: int) -> int:
    return next(w for w in range(tokens, 2 * tokens + 9) if w - max(2, min(1024, w // 8)) == tokens)


# --- the arithmetic --------------------------------------------------------------------------


@pytest.mark.parametrize("window, maximum", [(32768, 31744), (8192, 7168), (4096, 3584), (100, 88)])
def test_a_prompt_must_leave_room_for_an_answer(window, maximum):
    assert fit(maximum, window, None) == window - maximum - 1
    assert fit(maximum - 1, window, None) == window - maximum
    with pytest.raises(AgentPromptTooLongError) as exc:
        fit(maximum + 1, window, None)
    assert exc.value.message == f"prompt is too long: {maximum + 1} tokens > {maximum} maximum"
    assert exc.value.details["max_prompt_tokens"] == maximum and exc.value.status_code == 400


def test_the_requested_limit_is_used_when_it_fits_and_reduced_when_it_does_not():
    assert [fit(1000, 8192, n) for n in (None, 50, 7191, 7192, 32000)] == [7191, 50, 7191, 7191, 7191]


def test_every_accepted_prompt_gets_at_least_one_token_in_any_window():
    for window in range(1, 200):
        for prompt in range(1, window + 2):
            try:
                limit = fit(prompt, window, None)
            except AgentPromptTooLongError:
                continue
            assert limit >= 1 and prompt + limit < window, (window, prompt)


# --- both engines ----------------------------------------------------------------------------


async def _counted(engine: str, monkeypatch) -> tuple[Any, Any, int, Any]:
    """(service, request, prompt tokens, set the window)."""
    if engine == "gguf":
        FakeLlamaCpp(monkeypatch)
        llama = Window(1_000_000)
        service, request = gguf(llama), agent()
        resize = lambda n: setattr(llama, "window", n)  # noqa: E731
    else:
        service, request = served("hermes", "x"), agent(messages=HF_USER)
        resize = lambda n: setattr(service._model.config, "max_position_embeddings", n)  # noqa: E731
        resize(1_000_000)
    return service, request, (await prepare(request, None, service)).prompt_tokens, resize


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_the_boundary_at_one_below_and_one_above(monkeypatch, engine):
    service, request, tokens, resize = await _counted(engine, monkeypatch)
    window = window_whose_maximum_is(tokens)
    for size in (window, window + 1):
        resize(size)
        ready = await prepare(request, 32000, service)
        assert ready.request.max_tokens == ready.limit == size - tokens - 1  # M-9
        assert ready.window == size and [f for f, _ in ready.adjusted] == ["max_tokens"]
    resize(window - 1)
    with pytest.raises(AgentPromptTooLongError) as exc:
        await prepare(request, 1, service)
    assert exc.value.details["prompt_tokens"] == tokens


async def test_no_limit_means_the_rest_of_the_window_and_a_small_one_is_kept(monkeypatch):
    service, request, tokens, _ = await _counted("gguf", monkeypatch)
    ready = await prepare(request, None, service)
    assert ready.limit == 1_000_000 - tokens - 1 and ready.adjusted == []
    assert (await prepare(request, 7, service)).request.max_tokens == 7
    assert request.max_tokens is None and request._agent.prepared_run is None  # the caller's request is unchanged


async def test_a_large_limit_no_longer_refuses_a_prompt_that_fits_on_transformers():
    service = served("hermes", "Just text.")
    ready = await prepare(agent(messages=HF_USER), 32000, service)
    events = [e async for e in agent_events(ready, service)]
    assert [e for e in events if isinstance(e, Finished)] and not [e for e in events if isinstance(e, Failed)]


async def test_a_model_that_states_no_window_falls_back_with_one_log_line(monkeypatch):
    service = served("hermes", "x")
    monkeypatch.setattr("miserver.services.inference.memory._served_max_context", lambda _config: None)
    with structlog.testing.capture_logs() as logs:
        ready = await prepare(agent(messages=HF_USER), None, service)
        assert ready.window is None and ready.limit == 512
        assert len([e for e in logs if e["event"] == "agent_window_unknown"]) == 1
    assert (await prepare(agent(messages=HF_USER), 9000, service)).limit == 9000


# --- GGUF: the run is kept -------------------------------------------------------------------


@pytest.mark.parametrize("tools", [True, False])
async def test_the_template_is_rendered_once(monkeypatch, tools):
    FakeLlamaCpp(monkeypatch)
    service = gguf(Window(script=["Hello.", "Hello."]))
    made, build = [], service._llamacpp_tool_run
    monkeypatch.setattr(service, "_llamacpp_tool_run", lambda *a, **k: made.append(build(*a, **k)) or made[-1])
    ready = await prepare(agent(tools, chat_template_kwargs=NO_THINK), 100, service)
    assert [e async for e in agent_events(ready, service) if isinstance(e, Finished)]
    assert len(made) == 1


async def test_the_reasoning_allowance_follows_the_fitted_limit(monkeypatch):
    FakeLlamaCpp(monkeypatch)
    service = gguf(Window())
    for limit, budget, allowance, sent in ((2000, None, 1000, None), (2000, 300, 300, 300), (2000, 2000, 1000, 1000)):
        ready = await prepare(agent(max_reasoning_tokens=budget), limit, service)
        assert ready.request._agent.prepared_run.reasoning_allowance == allowance
        assert ready.request.max_reasoning_tokens == sent
        assert [f for f, _ in ready.adjusted] == (["max_reasoning_tokens"] if budget == 2000 else [])


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
async def test_a_reasoning_budget_nothing_reads_is_reported_not_refused(engine):
    tools = engine == "transformers"
    service = served("hermes", "x") if tools else gguf(Window())
    ready = await prepare(agent(tools, max_reasoning_tokens=50, messages=HF_USER), 100, service)
    assert ready.request.max_reasoning_tokens is None
    assert [f for f, _ in ready.adjusted] == ["max_reasoning_tokens"]


@pytest.mark.parametrize("over, param", [
    ({"messages": [*USER, {"role": "assistant", "content": "Let me"}]}, "tools"),
    ({"stop": ["END"]}, "stop"),
])
async def test_what_gguf_cannot_honour_with_tools_is_refused_before_the_answer(monkeypatch, over, param):
    FakeLlamaCpp(monkeypatch)
    with pytest.raises(FieldNotHonouredError) as exc:
        await prepare(agent(**over), 100, gguf(Window()))
    assert exc.value.details["param"] == param


# --- the server's state ----------------------------------------------------------------------


async def test_an_unloading_model_a_full_queue_and_no_model_are_refused(monkeypatch):
    service = gguf(Window())
    service._request_queue._pending = service.request_queue.max_pending
    with pytest.raises(QueueFullError):
        await prepare(agent(False), None, service)
    service._request_queue._pending = 0
    monkeypatch.setattr(service, "_unloading_refusal", lambda: ModelBusyError("unloading"))
    with pytest.raises(ModelBusyError):
        await prepare(agent(False), None, service)
    monkeypatch.undo()
    clear_loaded()
    with pytest.raises(AgentNoModelError):
        await prepare(agent(False), None, service)


async def test_a_run_made_for_a_model_that_was_loaded_again_is_never_used(monkeypatch):
    """Same name, so the name check passes. The new one may have another window."""
    service = gguf(Window())
    ready = await prepare(agent(False), None, service)
    again = Window(script=["no"])
    LoadedModelState().current.model = again
    events = [e async for e in agent_events(ready, service)]
    assert isinstance(events[-1], Failed) and (events[-1].code, events[-1].status) == ("model_busy", 503)
    assert again.records == []


async def test_on_transformers_too_a_model_loaded_again_is_never_used(monkeypatch):
    service = served("hermes", "first")
    ready = await prepare(agent(False, messages=HF_USER), 20, service)
    served("hermes", "second")
    *_, last = [e async for e in agent_events(ready, service)]
    assert isinstance(last, Failed) and (last.code, last.status) == ("model_busy", 503)


async def test_with_continuous_batching_too_a_model_loaded_again_is_never_used(monkeypatch):
    service = served("hermes", "first")
    ready = await prepare(agent(False, messages=HF_USER), 20, service)
    served("hermes", "second")
    monkeypatch.setattr(service, "_use_cbm_for_request", lambda **k: True)
    monkeypatch.setattr(service, "_cbm_stream_chat_completion", lambda request: pytest.fail("the new model was asked"))
    *_, last = [e async for e in agent_events(ready, service)]
    assert isinstance(last, Failed) and (last.code, last.status) == ("model_busy", 503)


async def test_torn_weights_are_refused_before_the_answer(monkeypatch):
    from miserver.core.errors import WeightsTornError

    service = gguf(Window())
    monkeypatch.setattr(service, "_weights_refusal", lambda: WeightsTornError("torn"))
    with pytest.raises(WeightsTornError):
        await prepare(agent(False), None, service)


async def test_a_model_changed_while_waiting_is_an_error():
    service = gguf(Window())
    ready = await prepare(agent(False), None, service)
    LoadedModelState().current.model_name = "other"
    *_, last = [e async for e in agent_events(ready, service)]
    assert isinstance(last, Failed) and last.status == 404 and last.code == "model_not_found"
