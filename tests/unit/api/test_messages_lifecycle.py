"""The model and the client may both leave while an agent's request is read or answered (058 review, 2027-01-02)."""

from __future__ import annotations

import asyncio
import dataclasses
import contextlib
import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

from miserver.api.routes.agents import client as client_module
from miserver.api.routes.agents import messages as route
from miserver.api.routes.agents import serve
from miserver.ml.model_loader import LoadedModelState
from miserver.services.agent_requests import build
from tests.support.agent_api import ENGINES, TOOL, Rig, says
from tests.unit.api.test_messages_route import until
from tests.unit.f25_fixtures import clear_loaded

pytestmark = pytest.mark.usefixtures("app_db")
COUNT, ANSWER = "/v1/messages/count_tokens", "/v1/messages"


@pytest.fixture(autouse=True)
def _empty_slot():
    clear_loaded()
    yield
    clear_loaded()


# --- the model leaves ------------------------------------------------------------------------


CHAT = "/v1/chat/completions"
CHAT_TOOL = {"type": "function", "function": {"name": "Write", "parameters": TOOL["input_schema"]}}
DOCUMENT = {"type": "json_schema", "json_schema": {"name": "x", "schema": TOOL["input_schema"]}}


@pytest.mark.parametrize("path, body, read", [
    (COUNT, {"tools": [TOOL]}, "tokenize"), (COUNT, {"tools": [TOOL]}, "grammar"),
    (ANSWER, {"tools": [TOOL], "max_tokens": 9}, "tokenize"),
    (CHAT, {"tools": [CHAT_TOOL]}, "tokenize"), (CHAT, {"response_format": DOCUMENT}, "native"),
])
def test_an_unload_waits_for_what_reads_the_model(monkeypatch, path, body, read):
    """`Llama.close()` frees the vocabulary. A count that is reading it then ends the process, not the request."""
    rig = Rig(monkeypatch, "gguf")
    reading, go_on, order = threading.Event(), threading.Event(), []
    where = {"tokenize": (rig.llama, "tokenize"), "grammar": (type(rig.service), "_llamacpp_call_grammar"),
             "native": (sys.modules["llama_cpp"], "llama_sampler_init_grammar")}[read]
    real = getattr(*where)

    def slow(*args, **kwargs):
        reading.set()
        assert go_on.wait(10)
        order.append("read")
        return real(*args, **kwargs)

    monkeypatch.setattr(*where, slow)
    monkeypatch.setattr(rig.llama, "close", lambda: order.append("closed"), raising=False)
    answers = []
    asking = threading.Thread(target=lambda: answers.append(rig.post(path, **body)))
    asking.start()
    assert reading.wait(10)
    state = LoadedModelState()
    state.begin_unload()
    unloading = threading.Thread(target=state.clear)
    unloading.start()
    unloading.join(0.3)
    assert unloading.is_alive() and "closed" not in order
    go_on.set()
    unloading.join(10)
    asking.join(10)
    assert order[-1] == "closed" and not state.is_loaded
    # The number, when the count ended before the model was closed. Never 500.
    assert answers[0].status_code in ((503, 529) if path != COUNT else (200, 503, 529)), answers[0].text


def test_a_model_being_closed_takes_no_new_reader_and_a_reader_may_read_again(monkeypatch):
    from miserver.core.errors import ModelBusyError

    rig = Rig(monkeypatch, "gguf")
    state, refused = LoadedModelState(), []

    def closing():
        try:
            with state.reading():
                refused.append("read a model that was being freed")
        except ModelBusyError:
            refused.append("refused")

    with state.reading(), state.reading() as loaded:
        assert loaded.model is rig.llama
    monkeypatch.setattr(rig.llama, "close", closing, raising=False)
    state.clear()
    assert refused == ["refused"]
    with pytest.raises(ModelBusyError), state.reading():
        pass


def test_a_reader_that_never_ends_keeps_the_model(monkeypatch):
    """Closing it under the reader would end the process. The unload fails, and the model serves on."""
    from miserver.core.errors import ModelBusyError
    from miserver.ml import loaded_model

    rig, closed, said = Rig(monkeypatch, "gguf", *says("gguf", "one")), [], []
    monkeypatch.setattr(loaded_model, "_READERS_TIMEOUT_S", 0.05)
    monkeypatch.setattr(rig.llama, "close", lambda: closed.append(1), raising=False)
    monkeypatch.setattr(loaded_model._ml.logger, "error", lambda event, **_: said.append(event))
    state = LoadedModelState()
    state.begin_unload()
    with held_by_another_thread(state), pytest.raises(ModelBusyError):
        state.clear()
    assert not closed and said == ["model_unload_gave_up"]
    assert rig.post(tools=[TOOL], max_tokens=9).status_code == 200
    state.clear()
    assert closed and not state.is_loaded


def test_reads_that_overlap_do_not_hold_an_unload_back(monkeypatch):
    from miserver.core.errors import ModelBusyError

    rig, inside = Rig(monkeypatch, "gguf"), []
    state = LoadedModelState()
    monkeypatch.setattr(rig.llama, "close", lambda: inside.append(state._readers), raising=False)

    def read_on():
        with contextlib.suppress(ModelBusyError):
            while True:
                with state.reading(), state.reading():
                    time.sleep(0.03)

    readers = [threading.Thread(target=read_on, daemon=True) for _ in range(4)]
    for thread in readers:
        thread.start()
        time.sleep(0.01)
    begun = time.monotonic()
    state.clear()
    assert inside == [0] and time.monotonic() - begun < 5
    for thread in readers:
        thread.join(5)
        assert not thread.is_alive()


def test_a_thread_that_reads_may_read_again_while_an_unload_waits(monkeypatch):
    Rig(monkeypatch, "gguf")
    state = LoadedModelState()
    with state.reading():
        unloading = threading.Thread(target=state.clear)
        unloading.start()
        until(lambda: state._closing)
        with state.reading() as loaded:
            assert loaded is not None
    unloading.join(5)
    assert not state.is_loaded


def test_an_unload_that_takes_long_leaves_the_server_answering(monkeypatch):
    """It was started a second time on the event loop, which then waited with every request."""
    from miserver.ml.model_loader import ModelLoader
    from miserver.services.model_service import ModelService

    rig, state, gaps = Rig(monkeypatch, "gguf"), LoadedModelState(), []
    service = ModelService(repository=AsyncMock(), downloader=MagicMock(), loader=ModelLoader(),
                           inference_service=rig.service)
    service.get_model = AsyncMock(return_value=MagicMock(id=1))
    service._release_dependents = AsyncMock()
    monkeypatch.setattr(rig.service, "on_model_unloading", lambda: None, raising=False)
    begun = []
    real = service._unload_worker
    service._unload_worker = lambda model_id: begun.append(1) or real(model_id)

    async def run():
        async def beat():
            last = time.monotonic()
            while True:
                await asyncio.sleep(0.01)
                gaps.append(time.monotonic() - last)
                last = time.monotonic()

        beating = asyncio.create_task(beat())
        with contextlib.suppress(TypeError):  # what follows the unload reads a row that is a stand-in here
            await service.unload_model(state.loaded_model_id, timeout=0.1)
        beating.cancel()

    with held_by_another_thread(state, 1.5):
        asyncio.run(run())
    assert begun == [1] and not state.is_loaded and max(gaps) < 0.7


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path", [ANSWER, COUNT])
@pytest.mark.parametrize("when", ["get_model", "offer_tools"])
@pytest.mark.parametrize("then", ["nothing", "another", "the same again"])
def test_a_model_that_goes_while_the_request_is_read(monkeypatch, engine, path, when, then):
    """One clear refusal, never a 500, and never a number worked out on the next model."""
    rig = Rig(monkeypatch, engine, "a")
    state, loaded = LoadedModelState(), LoadedModelState().current

    def change():
        clear_loaded()
        if then != "nothing":
            state.set(SimpleNamespace(**{**vars(loaded), "model_name": "tiny" if then == "the same again" else "other"}))

    if when == "get_model":
        row = rig.models.get_model.return_value

        async def get_model(_):
            change()
            return row

        rig.models.get_model = get_model
    else:
        real = serve.offer_tools

        async def offer_tools(*args):
            tools = await real(*args)
            change()
            return tools

        monkeypatch.setattr(serve, "offer_tools", offer_tools)
    answer = TestClient(rig.client.app, raise_server_exceptions=False).post(
        path, json={"model": "tiny", "messages": [{"role": "user", "content": "Hi"}]})
    expected = {"nothing": (503, "false"), "another": (404, None), "the same again": (529, None)}[then]
    assert answer.status_code == expected[0] and answer.json()["type"] == "error", answer.text
    if expected[1]:
        assert answer.headers["x-should-retry"] == expected[1]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path, at", [
    (COUNT, "offer_tools"), (COUNT, "map_parts"), (COUNT, "to_chat_messages"), (ANSWER, "map_parts"),
    (ANSWER, "to_chat_messages"), (ANSWER, "prepare"), (ANSWER, "pre_generation"), (ANSWER, "resolve_request_meta")])
@pytest.mark.parametrize("stream", [True, False])
def test_a_model_that_goes_after_any_step_is_never_an_internal_error(monkeypatch, engine, path, at, stream):
    rig = Rig(monkeypatch, engine, *says(engine, "x"))
    real = route._MESSAGES.map_parts if at == "map_parts" else getattr(serve, at)

    async def later(*args, **kwargs):
        result = await real(*args, **kwargs)
        clear_loaded()
        return result

    def now(*args, **kwargs):
        result = real(*args, **kwargs)
        clear_loaded()
        return result

    if at == "map_parts":
        monkeypatch.setattr(route, "_MESSAGES", dataclasses.replace(route._MESSAGES, map_parts=now))
    else:
        monkeypatch.setattr(serve, at, later if asyncio.iscoroutinefunction(real) else now)
    answer = TestClient(rig.client.app, raise_server_exceptions=False).post(path, json={
        "model": "tiny", "max_tokens": 9, "messages": [{"role": "user", "content": "Hi"}],
        **({"stream": stream} if path == ANSWER else {})})
    if stream and path == ANSWER and at in ("prepare", "pre_generation", "resolve_request_meta"):
        assert answer.status_code == 200 and "event: error" in answer.text
    else:
        assert answer.status_code in ((503,) if path == COUNT or at in ("map_parts", "to_chat_messages") else (503, 529))
    assert "No model is loaded" in answer.text or "was unloaded" in answer.text, answer.text


def test_the_template_of_the_model_that_is_kept_open_is_used(monkeypatch):
    """Nothing reads the model while the conversation is mapped, so it may go then."""
    rig, real = Rig(monkeypatch, "gguf"), serve.chat_template
    held = []
    monkeypatch.setattr(serve, "chat_template", lambda i: held.append(i._model_state._readers) or real(i))
    assert rig.post(COUNT).status_code == 200 and held == [1]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_prompt_is_counted_with_the_model_kept_open(monkeypatch, engine):
    rig, held = Rig(monkeypatch, engine), []
    name = "_llamacpp_tool_run" if engine == "gguf" else "_chat_prompt"
    real = getattr(type(rig.service), name)
    monkeypatch.setattr(type(rig.service), name,
                        lambda self, *a, **k: held.append(self._model_state._readers) or real(self, *a, **k))
    assert rig.post(COUNT).status_code == 200 and held[0] >= 1


def test_tools_sent_while_an_unload_waits_are_asked_to_try_again(monkeypatch):
    rig, state = Rig(monkeypatch, "gguf"), LoadedModelState()
    state.begin_unload()
    with held_by_another_thread(state):
        unloading = threading.Thread(target=state.clear)
        unloading.start()
        until(lambda: state._closing)
        answer = rig.post(COUNT, tools=[TOOL])
    unloading.join(5)
    assert answer.status_code == 529, answer.text


@pytest.mark.parametrize("engine", ENGINES)
def test_a_count_that_outlives_its_model_gives_no_number(monkeypatch, engine):
    rig = Rig(monkeypatch, engine)
    real = route.count_prompt

    async def count_prompt(*args):
        number = await real(*args)
        clear_loaded()
        return number

    monkeypatch.setattr(route, "count_prompt", count_prompt)
    assert rig.post(COUNT).status_code == 503


def test_a_model_that_goes_just_before_its_prompt_is_counted(monkeypatch):
    rig = Rig(monkeypatch, "gguf")
    monkeypatch.setattr(type(rig.service), "_refuse_unsupported_llamacpp_request", lambda *a, **k: clear_loaded())
    answer = rig.post(COUNT)
    assert answer.status_code == 503 and answer.headers["x-should-retry"] == "false"


def test_a_model_marked_for_unload_is_not_counted(monkeypatch):
    rig = Rig(monkeypatch, "gguf")
    real = route.count_prompt

    async def count_prompt(*args):
        LoadedModelState().begin_unload()
        return await real(*args)

    monkeypatch.setattr(route, "count_prompt", count_prompt)
    assert rig.post(COUNT).status_code == 529


def test_what_was_learned_of_a_tool_belongs_to_one_model(monkeypatch):
    built = []
    for _ in range(2):
        rig = Rig(monkeypatch, "gguf")
        real = type(rig.service)._llamacpp_call_grammar
        with monkeypatch.context() as patch:
            patch.setattr(type(rig.service), "_llamacpp_call_grammar", lambda *a, **k: built.append(1) or real(*a, **k))
            assert rig.post(COUNT, tools=[TOOL]).status_code == 200
            assert rig.post(COUNT, tools=[TOOL]).status_code == 200
        clear_loaded()
    assert len(built) == 2


# --- the client leaves -----------------------------------------------------------------------


@pytest.mark.parametrize("stream", [True, False])
def test_a_client_that_leaves_stops_a_transformers_model(monkeypatch, stream):
    """Claude Code asks again without streaming after a broken stream, and that form had nothing to notice it left."""
    rig = Rig(monkeypatch, "transformers", "x")
    started, ended, steps = threading.Event(), threading.Event(), []
    letter = rig.service._tokenizer("a", add_special_tokens=False)["input_ids"][0]

    def generate(input_ids=None, streamer=None, stopping_criteria=None, **_):
        started.set()
        streamer.put(input_ids[0])
        for i in range(400):
            time.sleep(0.01)
            steps.append(i)
            token = torch.tensor([[letter]])
            input_ids = torch.cat([input_ids, token], 1)
            streamer.put(token[0])
            if any(bool(torch.as_tensor(c(input_ids, None)).any()) for c in stopping_criteria):
                break
        streamer.end()
        ended.set()
        return input_ids

    monkeypatch.setattr(rig.service._model, "generate", generate, raising=False)
    with serving(rig) as port:
        leave(port, {"model": "tiny", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5000,
                     "stream": stream}, started)
        assert ended.wait(10) and len(steps) < 200
        until(lambda: rig.service.request_queue.pending_count == 0)


def test_work_has_ended_when_the_client_is_given_up():
    """Its slot must be free by then. Also when the request itself is cancelled."""
    log = []

    async def work():
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.05)
            log.append("ended")

    async def run(leaves: bool):
        async def receive():
            if leaves:
                return {"type": "http.disconnect"}
            await asyncio.sleep(30)

        request = SimpleNamespace(receive=receive, url=SimpleNamespace(path="/x"))
        with anyio.move_on_after(None if leaves else 0.02) as scope:  # as the server cancels: every wait fails
            assert await client_module.unless_client_leaves(work(), request) is None
        assert scope.cancelled_caught is not leaves
        assert log == ["ended"]

    asyncio.run(run(True))
    log.clear()
    asyncio.run(run(False))


def test_the_events_are_closed_when_the_server_cancels_the_answer():
    """Under a cancelled scope every wait fails at once, the one that closes the events too."""
    closed = []

    async def lines():
        try:
            yield "x"
        finally:
            await asyncio.sleep(0.01)
            closed.append(1)

    async def run():
        async def never(*_):
            await asyncio.sleep(30)

        async def send(message):  # the client reads nothing more, so the events wait where they were sent
            if message["type"] == "http.response.body":
                await asyncio.sleep(30)

        with anyio.move_on_after(0.05):
            await client_module.EventStream(lines(), {})({"type": "http", "asgi": {"spec_version": "2.4"}}, never, send)

    asyncio.run(run())
    assert closed == [1]


def test_the_route_answers_a_stream_with_the_class_that_closes_it(monkeypatch):
    rig, closed = Rig(monkeypatch, "gguf", *says("gguf", "one")), []

    class Watched(client_module.EventStream):
        async def __call__(self, *args):
            await super().__call__(*args)
            closed.append(self._lines.ag_frame is None)

    monkeypatch.setattr(serve, "EventStream", Watched)
    assert rig.post(stream=True, max_tokens=9).status_code == 200 and closed == [True]


def test_a_broken_watch_does_not_cost_the_client_its_answer(monkeypatch):
    def broken(_request):
        async def wait():
            raise RuntimeError("receive failed")
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(client_module.ClientWatch, "from_request", broken)
    answer = Rig(monkeypatch, "gguf", *says("gguf", "one")).post(max_tokens=50)
    assert answer.status_code == 200 and answer.json()["content"][-1]["text"] == "one"


# --- counting beside an answer ---------------------------------------------------------------


def test_a_count_is_answered_while_the_only_slot_is_taken(monkeypatch):
    rig = Rig(monkeypatch, "gguf")
    taken, release = threading.Event(), threading.Event()

    async def hold():
        async with rig.service.request_queue.acquire():
            taken.set()
            while not release.is_set():
                await asyncio.sleep(0.01)

    answers = []
    with TestClient(rig.client.app) as client:
        holding = client.portal.start_task_soon(hold)
        assert taken.wait(5)
        asking = threading.Thread(target=lambda: answers.append(client.post(
            COUNT, json={"model": "tiny", "messages": [{"role": "user", "content": "Hi"}]})), daemon=True)
        asking.start()
        asking.join(5)
        counted = bool(answers)
        release.set()
        holding.result(5)
        asking.join(5)
    assert counted and answers[0].status_code == 200


def test_reading_a_large_request_leaves_the_server_answering(monkeypatch):
    """The prompt and the grammars are worked out off the event loop, on GGUF."""
    rig, threads = Rig(monkeypatch, "gguf"), {}
    run, grammars = type(rig.service)._llamacpp_tool_run, build._build
    loop_threads = []
    real = serve.resolve_agent_model

    def resolve(*args):
        loop_threads.append(threading.get_ident())
        return real(*args)

    monkeypatch.setattr(serve, "resolve_agent_model", resolve)
    monkeypatch.setattr(type(rig.service), "_llamacpp_tool_run",
                        lambda *a, **k: threads.update(run=threading.get_ident()) or run(*a, **k))
    monkeypatch.setattr(build, "_build", lambda *a: threads.update(grammars=threading.get_ident()) or grammars(*a))
    assert rig.post(COUNT, tools=[TOOL]).status_code == 200
    assert set(threads) == {"run", "grammars"} and not set(threads.values()) & set(loop_threads)


def test_a_count_reports_what_it_does_not_use(monkeypatch):
    answer = Rig(monkeypatch, "gguf").post(COUNT, tools=[TOOL, {"type": "web_search_20250305", "name": "web_search"}])
    assert answer.status_code == 200 and "tools.1" in answer.headers["X-miLLM-Ignored-Fields"]


# --- helpers ---------------------------------------------------------------------------------


@contextlib.contextmanager
def held_by_another_thread(state, seconds: float = 30):
    """A read that is going on: for the block, or for `seconds` if they end first."""
    inside, leave_it = threading.Event(), threading.Event()

    def read():
        with state.reading():
            inside.set()
            leave_it.wait(seconds)

    thread = threading.Thread(target=read)
    thread.start()
    assert inside.wait(5)
    try:
        yield
    finally:
        leave_it.set()
        thread.join(5)


class serving:
    """A real server on a real port: the test client never disconnects part-way."""

    def __init__(self, rig: Rig) -> None:
        self._server = uvicorn.Server(uvicorn.Config(rig.client.app, port=0, log_level="error", lifespan="off"))
        self._thread = threading.Thread(target=lambda: asyncio.run(self._server.serve()), daemon=True)

    def __enter__(self) -> int:
        self._thread.start()
        until(lambda: self._server.started)
        return self._server.servers[0].sockets[0].getsockname()[1]

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(10)


def leave(port: int, body: dict, started: threading.Event) -> None:
    sent = json.dumps(body).encode()
    with socket.create_connection(("127.0.0.1", port)) as s:
        s.sendall(f"POST {ANSWER} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n"
                  f"content-length: {len(sent)}\r\n\r\n".encode() + sent)
        assert started.wait(10)
