"""The agent context travels with the request and cannot come from JSON (057 FR-057.1, FR-057.7). M-15."""

from __future__ import annotations

import pytest

from miserver.api.schemas.openai import ChatCompletionRequest, llamacpp_renders_template_itself
from miserver.ml.model_loader import ENGINE_LLAMACPP, LoadedModelState
from miserver.services.agent_requests import (
    AgentChatRequest,
    AgentContext,
    Reasoning,
    Text,
    agent_context,
    to_chat_messages,
)
from tests.unit.f25_fixtures import clear_loaded, make_client, make_service, model_row
from tests.unit.services.test_agent_chat_unchanged import PlainLlama
from tests.unit.services.test_gguf_tool_calls import QWEN36, TOOLS, USER

pytestmark = pytest.mark.usefixtures("app_db")
CONTEXT = AgentContext(endpoint="messages")
BODY = {"model": "tiny", "messages": USER}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


def gguf(*replies):
    llama = PlainLlama(QWEN36, list(replies))
    svc = make_service(llama, None)
    LoadedModelState().current.engine = ENGINE_LLAMACPP
    return llama, svc


def test_a_copied_request_keeps_its_context_and_its_type():
    request = AgentChatRequest.build(CONTEXT, **BODY, tools=TOOLS)
    copied = request.model_copy(update={"max_tokens": 7})
    assert agent_context(copied) is CONTEXT and copied.max_tokens == 7
    assert agent_context(ChatCompletionRequest(**BODY)) is None


def test_a_chat_request_never_reads_the_model_to_see_if_it_was_loaded_again():
    """Reading it raises when none is loaded, before chat restores what it changed or gives its own answer."""
    from miserver.services.agent_requests.context import loaded_again

    class NoModel:
        @property
        def _model(self):
            raise AssertionError("read")

    assert loaded_again(ChatCompletionRequest(**BODY), NoModel()) is None
    assert loaded_again(AgentChatRequest.build(CONTEXT, **BODY), NoModel()) is None


@pytest.mark.parametrize("key", ["_agent", "agent", "renders_own_prompt"])
def test_json_cannot_set_the_context(key):
    """M-15: on chat it is an unused field like any other, and the answer does not change."""
    value = {"endpoint": "messages", "visible": []}
    assert agent_context(ChatCompletionRequest(**BODY, **{key: value})) is None
    assert AgentChatRequest(**BODY, **{key: value})._agent is None
    assert not llamacpp_renders_template_itself(ChatCompletionRequest(**BODY, **{key: True}))
    answers, prompts = [], []
    for extra in ({}, {key: value}):
        llama, svc = gguf(("Hi.", "stop"))
        client, _ = make_client(svc, model_row(gguf_files=["m.gguf"]))
        r = client.post("/v1/chat/completions", json={**BODY, **extra})
        assert r.status_code == 200, r.text
        answers.append(r.json()["choices"])
        prompts.append(llama.calls[0]["prompt"])
    assert answers[0] == answers[1] and prompts[0] == prompts[1]
    assert key in r.headers["x-millm-ignored-fields"]


async def test_on_gguf_miserver_renders_an_agent_request_without_tools():
    """FR-057.7: its own template, and the reasoning the prompt opened is kept out of the answer."""
    llama, svc = gguf(("hm\n</think>\n\nHi.", "stop"))
    messages = to_chat_messages([Text("system", "S"), Text("user", "q"), Reasoning("r"), Text("user", "s")]).messages
    request = AgentChatRequest.build(CONTEXT, model="tiny", messages=messages, max_tokens=50)
    answer = (await svc.create_chat_completion(request)).choices[0].message
    assert "<|im_start|>user\nq<|im_end|>" in llama.calls[0]["prompt"]
    assert answer.content == "Hi." and answer.reasoning_content == "hm"
