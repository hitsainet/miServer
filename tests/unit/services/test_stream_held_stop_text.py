"""A streamed answer and the start of a stop string (058).

A stop string may arrive in pieces. Its first letters are held back until the text shows whether it is one:
sent early, they could not be taken back; never sent, an answer that merely ends like one would lose its end.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from miserver.services.agent_requests.context import AgentChatRequest, AgentContext
from miserver.services.generation_stop import first_stop, held_for_stop
from tests.unit.services.test_inference_service import (  # noqa: F401 - fixtures
    loaded_model_state,
    mock_model,
    mock_tokenizer,
    reset_loaded_model_state,
    service,
)
from tests.unit.services.test_stream_reply_capture import _spy
from tests.unit.services.test_stream_stop_tail_reasoning import _deltas, _stream


@pytest.mark.parametrize(("text", "stops", "held"), [
    ("one <st", ["<stop>"], 3),
    ("one <", ["<stop>", "<"], 1),
    ("one", ["<stop>"], 0),
    ("aab", ["abc", "b!"], 2),
    ("one", [], 0),
])
def test_what_may_be_the_start_of_a_stop_string_is_counted(text, stops, held):
    assert held_for_stop(text, stops) == held


@pytest.mark.asyncio
@pytest.mark.parametrize(("pieces", "answer"), [
    (["one <st", "op> two"], "one "),
    (["one <st", "ar> two"], "one <star> two"),
    (["one", " <st"], "one <st"),
])
async def test_the_answer_is_cut_at_a_stop_string_and_nowhere_else(service, pieces, answer):  # noqa: F811
    content, _ = _deltas(await _stream(service, pieces))
    assert content == answer


@pytest.mark.parametrize(("text", "stops", "found"), [
    ("one two END three", ["END", "two"], (4, "two")),
    ("one END two END", ["END"], (4, "END")),
    ("one ENDED", ["END", "ENDED"], (4, "ENDED")),
    ("one", ["", "END"], None),
])
def test_the_first_stop_string_counts_and_the_longest_at_one_place(text, stops, found):
    assert first_stop(text, stops) == found


@pytest.mark.asyncio
async def test_text_held_for_one_stop_string_is_sent_when_another_ends_the_answer(service):  # noqa: F811
    seen = _spy(service)
    with _streamer(["a <s", "tar> b <stop> c"]):
        content, _ = _deltas([c async for c in service.stream_chat_completion(_request(stop=["<stop>"]))])
    assert content == "a <star> b "
    assert [k["reply_text"] for k in seen] == [content]  # what is recorded is what was sent


@pytest.mark.asyncio
async def test_reasoning_held_at_the_end_stays_reasoning(service):  # noqa: F811
    content, reasoning = _deltas(await _stream(service, ["<think>", "plan", " <st"]))
    assert (content, reasoning) == ("", "plan <st")


@pytest.mark.asyncio
async def test_the_end_of_a_call_held_for_a_stop_string_still_ends_the_call():
    from tests.unit.services.test_tool_calls import served

    call = '<tool_call>\n{"name": "look", "arguments": {}}\n</tool_call>'
    request = _request(agent=False, model="tiny", max_tokens=200, stop=[">>"], tools=[{
        "type": "function", "function": {"name": "look", "parameters": {"type": "object", "properties": {}}}}])
    chunks = [json.loads(c[6:]) async for c in served("hermes", call).stream_chat_completion(request) if "[DONE]" not in c]
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    assert "".join(d.get("content") or "" for d in deltas).strip() == ""
    assert [t["function"]["name"] for d in deltas for t in d.get("tool_calls") or []] == ["look"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("stop", "batched"), [(["END"], False), (None, True)])
async def test_a_stream_with_a_stop_string_is_not_batched(service, monkeypatch, stop, batched):  # noqa: F811
    used = []

    async def batch(request):
        used.append(request)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(service, "_use_cbm_for_request", lambda **_: True)
    monkeypatch.setattr(service, "_cbm_stream_chat_completion", batch)
    with _streamer(["one"]):
        assert [c async for c in service.stream_chat_completion(_request(stop=stop))]
    assert bool(used) is batched


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", [True, False])
async def test_a_batched_stream_tells_an_agent_its_token_counts(service, mock_tokenizer, agent):  # noqa: F811
    async def generate(input_ids, max_new_tokens, request_id):
        for ids in ([10], [11]):
            yield ids

    service._cbm_backend = MagicMock(is_running=True, generate_stream=generate)
    mock_tokenizer.decode = MagicMock(side_effect=["He", "llo"])
    request = _request(agent=agent)
    chunks = [json.loads(c[6:]) async for c in service._cbm_stream_chat_completion(request) if "[DONE]" not in c]
    counts = [c["usage"] for c in chunks if c.get("usage")]
    assert [(u["prompt_tokens"], u["completion_tokens"]) for u in counts] == ([(5, 2)] if agent else [])


def _request(agent: bool = True, **fields):
    from miserver.api.schemas.openai import ChatCompletionRequest

    fields = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}], "stream": True,
              "max_tokens": 9, **fields}
    return AgentChatRequest.build(AgentContext(endpoint="messages"), **fields) if agent else ChatCompletionRequest(**fields)


def _streamer(pieces: list[str]):
    streamer = MagicMock()
    streamer.__iter__ = MagicMock(return_value=iter(pieces))
    return patch("transformers.TextIteratorStreamer", return_value=streamer)
