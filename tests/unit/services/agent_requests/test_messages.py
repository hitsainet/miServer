"""An agent's conversation as chat messages (057 FR-057.2 to FR-057.6, FR-057.14)."""

from __future__ import annotations

import json

import pytest

from miserver.services import llamacpp_tools as lt
from miserver.services.agent_requests import Call, Image, Reasoning, Result, Text, to_chat_messages
from miserver.services.agent_requests.errors import AgentContentUnsupportedError
from miserver.services.agent_requests.messages import IMAGE_NOTE
from miserver.api.schemas.openai import ChatMessage
from tests.unit.services.test_gguf_tool_calls import QWEN36
from tests.unit.tool_call_fixtures import FAMILIES, template_text

TEMPLATES = {**{f: template_text(f) for f in FAMILIES}, "qwen3_xml": QWEN36}
BOS = {"lfm2": "<|startoftext|>", "llama3_json": "<|begin_of_text|>"}


def render(fmt: str, messages) -> str:
    return lt.render_chat_prompt(
        TEMPLATES[fmt], lt.history_messages(messages), bos=BOS.get(fmt, ""), eos="<|im_end|>",
        tools=None, tool_choice=None, template_kwargs=None)


def plain(messages) -> list[dict]:
    return [m.model_dump(exclude_none=True) for m in messages]


def call(id_: str, args: str = '{"city": "Paris"}') -> dict:
    return {"id": id_, "type": "function", "function": {"name": "get_weather", "arguments": args}}


#: row of FTDD §3.2 -> (parts, the messages)
ROWS = {
    "leading system and developer": (
        [Text("system", "A"), Text("developer", "B"), Text("user", "q")],
        [{"role": "system", "content": "A\n\nB"}, {"role": "user", "content": "q"}]),
    "later system becomes user text": (
        [Text("user", "q"), Text("assistant", "a"), Text("system", "note"), Text("user", "r")],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
         {"role": "user", "content": "note\n\nr"}]),
    "neighbouring user text": (
        [Text("user", "q"), Text("developer", "d"), Text("user", "r")],
        [{"role": "user", "content": "q\n\nd\n\nr"}]),
    "text and a call share a turn": (
        [Text("user", "q"), Text("assistant", "Looking."), Call("c1", "get_weather", {"city": "Paris"}),
         Result("c1", "sunny")],
        [{"role": "user", "content": "q"},
         {"role": "assistant", "content": "Looking.", "tool_calls": [call("c1")]},
         {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]),
    "an error result, then user text": (
        [Text("user", "q"), Call("c1", "get_weather", '{"city": "Paris"}'), Result("c1", "no", is_error=True),
         Text("user", "go on")],
        [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [call("c1")]},
         {"role": "tool", "tool_call_id": "c1", "content": "Error: no"}, {"role": "user", "content": "go on"}]),
    "an image in a tool result": (
        [Text("user", "q"), Call("c1", "get_weather", {"city": "Paris"}),
         Result("c1", ["page 1", Image("messages[2].content[0]")])],
        [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [call("c1")]},
         {"role": "tool", "tool_call_id": "c1", "content": f"page 1\n\n{IMAGE_NOTE}"}]),
}


@pytest.mark.parametrize("fmt", list(TEMPLATES))
@pytest.mark.parametrize("row", list(ROWS))
def test_each_row_of_the_table(row, fmt):
    parts, want = ROWS[row]
    got = to_chat_messages(parts).messages
    assert plain(got) == want
    prompt = render(fmt, got)
    for message in want:
        text = message.get("content")
        if fmt == "llama3_json":  # its template drops text beside a call, and writes a result as JSON
            text = None if "tool_calls" in message else json.dumps(text)[1:-1] if message["role"] == "tool" else text
        assert text is None or text in prompt
    assert "None" not in prompt


def test_calls_that_follow_one_another_share_one_turn_and_results_keep_order_and_ids():
    got = plain(to_chat_messages([
        Text("user", "q"), Call("c1", "get_weather", {"city": "Paris"}), Call("c2", "get_weather", {"city": "Osló"}),
        Result("c2", "rain"), Result("c1", "sun"), Call("c3", "get_weather", {}),
    ]).messages)
    assert [m["role"] for m in got] == ["user", "assistant", "tool", "tool", "assistant"]
    assert got[1]["tool_calls"] == [call("c1"), call("c2", '{"city": "Osló"}')]
    assert [m["tool_call_id"] for m in got[2:4]] == ["c2", "c1"]


def test_argument_order_is_kept():
    [message] = to_chat_messages([Call("c", "f", {"b": 1, "a": 2})]).messages
    assert message.tool_calls[0]["function"]["arguments"] == '{"b": 1, "a": 2}'


def test_an_image_in_a_result_is_reported_and_one_in_a_user_message_is_refused():
    parts, _ = ROWS["an image in a tool result"]
    assert to_chat_messages(parts).replaced == ["messages[2].content[0]"]
    with pytest.raises(AgentContentUnsupportedError) as exc:
        to_chat_messages([Text("user", "look"), Image("messages[0].content[1]")])
    assert exc.value.details["param"] == "messages[0].content[1]" and "cannot read images" in exc.value.message


def test_the_note_is_the_operators_text():
    assert IMAGE_NOTE == "image omitted: this model cannot read images"


class TestReasoning:
    PARTS = [Text("user", "q"), Reasoning("EARLIER THOUGHT"), Call("c1", "get_weather", {"city": "Paris"}),
             Result("c1", "sunny")]

    def test_it_reaches_a_template_that_shows_it(self):
        assert "EARLIER THOUGHT" in render("qwen3_xml", to_chat_messages(self.PARTS).messages)

    @pytest.mark.parametrize("fmt", ["hermes", "llama3_json"])
    def test_it_is_absent_where_the_template_does_not_read_it(self, fmt):
        assert "EARLIER THOUGHT" not in render(fmt, to_chat_messages(self.PARTS).messages)

    def test_a_chat_message_never_carries_it(self):
        """Chat's own history field stays unused and reported, as before."""
        message = ChatMessage(role="assistant", content="a", reasoning_content="EARLIER THOUGHT")
        assert lt.history_messages([message]) == [{"role": "assistant", "content": "a"}]

    def test_a_turn_of_reasoning_alone_does_not_print_none(self):
        got = to_chat_messages([Text("user", "q"), Reasoning("hm"), Text("user", "r")]).messages
        assert "None" not in render("hermes", got)
