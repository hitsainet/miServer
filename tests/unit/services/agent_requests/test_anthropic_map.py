"""An Anthropic request as neutral parts (058 FR-058.2, .3, .8, .11 to .14). M-2, M-3."""

from __future__ import annotations

from typing import Any

import pytest

from miserver.api.schemas.anthropic import MessagesRequest
from miserver.core.errors import FieldNotHonouredError
from miserver.services.agent_requests import Call, Image, Reasoning, Result, Text, build_tools, to_chat_messages
from miserver.services.agent_requests.anthropic_map import map_choice, map_parts, map_settings, map_tools
from miserver.services.agent_requests.build import Choice
from miserver.services.agent_requests.errors import AgentContentUnsupportedError, AgentNoUsableToolsError

ATTRIBUTION = "x-anthropic-billing-header: version=1; entry=cli;"


def body(messages: Any = None, **over: Any) -> MessagesRequest:
    return MessagesRequest(model="m", messages=messages or [{"role": "user", "content": "Hi"}], **over)


def parts(messages: Any = None, **over: Any) -> list:
    return map_parts(body(messages, **over), build_tools([]))[0]


def user(*blocks: dict) -> list:
    return [{"role": "user", "content": list(blocks)}]


def text(value: str) -> dict:
    return {"type": "text", "text": value}


@pytest.mark.parametrize("system, kept", [
    ([text(ATTRIBUTION), text("Rules")], ["Rules"]),
    ([text("Rules"), text(ATTRIBUTION)], ["Rules", ATTRIBUTION]),  # M-3: only the first is the client's own note
    (f"{ATTRIBUTION}\nRules", ["Rules"]), (ATTRIBUTION, []), ("Rules", ["Rules"]), (None, [])])
def test_the_clients_note_about_itself_is_removed_from_the_first_place_only(system, kept):
    assert parts(system=system)[:-1] == [Text("system", t) for t in kept]


def test_every_block_has_its_part():
    mapped, dropped = map_parts(body([
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": [text("Note")]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Hm", "signature": "s"}, {"type": "redacted_thinking", "data": "x"},
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "tool_use", "id": "a", "name": "Read", "input": {"b": 1, "a": 2}}]},
        {"role": "user", "content": [text("And"), {"type": "tool_result", "tool_use_id": "a", "is_error": True,
                                                    "content": [text("no"), {"type": "image", "source": {}}]}]},
    ]), build_tools([]))
    assert mapped == [
        Text("user", "Hi"), Text("system", "Note"), Reasoning("Hm"), Call("a", "Read", {"b": 1, "a": 2}),
        Result("a", ["no", Image("messages.3.content.1.content.1")], True), Text("user", "And")]
    assert dropped == ["messages.2.content.1"]


@pytest.mark.parametrize("content, texts", [
    ([text(""), text("Hi")], ["Hi"]), ([text("")], [""]), ("", [""])])
def test_an_empty_text_beside_others_is_skipped(content, texts):
    assert parts([{"role": "user", "content": content}]) == [Text("user", t) for t in texts]


@pytest.mark.parametrize("content, want", [(None, []), ("", []), ("ok", ["ok"]), ([], [])])
def test_a_result_may_be_a_string_blocks_or_nothing(content, want):
    block = {"type": "tool_result", "tool_use_id": "a", **({} if content is None else {"content": content})}
    assert parts(user(block)) == [Result("a", want)]


@pytest.mark.parametrize("message, where, words", [
    ({"role": "user", "content": [text("a"), {"type": "audio", "source": {}}]}, "messages.0.content.1", "'audio'"),
    ({"role": "user", "content": [{"text": "a"}]}, "messages.0.content.0", "no type"),
    ({"role": "user", "content": [{"type": "tool_use", "id": "a", "name": "b", "input": {}}]},
     "messages.0.content.0", "'tool_use'"),
    ({"role": "assistant", "content": [{"type": "image"}]}, "messages.0.content.0", "'image'"),
    ({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "video"}]}]},
     "messages.0.content.0.content.0", "'video'"),
    ({"role": "user", "content": [{"type": "text"}]}, "messages.0.content.0.text", "required")])
def test_a_block_that_cannot_be_read_is_refused_by_type_and_place(message, where, words):
    with pytest.raises(AgentContentUnsupportedError) as refused:
        parts([message])
    assert refused.value.message.startswith(f"{where}:") and words in refused.value.message
    assert refused.value.details["param"] == where


def test_an_image_in_a_user_message_is_refused_with_its_place():
    with pytest.raises(AgentContentUnsupportedError, match=r"^messages\.0\.content\.0 is an image"):
        to_chat_messages(parts(user({"type": "image", "source": {}})))


PDF = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}
AS_TEXT = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "the words"}}


def test_a_pdf_in_a_result_becomes_a_note_and_is_reported():  # D14
    chat = to_chat_messages(parts(user({"type": "tool_result", "tool_use_id": "a", "content": [text("PDF file read"), PDF]})))
    assert chat.messages[-1].content == "PDF file read\n\nPDF omitted: this model cannot read PDF files"
    assert chat.replaced == ["messages.0.content.0.content.1"]


def test_a_pdf_in_a_user_message_is_refused_with_its_place():
    with pytest.raises(AgentContentUnsupportedError, match=r"^messages\.0\.content\.0 is a PDF") as refused:
        to_chat_messages(parts(user(PDF)))
    assert refused.value.details["param"] == "messages.0.content.0"


def test_a_document_sent_as_text_is_read():
    assert parts(user(AS_TEXT)) == [Text("user", "the words")]
    assert parts(user({"type": "tool_result", "tool_use_id": "a", "content": [AS_TEXT]})) == [Result("a", ["the words"])]


@pytest.mark.parametrize("sent, want", [
    (None, Choice()), ({"type": "auto"}, Choice()), ({"type": "none"}, Choice("none")),
    ({"type": "any", "disable_parallel_tool_use": True}, Choice("required", parallel=False)),
    ({"type": "tool", "name": "Read"}, Choice("required", "Read"))])
def test_each_tool_choice(sent, want):
    assert map_choice(body(tool_choice=sent).tool_choice) == want


def test_a_choice_of_a_tool_must_name_it():
    with pytest.raises(AgentNoUsableToolsError, match="not named"):
        map_choice(body(tool_choice={"type": "tool"}).tool_choice)


def test_hosted_tools_are_left_out_and_alone_refused():
    hosted = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
    own, left_out = map_tools(body(tools=[hosted, {"name": "a"}, {"name": "b", "type": "custom"}]))
    assert [t.name for t in own] == ["a", "b"] and left_out == ["tools.0"] and own[0].where == "tools.1"
    with pytest.raises(AgentNoUsableToolsError, match="'web_search' is not available on this server"):
        map_tools(body(tools=[hosted]))


READS_BOTH = "{% if enable_thinking %}{{ reasoning_effort }}{% endif %}"


@pytest.mark.parametrize("sent, template, kwargs, unused", [
    ({"thinking": {"type": "disabled"}}, READS_BOTH, {"enable_thinking": False}, []),
    ({"thinking": {"type": "disabled"}}, "", None, ["thinking"]),
    ({"thinking": {"type": "adaptive"}}, READS_BOTH, None, []),
    ({"thinking": {"type": "enabled", "budget_tokens": 9}}, READS_BOTH, {"enable_thinking": True}, []),
    ({"output_config": {"effort": "high"}}, READS_BOTH, {"reasoning_effort": "high"}, []),
    ({"output_config": {"effort": "high"}}, "{{ my_reasoning_effort_x }}", None, ["output_config.effort"])])
def test_a_setting_reaches_a_template_that_reads_it_and_is_reported_otherwise(sent, template, kwargs, unused):
    out = map_settings(body(**sent), template)
    assert out.fields["chat_template_kwargs"] == kwargs and out.unused == unused
    assert out.fields.get("max_reasoning_tokens") == (sent.get("thinking") or {}).get("budget_tokens")


def test_another_output_setting_is_refused_by_name():
    with pytest.raises(FieldNotHonouredError, match="output_config.format"):
        map_settings(body(output_config={"effort": "high", "format": {"type": "json_schema"}}), READS_BOTH)
    assert map_settings(body(output_config={"format": None}), "").unused == []


@pytest.mark.parametrize("stops", [["a"] * 5, [""]])
def test_stop_sequences_have_chats_limits(stops):
    with pytest.raises(ValueError, match="stop sequence"):
        body(stop_sequences=stops)
