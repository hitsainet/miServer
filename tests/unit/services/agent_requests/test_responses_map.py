"""An OpenAI Responses request as neutral parts (059 FR-059.2 to .9, .12). M-3, M-10."""

from __future__ import annotations

import json
from typing import Any

import pytest

from miserver.api.schemas.responses import ResponsesRequest, ResponsesResponse
from miserver.core.errors import FieldNotHonouredError
from miserver.services.agent_requests import Call, Image, Pdf, Reasoning, Result, Text, build_tools, to_chat_messages
from miserver.services.agent_requests.build import Choice
from miserver.services.agent_requests.errors import AgentContentUnsupportedError, AgentNoUsableToolsError
from miserver.services.agent_requests.responses_map import map_choice, map_parts, map_settings, map_tools
from tests.support.agent_api import recorded

HI = {"role": "user", "content": "Hi"}


def body(input: Any = "Hi", **over: Any) -> ResponsesRequest:
    return ResponsesRequest(model="m", input=input, **over)


def parts(input: Any, **over: Any) -> list:
    request = body(input, **over)
    return map_parts(request, build_tools(map_tools(request)[0]))[0]


def text(value: str, kind: str = "input_text") -> dict:
    return {"type": kind, "text": value}


def message(role: str, *content: dict) -> dict:
    return {"type": "message", "id": "msg_1", "role": role, "content": list(content)}


def call(name: str = "sh", arguments: str = "{}", call_id: str = "a", **over: Any) -> dict:
    return {"type": "function_call", "id": "fc_1", "call_id": call_id, "name": name, "arguments": arguments, **over}


def output(value: Any, call_id: str = "a") -> dict:
    return {"type": "function_call_output", "id": "fco_1", "call_id": call_id, "output": value}


def function(name: str, **over: Any) -> dict:
    return {"type": "function", "name": name, "parameters": {"type": "object"}, **over}


def namespace(name: str, *tools: dict) -> dict:
    return {"type": "namespace", "name": name, "tools": list(tools)}


# --- The conversation ---


def test_every_item_has_its_part():
    mapped, dropped = map_parts(body([
        HI, message("developer", text("Note")),
        {"type": "reasoning", "summary": [text("Short", "summary_text")], "content": [text("Hm", "reasoning_text")]},
        message("assistant", text("On it", "output_text")), call(arguments='{"b": 1, "a": 2}'),
        output([text("no"), {"type": "input_image", "image_url": "data:"}, {"type": "input_file", "filename": "a.PDF"}]),
        output("ok", "b"),
    ]), build_tools([]))
    assert mapped == [
        Text("user", "Hi"), Text("developer", "Note"), Reasoning("Hm"), Text("assistant", "On it"),
        Call("a", "sh", {"b": 1, "a": 2}), Result("a", ["no", Image("input[5].output[1]"), Pdf("input[5].output[2]")]),
        Result("b", ["ok"])]
    assert dropped == []


def test_a_string_is_one_user_message_and_instructions_go_first():  # IC-059-4
    chat = to_chat_messages(parts([message("developer", text("Rules")), HI], instructions="Be brief")).messages
    assert [(m.role, m.content) for m in chat] == [("system", "Be brief\n\nRules"), ("user", "Hi")]
    assert parts("Hi") == [Text("user", "Hi")]


def test_what_follows_in_one_turn_is_one_assistant_message():  # M-10, IC-059-3
    chat = to_chat_messages(parts([
        HI, {"type": "reasoning", "summary": [], "content": [text("Hm", "reasoning_text")]},
        message("assistant", text("Two calls", "output_text")), call(call_id="a"), call(call_id="b"),
        output("1", "a"), output("2", "b"), message("assistant", text("Done", "output_text"))])).messages
    assert [m.role for m in chat] == ["user", "assistant", "tool", "tool", "assistant"]
    assert (chat[1].reasoning_content, chat[1].content) == ("Hm", "Two calls")
    assert [c["id"] for c in chat[1].tool_calls] == ["a", "b"]
    assert [m.tool_call_id for m in chat[2:4]] == ["a", "b"]


@pytest.mark.parametrize("item, want, dropped", [
    ({"content": [text("Whole")], "summary": [text("Short")]}, [Reasoning("Whole")], []),
    ({"content": None, "summary": [text("One"), text("Two")]}, [Reasoning("One"), Reasoning("Two")], []),
    ({"content": [text("")], "summary": [text("Short")]}, [Reasoning("Short")], []),
    ({"summary": [], "encrypted_content": "x"}, [], ["input[1]"])])
def test_reasoning_is_its_text_or_its_summary_or_reported(item, want, dropped):
    assert map_parts(body([HI, {"type": "reasoning", **item}]), build_tools([])) == ([Text("user", "Hi"), *want], dropped)


@pytest.mark.parametrize("sent, want", [
    ('{"a": "\\ud83d"}', {"a": "\ufffd"}),  # half of a character, written as plain letters
    ('{"a": ', '{"a": '), ("[1]", "[1]"), ("", "")])
def test_arguments_that_are_no_object_still_map(sent, want):
    assert parts([call(arguments=sent)]) == [Call("a", "sh", want)]


def test_arguments_nested_too_deeply_are_refused_with_their_place():
    with pytest.raises(AgentContentUnsupportedError) as refused:
        parts([call(arguments='{"a":' * 100_000 + "1" + "}" * 100_000)])
    assert refused.value.details["param"] == "input[0].arguments"


@pytest.mark.parametrize("content, texts", [
    ([text(""), text("Hi")], ["Hi"]), ([text("")], [""]), ("", [""]), ([], [])])
def test_an_empty_text_beside_others_is_skipped(content, texts):
    assert parts([HI, {"role": "user", "content": content}]) == [Text("user", t) for t in ["Hi", *texts]]
    assert parts([output(content)]) == [Result("a", texts)]


@pytest.mark.parametrize("item, where, words", [
    ({"type": "additional_tools", "tools": []}, "input[1]", "'additional_tools'"),
    ({"type": "web_search_call", "id": "ws_1"}, "input[1]", "'web_search_call'"),
    ({"type": "item_reference", "id": "msg_1"}, "input[1]", "keeps no conversations"),
    (None, "input[1]", "not an object"), ("Hi", "input[1]", "not an object"),
    (message("user", None), "input[1].content[0]", "dictionary"),
    ({"role": "user"}, "input[1]", "no type"), ({"type": ["message"]}, "input[1]", "no type"),
    (message("user", {"type": "input_audio"}), "input[1].content[0]", "'input_audio'"),
    (message("user", {"text": "a"}), "input[1].content[0]", "no type"),
    (message("critic", text("a")), "input[1].role", "'user'"),
    (message("user", {"type": "input_text"}), "input[1].content[0].text", "required"),
    (output([text("a"), {"type": "encrypted_content"}]), "input[1].output[1]", "'encrypted_content'"),
    (output(5), "input[1].output", "list"),
    ({"type": "reasoning", "content": [{"type": "x"}]}, "input[1].content[0].text", "required"),
    ({"type": "function_call", "name": "a", "arguments": "{}"}, "input[1].call_id", "required")])
def test_what_cannot_be_read_is_refused_by_type_and_place(item, where, words):
    with pytest.raises(AgentContentUnsupportedError) as refused:
        parts([HI, item])
    assert refused.value.message.startswith(f"{where}:") and words in refused.value.message
    assert refused.value.details["param"] == where


@pytest.mark.parametrize("sent", [[], None])
def test_a_request_without_a_conversation_is_refused(sent):
    with pytest.raises(AgentContentUnsupportedError, match="no content"):
        parts(sent, instructions="Rules")


@pytest.mark.parametrize("block, note, words", [
    ({"type": "input_image", "image_url": "data:"}, "image omitted: this model cannot read images", "is an image"),
    ({"type": "input_file", "file_url": "http://x/a.pdf"}, "PDF omitted: this model cannot read PDF files", "is a PDF"),
    ({"type": "input_file", "file_data": "JVBERi0="}, "PDF omitted: this model cannot read PDF files", "is a PDF")])
def test_an_image_or_a_file_is_a_note_in_a_result_and_refused_in_a_message(block, note, words):  # D12, D14
    chat = to_chat_messages(parts([output([text("Read"), block])]))
    assert chat.messages[-1].content == f"Read\n\n{note}" and chat.replaced == ["input[0].output[1]"]
    with pytest.raises(AgentContentUnsupportedError) as refused:
        to_chat_messages(parts([message("user", text("See"), block)]))
    assert refused.value.message.startswith(f"input[0].content[1] {words}")


# --- Tools ---


def test_tools_of_one_name_in_two_namespaces_keep_apart():  # M-3
    request = body(
        [call("find", namespace="a"), call("find", namespace="b"), call("find"), call("gone", namespace="a")],
        tools=[namespace("a", function("find")), namespace("b", function("find")), function("find")])
    own, left_out = map_tools(request)
    assert [(t.namespace, t.name, t.where) for t in own] == [
        ("a", "find", "tools[0].tools[0]"), ("b", "find", "tools[1].tools[0]"), (None, "find", "tools[2]")]
    tools = build_tools(own)
    assert left_out == [] and tools.names == {
        "a__find": ("a", "find"), "b__find": ("b", "find"), "find": (None, "find")}
    # History uses the same names, and a tool no longer offered keeps the one it had.
    assert [p.name for p in map_parts(request, tools)[0]] == ["a__find", "b__find", "find", "a__gone"]


def test_two_tools_that_would_be_shown_alike_are_not():  # M-3
    request = body([call("c", namespace="a__b"), call("b__c", namespace="a")],
                   tools=[namespace("a__b", function("c")), namespace("a", function("b__c"))])
    tools = build_tools(map_tools(request)[0])
    first, second = (p.name for p in map_parts(request, tools)[0])
    assert first != second and tools.names == {first: ("a__b", "c"), second: ("a", "b__c")}


def test_a_functions_own_fields_are_kept():
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    [tool], _ = map_tools(body(tools=[function("f", description="Do it", parameters=schema, strict=False)]))
    assert (tool.description, tool.parameters, tool.visible, tool.callable) == ("Do it", schema, True, True)


def test_a_namespace_is_described_once_with_its_first_function():
    tools = [{**namespace("n", {"type": "custom", "name": "p"}, function("a", description="First"), function("b")),
              "description": "Use a, then b"}, {**namespace("m", function("c")), "description": "More"}]
    own, _ = map_tools(body(tools=tools))
    assert [t.description for t in own] == ["About n: Use a, then b\n\nFirst", None, "About m: More"]


def test_an_empty_namespace_is_none():
    tools = build_tools([])  # a name that cannot be shown as it is, so the one shown depends on the namespace
    [with_empty, without] = map_parts(body([call("f g", namespace=""), call("f g")]), tools)[0]
    assert with_empty.name == without.name
    assert map_choice(body(tool_choice={"type": "function", "name": "f", "namespace": ""})).namespace is None


def test_other_tools_are_left_out_and_alone_refused():  # D10
    others = [{"type": "web_search"}, {"type": "custom", "name": "apply_patch"}, namespace("empty"),
              namespace("n", {"type": "custom", "name": "p"})]
    own, left_out = map_tools(body(tools=[*others, function("f")]))
    assert [t.name for t in own] == ["f"]
    assert left_out == ["tools[0]", "tools[1]", "tools[2]", "tools[3].tools[0]"]
    with pytest.raises(AgentNoUsableToolsError, match="'web_search', 'apply_patch', 'empty', 'p'"):
        map_tools(body(tools=others))
    assert map_tools(body()) == map_tools(body(tools=[])) == ([], [])


@pytest.mark.parametrize("tool", [{"type": "function"}, {"type": "namespace", "tools": []}, {"name": "f"}])
def test_a_tool_needs_a_type_and_a_function_a_name(tool):
    with pytest.raises(ValueError, match="needs a name|Field required"):
        body(tools=[tool])


@pytest.mark.parametrize("sent, want", [
    ({}, Choice()), ({"tool_choice": "auto", "parallel_tool_calls": True}, Choice()),
    ({"tool_choice": "none"}, Choice("none")),
    ({"tool_choice": "required", "parallel_tool_calls": False}, Choice("required", parallel=False)),
    ({"tool_choice": {"type": "function", "name": "f"}}, Choice("required", "f")),
    ({"tool_choice": {"type": "function", "name": "f", "namespace": "n"}, "parallel_tool_calls": False},
     Choice("required", "f", "n", False))])
def test_each_tool_choice(sent, want):
    assert map_choice(body(**sent)) == want


@pytest.mark.parametrize("sent, words", [
    ({"type": "function"}, "not named"), ({"type": "web_search"}, "'web_search'"),
    ({"type": "allowed_tools", "mode": "auto", "tools": []}, "'allowed_tools'")])
def test_a_choice_of_anything_but_a_named_function_is_refused(sent, words):
    with pytest.raises(AgentNoUsableToolsError, match=words) as refused:
        map_choice(body(tool_choice=sent))
    assert refused.value.details["param"] == "tool_choice"


# --- Settings and schemas ---


@pytest.mark.parametrize("sent, template, kwargs, unused", [
    ({"reasoning": {"effort": "high"}}, "{{ reasoning_effort }}", {"reasoning_effort": "high"}, []),
    ({"reasoning": {"effort": "high"}}, "{{ my_reasoning_effort_x }}", None, ["reasoning.effort"]),
    ({"reasoning": {"effort": None, "summary": "auto"}}, "{{ reasoning_effort }}", None, ["reasoning.summary"]),
    ({"text": {"format": {"type": "text"}, "verbosity": "low"}}, "", None, ["text.verbosity"]),
    ({"text": {"format": None}}, "", None, []), ({}, "", None, [])])
def test_a_setting_reaches_a_template_that_reads_it_and_is_reported_otherwise(sent, template, kwargs, unused):
    out = map_settings(body(**sent), template)
    assert out.fields == {"chat_template_kwargs": kwargs} and out.unused == unused


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("kind", ["json_schema", "json_object"])
def test_a_json_answer_is_refused(kind, stream):
    with pytest.raises(FieldNotHonouredError, match="text.format") as refused:
        map_settings(body(text={"format": {"type": kind}}, stream=stream), "")
    assert refused.value.details["param"] == "text.format"


def test_a_body_is_cleaned_and_one_nested_too_deeply_refused():
    assert parts([message("user", text("a\ud83d"))]) == [Text("user", "a\ufffd")]
    deep: Any = "a"
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(ValueError, match="nested too deeply"):
        body(metadata={"a": deep})


def test_fields_that_are_not_declared_are_kept_for_the_policy():
    assert body(store=True, previous_response_id="r").model_extra == {"store": True, "previous_response_id": "r"}


def test_the_answer_leaves_out_what_it_cannot_state():
    answer = ResponsesResponse.model_validate({
        "id": "resp_1", "created_at": 1, "status": "completed", "model": "m", "tool_choice": "auto", "parallel_tool_calls": True,
        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        "output": [{"type": "function_call", "id": "fc_1", "call_id": "a", "name": "f", "arguments": "{}",
                    "status": "completed"},
                   {"type": "reasoning", "id": "rs_1", "status": "completed", "content": [{"text": "Hm"}]}],
    }).model_dump()
    assert answer["usage"] == {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
    assert "namespace" not in answer["output"][0] and "miserver" not in answer
    assert answer["output"][1]["encrypted_content"] is None and answer["store"] is False


# --- The recorded client ---


#: A user message with an image is refused, which the route test shows.
WITHOUT_PICTURE = [(n, b) for n, b in recorded("codex") if not n.startswith("image")]


@pytest.mark.parametrize("name, sent", WITHOUT_PICTURE, ids=[n for n, _ in WITHOUT_PICTURE])
def test_every_recorded_request_maps(name, sent):
    request = ResponsesRequest(**sent)
    own, left_out = map_tools(request)
    tools = build_tools(own)
    mapped, dropped = map_parts(request, tools)
    chat = to_chat_messages(mapped)
    sent_calls = [i for i in sent["input"] if i["type"] == "function_call"]
    assert left_out == dropped == chat.replaced == []
    assert map_choice(request) == Choice(parallel=sent["parallel_tool_calls"])
    assert map_settings(request, "").unused == ["reasoning.summary"]
    last = ["user"] if sent_calls and sent["input"][-1].get("role") == "user" else []  # the request for a summary
    assert [m.role for m in chat.messages] == ["system", "user"] + ["assistant", "tool"] * len(sent_calls) + last
    shown = [c["function"] for m in chat.messages for c in m.tool_calls or ()]
    assert [tools.names.get(f["name"], (None, f["name"])) for f in shown] == [(c.get("namespace"), c["name"]) for c in sent_calls]
    assert [json.loads(f["arguments"]) for f in shown] == [json.loads(c["arguments"]) for c in sent_calls]
