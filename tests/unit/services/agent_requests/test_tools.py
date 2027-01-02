"""An agent's tools: names, reduced schemas, and which view reaches the template, the grammar and the parser.

057 FR-057.8 to FR-057.10, FR-057.13. What llama.cpp itself accepts is in `test_gguf_tool_calls_real.py`,
which CI skips.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from miserver.api.json_schema_subset import (
    MAX_SCHEMA_BYTES,
    check_llamacpp_tools,
    llamacpp_tool_offending_keywords,
)
from miserver.api.schemas.openai import ChatCompletionRequest
from miserver.core.errors import FieldNotHonouredError
from miserver.services.agent_requests import AgentChatRequest, AgentContext, ClientTool, build_tools
from miserver.services.agent_requests.errors import AgentNoUsableToolsError
from miserver.services.agent_requests.tools import grammar_schema, shown_name
from miserver.services.tool_calls import HERMES, QWEN3_XML, parse_tool_calls, xml_value_is_raw
from tests.unit.services.test_gguf_tool_calls import (
    NO_THINK,
    QWEN36,
    USER,
    FakeLlama,
    FakeLlamaCpp,
    complete,
    service,
)
from tests.unit.services.test_tool_calls import _Context, served
from tests.unit.services.test_tool_calls import USER as HF_USER

RECORDED = sorted((Path(__file__).resolve().parents[3] / "fixtures" / "agents").glob("*.json"))
STRING = {"type": "string"}


def recorded_tools(path: Path) -> list[ClientTool]:
    """The tools of a recording's last request, in either client's shape."""
    out = []
    for i, t in enumerate(json.loads(path.read_text())[-1]["body"]["tools"]):
        if "input_schema" in t:
            out.append(ClientTool(t["name"], t["input_schema"], t.get("description"), where=f"tools[{i}]"))
        elif t["type"] == "function":
            out.append(ClientTool(t["name"], t["parameters"], t["description"], where=f"tools[{i}]"))
        elif t["type"] == "namespace":
            out += [ClientTool(u["name"], u["parameters"], u["description"], t["name"],
                               where=f"tools[{i}].tools[{j}]") for j, u in enumerate(t["tools"])]
    return out


def obj(properties: dict, *required: str, **more: Any) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), **more}


def fine(_tool: dict) -> None:
    """A grammar that always builds."""


def parameters(tool: dict) -> dict:
    return tool["function"]["parameters"]


# --- schemas ---------------------------------------------------------------------------------


@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
@pytest.mark.parametrize("fmt", [HERMES, QWEN3_XML])
def test_every_recorded_tool_is_offered(path, fmt):
    tools = recorded_tools(path)
    assert len(tools) >= 10
    built = build_tools(tools, fmt=fmt, builds=fine)
    assert built.left_out == [] and len(built.chat_tools) == len(built.grammar_tools) == len(tools)
    assert llamacpp_tool_offending_keywords(built.grammar_tools) == []
    for tool, offered, reduced in zip(tools, built.chat_tools, built.grammar_tools, strict=True):
        assert parameters(offered) == tool.parameters  # the model reads the client's own schema
        assert set(parameters(reduced).get("properties", {})) == set(tool.parameters.get("properties", {}))


@pytest.mark.parametrize("path", [p for p in RECORDED if p.stem.startswith("claude")], ids=lambda p: p.stem)
def test_chat_still_refuses_the_same_tools(path):
    body = ChatCompletionRequest(model="m", messages=USER, tools=build_tools(recorded_tools(path)).chat_tools)
    with pytest.raises(FieldNotHonouredError):
        check_llamacpp_tools(body.tools)


@pytest.mark.parametrize("keyword", ["$schema", "minLength", "maxLength", "pattern", "format", "uniqueItems", "x-later"])
def test_a_keyword_the_grammar_does_not_enforce_is_removed_at_any_depth(keyword):
    leaf = {"type": "string", keyword: 1}
    full = obj({"a": leaf, "b": {"type": "array", "items": obj({"c": leaf}, **{keyword: 1})}}, **{keyword: 1})
    before = copy.deepcopy(full)
    reduced = grammar_schema(full)
    assert keyword not in json.dumps(reduced)
    assert reduced["properties"]["b"]["items"]["properties"]["c"] == STRING
    assert full == before


def test_what_the_grammar_can_enforce_is_kept():
    full = obj({"mode": {"enum": ["r", "w"], "description": "d"}, "n": {"type": "array", "items": {"type": "integer"},
                "minItems": 1, "maxItems": 3}, "r": {"$ref": "#/$defs/R"}}, "mode", additionalProperties=False)
    full["$defs"] = {"R": obj({"x": {"const": 1}}, "x")}
    reduced = grammar_schema(full)
    assert reduced == obj({"mode": {"enum": ["r", "w"]}, "n": {"type": "array", "items": {"type": "integer"},
                           "minItems": 1, "maxItems": 3}, "r": {"$ref": "#/$defs/0"}}, "mode",
                          additionalProperties=False, **{"$defs": {"0": obj({"x": {"const": 1}}, "x")}})


def test_exactly_one_becomes_one_of_and_a_large_array_limit_is_left_to_the_check():
    reduced = grammar_schema(obj({"a": {"oneOf": [STRING, {"type": "null"}]},
                                  "b": {"type": "array", "items": STRING, "maxItems": 100_000}}))
    assert reduced["properties"] == {"a": {"anyOf": [STRING, {"type": "null"}]},
                                     "b": {"type": "array", "items": STRING}}


def admits(node: dict, value: Any) -> bool:
    """Whether the converter's grammar for a reduced schema can write `value`. It closes an object that names
    properties and says nothing of others."""
    def closed(node: Any) -> Any:
        if isinstance(node, list):
            return [closed(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: {n: closed(v) for n, v in sub.items()} if k == "properties" else closed(sub)
               for k, sub in node.items()}
        return {"additionalProperties": False, **out} if "properties" in node else out

    return Draft202012Validator(closed(node)).is_valid(value)


def test_the_reduction_only_widens():
    """Every value the client's schema allows can be generated, if its names are ones the schema states."""
    number, need = {"type": "integer"}, {"required": ["k"]}
    beside = [
        {}, {"allOf": [{"properties": {"x": number}, "required": ["x"]}]}, {"allOf": [{"$ref": "#/$defs/X"}]},
        {"allOf": [{"allOf": [{"properties": {"x": number}}]}]},
        {"patternProperties": {"^x": number}}, {"patternProperties": {"^x": number, "^k": {}}},
        {"anyOf": [need, {"required": ["x"]}]}, {"oneOf": [{"properties": {"x": number}}, need]},
        {"anyOf": [STRING, {"type": "object"}]}, {"anyOf": [{"properties": {"x": number}}]},
        {"if": need, "then": {"properties": {"x": number}}}, {"dependentSchemas": {"k": {"properties": {"x": {}}}}},
    ]
    values: list[Any] = ["t", 3, None, *({n: v for n, v in zip("kx", pair, strict=True) if v is not None}
                                         for pair in itertools.product([None, "s", 1], repeat=2))]
    seen = 0
    for kind, own, extra, more in itertools.product(
            [{}, {"type": "object"}, {"type": ["object", "null"]}],
            [{}, {"properties": {"k": STRING}}, {"properties": {}}],
            [{}, {"additionalProperties": False}, {"additionalProperties": True}, {"additionalProperties": number}],
            beside):
        node = {**kind, **own, **extra, **more}
        full = obj({"o": node}, **{"$defs": {"X": {"properties": {"x": number}}}})
        reduced = grammar_schema(full)
        for value in values:
            text = json.dumps(node)
            stated = {n for n in "kx" if f'"{n}"' in text or f"^{n}" in text or f"/{n.upper()}" in text}
            if isinstance(value, dict) and not set(value) <= stated and "additionalProperties" not in node:
                continue  # a name the schema never states: an object is closed to those on purpose
            if kind == {} and not isinstance(value, dict) and "roperties" in text:
                continue  # properties with no type are read as an object
            if Draft202012Validator(full).is_valid({"o": value}):
                seen += 1
                assert admits(reduced, {"o": value}), (node, value, reduced["properties"]["o"])
    assert seen > 500


@pytest.mark.parametrize("schema, expected", [
    ({"type": "object", "patternProperties": {"^.*$": STRING}, "additionalProperties": False},
     {"type": "object", "properties": {}, "additionalProperties": STRING}),
    (obj({"k": STRING}, allOf=[{"properties": {"x": STRING}}]), obj({"k": STRING}, additionalProperties=True)),
    (obj({"k": STRING}, allOf=[{"required": ["k"]}]), obj({"k": STRING})),
    (obj({"k": STRING}, dependentRequired={"k": ["x"]}), obj({"k": STRING}, additionalProperties=True)),
    (obj({"k": STRING}, dependencies={"k": ["x"]}), obj({"k": STRING}, additionalProperties=True)),
], ids=["a map of strings", "a name beside", "no new name", "needed beside", "needed beside, old form"])
def test_an_object_is_open_only_to_names_stated_beside_its_properties(schema, expected):
    assert grammar_schema(obj({"o": schema}))["properties"]["o"] == expected


@pytest.mark.parametrize("schema", [
    STRING, {"type": ["object", "null"]}, {"enum": [1]}, {"anyOf": [STRING, {"type": "object"}]},
    {"type": "array", "items": STRING}, {"allOf": [obj({"a": STRING})]}], ids=str)
def test_the_arguments_are_always_an_object(schema):
    """A grammar that allowed anything else would make a call nothing can read."""
    assert grammar_schema(schema) == {"type": "object"}


def test_a_choice_of_objects_at_the_root_is_kept():
    options = [obj({"a": STRING}, "a"), obj({"b": STRING}, "b")]
    assert grammar_schema({"type": "object", "anyOf": options}) == {"anyOf": options}
    assert grammar_schema({"type": "object", "anyOf": [{"required": ["a"]}]}) == {"anyOf": [{"type": "object"}]}


def test_a_choice_of_definitions_at_the_root_is_kept():
    """How Pydantic writes a union."""
    a, b = obj({"a": STRING}, "a"), obj({"b": STRING}, "b")
    full = {"type": "object", "anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}], "$defs": {"A": a, "B": b}}
    assert grammar_schema(full) == {"anyOf": [{"$ref": "#/$defs/0"}, {"$ref": "#/$defs/1"}], "$defs": {"0": a, "1": b}}
    assert grammar_schema({**full, "$defs": {"A": a, "B": STRING}}) == {"type": "object"}


def test_names_behind_a_reference_that_cannot_be_read_stay_possible():
    full = obj({"a": STRING}, **{"$ref": "https://example.com/s.json"})
    assert grammar_schema(full) == obj({"a": STRING}, additionalProperties=True)


def test_two_definitions_never_share_a_rule_name():
    full = obj({"s": {"$ref": "#/$defs/a~1b"}, "i": {"$ref": "#/$defs/a-b"}, "d": {"$ref": "#/definitions/a-b"}})
    full |= {"$defs": {"a/b": STRING, "a-b": {"type": "integer"}}, "definitions": {"a-b": {"type": "null"}}}
    reduced = grammar_schema(full)
    found = [reduced["$defs"][sub["$ref"].rsplit("/", 1)[1]]["type"] for sub in reduced["properties"].values()]
    assert found == ["string", "integer", "null"]


def _random_schema(rnd: random.Random, depth: int = 0) -> Any:
    leaves = [True, {}, STRING, {"type": "string", "maxLength": 9}, {"type": "integer", "minimum": 1},
              {"enum": ["x", "y"]}, {"enum": ["x", 1]}, {"enum": ["x"], "type": "integer"}, {"enum": []},
              {"const": "x"}, {"const": 1}, {"$ref": "#/$defs/S"}, {"$ref": "#/$defs/N"}, {"$ref": "#/nowhere"},
              {"type": ["string", "null"]}, {"type": ["string"]}, {"type": "bogus"}, {"description": "d"},
              {"type": "string", "enum": ["x", 1]}, {"type": "string", "const": 1}, {"not": STRING},
              {"type": "string", "anyOf": [{"maxLength": 1}]}, {"allOf": [STRING]}]
    if depth > 2 or rnd.random() < 0.6:
        return copy.deepcopy(rnd.choice(leaves))
    sub = [_random_schema(rnd, depth + 1) for _ in range(rnd.randint(1, 3))]
    return rnd.choice([{"anyOf": sub}, {"oneOf": sub, "type": "string"}, {"type": "array", "items": sub[0]},
                       obj({f"p{i}": s for i, s in enumerate(sub)})])


def test_the_grammar_and_the_parser_agree_on_which_arguments_are_raw_text():
    """In the Qwen3 XML format they read different schemas. If they disagreed, an argument would come back changed."""
    rnd, seen = random.Random(57), {True: 0, False: 0}
    for _ in range(3000):
        full = obj({f"a{i}": _random_schema(rnd) for i in range(4)})
        full["$defs"] = {"S": {"type": "string", "maxLength": 3}, "N": {"type": "integer"}}
        reduced = grammar_schema(full)
        for name, sub in full["properties"].items():
            raw = xml_value_is_raw(sub, full)
            assert xml_value_is_raw(reduced["properties"][name], reduced) == raw, sub
            seen[raw] += 1
        assert llamacpp_tool_offending_keywords([{"function": {"name": "f", "parameters": reduced}}]) == []
    assert min(seen.values()) > 1000


# --- names -----------------------------------------------------------------------------------


def names(*tools: ClientTool) -> dict[tuple, str]:
    return {pair: shown for shown, pair in build_tools(tools).names.items()}


def test_long_names_stay_different_and_within_the_limit():
    a, b = "mcp__" + "x" * 94 + "a", "mcp__" + "x" * 94 + "b"
    table = names(ClientTool(a), ClientTool(b))
    assert table[None, a] != table[None, b]
    assert all(len(n) <= 64 for n in table.values())


def test_a_name_does_not_depend_on_order_or_on_the_other_tools():
    tools = [ClientTool("Read"), ClientTool("run it!"), ClientTool("n" * 80), ClientTool("go", namespace="web")]
    expected = names(*tools)
    assert expected[None, "Read"] == "Read" and expected["web", "go"] == "web__go"
    for order in itertools.permutations(tools):
        assert names(*order) == expected
    for tool in tools:
        assert names(tool) == {(tool.namespace, tool.name): expected[tool.namespace, tool.name]}


def test_two_tools_with_one_shown_name_both_take_the_hash():
    table = names(ClientTool("go", namespace="web"), ClientTool("web__go"))
    assert table["web", "go"] != table[None, "web__go"]
    assert "web__go" not in table.values()
    assert table["web", "go"] == shown_name("go", "web", clash=True)


def test_loading_a_tool_later_renames_nothing():
    rest = [ClientTool("web__go")]
    before = build_tools([*rest, ClientTool("go", namespace="web", callable=False)])
    after = build_tools([*rest, ClientTool("go", namespace="web")])
    assert before.names == after.names
    assert len(before.chat_tools) == 1 and len(after.chat_tools) == 2
    assert after.shown("go", "web") in after.full_schemas and after.shown("go") is None


# --- tools that cannot be offered ------------------------------------------------------------


def nested(levels: int) -> dict:
    schema: dict = {"type": "string"}
    for _ in range(levels):
        schema = {"type": "array", "items": schema}
    return obj({"a": schema})


@pytest.mark.parametrize("schema, why", [
    (nested(1000), "nested more than"),
    (nested(100_000), "nested more than"),
    (obj({"a": {"type": "string", "description": "x" * MAX_SCHEMA_BYTES}}), "the limit is"),
    ([1], "not an object"),
], ids=["1,000 levels", "100,000 levels", "64 KB", "a list"])
@pytest.mark.parametrize("builds", [None, fine], ids=["transformers", "gguf"])
def test_a_schema_past_the_limits_is_left_out_and_reported(schema, why, builds):
    built = build_tools([ClientTool("big", schema, where="tools[0]"), ClientTool("ok", where="tools[1]")],
                        fmt=HERMES, builds=builds)
    [(where, reason)] = built.left_out
    assert where == "tools[0]" and why in reason
    assert list(built.full_schemas) == ["ok"]


@pytest.mark.parametrize("schema", [
    {"$ref": "#/$defs/A", "$defs": {"A": True}}, {"type": "object", "properties": ["a"]},
    {"type": "object", "properties": {"a": STRING}, "required": True},
    {"type": "object", "properties": {"$ref": STRING}, "required": True},
    {"type": "object", "properties": {"$ref": STRING}, "required": [{}]},
    {"type": "object", "properties": {"a": STRING}, "allOf": 3, "patternProperties": [], "dependencies": [1]},
    {"$defs": [1], "anyOf": {}}], ids=str)
@pytest.mark.parametrize("fmt", [HERMES, QWEN3_XML])
def test_a_malformed_schema_costs_at_most_its_own_tool(schema, fmt):
    def checks(tool: dict) -> None:
        json.dumps(tool)

    built = build_tools([ClientTool("bad", schema, where="tools[0]"), ClientTool("ok")], fmt=fmt, builds=checks)
    assert "ok" in built.full_schemas and {w for w, _ in built.left_out} <= {"tools[0]"}


def test_a_reduction_that_fails_leaves_out_only_its_tool(monkeypatch):
    from miserver.services.agent_requests import tools as module

    def fails(full: Any) -> dict:
        if full.get("bad"):
            raise TypeError("no")
        return {"type": "object", "properties": {}}

    monkeypatch.setattr(module, "grammar_schema", fails)
    monkeypatch.setattr(module, "_names_only", fails)
    built = build_tools([ClientTool("f", {"bad": 1}, where="tools[0]"), ClientTool("ok")], fmt=HERMES, builds=fine)
    assert [w for w, _ in built.left_out] == ["tools[0]"] and list(built.full_schemas) == ["ok"]


def test_thirty_levels_are_offered():
    assert build_tools([ClientTool("deep", nested(30))], fmt=HERMES, builds=fine).left_out == []


def test_a_grammar_that_does_not_build_falls_back_to_the_names_and_then_leaves_the_tool_out():
    full = obj({"a": {"type": "string", "maxLength": 3}, "b": obj({"c": STRING})}, "b")
    tried: list[dict] = []

    def only_wide(tool: dict) -> None:
        tried.append(parameters(tool))
        if "c" in json.dumps(parameters(tool)["properties"]):
            raise RuntimeError("no")

    open_to_more = {**full, "patternProperties": {"^x": {}}}
    built = build_tools([ClientTool("f", open_to_more)], fmt=HERMES, builds=only_wide)
    assert parameters(built.grammar_tools[0])["additionalProperties"] is True
    tried.clear()
    built = build_tools([ClientTool("f", full)], fmt=QWEN3_XML, builds=only_wide)
    assert parameters(built.grammar_tools[0]) == obj({"a": STRING, "b": {}}, "b") and len(tried) == 2
    assert built.full_schemas["f"] == full and built.left_out == []

    def never(tool: dict) -> None:
        if tool["function"]["name"] == "f":
            raise TypeError("no")

    built = build_tools([ClientTool("f", full, where="tools[0]"), ClientTool("g")], fmt=HERMES, builds=never)
    assert [w for w, _ in built.left_out] == ["tools[0]"]
    assert [t["function"]["name"] for t in built.grammar_tools] == ["g"] == list(built.full_schemas)


def test_a_tool_that_names_no_arguments_cannot_be_written_in_xml_only():
    free = ClientTool("free", {"type": "object", "additionalProperties": True}, where="tools[1]")
    assert build_tools([free], fmt=HERMES, builds=fine).left_out == []
    built = build_tools([ClientTool("none"), free], fmt=QWEN3_XML, builds=fine)
    assert [w for w, _ in built.left_out] == ["tools[1]"]
    by_pattern = ClientTool("env", {"type": "object", "patternProperties": {"^x": STRING}}, where="tools[1]")
    built = build_tools([ClientTool("none"), by_pattern], fmt=QWEN3_XML, builds=fine)
    assert [w for w, _ in built.left_out] == ["tools[1]"]


def test_the_same_tool_twice_is_offered_once():
    built = build_tools([ClientTool("f", obj({"a": STRING})), ClientTool("f", where="tools[1]")])
    assert len(built.chat_tools) == 1 and built.full_schemas["f"] == obj({"a": STRING})
    assert [w for w, _ in built.left_out] == ["tools[1]"]


def test_no_usable_tool_is_refused_and_no_tools_at_all_is_not():
    with pytest.raises(AgentNoUsableToolsError) as exc:
        build_tools([ClientTool("big", nested(1000), where="tools[0]")])
    assert exc.value.status_code == 400 and "tools[0]" in exc.value.message
    assert build_tools([]).chat_tools == []
    assert build_tools([ClientTool("later", callable=False)]).chat_tools == []


def test_a_demanded_tool_that_cannot_be_offered_is_refused():
    tools = [ClientTool("big", nested(1000), where="tools[0]"), ClientTool("ok")]
    assert build_tools(tools, demanded=(None, "ok")).chat_tools
    with pytest.raises(AgentNoUsableToolsError) as exc:
        build_tools(tools, demanded=(None, "big"))
    assert "'big'" in exc.value.message and exc.value.details["param"] == "tools[0]"


# --- the three views, on both engines --------------------------------------------------------


SHOWN = ClientTool("Write", obj({"text": {"type": "string", "maxLength": 20}}, "text", **{"$schema": "s"}), "Shown.")
HIDDEN = ClientTool("Loaded", obj({"text": STRING}, "text"), "Hidden.", visible=False)


def agent_request(tools=(SHOWN, HIDDEN), messages=USER, **over: Any) -> AgentChatRequest:
    built = build_tools(tools, fmt=QWEN3_XML, builds=over.pop("builds", fine))
    context = AgentContext(endpoint="messages", visible=built.visible, grammar_tools=built.grammar_tools,
                           full_schemas=built.full_schemas)
    return AgentChatRequest.build(context, **{"model": "m", "messages": messages, "tools": built.chat_tools,
                                              "max_tokens": 64, **over})


def xml(name: str, text: str) -> str:
    return f"\n<function={name}>\n<parameter=text>\n{text}\n</parameter>\n</function>\n</tool_call>"


def test_gguf_lists_the_visible_tool_and_builds_its_grammar_from_the_reduced_ones(monkeypatch):
    FakeLlamaCpp(monkeypatch)
    run = service(FakeLlama(QWEN36, []))._llamacpp_tool_run(
        agent_request(tool_choice="required", chat_template_kwargs=NO_THINK))
    assert "Shown." in run.prompt and "Hidden." not in run.prompt  # M-4
    assert '"maxLength": 20' in run.prompt and '"$schema"' in run.prompt  # the client's own schema
    assert "<function=Write>" in run.grammar_text and "<function=Loaded>" in run.grammar_text
    assert "[^<]{" not in run.grammar_text and "tc-xtext" in run.grammar_text  # M-5, M-6
    assert run.schemas["Write"] == SHOWN.parameters  # the check after generation reads the full one


def test_the_room_held_back_for_a_call_is_measured_from_what_the_grammar_requires(monkeypatch):
    """A client may require an argument it does not define. The grammar cannot generate it, so it needs no room."""
    FakeLlamaCpp(monkeypatch)
    ghost = ClientTool("f", obj({"text": STRING}, "text", "g" * 200))
    plain = ClientTool("f", obj({"text": STRING}, "text"))
    reserves = [service(FakeLlama(QWEN36, []))._llamacpp_tool_run(
        agent_request([tool], max_tokens=2000)).call_reserve for tool in (ghost, plain)]
    assert reserves[0] == reserves[1] > 0


@pytest.mark.parametrize("name", ["Write", "Loaded"])
async def test_an_argument_holding_an_angle_bracket_comes_back_whole(monkeypatch, name):
    FakeLlamaCpp(monkeypatch)
    llama = FakeLlama(QWEN36, [(xml(name, "if a < b:"), "stop")])
    answer = await complete(llama, agent_request(tool_choice="required", chat_template_kwargs=NO_THINK))
    [call] = answer.choices[0].message.tool_calls
    function = call["function"] if isinstance(call, dict) else call.function.model_dump()
    assert function["name"] == name and json.loads(function["arguments"]) == {"text": "if a < b:"}


def test_transformers_lists_the_visible_tool_and_still_reads_a_call_of_the_hidden_one():
    svc = served("hermes", "x")
    prompt, plan = svc._chat_prompt(agent_request(messages=HF_USER))
    assert "Shown." in prompt and "Hidden." not in prompt  # M-4
    reply = '<tool_call>\n{"name": "Loaded", "arguments": {"text": "x"}}\n</tool_call>'
    [call] = parse_tool_calls(reply, plan).tool_calls
    assert call["function"]["name"] == "Loaded"


def test_the_probe_span_is_found_in_the_prompt_that_was_served():
    """The span is placed in a second render. Listing the hidden tool there puts it in the wrong place."""
    from miserver.services.prompt_encoding import encode_rendered_chat

    svc, request, context = served("hermes", "x"), agent_request(messages=HF_USER), _Context()
    prompt, plan = svc._chat_prompt(request)
    ids = encode_rendered_chat(svc._tokenizer, prompt, return_tensors="pt")["input_ids"]
    svc._probe_note_last_user_span(context, request.messages, ids, None, tool_plan=plan)
    assert context.reason is None, context.reason
    text = svc._tokenizer.decode(ids[0][context.span[0]:context.span[1]].tolist())
    assert "Weather in Paris?" in text and "Shown." not in text


def test_a_chat_request_has_one_view():
    _, plan = served("hermes", "x")._chat_prompt(ChatCompletionRequest(
        model="m", messages=HF_USER, tools=build_tools([SHOWN]).chat_tools))
    assert plan.template_tools is plan.tools and plan.grammar_tools is plan.tools
