"""OpenAI function calling on the transformers engine (operator bug 2026-10-28).

THE DEFECT IT REMOVES. `tools` and `tool_choice` were refused on every cell of the request policy
("function calling is not implemented"), so Open WebUI in native function-calling mode could not
use any model served by miServer. This module is the whole of the transformers engine's tool support:

* `plan_tools` decides, from the request and the resident tokenizer, what the template is given
  (`tools`) and what the assistant turn is opened with (`prefill`), or refuses with a reason;
* `template_messages` builds the message list the template sees, tool-call history included
  (an assistant message's `tool_calls`, a `role: tool` message's `tool_call_id`);
* `parse_tool_calls` turns the model's output into OpenAI `tool_calls`, or returns None so the
  caller serves the text as plain content — UNPARSEABLE OUTPUT IS NEVER AN ERROR;
* `ToolCallStreamFilter` does the same for a stream: content passes through until a call starts,
  then the call is withheld and emitted as one `tool_calls` delta at the end.

THE FORMATS, read off the real templates (LiquidAI/LFM2.5-1.2B-Instruct rev 0f604ada,
Qwen/Qwen2.5-7B-Instruct, meta-llama/Llama-3.1-8B-Instruct; 2026-10-28):

* `lfm2`   — `<|tool_call_start|>[name(arg='v', n=1)]<|tool_call_end|>` (Pythonic). The two marker
             tokens are NOT special in the LFM2.5 vocabulary, so they survive the
             `skip_special_tokens=True` decode every path uses.
* `hermes` — `<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>` (Qwen2.5 and other
             Hermes-style templates). `<tool_call>` is a NON-special added token in Qwen2.5.
* `llama3_json` — the whole reply is `{"name": ..., "parameters": {...}}` (Llama 3.1/3.2/3.3).
             `<|python_tag|>` is special and is removed by the decode; its text is tolerated too.
* `qwen3_xml` — `<tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n
             </function>\\n</tool_call>` (Qwen3.5/Qwen3.6 and Qwen3-Coder templates; read off the
             `tokenizer.chat_template` of unsloth/Qwen3.6-27B-GGUF Q4_K_M, 2026-11-21). A string
             parameter's VALUE is raw text; any other type is JSON. Recognised BEFORE `hermes`,
             because these templates also say `<tool_call>` and were mistaken for Hermes JSON (the
             reply then never parsed and every call was served as content).

A template that takes tools in a format not listed (Gemma 4's `<|tool_call>call:...`, whose
markers are special tokens the decode removes) is REFUSED with the reason, never served with the
call flattened into prose.

`tool_choice`: `none` renders no tools (the model cannot call what it was not shown); `auto`
renders them and parses; `required` and a named function also OPEN the call in the assistant turn
(`prefill`), which is how a plain transformers model is made to call a tool — the forced prefix is
part of the prompt, and the parser reads `prefill + generated text`.

THE PROMPT A PROBE SEES. The served prompt is `render + prefill`. The render goes through
`prompt_encoding.encode_rendered_chat` like every chat (the template still begins with the BOS
text, so the double-BOS rule is unchanged). A `last_user` window is resolved against the RENDER
(tools included): `prefill_token_count` says how many trailing served ids are the prefill.
"""

from __future__ import annotations

import ast
import json
import math
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from miserver.api.schemas.openai import carries_tool_history as _carries_tool_history
from miserver.core.errors import FieldNotHonouredError

LFM2 = "lfm2"
HERMES = "hermes"
LLAMA3_JSON = "llama3_json"
QWEN3_XML = "qwen3_xml"

#: Every recognised format, in detection order.
FORMATS: tuple[str, ...] = (LFM2, QWEN3_XML, HERMES, LLAMA3_JSON)

_LFM2_START, _LFM2_END = "<|tool_call_start|>", "<|tool_call_end|>"
_HERMES_START, _HERMES_END = "<tool_call>", "</tool_call>"
_PYTHON_TAG = "<|python_tag|>"
_XML_FUNCTION, _XML_FUNCTION_END = "<function=", "</function>"
_XML_PARAMETER, _XML_PARAMETER_END = "<parameter=", "</parameter>"

#: The marker that opens a call in the generated text, per format (None: the reply IS the call).
START_MARKERS: dict[str, str | None] = {
    LFM2: _LFM2_START,
    HERMES: _HERMES_START,
    QWEN3_XML: _HERMES_START,
    LLAMA3_JSON: None,
}

#: The text that closes one call, per format (None: the call ends with the reply).
END_MARKERS: dict[str, str | None] = {
    LFM2: _LFM2_END,
    HERMES: _HERMES_END,
    QWEN3_XML: _HERMES_END,
    LLAMA3_JSON: None,
}

UNSUPPORTED_TEMPLATE = (
    "this model's chat template takes no tools, so they cannot be shown to the model"
)
UNRECOGNISED_FORMAT = (
    "miServer does not recognise this model's tool-call output format, so a call could not be "
    "returned as tool_calls (recognised: LFM2 <|tool_call_start|>, Qwen3.5/3.6 <tool_call> "
    "<function=...>, Hermes/Qwen2.5 <tool_call>, Llama 3.1 JSON)"
)


@dataclass(frozen=True)
class ToolPlan:
    """What one request's tools change: the template's `tools`, the assistant turn's opening, and
    the parser to run on the reply."""

    tools: list[dict[str, Any]]
    fmt: str
    prefill: str = ""
    names: frozenset[str] = field(default_factory=frozenset)
    parallel: bool = True
    #: An agent request (057) lists fewer tools than it accepts calls of, and gives its grammar reduced
    #: schemas. None on a chat request, where all three are `tools`. They live on the plan because a request is
    #: rendered more than once (`probes.py` finds the last user turn in a second render).
    visible: frozenset[str] | None = None
    reduced: list[dict[str, Any]] | None = None

    @property
    def template_tools(self) -> list[dict[str, Any]]:
        """What the chat template lists."""
        if self.visible is None:
            return self.tools
        return [t for t in self.tools if _tool_name(t) in self.visible]

    @property
    def grammar_tools(self) -> list[dict[str, Any]]:
        """What the llama.cpp call grammar is built from."""
        return self.tools if self.reduced is None else self.reduced


def _template_text(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        return template
    if isinstance(template, Mapping):  # named templates: any of them may be the tool one
        return "\n".join(str(v) for v in template.values())
    if isinstance(template, Sequence):
        return "\n".join(str(t.get("template", "")) if isinstance(t, Mapping) else str(t)
                         for t in template)
    return ""


def detect_format(template: str) -> str | None:
    """The tool-call output format a chat template teaches, or None when none is recognised."""
    if _LFM2_START in template:
        return LFM2
    if _HERMES_START in template and _XML_FUNCTION in template and _XML_PARAMETER in template:
        return QWEN3_XML
    if _HERMES_START in template:
        return HERMES
    if _PYTHON_TAG in template or ("ipython" in template and '"parameters"' in template):
        return LLAMA3_JSON
    return None


def template_takes_tools(template: str) -> bool:
    """Whether the template reads a `tools` variable at all (a template that does not would
    render the request exactly as without tools — the silent drop this module exists to end)."""
    return re.search(r"\btools\b", template) is not None


def _tool_name(tool: Any) -> str | None:
    function = tool.get("function") if isinstance(tool, Mapping) else None
    name = function.get("name") if isinstance(function, Mapping) else None
    return name if isinstance(name, str) else None


def _choice_name(tool_choice: Any) -> str | None:
    """The function a `tool_choice` forces, from the request model or a plain dict."""
    if isinstance(tool_choice, Mapping):
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, Mapping) else None
    else:
        name = getattr(getattr(tool_choice, "function", None), "name", None)
    return name if isinstance(name, str) else None


def _prefill(fmt: str, forced_name: str | None) -> str:
    """The text that opens a call in the assistant turn (`required`, or a named function)."""
    if fmt == LFM2:
        return _LFM2_START + "[" + (f"{forced_name}(" if forced_name else "")
    if fmt == HERMES:
        return _HERMES_START + "\n" + (
            '{"name": ' + json.dumps(forced_name) + ', "arguments": ' if forced_name else ""
        )
    if fmt == QWEN3_XML:
        return _HERMES_START + "\n" + _XML_FUNCTION + (f"{forced_name}>\n" if forced_name else "")
    # Llama 3.1: the reply is the JSON object itself.
    return '{"name": ' + (json.dumps(forced_name) + ', "parameters": ' if forced_name else '"')


def plan_tools(request: Any, tokenizer: Any) -> ToolPlan | None:
    """The request's tool plan, None when it renders no tools, or a 400 naming `tools`.

    Raises:
        FieldNotHonouredError: the template takes no tools, or its output format is not one this
            module can turn back into `tool_calls`.
    """
    tools = getattr(request, "tools", None)
    if not tools:
        return None
    choice = getattr(request, "tool_choice", None)
    if choice is None:
        choice = "auto"
    if choice == "none":
        return None
    template = _template_text(tokenizer)
    if not template or not template_takes_tools(template):
        raise FieldNotHonouredError(
            f"'tools' is not honoured on /v1/chat/completions: {UNSUPPORTED_TEMPLATE}",
            details={"param": "tools"},
        )
    fmt = detect_format(template)
    if fmt is None:
        raise FieldNotHonouredError(
            f"'tools' is not honoured on /v1/chat/completions: {UNRECOGNISED_FORMAT}",
            details={"param": "tools"},
        )
    rendered = [tool_dict(t) for t in tools]
    names = frozenset(n for n in (_tool_name(t) for t in rendered) if n)
    forced = _choice_name(choice)
    prefill = _prefill(fmt, forced) if (choice == "required" or forced) else ""
    parallel = getattr(request, "parallel_tool_calls", None) is not False
    from miserver.services.agent_requests.context import agent_context

    agent = agent_context(request)
    return ToolPlan(
        tools=rendered, fmt=fmt, prefill=prefill, names=names, parallel=parallel,
        visible=agent.visible if agent is not None else None,
        reduced=agent.grammar_tools if agent is not None and agent.grammar_tools else None,
    )


def tool_dict(tool: Any) -> dict[str, Any]:
    """A tool as the plain dict a template expects (`{"type": "function", "function": {...}}`)."""
    if hasattr(tool, "model_dump"):
        dumped: dict[str, Any] = tool.model_dump(exclude_none=True)
        return dumped
    return dict(tool)


def _arguments_object(arguments: Any) -> Any:
    """History arguments as the MAPPING templates expect. OpenAI clients send a JSON string; the
    LFM2.5 template raises on one and Qwen2.5/Llama 3.1 would double-encode it (`| tojson`)."""
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except ValueError:
            return arguments  # not JSON: the template decides (LFM2.5 refuses it, loudly)
        return parsed if isinstance(parsed, dict) else arguments
    return {} if arguments is None else arguments


def _history_tool_calls(tool_calls: Iterable[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for call in tool_calls:
        call = dict(call) if isinstance(call, Mapping) else {}
        function = dict(call.get("function") or {})
        function["arguments"] = _arguments_object(function.get("arguments"))
        entry: dict[str, Any] = {"type": call.get("type") or "function", "function": function}
        if call.get("id") is not None:
            entry["id"] = call["id"]
        out.append(entry)
    return out


def template_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """The message dicts a chat template receives.

    `role` and `content` always (as before); `tool_calls` only on a message that carries them and
    `tool_call_id` only on one that has it — Llama 3.1's template tests `'tool_calls' in message`,
    so a key present with a null value would be rendered as a call.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            entry["tool_calls"] = _history_tool_calls(tool_calls)
        tool_call_id = getattr(m, "tool_call_id", None)
        if tool_call_id is not None:
            entry["tool_call_id"] = tool_call_id
        # Earlier reasoning, for an agent request only (057 FR-057.5). Every render of a request reads this
        # function, so the served prompt and a probe's span render agree. A template that does not show
        # earlier reasoning ignores the key; chat's messages never carry it.
        if getattr(type(m), "template_reasoning", False) is True and m.reasoning_content:
            entry["reasoning_content"] = m.reasoning_content
        out.append(entry)
    return out


def carries_tool_history(messages: Sequence[Any]) -> bool:
    """Whether any message is a tool result or an assistant tool call (the schema module's rule,
    which the request policy also reads)."""
    return _carries_tool_history(messages)


def prefill_token_count(tokenizer: Any, plan: ToolPlan | None) -> int:
    """How many trailing ids of a served prompt are the plan's prefill (0 without one)."""
    if plan is None or not plan.prefill:
        return 0
    return len(tokenizer(plan.prefill, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------


def _arguments_json(arguments: Any) -> str:
    """JSON that every client can read. A model may write half a character (`"\\ud83d"`), which cannot be sent, or a
    number JSON does not have (`NaN`, `1e999`)."""

    def finite(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        return [finite(v) for v in value] if isinstance(value, (list, tuple)) else value

    try:
        text = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    except ValueError:
        text = json.dumps(finite(arguments), ensure_ascii=False)
    return re.sub("[\ud800-\udfff]", "\ufffd", text)


def _call(name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": _arguments_json(arguments)},
    }


_PY_LITERALS = {"true": True, "false": False, "null": None, "none": None}


def _py_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Name) and node.id.lower() in _PY_LITERALS:
        return _PY_LITERALS[node.id.lower()]
    return ast.literal_eval(node)


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _pythonic_calls(text: str) -> list[tuple[str, Any]] | None:
    """`[f(a=1, b='x'), g()]` (or one bare call) as (name, arguments) pairs, or None."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    calls: list[tuple[str, Any]] = []
    for node in nodes:
        if not isinstance(node, ast.Call) or node.args:
            return None  # positional arguments have no names to map to parameters
        name = _dotted(node.func)
        if name is None:
            return None
        try:
            arguments = {kw.arg: _py_value(kw.value) for kw in node.keywords if kw.arg}
        except (ValueError, SyntaxError, TypeError):
            return None
        if len(arguments) != len(node.keywords):
            return None  # `**kwargs` has no literal meaning
        calls.append((name, arguments))
    return calls


def _json_calls(value: Any, keys: tuple[str, ...]) -> list[tuple[str, Any]] | None:
    items = value if isinstance(value, list) else [value]
    calls: list[tuple[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None
        arguments: Any = None
        for key in keys:
            if key in item:
                arguments = item[key]
                break
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return None
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return None
        calls.append((item["name"], arguments))
    return calls


def _blocks(text: str, start: str, end: str,
            closes_at: Callable[[str, int], int] | None = None) -> tuple[list[str], str]:
    """The bodies between `start` and `end` (the LAST block may be unterminated: generation can
    stop on EOS right after the call) and the text outside every block.

    `closes_at(text, i)`: where to start looking for the `end` of the body at `i`, when a value in the
    body may hold that text itself."""
    bodies: list[str] = []
    outside: list[str] = []
    pos = 0
    while True:
        i = text.find(start, pos)
        if i < 0:
            outside.append(text[pos:])
            break
        outside.append(text[pos:i])
        j = text.find(end, closes_at(text, i + len(start)) if closes_at else i + len(start))
        if j < 0:
            bodies.append(text[i + len(start):])
            break
        bodies.append(text[i + len(start):j])
        pos = j + len(end)
    return bodies, "".join(outside)


def _parse_lfm2(text: str) -> tuple[str, list[tuple[str, Any]]] | None:
    bodies, outside = _blocks(text, _LFM2_START, _LFM2_END)
    if not bodies:
        return None
    calls: list[tuple[str, Any]] = []
    for body in bodies:
        found = _pythonic_calls(body)
        if found is None:
            try:
                found = _json_calls(json.loads(body), ("arguments", "parameters"))
            except ValueError:
                found = None
        if not found:
            return None
        calls.extend(found)
    return outside, calls


def _after_json(text: str, at: int) -> int:
    """The end of the JSON value at `at`, or `at` when there is none: a string in it may hold the closing tag."""
    while at < len(text) and text[at].isspace():
        at += 1
    try:
        return json.JSONDecoder().raw_decode(text, at)[1]
    except ValueError:
        return at


def _parse_hermes(text: str) -> tuple[str, list[tuple[str, Any]]] | None:
    bodies, outside = _blocks(text, _HERMES_START, _HERMES_END, _after_json)
    if not bodies:
        return None
    calls: list[tuple[str, Any]] = []
    for body in bodies:
        try:
            found = _json_calls(json.loads(body.strip()), ("arguments", "parameters"))
        except ValueError:
            return None
        if not found:
            return None
        calls.extend(found)
    return outside, calls


def _parse_llama3_json(text: str) -> tuple[str, list[tuple[str, Any]]] | None:
    body = text.strip()
    if body.startswith(_PYTHON_TAG):
        body = body[len(_PYTHON_TAG):].lstrip()
    if not body.startswith("{"):
        return None
    decoder = json.JSONDecoder()
    calls: list[tuple[str, Any]] = []
    pos = 0
    while pos < len(body):
        try:
            value, end = decoder.raw_decode(body, pos)
        except ValueError:
            return None
        found = _json_calls(value, ("parameters", "arguments"))
        if not found:
            return None
        calls.extend(found)
        pos = end
        while pos < len(body) and body[pos] in " \t\r\n;":
            pos += 1
    return "", calls


def resolve_local_ref(schema: Any, root: Any) -> Any:
    """`schema` with a local `#/$defs/...` reference followed (once per hop, at most 32 hops)."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, Mapping) else None
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return schema
        node: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or part not in node:
                return schema
            node = node[part]
        schema = node
    return schema


def xml_value_is_raw(schema: Any, root: Any) -> bool:
    """Whether a Qwen3.5/3.6 parameter's value is RAW TEXT (a string) or JSON (anything else).

    The template writes a string argument as itself and any other value with `tojson`, so a
    parameter is raw exactly when its schema says string: `type: "string"`, or an untyped
    `enum`/`const` whose every value is a string. The llama.cpp grammar and both parsers read this
    one rule, so what the grammar generates is what the parser reads back.
    """
    schema = resolve_local_ref(schema, root)
    if not isinstance(schema, Mapping):
        return False
    if "type" in schema:
        return schema.get("type") == "string"
    if "const" in schema:
        return isinstance(schema["const"], str)
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return all(isinstance(v, str) for v in schema["enum"])
    return False


def _xml_value(raw: str, schema: Any, root: Any, *, strict: bool) -> Any:
    if schema is not None and xml_value_is_raw(schema, root):
        return raw
    try:
        return json.loads(raw.strip())
    except ValueError:
        if strict:
            raise
        return raw  # an undeclared or mistyped parameter: the text the model wrote


def _parameters_of(plan: ToolPlan, name: str) -> Any:
    for tool in plan.tools:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if isinstance(function, Mapping) and function.get("name") == name:
            return function.get("parameters")
    return None


def _strip_one_newline(raw: str) -> str:
    if raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\n"):
        raw = raw[:-1]
    return raw


#: The end of one call and the start of the next.
_NEXT_CALL = re.compile(rf"{_XML_FUNCTION_END}\s*{_HERMES_END}\s*{_HERMES_START}\s*{_XML_FUNCTION}")


def _after_parameters(text: str, at: int, last: int) -> int:
    """The end of the last parameter block of the call at `at`. Only `</parameter>` ends a value, so a file a
    model writes may hold `</function>` or `</tool_call>`, and neither closes the call before this place.

    `last`: where the last `</parameter>` of `text` is, so that a text without one is not searched for each call."""
    opening = re.compile(rf"\s*(?:{_XML_FUNCTION}[^>]*>\s*)?{_XML_PARAMETER}")
    while at <= last and (found := opening.match(text, at)) is not None:
        end = text.find(_XML_PARAMETER_END, found.end())
        if end < 0:
            break
        at = end + len(_XML_PARAMETER_END)
    return at


def parse_qwen3_xml(
    text: str, plan: ToolPlan, *, strict: bool = False
) -> tuple[str, list[tuple[str, Any]]] | None:
    """`<tool_call>\\n<function=N>\\n<parameter=P>\\nV\\n</parameter>\\n</function>\\n</tool_call>`
    blocks as (outside text, [(name, arguments)]), or None when a block does not have that shape.

    A value is cut at the FIRST `</parameter>` after its opening tag, one newline stripped from
    each end (the template writes `>\\nVALUE\\n</`), whatever else it holds. `strict` (the llama.cpp path, whose grammar
    guarantees the shape) refuses a JSON-typed value that does not parse rather than keeping its
    text. Without it, a value that holds the end of a call and the start of another is refused: its
    own end is missing, and it would swallow the next call. A parameter written twice: never a call, except under `strict`, where the last value
    counts, as in JSON (a function with many optional parameters admits it: `any_order`).
    """
    last = text.rfind(_XML_PARAMETER_END)
    bodies, outside = _blocks(text, _HERMES_START, _HERMES_END, lambda t, at: _after_parameters(t, at, last))
    if not bodies:
        return None
    calls: list[tuple[str, Any]] = []
    for body in bodies:
        block = body.strip()
        if not block.startswith(_XML_FUNCTION):
            return None
        close = block.find(">")
        if close < 0:
            return None
        name = block[len(_XML_FUNCTION):close].strip()
        rest = block[close + 1:]
        end = rest.find(_XML_FUNCTION_END, _after_parameters(rest, 0, rest.rfind(_XML_PARAMETER_END)))
        if end < 0:
            if strict:
                return None
            end = len(rest)
        elif rest[end + len(_XML_FUNCTION_END):].strip():
            return None
        inner = rest[:end]
        parameters = _parameters_of(plan, name)
        properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
        arguments: dict[str, Any] = {}
        pos = 0
        while True:
            i = inner.find(_XML_PARAMETER, pos)
            if i < 0:
                break
            if inner[pos:i].strip():
                return None  # text between parameters is not this format
            j = inner.find(">", i)
            k = inner.find(_XML_PARAMETER_END, j + 1) if j >= 0 else -1
            if k < 0:
                return None
            if not strict and _NEXT_CALL.search(inner, j, k):
                # Without a grammar: this value was never closed, and the end found is that of a later call.
                return None
            pname = inner[i + len(_XML_PARAMETER):j].strip()
            if not pname or (pname in arguments and not strict):
                return None
            sub = properties.get(pname) if isinstance(properties, Mapping) else None
            try:
                arguments[pname] = _xml_value(
                    _strip_one_newline(inner[j + 1:k]), sub, parameters, strict=strict
                )
            except ValueError:
                return None
            pos = k + len(_XML_PARAMETER_END)
        if inner[pos:].strip():
            return None
        if not name:
            return None
        calls.append((name, arguments))
    return outside, calls


def unopened_call_at(text: str, plan: ToolPlan, start: int = 0, line: int = 0) -> int | None:
    """Where the first call without its opening tag begins at or after `start`, or None.

    Qwen3-Coder often writes `<function=NAME>` at once, and then the closing `</tool_call>` (live, 2027-01-02: six of
    seven replies to Codex). It is a call only with the name of an offered function, at the start of a line, and with
    nothing but a tag after it on that line: a sentence about the tag is none. `line`: a place that counts as a line's start."""
    at = text.find(_XML_FUNCTION, start) if plan.fmt == QWEN3_XML else -1
    while at >= 0:
        close = text.find(">", at)
        if close < 0:
            return None
        if (text[at + len(_XML_FUNCTION):close] in plan.names
                and not text[max(text.rfind("\n", line, at) + 1, line):at].strip()
                and _TAG_ENDS.match(text, close + 1)):
            return at
        at = text.find(_XML_FUNCTION, at + 1)
    return None


#: What follows the `>` of a function tag that opens a call: the line's end, or the next tag.
_TAG_ENDS = re.compile(r"[^\S\n]*[\n<]")


def unopened_call_held(text: str, plan: ToolPlan) -> int:
    """How many characters at the end of `text` may still become `unopened_call_at`."""
    tail = text[text.rfind("\n") + 1:].lstrip()
    if plan.fmt != QWEN3_XML or not tail.startswith("<"):
        return 0
    tags = (f"{_XML_FUNCTION}{name}>" for name in plan.names)
    return len(tail) if any(tag.startswith(tail) or tail.rstrip() == tag for tag in tags) else 0


def _unopened_call_end(text: str, at: int, last: int) -> int | None:
    """The end of the body of the call at `at`, which lacks its opening tag, or None when it has no proper end."""
    end = max(_after_parameters(text, at, last), text.find(">", at) + 1)
    end += len(text[end:]) - len(text[end:].lstrip())
    if text.startswith(_XML_FUNCTION_END, end):
        return end + len(_XML_FUNCTION_END)
    return end if text.startswith(_HERMES_END, end) else None


def _with_opening_tags(text: str, plan: ToolPlan) -> str:
    """`text` with the wrapper tags of each call that lacks its opening one. What does not parse as a call alone is left
    as it is, so that it cannot cost the reply its other calls."""
    last = text.rfind(_XML_PARAMETER_END)
    out: list[str] = []
    done = seek = 0  # `text` up to `done` is in `out`
    while (bare := unopened_call_at(text, plan, seek, done)) is not None:
        opened = text.find(_HERMES_START, seek, bare)
        if opened >= 0:  # a whole call first: what its values hold is not a call
            end = text.find(_HERMES_END, _after_parameters(text, opened + len(_HERMES_START), last))
            if end < 0:
                break
            end += len(_HERMES_END)
            out.append(text[done:end])
        else:
            found = _unopened_call_end(text, bare, last)
            call = None if found is None else f"{_HERMES_START}{text[bare:found]}{_HERMES_END}"
            if found is None or call is None or parse_qwen3_xml(call, plan) is None:
                seek = bare + 1
                continue
            out += text[done:bare], call
            closing = _CLOSING_TAG.match(text, found)
            end = closing.end() if closing else found
        done = seek = end
    return "".join(out) + text[done:]


_CLOSING_TAG = re.compile(rf"\s*{_HERMES_END}")


_PARSERS = {LFM2: _parse_lfm2, HERMES: _parse_hermes, LLAMA3_JSON: _parse_llama3_json}


@dataclass(frozen=True)
class ParsedReply:
    """A reply with its calls taken out: `content` is the text outside them (None when empty)."""

    content: str | None
    tool_calls: list[dict[str, Any]]


def parse_tool_calls(text: str | None, plan: ToolPlan) -> ParsedReply | None:
    """The calls in `text` (which must already include the plan's prefill), or None.

    None means "serve the text as content": no call found, a call that does not parse, or a call
    naming a function the request did not offer (a model answering with a JSON object is not
    calling a tool because the object has a `name` key).
    """
    if not text:
        return None
    try:
        if plan.fmt == QWEN3_XML:
            parsed = parse_qwen3_xml(_with_opening_tags(text, plan), plan)
        else:
            parsed = _PARSERS[plan.fmt](text)
    except (RecursionError, MemoryError):  # pathological model output: content, not a 500
        return None
    if parsed is None:
        return None
    outside, calls = parsed
    if not calls or any(name not in plan.names for name, _ in calls):
        return None
    if not plan.parallel:
        calls = calls[:1]
    content = outside.strip() or None
    return ParsedReply(content=content, tool_calls=[_call(n, a) for n, a in calls])


def stream_deltas(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`tool_calls` in the streaming delta shape: each call with its `index`."""
    return [{"index": i, **call} for i, call in enumerate(tool_calls)]


class ToolCallStreamFilter:
    """Passes content through until a call may have started, then withholds the rest.

    `feed(piece)` returns the content to emit now ("" when everything is withheld); `finish()`
    returns `(content_to_emit, tool_calls)`: the parsed calls, or — when the withheld text does
    not parse — that text as content, so nothing the model wrote is lost.
    """

    def __init__(self, plan: ToolPlan) -> None:
        self.plan = plan
        self._marker = START_MARKERS[plan.fmt]
        # A forced call (prefill) is a call from the first token: withhold everything.
        self._held = plan.prefill
        self._holding = bool(plan.prefill)
        self._passthrough = False
        self._pending = ""  # a tail that may be the start of the marker
        self._line = ""  # the line passed on so far, for a call without its opening tag

    def feed(self, piece: str | None) -> str:
        if not piece:
            return ""
        if self._holding:
            self._held += piece
            return ""
        if self._passthrough:
            return piece
        text = self._pending + piece
        self._pending = ""
        if self._marker is None:  # Llama 3.1 JSON: a call is the WHOLE reply, opening with `{`
            stripped = text.lstrip()
            if not stripped:
                self._pending = text
                return ""
            if stripped.startswith("{") or stripped.startswith(_PYTHON_TAG[: len(stripped)]):
                self._holding = True
                self._held = text
                return ""
            self._passthrough = True
            return text
        i, known = text.find(self._marker), len(self._line)
        bare = unopened_call_at(self._line + text, self.plan, known)
        if bare is not None and (i < 0 or bare - known < i):
            i = bare - known
        if i >= 0:
            self._holding = True
            self._held = text[i:]
            return text[:i]
        # Keep back a tail that could be the first characters of the marker.
        held = next((k for k in range(min(len(self._marker) - 1, len(text)), 0, -1)
                     if self._marker.startswith(text[-k:])), 0)
        held = max(held, min(unopened_call_held(self._line + text, self.plan), len(text)))
        text, self._pending = text[:len(text) - held], text[len(text) - held:]
        line = (self._line + text).rsplit("\n", 1)[-1]
        self._line = "." if line.strip() else ""  # only whether it is blank matters
        return text

    def finish(self) -> tuple[str | None, list[dict[str, Any]]]:
        if not self._holding:
            tail, self._pending = self._pending, ""
            return (tail or None), []
        parsed = parse_tool_calls(self._held, self.plan)
        if parsed is None:
            return (self._held or None), []
        # Content outside the call that was withheld with it (e.g. text after the call).
        return parsed.content, parsed.tool_calls
