"""An agent's tools: names the model can be shown, and schemas the grammar can hold (057 FTDD §3.3).

Three views of one list. The model is shown the client's own schema; the finished call is checked against that
schema; the GGUF grammar gets a REDUCED copy, because llama-cpp-python's converter drops or mistranslates what
it does not read (`miserver/api/json_schema_subset.py`). Every reduction only widens what may be generated.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from miserver.api.json_schema_subset import (
    JSON_TYPES,
    MAX_DEPTH,
    MAX_SCHEMA_BYTES,
    _lc_type_admits,
    annotation_only,
    llamacpp_tool_offending_keywords,
)
from miserver.core.logging import get_logger
from miserver.services.agent_requests.errors import AgentNoUsableToolsError
from miserver.services.tool_calls import QWEN3_XML, resolve_local_ref, xml_value_is_raw

logger = get_logger(__name__)

#: What chat allows (`ChatToolFunction.name`), and the shape a shortened name keeps.
_SHOWABLE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_KEPT_CHARS, _HASH_CHARS = 55, 8
#: llama.cpp refuses a grammar that repeats a rule too often. A larger array limit is left to the check.
MAX_GRAMMAR_ITEMS = 256
#: Tools whose grammar schema is kept for the loaded model. A client's list is rarely over 200.
MAX_REMEMBERED = 2000

Schema = dict[str, Any]


@dataclass(frozen=True)
class ClientTool:
    """One function tool as an endpoint read it from its client."""

    name: str
    parameters: Any = None
    description: Optional[str] = None
    namespace: Optional[str] = None
    #: Where the request holds it, for the report (`tools[3]`).
    where: str = "tools"
    #: Listed by the template. False for a tool the conversation already describes elsewhere (058 §4).
    visible: bool = True
    #: The grammar and the parser accept a call of it. False for a tool the client has not loaded yet: it
    #: takes part only in the name table, so that loading it later renames nothing.
    callable: bool = True


@dataclass
class AgentTools:
    #: Every callable tool under its shown name, with the client's schema: the chat request's `tools`.
    chat_tools: list[dict[str, Any]] = field(default_factory=list)
    visible: frozenset[str] = frozenset()
    #: The same tools, in the same order, with schemas the grammar holds. Empty off GGUF.
    grammar_tools: list[dict[str, Any]] = field(default_factory=list)
    full_schemas: dict[str, Schema] = field(default_factory=dict)
    #: Shown name -> (namespace, the client's name).
    names: dict[str, tuple[Optional[str], str]] = field(default_factory=dict)
    #: (place in the request, why), for the unused-fields report.
    left_out: list[tuple[str, str]] = field(default_factory=list)

    def shown(self, name: str, namespace: Optional[str] = None) -> Optional[str]:
        """What the model is shown for the client's tool, for history and `tool_choice`."""
        return next((s for s, pair in self.names.items() if pair == (namespace, name)), None)


class _Unusable(Exception):
    """Why one tool cannot be offered."""


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------


def shown_name(name: str, namespace: Optional[str] = None, *, clash: bool = False) -> str:
    """The name the model is shown. It depends only on the client's own names, so it is the same on every turn."""
    base = f"{namespace}__{name}" if namespace else name
    if _SHOWABLE.fullmatch(base) and not clash:
        return base
    digest = hashlib.sha256(json.dumps([namespace, name]).encode("utf-8")).hexdigest()[:_HASH_CHARS]
    return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', base)[:_KEPT_CHARS]}_{digest}"


def _name_table(tools: Sequence[ClientTool]) -> dict[tuple[Optional[str], str], str]:
    pairs = list(dict.fromkeys((t.namespace, t.name) for t in tools))
    plain = [shown_name(name, namespace) for namespace, name in pairs]
    return {pair: shown_name(pair[1], pair[0], clash=plain.count(base) > 1)
            for pair, base in zip(pairs, plain, strict=True)}


# ---------------------------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------------------------


def _check_size(schema: Any) -> None:
    """Refuse by depth FIRST, with a loop: every later reader of the schema, `json.dumps` included, recurses."""
    level, nested = 0, [schema]
    while nested:
        level += 1
        # One level of schema is at most two of JSON (`properties`, then the name).
        if level > 2 * MAX_DEPTH + 2:
            raise _Unusable(f"its schema is nested more than {MAX_DEPTH} levels deep")
        nested = [v for node in nested
                  for v in (node.values() if isinstance(node, dict) else node) if isinstance(v, (dict, list))]
    size = len(json.dumps(schema, separators=(",", ":")).encode("utf-8"))
    if size > MAX_SCHEMA_BYTES:
        raise _Unusable(f"its schema is {size} bytes; the limit is {MAX_SCHEMA_BYTES}")


def _definitions(root: Schema) -> dict[str, tuple[str, Any]]:
    """Each local reference that names a whole definition -> (its name in the reduced copy, the definition)."""
    out: dict[str, tuple[str, Any]] = {}
    for keyword in ("$defs", "definitions"):
        group = root.get(keyword)
        for name, sub in (group.items() if isinstance(group, dict) else ()):
            escaped = name.replace("~", "~0").replace("/", "~1")
            # Numbered: the converter makes rule names of these, and two names may differ only in what it replaces.
            out[f"#/{keyword}/{escaped}"] = (str(len(out)), sub)
    return out


#: Where a schema can name an object's properties away from its own `properties`.
_CHOICES = ("anyOf", "oneOf")
_BESIDE = ("allOf", *_CHOICES, "if", "then", "else", "dependentSchemas", "dependencies")


def _names_more(node: Schema, named: Any) -> bool:
    """Whether `node` names a property that is not in `named`, in a list of required ones or beside `properties`.

    The converter closes an object that says nothing of other properties, so such a name could not be written.
    """
    required = node.get("required")
    if isinstance(required, list) and any(isinstance(r, str) and r not in named for r in required):
        return True
    for asked in [v for k in ("dependentRequired", "dependencies") for v in _dict(node.get(k)).values()]:
        if isinstance(asked, list) and any(isinstance(r, str) and r not in named for r in asked):
            return True
    for keyword in _BESIDE:
        value = node.get(keyword)
        if keyword in ("dependentSchemas", "dependencies"):
            value = list(value.values()) if isinstance(value, dict) else None
        for sub in value if isinstance(value, list) else [value]:
            if isinstance(sub, dict) and (
                "$ref" in sub or sub.get("patternProperties")
                or any(name not in named for name in _dict(sub.get("properties"))) or _names_more(sub, named)
            ):
                return True
    return False


def _dict(value: Any) -> Schema:
    return value if isinstance(value, dict) else {}


def _other_properties(node: Schema, defs: dict[str, tuple[str, Any]]) -> Any:
    """What the reduced object says of properties it does not name: False, True, a schema, or None to say nothing."""
    extra, patterns = node.get("additionalProperties"), _dict(node.get("patternProperties"))
    if patterns:
        # Closed, and with one pattern: whatever is not named must fit that pattern's schema.
        return _reduce(next(iter(patterns.values())), defs) or True if extra is False and len(patterns) == 1 else True
    if extra is False:
        return False
    if extra is True or isinstance(extra, dict):
        return _reduce(extra, defs) or True
    return True if _names_more(node, _dict(node.get("properties"))) else None


def _reduce(node: Any, defs: dict[str, tuple[str, Any]]) -> Schema:
    """`node` with only what the converter enforces. Follows the branch order of `_lc_walk`, which mirrors it.

    A keyword is kept because it is named here. One that JSON Schema adds later is removed, never passed on.
    """
    if not isinstance(node, dict) or annotation_only(node):
        return {}  # `true`, or nothing that constrains: any value
    if "$ref" in node:
        ref = node["$ref"]
        return {"$ref": f"#/$defs/{defs[ref][0]}"} if isinstance(ref, str) and ref in defs else {}
    kind = node.get("type")
    for choice in _CHOICES:  # "exactly one" is checked afterwards; "one of" can be generated
        options = node.get(choice)
        if isinstance(options, list) and any(o is not False for o in options):
            # The converter reads the choice alone, so an object described beside it would be lost.
            if node.get("additionalProperties") or any(
                    k in node for k in ("properties", "patternProperties", "allOf", "required")):
                if kind == "object":
                    break
                if kind is None:
                    return {}
            return {"anyOf": [_reduce(_of_kind(o, kind), defs) for o in options if o is not False]}
    if isinstance(kind, list):
        kinds = [k for k in kind if isinstance(k, str) and k in JSON_TYPES]
        return {"type": kinds} if kinds else {}
    values = [node["const"]] if "const" in node else node.get("enum")
    if isinstance(values, list) and values:
        out: Schema = {"const": values[0]} if "const" in node else {"enum": values}
        if isinstance(kind, str) and all(_lc_type_admits(kind, v) for v in values):
            out["type"] = kind
        return out
    properties, extra = node.get("properties"), node.get("additionalProperties")
    if kind in (None, "object") and (isinstance(properties, dict) or extra is False or isinstance(extra, dict)):
        kept = {k: _reduce(v, defs) for k, v in (properties or {}).items() if v is not False}
        out = {"type": "object", "properties": kept}
        required = node.get("required")
        if isinstance(required, list):
            out["required"] = [r for r in dict.fromkeys(x for x in required if isinstance(x, str)) if r in kept]
        others = _other_properties(node, defs)
        if others is not None:
            out["additionalProperties"] = others
        return out
    if kind in (None, "array") and isinstance(node.get("items"), dict):
        out = {"type": "array", "items": _reduce(node["items"], defs)}
        for bound in ("minItems", "maxItems"):
            limit = node.get(bound)
            if isinstance(limit, int) and not isinstance(limit, bool) and 0 <= limit <= MAX_GRAMMAR_ITEMS:
                out[bound] = limit
        return out
    return {"type": kind} if isinstance(kind, str) and kind in JSON_TYPES else {}


def _of_kind(option: Any, kind: Any) -> Any:
    """One option of a choice, with the type stated beside the choice."""
    if not isinstance(kind, (str, list)) or (isinstance(option, dict) and ("type" in option or "$ref" in option)):
        return option
    return {**_dict(option), "type": kind}


def _same_rawness(reduced: Any, root: Schema, full: Any, full_root: Any) -> Schema:
    """`reduced`, answering `xml_value_is_raw` as the client's schema does.

    In the Qwen3 XML format a string argument is raw text and any other is JSON. The grammar reads the reduced
    schema and the parser the full one. If they disagreed, an argument would come back changed, with no error.
    """
    raw = xml_value_is_raw(full, full_root)
    if raw == xml_value_is_raw(reduced, root):
        return dict(reduced)
    return {"type": "string"} if raw else {}


def grammar_schema(full: Any) -> Schema:
    """The reduced copy of a tool's parameter schema. `full` is not changed.

    Always an object, or a choice of objects: the arguments of a call are one, whatever the schema says.
    """
    full_root, root = _dict(full), _root(full)
    defs = _definitions(full_root)
    if annotation_only(root):
        reduced: Schema = {"type": "object", "properties": {}}
    else:
        body = root
        if isinstance(root.get("properties"), dict):
            # The root must name its properties for the XML format, so they win over what is beside them.
            body = {**{k: v for k, v in root.items() if k not in ("$ref", "enum", "const")}, "type": "object"}
            if "$ref" in root:
                body["additionalProperties"] = True
        reduced = _reduce(body, defs)
    if defs:
        reduced["$defs"] = {new: _reduce(sub, defs) for new, sub in defs.values()}
    if any(resolve_local_ref(o, reduced).get("type") != "object" for o in reduced.get("anyOf") or [reduced]):
        reduced = {"type": "object"}
    client = root.get("properties")
    if isinstance(client, dict) and isinstance(reduced.get("properties"), dict):
        reduced["properties"] = {name: _same_rawness(sub, reduced, client[name], full_root)
                                 for name, sub in reduced["properties"].items()}
    return reduced


def _root(full: Any) -> Schema:
    """The schema of the arguments themselves, with a reference at the root followed."""
    return _dict(resolve_local_ref(_dict(full), _dict(full)))


def _names_only(full: Any) -> Schema:
    """The widest schema that still names the arguments: what a tool falls back to when its own does not build."""
    root = _root(full)
    properties = {k: {"type": "string"} if xml_value_is_raw(v, full) else {}
                  for k, v in _dict(root.get("properties")).items() if v is not False}
    asked = root.get("required")
    required = [r for r in asked if isinstance(r, str) and r in properties] if isinstance(asked, list) else []
    others = _other_properties(root, {})
    return {"type": "object", "properties": properties, "required": required,
            **({} if others is None else {"additionalProperties": bool(others)})}


def _needs_names(full: Any) -> bool:
    """A tool that takes arguments it does not name, which the Qwen3 XML format cannot write."""
    root = _root(full)
    if root.get("properties"):
        return False
    extra = root.get("additionalProperties")
    return extra is True or isinstance(extra, dict) or any(
        k in root for k in ("anyOf", "oneOf", "allOf", "patternProperties"))


# ---------------------------------------------------------------------------------------------
# The request's tools
# ---------------------------------------------------------------------------------------------


def _function(name: str, tool: ClientTool, parameters: Any) -> dict[str, Any]:
    function: dict[str, Any] = {"name": name}
    if tool.description is not None:
        function["description"] = tool.description
    function["parameters"] = parameters
    return {"type": "function", "function": function}


def _for_grammar(name: str, tool: ClientTool, full: Schema, fmt: Optional[str],
                 builds: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    if fmt == QWEN3_XML and _needs_names(full):
        raise _Unusable("this model's call format names each argument, and the tool does not say which it takes")
    error = ""
    for make in (grammar_schema, _names_only):
        try:
            candidate = _function(name, tool, make(full))
            offending = llamacpp_tool_offending_keywords([candidate])
            if offending:
                error = f"{offending[0][0]} at {offending[0][1]}"
                continue
            builds(candidate)
            return candidate
        except Exception as exc:  # noqa: BLE001 - a client's schema in third-party code: any failure is this tool's
            error = type(exc).__name__
    logger.info("agent_tool_not_expressible", tool=name, reason=error)
    raise _Unusable("this model's call grammar cannot be built for its schema")


def _remembered(name: str, tool: ClientTool, full: Schema, fmt: Optional[str],
                builds: Callable[[dict[str, Any]], Any], built: Optional[MutableMapping[str, Any]]) -> dict[str, Any]:
    """`_for_grammar`, once for each tool. Its refusal is remembered too, or it would be worked out every time."""
    if built is None:
        return _for_grammar(name, tool, full, fmt, builds)
    key = hashlib.sha256(json.dumps([fmt, _function(name, tool, full)]).encode("utf-8", "surrogatepass")).hexdigest()
    found = built.get(key)
    if found is None:
        try:
            found = _for_grammar(name, tool, full, fmt, builds)
        except _Unusable as why:
            found = str(why)
        if len(built) >= MAX_REMEMBERED:
            built.clear()
        built[key] = found
    if isinstance(found, str):
        raise _Unusable(found)
    return dict(found)


def build_tools(
    tools: Sequence[ClientTool],
    *,
    fmt: Optional[str] = None,
    builds: Optional[Callable[[dict[str, Any]], Any]] = None,
    demanded: Optional[tuple[Optional[str], str]] = None,
    built: Optional[MutableMapping[str, Any]] = None,
) -> AgentTools:
    """The three views of `tools`, the tools left out, and the name table.

    Args:
        fmt: the model's call format, on GGUF.
        builds: on GGUF, builds the grammar of one tool and raises when it cannot. None on transformers,
            which generates a call without a grammar.
        demanded: the (namespace, name) the client's `tool_choice` requires.
        built: grammar schemas and refusals of earlier requests to the same model, by tool. A client sends its
            whole tool list with every request, and building each grammar takes longer than reading the rest.

    Raises:
        AgentNoUsableToolsError: tools were sent and none can be offered, or the demanded one cannot.
    """
    table = _name_table(tools)
    out = AgentTools(names={shown: pair for pair, shown in table.items()})
    visible: set[str] = set()
    for tool in tools:
        pair = (tool.namespace, tool.name)
        shown = table[pair]
        if not tool.callable:
            continue
        full = tool.parameters if tool.parameters is not None else {"type": "object", "properties": {}}
        try:
            if shown in out.full_schemas:
                raise _Unusable("another tool in the list has the same name")
            if not isinstance(full, dict):
                raise _Unusable("its schema is not an object")
            _check_size(full)
            if builds is not None:
                out.grammar_tools.append(_remembered(shown, tool, full, fmt, builds, built))
        except _Unusable as why:
            out.left_out.append((tool.where, str(why)))
            if pair == demanded and shown not in out.full_schemas:
                raise AgentNoUsableToolsError(
                    f"The request requires the tool '{tool.name}', which cannot be offered: {why}.",
                    details={"param": tool.where},
                ) from None
            continue
        out.chat_tools.append(_function(shown, tool, full))
        out.full_schemas[shown] = full
        if tool.visible:
            visible.add(shown)
    out.visible = frozenset(visible)
    if out.left_out and not out.chat_tools:
        where, why = out.left_out[0]
        raise AgentNoUsableToolsError(
            f"None of the {len(out.left_out)} tools in the request can be offered to the loaded model. "
            f"The first, {where}: {why}.",
            details={"param": "tools", "left_out": [w for w, _ in out.left_out[:20]]},
        )
    return out
