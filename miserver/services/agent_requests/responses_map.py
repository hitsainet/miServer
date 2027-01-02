"""An OpenAI Responses request as the neutral parts of 057 (059 FTDD §4).

Pure: what depends on the loaded model is decided in `build`. Places are written as this protocol writes them
(`input[3].content[1]`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError

from miserver.api.schemas.agent_request import whole_characters
from miserver.api.schemas.responses import ResponsesRequest
from miserver.core.errors import FieldNotHonouredError
from miserver.services.agent_requests.anthropic_map import Settings
from miserver.services.agent_requests.build import Choice, name_in_history, template_reads
from miserver.services.agent_requests.errors import AgentContentUnsupportedError, AgentNoUsableToolsError
from miserver.services.agent_requests.messages import Call, Image, Part, Pdf, Reasoning, Result, Text
from miserver.services.agent_requests.tools import AgentTools, ClientTool

#: The client's own names are cut to this in a message or a report.
_SHOWN = 60


class _Block(BaseModel):
    model_config = ConfigDict(extra="allow")


class _Text(_Block):
    text: str


def _as_blocks(content: Any) -> Any:
    return [{"type": "input_text", "text": content}] if isinstance(content, str) else content


#: A text alone is the short form of one block.
_Content = Annotated[list[dict[str, Any]], BeforeValidator(_as_blocks)]


class _Message(_Block):
    role: Literal["user", "assistant", "system", "developer"]
    content: _Content


class _FunctionCall(_Block):
    call_id: str
    name: str
    namespace: Optional[str] = None
    arguments: str


class _FunctionCallOutput(_Block):
    call_id: str
    output: _Content


class _Reasoning(_Block):
    content: Optional[list[_Text]] = None
    summary: Optional[list[_Text]] = None

    def read(self) -> list[Part]:
        """The reasoning, or else its summary. Empty when only its maker can read it."""
        whole, short = ([Reasoning(t.text) for t in texts or () if t.text] for texts in (self.content, self.summary))
        return [*(whole or short)]


_ITEMS: dict[str, type[_Block]] = {
    "message": _Message, "function_call": _FunctionCall, "function_call_output": _FunctionCallOutput,
    "reasoning": _Reasoning,
}
class _File(_Block):
    filename: Optional[str] = None
    file_data: Optional[str] = None
    file_url: Optional[str] = None

    def is_pdf(self) -> bool:
        # As a data address, or the bare base64 of "%PDF-".
        return (self.file_data or "").startswith(("data:application/pdf", "JVBERi0")) or any(
            (name or "").lower().endswith(".pdf") for name in (self.filename, self.file_url))


_CONTENT: dict[str, type[_Block]] = {
    "input_text": _Text, "output_text": _Text, "input_image": _Block, "input_file": _File,
}


def _read(block: Any, known: Mapping[str, type[_Block]], where: str) -> tuple[str, Any]:
    if not isinstance(block, dict):
        raise AgentContentUnsupportedError(f"{where}: it is not an object.", details={"param": where})
    kind = block.get("type")
    if kind is None and known is _ITEMS and "role" in block and "content" in block:
        kind = "message"  # the API's short form
    if not isinstance(kind, str) or kind not in known:
        found = f"the type '{kind[:_SHOWN]}' is not supported" if isinstance(kind, str) else "it has no type"
        raise AgentContentUnsupportedError(
            f"{where}: {found}. Supported here: {', '.join(known)}.", details={"param": where})
    try:
        return kind, known[kind].model_validate(block)
    except ValidationError as exc:
        first = exc.errors()[0]
        place = where + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in first["loc"])
        raise AgentContentUnsupportedError(f"{place}: {first['msg']}.", details={"param": place}) from None


# ---------------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------------


def map_tools(body: ResponsesRequest) -> tuple[list[ClientTool], list[str]]:
    """(the client's own tools, the places of those left out).

    A namespace's own description, which for an MCP server is how to use it, goes once: with its first function.

    Raises:
        AgentNoUsableToolsError: none of the tools is a function.
    """
    own: list[ClientTool] = []
    left_out = []
    for i, tool in enumerate(body.tools or ()):
        where = f"tools[{i}]"
        inside = [(f"{where}.tools[{j}]", t) for j, t in enumerate(tool.tools or ())] if tool.type == "namespace" else []
        about = tool.description if inside else None
        for place, each in inside or [(where, tool)]:
            if each.type == "function" and each.name is not None:
                described = "\n\n".join(filter(None, (f"About {tool.name}: {about}" if about else None, each.description)))
                about = None
                own.append(ClientTool(each.name, each.parameters, described or None,
                                      namespace=tool.name if inside else None, where=place))
            else:
                left_out.append((place, each))
    if left_out and not own:
        names = ", ".join(f"'{(t.name or t.type)[:_SHOWN]}'" for _, t in left_out[:5])
        raise AgentNoUsableToolsError(
            f"None of the tools in the request can be offered: this server offers function tools only, not {names}.",
            details={"param": "tools"})
    return own, [where for where, _ in left_out]


def map_choice(body: ResponsesRequest) -> Choice:
    """Raises:
        AgentNoUsableToolsError: the choice is something other than one named function.
    """
    choice, parallel = body.tool_choice, body.parallel_tool_calls is not False
    if choice is None or isinstance(choice, str):
        return Choice(choice or "auto", parallel=parallel)
    if choice.type != "function":
        raise AgentNoUsableToolsError(
            f"tool_choice: the type '{choice.type[:_SHOWN]}' is not supported. Name a function, or send auto, none or "
            "required.", details={"param": "tool_choice"})
    if not choice.name:
        raise AgentNoUsableToolsError("tool_choice.name: the tool to call is not named.",
                                      details={"param": "tool_choice"})
    return Choice("required", choice.name, choice.namespace or None, parallel)


# ---------------------------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------------------------


def _arguments(text: str, where: str) -> Union[str, dict[str, Any]]:
    """The object, or the text as it is when an earlier answer's arguments were not one.

    Cleaned again once it is read: JSON can write half of a character as plain letters (`\\ud83d`).
    """
    try:
        value = whole_characters(json.loads(text))
    except ValueError:
        return text
    except RecursionError:
        raise AgentContentUnsupportedError(f"{where}.arguments: nested too deeply.",
                                           details={"param": f"{where}.arguments"}) from None
    return value if isinstance(value, dict) else text


def map_parts(body: ResponsesRequest, tools: AgentTools) -> tuple[list[Part], list[str]]:
    """(the conversation, the places of content the model is not given).

    Raises:
        AgentContentUnsupportedError: an item or a part miServer does not know, or a conversation with no content.
    """
    parts: list[Part] = [Text("system", body.instructions)] if body.instructions else []
    dropped: list[str] = []
    before = len(parts)

    def content(blocks: list[dict[str, Any]], where: str) -> list[Union[str, Image, Pdf]]:
        out: list[Union[str, Image, Pdf]] = []
        for j, block in enumerate(blocks):
            place = f"{where}[{j}]"
            kind, read = _read(block, _CONTENT, place)
            if kind == "input_image":
                out.append(Image(place))
            elif kind == "input_file":
                if not read.is_pdf():
                    raise AgentContentUnsupportedError(
                        f"{place}: files other than PDF are not supported. Send the text instead.", details={"param": place})
                out.append(Pdf(place))
            elif read.text or len(blocks) == 1:  # an empty one beside others is form, not content
                out.append(read.text)
        return out

    items = [{"role": "user", "content": body.input}] if isinstance(body.input, str) else body.input or []
    for i, item in enumerate(items):
        where = f"input[{i}]"
        if isinstance(item, dict) and item.get("type") == "item_reference":
            raise AgentContentUnsupportedError(
                f"{where}: an item_reference names a stored item, and this server keeps no conversations. Send the full "
                "input.", details={"param": where})
        kind, read = _read(item, _ITEMS, where)
        if kind == "message":
            parts += [Text(read.role, c) if isinstance(c, str) else c for c in content(read.content, f"{where}.content")]
        elif kind == "function_call":
            name = name_in_history(tools, read.name, read.namespace or None)
            parts.append(Call(read.call_id, name, _arguments(read.arguments, where)))
        elif kind == "function_call_output":
            parts.append(Result(read.call_id, content(read.output, f"{where}.output")))
        elif found := read.read():
            parts += found
        else:
            dropped.append(where)
    if len(parts) == before:
        raise AgentContentUnsupportedError("input: the conversation has no content.", details={"param": "input"})
    return parts, dropped


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------


def map_settings(body: ResponsesRequest, template: str) -> Settings:
    """Raises:
        FieldNotHonouredError: `text.format` asks for something other than plain text.
    """
    out = Settings()
    kwargs: dict[str, Any] = {}
    for key, value in (body.reasoning or {}).items():
        if value is None:
            continue
        # A template that does not name a variable ignores it without a word, so that is asked first.
        if key == "effort" and isinstance(value, str) and template_reads(template, "reasoning_effort"):
            kwargs["reasoning_effort"] = value
        else:
            out.unused.append(f"reasoning.{key[:_SHOWN]}")
    for key, value in (body.text or {}).items():
        if value is None:
            continue
        if key != "format":
            out.unused.append(f"text.{key[:_SHOWN]}")
        elif not isinstance(value, dict) or value.get("type") != "text":
            # Streamed or not: the internal request always streams, and chat refuses a JSON answer there.
            raise FieldNotHonouredError("text.format: this endpoint answers in plain text only, not in a JSON format.",
                                        details={"param": "text.format"})
    out.fields["chat_template_kwargs"] = kwargs or None
    return out
