"""An Anthropic Messages request as the neutral parts of 057 (058 FTDD §4).

Pure: what depends on the loaded model is decided in `build`. Places are written as this protocol writes them
(`messages.3.content.1`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from pydantic import BaseModel, ConfigDict, ValidationError

from miserver.api.schemas.anthropic import CountTokensRequest, ToolChoiceIn
from miserver.core.errors import FieldNotHonouredError
from miserver.services.agent_requests.build import Choice, definition, name_in_history, template_reads
from miserver.services.agent_requests.errors import AgentContentUnsupportedError, AgentNoUsableToolsError
from miserver.services.agent_requests.messages import Call, Image, Part, Pdf, Reasoning, Result, Text
from miserver.services.agent_requests.tools import AgentTools, ClientTool

#: Claude Code puts a line about itself first. It changes with every version, and sits where a change costs the
#: most: at the start of the prompt.
ATTRIBUTION = "x-anthropic-billing-header"


class _Block(BaseModel):
    model_config = ConfigDict(extra="allow")


class _Text(_Block):
    text: str


class _ToolUse(_Block):
    id: str
    name: str
    #: Text when an earlier answer's arguments were not JSON: this server returned them that way.
    input: Union[dict[str, Any], str] = {}


class _ToolResult(_Block):
    tool_use_id: str
    content: Optional[Union[str, list[dict[str, Any]]]] = None
    is_error: Optional[bool] = None


class _ToolReference(_Block):
    tool_name: str


class _Document(_Block):
    source: dict[str, Any]

    def read(self, where: str) -> Union[str, Pdf]:
        """Its text, when it was sent as text. Anything else is a file."""
        data = self.source.get("data")
        return data if self.source.get("type") == "text" and isinstance(data, str) else Pdf(where)


class _Thinking(_Block):
    thinking: str = ""


_KNOWN: dict[str, type[_Block]] = {
    "text": _Text, "tool_use": _ToolUse, "tool_result": _ToolResult, "tool_reference": _ToolReference,
    "thinking": _Thinking, "redacted_thinking": _Block, "image": _Block, "document": _Document,
}
#: Which blocks a turn of each role may hold. `tool_reference` belongs inside a tool result.
_IN_ROLE = {
    "user": {"text", "image", "document", "tool_result"},
    "assistant": {"text", "thinking", "redacted_thinking", "tool_use"},
    "system": {"text"},
}
_IN_RESULT = {"text", "image", "document", "tool_reference"}


def _read(block: Mapping[str, Any], allowed: set[str], where: str) -> tuple[str, Any]:
    kind = block.get("type")
    if not isinstance(kind, str) or kind not in allowed:
        # The vendor's own words, to the last character: Claude Code searches for them, and then leaves out a block
        # an older server does not know and asks again. Any other text would end the session.
        tags = ", ".join(f"'{k}'" for k in sorted(allowed))
        raise AgentContentUnsupportedError(
            f"{where}: Input tag '{kind[:60]}' found using 'type' does not match any of the expected tags: {tags}"
            if isinstance(kind, str) else f"{where}: a content block with no type.", details={"param": where})
    try:
        return kind, _KNOWN[kind].model_validate(block)
    except ValidationError as exc:
        first = exc.errors()[0]
        place = ".".join([where, *(str(p) for p in first["loc"])])
        raise AgentContentUnsupportedError(f"{place}: {first['msg']}.", details={"param": place}) from None


def _blocks(content: Union[str, Sequence[Mapping[str, Any]]]) -> Sequence[Mapping[str, Any]]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


# ---------------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------------


def _loaded(body: CountTokensRequest) -> set[str]:
    """Every tool a tool result refers to. Read from the whole conversation each time: nothing is remembered."""
    found = set()
    for message in body.messages:
        for block in _blocks(message.content):
            inner = block.get("content") if block.get("type") == "tool_result" else None
            for part in inner if isinstance(inner, list) else ():
                if part.get("type") == "tool_reference" and isinstance(part.get("tool_name"), str):
                    found.add(part["tool_name"])
    return found


def map_tools(body: CountTokensRequest) -> tuple[list[ClientTool], list[str]]:
    """(the client's own tools, the places of the hosted ones).

    A deferred tool is hidden until a result refers to it. From then on it may be called, and it is described in
    that result, not in the list: the list is at the start of the prompt, and a change there makes the engine read
    the whole conversation again.

    Raises:
        AgentNoUsableToolsError: every tool is a hosted one.
    """
    loaded = _loaded(body) if body.tools else set()
    own, hosted = [], []
    for i, tool in enumerate(body.tools or ()):
        where = f"tools.{i}"
        if tool.type not in (None, "custom"):
            hosted.append((where, tool))
            continue
        own.append(ClientTool(
            tool.name, tool.input_schema, tool.description, where=where,
            visible=not tool.defer_loading, callable=not tool.defer_loading or tool.name in loaded))
    if hosted and not own:
        names = ", ".join(f"'{tool.name[:64]}'" for _, tool in hosted[:5])
        raise AgentNoUsableToolsError(
            f"The tool {names} is not available on this server: it runs on its vendor's service.",
            details={"param": "tools"})
    return own, [where for where, _ in hosted]


def map_choice(choice: Optional[ToolChoiceIn]) -> Choice:
    if choice is None:
        return Choice()
    parallel = not choice.disable_parallel_tool_use
    if choice.type == "tool":
        if not choice.name:
            raise AgentNoUsableToolsError("tool_choice.name: the tool to call is not named.",
                                          details={"param": "tool_choice"})
        return Choice("required", choice.name, parallel=parallel)
    return Choice({"auto": "auto", "any": "required", "none": "none"}[choice.type], parallel=parallel)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------------------------


def _system(body: CountTokensRequest) -> list[Part]:
    parts: list[Part] = []
    for i, block in enumerate(_blocks(body.system or [])):
        _, read = _read(block, _IN_ROLE["system"], f"system.{i}")
        text = read.text
        if i == 0 and text.startswith(ATTRIBUTION):
            # In one string with the rest, only its own line is the client's note about itself.
            text = text.partition("\n")[2] if isinstance(body.system, str) else ""
        if text:
            parts.append(Text("system", text))
    return parts


def map_parts(body: CountTokensRequest, tools: AgentTools) -> tuple[list[Part], list[str]]:
    """(the conversation, the places of content the model is not given).

    Raises:
        AgentContentUnsupportedError: a block miServer does not know, or one where its role cannot have it.
    """
    dropped: list[str] = []

    def reference(name: str) -> str:
        return definition(tools, name) or f"Tool {name} is not available."

    def result(read: _ToolResult, where: str) -> Result:
        content: list[Union[str, Image, Pdf]] = []
        for j, block in enumerate(_blocks(read.content or [])):
            place = f"{where}.content.{j}"
            kind, inner = _read(block, _IN_RESULT, place)
            content.append(inner.text if kind == "text" else
                           Image(place) if kind == "image" else
                           inner.read(place) if kind == "document" else reference(inner.tool_name))
        return Result(read.tool_use_id, content, bool(read.is_error))

    parts, said = _system(body), False
    for i, message in enumerate(body.messages):
        blocks = _blocks(message.content)
        results: list[Part] = []
        rest: list[Part] = []
        for j, block in enumerate(blocks):
            where = f"messages.{i}.content.{j}"
            kind, read = _read(block, _IN_ROLE[message.role], where)
            if kind == "text":
                if read.text or len(blocks) == 1:  # an empty one beside others is form, not content
                    rest.append(Text(message.role, read.text))
            elif kind == "image":
                rest.append(Image(where))
            elif kind == "document":
                found = read.read(where)
                rest.append(Text(message.role, found) if isinstance(found, str) else found)
            elif kind == "tool_result":
                results.append(result(read, where))
            elif kind == "tool_use":
                rest.append(Call(read.id, name_in_history(tools, read.name), read.input))
            elif kind == "thinking":
                if read.thinking:  # empty when the client asked not to be shown it
                    rest.append(Reasoning(read.thinking))
            else:
                dropped.append(where)  # redacted_thinking: only its maker can read it
        said = said or bool(results or rest)
        parts += results + rest  # templates want a result directly after its call
    if not said:
        raise AgentContentUnsupportedError("messages: the conversation has no content.", details={"param": "messages"})
    return parts, dropped


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------


@dataclass
class Settings:
    """Chat's own fields, and the places of what this model cannot use."""

    fields: dict[str, Any] = field(default_factory=dict)
    unused: list[str] = field(default_factory=list)


def map_settings(body: CountTokensRequest, template: str) -> Settings:
    """Raises:
        FieldNotHonouredError: `output_config` asks for something other than an effort, such as a JSON format.
    """
    out = Settings()
    kwargs: dict[str, Any] = {}
    # A template that does not name a variable ignores it without a word, so that is asked first.
    reads: Callable[[str], bool] = lambda name: template_reads(template, name)  # noqa: E731
    thinking = body.thinking
    if thinking is not None and thinking.type != "adaptive":  # adaptive: the template's own default
        if reads("enable_thinking"):
            kwargs["enable_thinking"] = thinking.type == "enabled"
        else:
            out.unused.append("thinking")
        if thinking.type == "enabled":
            out.fields["max_reasoning_tokens"] = thinking.budget_tokens
    for key, value in (body.output_config or {}).items():
        if value is None:
            continue
        if key != "effort":
            raise FieldNotHonouredError(
                # The vendor's words: Claude Code looks for them, and asks again without the field.
                f"output_config.{key[:60]}: Extra inputs are not permitted",
                details={"param": f"output_config.{key[:60]}"})
        if isinstance(value, str) and reads("reasoning_effort"):
            kwargs["reasoning_effort"] = value
        else:
            out.unused.append("output_config.effort")
    out.fields["chat_template_kwargs"] = kwargs or None
    out.fields["stop"] = body.stop_sequences or None
    return out
