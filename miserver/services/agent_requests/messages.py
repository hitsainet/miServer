"""An agent's conversation as chat messages (057 FTDD §3.2, FR-057.2 to FR-057.6).

Each endpoint turns its own wire form into a flat list of neutral parts, in conversation order;
`to_chat_messages` applies the rules both share. Pure, and STABLE: nothing may add a time, an id or a count.
A change near the start of the prompt makes the engine read the whole conversation again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Union

from miserver.api.schemas.openai import ChatMessage
from miserver.services.agent_requests.errors import AgentContentUnsupportedError

#: What the model reads in place of an image inside a tool result (D12).
IMAGE_NOTE = "image omitted: this model cannot read images"
#: The same for a PDF (D14).
PDF_NOTE = "PDF omitted: this model cannot read PDF files"
ERROR_PREFIX = "Error: "
BLANK_LINE = "\n\n"


@dataclass(frozen=True)
class Text:
    role: Literal["system", "developer", "user", "assistant"]
    text: str


@dataclass(frozen=True)
class Image:
    """An image, and where the request holds it (`messages[3].content[1]`)."""

    where: str


@dataclass(frozen=True)
class Pdf:
    """A PDF file, and where the request holds it."""

    where: str


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    #: The object, or the JSON text a client replays.
    arguments: Union[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Result:
    id: str
    #: The text, or its blocks in order.
    content: Union[str, Sequence[Union[str, Image, Pdf]]]
    is_error: bool = False


@dataclass(frozen=True)
class Reasoning:
    text: str


Part = Union[Text, Image, Pdf, Call, Result, Reasoning]


class AgentChatMessage(ChatMessage):
    """A message whose earlier reasoning is given to the template.

    The mark is on the MESSAGE because a request is rendered in more than one place: for the model, and again
    to find a probe's last-user tokens. Renders that disagree would leave that probe without a position.
    """

    template_reasoning: ClassVar[bool] = True


@dataclass
class Mapped:
    messages: list[ChatMessage]
    #: Places in the request whose content was replaced, for the unused-fields report.
    replaced: list[str] = field(default_factory=list)


@dataclass
class _Turn:
    """One assistant turn while its parts arrive."""

    texts: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def message(self) -> ChatMessage:
        text = BLANK_LINE.join(self.texts)
        return AgentChatMessage(
            role="assistant",
            # None only beside calls, as chat sends it: a template prints a bare None as the word.
            content=text or (None if self.calls else ""),
            reasoning_content=BLANK_LINE.join(self.reasoning) or None,
            tool_calls=self.calls or None,
        )


def _arguments_text(arguments: Union[str, Mapping[str, Any]]) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def _result_text(result: Result, replaced: list[str]) -> str:
    blocks = [result.content] if isinstance(result.content, str) else result.content
    texts = []
    for block in blocks:
        if isinstance(block, (Image, Pdf)):
            replaced.append(block.where)
            texts.append(IMAGE_NOTE if isinstance(block, Image) else PDF_NOTE)
        else:
            texts.append(block)
    return (ERROR_PREFIX if result.is_error else "") + BLANK_LINE.join(texts)


def to_chat_messages(parts: Sequence[Part]) -> Mapped:
    """The chat messages for `parts`.

    Raises:
        AgentContentUnsupportedError: an image or a PDF outside a tool result.
    """
    out = Mapped(messages=[])
    system: list[str] = []
    user: list[str] = []
    turn: _Turn | None = None
    started = False  # anything but a leading system or developer text has been seen

    def close() -> None:
        nonlocal turn
        if user:
            out.messages.append(AgentChatMessage(role="user", content=BLANK_LINE.join(user)))
            user.clear()
        if turn is not None:
            out.messages.append(turn.message())
            turn = None

    for part in parts:
        if isinstance(part, Pdf):
            raise AgentContentUnsupportedError(
                f"{part.where} is a PDF, and the loaded model cannot read PDF files. Send its text instead.",
                details={"param": part.where},
            )
        if isinstance(part, Image):
            raise AgentContentUnsupportedError(
                f"{part.where} is an image, and the loaded model cannot read images. Send text instead.",
                details={"param": part.where},
            )
        if isinstance(part, Text) and part.role in ("system", "developer") and not started:
            system.append(part.text)
            continue
        started = True
        if isinstance(part, Result):
            close()
            out.messages.append(AgentChatMessage(
                role="tool", tool_call_id=part.id, content=_result_text(part, out.replaced)))
        elif isinstance(part, Text) and part.role != "assistant":
            if turn is not None:
                close()
            user.append(part.text)
        else:
            if turn is None:
                close()
                turn = _Turn()
            if isinstance(part, Text):
                turn.texts.append(part.text)
            elif isinstance(part, Reasoning):
                turn.reasoning.append(part.text)
            else:
                turn.calls.append({"id": part.id, "type": "function", "function": {
                    "name": part.name, "arguments": _arguments_text(part.arguments)}})
    close()
    if system:
        out.messages.insert(0, AgentChatMessage(role="system", content=BLANK_LINE.join(system)))
    return out
