"""What the two writers share: reading the events, and blank text (058 FTDD §5, 059 FTDD §5)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any, Optional

from miserver.services.agent_requests.context import agent_context
from miserver.services.agent_requests.prepare import PreparedAgentRequest
from miserver.services.agent_requests.stream import AgentEvent, Failed

Wire = dict[str, Any]


class AnswerWriter:
    """One answer. `failure` is set when it did not succeed."""

    def __init__(self, prepared: PreparedAgentRequest) -> None:
        self._context = agent_context(prepared.request)
        self._model = prepared.request.model
        self._prompt_tokens = prepared.prompt_tokens
        self._open: Optional[str] = None  # the kind of block or item being written
        self._held = ""  # blank text, sent only if other text follows
        self.failure: Optional[Failed] = None

    async def write(self, events: AsyncIterator[AgentEvent]) -> AsyncIterator[Wire]:
        async with aclosing(events) as source:  # type: ignore[type-var]
            async for event in source:
                for wire in self._events(event):
                    yield wire

    def _events(self, event: AgentEvent) -> list[Wire]:
        raise NotImplementedError

    def _to_send(self, text: str) -> str:
        """The text to send now, or "" while it is only blank and no text is open."""
        self._held += text
        if self._open != "text" and not self._held.strip():
            return ""
        # The blank lines a template puts between the reasoning and the answer are not part of the answer.
        text, self._held = self._held if self._open == "text" else self._held.lstrip("\n"), ""
        return text


def sse(event: Wire) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
