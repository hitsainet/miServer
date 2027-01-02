"""057's events in the Anthropic Messages form (058 FTDD §5).

One writer. The answer that is not streamed is the same events, put together by `collect`.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, Optional

from miserver.services.agent_requests.prepare import PreparedAgentRequest
from miserver.services.agent_requests.stream import (
    AgentEvent,
    Failed,
    Finished,
    KeepAlive,
    ReasoningDelta,
    Report,
    Started,
    TextDelta,
    ToolCall,
)
from miserver.services.agent_requests.write import AnswerWriter, Wire, sse

__all__ = ["AnthropicWriter", "collect", "error_type", "sse", "wire_status"]

_STOP = {"tool_calls": "tool_use", "length": "max_tokens"}


def error_type(status: int) -> str:
    """This protocol's name for a status."""
    return {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 413: "request_too_large",
            429: "rate_limit_error", 529: "overloaded_error"}.get(
                status, "invalid_request_error" if status < 500 else "api_error")


def wire_status(status: int, retry_after: Optional[int]) -> int:
    """This protocol answers 529 where waiting helps, and its clients wait then. 503 stays for where it does not."""
    return 529 if status == 503 and retry_after else status


class AnthropicWriter(AnswerWriter):
    """One message."""

    def __init__(self, prepared: PreparedAgentRequest, *, omit_thinking: bool) -> None:
        super().__init__(prepared)
        self._omit = omit_thinking
        self._index = -1
        self._answered = False  # a text or a call was sent

    def _events(self, event: AgentEvent) -> list[Wire]:
        if isinstance(event, Started):
            return [{"type": "message_start", "message": {
                "id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message", "role": "assistant", "model": self._model,
                "content": [], "stop_reason": None, "stop_sequence": None, "usage": self._usage(0)}}]
        if isinstance(event, KeepAlive):
            return [{"type": "ping"}]
        if isinstance(event, ReasoningDelta):
            out = self._begin("thinking", {"type": "thinking", "thinking": "", "signature": ""})
            return out if self._omit else [*out, self._delta("thinking_delta", "thinking", event.text)]
        if isinstance(event, TextDelta):
            return self._text(event.text)
        if isinstance(event, ToolCall):
            self._held = ""
            out = self._begin("tool_use", {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:24]}",
                                           "name": event.name, "input": {}})
            return [*out, self._delta("input_json_delta", "partial_json", event.arguments), *self._end()]
        if isinstance(event, Finished):
            # Blank text with nothing after it is not sent. A message must have something in it, though.
            out = [] if self._answered else self._begin("text", {"type": "text", "text": ""})
            return [*out, *self._end(), {"type": "message_delta", "delta": self._stopped(event.reason),
                                         "usage": self._usage(int(event.usage.get("completion_tokens") or 0))}]
        if isinstance(event, Report):
            return [{"type": "message_stop", **({"miserver": event.fields} if event.fields else {})}]
        self.failure = event
        status = wire_status(event.status, event.retry_after)
        return [{"type": "error", "error": {"type": error_type(status), "message": event.message}}]

    def _usage(self, output: int) -> Wire:
        # The cache fields are 0: what the engine still had is known only at the end, and a client works out how
        # full its window is from the total.
        return {"input_tokens": self._prompt_tokens, "output_tokens": output,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}

    def _stopped(self, reason: str) -> Wire:
        found = self._context.stop_sequence if self._context is not None and reason == "stop" else None
        return {"stop_reason": "stop_sequence" if found is not None else _STOP.get(reason, "end_turn"),
                "stop_sequence": found}

    def _text(self, text: str) -> list[Wire]:
        text = self._to_send(text)
        if not text:
            return []
        return [*self._begin("text", {"type": "text", "text": ""}), self._delta("text_delta", "text", text)]

    def _begin(self, kind: str, block: Wire) -> list[Wire]:
        """Open a block, unless one of this kind is open. A call is always its own block."""
        if self._open == kind and kind != "tool_use":
            return []
        out = self._end()
        self._index += 1
        self._open = kind
        self._answered = self._answered or kind != "thinking"
        return [*out, {"type": "content_block_start", "index": self._index, "content_block": block}]

    def _end(self) -> list[Wire]:
        if self._open is None:
            return []
        # A signature proves to the vendor that it wrote the block. miServer has none to give, and says so.
        out = [self._delta("signature_delta", "signature", "")] if self._open == "thinking" else []
        self._open = None
        return [*out, {"type": "content_block_stop", "index": self._index}]

    def _delta(self, kind: str, key: str, value: str) -> Wire:
        return {"type": "content_block_delta", "index": self._index, "delta": {"type": kind, key: value}}


def _arguments(text: str) -> Any:
    try:
        return json.loads(text) if text.strip() else {}
    except ValueError:
        return text  # as the model wrote it; the mismatch is already counted


async def collect(events: AsyncIterator[Wire]) -> Wire:
    """The whole message, from the events a stream would send. Meaningless when the writer's `failure` is set."""
    message: Wire = {}
    texts: list[str] = []
    async for event in events:
        kind = event["type"]
        if kind == "message_start":
            message = event["message"]
        elif kind == "content_block_start":
            message["content"].append(dict(event["content_block"]))
            texts = []
        elif kind == "content_block_delta":
            texts += [v for k, v in event["delta"].items() if k not in ("type", "signature")]
        elif kind == "content_block_stop":
            block = message["content"][-1]
            whole = "".join(texts)
            if block["type"] == "tool_use":
                block["input"] = _arguments(whole)
            else:
                block[block["type"]] = whole
        elif kind == "message_delta":
            message |= {**event["delta"], "usage": event["usage"]}
        elif kind == "message_stop" and "miserver" in event:
            message["miserver"] = event["miserver"]
    return message
