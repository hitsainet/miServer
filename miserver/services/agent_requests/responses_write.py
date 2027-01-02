"""057's events in the OpenAI Responses form (059 FTDD §5).

One writer. The answer that is not streamed is the `response` of the last event, which `collect` returns.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Optional

from miserver.api.schemas.openai import ToolChoiceFunction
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

__all__ = ["ResponsesWriter", "collect", "sse"]

_PART = {"text": "output_text", "reasoning": "reasoning_text"}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _error(failed: Failed) -> Wire:
    """Where waiting helps: the one code that makes Codex wait, and it reads the delay from the message. On
    `server_is_overloaded` it gives up at once. Anything else keeps the server's own code."""
    if failed.status == 503 and failed.retry_after:
        return {"code": "rate_limit_exceeded", "message": f"{failed.message} Please try again in {failed.retry_after}s."}
    return {"code": failed.code, "message": failed.message}


class ResponsesWriter(AnswerWriter):
    """One response."""

    def __init__(self, prepared: PreparedAgentRequest) -> None:
        super().__init__(prepared)
        request = prepared.request
        self._same: Wire = {  # in every event that carries the response
            "id": _new_id("resp"), "object": "response", "created_at": int(time.time()), "model": self._model,
            "max_output_tokens": prepared.limit, "temperature": request.temperature, "top_p": request.top_p,
            "tool_choice": self._choice(request.tool_choice, bool(request.tools)),
            "parallel_tool_calls": request.parallel_tool_calls is not False, "store": False}
        self._sequence = -1
        self._output: list[Wire] = []  # the finished items
        self._item: Wire = {}  # the open one
        self._texts: list[str] = []
        self._finished = Finished("stop")

    def _events(self, event: AgentEvent) -> list[Wire]:
        if isinstance(event, Started):
            return [self._whole("created", "in_progress"), self._whole("in_progress", "in_progress")]
        if isinstance(event, KeepAlive):
            return [self._whole("in_progress", "in_progress")]
        if isinstance(event, ReasoningDelta):
            return self._write_text("reasoning", event.text)
        if isinstance(event, TextDelta):
            text = self._to_send(event.text)
            return self._write_text("text", text) if text else []
        if isinstance(event, ToolCall):
            return self._call(event)
        if isinstance(event, Finished):
            self._finished = event
            return self._end("incomplete" if event.reason == "length" else "completed")
        if isinstance(event, Report):
            cut = self._finished.reason == "length"
            status = "incomplete" if cut else "completed"
            return [self._whole(
                status, status, output=self._output, usage=self._usage(),
                incomplete_details={"reason": "max_output_tokens"} if cut else None,
                **({"miserver": event.fields} if event.fields else {}))]
        self.failure = event
        return [self._whole("failed", "failed", output=self._output,
                            error=_error(event))]

    def _choice(self, choice: Any, tools: bool) -> Any:
        if not isinstance(choice, ToolChoiceFunction):
            return choice or ("auto" if tools else "none")
        return {"type": "function", **self._client_name(choice.function.name)}

    def _client_name(self, shown: str) -> Wire:
        namespace, name = (self._context.names if self._context else {}).get(shown, (None, shown))
        return _named(name, namespace)

    def _event(self, kind: str, **fields: Any) -> Wire:
        self._sequence += 1
        return {"type": f"response.{kind}", "sequence_number": self._sequence, **fields}

    def _whole(self, kind: str, status: str, **fields: Any) -> Wire:
        return self._event(kind, response={
            **self._same, "status": status, "output": [], "usage": None, "error": None, "incomplete_details": None,
            **fields})

    def _usage(self) -> Wire:
        """A client reads a missing count as unknown, and 0 as measured. So what is not known is left out."""
        used = self._finished.usage
        output = int(used.get("completion_tokens") or 0)
        usage: Wire = {"input_tokens": self._prompt_tokens, "output_tokens": output,
                       "total_tokens": self._prompt_tokens + output}
        read = self._context.prompt_tokens_read if self._context else None
        if read is not None:
            # An answer in phases may read its prompt more than once, and has then reused nothing.
            usage["input_tokens_details"] = {"cached_tokens": max(0, self._prompt_tokens - read)}
        reasoning = (used.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning is not None:
            usage["output_tokens_details"] = {"reasoning_tokens": reasoning}
        return usage

    def _write_text(self, kind: str, text: str) -> list[Wire]:
        out = [] if self._open == kind else self._begin(kind)
        self._texts.append(text)
        return [*out, self._part_event(f"{_PART[kind]}.delta", delta=text, **self._logprobs())]

    def _call(self, call: ToolCall) -> list[Wire]:
        self._held = ""
        out = self._end()
        arguments = call.arguments if call.arguments.strip() else "{}"
        item = {"type": "function_call", "id": _new_id("fc"), "call_id": _new_id("call"),
                **_named(call.name, call.namespace), "arguments": ""}
        out.append(self._add("function_call", item))
        at = {"item_id": item["id"], "output_index": len(self._output)}
        out += [self._event("function_call_arguments.delta", **at, delta=arguments),
                self._event("function_call_arguments.done", **at, name=call.name, arguments=arguments)]
        item["arguments"] = arguments
        return [*out, self._done("completed")]

    def _begin(self, kind: str) -> list[Wire]:
        """Open a message or a reasoning item, and its one part."""
        out = self._end()
        # `encrypted_content` holds a vendor's hidden reasoning. miServer hides none: null, even when asked for.
        item: Wire = ({"type": "message", "id": _new_id("msg"), "role": "assistant", "content": []} if kind == "text" else
                {"type": "reasoning", "id": _new_id("rs"), "summary": [], "content": [], "encrypted_content": None})
        self._texts = []
        return [*out, self._add(kind, item), self._part_event("content_part.added", part=self._part(""))]

    def _end(self, status: str = "completed") -> list[Wire]:
        """Close the open message or reasoning item."""
        if self._open is None:
            return []
        part = self._part("".join(self._texts))
        self._item["content"] = [part]
        return [self._part_event(f"{part['type']}.done", text=part["text"], **self._logprobs()),
                self._part_event("content_part.done", part=part), self._done(status)]

    def _add(self, kind: str, item: Wire) -> Wire:
        self._open, self._item = kind, item
        return self._event("output_item.added", output_index=len(self._output), item={**item, "status": "in_progress"})

    def _done(self, status: str) -> Wire:
        item = {**self._item, "status": status}
        self._open = None
        self._output.append(item)
        return self._event("output_item.done", output_index=len(self._output) - 1, item=item)

    def _part(self, text: str) -> Wire:
        return {"type": _PART[self._open or "text"], "text": text,
                **({"annotations": [], "logprobs": []} if self._open == "text" else {})}

    def _logprobs(self) -> Wire:
        return {"logprobs": []} if self._open == "text" else {}

    def _part_event(self, kind: str, **fields: Any) -> Wire:
        return self._event(kind, item_id=self._item["id"], output_index=len(self._output), content_index=0, **fields)


def _named(name: str, namespace: Optional[str]) -> Wire:
    return {"name": name, **({"namespace": namespace} if namespace else {})}


async def collect(events: AsyncIterator[Wire]) -> Wire:
    """The whole response: the ending carries it. Read to the end, so that the writer's `failure` is set."""
    response: Wire = {}
    async for event in events:
        response = event.get("response", response)
    return response
