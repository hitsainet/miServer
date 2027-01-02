"""An agent's answer as events (057 FR-057.18 to FR-057.21).

Chat's own stream runs inside one task, and each of its chunks becomes events. The endpoints write the events
in their client's form, for a stream and for a single answer alike.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import traceback
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import anyio

from miserver.core.errors import MiServerError
from miserver.core.logging import get_logger
from miserver.services.agent_requests.calls import check_calls
from miserver.services.agent_requests.context import AgentContext, agent_context
from miserver.services.agent_requests.prepare import PreparedAgentRequest
from miserver.services.agent_requests.stats import STATS

logger = get_logger(__name__)

#: Silence after which an event is sent (PD-057-2). Codex's idle timer counts events, not comments.
KEEPALIVE_S = 15.0
_QUEUED_EVENTS = 64


@dataclass(frozen=True)
class Started:
    """The request is accepted. Sent before it waits for the model."""


@dataclass(frozen=True)
class KeepAlive:
    """Nothing has happened for a while."""


@dataclass(frozen=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCall:
    """One whole call, under the client's own name for the tool."""

    id: str
    name: str
    namespace: Optional[str]
    #: JSON text, as the model wrote it.
    arguments: str


@dataclass(frozen=True)
class Finished:
    """The model stopped. An ending event still follows."""

    reason: str
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    """The ending of an answer that succeeded: what chat states in its headers."""

    fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Failed:
    """The ending of an answer that did not."""

    code: str
    message: str
    status: int = 500
    retry_after: Optional[int] = None


AgentEvent = Union[Started, KeepAlive, ReasoningDelta, TextDelta, ToolCall, Finished, Report, Failed]

_ENDED_EARLY = Failed("stream_ended_early", "The model's answer ended before it was complete.")
_INTERNAL = Failed("internal_error", "An internal server error occurred. See the server log for details.")


def _log_failure(event: str, exc: Exception) -> None:
    """What failed and where. Not its message, which may quote the prompt or an argument."""
    logger.error(event, error=type(exc).__name__, where=traceback.format_tb(exc.__traceback__)[-4:])


def _failure(error: dict[str, Any]) -> Failed:
    from miserver.api.routes.openai.errors import ERROR_STATUS_MAP

    code = str(error.get("code") or "internal_error")
    default = 400 if error.get("type") == "invalid_request_error" else 500
    return Failed(code, str(error.get("message") or ""), ERROR_STATUS_MAP.get(code.upper(), (default, ""))[0],
                  error.get("retry_after"))


class _Reader:
    """Chat's chunks, one at a time, as events. `failure` and `finished` say how the answer ended."""

    def __init__(self, names: dict[str, tuple[Optional[str], str]]) -> None:
        self._names = names
        self._calls: dict[int, dict[str, str]] = {}
        #: Every call delivered: the name the model was shown, the client's own name, the arguments.
        self.calls: list[tuple[str, str, str]] = []
        self.finished = False
        self.failure: Optional[Failed] = None

    def read(self, line: str) -> list[AgentEvent]:
        body = line.strip().removeprefix("data:").strip()
        if not body or body == "[DONE]" or self.failure is not None:
            return []
        chunk = json.loads(body)
        if chunk.get("error"):
            self.failure = _failure(chunk["error"])
            return []
        if not chunk.get("choices"):
            return []  # probe results and steering: `Report` states them
        choice = chunk["choices"][0]
        delta = choice.get("delta") or {}
        events: list[AgentEvent] = []
        if delta.get("reasoning_content"):
            events.append(ReasoningDelta(delta["reasoning_content"]))
        if delta.get("content"):
            events.append(TextDelta(delta["content"]))
        for part in delta.get("tool_calls") or []:
            call = self._calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
            function = part.get("function") or {}
            call["id"] = part.get("id") or call["id"]
            call["name"] = function.get("name") or call["name"]
            call["arguments"] += function.get("arguments") or ""
        if choice.get("finish_reason"):
            self.finished = True
            events += [self._call(call) for _, call in sorted(self._calls.items())]
            events.append(Finished(choice["finish_reason"], chunk.get("usage") or {}))
        return events

    def _call(self, call: dict[str, str]) -> ToolCall:
        namespace, name = self._names.get(call["name"], (None, call["name"]))
        self.calls.append((call["name"], f"{namespace}.{name}" if namespace else name, call["arguments"]))
        return ToolCall(call["id"], name, namespace, call["arguments"])


async def _pump(
    prepared: PreparedAgentRequest, inference: Any, queue: asyncio.Queue[AgentEvent], client: Any,
    pre: Any, ignored_header: Optional[str],
) -> None:
    """Create, iterate and close the generator, all in this task, and put its events in `queue`.

    The slot's owner and the request's context variables are bound to the task that set them. So the report is
    built here too: another task would read its own, empty values.
    """
    from miserver.services.inference.memory import _stream_error_event

    context = agent_context(prepared.request)
    assert context is not None
    reader = _Reader(context.names)
    STATS.request(context.endpoint)
    generator = inference.stream_chat_completion(prepared.request, client=client)
    try:
        try:
            async for line in generator:
                for event in reader.read(line):
                    await queue.put(event)
        finally:
            await generator.aclose()  # the slot is free only after the engine has stopped
        ending: AgentEvent = reader.failure or (
            Report(_report(prepared, inference, pre, ignored_header)) if reader.finished else _ENDED_EARLY)
    except MiServerError as exc:
        reader.read(_stream_error_event(exc))
        ending = reader.failure or _INTERNAL
    except Exception as exc:  # noqa: BLE001 - the 200 is sent: every failure must still end the stream
        _log_failure("agent_stream_failed", exc)
        ending = reader.failure or _INTERNAL
    try:
        await _count(context, reader, ending)
    except Exception as exc:  # noqa: BLE001 - counting must not cost the client its ending
        _log_failure("agent_count_failed", exc)
    await queue.put(ending)


async def _count(context: AgentContext, reader: _Reader, ending: AgentEvent) -> None:
    """The counters, and the check of every call. The client has the calls by now, and the slot is free."""
    if isinstance(ending, Failed):
        STATS.error(context.endpoint, ending.code)
    else:
        STATS.prompt(context.prompt_tokens, context.prompt_tokens_read)
    # In a thread: a check may take half a second, and other answers are running.
    await asyncio.to_thread(
        check_calls, [(tool, context.full_schemas.get(shown), text) for shown, tool, text in reader.calls])


def _report(prepared: PreparedAgentRequest, inference: Any, pre: Any, ignored_header: Optional[str]) -> dict[str, str]:
    from miserver.api.provenance import report_fields

    try:
        return report_fields(prepared.request, inference, pre=pre, ignored_header=ignored_header)
    except Exception as exc:  # noqa: BLE001 - the answer is complete; a report must not turn it into a failure
        _log_failure("agent_report_failed", exc)
        return {}


async def _stop(task: asyncio.Task[None]) -> None:
    """Cancel the pump and wait until it has ended, through any cancellation of this task."""
    task.cancel()
    cancelled = False
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                cancelled = True
    if not task.cancelled() and task.exception() is not None:
        logger.error("agent_stream_close_failed", error=type(task.exception()).__name__)
    if cancelled:
        raise asyncio.CancelledError


async def _events(
    prepared: PreparedAgentRequest, inference: Any, client: Any, pre: Any, ignored_header: Optional[str],
    keepalive_s: float, context: contextvars.Context,
) -> AsyncIterator[AgentEvent]:
    yield Started()
    queue: asyncio.Queue[AgentEvent] = asyncio.Queue(maxsize=_QUEUED_EVENTS)
    task = asyncio.get_running_loop().create_task(
        _pump(prepared, inference, queue, client, pre, ignored_header), context=context)
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), keepalive_s)
            except TimeoutError:
                if task.done() and queue.empty():  # stopped from outside: nothing more will come
                    yield _ENDED_EARLY
                    return
                yield KeepAlive()
                continue
            yield event
            if isinstance(event, (Report, Failed)):
                return
    finally:
        await _stop(task)


def agent_events(
    prepared: PreparedAgentRequest, inference: Any, *, client: Any = None, pre: Any = None,
    ignored_header: Optional[str] = None, keepalive_s: float = KEEPALIVE_S,
) -> AsyncIterator[AgentEvent]:
    """The answer to a prepared request. Exactly one ending event: `Report` or `Failed`.

    Call it after `pre_generation` and `resolve_request_meta`: it takes the context they set at the moment of the
    call, whichever task reads the events. Close it (`aclose`) to stop the model and free the slot.

    Args:
        client: the request's `ClientWatch`.
        pre: what `pre_generation` returned.
        ignored_header: the unused fields, as the header states them.
    """
    return _events(prepared, inference, client, pre, ignored_header, keepalive_s, contextvars.copy_context())
