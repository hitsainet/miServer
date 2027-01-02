"""One conversation in each client's form, and what came back with its times: shared by `agent_prompt_reuse.py`,
`agent_probe_parity.py` and `agent_embeddings_beside.py`. Standard library only. It loads nothing on the server."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: Exit statuses, in the order the session scripts use them: 2 is a server that did not answer a reading.
PASS, FAILED, NO_READING, NOT_MEASURED = 0, 1, 2, 3
PATHS = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}
#: Chat and embeddings would load a model that is not there. This header makes the server refuse instead.
NEVER_LOAD = {"X-miLLM-Load-Policy": "refuse"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict[str, Any]


@dataclass(frozen=True)
class Turn:
    """One turn. `role`: user, system (a system message inside the conversation), assistant or tool."""

    role: str
    text: str = ""
    #: An assistant's calls: (id, tool, arguments).
    calls: Sequence[tuple[str, str, dict[str, Any]]] = ()
    #: A tool turn's results: (id, text).
    results: Sequence[tuple[str, str]] = ()


def body(endpoint: str, model: str, system: str, tools: Sequence[Tool], turns: Sequence[Turn], limit: int) -> dict[str, Any]:
    """The streamed request at temperature 0. The three forms give the model the same prompt.

    Chat is sent a later system message as an agent's request is given to the model: as the user's text, one message
    with the user's text beside it. Chat's own `system` role there would be another prompt.
    """
    write = {"chat": _chat, "messages": _messages, "responses": _responses}[endpoint]
    return {"model": model, "stream": True, "temperature": 0, **write(system, tools, turns, limit)}


def _chat(system: str, tools: Sequence[Tool], turns: Sequence[Turn], limit: int) -> dict[str, Any]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    beside = False
    for turn in turns:
        if turn.role == "tool":
            out += [{"role": "tool", "tool_call_id": i, "content": text} for i, text in turn.results]
        elif turn.role == "assistant":
            calls = [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(a, ensure_ascii=False)}}
                     for i, name, a in turn.calls]
            out.append({"role": "assistant", "content": turn.text or None, **({"tool_calls": calls} if calls else {})})
        elif beside:
            out[-1]["content"] += "\n\n" + turn.text
        else:
            out.append({"role": "user", "content": turn.text})
        beside = turn.role in ("user", "system")
    listed = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
              for t in tools]
    return {"messages": out, "max_tokens": limit, "stream_options": {"include_usage": True},
            **({"tools": listed} if listed else {})}


def _messages(system: str, tools: Sequence[Tool], turns: Sequence[Turn], limit: int) -> dict[str, Any]:
    out = []
    for turn in turns:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": turn.text}] if turn.text else []
        blocks += [{"type": "tool_use", "id": i, "name": name, "input": a} for i, name, a in turn.calls]
        blocks += [{"type": "tool_result", "tool_use_id": i, "content": text} for i, text in turn.results]
        out.append({"role": "user" if turn.role == "tool" else turn.role, "content": blocks})
    listed = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]
    return {"messages": out, "max_tokens": limit, **({"system": system} if system else {}),
            **({"tools": listed} if listed else {})}


def _responses(system: str, tools: Sequence[Tool], turns: Sequence[Turn], limit: int) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for turn in turns:
        if turn.text:
            kind = "output_text" if turn.role == "assistant" else "input_text"
            out.append({"type": "message", "role": turn.role, "content": [{"type": kind, "text": turn.text}]})
        out += [{"type": "function_call", "call_id": i, "name": name, "arguments": json.dumps(a, ensure_ascii=False)}
                for i, name, a in turn.calls]
        out += [{"type": "function_call_output", "call_id": i, "output": text} for i, text in turn.results]
    listed = [{"type": "function", "name": t.name, "description": t.description, "parameters": t.schema} for t in tools]
    return {"input": out, "max_output_tokens": limit, "store": False, **({"instructions": system} if system else {}),
            **({"tools": listed} if listed else {})}


@dataclass
class Answer:
    """One streamed answer. `problem` is None only when it came to its proper end."""

    problem: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    reasoning: str = ""
    text: str = ""
    #: The calls, as the client was sent them.
    called: str = ""
    prompt_tokens: int | None = None
    #: Responses only: what it says the engine still had. None when it says nothing.
    cached_tokens: int | None = None
    steering: str | None = None
    #: On the clock of `time.monotonic`.
    sent: float = 0.0
    first_event: float | None = None
    first_content: float | None = None
    ended: float = 0.0

    def after(self, moment: float | None) -> float | None:
        """Seconds from the request to `moment`."""
        return None if moment is None else round(moment - self.sent, 4)

    def times(self) -> dict[str, float | None]:
        return {"first_event_s": self.after(self.first_event), "first_content_s": self.after(self.first_content),
                "total_s": self.after(self.ended)}

    def said(self) -> tuple[str, str, str]:
        return self.reasoning, self.text, self.called


def post(server: str, path: str, sent: Any, headers: Mapping[str, str] | None = None, timeout: float = 600) -> Any:
    """The open response. Raises `urllib.error.HTTPError` for a refusal."""
    return urllib.request.urlopen(urllib.request.Request(
        server + path, json.dumps(sent).encode(), {"Content-Type": "application/json", **(headers or {})}), timeout=timeout)


def get(server: str, path: str) -> Any:
    with urllib.request.urlopen(server + path, timeout=30) as answer:
        return json.load(answer)["data"]


def refusal(error: urllib.error.HTTPError) -> str:
    return f"status {error.code}: {error.read().decode(errors='replace')[:600]}"


def serves(server: str, endpoint: str) -> bool:
    """Whether the address exists. An empty request is refused by the one that does, and runs nothing."""
    try:
        with post(server, PATHS[endpoint], {}, NEVER_LOAD, 30):
            return True
    except urllib.error.HTTPError as error:
        return error.code not in (404, 405)


def count_tokens(server: str, model: str, system: str, tools: Sequence[Tool], turns: Sequence[Turn]) -> int:
    """What the server counts for the prompt. It takes no slot and leaves the engine alone. Raises ValueError for a refusal."""
    sent = body("messages", model, system, tools, turns, 1)
    try:
        with post(server, "/v1/messages/count_tokens",
                  {k: sent[k] for k in ("model", "system", "tools", "messages") if k in sent}) as response:
            return int(json.load(response)["input_tokens"])
    except urllib.error.HTTPError as error:
        raise ValueError(f"the token count was refused, {refusal(error)}") from None


def ask(server: str, endpoint: str, sent: dict[str, Any], headers: Mapping[str, str] | None = None,
        timeout: float = 600, started: Any = None) -> Answer:
    """Sends one request and reads its stream to the end. `started` is an event set at the first content."""
    answer = Answer(sent=time.monotonic())
    read = {"chat": _read_chat, "messages": _read_messages, "responses": _read_responses}[endpoint]
    ended = False
    try:
        with post(server, PATHS[endpoint], sent, {**NEVER_LOAD, **(headers or {})}, timeout) as response:
            answer.headers = response.headers
            for event in _events(response):
                now = time.monotonic()
                answer.first_event = answer.first_event or now
                before = answer.said()
                ended = read(event, answer) or ended
                if answer.first_content is None and answer.said() != before:
                    answer.first_content = now
                    if started is not None:
                        started.set()
    except urllib.error.HTTPError as error:
        answer.problem = refusal(error)
    except (OSError, ValueError, KeyError) as error:
        answer.problem = f"{type(error).__name__}: {error}"
    answer.ended = time.monotonic()
    if answer.problem is None and not ended:
        answer.problem = "the stream ended before the answer did"
    return answer


def _events(lines: Any) -> Iterator[dict[str, Any]]:
    for raw in lines:
        line = raw.decode().strip()
        if line.startswith("data:") and line != "data: [DONE]":
            yield json.loads(line[5:])


def _read_chat(event: dict[str, Any], answer: Answer) -> bool:
    if event.get("error"):
        answer.problem = json.dumps(event["error"])[:600]
    answer.steering = event.get("millm_steering", answer.steering)
    answer.prompt_tokens = (event.get("usage") or {}).get("prompt_tokens", answer.prompt_tokens)
    ended = False
    for choice in event.get("choices") or ():
        delta = choice.get("delta") or {}
        answer.reasoning += delta.get("reasoning_content") or ""
        answer.text += delta.get("content") or ""
        for call in delta.get("tool_calls") or ():
            function = call.get("function") or {}
            answer.called += (function.get("name") or "") + (function.get("arguments") or "")
        ended = ended or bool(choice.get("finish_reason"))
    return ended


def _read_messages(event: dict[str, Any], answer: Answer) -> bool:
    kind = event["type"]
    if kind == "error":
        answer.problem = json.dumps(event["error"])[:600]
    elif kind == "message_start":
        answer.prompt_tokens = event["message"]["usage"]["input_tokens"]
    elif kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
        answer.called += event["content_block"]["name"]
    elif kind == "content_block_delta":
        delta = event["delta"]
        answer.reasoning += delta.get("thinking", "")
        answer.text += delta.get("text", "")
        answer.called += delta.get("partial_json", "")
    elif kind == "message_stop":
        answer.steering = (event.get("miserver") or {}).get("steering")
        return True
    return False


def _read_responses(event: dict[str, Any], answer: Answer) -> bool:
    kind = event["type"]
    if kind == "response.failed":
        answer.problem = json.dumps(event["response"]["error"])[:600]
    elif kind == "response.output_text.delta":
        answer.text += event["delta"]
    elif kind == "response.reasoning_text.delta":
        answer.reasoning += event["delta"]
    elif kind == "response.function_call_arguments.done":
        answer.called += event["name"] + event["arguments"]
    elif kind in ("response.completed", "response.incomplete"):
        response = event["response"]
        answer.prompt_tokens = response["usage"]["input_tokens"]
        answer.cached_tokens = (response["usage"].get("input_tokens_details") or {}).get("cached_tokens")
        answer.steering = (response.get("miserver") or {}).get("steering")
        return True
    return False


def show(**record: Any) -> None:
    print(json.dumps(record, indent=1), flush=True)
