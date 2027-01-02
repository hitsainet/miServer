"""The order an Anthropic message stream must have (058 FTID §5). `check` raises on the first break."""

from __future__ import annotations

import json
from typing import Any

_DELTAS = {"text": {"text_delta"}, "thinking": {"thinking_delta", "signature_delta"}, "tool_use": {"input_json_delta"}}


def parse(body: str) -> list[dict[str, Any]]:
    """The events of a response body. Both lines of each are required, and must agree."""
    events = []
    for frame in body.split("\n\n")[:-1]:
        name, data = frame.split("\n")
        event = json.loads(data.removeprefix("data: "))
        assert name == f"event: {event['type']}", frame
        events.append(event)
    assert body.endswith("\n\n"), "the last event is cut off"
    return events


def check(events: list[dict[str, Any]]) -> None:
    opened: str | None = None
    index, ended, stopped = -1, False, False
    assert events and events[0]["type"] == "message_start", "a stream begins with message_start"
    for event in events[1:]:
        kind = event["type"]
        assert not ended, f"{kind} after the ending"
        if kind == "ping":
            continue
        if kind == "error":
            ended = True
        elif kind == "message_stop":
            assert stopped, "message_stop without message_delta"
            ended = True
        elif kind == "message_delta":
            assert opened is None and not stopped, "message_delta inside a block, or twice"
            assert index >= 0, "a message with no content"
            stopped = True
        elif kind == "content_block_start":
            assert opened is None and not stopped, "a block starts inside another, or after message_delta"
            assert event["index"] == index + 1, "an index is skipped"
            index, opened = event["index"], event["content_block"]["type"]
        elif kind in ("content_block_delta", "content_block_stop"):
            assert opened is not None and event["index"] == index, f"{kind} for a block that is not open"
            if kind == "content_block_stop":
                opened = None
            else:
                assert event["delta"]["type"] in _DELTAS[opened], "a delta of the wrong type"
        else:
            raise AssertionError(f"unknown event {kind}")
    assert ended, "no ending"
