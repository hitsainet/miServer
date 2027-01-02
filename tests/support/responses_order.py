"""The order an OpenAI response stream must have (059 FTID §5). `check` raises on the first break."""

from __future__ import annotations

from typing import Any

from tests.support.anthropic_order import parse

__all__ = ["check", "parse"]

_ENDINGS = ("completed", "incomplete", "failed")
#: The parts of an item, and for a call its arguments -> the field of the `done` event with the whole text.
_TEXTS = {"output_text": "text", "reasoning_text": "text", "function_call_arguments": "arguments"}
_ITEMS = {"message": "output_text", "reasoning": "reasoning_text", "function_call": "function_call_arguments"}


class _Item:
    """The open item, and how far it has come."""

    def __init__(self, item: dict[str, Any]) -> None:
        self.id, self.type, self.kind = item["id"], item["type"], _ITEMS[item["type"]]
        self.part = self.type == "function_call"  # its text may come: a call has no part to open
        self.deltas = ""
        self.whole: str | None = None

    def read(self, kind: str, event: dict[str, Any]) -> None:
        assert event["item_id"] == self.id, f"{kind} for an item that is not open"
        if kind == "content_part.added":
            assert not self.part and event["part"]["type"] == self.kind, "a second part, or one of the wrong type"
            self.part = True
        elif kind == "content_part.done":
            assert self.whole is not None and event["part"]["text"] == self.whole, "the part is not its text"
            self.part = False
        else:
            name, _, step = kind.rpartition(".")
            assert name == self.kind, f"unknown event {kind} in a {self.type}"
            assert self.part and self.whole is None, f"{kind} before the part, or after its done"
            if step == "delta":
                self.deltas += event["delta"]
            else:
                self.whole = event[_TEXTS[name]]
                assert self.whole == self.deltas, "the deltas are not the done text"

    def close(self, item: dict[str, Any]) -> None:
        assert (item["id"], item["type"]) == (self.id, self.type), "another item is done"
        assert self.whole is not None, "an item is done and its text is not"
        if self.type == "function_call":
            text = item["arguments"]
        else:
            assert not self.part, "an item is done and its part is not"
            text = "".join(part["text"] for part in item["content"])
        assert text == self.whole, "the item is not its text"


def check(events: list[dict[str, Any]]) -> None:
    opened: _Item | None = None
    finished: list[dict[str, Any]] = []
    ended = False
    assert [e["type"] for e in events[:2]] == ["response.created", "response.in_progress"], "the wrong beginning"
    ids = {e["response"]["id"] for e in events if "response" in e}
    assert len(ids) == 1, "the response changes its id"
    for number, event in enumerate(events):
        kind = event["type"].removeprefix("response.")
        assert event["sequence_number"] == number, f"{kind} has number {event['sequence_number']}, not {number}"
        assert not ended, f"{kind} after the ending"
        if kind in _ENDINGS:
            assert opened is None or kind == "failed", "the ending inside an item"
            assert event["response"]["status"] == kind, "the status is not the ending's"
            assert event["response"]["output"] == finished, "the ending's output is not the finished items"
            ended = True
        elif kind in ("created", "in_progress"):
            assert kind != "created" or number == 0, "created twice"
            assert event["response"]["status"] == "in_progress", "ended without an ending"
        elif kind == "output_item.added":
            assert opened is None, "an item starts inside another"
            assert event["output_index"] == len(finished), "an index is skipped"
            opened = _Item(event["item"])
        else:
            assert opened is not None and event["output_index"] == len(finished), f"{kind} for an item that is not open"
            if kind == "output_item.done":
                opened.close(event["item"])
                finished.append(event["item"])
                opened = None
            else:
                opened.read(kind, event)
    assert ended, "no ending"
