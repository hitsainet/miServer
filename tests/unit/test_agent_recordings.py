"""The recorded client requests hold no text, path, id or address (057 task 0.4).

Every string outside a tool schema must be a placeholder, an assigned id, or the value of a key that
`record_agent_clients` keeps. That is a list of what MAY appear, so a field a later client version adds fails
here until someone reads it. Schemas are kept, and are searched for the shapes of private data.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from tests.support.record_agent_clients import IDS, KEEP, SCHEMAS, scrub

AGENTS = Path(__file__).resolve().parents[1] / "fixtures" / "agents"
FILES = sorted(AGENTS.glob("*.json"))
PLACEHOLDER = re.compile(r"text:\d+")
PRIVATE = re.compile(
    r"/home/|/Users/|/root/|/tmp/|[A-Za-z]:\\\\|[\w.+-]+@[\w-]+\.\w|\b\d{1,3}(\.\d{1,3}){3}\b|sk-[\w-]{8}"
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}|\b[0-9a-f]{24,}\b")


def strings(value: Any, key: str = "", in_schema: bool = False) -> Iterator[tuple[str, str, bool]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield k, "(a key)", True
            yield from strings(v, k, in_schema or (k in SCHEMAS))
    elif isinstance(value, list):
        for v in value:
            yield from strings(v, "" if isinstance(v, dict) else key, in_schema)
    elif isinstance(value, str):
        yield value, key, in_schema


def leaks(requests: list[dict[str, Any]]) -> list[str]:
    out = []
    for request in requests:
        for text, key, in_schema in strings(request["body"]):
            if PRIVATE.search(text):
                out.append(f"{key}: {text[:60]}")
            elif in_schema or PLACEHOLDER.fullmatch(text):
                continue
            elif key in IDS:
                if not re.fullmatch(r"id_\d+", text):
                    out.append(f"{key}: {text[:60]}")
            elif key not in KEEP | {"command", "description", "cmd", "item", "query", "arguments"}:
                out.append(f"{key}: {text[:60]}")
    return out


def test_both_clients_are_recorded_with_their_versions():
    assert len(FILES) == 9
    assert all(re.fullmatch(r"(claude-code|codex)-\d+\.\d+\.\d+_[a-z-]+\.json", f.name) for f in FILES)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_a_recording_holds_nothing_private(path):
    assert leaks(json.loads(path.read_text())) == []


@pytest.mark.parametrize("planted", [
    {"input": [{"role": "user", "content": [{"type": "input_text", "text": "<cwd>/work</cwd>"}]}]},
    {"metadata": {"user_id": "someone"}},
    {"a_new_field": "anything"},
    {"input": [{"type": "function_call", "id": "fc_8a1f", "name": "f"}]},
    {"tools": [{"name": "f", "input_schema": {"properties": {"p": {"enum": ["/home/someone/x"]}}}}]},
])
def test_a_planted_value_is_found(planted):
    assert leaks([{"body": planted}])


def test_scrubbing_removes_what_a_client_sends():
    """Codex's conversation is a list named `input`, the same key as a tool call's arguments."""
    body = {"input": [{"type": "message", "id": "msg_1", "role": "user",
                       "content": [{"type": "input_text", "text": "private words"}]}],
            "messages": [{"role": "user", "content": "private words"}], "new_field": "private words",
            "tools": [{"name": "f", "description": "private words", "input_schema": {
                "type": "object", "properties": {"title": {"type": "string", "description": "private words",
                                                           "default": "private words"}}}}]}
    got = scrub(body, {})
    assert "private" not in json.dumps(got) and leaks([{"body": got}]) == []
    assert got["tools"][0]["input_schema"]["properties"]["title"]["type"] == "string"


def recorded() -> dict[str, list[dict[str, Any]]]:
    return {f.stem.split("_")[1] + "/" + f.stem.split("-")[0]: json.loads(f.read_text()) for f in FILES}


def test_the_recordings_hold_the_cases_the_endpoints_need():
    """What 057, 058 and 059 read from them; a re-recording that lost one would test nothing."""
    by_case = recorded()
    last = {case: requests[-1]["body"] for case, requests in by_case.items()}
    search, every, codex = last["tool-search/claude"], last["all-tools/claude"], last["default/codex"]
    assert any(len(t["name"]) > 64 for t in every["tools"])
    assert any(t.get("defer_loading") for t in search["tools"])
    assert '"tool_reference"' in json.dumps(search["messages"])
    assert any(m["role"] == "system" for m in search["messages"][1:])
    assert any(t["type"] == "namespace" for t in codex["tools"])
    assert any(i.get("namespace") for i in codex["input"] if i["type"] == "function_call")


def test_the_codex_recordings_hold_what_they_were_made_for():
    """059 task 0.3, each with the published catalog file."""
    by_case = {case: [r["body"] for r in requests] for case, requests in recorded().items() if case.endswith("/codex")}

    def sizes(body: dict[str, Any]) -> int:
        return sum(int(n) for n in re.findall(r"text:(\d+)", json.dumps(body["input"])))

    # The file's short instructions replaced Codex's own, so Codex read it; and it offers no free-form patch tool.
    assert sizes(by_case["catalog/codex"][0]) < sizes(by_case["default/codex"][0]) - 10_000
    for requests in by_case.values():
        assert {t["type"] for body in requests for t in body["tools"]} <= {"function", "namespace"}
    # Readable reasoning comes back as it was sent, once for each step.
    replayed = [i for i in by_case["reasoning/codex"][-1]["input"] if i["type"] == "reasoning"]
    assert [(i["content"][0]["type"], i["summary"], i["encrypted_content"]) for i in replayed] == [
        ("reasoning_text", [], None)] * 2
    # A `miserver` field in the final response did not stop the session.
    assert any(i["type"] == "function_call_output" for i in by_case["server-field/codex"][-1]["input"])
    # A picture in a user message, and one in a tool result.
    first, second = by_case["image/codex"]
    assert any(c["type"] == "input_image" for i in first["input"] for c in i["content"])
    assert second["input"][-1]["type"] == "function_call_output"
    assert second["input"][-1]["output"][0]["type"] == "input_image"
    # Compaction asks for a summary with an EMPTY tool list, which is not "no usable tool".
    assert [(body["tools"] == [], body["tool_choice"]) for body in by_case["compaction/codex"]] == [
        (False, "auto"), (True, "auto"), (False, "auto")]
