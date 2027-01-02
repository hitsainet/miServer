"""The real application with a small model loaded, for the coding-agent routes (058, 059)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from tests.unit.f25_fixtures import make_client, model_row
from tests.unit.services.agent_requests.test_prepare import Window, gguf
from tests.unit.services.test_gguf_tool_calls import FakeLlamaCpp
from tests.unit.services.test_tool_calls import served

RECORDINGS = Path(__file__).resolve().parents[1] / "fixtures" / "agents"
ENGINES = ("gguf", "transformers")
WINDOW = 1_000_000

TOOL = {"name": "Write", "description": "Write text.", "input_schema": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}


#: The GGUF template opens a reasoning block, so the model's text begins inside it.
THOUGHT = "Hm\n</think>\n\n"


def says(engine: str, text: str) -> list[str]:
    """What the model writes to answer with `text` a request with no tools."""
    return [THOUGHT + text] if engine == "gguf" else [text]


def calls(engine: str, name: str, **arguments: str) -> list[str]:
    """What the model writes to call a tool. On GGUF the reasoning, the answer and the call are generated apart."""
    if engine == "gguf":
        inside = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in arguments.items())
        return ["Hm\n</think>", "\n\n<tool_call>", f"\n<function={name}>\n{inside}</function>\n</tool_call>"]
    return [f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"]


class Rig:
    """`client` is the HTTP client; `prompts()` is what the model was given, as text."""

    def __init__(self, monkeypatch: Any, engine: str, *replies: str, window: int = WINDOW) -> None:
        self.engine = engine
        if engine == "gguf":
            FakeLlamaCpp(monkeypatch)
            self.llama = Window(window, script=list(replies))
            self.service = gguf(self.llama)
        else:
            self.service = served("hermes", replies[0] if replies else "Hello.")
            self.service._model.config.max_position_embeddings = window
        self.client, self.models = make_client(
            self.service, model_row(gguf_files=["m.gguf"] if engine == "gguf" else None))

    def prompts(self) -> list[str]:
        if self.engine == "gguf":
            return [r["prompt"] for r in self.llama.records]
        return [self.service._tokenizer.decode(ids) for ids in self.service._model.generate_calls]

    def post(self, path: str = "/v1/messages", headers: dict[str, str] | None = None, **body: Any) -> Any:
        return self.client.post(path, json={
            "model": "tiny", "messages": [{"role": "user", "content": "Hi"}], **body}, headers=headers or {})

    def respond(self, headers: dict[str, str] | None = None, **body: Any) -> Any:
        """`POST /v1/responses`."""
        return self.client.post("/v1/responses", json={"model": "tiny", "input": "Hi", **body}, headers=headers or {})


def recorded(client: str) -> list[tuple[str, dict[str, Any]]]:
    """(name, body) of every recorded request, with the loaded model's name in place of the scrubbed one."""
    out = []
    for path in sorted(RECORDINGS.glob(f"{client}-*.json")):
        for i, entry in enumerate(json.loads(path.read_text())):
            out.append((f"{path.stem.rpartition('_')[2]}-{i}", {**copy.deepcopy(entry["body"]), "model": "tiny"}))
    assert out, f"no recording of {client}"
    return out
