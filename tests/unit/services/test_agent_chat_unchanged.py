"""Chat answers the same bytes as before the agent endpoints (Feature 057, FR-057.14, task 0.5).

Claude Code's and Codex's endpoints build a subclass of the chat request and share chat's generators, so a
change made for them can change chat. These goldens were recorded on `d8488210`, before the first change,
and hold for each engine path: the status, the body (every SSE line when streamed), the `X-miLLM-*` headers
and the prompt, limit and grammar the engine was given.

Only what differs on every run is normalised: generated ids and the creation time. The models are the
stand-ins other chat tests use (a scripted real Llama; a stubbed llama.cpp), with real chat templates, so
no number in a golden depends on the CPU.

To record again after a DELIBERATE change to chat: `MISERVER_WRITE_GOLDENS=1`, and say why in the commit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from miserver.ml.model_loader import ENGINE_LLAMACPP, LoadedModelState
from tests.support.env_flags import flag
from tests.unit.f25_fixtures import clear_loaded, make_client, make_service, model_row
from tests.unit.services.test_gguf_tool_calls import (
    NO_THINK,
    QWEN36,
    TOOLS,
    USER,
    XML_CALL,
    FakeLlama,
    FakeLlamaCpp,
)
from tests.unit.tool_call_fixtures import (
    CALL_REPLY,
    TIME_TOOL,
    WEATHER_TOOL,
    family_tokenizer,
    scripted_model,
)

# The route opens the application's session factory (steering report, sessions): give it an empty database.
pytestmark = pytest.mark.usefixtures("app_db")

GOLDENS = Path(__file__).resolve().parents[2] / "fixtures" / "goldens" / "pre057"
URL = "/v1/chat/completions"
SCHEMA = {"type": "json_schema", "json_schema": {
    "name": "answer", "schema": {"type": "object", "properties": {"a": {"type": "string"}},
                                 "required": ["a"]}}}


def _history(name: str, arguments: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Looking.", "reasoning_content": "earlier thoughts",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": name, "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "the result"},
        {"role": "user", "content": "And now?"},
    ]


def _step(n: int, name: str, arguments: str, result: str) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": f"c{n}", "content": result},
    ]


STEPS = [*USER, *_step(1, "describe_tensor", '{"name": "w"}', "norm 5"),
         *_step(2, "scale_tensor", '{"name": "w", "factor": 2, "mode": "mul"}', "done"),
         *_step(3, "describe_tensor", '{"name": "w"}', "norm 10")]
ANY_ORDER_CALL = ("\n<function=scale_tensor>\n<parameter=factor>\n2\n</parameter>\n<parameter=mode>\nadd\n</parameter>\n"
                  "<parameter=name>\nweight\n</parameter>\n<parameter=layers>\n[1, 2]\n</parameter>\n</function>\n</tool_call>")


class PlainLlama(FakeLlama):
    """`FakeLlama` with llama-cpp-python's chat handler reduced to what miServer reads from it."""

    def create_chat_completion(self, messages, stream=False, **params):
        prompt = [ord(c) for c in json.dumps(messages)]
        raw = self.create_completion(prompt, stream=stream, **params)
        if not stream:
            choice = raw["choices"][0]
            return {"choices": [{"index": 0, "message": {"role": "assistant", "content": choice["text"]},
                                 "finish_reason": choice["finish_reason"]}],
                    "usage": {"prompt_tokens": len(prompt), "total_tokens": len(prompt) + len(choice["text"]),
                              "completion_tokens": len(choice["text"])}}

        def chunks():
            yield {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
            for chunk in raw:
                c = chunk["choices"][0]
                yield {"choices": [{"index": 0, "delta": {"content": c["text"]} if c["text"] else {},
                                    "finish_reason": c["finish_reason"]}]}

        return chunks()


#: name -> (body over the base, the scripted replies as (text, finish))
GGUF: dict[str, tuple[dict[str, Any], list[tuple[str, str]]]] = {
    "plain": ({}, [("It is sunny.", "stop")]),
    "plain_think": ({}, [("<think>\nhm\n</think>\n\nIt is sunny.", "stop")]),
    "unused_fields": ({"top_k": 5, "store": True, "metadata": {"k": "v"}}, [("It is sunny.", "stop")]),
    "tools_call": ({"tools": TOOLS, "chat_template_kwargs": NO_THINK},
                   [("<tool_call>", "stop"), (XML_CALL, "stop")]),
    "tools_answer": ({"tools": TOOLS, "chat_template_kwargs": NO_THINK}, [("Just text.", "stop")]),
    # PR 18 (`d8488210`): the optional arguments come in the model's own order, here after a required one.
    "tools_call_any_order": ({"tools": TOOLS, "chat_template_kwargs": NO_THINK},
                             [("<tool_call>", "stop"), (ANY_ORDER_CALL, "stop")]),
    "tools_required": ({"tools": TOOLS, "tool_choice": "required", "chat_template_kwargs": NO_THINK},
                       [(XML_CALL, "stop")]),
    "tools_thinking": ({"tools": TOOLS}, [("plan it\n</think>", "stop"), ("\n\nJust text.", "stop")]),
    # The repair loop's shape: several rounds of call and result, then another call.
    "multi_step": ({"messages": STEPS, "tools": TOOLS, "chat_template_kwargs": NO_THINK},
                   [("Again.\n<tool_call>", "stop"), (XML_CALL, "stop")]),
    "history": ({"messages": _history("describe_tensor", '{"name": "w"}'), "tools": TOOLS,
                 "chat_template_kwargs": NO_THINK}, [("Done.", "stop")]),
    "history_no_tools": ({"messages": _history("describe_tensor", '{"name": "w"}')},
                         [("ok\n</think>\n\nDone.", "stop")]),
    "structured": ({"response_format": SCHEMA, "chat_template_kwargs": NO_THINK},
                   [('{"a": "b"}', "stop")]),
    "refused_schema": ({"tools": [{"type": "function", "function": {"name": "f", "parameters": {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
        "properties": {"x": {"type": "string", "maxLength": 5}}}}}]}, []),
}

TRANSFORMERS: dict[str, tuple[dict[str, Any], str]] = {
    "plain": ({}, "It is sunny."),
    "unused_fields": ({"top_k": 5, "store": True, "metadata": {"k": "v"}}, "It is sunny."),
    "tools_call": ({"tools": [WEATHER_TOOL, TIME_TOOL]}, CALL_REPLY["hermes"]),
    "tools_answer": ({"tools": [WEATHER_TOOL]}, "Just text."),
    "history": ({"messages": _history("get_weather", '{"city": "Paris"}'), "tools": [WEATHER_TOOL]}, "Done."),
    "history_no_tools": ({"messages": _history("get_weather", '{"city": "Paris"}')}, "Done."),
}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


def _normal(text: str) -> str:
    text = re.sub(r"\b(chatcmpl|call)[-_][0-9a-f]{24}\b", r"\1-ID", text)
    return re.sub(r'"created": ?\d+', '"created":0', text)


def _record(client: Any, body: dict[str, Any], prompts: Any) -> dict[str, Any]:
    r = client.post(URL, json={"model": "tiny", "messages": USER, "max_tokens": 96, **body})
    return {
        "status": r.status_code,
        "headers": {k: _normal(v) for k, v in sorted(r.headers.items()) if k.startswith("x-millm")},
        "body": _normal(r.text).split("\n"),
        "prompts": prompts(),
    }


def _hold(name: str, got: dict[str, Any]) -> None:
    path = GOLDENS / f"{name}.json"
    if flag("WRITE_GOLDENS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    assert "streaming_error" not in str(got["body"]), "the case itself failed; its golden would pin the failure"
    assert got == json.loads(path.read_text())


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("case", list(GGUF))
def test_gguf_chat_is_unchanged(case: str, streamed: bool, monkeypatch):
    FakeLlamaCpp(monkeypatch)
    body, replies = GGUF[case]
    llama = PlainLlama(QWEN36, replies)
    svc = make_service(llama, None)
    LoadedModelState().current.engine = ENGINE_LLAMACPP
    client, _ = make_client(svc, model_row(gguf_files=["m.gguf"]))
    got = _record(client, {**body, "stream": streamed}, lambda: [
        {"prompt": c["prompt"], "max_tokens": c.get("max_tokens"), "temperature": c.get("temperature"),
         "grammar": getattr(c.get("grammar"), "_grammar", None)} for c in llama.calls])
    assert got["status"] != 200 or not llama.replies, "the script holds a reply nothing asked for"
    _hold(f"gguf_{case}_{'stream' if streamed else 'whole'}", got)


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("case", list(TRANSFORMERS))
def test_transformers_chat_is_unchanged(case: str, streamed: bool):
    body, reply = TRANSFORMERS[case]
    tok = family_tokenizer("hermes")
    model = scripted_model(tok, reply)
    client, _ = make_client(make_service(model, tok), model_row())
    got = _record(client, {**body, "stream": streamed}, lambda: [tok.decode(ids) for ids in model.generate_calls])
    _hold(f"transformers_{case}_{'stream' if streamed else 'whole'}", got)


def test_every_golden_has_a_case():
    """A golden nothing compares protects nothing."""
    cases = {f"gguf_{c}_{s}" for c in GGUF for s in ("whole", "stream")}
    cases |= {f"transformers_{c}_{s}" for c in TRANSFORMERS for s in ("whole", "stream")}
    assert {p.stem for p in GOLDENS.glob("*.json")} == cases
