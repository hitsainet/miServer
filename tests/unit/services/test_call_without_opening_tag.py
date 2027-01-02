"""A call that lacks its opening `<tool_call>` (ENH-020, hardware, 2027-01-02).

Qwen3-Coder 30B (GGUF) wrote `<function=NAME>...</function>\\n</tool_call>` in six of seven replies to Codex's tool session,
and once to Claude Code: a complete call of an offered tool, which the client was given as text. On llama.cpp the call is
now generated again under the grammar, after the tag it lacks. On transformers, which has no grammar, it is read as it is.
"""

from __future__ import annotations

import json

import pytest
import structlog

from miserver.services.tool_calls import HERMES, QWEN3_XML, ToolCallStreamFilter, ToolPlan, parse_tool_calls
from tests.unit.services.test_gguf_tool_calls import (
    QWEN36,
    XML_CALL,
    FakeLlama,
    FakeLlamaCpp,
    chat,
    clear_loaded,
    complete,
    stream,
)

BARE = XML_CALL.lstrip("\n")
RUN = "<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>"
PLAN = ToolPlan(tools=[{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}}}}} for n in ("run", "write")], fmt=QWEN3_XML, names=frozenset({"run", "write"}))


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()


# --- llama.cpp ---


@pytest.mark.parametrize("said", ["", "Let me scale it.\n\n", "Let me scale it.\n  "])
async def test_the_call_is_generated_again_after_the_tag(monkeypatch, said):
    FakeLlamaCpp(monkeypatch)
    llama = FakeLlama(QWEN36, [(said + BARE, "stop"), (XML_CALL, "stop")])
    with structlog.testing.capture_logs() as logs:
        response = await complete(llama, chat())
    choice = response.choices[0]
    # What was written and thrown away was generated too.
    assert response.usage.completion_tokens >= len(said + "<function=scale_tensor>" + XML_CALL)
    free, call = llama.calls
    assert "grammar" not in free and call.get("grammar") is not None
    assert call["prompt"].endswith(f"</think>\n\n{said}<tool_call>") and llama.closed == 1
    (made,) = choice.message.tool_calls
    assert made["function"]["name"] == "scale_tensor" and choice.finish_reason == "tool_calls"
    assert (choice.message.content or "").strip() == said.strip()
    (line,) = [entry for entry in logs if entry["event"] == "llamacpp_tool_generation"]
    assert line["call_unopened"] is True


async def test_no_part_of_it_is_streamed(monkeypatch):
    FakeLlamaCpp(monkeypatch)
    chunks = await stream(FakeLlama(QWEN36, [("Now.\n" + BARE, "stop"), (XML_CALL, "stop")]), chat(stream=True))
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    assert text.strip() == "Now."


@pytest.mark.parametrize("said", [
    "<function=other>\n</function>", "Write <function=scale_tensor> first.", "<function=scale_tensor", "<function",
    "The tag is\n<function=scale_tensor> and </function> ends it.", "<function= scale_tensor>\n</function>",
    "<think>a\n<function=scale_tensor>\nb</think>\nHi"])
@pytest.mark.parametrize("piece", [1, 3, 1000])
async def test_what_is_no_call_stays_text(monkeypatch, said, piece):
    FakeLlamaCpp(monkeypatch)
    monkeypatch.setattr(FakeLlama, "piece", piece)
    llama = FakeLlama(QWEN36, [(said, "stop")])
    choice = (await complete(llama, chat())).choices[0]
    assert choice.message.content == said.rsplit("</think>\n")[-1] and not choice.message.tool_calls and len(llama.calls) == 1


async def test_half_of_it_is_not_returned_when_the_limit_ends_the_answer(monkeypatch):
    FakeLlamaCpp(monkeypatch)
    choice = (await complete(FakeLlama(QWEN36, [("Now.\n<function=scale_te", "length")]), chat())).choices[0]
    assert choice.message.content.strip() == "Now." and choice.finish_reason == "length"


@pytest.mark.parametrize("half", ["<function=scale_te", "<tool_ca"])
async def test_nor_is_it_streamed_and_it_is_counted(monkeypatch, half):
    FakeLlamaCpp(monkeypatch)
    chunks = await stream(FakeLlama(QWEN36, [("Now.\n" + half, "length")]), chat(stream=True))
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    assert text.strip() == "Now."
    whole = await complete(FakeLlama(QWEN36, [("Now.\n" + half, "length")]), chat())
    shorter = await complete(FakeLlama(QWEN36, [("Now.\n", "length")]), chat())
    assert whole.usage.completion_tokens > shorter.usage.completion_tokens


async def test_a_call_right_after_the_reasoning_is_one(monkeypatch):
    FakeLlamaCpp(monkeypatch)
    llama = FakeLlama(QWEN36, [("<think>\nhm</think>" + BARE, "stop"), (XML_CALL, "stop")])
    assert (await complete(llama, chat())).choices[0].message.tool_calls


@pytest.mark.parametrize("piece", [1, 3, 1000])
async def test_a_call_without_the_tag_before_one_with_it(monkeypatch, piece):
    FakeLlamaCpp(monkeypatch)
    monkeypatch.setattr(FakeLlama, "piece", piece)
    llama = FakeLlama(QWEN36, [(f"Now.\n{BARE}\n<tool_call>{XML_CALL}", "stop"), (XML_CALL, "stop")])
    choice = (await complete(llama, chat(max_tokens=2000))).choices[0]
    assert choice.message.tool_calls and choice.message.content.strip() == "Now."


# --- transformers ---


def calls(parsed) -> list[tuple[str, dict]]:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in parsed]


@pytest.mark.parametrize("reply, content, made", [
    (RUN, None, [("run", {"cmd": "ls"})]),
    (f"Now.\n{RUN}\n</tool_call>", "Now.", [("run", {"cmd": "ls"})]),
    (f"{RUN}\n</tool_call>\n{RUN}\n</tool_call>", None, [("run", {"cmd": "ls"})] * 2),
    (f"{RUN}\n{RUN}", None, [("run", {"cmd": "ls"})] * 2),
    (f"<tool_call>\n{RUN}\n</tool_call>\n{RUN}\n</tool_call>", None, [("run", {"cmd": "ls"})] * 2),
    # A file that shows a call is one argument, with and without the tag around the call that writes it.
    (f"<tool_call>\n<function=write>\n<parameter=cmd>\nsee:\n<function=run>\n</function>\n</parameter>\n</function>\n</tool_call>",
     None, [("write", {"cmd": "see:\n<function=run>\n</function>"})]),
    ("<function=write>\n<parameter=cmd>\nsee:\n<function=run>\n</function>\n</parameter>\n</function>\n</tool_call>",
     None, [("write", {"cmd": "see:\n<function=run>\n</function>"})]),
    # Text that looks like a call costs the reply none of its real ones, in either order.
    (f"<tool_call>\n{RUN}\n</tool_call>\nExample:\n<function=run>\nfoo\n</function>",
     "Example:\n<function=run>\nfoo\n</function>", [("run", {"cmd": "ls"})]),
    (f"{RUN}\n<function=run>\nfoo\n</function>", "<function=run>\nfoo\n</function>", [("run", {"cmd": "ls"})]),
    (f"<function=run>\nfoo\n</function>\n{RUN}", "<function=run>\nfoo\n</function>", [("run", {"cmd": "ls"})]),
    (f"{RUN}\n<function=run>\n<parameter=cmd>a</parameter>\n<parameter=cmd>b</parameter>\n</function>",
     "<function=run>\n<parameter=cmd>a</parameter>\n<parameter=cmd>b</parameter>\n</function>", [("run", {"cmd": "ls"})]),
    ("<function=run> \n</function>", None, [("run", {})]),
    (f"Not <function=run>\nnor\n<function=other>\nbut\n{RUN}", "Not <function=run>\nnor\n<function=other>\nbut",
     [("run", {"cmd": "ls"})]),
    (f"{RUN}{RUN}", None, [("run", {"cmd": "ls"})] * 2),
    (f"{RUN}\n</tool_call>{RUN}\n</tool_call>", None, [("run", {"cmd": "ls"})] * 2),
    (f"{RUN}\n<tool_call>\n{RUN}\n</tool_call>", None, [("run", {"cmd": "ls"})] * 2),
    ("<function=run>\n<parameter=cmd>\nls\n</parameter>\n</tool_call>", None, [("run", {"cmd": "ls"})]),
    # The end of a call inside a value of a call with its tag, then a call without.
    (f"<tool_call>\n<function=write>\n<parameter=cmd>\na\n</tool_call>\n<function=run>\n</function>\nb\n</parameter>\n</function>"
     f"\n</tool_call>\n{RUN}",
     None, [("write", {"cmd": "a\n</tool_call>\n<function=run>\n</function>\nb"}), ("run", {"cmd": "ls"})]),
])
@pytest.mark.parametrize("size", [1, 3, 1000])
def test_it_is_read_streamed_and_whole(reply, content, made, size):
    whole = parse_tool_calls(reply, PLAN)
    assert whole is not None and (whole.content, calls(whole.tool_calls)) == (content, made)
    one = ToolCallStreamFilter(PLAN)
    sent = "".join(one.feed(reply[i:i + size]) for i in range(0, len(reply), size))
    rest, tool_calls = one.finish()
    assert calls(tool_calls) == made and (sent + (rest or "")).strip() == (content or "")


@pytest.mark.parametrize("reply", [
    "<function=other>\n</function>", f"Write {RUN}", "  <function=run", "<function=run>\n<parameter=cmd>\nls", "a < b\n<\n<f", "<fun",
    "<function= run>\n</function>", "<function=run >\n</function>", "see\n<function=run> and </function>", "<function=run>  "])
@pytest.mark.parametrize("size", [1, 3, 1000])
def test_what_is_no_call_is_passed_on_whole(reply, size):
    assert parse_tool_calls(reply, PLAN) is None
    one = ToolCallStreamFilter(PLAN)
    sent = "".join(one.feed(reply[i:i + size]) for i in range(0, len(reply), size))
    rest, tool_calls = one.finish()
    assert sent + (rest or "") == reply and tool_calls == []


@pytest.mark.parametrize("piece, fmt", [("<div>hello", QWEN3_XML), ("<function=run> is", QWEN3_XML), ("<function=ru", HERMES)])
def test_text_that_cannot_become_a_call_is_not_held_back(piece, fmt):
    assert ToolCallStreamFilter(ToolPlan(tools=PLAN.tools, fmt=fmt, names=PLAN.names)).feed(piece) == piece


def test_another_format_is_left_alone():
    plan = ToolPlan(tools=PLAN.tools, fmt=HERMES, names=PLAN.names)
    assert parse_tool_calls(RUN, plan) is None
    assert ToolCallStreamFilter(plan).feed(RUN) == RUN
