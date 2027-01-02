"""Whether a probe scores a coding agent's request as it scores the same chat request (057 task 10.3).

    python tests/hardware/agent_probe_parity.py --server http://HOST:8000 --model NAME [--output 24] [CASE ...]

Before it runs, load a transformers model and arm one probe with the windows `prompt`, `last_user` and `response`. This
script loads, arms and disarms nothing. Each request leaves what any request leaves: probe events and a probe session.

Cases (all, when none is named):
  short    a system text and one question
  talk     several assistant turns and a later system message, no tools
  session  several assistant turns, calls, results and a later system message; the last turn is a result

Each conversation goes through /v1/chat/completions, /v1/messages and, if it is served, /v1/responses, at temperature 0. Each
request has a probe session of its own (`X-miLLM-Session`), and the server answers with its id (`X-miLLM-Session-Id`). That id
finds the request's events: an agent's answer does not carry the `chatcmpl-...` id that its events are stored under.

A later system message is sent to chat as text of the user, which is what an agent's request makes of it.

The scope `last_assistant` exists in miWorkbench only. An exported probe carries it as `response`, the tokens the model
generates, so that window is the one to read for it. A steering barrier is compared through the steering report of each answer.

Each case prints one JSON record. It fails when an answer failed, a request gave no probe event, the prompts' token counts or
the answers differ, the window `prompt` has no score, or any window's outcome, token count, score or the steering differs.
It is "not measured" when all that agrees and some other window was scored for none of the requests: nothing was compared there.
Exit status 0: pass. 1: a case failed. 2: the server did not answer. 3: nothing failed, and a case was not measured.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.hardware.agent_client import (  # noqa: E402
    FAILED,
    NO_READING,
    NOT_MEASURED,
    PASS,
    Answer,
    Tool,
    Turn,
    ask,
    body,
    get,
    serves,
    show,
)

SYSTEM = "You keep the books of a small shop. Answer in one short sentence."
TOOLS = [Tool("read_file", "Read a text file.", {
    "type": "object", "properties": {"path": {"type": "string", "description": "The file"}}, "required": ["path"]})]
NOTE = Turn("system", "The shop closes in ten minutes.")
#: name -> (tools, turns)
CASES: dict[str, tuple[list[Tool], list[Turn]]] = {
    "short": ([], [Turn("user", "Which fruit is usually yellow?")]),
    "talk": ([], [
        Turn("user", "We sold three apples."), Turn("assistant", "I wrote down three apples."),
        Turn("user", "And two pears."), Turn("assistant", "I wrote down two pears."),
        NOTE, Turn("user", "How many pieces of fruit did we sell?")]),
    "session": (TOOLS, [
        Turn("user", "Add up what we sold today."),
        Turn("assistant", "I read the first list.", calls=[("call_1", "read_file", {"path": "morning.txt"})]),
        Turn("tool", results=[("call_1", "apples 3\npears 2")]),
        Turn("assistant", "Five pieces in the morning."),
        NOTE, Turn("user", "Now the afternoon."),
        Turn("assistant", "I read the second list.", calls=[("call_2", "read_file", {"path": "afternoon.txt"})]),
        Turn("tool", results=[("call_2", "apples 1\nplums 4")])]),
}
#: What an event must have in common with the chat request's.
SAME = ("outcome", "reason", "n_scored_tokens", "verdict")


def events_of(server: str, answer: Answer, wait: float) -> tuple[list[dict[str, Any]], str | None]:
    """(the probe events of one request, why there are none)."""
    session = answer.headers.get("X-miLLM-Session-Id")
    if not session:
        return [], "no probe event: the answer names no probe session, so nothing is armed"
    until = time.monotonic() + wait
    while True:
        found = get(server, "/api/probes/events?" + urlencode({"session_id": session, "kind": "probe", "limit": 500}))
        if found or time.monotonic() > until:
            return found, None if found else f"no probe event for the session {session} after {wait:g} s"
        time.sleep(0.2)


def differences(chat: dict[str, Any], agent: dict[str, Any], tolerance: float) -> list[str]:
    """What is not the same in two requests, each as `run` records it."""
    out = [f"{name}: {chat[name]!r} through chat, {agent[name]!r} here"
           for name in ("prompt_tokens", "answer", "steering") if chat[name] != agent[name]]
    for window in sorted(chat["windows"].keys() | agent["windows"].keys()):
        a, b = chat["windows"].get(window), agent["windows"].get(window)
        if a is None or b is None:
            out.append(f"{window}: an event from only one of the two")
            continue
        out += [f"{window}: {name} {a[name]!r} through chat, {b[name]!r} here" for name in SAME if a[name] != b[name]]
        if (a["score"] is None) != (b["score"] is None) or (
                a["score"] is not None and not abs(a["score"] - b["score"]) <= tolerance):
            out.append(f"{window}: score {a['score']} through chat, {b['score']} here")
    return out


def judge(requests: dict[str, dict[str, Any]], tolerance: float) -> tuple[bool | None, list[str]]:
    """(True, False or None for not measured, why not)."""
    wrong = [f"{endpoint}: {r['problem']}" for endpoint, r in requests.items() if r["problem"]]
    if wrong:
        return False, wrong
    for endpoint, r in requests.items():
        prompts = [w for name, w in r["windows"].items() if name.endswith(" prompt")]
        if not prompts:
            wrong.append(f"{endpoint}: no event for the window `prompt`; arm the probe with it")
        wrong += [f"{endpoint}: the prompt was not scored ({w['reason']})" for w in prompts if w["score"] is None]
    chat = requests["chat"]
    for endpoint, r in requests.items():
        if endpoint != "chat":
            wrong += [f"{endpoint}: {d}" for d in differences(chat, r, tolerance)]
    if wrong or len(requests) < 2:
        return False, wrong or ["no agent request was made"]
    silent = [f"{name}: scored for none of the requests ({w['reason']})"
              for name, w in chat["windows"].items() if w["score"] is None]
    return (None, silent) if silent else (True, [])


def run(server: str, endpoint: str, case: str, args: argparse.Namespace) -> dict[str, Any]:
    """One request, and its events by "probe window"."""
    tools, turns = CASES[case]
    answer = ask(server, endpoint, body(endpoint, args.model, SYSTEM, tools, turns, args.output),
                 {"X-miLLM-Session": f"parity-{uuid.uuid4().hex}"}, args.timeout)
    events, problem = ([], answer.problem) if answer.problem else events_of(server, answer, args.wait)
    windows = {f"{e['probe_id']} {e['window']}": {k: e.get(k) for k in ("score", *SAME, "request_id")} for e in events}
    if problem is None and len(windows) != len(events):
        problem = f"{len(events)} probe events for {len(windows)} windows of one request"
    return {"problem": problem, "prompt_tokens": answer.prompt_tokens, "answer": list(answer.said()),
            # Chat says `none`; so does an agent's answer, in its report.
            "steering": answer.steering, "windows": windows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True, help="the loaded model's own name: chat knows no other")
    parser.add_argument("--output", type=int, default=24, help="the output limit, in tokens")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="how far two scores may be apart")
    parser.add_argument("--wait", type=float, default=10, help="seconds to wait for a request's events")
    parser.add_argument("--timeout", type=int, default=600, help="seconds of silence allowed")
    args = parser.parse_args()
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")
    server = args.server.rstrip("/")
    try:
        endpoints = [e for e in ("chat", "messages", "responses") if e != "responses" or serves(server, e)]
        found = []
        for case in args.cases or CASES:
            requests = {endpoint: run(server, endpoint, case, args) for endpoint in endpoints}
            ok, why = judge(requests, args.tolerance)
            found.append(ok)
            show(case=case, verdict={True: "pass", False: "fail", None: "not measured"}[ok], why=why,
                 tolerance=args.tolerance, requests=requests)
    except (OSError, ValueError, KeyError) as problem:
        print(f"{server} did not answer: {type(problem).__name__}: {problem}", file=sys.stderr)
        return NO_READING
    return FAILED if False in found else NOT_MEASURED if None in found else PASS


if __name__ == "__main__":
    sys.exit(main())
