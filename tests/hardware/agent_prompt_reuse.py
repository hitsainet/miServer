"""How much of a growing prompt miServer reads again, and how long each step waits (057 tasks 10.2 and 10.4).

    python tests/hardware/agent_prompt_reuse.py --server http://HOST:8000 --model NAME [--endpoint messages|responses]
        [--steps 4] [--start-tokens 6000] [--output 16] [--interrupt]

Plays one agent session: a large fixed start (system text and tools), then calls and results this script wrote, so no
prompt depends on what the model says. The start begins with a word of its own in each run, so step one is always cold.
It loads nothing: the model must be loaded already.

Each step prints one JSON record: the prompt's tokens, how many the engine read and reused (the server's own counters),
and the seconds to the first event, to the first content (text, reasoning or a call) and to the end. Times are figures.

The verdict is the last record. From step two on, each step must
  * read no more than the prompt's tokens after the shared start, plus one, and
  * reuse at least 95% of the first prompt.
The shared start is the previous prompt without the few tokens that open the model's turn. Nothing reports their number, so
the whole prompt of a one-character question stands in for it: `shared_start` is that much too small at most, and
`allowed_read` that much too large. Both are printed.

`--interrupt` then lets another client ask something, and sends one more step: what the interruption cost, without a verdict.

The counts are the server's, so nothing else may use the coding-agent addresses meanwhile; a step where something did fails.
An answer that calls a tool is read in parts, and its prompt partly again. If that fails a step, use `--output 1`.
Exit status 0: pass. 1: fail. 2: the server did not give its counts. 3: not measured, because the engine reports no count
(transformers); the times are still printed.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any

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
    count_tokens,
    show,
)
from tests.hardware.claude_code_session import counts  # noqa: E402

SHARE = 0.95
SUBJECTS = ("files", "tests", "branches", "records", "messages", "packages", "pages", "tables", "images", "logs")


def start(tokens: int, run: str) -> tuple[str, list[Tool]]:
    """System text and tools of about `tokens` tokens, the same in every step."""
    tools = [Tool(f"{verb}_{subject}", f"{verb.capitalize()} {subject} of the project. Give the path, and a filter when only "
                  "some are wanted. The answer is plain text, one item on each line.",
                  {"type": "object", "properties": {"path": {"type": "string", "description": f"Where the {subject} are"},
                                                    "filter": {"type": "string", "description": "A pattern"}},
                   "required": ["path"]}) for verb in ("read", "list") for subject in SUBJECTS]
    rules = [f"Rule {n}: before you change the {SUBJECTS[n % 10]} of part {n}, read them, and say in one line what you found."
             for n in range(1, max(2, tokens // 35))]
    return "\n".join([f"Session {run}. You are a coding agent. Answer with one short sentence and call no tool.", *rules]), tools


def conversation(step: int) -> list[Turn]:
    """The turns before step `step`: each step adds one call and its result."""
    turns = [Turn("user", "Find out which parts of the project have no tests.")]
    for n in range(1, step):
        found = "\n".join(f"part {n}, item {i}: {SUBJECTS[i % 10]} checked, {i * n} lines, no test found" for i in range(20 + 5 * n))
        turns += [Turn("assistant", f"I look at part {n}.", calls=[(f"call_{n}", "list_files", {"path": f"src/part{n}"})]),
                  Turn("tool", results=[(f"call_{n}", found)])]
    return turns


def measured(before: dict[str, Any], after: dict[str, Any], endpoint: str, answer: Answer) -> dict[str, Any]:
    """Tokens read and reused by one answer, from the counters around it. None where the engine gave no count."""
    def requests(status: dict[str, Any]) -> dict[str, int]:
        return {e["endpoint"]: e["requests"] for e in status["endpoints"] if e["requests"]}

    was, now = before["prompt_tokens"], after["prompt_tokens"]
    total, read, reused = ((now[k] or 0) - (was[k] or 0) for k in ("total", "read", "reused"))
    expected = {**requests(before), endpoint: requests(before).get(endpoint, 0) + 1}
    problem = answer.problem
    if problem is None and before["since"] != after["since"]:
        problem = "the server started again during this step"
    if problem is None and (requests(after) != expected or total != answer.prompt_tokens):
        problem = "the counts do not fit one request of this step: something else used the coding-agent addresses"
    # A server that measured an earlier model still has its sums, so an answer without a count leaves them as they were.
    given = now["read"] is not None and (read, reused) != (0, 0)
    if problem is None and given and read + reused < total:
        problem = f"the counts do not add up: {read} read and {reused} reused of {total}"
    if problem is None and answer.cached_tokens is not None and answer.cached_tokens != (reused if given else None):
        problem = f"the answer says {answer.cached_tokens} tokens were reused, and the counters say {reused if given else None}"
    return {"prompt_tokens": answer.prompt_tokens, "read": read if given else None, "reused": reused if given else None,
            **answer.times(), "called_a_tool": bool(answer.called), "problem": problem}


def judge(steps: list[dict[str, Any]]) -> tuple[bool | None, list[str]]:
    """(True, False or None for not measured, why not). The first step has nothing to reuse."""
    wrong = [f"step {s['step']}: {s['problem']}" for s in steps if s["problem"]]
    first = steps[0]["prompt_tokens"] or 0
    silent = []
    for s in steps[1:]:
        if s["problem"]:
            continue
        if s["shared_start"] < SHARE * first:
            wrong.append(f"step {s['step']}: the shared start, {s['shared_start']} tokens, is under 95% of the first prompt "
                         f"({first}); use a larger --start-tokens")
        if s["read"] is None:
            silent.append(f"step {s['step']}: the engine reports no count")
            continue
        if s["read"] > s["allowed_read"]:
            wrong.append(f"step {s['step']}: read {s['read']} tokens, and {s['allowed_read']} are allowed")
        if s["reused"] < SHARE * first:
            wrong.append(f"step {s['step']}: reused {s['reused']} tokens, under 95% of the first prompt ({first})")
    if len(steps) < 2:
        wrong.append("there was no second step")
    return (False, wrong) if wrong else (None, silent) if silent else (True, [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", choices=("messages", "responses"), default="messages")
    parser.add_argument("--steps", type=int, default=4, help="at least 4")
    parser.add_argument("--start-tokens", type=int, default=6000, help="about how large the fixed start is")
    parser.add_argument("--output", type=int, default=16, help="the output limit of each step, in tokens")
    parser.add_argument("--interrupt", action="store_true")
    parser.add_argument("--timeout", type=int, default=900, help="seconds of silence allowed")
    args = parser.parse_args()
    if args.steps < 4:
        parser.error("--steps must be at least 4")
    server = args.server.rstrip("/")
    system, tools = start(args.start_tokens, uuid.uuid4().hex)

    try:
        counts(server)
        opening = count_tokens(server, args.model, "", [], [Turn("user", ".")])
    except (OSError, ValueError, KeyError) as problem:
        print(f"No counts from {server}: {problem}", file=sys.stderr)
        return NO_READING

    def step(n: int, previous: int | None) -> dict[str, Any]:
        before = counts(server)
        answer = ask(server, args.endpoint, body(args.endpoint, args.model, system, tools, conversation(n), args.output),
                     timeout=args.timeout)
        record = {"step": n, **measured(before, counts(server), args.endpoint, answer)}
        if previous is not None and answer.prompt_tokens is not None:
            shared = max(0, previous - opening)
            record |= {"shared_start": shared, "allowed_read": answer.prompt_tokens - shared + 1}
        return record

    steps: list[dict[str, Any]] = []
    for n in range(1, args.steps + 1):
        steps.append(step(n, steps[-1]["prompt_tokens"] if steps else None))
        show(**steps[-1])
        if steps[-1]["problem"]:
            break
    ok, why = judge(steps)

    if args.interrupt and not steps[-1]["problem"]:
        other = ask(server, args.endpoint, body(args.endpoint, args.model, "You are somebody else's assistant.", [],
                                                [Turn("user", "Say hello.")], args.output), timeout=args.timeout)
        late = step(args.steps + 1, steps[-1]["prompt_tokens"])
        show(case="interruption", verdict="a figure only", other_client_problem=other.problem, step_after=late,
             step_before={k: steps[-1][k] for k in ("read", "first_event_s", "first_content_s", "total_s")},
             extra_tokens_read=None if late["read"] is None else max(0, late["read"] - late["allowed_read"]))

    show(case="prompt reuse", endpoint=args.endpoint, model=args.model,
         verdict={True: "pass", False: "fail", None: "not measured"}[ok], steps=len(steps), why=why)
    return {True: PASS, False: FAILED, None: NOT_MEASURED}[ok]


if __name__ == "__main__":
    sys.exit(main())
