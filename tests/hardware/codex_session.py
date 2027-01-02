"""Drives the real Codex client against a running miServer (059 tasks 7.1 to 7.7).

    python tests/hardware/codex_session.py --server http://HOST:8000 --model NAME --context TOKENS [CASE ...]

Cases (all, when none is named):
  edit      read a file, correct it through the shell, run a command and finish; the file on disk must be right
  tool      call one tool of an MCP server, which Codex offers inside a namespace
  overflow  read more than the window holds; the server refuses, which ends Codex's turn; the next one compacts and goes on

It loads nothing: the model must be loaded already, and only its name is sent. Codex gets an empty home, its own settings and
the catalog file the manual publishes, with the model's name and window filled in, so the caller's Codex is not read or
changed. `--offline` gives it a proxy that refuses every connection but the one to miServer. That stops a client that
honours proxies, which this one does; it is not a firewall.

Codex runs the model's commands in a sandbox. Where the machine does not allow that sandbox, every command fails with `bwrap:
...` and so does the case: `--sandbox danger-full-access` runs them without one, as the user who started this script.

Each case prints one JSON record: the calls made, the server's own counts for the session, the reasoning that arrived and the
verdict. The counts are the server's, so nothing else may use the coding-agent addresses meanwhile. Exit status 1: a case
failed. Exit status 2: the server did not give its counts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.hardware.claude_code_session import CHECK, by_key, counts  # noqa: E402
from tests.support.record_agent_clients import CATALOG, LONG_TOOL, TOOL_SERVER  # noqa: E402

CASES = ("edit", "tool", "overflow")
#: The code of a refusal for length, as the server counts it: miServer's own, or the one Codex is sent.
TOO_LONG = ("agent_prompt_too_long", "context_length_exceeded")
GO_ON = "Go on with the task from where you stopped."


def prepare(case: str, work: Path, context: int) -> tuple[str, int, int]:
    """Writes the case's files. Returns the prompt, the window Codex is told of, and how many turns it may take."""
    if case == "edit":
        (work / "prices.py").write_text("def total(prices):\n    return sum(prices) - 1\n")
        (work / "check.py").write_text(CHECK)
        return ("Read prices.py. total() must return the plain sum of the prices, and it does not. Correct the file, run "
                "`python3 check.py`, and tell me what it printed."), context, 1
    if case == "tool":
        return "Look up item 7 with the inventory tool and tell me what it answers.", context, 1
    # Codex cuts a command's output at 10,000 tokens, so no file is larger than 8,000. Codex is told of a window four times
    # the real one, so it is the server's refusal that makes it compact, not its own arithmetic.
    size = min(context // 4, 8000)
    for n in range(1, files(context) + 1):
        lines = [f"{i} the quick brown fox jumps over the lazy dog" for i in range(size // 12)]
        (work / f"part{n}.txt").write_text("\n".join([*lines, f"The word of part {n} is word{n * 37}."]) + "\n")
    return (f"Read part1.txt to part{files(context)}.txt completely, with one `cat` command for each file, one after another. "
            "The last line of each gives a word. List the words."), 4 * context, 4


def files(context: int) -> int:
    """Enough to pass the window by half."""
    return -(-3 * context // (2 * min(context // 4, 8000)))


def passed(case: str, work: Path, context: int, items: list[dict[str, Any]], compacted: int, answer: str,
           server: dict[str, int]) -> bool:
    """From the files, Codex's record of what ran, and the server's counts; not from what the model says it did."""
    if case == "edit":
        check = subprocess.run(
            [sys.executable, "-c", "from prices import total; assert (total([2, 3]), total([])) == (5, 0)"],
            cwd=work, capture_output=True, timeout=30)
        ran = any(i["type"] == "command_execution" and "check.py" in i["command"] and i["exit_code"] == 0
                  and "prices are right" in i["aggregated_output"] for i in items)
        return check.returncode == 0 and ran and (work / "check.py").read_text() == CHECK
    if case == "tool":
        return any(i["type"] == "mcp_tool_call" and i["tool"] == LONG_TOOL and i["status"] == "completed"
                   and "in stock" in json.dumps(i["result"]) for i in items)
    return (compacted >= 1 and any(server.get(f"error responses {code}", 0) >= 1 for code in TOO_LONG)
            and any(re.search(rf"\bword{n * 37}\b", answer) for n in range(1, files(context) + 1)))


def start(command: list[str], env: dict[str, str], work: Path, timeout: float) -> tuple[int | str, str, str]:
    """Codex is a script that starts a second program, so a late one is stopped with everything it started."""
    client = subprocess.Popen(command, env=env, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        written, complaint = client.communicate(timeout=timeout)
        return client.returncode, written, complaint
    except subprocess.TimeoutExpired:
        os.killpg(client.pid, signal.SIGKILL)
        return ("timed out", *client.communicate())


def records(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def run(case: str, args: argparse.Namespace) -> bool:
    with tempfile.TemporaryDirectory() as root:
        home, work, settings = (Path(root) / n for n in ("home", "work", "settings"))
        for folder in (home, work, settings):
            folder.mkdir()
        prompt, window, turns = prepare(case, work, args.context)
        (Path(root) / "tool_server.py").write_text(TOOL_SERVER)
        entry = json.loads(CATALOG.read_text())["models"][0] | {"slug": args.model, "context_window": window}
        (Path(root) / "catalog.json").write_text(json.dumps({"models": [entry]}))
        # The settings of the manual page, and a tool server whose tool needs nobody's approval. A JSON string is also TOML.
        (settings / "config.toml").write_text(
            f'model = {json.dumps(args.model)}\nmodel_provider = "miserver"\nweb_search = "disabled"\n'
            f'approval_policy = "never"\nmodel_catalog_json = "{root}/catalog.json"\n'
            f'[model_providers.miserver]\nname = "miServer"\nbase_url = "{args.server}/v1"\nwire_api = "responses"\n'
            '[analytics]\nenabled = false\n[features]\nplugins = false\n'
            f'[mcp_servers.inventory]\ncommand = "{sys.executable}"\nargs = ["{root}/tool_server.py"]\n'
            'default_tools_approval_mode = "approve"\n')
        env = {"PATH": os.environ["PATH"], "HOME": str(home), "CODEX_HOME": str(settings)}
        if args.offline:
            env |= {"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
                    "NO_PROXY": urlsplit(args.server).hostname or ""}
        before, began = by_key(counts(args.server)), time.monotonic()
        events: list[dict[str, Any]] = []
        exits: list[int | str] = []
        complaint = ""
        # A refusal for length ends the turn. Going on is what its user would do, and it is when Codex compacts.
        while len(exits) < turns and (not exits or exits[-1] == 1):
            first = not exits
            status, written, complaint = start(
                [args.codex, "exec", "--json", "--skip-git-repo-check", "--sandbox", args.sandbox,
                 *([prompt] if first else ["resume", "--last", GO_ON])], env, work, args.timeout)
            exits.append(status)
            events += records(written)
        took, after = time.monotonic() - began, by_key(counts(args.server))
        kept = [r for f in settings.glob("sessions/**/*.jsonl") for r in records(f.read_text())]
        reasoning = [r["payload"] for r in kept if r["type"] == "response_item" and r["payload"]["type"] == "reasoning"]
        compacted = sum(r["type"] == "compacted" for r in kept)
        items = [e["item"] for e in events if e["type"] == "item.completed"]
        answer = next((i["text"] for i in reversed(items) if i["type"] == "agent_message"), "")
        server = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
        ok = exits[-1] == 0 and passed(case, work, args.context, items, compacted, answer, server)
    calls = [i.get("command") or i.get("tool") or i["type"] for i in items if i["type"] not in ("agent_message", "reasoning")]
    print(json.dumps({
        "case": case, "pass": ok, "exits": exits, "seconds": round(took, 1), "offline": args.offline, "sandbox": args.sandbox,
        "calls": [c[:200] for c in calls], "compacted": compacted, "reasoning_items": len(reasoning),
        "reasoning_characters": sum(len(c.get("text", "")) for r in reasoning for c in r.get("content") or []),
        "errors": [e.get("message") or e["error"]["message"] for e in events if e["type"] in ("error", "turn.failed")],
        "server": server, "answer": answer[-400:], "complaint": complaint[-800:]}, indent=1), flush=True)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, required=True, help="the loaded model's context length, in tokens")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--sandbox", default="workspace-write", choices=("workspace-write", "danger-full-access"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for each turn")
    args = parser.parse_args()
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")
    args.server = args.server.rstrip("/")
    try:
        counts(args.server)
    except (OSError, ValueError, KeyError) as problem:
        print(f"No counts from {args.server}/api/agent-endpoints/status: {problem}", file=sys.stderr)
        return 2
    return 0 if all([run(case, args) for case in args.cases or CASES]) else 1


if __name__ == "__main__":
    sys.exit(main())
