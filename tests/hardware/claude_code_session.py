"""Drives the real Claude Code client against a running miServer (058 tasks 9.1 to 9.7).

    python tests/hardware/claude_code_session.py --server http://HOST:8000 --model NAME --context TOKENS [CASE ...]

Cases (all, when none is named):
  edit      read a file, edit it, run a command and finish; the file on disk must be right
  search    find one tool of an MCP server through tool search, and call it
  overflow  read more than the window holds; the server refuses, the client compacts and goes on

It loads nothing: the model must be loaded already, and only its name is sent. The client gets an empty home and its own
settings, so the caller's Claude Code is not read or changed. `--offline` gives the client a proxy that refuses every
connection but the one to miServer. That stops a client that honours proxies, which this one does; it is not a firewall.

Each case prints one JSON record: the tools called, the turns, the server's own counts for the session and the verdict. Read
`requests` against `turns`: a surplus is either a background request of the client or a hidden retry. The counts are the
server's, so nothing else may use the coding-agent addresses meanwhile. With this output form the client asks for its
reasoning text (`display: updates`); in its ordinary form it asks for none (`omitted`). Exit status 1: a case failed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.support.record_agent_clients import CLAUDE_LONG, TOOL_SERVER  # noqa: E402

CASES = ("edit", "search", "overflow")
FILES = 8
CHECK = "from prices import total\nassert total([2, 3]) == 5\nprint('prices are right')\n"


def prepare(case: str, work: Path, context: int) -> tuple[str, dict[str, str]]:
    """Writes the case's files. Returns the prompt and extra settings."""
    if case == "edit":
        (work / "prices.py").write_text("def total(prices):\n    return sum(prices) - 1\n")
        (work / "check.py").write_text(CHECK)
        return ("Read prices.py. total() must return the plain sum of the prices, and it does not. Correct the file, run "
                "`python3 check.py`, and tell me what it printed."), {}
    if case == "search":
        return "Look up item 7 with the inventory tool and tell me whether it is in stock.", {"ENABLE_TOOL_SEARCH": "true"}
    # About a quarter of the window in each file. The client is told of a window four times the real one, so it is the
    # server's refusal that makes it compact, not its own arithmetic.
    for n in range(1, FILES + 1):
        lines = [f"{i} the quick brown fox jumps over the lazy dog" for i in range(context // 4 // 12)]
        (work / f"part{n}.txt").write_text("\n".join([*lines, f"The word of part {n} is word{n * 37}."]) + "\n")
    return (f"Read part1.txt to part{FILES}.txt, one after another, each one completely. The last line of each gives a word. "
            "List the words."), {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(4 * context)}


def passed(case: str, work: Path, tools: list[str], compacted: int, answer: str, server: dict[str, int]) -> bool:
    """From what this script knows, not from what the model could have changed."""
    if case == "edit":
        check = subprocess.run(
            [sys.executable, "-c", "from prices import total; assert (total([2, 3]), total([])) == (5, 0)"],
            cwd=work, capture_output=True, timeout=30)
        return check.returncode == 0 and "Bash" in tools and (work / "check.py").read_text() == CHECK
    if case == "search":
        return CLAUDE_LONG in tools and "ToolSearch" in tools and "stock" in answer.lower()
    return (compacted >= 1 and server.get("error messages agent_prompt_too_long", 0) >= 1
            and any(f"word{n * 37}" in answer for n in range(1, FILES + 1)))


def counts(server: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{server}/api/agent-endpoints/status", timeout=10) as answer:
        return json.load(answer)["data"]


def by_key(status: dict[str, Any]) -> dict[str, int]:
    out = {f"mismatch {m['tool']} {m['keyword']}": m["count"] for m in status["mismatches"]}
    for e in status["endpoints"]:
        out[f"requests {e['endpoint']}"] = e["requests"]
        out |= {f"error {e['endpoint']} {code}": n for code, n in e["errors"].items()}
    return out | {f"prompt tokens {k}": v or 0 for k, v in status["prompt_tokens"].items()}


def run(case: str, args: argparse.Namespace) -> bool:
    with tempfile.TemporaryDirectory() as root:
        home, work, settings = (Path(root) / n for n in ("home", "work", "settings"))
        for folder in (home, work, settings):
            folder.mkdir()
        prompt, extra = prepare(case, work, args.context)
        (Path(root) / "tool_server.py").write_text(TOOL_SERVER)
        servers = Path(root) / "servers.json"
        servers.write_text(json.dumps({"mcpServers": {"inventory": {
            "command": sys.executable, "args": [f"{root}/tool_server.py"]}}}))
        env = {"PATH": os.environ["PATH"], "HOME": str(home), "CLAUDE_CONFIG_DIR": str(settings),
               "ANTHROPIC_BASE_URL": args.server, "ANTHROPIC_AUTH_TOKEN": "any-text", "ANTHROPIC_MODEL": args.model,
               "ANTHROPIC_DEFAULT_HAIKU_MODEL": args.model, "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(args.context),
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", **extra}
        if args.offline:
            env |= {"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
                    "NO_PROXY": urlsplit(args.server).hostname or ""}
        before, start = by_key(counts(args.server)), time.monotonic()
        try:
            ran = subprocess.run(
                [args.claude, "-p", prompt, "--output-format", "stream-json", "--verbose", "--strict-mcp-config",
                 "--mcp-config", str(servers), "--allowedTools", f"Read,Edit,Write,Bash(python3 check.py),ToolSearch,{CLAUDE_LONG}"],
                env=env, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=args.timeout)
            status, written, complaint = ran.returncode, ran.stdout, ran.stderr
        except subprocess.TimeoutExpired as late:
            status, written, complaint = "timed out", (late.stdout or b"").decode(errors="replace"), ""
        took, after = time.monotonic() - start, by_key(counts(args.server))
        events = [json.loads(line) for line in written.splitlines() if line.startswith("{")]
        said = {e["message"]["id"]: e["message"] for e in events if e.get("type") == "assistant"}
        blocks = [b for e in events if e.get("type") == "assistant" for b in e["message"]["content"]]
        tools = [b["name"] for b in blocks if b["type"] == "tool_use"]
        compacted = sum(e.get("subtype") == "compact_boundary" for e in events)
        answer = next((e.get("result") or "" for e in reversed(events) if e.get("type") == "result"), "")
        server = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
        ok = status == 0 and passed(case, work, tools, compacted, answer, server)
    print(json.dumps({
        "case": case, "pass": ok, "exit": status, "seconds": round(took, 1), "offline": args.offline, "turns": len(said),
        "tools": tools, "compacted": compacted, "thinking_blocks": sum(b["type"] == "thinking" for b in blocks),
        "thinking_characters": sum(len(b.get("thinking", "")) for b in blocks if b["type"] == "thinking"),
        "server": server,
        "answer": answer[-400:], "complaint": complaint[-800:]}, indent=1), flush=True)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, required=True, help="the loaded model's context length, in tokens")
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for each case")
    args = parser.parse_args()
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")
    args.server = args.server.rstrip("/")
    return 0 if all([run(case, args) for case in args.cases or CASES]) else 1


if __name__ == "__main__":
    sys.exit(main())
