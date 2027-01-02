#!/usr/bin/env python3
"""Record what Claude Code and Codex really send, for `tests/fixtures/agents/` (057 task 0.4).

Each client runs once against a scripted stand-in on 127.0.0.1, with an empty home folder, an empty settings
folder and a dummy key. No model runs, and miServer is not involved. Run it again when a client's version
changes: the version is in each file name.

    python3 tests/support/record_agent_clients.py --claude claude --codex codex --out tests/fixtures/agents [CASE ...]

Nothing is saved as it was sent. `scrub` keeps the shape of a request and the words that decide behaviour
(types, roles, names, schema keywords) and replaces every other text with `text:<length>`, so no prompt, path,
id or address can reach the repository. It works from a list of what to KEEP: a field a later version adds is
replaced until someone reads it. `tests/unit/test_agent_recordings.py` checks the saved files.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: A stand-in tool server whose tool has a name longer than the 64 characters miServer's chat allows.
LONG_TOOL = "look_up_the_current_state_of_one_item_in_the_example_inventory_by_its_id"
TOOL_SERVER = '''
import json, sys
TOOL = {"name": %r, "description": "Look up one item", "inputSchema": {"type": "object",
        "properties": {"item": {"type": "string"}}, "required": ["item"]}}
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    r = {"initialize": {"protocolVersion": m.get("params", {}).get("protocolVersion", "2025-06-18"),
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "inventory", "version": "1"}},
         "tools/list": {"tools": [TOOL]},
         "tools/call": {"content": [{"type": "text", "text": "in stock"}]}}.get(m["method"], {})
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
''' % LONG_TOOL

CLAUDE_LONG = f"mcp__inventory__{LONG_TOOL}"
#: case -> (client, the calls the stand-in model makes in order, extra environment)
CASES: dict[str, tuple[str, list[dict[str, Any]], dict[str, str]]] = {
    "claude-code_default": ("claude", [
        {"name": "Bash", "input": {"command": "echo hi", "description": "say hi"}}], {}),
    "claude-code_all-tools": ("claude", [
        {"name": "Bash", "input": {"command": "echo hi", "description": "say hi"}},
        {"name": CLAUDE_LONG, "input": {"item": "7"}},
    ], {"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}),
    "claude-code_tool-search": ("claude", [
        {"name": "ToolSearch", "input": {"query": f"select:{CLAUDE_LONG}", "max_results": 5}},
        {"name": CLAUDE_LONG, "input": {"item": "7"}},
    ], {"ENABLE_TOOL_SEARCH": "true"}),
    "codex_default": ("codex", [
        {"name": "exec_command", "input": {"cmd": "echo hi"}},
        {"name": LONG_TOOL, "namespace": "mcp__inventory", "input": {"item": "7"}},
    ], {}),
    # 059 task 0.3. Each of these starts Codex with the catalog file the manual publishes.
    "codex_catalog": ("codex", [
        {"name": "exec_command", "input": {"cmd": "echo hi"}},
        {"name": LONG_TOOL, "namespace": "mcp__inventory", "input": {"item": "7"}},
    ], {}),
    "codex_reasoning": ("codex", [{"name": "exec_command", "input": {"cmd": "echo hi"}}] * 2, {}),
    "codex_server-field": ("codex", [{"name": "exec_command", "input": {"cmd": "echo hi"}}], {}),
    "codex_image": ("codex", [{"name": "view_image", "input": {"path": "red.png"}}], {}),
    "codex_compaction": ("codex", [{"name": "exec_command", "input": {"cmd": "echo hi"}}], {}),
}

#: What a Codex case changes. `catalog`: keys set in the published file's entry. `readable`: reasoning as
#: `reasoning_text`, with no encrypted part. `added`: fields added to the final response. `tokens`: the input tokens
#: reported with the first answer. `image`: the user's message carries a picture.
CATALOG = Path(__file__).resolve().parents[2] / "manual" / "static" / "codex-model-catalog.json"
WINDOW = 65536
CODEX: dict[str, dict[str, Any]] = {
    "codex_catalog": {"catalog": {}},
    "codex_reasoning": {"catalog": {}, "readable": True},
    "codex_server-field": {"catalog": {}, "added": {"miserver": {"steering": {"active": False}, "probes": []}}},
    # The published entry declares a text-only model, and then Codex sends no image. This one does not declare it.
    "codex_image": {"catalog": {"input_modalities": ["text", "image"]}, "image": True},
    "codex_compaction": {"catalog": {}, "tokens": WINDOW},
}
#: 1 x 1 pixel, red.
PICTURE = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


# ---------------------------------------------------------------------------------------------
# Scrubbing
# ---------------------------------------------------------------------------------------------

#: Keys whose string values decide behaviour and are kept, wherever they appear outside a schema.
KEEP = {"type", "role", "name", "namespace", "tool_choice", "display", "effort", "summary", "status", "ttl",
        "include", "tool_name", "keep", "verbosity", "format", "syntax"}
IDS = {"id", "call_id", "tool_use_id", "tool_call_id"}
#: Schema keywords that hold text for people. Every other schema keyword is kept whole.
SCHEMA_TEXT = {"description", "title", "default", "examples", "$comment"}
SCHEMAS = {"input_schema", "parameters"}
_SAFE = re.compile(r"[A-Za-z0-9_.:*/\- ]{1,160}")


def _text(value: str) -> str:
    return f"text:{len(value)}"


def _schema(node: Any, *, names: bool = False) -> Any:
    if isinstance(node, dict):
        return {k: (_text(v) if isinstance(v, str) else None)
                if k in SCHEMA_TEXT and not names else _schema(v, names=k in ("properties", "$defs") and not names)
                for k, v in node.items()}
    return [_schema(v) for v in node] if isinstance(node, list) else node


def scrub(value: Any, ids: dict[str, str], key: str = "") -> Any:
    if key in SCHEMAS and isinstance(value, dict):
        return _schema(value)
    if key in ("input", "arguments") and not isinstance(value, list):
        return value  # the stand-in model wrote these
    if isinstance(value, dict):
        return {k: scrub(v, ids, k) for k, v in value.items()}
    if isinstance(value, list):
        # An object in a list is not the value of the list's key: Codex's conversation is a list named `input`.
        return [scrub(v, ids, "" if isinstance(v, dict) else key) for v in value]
    if not isinstance(value, str):
        return value
    if key in IDS:
        return ids.setdefault(value, f"id_{len(ids) + 1}")
    return value if key in KEEP and _SAFE.fullmatch(value) else _text(value)


# ---------------------------------------------------------------------------------------------
# The stand-in model
# ---------------------------------------------------------------------------------------------


def _messages_events(step: dict[str, Any] | None, n: int) -> list[dict[str, Any]]:
    if step is None:
        block, delta, stop = {"type": "text", "text": ""}, {"type": "text_delta", "text": "done"}, "end_turn"
    else:
        block = {"type": "tool_use", "id": f"toolu_{n}", "name": step["name"], "input": {}}
        delta, stop = {"type": "input_json_delta", "partial_json": json.dumps(step["input"])}, "tool_use"
    usage = {"input_tokens": 10, "output_tokens": 5}
    return [
        {"type": "message_start", "message": {"id": f"msg_{n}", "type": "message", "role": "assistant",
                                              "model": "local-model", "content": [], "stop_reason": None,
                                              "stop_sequence": None, "usage": usage}},
        # A thinking block first, so that the next request shows how the client sends one back.
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "",
                                                                      "signature": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": block},
        {"type": "content_block_delta", "index": 1, "delta": delta},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage},
        {"type": "message_stop"},
    ]


def _responses_events(step: dict[str, Any] | None, n: int, options: dict[str, Any]) -> list[dict[str, Any]]:
    reasoning: dict[str, Any] = {"type": "reasoning", "id": f"rs_{n}",
                                 "summary": [{"type": "summary_text", "text": "hm"}]}
    if options.get("readable"):
        reasoning |= {"summary": [], "content": [{"type": "reasoning_text", "text": "hm"}], "encrypted_content": None}
    if step is None:
        item: dict[str, Any] = {"type": "message", "id": f"msg_{n}", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": "done", "annotations": []}]}
    else:
        item = {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "name": step["name"],
                "arguments": json.dumps(step["input"]), "status": "completed"}
        if "namespace" in step:
            item["namespace"] = step["namespace"]
    tokens = options.get("tokens", 10) if n == 1 else 10
    response = {"id": f"resp_{n}", "object": "response", "status": "completed", "model": "local-model",
                "output": [reasoning, item],
                "usage": {"input_tokens": tokens, "output_tokens": 5, "total_tokens": tokens + 5},
                **options.get("added", {})}
    return [{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
            {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
            {"type": "response.output_item.done", "output_index": 1, "item": item},
            {"type": "response.completed", "response": response}]


def stand_in(steps: list[dict[str, Any]], seen: list[dict[str, Any]],
             options: dict[str, Any] | None = None) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def _refuse(self) -> None:
            self.send_response(404)
            self.send_header("content-length", "0")
            self.end_headers()

        do_GET = do_HEAD = _refuse

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
            path = self.path.split("?")[0]
            if path not in ("/v1/messages", "/v1/responses"):
                return self._refuse()
            beta = [v for v in (self.headers.get("anthropic-beta") or "").split(",") if v]
            seen.append({"path": self.path, "anthropic-version": self.headers.get("anthropic-version"),
                         "anthropic-beta": beta, "body": body})
            text = json.dumps(body.get("messages") or body.get("input"))
            done = text.count('"type": "tool_result"') + text.count('"type": "function_call_output"')
            step = steps[done] if done < len(steps) else None
            if path == "/v1/messages":
                events = _messages_events(step, len(seen))
            else:
                # Compaction takes the tool results out of the conversation, and its own request offers no tools.
                if options and "tokens" in options and len(seen) > 1:
                    step = None
                events = _responses_events(step, len(seen), options or {})
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("connection", "close")
            self.end_headers()
            for event in events:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------------------------------------------------------------------------------------------
# Running a client
# ---------------------------------------------------------------------------------------------


def record(case: str, binary: str) -> list[dict[str, Any]]:
    client, steps, extra = CASES[case]
    seen: list[dict[str, Any]] = []
    options = CODEX.get(case, {})
    server = stand_in(steps, seen, options)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    with tempfile.TemporaryDirectory() as root:
        for name in ("home", "work", "settings"):
            (Path(root) / name).mkdir()
        tool_server = Path(root) / "tool_server.py"
        tool_server.write_text(TOOL_SERVER)
        env = {"PATH": os.environ["PATH"], "HOME": f"{root}/home", **extra}
        if client == "claude":
            servers = Path(root) / "servers.json"
            servers.write_text(json.dumps({"mcpServers": {"inventory": {
                "command": sys.executable, "args": [str(tool_server)]}}}))
            env |= {"CLAUDE_CONFIG_DIR": f"{root}/settings", "ANTHROPIC_BASE_URL": url,
                    "ANTHROPIC_AUTH_TOKEN": "dummy", "ANTHROPIC_MODEL": "local-model",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
            command = [binary, "-p", "run echo", "--strict-mcp-config", "--mcp-config", str(servers),
                       "--allowedTools", f"Bash,ToolSearch,{CLAUDE_LONG}"]
        else:
            catalog = ""
            if "catalog" in options:
                entry = json.loads(CATALOG.read_text())["models"][0]
                entry |= {"slug": "local-model", "context_window": WINDOW, **options["catalog"]}
                (Path(root) / "catalog.json").write_text(json.dumps({"models": [entry]}))
                catalog = f'model_catalog_json = "{root}/catalog.json"\n'
            (Path(root) / "work" / "red.png").write_bytes(PICTURE)
            (Path(root) / "settings" / "config.toml").write_text(
                f'{catalog}model = "local-model"\nmodel_provider = "local"\nweb_search = "disabled"\n'
                f'[model_providers.local]\nname = "local"\nbase_url = "{url}/v1"\nwire_api = "responses"\n'
                'env_key = "RECORDER_KEY"\n'
                f'[mcp_servers.inventory]\ncommand = "{sys.executable}"\nargs = ["{tool_server}"]\n')
            # Codex also calls github.com and chatgpt.com by itself. A proxy that is not there keeps all of it on this machine.
            env |= {"CODEX_HOME": f"{root}/settings", "RECORDER_KEY": "dummy", "NO_PROXY": "127.0.0.1",
                    "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"}
            command = [binary, "exec", "--skip-git-repo-check",
                       *(["-i", "red.png", "--"] if options.get("image") else []), "run echo"]
        ran = subprocess.run(command, env=env, cwd=f"{root}/work", stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=120)
    server.shutdown()
    print(f"{case}: exit {ran.returncode}, {len(seen)} requests, answer {ran.stdout.strip()[-60:]!r}")
    if ran.returncode or len(seen) <= len(steps) or "Model metadata" in ran.stderr and "catalog" in options:
        print(ran.stderr[-1500:], file=sys.stderr)
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help="all, when none is named: " + ", ".join(CASES))
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")
    for case in args.cases or CASES:
        client = CASES[case][0]
        binary = getattr(args, client)
        found = re.search(r"\d+\.\d+\.\d+", subprocess.run([binary, "--version"], capture_output=True, text=True).stdout)
        ids: dict[str, str] = {}
        requests = [{**r, "body": scrub(r["body"], ids)} for r in record(case, binary)]
        name, _, rest = case.partition("_")
        path = args.out / f"{name}-{found.group() if found else 'unknown'}_{rest}.json"
        path.write_text(json.dumps(requests, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
