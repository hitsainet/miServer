#!/usr/bin/env python3
"""The J-Lens acceptance harness (ENH-016 046 IC-046-18, FTASKS 9.9; run for 13.3 and 13.4). NOT run by the unit suite.

Run by the operator or an agent in an operator-approved GPU window, against a miServer with push 046-1 live. Every
call is the OPERATOR's (no agent header), so the gated routes run at once and record the operator's own approval:

    python tests/hardware/jlens_acceptance.py --base http://k8s-miserver.hitsai.local \\
        --model Llama-3.1-8B-Instruct --node-idle-checked-by "<who>, <ET time>, <how>" \\
        --section mount --section readout \\
        --hub-repo <org>/<lenses> --hub-path <slug> [--revision <rev>] \\
        --override watch --override-reason "BR-028 step 1, ungated 4-layer lens (D8, D45)" \\
        --prompt "<the semantic case's prompt>" --workbench-readout wb_readout.json [--unload-check]

Sections (`--section`, repeatable): `mount` (import, validation per class, gate, overrides, mount with SEMANTIC and
ROUND_TRIP, placement per card UUID; then revoke, unmount and the card memory returned; `--unload-check`: unload the
model with a lens mounted, then reload the recorded model) and `readout` (a readout of `--prompt`, and its top-n
overlap with miWorkbench's readout of the same prompt). `all` is every section built. `watchlist` (047) and `profile`
(048) are added by those features; asked for now, the harness refuses before any call.

**The window comes first** and is read-only: `cutover_checks.preflight` (no download, load, executing approval,
non-terminal batch, lease or attached trainer; a request in flight blocks here, where it only warns at a cutover), the
resident model is `--model` (recorded with its id and served identity, so it can be reloaded), and the operator's
record that no GPU or weight-space programming (WSP) job runs on the node (`--node-idle-checked-by`; miServer cannot
see miForge's or miWorkbench's work). Any FAIL stops the run before a write.

**The record** (`--out`, default `$HWTEST_OUT`): one JSON file, times in US Eastern (ET), the card UUIDs and their
memory before and after, the model and its served identity, the lens's SHA-256, and one entry per step with a pass or
a recorded deviation. A failed step is recorded and the run goes on where it can; *not run* is never a pass. Exit 0
only when every step passed; 1 otherwise; 2 on a usage error.

`--cards-from status` reads the cards from the lens's `placed` (the unit tests' fake server has no GPU); the default,
`nvidia-smi`, reads every card in the pod by UUID.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cutover_checks as cc  # noqa: E402
import hw_common  # noqa: E402

BUILT_SECTIONS = ("mount", "readout")
#: Sections their own features add (IC-046-18): asked for before they exist, the harness refuses.
LATER_SECTIONS = {"watchlist": "047", "profile": "048"}
IMPORT_CLASSES = ("STRUCTURAL", "NAMING", "ENVELOPE")
MOUNT_CLASSES = ("ACCEPTANCE", "ROUND_TRIP")  # SEMANTIC informational since readout cases v2
USE_CLASSES = ("watch", "intervene")
ET = ZoneInfo("America/New_York")


class UsageError(Exception):
    pass


# ── arguments ──────────────────────────────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="jlens_acceptance.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True, help="miServer base URL")
    p.add_argument("--section", action="append", required=True,
                   choices=[*BUILT_SECTIONS, *LATER_SECTIONS, "all"])
    p.add_argument("--model", required=True, help="the model that must be resident (its name in /api/models)")
    p.add_argument("--node-idle-checked-by", required=True,
                   help="who checked that no GPU or WSP job runs on the node, when (ET) and how")
    src = p.add_argument_group("import source (mount; exactly one)")
    src.add_argument("--hub-repo")
    src.add_argument("--hub-path", help="the lens directory or file in the Hub repository")
    src.add_argument("--revision")
    src.add_argument("--handoff", type=Path, help="a miworkbench.jlens-handoff/v1 document")
    src.add_argument("--local-path", help="a directory under the server's JLENS_ROOT")
    p.add_argument("--lens-id", help="readout only: an already mounted lens")
    p.add_argument("--expect-gate", choices=["go", "go_at_larger_scale", "no_go", "ungated"])
    p.add_argument("--override", action="append", default=[], choices=USE_CLASSES)
    p.add_argument("--override-reason")
    p.add_argument("--no-place-all", dest="place_all", action="store_false")
    p.add_argument("--prompt", help="readout: the text to read (the semantic case's prompt)")
    p.add_argument("--layers", type=int, nargs="*")
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument("--workbench-readout", type=Path,
                   help="miWorkbench's readout of the same prompt: its answer JSON, or {\"layers\": {L: [tokens]}}")
    p.add_argument("--unload-check", action="store_true",
                   help="unload the model with the lens mounted, then reload the recorded model")
    p.add_argument("--cards-from", choices=["nvidia-smi", "status"], default="nvidia-smi")
    p.add_argument("--out", type=Path, default=hw_common.OUT)
    p.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for an import, a load or an unload")
    args = p.parse_args(argv)
    sections = set()
    for s in args.section:
        if s in LATER_SECTIONS:
            raise UsageError(f"section {s!r} is added by miServer {LATER_SECTIONS[s]}; not built yet")
        sections |= set(BUILT_SECTIONS) if s == "all" else {s}
    args.sections = [s for s in BUILT_SECTIONS if s in sections]
    sources = [n for n, v in (("hub", args.hub_repo), ("handoff", args.handoff), ("local", args.local_path)) if v]
    if "mount" in args.sections:
        if len(sources) != 1:
            raise UsageError(f"mount needs exactly one import source (--hub-repo, --handoff or --local-path), got {sources}")
        if args.hub_repo and not args.hub_path:
            raise UsageError("--hub-repo needs --hub-path")
        if args.lens_id:
            raise UsageError("--lens-id is for a readout of an already mounted lens; mount imports its own")
        if args.override and not args.override_reason:
            raise UsageError("--override needs --override-reason")
    elif not args.lens_id:
        raise UsageError("readout without mount needs --lens-id (a mounted lens)")
    if "readout" in args.sections and not args.prompt:
        raise UsageError("readout needs --prompt")
    if not 1 <= args.top_n <= 64:
        raise UsageError("--top-n is 1 to 64")
    return args


# ── the record ─────────────────────────────────────────────────────────────────────────────────────────────


def now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


class Record:
    """One run's evidence. `step` prints a line and appends; `write` saves the JSON file."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.doc: dict[str, Any] = {
            "kind": "miserver.jlens-acceptance-record/v1", "started_at_et": now_et(), "finished_at_et": None,
            "base": args.base, "sections": args.sections, "code": hw_common.code_identity(),
            "node_idle_checked_by": args.node_idle_checked_by,
            "model": None, "cards_before": {}, "cards_after": {}, "lens": None, "window": [], "steps": []}

    @property
    def passed(self) -> bool:
        return all(s["pass"] for s in self.doc["steps"]) and all(w["status"] != "FAIL" for w in self.doc["window"])

    def step(self, name: str, ok: bool, **facts: Any) -> bool:
        self.doc["steps"].append({"step": name, "pass": bool(ok), "at_et": now_et(), **facts})
        print(f"{'PASS' if ok else 'FAIL'} {name} {json.dumps(facts, default=str)[:400]}", flush=True)
        return bool(ok)

    def write(self, out: Path) -> Path:
        self.doc["finished_at_et"] = now_et()
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ET).strftime("%Y%m%d-%H%M%S")
        path = out / f"jlens_acceptance_{stamp}.json"
        path.write_text(json.dumps(self.doc, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"record: {path}", flush=True)
        return path


# ── HTTP ───────────────────────────────────────────────────────────────────────────────────────────────────


class Server:
    """The operator's calls: no agent header, so a gated route runs at once and records the operator's approval."""

    def __init__(self, base: str, client: httpx.Client | None = None) -> None:
        self.base = base.rstrip("/")
        self.c = client or httpx.Client(timeout=600.0)

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        r = self.c.request(method, f"{self.base}{path}", json=body)
        try:
            j = r.json()
        except ValueError:
            j = {"_text": r.text[:300]}
        return r.status_code, j

    def data(self, method: str, path: str, body: Any = None) -> Any:
        status, j = self.call(method, path, body)
        if status >= 300 or not isinstance(j, dict) or j.get("success") is not True:
            raise RuntimeError(f"{method} {path} -> {status}: {json.dumps(j)[:400]}")
        return j["data"]


def refusal(j: Any) -> dict[str, Any]:
    err = (j or {}).get("error") if isinstance(j, dict) else None
    return {"code": (err or {}).get("code"), "details": (err or {}).get("details")}


#: Seconds between polls (the unit tests set 0).
POLL_S = 2.0


def wait_for(fn: Callable[[], Any], done: Callable[[Any], bool], timeout: float) -> Any:
    t0 = time.monotonic()
    while True:
        value = fn()
        if done(value) or time.monotonic() - t0 > timeout:
            return value
        time.sleep(POLL_S)


# ── the window (read-only) ─────────────────────────────────────────────────────────────────────────────────


def check_resident(health: dict[str, Any], expected: str) -> cc.Result:
    name = health.get("model_name") if health.get("model_loaded") else None
    if name != expected:
        return cc.Result("FAIL", "resident_model", f"resident {name!r}, expected {expected!r}")
    return cc.Result("PASS", "resident_model", f"{name} resident")


def window(server: Server, args: argparse.Namespace, rec: Record) -> bool:
    results = []
    for r in cc.preflight(server.c, server.base):
        # A GPU window: a request in flight would share the card with the measurement.
        results.append(cc.Result("FAIL", r.check, r.detail) if (r.check == "inference" and r.status == "WARN") else r)
    try:
        health = cc._get(server.c, f"{server.base}/api/health/detailed")
        results.append(check_resident(health, args.model))
        models = server.data("GET", "/api/models")
        row = next((m for m in models if m.get("name") == args.model), None)
        weights = server.data("GET", "/api/weights/status")
        rec.doc["model"] = {"name": args.model, "id": (row or {}).get("id"),
                            "served_identity": weights.get("served_identity")}
        if weights.get("served_identity") is None:
            results.append(cc.Result("FAIL", "served_identity", "GET /api/weights/status has no served_identity"))
    except (cc.Unreadable, RuntimeError) as exc:
        results.append(cc.Result("FAIL", "resident_model", f"unreadable: {exc}"))
    results.append(cc.Result("PASS" if args.node_idle_checked_by.strip() else "FAIL", "node_idle",
                             args.node_idle_checked_by.strip() or "no record that the node is idle"))
    for r in results:
        print(r.line(), flush=True)
    rec.doc["window"] = [{"status": r.status, "check": r.check, "detail": r.detail} for r in results]
    return all(r.status != "FAIL" for r in results)


# ── cards ──────────────────────────────────────────────────────────────────────────────────────────────────


def read_cards(args: argparse.Namespace, server: Server, lens_id: str | None) -> dict[str, Any]:
    """`{card UUID: MiB}`: used memory per card (`nvidia-smi`), or the lens's placed MiB per card (`status`)."""
    if args.cards_from == "nvidia-smi":
        return dict(hw_common.card_memory_used_mib())
    if lens_id is None:
        return {}
    lens = lens_status(server, lens_id) or {}
    return {card: entry.get("mb") for card, entry in (lens.get("placed") or {}).items()}


def lens_status(server: Server, lens_id: str) -> dict[str, Any] | None:
    return next((x for x in server.data("GET", "/api/jlens/status")["lenses"] if x["lens_id"] == lens_id), None)


# ── sections ───────────────────────────────────────────────────────────────────────────────────────────────


def import_body(args: argparse.Namespace) -> dict[str, Any]:
    if args.hub_repo:
        return {"hub": {"repo_id": args.hub_repo, "path_in_repo": args.hub_path,
                        **({"revision": args.revision} if args.revision else {})}}
    if args.handoff:
        return {"handoff": json.loads(args.handoff.read_text(encoding="utf-8"))}
    return {"local_path": args.local_path}


def mount_section(server: Server, args: argparse.Namespace, rec: Record) -> str | None:
    """Import, validation, gate, overrides, mount. Returns the lens id when it is mounted."""
    status, j = server.call("POST", "/api/jlens/lenses/import", import_body(args))
    if status != 200:
        rec.step("import", False, http=status, **refusal(j))
        return None
    lens = j["data"]
    lens = wait_for(lambda: server.data("GET", f"/api/jlens/lenses/{lens['id']}"),
                    lambda x: x["import_status"] != "importing", args.timeout)
    rec.doc["lens"] = {k: lens.get(k) for k in ("id", "slug", "lens_sha256", "workbench_lens_sha256", "source",
                                                "model_id", "fitted_layers", "file_dtype", "size_bytes")}
    if not rec.step("import", lens["import_status"] == "imported", import_status=lens["import_status"],
                    import_error=lens.get("import_error"), lens_sha256=lens.get("lens_sha256")):
        return None
    validation = lens.get("validation") or {}
    rec.step("validation_at_import", all((validation.get(c) or {}).get("status") == "pass" for c in IMPORT_CLASSES),
             **{c: validation.get(c) for c in IMPORT_CLASSES})
    rec.step("gate", args.expect_gate in (None, lens["lens_gate"]), lens_gate=lens["lens_gate"],
             lens_gate_note=lens.get("lens_gate_note"), expected=args.expect_gate,
             workbench_override=lens.get("workbench_override"))
    rec.doc["overrides"] = {}
    for use in args.override:
        status, j = server.call("POST", f"/api/jlens/lenses/{lens['id']}/override",
                                {"use_class": use, "reason": args.override_reason})
        if status == 200:
            o = j["data"]
            rec.doc["overrides"][use] = o["id"]
            rec.step(f"override_{use}", str(o.get("approval_id", "")).startswith("apr_"), override_id=o["id"],
                     approval_id=o.get("approval_id"), requested_by=o.get("requested_by"))
        else:
            rec.step(f"override_{use}", False, http=status, **refusal(j))
    rec.doc["cards_before"] = read_cards(args, server, None)
    status, j = server.call("POST", f"/api/jlens/lenses/{lens['id']}/mount", {"place_all": args.place_all})
    if status != 200:
        rec.step("mount", False, http=status, **refusal(j))
        return None
    mounted = j["data"]
    checks = mounted.get("validation") or {}
    st = lens_status(server, lens["id"]) or {}
    rec.step("mount", all((checks.get(c) or {}).get("status") == "pass" for c in MOUNT_CLASSES),
             **{c: checks.get(c) for c in MOUNT_CLASSES}, identity_check=st.get("identity_check"),
             stale=mounted.get("stale"))
    placed = mounted.get("placed") or {}
    want = sorted(lens.get("fitted_layers") or []) if args.place_all else []
    got = sorted(layer for entry in placed.values() for layer in entry.get("layers", []))
    rec.step("placement", got == want, placed=placed, requested=want,
             cards_after_mount=read_cards(args, server, lens["id"]))
    return lens["id"]


def teardown_section(server: Server, args: argparse.Namespace, rec: Record, lens_id: str) -> None:
    """Revoke each override, unmount (the card memory returned), and the unload check."""
    for use, override_id in (rec.doc.get("overrides") or {}).items():
        status, j = server.call("DELETE", f"/api/jlens/lenses/{lens_id}/override/{use}")
        d = j.get("data") if status == 200 else None
        rec.step(f"revoke_{use}", bool(d) and d["override"]["id"] == override_id and d["override"].get("ended_at"),
                 http=status, uses_stopped=(d or {}).get("uses_stopped"), failures=(d or {}).get("failures"),
                 **({} if d else refusal(j)))
    placed_before = (lens_status(server, lens_id) or {}).get("placed") or {}
    cards_mounted = read_cards(args, server, lens_id)
    status, j = server.call("POST", f"/api/jlens/lenses/{lens_id}/unmount")
    st = lens_status(server, lens_id) or {}
    rec.doc["cards_after"] = read_cards(args, server, None)
    released = {card: (cards_mounted.get(card), rec.doc["cards_after"].get(card)) for card in cards_mounted}
    rec.step("unmount", status == 200 and st.get("mounted") is False and not st.get("placed"), http=status,
             uses_stopped=(j.get("data") or {}).get("uses_stopped") if status == 200 else None,
             placed_before=placed_before, card_mib_mounted_then_after=released)
    if args.unload_check:
        unload_check(server, args, rec, lens_id)


def unload_check(server: Server, args: argparse.Namespace, rec: Record, lens_id: str) -> None:
    model_id = (rec.doc.get("model") or {}).get("id")
    status, j = server.call("POST", f"/api/jlens/lenses/{lens_id}/mount", {"place_all": args.place_all})
    if status != 200 or model_id is None:
        rec.step("unload_with_lens_mounted", False, http=status, model_id=model_id, **refusal(j))
        return
    server.data("POST", f"/api/models/{model_id}/unload", {})
    wait_for(lambda: server.data("GET", "/api/models"),
             lambda rows: all(m.get("status") != "loaded" for m in rows if m.get("id") == model_id), args.timeout)
    after = lens_status(server, lens_id) or {}
    server.data("POST", f"/api/models/{model_id}/load", {})
    rows = wait_for(lambda: server.data("GET", "/api/models"),
                    lambda rows: any(m.get("id") == model_id and m.get("status") in ("loaded", "error") for m in rows),
                    args.timeout)
    reloaded = any(m.get("id") == model_id and m.get("status") == "loaded" for m in rows)
    rec.step("unload_with_lens_mounted", after.get("mounted") is False and not after.get("placed") and reloaded,
             lens_mounted_after_unload=after.get("mounted"), placed_after_unload=after.get("placed"),
             model_reloaded=reloaded)


def last_position_tops(answer: dict[str, Any], kind: str = "jacobian") -> dict[int, list[str]]:
    """`{layer: top tokens}` at the last position, from a readout answer (miServer's shape)."""
    layers = answer["meta"]["layers_by_type"][kind]
    result = next(r for r in answer["positions"][-1]["results"] if r["type"] == kind)
    return {int(layer): list(tokens) for layer, tokens in zip(layers, result["top_tokens"], strict=True)}


def workbench_tops(doc: dict[str, Any]) -> dict[int, list[str]]:
    """miWorkbench's readout: its answer (bare or in an `ApiResponse` envelope), or `{"layers": {L: [tokens]}}`."""
    doc = doc["data"] if isinstance(doc.get("data"), dict) else doc
    if "positions" in doc:
        return last_position_tops(doc)
    return {int(layer): list(tokens) for layer, tokens in doc["layers"].items()}


def overlap(ours: dict[int, list[str]], theirs: dict[int, list[str]], n: int) -> dict[int, float]:
    return {layer: len(set(ours[layer][:n]) & set(theirs[layer][:n])) / n for layer in sorted(ours) if layer in theirs}


def readout_section(server: Server, args: argparse.Namespace, rec: Record, lens_id: str) -> None:
    body = {"lens_id": lens_id, "text": args.prompt, "top_n": args.top_n, "types": ["jacobian", "logit"],
            **({"layers": args.layers} if args.layers else {})}
    status, j = server.call("POST", "/api/jlens/readout", body)
    if status != 200:
        rec.step("readout", False, http=status, **refusal(j))
        rec.step("cross_implementation", False, reason="not run: the readout failed")
        return
    a = j["data"]
    shaped = (len(a["positions"]) == a["meta"]["prompt_len"]
              and all(len(r["top_tokens"]) == len(a["meta"]["layers_by_type"][r["type"]])
                      for p in a["positions"] for r in p["results"]))
    ours = last_position_tops(a)
    rec.step("readout", shaped, request_id=a["request_id"], prompt_len=a["meta"]["prompt_len"],
             layers=a["meta"]["layers_by_type"], lens_gate=a["lens_gate"], lens_gate_note=a.get("lens_gate_note"),
             stale=a["stale"], last_position_top_tokens=ours)
    if args.workbench_readout is None:
        rec.step("cross_implementation", False, reason="not run: no --workbench-readout given")
        return
    theirs = workbench_tops(json.loads(args.workbench_readout.read_text(encoding="utf-8")))
    per_layer = overlap(ours, theirs, args.top_n)
    rec.step("cross_implementation", bool(per_layer), top_n=args.top_n, overlap_per_layer=per_layer,
             mean_overlap=(sum(per_layer.values()) / len(per_layer)) if per_layer else None,
             layers_compared=sorted(per_layer))


# ── main ───────────────────────────────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
    except UsageError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    server = Server(args.base, client)
    rec = Record(args)
    try:
        if not window(server, args, rec):
            print("window: NOT clear; nothing was changed", flush=True)
            return 1
        lens_id = args.lens_id
        if "mount" in args.sections:
            lens_id = mount_section(server, args, rec)
        if "readout" in args.sections:
            if lens_id is None:
                rec.step("readout", False, reason="not run: no mounted lens")
            else:
                readout_section(server, args, rec, lens_id)
        if "mount" in args.sections and lens_id is not None:
            teardown_section(server, args, rec, lens_id)
    finally:
        rec.write(args.out)
    return 0 if rec.passed else 1


if __name__ == "__main__":
    sys.exit(main())
