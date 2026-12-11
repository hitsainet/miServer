"""The UI/MCP parity guard's inputs and its two-side rule (ENH-014 PW0, miServer's share; PW0 FPRD FR-1 to FR-24).

Operator rule UI-MCP-PARITY (2026-11-29): every operator capability exists in BOTH the admin UI and the MCP server.
miServer serves no MCP of its own: its MCP side is miWorkbench's `miserver_*` relays (BRD terms, PW0 FR-3).

Every input comes from an authority, never from a hand-kept list of routes:

* **Write routes**: the live app's `create_app().openapi()["paths"]` (POST, PUT, PATCH, DELETE), parameters normalised
  to `{}`. The committed answers contract `docs/schemas/miserver-answers-v1.json` holds the same set (FR-1, checked
  two ways in the unit job), so the cross-repo jobs, which install no miServer dependencies and load no conftest, read
  the routes from it as data.
* **The UI side**: the generated admin UI call index `admin-ui/parity/ui-call-index.json`
  (`admin-ui/scripts/parity/ui-call-index.mjs`), whose entries are the calls the MOUNTED UI makes (FR-6).
* **The MCP side**: miWorkbench's DEPLOYED registry, read from the sibling checkout by miWorkbench's own reader
  (`backend/tests/support/live_registry.py`: `deployed_tools()` builds the real server as `k8s/base/mcp.yaml` deploys
  it, ENH-014 D11a; `called_routes()` joins it to the one route walker, `src/mcp_server/route_map.py`). Only
  miWorkbench's server counts, never a miAssist adapter (D15b, FR-5).

A write route needs both sides. A missing side is covered by a code-backed exemption (`exemptions.py`, checked by
behaviour in `backings.py`) or a baseline row (`baseline.json`), which can only shrink (FR-16). Three failures are
kept apart (FR-9): a GAP (a side missing with neither), a CONTRADICTION (an exemption or row for a side that is
present) and STALE (one for a route or side the app does not serve).

STANDARD LIBRARY ONLY at import time: `tests/unit/test_ui_mcp_parity_relays.py` and `test_ui_mcp_parity_miforge.py`
import this module in jobs that install pytest and the sibling's needs alone (`--noconftest`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")
#: The header an agent's call carries (miWorkbench's client sends it on every request; ENH-008).
AGENT_HEADER = "X-miLLM-Agent"
HTTP = {"get", "post", "put", "patch", "delete"}
SIDES = ("ui", "mcp")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
INDEX_PATH = REPO_ROOT / "admin-ui" / "parity" / "ui-call-index.json"
INDEX_KIND = "miserver.ui-call-index/v1"
ANSWERS_PATH = REPO_ROOT / "docs" / "schemas" / "miserver-answers-v1.json"
BASELINE_PATH = HERE / "baseline.json"
ORIGIN_PATH = HERE / "baseline_origin.json"
BASELINE_KIND = "miserver.parity-baseline/v1"
#: The waves that close miServer rows (PW1 builds both sides in this repository and PW1r, the relays, in miWorkbench).
#: `later`: a train not yet named (ENH014-PW0-R1, the ten client-plane routes' admin UI side).
WAVES = ("PW1", "PW1r", "later")
#: The socket.io events the mounted admin UI may emit (PW0 OQ-8, answered at this head): room joins only. miServer's
#: socket server (`miserver/sockets/progress.py`) handles `connect`, `disconnect` and `system:join`, none of which
#: writes; `monitoring:join` has no handler. A new event fails the guard until a person decides what it does.
SOCKET_EVENTS = frozenset({"(connect)", "monitoring:join", "system:join"})

Route = tuple[str, str]


def normalise(path: str) -> str:
    """`/api/x/{model_id:path}` → `/api/x/{}`; a trailing slash dropped (the route walker's form)."""
    out = re.sub(r"\{[^}]*\}", "{}", path)
    return out[:-1] if len(out) > 1 and out.endswith("/") else out


# ── the route side ───────────────────────────────────────────────────────────────────────────────────────────────

def live_routes(app: Any = None) -> set[Route]:
    """Every `(METHOD, path)` the live app serves, all methods (the unit job only: it builds the app)."""
    if app is None:
        from miserver.main import create_app

        app = create_app()
    return {
        (method.upper(), normalise(path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method in HTTP
    }


def write_routes(routes: Iterable[Route]) -> set[Route]:
    return {r for r in routes if r[0] in WRITE_METHODS}


def contract_routes(path: Path = ANSWERS_PATH) -> set[Route]:
    """Every route the committed answers contract names, `responses` and `excluded` (FR-1)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: set[Route] = set()
    for section in ("responses", "excluded"):
        for key in doc.get(section) or {}:
            method, route = key.split(" ", 1)
            out.add((method.upper(), normalise(route)))
    return out


# ── the UI side ──────────────────────────────────────────────────────────────────────────────────────────────────

def load_index(path: Path = INDEX_PATH) -> dict[str, Any]:
    index: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if index.get("kind") != INDEX_KIND:
        raise AssertionError(f"{path}: kind {index.get('kind')!r}, expected {INDEX_KIND!r}")
    return index


def ui_routes(index: Mapping[str, Any]) -> dict[Route, list[str]]:
    """`{(METHOD, path): [call sites]}` of the MOUNTED calls only (`unmounted` never counts)."""
    out: dict[Route, list[str]] = {}
    for e in index["entries"]:
        out.setdefault((e["method"], normalise(e["path"])), []).append(e["site"])
    return out


def socket_events(index: Mapping[str, Any]) -> dict[str, list[str]]:
    """`{event: [call sites]}` of the socket.io events the MOUNTED UI emits."""
    out: dict[str, list[str]] = {}
    for s in index.get("sockets", []):
        if s.get("mounted"):
            out.setdefault(s["event"], []).append(s["site"])
    return out


# ── the MCP side (miWorkbench's relays, read from the sibling checkout) ──────────────────────────────────────────

def workbench_registry(workbench: Path) -> Any:
    """miWorkbench's own registry reader (`backend/tests/support/live_registry.py`), loaded by file path.

    Loaded under a private module name so it never meets this repository's `tests` package; its imports are
    miWorkbench's `src.*`, found through the sibling's `backend/` on `sys.path`. Raises ImportError when the sibling's
    MCP dependencies are not installed (the caller turns that into a loud skip, or a failure under the switch)."""
    backend = workbench / "backend"
    reader = backend / "tests" / "support" / "live_registry.py"
    if not reader.is_file():
        raise ImportError(f"no {reader}: not a miWorkbench checkout at {workbench}")
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    name = "_miworkbench_live_registry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, reader)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {reader}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def relay_routes(registry: Any, tools: set[str]) -> dict[Route, set[str]]:
    """`{(METHOD, path): {relay tools}}` for the registered tools that call miServer (`product == "miserver"`)."""
    out: dict[Route, set[str]] = {}
    for (method, path), names in registry.called_routes(tools, "miserver").items():
        out.setdefault((method, normalise(path)), set()).update(names)
    return out


def deployed_relays(workbench: Path, monkeypatch: Any, env: Optional[Mapping[str, str]] = None
                    ) -> tuple[set[str], dict[Route, set[str]]]:
    """The tools miWorkbench's DEPLOYED server registers, and the miServer routes its relays call (FR-2 to FR-4)."""
    registry = workbench_registry(workbench)
    tools = registry.deployed_tools(monkeypatch, env)
    return tools, relay_routes(registry, tools)


# ── exemptions and baseline rows ─────────────────────────────────────────────────────────────────────────────────

KINDS = ("OPERATOR_ONLY", "INTERNAL", "COVERED", "DECISION")
#: The keys each kind's backing must carry (PW0 FPRD Q-B1 (a)); `backings.py` checks each by behaviour (FR-12 to 15).
BACKING_KEYS = {
    "OPERATOR_ONLY": {"refusal_code", "status", "drive", "service"},
    "INTERNAL": {"repo", "caller", "proof"},
    "COVERED": {"twin", "service", "drive", "twin_drive"},
    "DECISION": {"decision"},
}
#: How an INTERNAL record proves its caller (FR-13): the AST of a named function in a sibling, or an op table in a
#: sibling's client with its call sites. (`relay_tool`, a miWorkbench relay as the caller, was withdrawn by
#: ENH014-PW0-R1: a relay is the MCP side, so naming it as the UI side's caller made the exemption circular.)
PROOFS = ("function_calls", "op_table")
#: ENH014-PW0-R1: a caller under miWorkbench's MCP server is a relay, i.e. the MCP side, never an INTERNAL caller.
RELAY_CALLER = re.compile(r"(^|/)src/mcp_server/")
#: The siblings an INTERNAL caller may live in, and the CI job each one's half runs in (FR-21).
CALLER_REPOS = {"miWorkbench": "cross-repo-contract", "miForge": "adapter-manifest-sync"}


@dataclass(frozen=True)
class Exemption:
    method: str
    path: str
    side: str
    kind: str
    backing: Mapping[str, Any]
    reason: str
    source: str
    field: Optional[str] = None

    @property
    def route(self) -> Route:
        return (self.method, normalise(self.path))


@dataclass(frozen=True)
class BaselineRow:
    method: str
    path: str
    side: str
    wave: str
    source: str
    field: Optional[str] = None

    @property
    def route(self) -> Route:
        return (self.method, normalise(self.path))

    def key(self) -> tuple[str, str, Optional[str], str]:
        return (self.method, normalise(self.path), self.field, self.side)

    def as_dict(self) -> dict[str, Any]:
        return {"method": self.method, "path": self.path, "field": self.field, "side": self.side,
                "wave": self.wave, "source": self.source}


def valid_source(source: str) -> bool:
    """A sweep row (`sweep miServer 30`), a BRD decision (`D9`), a PW0 ruling (`PW0-R1`) or a dated decision id."""
    s = (source or "").strip()
    return bool(
        re.fullmatch(r"sweep miServer \d+", s)
        or re.fullmatch(r"D\d+[a-z]?", s)
        or re.fullmatch(r"PW0-R\d+", s)
        or re.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9.]+)+", s)
    )


def validate_exemption(e: Exemption) -> list[str]:
    """FR-11: every field present and valid. A reason alone is never enough (BR-1's fourth control)."""
    problems = []
    where = f"{e.method} {e.path} [{e.side}]"
    if e.method not in WRITE_METHODS:
        problems.append(f"{where}: method {e.method!r} is not a write method")
    if e.side not in SIDES:
        problems.append(f"{where}: side {e.side!r} is not one of {SIDES}")
    if e.kind not in KINDS:
        problems.append(f"{where}: kind {e.kind!r} is not one of {KINDS}")
    elif not isinstance(e.backing, Mapping) or not BACKING_KEYS[e.kind] <= set(e.backing) or \
            not all(e.backing.get(k) for k in BACKING_KEYS[e.kind]):
        problems.append(f"{where}: a {e.kind} exemption needs a backing with {sorted(BACKING_KEYS[e.kind])}")
    elif e.kind == "INTERNAL":
        if e.backing["repo"] not in CALLER_REPOS:
            problems.append(f"{where}: INTERNAL caller repo {e.backing['repo']!r} is not one of {sorted(CALLER_REPOS)}")
        if e.backing["proof"] not in PROOFS:
            problems.append(f"{where}: INTERNAL proof {e.backing['proof']!r} is not one of {PROOFS}")
        if RELAY_CALLER.search(str(e.backing["caller"])):
            problems.append(f"{where}: INTERNAL caller {e.backing['caller']!r} is an MCP relay, which is the route's "
                            "MCP side, not an internal caller (ENH014-PW0-R1): an open side is a baseline row")
    if not (e.reason or "").strip():
        problems.append(f"{where}: no reason")
    if not valid_source(e.source):
        problems.append(f"{where}: source {e.source!r} is not a sweep row, a BRD decision or a dated decision id")
    if e.field is not None:
        problems.append(f"{where}: field-level exemptions wait for PW0 FR-10 (not built in miServer yet)")
    return problems


def validate_row(r: BaselineRow) -> list[str]:
    where = f"{r.method} {r.path} [{r.side}]"
    problems = []
    if r.method not in WRITE_METHODS or r.side not in SIDES:
        problems.append(f"{where}: not a write route side")
    if r.wave not in WAVES:
        problems.append(f"{where}: wave {r.wave!r} is not one of {WAVES}")
    if not valid_source(r.source):
        problems.append(f"{where}: source {r.source!r} is neither a sweep row nor a PW0 ruling (FR-17)")
    if r.field is not None:
        problems.append(f"{where}: field-level rows wait for PW0 FR-10 (not built in miServer yet)")
    return problems


def load_baseline(path: Path = BASELINE_PATH) -> list[BaselineRow]:
    return parse_baseline(path.read_text(encoding="utf-8"), str(path))


def parse_baseline(text: str, where: str = "baseline") -> list[BaselineRow]:
    doc = json.loads(text)
    if doc.get("kind") != BASELINE_KIND:
        raise AssertionError(f"{where}: kind {doc.get('kind')!r}, expected {BASELINE_KIND!r}")
    return [BaselineRow(r["method"], r["path"], r["side"], r["wave"], r["source"], r.get("field"))
            for r in doc["rows"]]


def baseline_text(rows: Iterable[BaselineRow]) -> str:
    """The one serialisation of a baseline file (sorted; written by `python -m tests.support.parity.regenerate`)."""
    ordered = sorted(rows, key=lambda r: (normalise(r.path), r.method, r.field or "", r.side))
    return json.dumps({"kind": BASELINE_KIND, "rows": [r.as_dict() for r in ordered]}, indent=1) + "\n"


# ── the two-side rule ────────────────────────────────────────────────────────────────────────────────────────────

FIXES = ("add the missing side (a mounted admin UI call, or a miWorkbench `miserver_*` relay in a deployed category)",
         "add a code-backed exemption in tests/support/parity/exemptions.py",
         "(PW0 only) add a reconciled baseline row: python -m tests.support.parity.regenerate --write")


@dataclass
class Findings:
    gaps: list[str] = dc_field(default_factory=list)
    contradictions: list[str] = dc_field(default_factory=list)
    stale: list[str] = dc_field(default_factory=list)

    def message(self, kind: str) -> str:
        items = getattr(self, kind)
        head = {
            "gaps": f"{len(items)} write-route side(s) with no admin UI caller or no deployed relay, and no exemption "
                    "or baseline row. Each fix is one of: " + "; ".join(f"({i + 1}) {f}" for i, f in enumerate(FIXES)),
            "contradictions": f"{len(items)} exemption(s) or baseline row(s) for a side that is PRESENT. Remove them "
                              "(a closed gap leaves the baseline in the commit that closes it, BR-3):",
            "stale": f"{len(items)} exemption(s) or baseline row(s) for a route or side the app does not serve. "
                     "Remove them:",
        }[kind]
        return head + "\n  " + "\n  ".join(items)


def evaluate(writes: set[Route], ui: Mapping[Route, list[str]], mcp: Optional[Mapping[Route, set[str]]],
             exemptions: Iterable[Exemption], baseline: Iterable[BaselineRow],
             sides: tuple[str, ...] = SIDES) -> Findings:
    """FR-9: for each served write route and each side in `sides`, the side is present, exempt or baselined.

    `mcp` is None where the MCP side cannot be read (the unit job has no miWorkbench): pass `sides=("ui",)`."""
    if "mcp" in sides and mcp is None:
        raise ValueError("the mcp side was asked for and not read")
    f = Findings()
    present = {"ui": set(ui), "mcp": set(mcp or {})}
    covered: dict[tuple[Route, str], str] = {}
    for e in exemptions:
        covered[(e.route, e.side)] = f"exemption {e.kind} ({e.source})"
    for r in baseline:
        covered.setdefault((r.route, r.side), f"baseline row {r.wave} ({r.source})")
    for route in sorted(writes, key=lambda x: (x[1], x[0])):
        for side in sides:
            where = f"{route[0]} {route[1]} side {side}"
            if route in present[side]:
                if (route, side) in covered:
                    by = sorted(ui[route]) if side == "ui" else sorted((mcp or {})[route])
                    f.contradictions.append(f"{where}: {covered[(route, side)]}, but it is reached by {by}")
            elif (route, side) not in covered:
                if side == "mcp":
                    f.gaps.append(f"{where} is missing (the ui side has {sorted(ui.get(route, [])) or 'nothing'})")
                elif mcp is not None:
                    f.gaps.append(f"{where} is missing (the mcp side has {sorted(mcp.get(route, set())) or 'nothing'})")
                else:
                    f.gaps.append(f"{where} is missing (the mcp side is read in the cross-repo job)")
    for (route, side), what in sorted(covered.items()):
        if route not in writes:
            f.stale.append(f"{route[0]} {route[1]} side {side}: {what} names a route the app does not serve")
    return f


def open_gaps(writes: set[Route], ui: Mapping[Route, list[str]], mcp: Mapping[Route, set[str]],
              exemptions: Iterable[Exemption]) -> set[tuple[str, str, Optional[str], str]]:
    """Every `(method, path, field, side)` with no side and no exemption: what the baseline must equal."""
    exempt = {(e.route, e.side) for e in exemptions}
    out = set()
    for route in writes:
        for side, present in (("ui", ui), ("mcp", mcp)):
            if route not in present and (route, side) not in exempt:
                out.add((route[0], route[1], None, side))
    return out


def require_cross_repo() -> bool:
    """The require switch: `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1` read through the one reader (`env_flags.flag`,
    standard library only; `tests/unit/test_env_literal_guard.py`), or the suite-wide switch."""
    from tests.support.env_flags import flag

    return flag("REQUIRE_CROSS_REPO_CHECKS") == "1" or os.environ.get("MISTUDIO_REQUIRE_CROSS_REPO_CHECKS") == "1"


def sibling(name: str) -> Path:
    """A sibling checkout: `$MIWORKBENCH_REPO` / `$MIFORGE_REPO`, else `<repo>/../<name>` (the suite rule)."""
    override = os.environ.get(f"{name.upper()}_REPO")
    return Path(override) if override else REPO_ROOT.parent / name
