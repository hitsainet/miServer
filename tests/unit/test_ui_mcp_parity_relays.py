"""The UI/MCP parity guard for miServer, MCP half: miWorkbench's deployed `miserver_*` relays (ENH-014 PW0, miServer's
share, train PW1-S-b; PW0 FPRD FR-2 to FR-5, FR-9, FR-13, FR-16, FR-20; Q-E2 (a)).

Runs in `backend-tests.yml` job `cross-repo-contract` (miWorkbench checked out, `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`,
`--noconftest`, pytest and miWorkbench's MCP dependencies only). The routes are the committed answers contract (the
unit half pins it to the live app, FR-1), the UI side is the committed index, and the MCP side is miWorkbench's
DEPLOYED server built by miWorkbench's own reader (ENH-014 D11a). Deleting a relay's registration line in miWorkbench
makes its routes gaps here (BR-1); dropping a relay category from miWorkbench's manifest does too (BR-6).

SKIPS LOUDLY without the sibling or its MCP dependencies, and FAILS under the require switch: an unverified parity is
not a verified one.
"""

from __future__ import annotations

import pytest

from tests.support import awaited_relays
from tests.support.parity import backings, guard as g
from tests.support.parity.exemptions import EXEMPTIONS

WORKBENCH = g.sibling("miWorkbench")


def _absent(reason: str) -> None:
    if g.require_cross_repo():
        pytest.fail(f"MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 and the parity guard's MCP half cannot run: {reason}")
    pytest.skip(f"UNVERIFIED, not verified-clean: {reason}")


@pytest.fixture(scope="module")
def registry():
    if not (WORKBENCH / "backend" / "src" / "mcp_server").is_dir():
        _absent(f"miWorkbench is not checked out at {WORKBENCH}; set MIWORKBENCH_REPO")
    try:
        return g.workbench_registry(WORKBENCH)
    except ImportError as exc:
        _absent(f"miWorkbench's registry reader does not import here ({exc})")


@pytest.fixture(scope="module")
def deployed(registry):
    mp = pytest.MonkeyPatch()
    try:
        tools = registry.deployed_tools(mp)
    except ImportError as exc:
        _absent(f"miWorkbench's server does not build here ({exc})")
    finally:
        mp.undo()
    return tools, g.relay_routes(registry, tools)


@pytest.fixture(scope="module")
def mcp(deployed):
    """The deployed relays, plus each write route whose relay is AWAITED (`tests/support/awaited_relays.py`: §4 rows
    shipped ahead of their miWorkbench relay, each naming the ledger row that closes it). The overlay entry is
    `awaited <row>: <tool>`, never a tool name; `test_the_awaited_write_routes_have_no_relay_yet` keeps it honest."""
    out = {k: set(v) for k, v in deployed[1].items()}
    for tool, (method, path, row) in awaited_relays.AWAITED.items():
        route = (method, g.normalise(path))
        if method != "GET":
            out.setdefault(route, set()).add(f"awaited {row}: {tool}")
    return out


def test_the_awaited_write_routes_have_no_relay_yet(deployed, writes, ui):
    """The awaited list only shrinks: a write route a deployed relay now calls must leave it; each is a served write
    route whose admin UI side exists (only the MCP side is awaited)."""
    live = deployed[1]
    awaited = {r for r in awaited_relays.routes() if r[0] != "GET"}
    if not awaited:
        pytest.skip("no write route is awaited at this head (the overlay adds nothing)")
    assert not sorted(awaited & set(live)), sorted(awaited & set(live))
    assert awaited <= set(writes), sorted(awaited - set(writes))
    assert awaited <= set(ui), sorted(awaited - set(ui))


def test_an_awaited_route_without_its_overlay_is_a_gap(deployed, writes, ui):
    """Control: on the live relays alone, every awaited write route is an MCP-side gap and nothing else new is."""
    bare = g.evaluate(writes, ui, deployed[1], EXEMPTIONS, g.load_baseline())
    awaited = sorted(f"{m} {p} side mcp" for m, p in awaited_relays.routes() if m != "GET")
    assert sorted(x.split(" is missing", 1)[0] for x in bare.gaps) == awaited, bare.gaps


@pytest.fixture(scope="module")
def writes():
    return g.write_routes(g.contract_routes())


@pytest.fixture(scope="module")
def ui():
    return g.ui_routes(g.load_index())


# ── FR-20: the guard can see ─────────────────────────────────────────────────────────────────────────────────────

def test_the_registry_holds_named_relays_on_their_routes(deployed, mcp):
    tools, _ = deployed
    assert len([t for t in tools if t.startswith("miserver_")]) > 80, sorted(tools)
    assert len(mcp) > 80, len(mcp)
    assert "miserver_load_model" in mcp[("POST", "/api/models/{}/load")]
    assert "miserver_monitoring" in mcp[("POST", "/api/monitoring/configure")]
    assert g.normalise("/api/models/{model_id}/load") == "/api/models/{}/load"


def test_the_walker_reads_every_relay_call(registry):
    """An unreadable call is a relay whose route nobody checks (miWorkbench's own rule, `unreadable_calls()`)."""
    assert registry.unreadable_calls() == []


def test_every_relay_call_is_a_served_route(mcp, writes):
    """The other direction of FR-8, for the MCP side: a relay calling a write route miServer does not serve. (Reads
    are `test_mcp_tool_paths_are_real.py`'s, which also allows the framework's `GET /openapi.json`.)"""
    bad = sorted(r for r in g.write_routes(mcp) if r not in writes)
    assert not bad, f"deployed relays call routes miServer does not serve: {bad}"


# ── FR-9: the two-side rule, both sides ──────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def findings(writes, ui, mcp):
    return g.evaluate(writes, ui, mcp, EXEMPTIONS, g.load_baseline())


class TestEveryWriteRouteHasBothSides:
    def test_no_gap(self, findings):
        assert not findings.gaps, findings.message("gaps")

    def test_no_contradiction(self, findings):
        assert not findings.contradictions, findings.message("contradictions")

    def test_no_stale_record(self, findings):
        assert not findings.stale, findings.message("stale")


def test_the_baseline_is_exactly_the_open_gaps(writes, ui, mcp):
    """FR-16: every open gap is a baseline row and every row an open gap (at this head, none)."""
    rows = {r.key() for r in g.load_baseline()}
    gaps = g.open_gaps(writes, ui, mcp, EXEMPTIONS)
    assert rows == gaps, (sorted(rows - gaps), sorted(gaps - rows))


def test_a_category_dropped_from_the_manifest_opens_its_routes(registry, writes, ui):
    """BR-6 / FR-4: only DEPLOYED relays count. With `miserver_runtime` dropped from the manifest's category list, the
    routes only that category relays (monitoring, global steering, profile authoring) become MCP gaps."""
    env = registry.manifest_env()
    cats = [c for c in env["MCP_TOOL_CATEGORIES"].split(",") if c.strip() and c.strip() != "miserver_runtime"]
    assert len(cats) < len(env["MCP_TOOL_CATEGORIES"].split(",")), "miserver_runtime is not in the manifest"
    mp = pytest.MonkeyPatch()
    try:
        tools = registry.deployed_tools(mp, {**env, "MCP_TOOL_CATEGORIES": ",".join(cats)})
    finally:
        mp.undo()
    f = g.evaluate(writes, ui, g.relay_routes(registry, tools), EXEMPTIONS, g.load_baseline())
    assert any("POST /api/monitoring/configure side mcp" in x for x in f.gaps), f.gaps


# ── FR-13: the INTERNAL callers in miWorkbench ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "INTERNAL" and e.backing["repo"] == "miWorkbench"],
                         ids=lambda e: f"{e.method} {e.path} {e.side}")
def test_internal_names_its_miworkbench_caller(e, registry):
    """`registry` makes the case skip loudly without miWorkbench (fail under the switch), as every case here does."""
    assert backings.check_internal(e, WORKBENCH) == []


#: ENH014-PW0-R1 (operator, 2026-11-30, about 7:15 AM ET): the ten client-plane routes' admin UI side is OPEN, held as
#: baseline rows for a later train; each cites its sweep row. Train S-7 (2026-12-01) built three of them in the
#: Dashboard (`BatchesCard`, `BatchFilesCard`'s Upload): sweep rows 112, 113 and 118 left the baseline WITH their
#: callers (`CLIENT_PLANE_BUILT`). Seven remain.
CLIENT_PLANE_UI_ROWS = {
    ("DELETE", "/api/models/{}/lease"): "sweep miServer 30",
    ("POST", "/api/models/{}/lease"): "sweep miServer 31",
    ("POST", "/api/models/{}/lease/renew"): "sweep miServer 32",
    ("POST", "/v1/batches/{}/lease"): "sweep miServer 114",
    ("POST", "/v1/chat/completions"): "sweep miServer 115",
    ("POST", "/v1/completions"): "sweep miServer 116",
    ("POST", "/v1/embeddings"): "sweep miServer 117",
}
#: Train S-7: the rows built, each now with an admin UI caller on a mounted page (the index's entries).
CLIENT_PLANE_BUILT = {
    ("POST", "/v1/batches"): "sweep miServer 112",
    ("POST", "/v1/batches/{}/cancel"): "sweep miServer 113",
    ("POST", "/v1/files"): "sweep miServer 118",
}


def test_the_built_client_plane_rows_have_their_ui_caller(writes, ui, mcp):
    """Train S-7: each built row's UI side is present in the index (a mounted caller), and its MCP side is still a
    relay, so the route is now covered on both sides and holds no baseline row."""
    for route in CLIENT_PLANE_BUILT:
        assert route in ui, f"{route}: no mounted admin UI caller in the index"
        assert route in mcp, f"{route}: no deployed relay"
    held = {(r.method, g.normalise(r.path)) for r in g.load_baseline()}
    assert not held & set(CLIENT_PLANE_BUILT)


def test_the_client_plane_ui_sides_are_open_gaps_held_by_the_baseline(writes, ui, mcp):
    """ENH014-PW0-R1: without the baseline, the guard reports exactly these seven routes' UI side as gaps (their MCP side
    is a deployed relay); with it, they are accepted, each row citing its sweep row."""
    bare = g.evaluate(writes, ui, mcp, EXEMPTIONS, [])
    expected = sorted(f"{m} {p} side ui" for m, p in CLIENT_PLANE_UI_ROWS)
    assert sorted(x.split(" is missing", 1)[0] for x in bare.gaps) == expected, bare.gaps
    for route in CLIENT_PLANE_UI_ROWS:
        assert route in mcp, f"{route}: no deployed relay, so it is not an MCP-side-only route"
    rows = {(r.method, g.normalise(r.path)): r for r in g.load_baseline() if r.side == "ui"}
    assert {k: (rows[k].source, rows[k].wave) for k in rows} == \
        {k: (src, "later") for k, src in CLIENT_PLANE_UI_ROWS.items()}
    held = g.evaluate(writes, ui, mcp, EXEMPTIONS, g.load_baseline())
    assert not held.gaps and not held.contradictions and not held.stale


def test_a_client_plane_row_deleted_from_the_baseline_is_a_gap(writes, ui, mcp):
    """ENH014-PW0-R1's red control as a fixture: one row gone, and its UI side is a gap again."""
    rows = g.load_baseline()
    dropped = next(r for r in rows if r.path == "/v1/chat/completions")
    f = g.evaluate(writes, ui, mcp, EXEMPTIONS, [r for r in rows if r is not dropped])
    assert len(f.gaps) == 1 and f.gaps[0].startswith("POST /v1/chat/completions side ui is missing (the mcp side has ["), \
        f.gaps
    assert "miserver_generate" in f.gaps[0], f.gaps


def test_no_input_is_miassists(deployed):
    """FR-5 / D15b: the MCP side is miWorkbench's server only; no miAssist path is read."""
    assert "miassist" not in str(WORKBENCH).lower()
    tools, _ = deployed
    assert not [t for t in tools if t.startswith("miassist_")]
