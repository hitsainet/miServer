"""Feature 20 R1-01 — every MCP tool path is a route this server actually serves.

The reachability harness in miWorkbench asserts each tool issues its DOCUMENTED
method and path. That catches a tool that calls nothing, or that drifts from its
own documentation. It cannot catch a tool whose documented path was WRONG from
the start: the caller test and the tool would agree, and both would be wrong.

This is the miServer half. It reads the tool module from the sibling repo, extracts
the paths, and checks them against THIS server's routers — the only authority on
what is actually served.

I verified this by hand while building F20 and the verification lived in a shell
session. A check that exists only in someone's terminal is precisely the gap
this feature exists to close, so it is a test.

SKIPS LOUDLY when miWorkbench is absent: "unverified" is not "verified clean" — and
**FAILS instead of skipping under `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`**, which is how
a co-release is proved. That flag existed for the sibling consistency guard and this
file did not read it, so the one check meant to make the cross-repo gate mandatory
silently stayed optional here: setting it and pointing MIWORKBENCH_REPO at nothing
reported `6 passed, 13 skipped`. A gate that can be satisfied by removing the other
repo is not a gate.
"""

import re
from pathlib import Path

import pytest

from tests.support import awaited_relays
from tests.support.package_root import package_path
from tests.support.sibling_repos import cross_repo_checks_required, workbench_repo


def _absent(reason: str) -> None:
    """Skip, or FAIL when the cross-repo checks are required.

    ⚠ The distinction is the whole point of `MISERVER_REQUIRE_CROSS_REPO_CHECKS`: in a
    developer's tree the sibling repo may genuinely be absent and skipping is right; in
    CI, or in a release check, "the other repo was missing" must be a failure rather
    than a green run. Both halves of a co-release have to be present for either to be
    verified.
    """
    if cross_repo_checks_required():
        pytest.fail(
            "MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 but the cross-repo guard cannot run: "
            + reason
        )
    pytest.skip(reason)

MIWORKBENCH = workbench_repo()  # 040 FR-040.13: $MIWORKBENCH_REPO, ../miWorkbench
TOOLS_DIR = MIWORKBENCH / "backend" / "src" / "mcp_server" / "tools"

#: One entry per cross-repo tool surface: the miWorkbench module, the miServer routers
#: it may call, a floor on the number of calls the extraction must find, and a
#: few served routes pinned by hand.
#:
#: ⚠ **PARAMETRISED RATHER THAN COPIED.** A sibling file for the probe surface
#: would be a second extraction implementation, and the first time either was
#: fixed the two would drift — which is the failure mode this repo keeps
#: finding. One extraction, two surfaces.
SURFACES = {
    "miserver_circuits": {
        "module": "miserver_circuits.py",
        "routers": {
            "miserver/api/routes/management/circuits.py": "/api/circuits",
            "miserver/api/routes/management/circuit_sensing.py": "/api/circuit-sensing",
        },
        "min_calls": 14,
        "pins": [
            ("GET", "/api/circuits/claims"),
            ("POST", "/api/circuits/claims/release"),
            ("GET", "/api/circuit-sensing/status"),
        ],
    },
    # v1.6 — Feature 24. Added with the routes, not after them: five of those
    # routes did not exist when phase 7 was marked done, and the arming
    # service, the identity gate, the parity engine and the k-sparse slice
    # therefore had no caller at all.
    "miserver_probes": {
        "module": "miserver_probes.py",
        "routers": {
            "miserver/api/routes/management/probes.py": "/api/probes",
            # v1.33 (train S-3 review): `miserver_probe_sessions` (miWorkbench W-1, operator decision O11) calls
            # `GET /api/probes/sessions`, which this router serves; the map had only `probes.py`, so the served
            # route read as missing.
            "miserver/api/routes/management/probe_sessions.py": "/api/probes/sessions",
        },
        "min_calls": 6,
        "pins": [
            ("GET", "/api/probes/sessions"),
            ("POST", "/api/probes/{probe_id}/arm"),
            ("POST", "/api/probes/hub/import"),
            ("GET", "/api/probes/status"),
        ],
    },
    # ⚠ THESE FOUR WERE ADDED 2026-09-27 AND WERE NEVER PATH-CHECKED BEFORE.
    # The completeness test below went red the moment it was written, naming all
    # four — a guard covers what it is pointed at, and for two years this one was
    # pointed at `miserver_circuits` alone. Every path in these modules could have
    # been wrong from the start and 404'd in production, with miWorkbench's caller
    # test agreeing with the tool because both read the same wrong literal.
    "miserver_clusters": {
        "module": "miserver_clusters.py",
        "routers": {"miserver/api/routes/management/clusters.py": "/api/clusters"},
        "min_calls": 7,
        "pins": [
            ("GET", "/api/clusters/hub/search"),
            ("POST", "/api/clusters/import"),
            # v1.34 (train S-5, UI-MCP-PARITY): `miserver_delete_cluster` (miWorkbench W-6).
            ("DELETE", "/api/clusters/{cluster_id}"),
        ],
    },
    "miserver_models": {
        "module": "miserver_models.py",
        "routers": {
            "miserver/api/routes/management/models.py": "/api/models",
            "miserver/api/routes/system/health.py": "/api/health",
            # ENH-008: the relay's fail-closed check (`GET /api/approvals/actions`) and the two
            # approval tools may live in this module.
            "miserver/api/routes/management/approvals.py": "/api/approvals",
            # v1.54: the operator adapter apply/remove relays (miserver_apply_adapter,
            # miserver_remove_adapter) live in this module.
            "miserver/api/routes/management/operator_adapter.py": "/api/adapter",
        },
        "min_calls": 8,
        "pins": [
            ("POST", "/api/models/{model_id}/load"),
            ("GET", "/api/health/inference"),
        ],
    },
    "miserver_runtime": {
        "module": "miserver_runtime.py",
        "routers": {
            "miserver/api/routes/management/profiles.py": "/api/profiles",
            "miserver/api/routes/management/clusters.py": "/api/clusters",
            "miserver/api/routes/system/health.py": "/api/health",
            "miserver/api/routes/management/environment.py": "/api/environment",
            # v1.34 (train S-5, UI-MCP-PARITY): `miserver_list_saes`, `miserver_attach_sae`, `miserver_detach_sae`.
            "miserver/api/routes/management/saes.py": "/api/saes",
            # v1.35 (ENH-014 PW1, train PW1-S-b): `miserver_monitoring` (`/api/monitoring*`) and
            # `miserver_test_hf_token` (`POST /api/settings/hf-token/test`) live in this module (miWorkbench PW1-R).
            # PW1-S added the rows and the routes but not these two routers, so against miWorkbench's integrated
            # train (`8331f5d4d`) all seven calls read as "not served" (1 failed of 65).
            "miserver/api/routes/management/monitoring.py": "/api/monitoring",
            "miserver/api/routes/management/settings.py": "/api/settings",
            # v1.37 (ENH-016 046): `miserver_status` passes `GET /api/jlens/status` through as its J-Lens block
            # (miWorkbench 051-A, `a28b994d5`).
            "miserver/api/routes/management/jlens.py": "/api/jlens",
            # v1.49 (ENH-018 049): `miserver_get_serving_math` and `miserver_list_rerun_items` (miWorkbench 057-D,
            # `9f20c6876`). The router was served all along; this map lacked it, so both read as "not served".
            "miserver/api/routes/management/serving_math.py": "/api/serving-math",
            # v1.60 (ENH-020 057): `miserver_agent_endpoints_status`.
            "miserver/api/routes/management/agent_endpoints.py": "/api/agent-endpoints",
        },
        "min_calls": 5,
        "pins": [
            ("GET", "/api/health/detailed"),
            ("PUT", "/api/clusters/active/intensity"),
            # v1.34: the operator's SAE and profile controls (miWorkbench W-6).
            ("GET", "/api/saes"),
            ("POST", "/api/saes/{sae_id}/attach"),
            ("POST", "/api/saes/attach-set"),
            ("POST", "/api/saes/{sae_id}/detach"),
            ("PATCH", "/api/profiles/{profile_id}"),
            ("DELETE", "/api/profiles/{profile_id}"),
            # v1.35 (train PW1-S-b): the two routers above are parsed (an empty prefix route included).
            ("GET", "/api/monitoring"),
            ("POST", "/api/monitoring/configure"),
            ("DELETE", "/api/monitoring/statistics"),
            ("POST", "/api/settings/hf-token/test"),
        ],
    },
    # v1.37 (ENH-016 046, §4 `miserver_jlens`): nine relays over `/api/jlens`, miWorkbench 051-A
    # (`tools/miserver_jlens.py`, on miWorkbench main at `a28b994d5`).
    "miserver_jlens": {
        "module": "miserver_jlens.py",
        "routers": {"miserver/api/routes/management/jlens.py": "/api/jlens"},
        "min_calls": 9,
        "pins": [
            ("GET", "/api/jlens/lenses"),
            ("POST", "/api/jlens/lenses/import"),
            ("GET", "/api/jlens/lenses/{lens_id}"),
            ("DELETE", "/api/jlens/lenses/{lens_id}"),
            ("POST", "/api/jlens/lenses/{lens_id}/mount"),
            ("POST", "/api/jlens/lenses/{lens_id}/unmount"),
            ("POST", "/api/jlens/lenses/{lens_id}/override"),
            ("DELETE", "/api/jlens/lenses/{lens_id}/override/{use_class}"),
            ("POST", "/api/jlens/readout"),
        ],
    },
    "miserver_sensing": {
        "module": "miserver_sensing.py",
        "routers": {"miserver/api/routes/management/sensing.py": "/api/sensing"},
        "min_calls": 5,
        "pins": [
            ("GET", "/api/sensing/status"),
            ("PUT", "/api/sensing/{profile_id}/config"),
        ],
    },
    # miWorkbench 034 FR-15 (026 F-5): the scoring and generation surface, `tools/miserver_inference.py`.
    "miserver_inference": {
        "module": "miserver_inference.py",
        "routers": {
            "miserver/api/routes/openai/chat.py": "/v1",
            "miserver/api/routes/openai/completions.py": "/v1",
            # 2026-10-19 MCP gap closure: `miserver_embeddings` calls POST /v1/embeddings.
            "miserver/api/routes/openai/embeddings.py": "/v1",
        },
        "min_calls": 3,
        "pins": [
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/completions"),
            ("POST", "/v1/embeddings"),
        ],
    },
    # v1.18 — Feature 39 (S1 §4j, S2 §4k): miWorkbench's behaviour-set and rule-set proxies
    # (`tools/miserver_behaviours.py`, 14 tools in category miserver_probes). Added when miWorkbench main
    # registered them: until then the completeness test below named the module as unchecked.
    "miserver_behaviours": {
        "module": "miserver_behaviours.py",
        "routers": {
            "miserver/api/routes/management/probes.py": "/api/probes",
            "miserver/api/routes/management/rule_sets.py": "/api/rule-sets",
            "miserver/api/routes/management/model_probe_capacity.py": "/api/models",
            # ENH-008: the relay's fail-closed check before a gated import or limits write.
            "miserver/api/routes/management/approvals.py": "/api/approvals",
        },
        "min_calls": 14,
        "pins": [
            ("POST", "/api/probes/behaviours/{key}/arm"),
            ("PUT", "/api/probes/behaviours/{key}/rule-signals"),
            ("POST", "/api/rule-sets/import"),
            ("GET", "/api/models/{model_id}/probe-limits/recommendation"),
        ],
    },
    # v1.11 — Feature 26. The batch routes JOIN the served set now; miWorkbench's batch tools
    # (034 phase 6) are built against §4f afterwards, so the module may not exist yet.
    # ENH-008 (MCP contract v1.22): `miserver_list_approvals` and `miserver_get_approval_status`, if
    # miWorkbench gives them their own module. Pending until it exists; the routes are served here.
    "miserver_approvals": {
        "module": "miserver_approvals.py",
        "routers": {
            "miserver/api/routes/management/approvals.py": "/api/approvals",
            "miserver/api/routes/management/models.py": "/api/models",
        },
        "min_calls": 2,
        "pins": [
            ("GET", "/api/approvals"),
            ("GET", "/api/approvals/{approval_id}"),
        ],
        "pending": "miWorkbench ENH-008 adds the approval tools after miServer pushes (contract v1.22)",
    },
    "miserver_batches": {
        "module": "miserver_batches.py",
        "routers": {
            "miserver/api/routes/openai/files.py": "/v1",
            "miserver/api/routes/openai/batches.py": "/v1",
        },
        "min_calls": 5,
        "pins": [
            ("POST", "/v1/files"),
            ("GET", "/v1/files/{file_id}/content"),
            ("POST", "/v1/batches"),
            ("POST", "/v1/batches/{batch_id}/cancel"),
            ("POST", "/v1/batches/{batch_id}/lease"),
        ],
        "pending": "miWorkbench 034 phase 6 builds the batch tools after this contract section",
    },
}

SURFACE_IDS = sorted(SURFACES)

#: `miserver.get("/api/x")` / `miserver.raw_get(...)` / `miserver.post(f"/api/x/{id}")`: miWorkbench's HTTP client
#: VARIABLE. Only the new spelling since 041 F1 (2026-11-26): miWorkbench 043 renamed the variable, and its
#: `origin/main` has no call through the old one (checked at `0ba40f57d`: 0 sites, 112 through `miserver.`).
#: Accepts either quote style; `\s*` spans newlines, so a call whose path sits
#: on the following line is matched too.
CALL = re.compile(
    r"miserver\.(get|post|put|patch|delete|raw_get)\(\s*f?[\"']([^\"']+)[\"']",
    re.MULTILINE,
)

#: Every call SITE, regardless of how its path is written. R2-15: `CALL` can
#: only parse literal paths, so a call built from a constant, an aliased
#: receiver, or a verb not in the list above is invisible to it — and an
#: extraction that silently drops a call reports green for the exact call it
#: failed to check. Counting sites independently turns that silent miss into a
#: failure that names the unparseable line.
CALL_SITE = re.compile(r"miserver\.([a-z_]+)\(", re.MULTILINE)

#: Verbs `CALL_SITE` may see that are not HTTP calls and need no path check.
NON_HTTP_ATTRS = {"close", "aclose"}

#: `patch` since v1.34 (train S-5): `miserver_update_profile` is the first relay to send PATCH.
VERB = {"get": "GET", "raw_get": "GET", "post": "POST", "put": "PUT", "patch": "PATCH",
        "delete": "DELETE"}


def _framework_served() -> set[tuple[str, str]]:
    """Routes FastAPI itself serves for this app, which no router declares.

    miWorkbench's `miserver_recalibrate_probe` reads `GET /openapi.json` to see which recalibrate fields
    this server advertises (miWorkbench 039 slice 2). FastAPI serves it only while the app passes
    `openapi_url`, so the allowance is read from the `FastAPI(...)` call in `miserver/main.py`, by AST:
    building the app here would need `/data` and the full settings, which the cross-repo CI job does
    not have. Fails closed: no `FastAPI(...)` call, or no `openapi_url` keyword, is an error, never
    an empty allowance that passes quietly.
    """
    import ast

    tree = ast.parse(package_path("main.py").read_text())
    urls = [
        kw.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "FastAPI"
        for kw in node.keywords
        if kw.arg == "openapi_url" and isinstance(kw.value, ast.Constant)
    ]
    assert urls, "no FastAPI(..., openapi_url=...) found in miserver/main.py — the allowance is unknown"
    return {("GET", url) for url in urls if url}


def _served_routes(surface: str) -> set[tuple[str, str]]:
    """(METHOD, path) pairs this server actually serves for one surface."""
    repo = Path(__file__).resolve().parents[2]
    found: set[tuple[str, str]] = set()
    for rel, prefix in SURFACES[surface]["routers"].items():
        text = (repo / rel).read_text()
        for m in re.finditer(
            r'@router\.(get|post|put|patch|delete)\(\s*\n?\s*"([^"]*)"', text
        ):
            path = prefix + m.group(2)
            found.add((m.group(1).upper(), path))
            # A `:path` converter is an implementation detail of the converter,
            # not of the address. Record both spellings so a tool may write
            # either.
            stripped = re.sub(r"\{(\w+):[^}]+\}", r"{\1}", path)
            found.add((m.group(1).upper(), stripped))
    return found


def _tool_calls(surface: str) -> set[tuple[str, str]]:
    """(METHOD, path) pairs one surface's MCP tools issue, params normalised."""
    module = TOOLS_DIR / SURFACES[surface]["module"]
    if not module.exists() and SURFACES[surface].get("pending") and TOOLS_DIR.exists():
        # A tool surface not built YET is not a missing checkout: skip with the reason even
        # under MISERVER_REQUIRE_CROSS_REPO_CHECKS, and let the served-routes pins below still run.
        pytest.skip(f"{surface}: {SURFACES[surface]['pending']}")
    if not module.exists():
        _absent(
            f"miWorkbench checkout not found at {MIWORKBENCH} — the {surface} MCP "
            "tool module lives there and this guard cannot run without it. Set "
            "MIWORKBENCH_REPO. A cross-repo guard that passes vacuously reports "
            "green for the condition it exists to detect."
        )
    source = module.read_text()
    calls: set[tuple[str, str]] = set()
    for method, path in CALL.findall(source):
        # `f"/api/circuits/{circuit_id}/activate"` → the router's literal form.
        normalised = re.sub(r"\{[a-z_]+\}", lambda m: m.group(0), path)
        calls.add((VERB[method], normalised))

    # R2-15: every call site must have been PARSED, not merely most of them.
    sites = [v for v in CALL_SITE.findall(source) if v not in NON_HTTP_ATTRS]
    unknown = sorted({v for v in sites if v not in VERB})
    assert not unknown, (
        f"MCP tool calls use verb(s) {unknown}, which this guard cannot map to "
        "an HTTP method — so their paths are NEVER checked against the served "
        "routes. Add them to VERB (or to NON_HTTP_ATTRS if they are not HTTP "
        "calls). Failing loudly beats silently skipping the call."
    )
    parsed = len(CALL.findall(source))
    assert parsed == len(sites), (
        f"{len(sites)} millm.* call sites exist but only {parsed} had a "
        "parseable literal path. The unparsed ones are invisible to this "
        "guard — a typo in them would ship. Rewrite the path as a literal, or "
        "teach CALL to read the form used."
    )
    return calls


@pytest.mark.parametrize("surface", SURFACE_IDS)
class TestEveryToolPathIsServed:
    def test_the_extraction_found_the_tools(self, surface):
        """An empty set passes every assertion below it."""
        calls = _tool_calls(surface)
        floor = SURFACES[surface]["min_calls"]
        assert len(calls) >= floor, (
            f"only extracted {len(calls)} {surface} tool calls (floor {floor}) "
            "— the regex has drifted from the module's call style, so this "
            "guard is checking nothing"
        )

    def test_every_tool_path_exists_on_this_server(self, surface):
        served = _served_routes(surface)
        assert served, "no routes extracted — has the router format changed?"
        # Read before the sibling's tool calls (041 FR-041.4): a missing package fails here, never
        # hidden behind the sibling's skip or behind a call list with nothing unserved.
        allowance = _framework_served()

        missing = sorted(
            c for c in _tool_calls(surface) if c not in served and c not in allowance
        )
        assert not missing, (
            "MCP tools call routes this server does NOT serve. The caller test "
            "in miWorkbench asserts each tool matches its DOCUMENTED path, so a "
            "path that was wrong from the start passes there and 404s in "
            f"production: {missing}"
        )

    def test_the_routers_actually_parsed(self, surface):
        """Specificity: if the router regex matched nothing, the test above
        would pass vacuously with an empty `served` set — except it asserts
        non-empty. This pins the shape it expects."""
        served = _served_routes(surface)
        for pin in SURFACES[surface]["pins"]:
            assert pin in served, f"{pin} is not served — the extraction drifted"


def test_every_miserver_tool_module_in_miworkbench_has_a_surface_here():
    """⚠ A `miserver_*` tool module with no entry in `SURFACES` is NEVER path-checked.

    This is the gap that let the 024 arc ship five documented-but-unserved routes:
    a guard covers what it is pointed at, and a hand-maintained pointer list is only
    as good as the list. Driven off the directory so a module added later is caught
    the moment it exists.
    """
    if not TOOLS_DIR.exists():
        _absent(f"miWorkbench checkout not found at {MIWORKBENCH} — set MIWORKBENCH_REPO")
    on_disk = {
        p.name
        for p in sorted(TOOLS_DIR.glob("miserver_*.py"))
        if CALL_SITE.search(p.read_text())  # it issues HTTP calls at all, under either client-variable spelling
    }
    assert on_disk, f"no miserver_*.py tool module issuing calls under {TOOLS_DIR}: failing open"
    covered = {spec["module"] for spec in SURFACES.values()}
    uncovered = sorted(on_disk - covered)
    assert not uncovered, (
        f"these miWorkbench miserver_* tool modules issue HTTP calls that NOTHING here "
        f"checks against the served routes: {uncovered}. Add a SURFACES entry, or "
        "their paths can be wrong from the start and 404 in production."
    )


def _backend_relayed() -> set[tuple[str, str]]:
    """The routes of the INTERNAL `mcp`-side parity exemptions whose miWorkbench caller's code issues them."""
    from tests.support.mcp_contract_rows import normalise
    from tests.support.parity.backings import function_calls
    from tests.support.parity.exemptions import EXEMPTIONS

    out = set()
    for e in EXEMPTIONS:
        if (e.kind, e.side, e.backing.get("repo"), e.backing.get("proof")) != (
                "INTERNAL", "mcp", "miWorkbench", "function_calls"):
            continue
        module, _, qualname = e.backing["caller"].partition("#")
        source = MIWORKBENCH / module
        issued = function_calls(source.read_text(encoding="utf-8"), qualname) if source.is_file() else None
        if issued and (e.method, normalise(e.path)) in {(m, normalise(p)) for m, p in issued}:
            out.add((e.method, normalise(e.path)))
    return out


def test_every_section_4_endpoint_is_called_by_a_relay():
    """Every route §4 of the contract names is CALLED by some miWorkbench `miserver_*` relay (train S-5 review).

    The guards above check the other direction: each call a relay makes is a route this server serves. Nothing checked
    that a route §4 promises a tool relays to is called at all. Control X2 (`train_s5_review_2026-11-30.md`): with
    `miserver_attach_sae`'s `POST /api/saes/attach-set` call rewritten to the single attach, the contract consistency
    test, this file and the §4 recorder all stayed green, and the multi-SAE half of the tool was gone. Fails closed:
    no §4 endpoints (the mirror strips the contract: skipped there) or no extracted calls is an error, never a pass.
    """
    from tests.support.mcp_contract_rows import endpoints, normalise

    specified = endpoints()
    called: set[tuple[str, str]] = set()
    for surface in SURFACE_IDS:
        called |= {(method, normalise(path)) for method, path in _tool_calls(surface)}
    assert called, "no relay call extracted from miWorkbench: failing open"
    # A relay whose route miWorkbench's BACKEND issues (the tool asks the backend, which calls miServer: 055's weights
    # upload streams a file no tool argument may carry). Counted only when the parity exemption naming the backend
    # function holds: that function's own code issues the route (`backings.function_calls`).
    called |= _backend_relayed()
    awaited = awaited_relays.routes()
    arrived = sorted(awaited & called)
    assert not arrived, f"{arrived} are called by a miWorkbench relay now: delete them from awaited_relays.AWAITED"
    assert awaited <= specified, f"awaited routes with no §4 row: {sorted(awaited - specified)}"
    uncalled = sorted(specified - called - awaited)
    assert not uncalled, (
        "§4 of docs/mcp-contract.md names routes that no miWorkbench miserver_* relay calls, so the tool row "
        f"promises a relay that does not exist: {uncalled}. Wire the call in miWorkbench, or correct the row."
    )


def test_the_framework_allowance_reads_the_live_app():
    """The allowance is the app's own schema route and nothing else."""
    assert _framework_served() == {("GET", "/openapi.json")}


#: The miWorkbench relays that SERVE a circuit, and the one route each must call: the routes whose handlers carry the
#: late-bind weights refusal (train S-2, LATE-BIND-CIRCUITS, 2026-11-28; `tests/unit/api/test_circuit_late_bind_weights.py`
#: drives both). A relay that called another route, or several, would reach a serve that refusal does not guard.
CIRCUIT_SERVING_RELAYS = {
    "miserver_activate_circuit": [("POST", "/api/circuits/{circuit_id}/activate")],
    "miserver_set_circuit_intensity": [("PUT", "/api/circuits/active/intensity")],
}


def test_the_circuit_serving_relays_call_the_routes_that_refuse_a_late_bind():
    import ast

    module = TOOLS_DIR / SURFACES["miserver_circuits"]["module"]
    if not module.exists():
        _absent(f"miWorkbench checkout not found at {MIWORKBENCH} — set MIWORKBENCH_REPO")
    source = module.read_text()
    found = {
        node.name: [(VERB[m], p) for m, p in CALL.findall(ast.get_source_segment(source, node) or "")]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and node.name in CIRCUIT_SERVING_RELAYS
    }
    assert found == CIRCUIT_SERVING_RELAYS, found
    served = _served_routes("miserver_circuits")
    assert all(route in served for routes in CIRCUIT_SERVING_RELAYS.values() for route in routes)
