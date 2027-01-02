"""The contract's parity gap list (`docs/mcp-contract.md` §4m) is true of miServer's LIVE app (039 FR-39.31, FTASKS 9.3).

§4m lists what an agent deliberately cannot reach over MCP, with a reason per item. A list like that goes stale in
two silent ways: a route it names is renamed or removed (the list then forbids nothing), or a new route joins one of
its families with neither a tool nor a line here (an unlisted gap). Both are checked against `create_app()`, never a
scrape of the router files. The §4 inventory is the relayed side: `test_mcp_contract_consistency.py` checks it two-way
against miWorkbench's live registry, so "not in §4" means "no registered tool claims it".

The approval routes' reason is a behaviour, so it is driven: each one the list names, called with the agent header
through the live app, must refuse `approval_operator_only` and leave the request pending with nothing run.

On the public mirror `docs/mcp-contract.md` is stripped: the module skips loudly at collection.

Controls (2026-11-28, each restored from saved bytes; record in the 039 FTASKS 9.3 note):
  P1 the `Session transcripts` row deleted               → the FR-39.31 item check and the family check red
  P2 a listed route renamed (`/sample` → `/samples`)      → the served check red
  P3 `GET /api/probes/sessions` added to a §4 tool row    → the not-relayed check red
  P4 `refuse_agent(request)` removed from approve-batch   → the approve-batch refusal case red
  P5 a reason cut to a few words                          → the reason check red
"""

from __future__ import annotations

import re

import pytest

from tests.support.mcp_contract_rows import CONTRACT, endpoints, normalise
from tests.unit.approval_fixtures import AGENT, harness, make_model, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

if not CONTRACT.is_file():
    pytest.skip(f"{CONTRACT.name} is not in this checkout (the public mirror strips docs/): the parity gap list "
                "is checked in the private repository's CI", allow_module_level=True)

HEADING = "### 4m. "
_ENDPOINT = re.compile(r"`(GET|POST|PUT|PATCH|DELETE) (/[^`\s?]*)[^`]*`")
#: The three items FR-39.31 (and BRD-MILLM-BEHAVIOUR-RUNTIME-001 BR-043) require the list to hold.
FR_39_31_ITEMS = {"Admin UI views", "Approving one's own requests", "Session transcripts"}
APPROVING = "Approving one's own requests"
#: Route families the list covers in full: every served route under one is in §4 or in the list. `/api/jlens`
#: (ENH-016 046 FR-046.27, FTASKS 9.8): the one-way half of the contract check, run in the unit job; the two-way half
#: (`test_mcp_contract_consistency.py`) needs miWorkbench's registry and runs in the cross-repo job.
FAMILIES = ("/api/approvals", "/api/probes/sessions", "/api/jlens")


def _gap_rows() -> dict[str, dict]:
    lines = CONTRACT.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(HEADING)), None)
    assert start is not None, f"no {HEADING!r} heading in {CONTRACT.name}: the parity gap list is gone"
    end = next((i for i, line in enumerate(lines[start + 1:], start + 1) if line.startswith(("## ", "### "))),
               len(lines))
    out: dict[str, dict] = {}
    for line in lines[start:end]:
        if not line.startswith("|") or line.startswith(("| Gap |", "|---")):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) == 4, f"a §4m row is not four cells: {line[:120]}"
        out[cells[0]] = {
            "routes": {(m, normalise(p)) for m, p in _ENDPOINT.findall(cells[1])},
            "reason": cells[2],
        }
    return out


GAPS = _gap_rows()


@pytest.fixture(scope="module")
def served() -> set[tuple[str, str]]:
    from miserver.main import create_app

    paths = create_app().openapi()["paths"]
    out = {(m.upper(), normalise(p)) for p, ops in paths.items() for m in ops
           if m in ("get", "post", "put", "patch", "delete")}
    assert len(out) > 100, f"the live app served only {len(out)} routes: the probe sees nothing"
    return out


def _listed() -> set[tuple[str, str]]:
    return set().union(*(row["routes"] for row in GAPS.values()))


def test_the_items_fr_39_31_names_are_listed():
    assert FR_39_31_ITEMS <= set(GAPS), sorted(FR_39_31_ITEMS - set(GAPS))
    # 8 until v1.33 moved `GET /api/probes/sessions` to §4 (`miserver_probe_sessions`), 7 until v1.35 moved `DELETE
    # /api/probes/sessions/{}` (`miserver_delete_probe_session`, parity wave 1); the floor follows them.
    assert len(_listed()) >= 6, f"only {len(_listed())} routes parsed from §4m: the row format changed"


def test_every_item_has_a_reason():
    thin = sorted(name for name, row in GAPS.items() if len(row["reason"]) < 80)
    assert not thin, f"§4m items without a real reason: {thin}"


def test_every_listed_route_is_served(served):
    stale = sorted(_listed() - served)
    assert not stale, f"§4m lists routes the live app does not serve (renamed or removed?): {stale}"


def test_no_listed_route_is_relayed_by_a_tool():
    both = sorted(_listed() & endpoints())
    assert not both, f"§4m says no tool calls these, and a §4 tool row says one does: {both}"


@pytest.mark.parametrize("family", FAMILIES)
def test_every_served_route_of_a_family_is_relayed_or_listed(served, family):
    family_routes = {r for r in served if r[1] == family or r[1].startswith(family + "/")}
    assert family_routes, f"the live app serves nothing under {family}: the family moved"
    unlisted = sorted(family_routes - endpoints() - _listed())
    assert not unlisted, (f"served under {family} with no §4 tool row and no §4m line (an unlisted gap): "
                          f"{unlisted}")


async def _filed(h) -> str:
    h.holder["row"] = await make_model(h.db)
    h.make_resident(h.holder["row"])  # an unload of a model that is not loaded is refused at filing
    r = h.client.post(f"/api/models/{h.holder['row'].id}/unload", headers=AGENT)
    assert r.status_code == 202, r.text
    return r.json()["data"]["approval_id"]


@pytest.mark.parametrize("route", sorted(GAPS.get(APPROVING, {"routes": set()})["routes"]),
                         ids=lambda r: f"{r[0]} {r[1]}")
async def test_each_listed_approval_route_refuses_an_agent(harness, route):  # noqa: F811
    assert route[0] == "POST", route
    h = harness
    approval_id = await _filed(h)
    method, path = route
    if "{}" in path:
        r = h.client.post(path.replace("{}", approval_id), headers=AGENT)
    else:  # the batch route names its requests in the body
        r = h.client.post(path, json={"approval_ids": [approval_id]}, headers=AGENT)
    assert r.status_code == 403, r.text
    assert r.json()["error"]["code"] == "approval_operator_only"
    (stored,) = await rows(h.db)
    assert (stored.status, stored.decided_by, stored.decided_at) == ("pending", None, None)
    assert h.service.unload_model.await_count == 0


def test_the_approval_routes_are_parametrized():
    """A parse that found no approval route would parametrize the refusal test over nothing."""
    assert len(GAPS[APPROVING]["routes"]) >= 3, GAPS[APPROVING]["routes"]
