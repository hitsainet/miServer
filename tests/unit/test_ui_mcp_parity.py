"""The permanent UI/MCP parity guard for miServer's write routes, local half (ENH-014 PW0, miServer's share, folded into
train PW1-S-b, 2026-11-30; BRD BR-1 to BR-3, BR-6; PW0 FPRD FR-1, FR-5 to FR-9, FR-11, FR-12, FR-14 to FR-20, FR-24).

Operator rule UI-MCP-PARITY (2026-11-29): every operator capability exists in BOTH the admin UI and the MCP server. For
each write route the live app serves, the guard requires a mounted admin UI call (the generated index
`admin-ui/parity/ui-call-index.json`) and a deployed miWorkbench `miserver_*` relay, or a code-backed exemption
(`tests/support/parity/exemptions.py`), or a baseline row (`tests/support/parity/baseline.json`), which only shrinks.

THREE FILES, by what each needs (PW0 Q-E1, Q-E2; FR-21):
* this file, in the unit shards: the live app, the index, the UI side of the rule, the records, the OPERATOR_ONLY and
  COVERED backings driven through the live app, and the baseline;
* `test_ui_mcp_parity_relays.py`, in the `cross-repo-contract` job (miWorkbench checked out): the MCP side, the full
  two-side rule, the baseline equal to the open gaps, and the miWorkbench INTERNAL callers;
* `test_ui_mcp_parity_miforge.py`, in the `adapter-manifest-sync` job (miForge checked out): the miForge INTERNAL
  callers (the hot-update protocol, BRD D9).

Regenerating after a merge or a closed gap (the record `0xcc/reviews/train_pw1s-b_2026-11-30.md` §4 has the order):

    cd admin-ui && node scripts/parity/ui-call-index.mjs
    python -m tests.support.parity.regenerate --write      # baseline.json (needs miWorkbench beside this repo)

Controls: the record's table (an index call site removed, a relay registration removed, a dummy route, a reason-only
exemption, a refusal line removed, a twin re-pointed, a caller deleted, a baseline row left behind, the origin re-sealed
without its pin, and more).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess

import pytest

from tests.support.parity import backings, guard as g
from tests.support.parity.exemptions import EXEMPTIONS
from tests.unit.batch_fixtures import batch_db  # noqa: F401 - fixture

#: The sealed origin (PW0 FPRD Q-C1 (a)): `baseline_origin.json`'s sha256 and row count. Re-sealing is one visible diff
#: of the file AND these two lines (`python -m tests.support.parity.regenerate --seal`). Sealed empty at PW1-S-b's build;
#: re-sealed at its review with TEN rows by the operator's ruling ENH014-PW0-R1 (2026-11-30, about 7:15 AM ET): the
#: admin UI side of the model lease (3) and the `/v1` plane (7) is open, for a later train, each row citing its sweep row.
ORIGIN_SHA256 = "6af9e288d24d1731765c426b5e7d3383a663b4fe516566559b2db47d1ed3268f"
ORIGIN_ROWS = 10


@pytest.fixture(scope="module")
def served() -> set[g.Route]:
    return g.live_routes()


@pytest.fixture(scope="module")
def writes(served) -> set[g.Route]:
    return g.write_routes(served)


@pytest.fixture(scope="module")
def index() -> dict:
    return g.load_index()


@pytest.fixture(scope="module")
def ui(index) -> dict:
    return g.ui_routes(index)


@pytest.fixture(scope="module")
def baseline() -> list[g.BaselineRow]:
    return g.load_baseline()


# ── FR-20: the guard can see ─────────────────────────────────────────────────────────────────────────────────────

class TestTheGuardCanSee:
    """A blind probe agrees with everything: each input must show known-true values before any comparison."""

    def test_the_route_table_holds_named_write_routes(self, writes):
        assert len(writes) > 100, len(writes)
        assert {("POST", "/api/models/{}/load"), ("PATCH", "/api/profiles/{}"), ("DELETE", "/v1/files/{}")} <= writes

    def test_the_index_holds_named_call_sites(self, index, ui):
        assert index["counts"]["entries"] > 100, index["counts"]
        assert any(s.startswith("src/services/api.ts:") for s in ui[("POST", "/api/models/{}/load")])
        # the circuits module's own client, a finite-union path (`circuitSensingApi.setEnabled`), `requestJson`:
        assert any(s.startswith("src/services/circuits.ts:") for s in ui[("POST", "/api/circuits/{}/activate")])
        assert {("POST", "/api/circuit-sensing/{}/enable"), ("POST", "/api/circuit-sensing/{}/disable")} <= set(ui)
        assert ("POST", "/api/health/circuits/{}/reset") in ui

    def test_the_contract_holds_the_write_routes(self):
        assert len(g.write_routes(g.contract_routes())) > 100


# ── FR-1, FR-6, FR-8: the inputs agree with the app ──────────────────────────────────────────────────────────────

def test_the_served_routes_are_the_answers_contracts(served):
    """FR-1: the live route table equals the committed answers contract, both directions. The cross-repo jobs read
    the routes from the contract, so this is what makes their reading the live app's."""
    contract = g.contract_routes()
    assert served - contract == set(), sorted(served - contract)
    assert contract - served == set(), sorted(contract - served)


def test_a_write_route_dropped_from_a_copy_of_the_contract_is_named(served, tmp_path):
    """FR-1's second control, as a fixture: a copy of the contract missing one write route differs, naming it."""
    doc = json.loads(g.ANSWERS_PATH.read_text(encoding="utf-8"))
    dropped = copy.deepcopy(doc)
    key = "DELETE /v1/files/{file_id}"
    del dropped["responses"][key]
    copy_path = tmp_path / "answers.json"
    copy_path.write_text(json.dumps(dropped), encoding="utf-8")
    assert served - g.contract_routes(copy_path) == {("DELETE", "/v1/files/{}")}


def test_the_index_has_no_unresolved_call(index):
    """FR-6 / Q-A3 (a): every network primitive is a resolved call, a declared wrapper's body, or external."""
    assert index["unresolved"] == [], "\n".join(f"{u['site']}: {u['reason']}" for u in index["unresolved"])


def test_every_ui_call_reaches_a_served_route(index, served):
    """FR-8 / Q-A4 (a): a mounted call to a route the app does not serve (a wrong method: the profile edit's PUT to a
    PATCH-only route, sweep §Cross-cutting) is a red naming its call site."""
    bad = sorted({(e["method"], e["path"], e["site"]) for e in index["entries"]
                  if (e["method"], g.normalise(e["path"])) not in served})
    assert not bad, "UI calls to routes the app does not serve:\n  " + "\n  ".join(f"{m} {p} at {s}" for m, p, s in bad)


def test_a_method_flip_is_a_call_to_no_route(served):
    """FR-8's control as a fixture: the profile edit sent as PUT reaches no served route."""
    assert ("PATCH", "/api/profiles/{}") in served and ("PUT", "/api/profiles/{}") not in served


def test_no_call_leaves_the_server(index):
    assert index["external"] == []


def test_the_socket_events_are_room_joins(index):
    """PW0 OQ-8: a write reached through a socket would be invisible to an HTTP index. The mounted UI emits only the
    room joins; a new event is a red until a person decides whether it writes."""
    assert set(g.socket_events(index)) == g.SOCKET_EVENTS, g.socket_events(index)


def test_the_index_is_the_generators(index):
    """The backend reads a committed file; the admin UI test `src/test/uiCallIndex.test.ts` and the frontend job's
    drift step prove it current (FR-7). Here: the file is the generator's own kind and names its entry and wrappers."""
    assert index["entry"] == "src/main.tsx"
    # 055 debt (2026-12-28): `requestUpload`, the weights upload with progress (XMLHttpRequest).
    assert index["wrappers"] == ["src/services/api.ts#request", "src/services/api.ts#requestJson",
                                 "src/services/api.ts#requestPage", "src/services/api.ts#requestUpload"]
    assert index["socket_wrappers"] == ["src/services/socket.ts#SocketClient.emit"]


# ── FR-9: the two-side rule, the UI side (the MCP side needs miWorkbench: test_ui_mcp_parity_relays.py) ─────────────

@pytest.fixture(scope="module")
def findings(writes, ui, baseline):
    return g.evaluate(writes, ui, None, EXEMPTIONS, baseline, sides=("ui",))


class TestEveryWriteRouteHasItsUiSide:
    def test_no_gap(self, findings):
        assert not findings.gaps, findings.message("gaps")

    def test_no_contradiction(self, findings):
        assert not findings.contradictions, findings.message("contradictions")

    def test_no_stale_record(self, findings):
        assert not findings.stale, findings.message("stale")


#: 056 FR-056.50: every route of the barrier-steering control, and the admin UI client function that calls it.
BARRIER_UI_ROUTES = [
    ("POST", "/api/probes/{}/steer", "arm"), ("POST", "/api/probes/{}/steer/disarm", "disarm"),
    ("GET", "/api/probes/{}/steer/preview", "preview"), ("GET", "/api/probes/steering", "status"),
    ("GET", "/api/probes/steering/captures", "captures"),
]


@pytest.mark.parametrize("method,path,call", BARRIER_UI_ROUTES, ids=[r[2] for r in BARRIER_UI_ROUTES])
def test_each_barrier_steering_route_keeps_its_ui_call(method, path, call, index, served, writes, baseline):
    """FR-056.50 AC, one case per route. The guard itself covers writes only, so a read whose UI call disappeared would
    pass it: each row is asserted here by the client function that makes it. For the writes, removing the row from
    a copy of the index is a gap naming the route."""
    route = (method, path)
    assert route in served
    rows = [e for e in index["entries"] if (e["method"], g.normalise(e["path"])) == route]
    assert rows and {e["container"] for e in rows} == {f"src/services/barrierSteering.ts#barrierSteeringApi.{call}"}, rows
    if method != "GET":
        without = {**index, "entries": [e for e in index["entries"] if e not in rows]}
        found = g.evaluate(writes, g.ui_routes(without), None, EXEMPTIONS, baseline, sides=("ui",))
        assert [x for x in found.gaps if f"{method} {path}" in x], found.gaps


# ── FR-11: the records ───────────────────────────────────────────────────────────────────────────────────────────

def test_every_exemption_record_is_complete():
    problems = [p for e in EXEMPTIONS for p in g.validate_exemption(e)]
    assert not problems, problems


def test_one_record_per_route_and_side():
    keys = [(e.route, e.side) for e in EXEMPTIONS]
    assert len(keys) == len(set(keys)), sorted(k for k in keys if keys.count(k) > 1)


def test_the_kinds_present_are_each_driven():
    """One check per kind present (BR-2); DECISION is checked against the architecture record, and on a fixture below."""
    kinds = {e.kind for e in EXEMPTIONS}
    assert kinds == {"OPERATOR_ONLY", "COVERED", "INTERNAL", "DECISION"}, kinds


@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "DECISION"], ids=lambda e: f"{e.path}-{e.side}")
def test_a_decision_is_in_the_architecture_record(e):
    record = backings.padr_path(g.REPO_ROOT)
    if record is None:
        pytest.skip("0xcc/ is not here: the public mirror leaves it out")
    assert backings.check_decision(e, record.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("bad, why", [
    (dict(kind="BECAUSE"), "kind"),
    (dict(backing={}), "backing"),
    (dict(source=""), "source"),
    (dict(reason=""), "reason"),
    (dict(kind="OPERATOR_ONLY", backing={"reason": "the operator's"}), "backing"),
    (dict(kind="INTERNAL", backing={"repo": "miAssist", "caller": "x#y", "proof": "function_calls"}), "repo"),
    (dict(kind="INTERNAL", backing={"repo": "miWorkbench", "proof": "relay_tool",
                                    "caller": "backend/src/services/miserver_read.py#SessionReader.sample"}), "proof"),
    # ENH014-PW0-R1: a relay is the MCP side; naming it as the caller of the UI side is circular.
    (dict(kind="INTERNAL", backing={"repo": "miWorkbench", "proof": "function_calls",
                                    "caller": "backend/src/mcp_server/tools/miserver_inference.py#miserver_generate"}),
     "ENH014-PW0-R1"),
    (dict(field="name"), "FR-10"),
])
def test_a_record_that_is_only_a_reason_is_refused(bad, why):
    """BR-1's fourth control as a fixture: a reason never stands in for a backing."""
    base = dict(method="POST", path="/api/x", side="mcp", kind="OPERATOR_ONLY",
                backing={"refusal_code": "x_only", "status": 403, "drive": {"path": "/api/x"}, "service": "m:f"},
                reason="r", source="sweep miServer 1")
    base.update(bad)
    problems = g.validate_exemption(g.Exemption(**base))
    assert any(why in p for p in problems), problems


# ── FR-12, FR-14: the driven backings ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "OPERATOR_ONLY"], ids=lambda e: f"{e.method} {e.path}")
async def test_operator_only_is_driven(e, batch_db, monkeypatch):  # noqa: F811
    assert await backings.check_operator_only(e, batch_db, monkeypatch) == []


@pytest.mark.parametrize("e", [e for e in EXEMPTIONS if e.kind == "COVERED"],
                         ids=lambda e: f"{e.method} {e.path} {e.side}")
async def test_covered_reaches_the_twins_service(e, batch_db, monkeypatch):  # noqa: F811
    assert await backings.check_covered(e, batch_db, monkeypatch) == []


async def test_an_operator_only_record_whose_route_runs_the_service_is_refused(batch_db, monkeypatch):  # noqa: F811
    """FR-12's control as a fixture: a record naming a route that does NOT refuse an agent (the token test runs the
    saved-token check for an agent with no body) fails, naming the status and the service."""
    e = g.Exemption("POST", "/api/settings/hf-token/test", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "settings_operator_only", "status": 403, "drive": {"path": "/api/settings/hf-token/test"},
        "service": "miserver.services.hf_token:check_token"}, "r", "D1")
    problems = await backings.check_operator_only(e, batch_db, monkeypatch)
    assert problems and "not 403" in problems[0], problems


async def test_an_operator_only_record_whose_route_writes_rows_is_refused(batch_db, monkeypatch):  # noqa: F811
    """PW1-S-b review (control P2 survived): a route that writes for an agent, through a function the record does not
    name, fails on its rows as well as its status (an ordinary environment key is agent-writable)."""
    e = g.Exemption("PUT", "/api/environment/{key}", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "settings_operator_only", "status": 403,
        "drive": {"method": "PUT", "path": "/api/environment/MAX_PENDING_REQUESTS", "json": {"value": 3}},
        "service": "miserver.services.hf_token:save_token"}, "r", "D1")
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "MAX_PENDING_REQUESTS", settings.MAX_PENDING_REQUESTS)
    problems = await backings.check_operator_only(e, batch_db, monkeypatch)
    assert any("changed rows in" in p and "env_overrides" in p for p in problems), problems


async def test_an_operator_only_seed_must_land(batch_db, monkeypatch):  # noqa: F811
    """PW1-S-b review (control P5 survived): the HF token records seed a saved token so a refused save or clear has a
    row to leave alone; the check refuses a record whose seed is not in the database when it drives."""
    e = next(x for x in EXEMPTIONS if x.method == "DELETE" and x.path == "/api/settings/hf-token")
    assert e.backing.get("seed"), "the clear's record must seed a saved token"
    monkeypatch.setattr(backings, "_seed", _seeds_nothing_but_names(e))
    problems = await backings.check_operator_only(e, batch_db, monkeypatch)
    assert any("seed did not land" in p for p in problems), problems


def _seeds_nothing_but_names(e):
    async def _fake(factory, rows):
        return {"app_settings"}
    return _fake


async def test_no_row_changed_reads_content_not_counts(batch_db):  # noqa: F811
    """PW1-S-b review: OPERATOR_ONLY's "no row changed" compares each table's rows, so an UPDATE that keeps every count
    (a refused save over a saved token) is still seen."""
    from sqlalchemy import update

    from miserver.db.models.app_setting import AppSetting

    await backings._seed(batch_db, [("miserver.db.models.app_setting:AppSetting",
                                     {"key": "hf_token", "value": "before", "updated_at": "@now"})])
    before = await backings._row_counts(batch_db)
    async with batch_db() as session:
        await session.execute(update(AppSetting).where(AppSetting.key == "hf_token").values(value="after"))
        await session.commit()
    after = await backings._row_counts(batch_db)
    assert after["app_settings"] != before["app_settings"]
    assert after["app_settings"].split(":")[0] == before["app_settings"].split(":")[0] == "1"


async def test_a_covered_record_whose_twin_sends_other_arguments_is_refused(batch_db, monkeypatch):  # noqa: F811
    """PW1-S-b review (control P1 survived): one call each is not enough; the twins must call the shared service with
    EQUAL arguments. The per-key write of INFO and the one-save write of DEBUG reach `save_changes` once each, apart."""
    e = g.Exemption("PUT", "/api/environment/{key}", "mcp", "COVERED", {
        "twin": "PUT /api/environment", "service": "function:miserver.services.runtime_settings:save_changes",
        "drive": {"method": "PUT", "path": "/api/environment/LOG_LEVEL", "json": {"value": "INFO", "reason": "p"}},
        "twin_drive": {"method": "PUT", "path": "/api/environment",
                       "json": {"values": {"LOG_LEVEL": "DEBUG"}, "reset": [], "reason": "p"}}}, "r", "sweep miServer 23")
    problems = await backings.check_covered(e, batch_db, monkeypatch)
    assert any("different arguments" in p for p in problems), problems


def test_covered_compares_a_model_argument_by_its_content():
    """PW1-S-b review: a pydantic argument is compared by its dump, so two twins passing differently filled models
    differ; only what is not data (a session, a request) is dropped."""
    from miserver.api.schemas.monitoring import ConfigureMonitoringRequest

    a = backings._call_shape(((ConfigureMonitoringRequest(top_k=5),), {}))
    b = backings._call_shape(((ConfigureMonitoringRequest(top_k=6),), {}))
    assert a != b
    assert backings._call_shape(((object(),), {})) == backings._call_shape(((object(),), {}))


async def test_a_covered_record_whose_twin_reaches_another_service_is_refused(batch_db, monkeypatch):  # noqa: F811
    """FR-14's control as a fixture: the environment write and the HF token save are not twins."""
    e = g.Exemption("PUT", "/api/environment/{key}", "mcp", "COVERED", {
        "twin": "PUT /api/settings/hf-token", "service": "function:miserver.services.runtime_settings:save_changes",
        "drive": {"method": "PUT", "path": "/api/environment/LOG_LEVEL", "json": {"value": "INFO"}},
        "twin_drive": {"method": "PUT", "path": "/api/settings/hf-token", "json": {"token": "hf_x"}}}, "r", "D1")
    problems = await backings.check_covered(e, batch_db, monkeypatch)
    assert any("twin" in p and "0 time(s)" in p for p in problems), problems


# ── FR-13, FR-15 on fixtures (the real INTERNAL records run in the cross-repo files) ─────────────────────────────

def test_function_calls_reads_a_verb_and_a_module_constant():
    source = ('SAMPLE = "/api/probes/sessions/sample"\n'
              'class Reader:\n'
              '    def sample(self, body):\n'
              '        return self._call("POST", SAMPLE, json=body)\n'
              '    def other(self, sid):\n'
              '        return self.client.delete(f"/api/probes/sessions/{sid}")\n')
    assert backings.function_calls(source, "Reader.sample") == {("POST", "/api/probes/sessions/sample")}
    assert backings.function_calls(source, "Reader.other") == {("DELETE", "/api/probes/sessions/{}")}
    assert backings.function_calls(source, "Reader.gone") is None


def test_an_op_table_caller_needs_the_entry_the_read_and_a_call_site(tmp_path):
    client = tmp_path / "src" / "client.py"
    client.parent.mkdir(parents=True)
    client.write_text('OPS = {"attach": ("POST", "/api/weights/attach", "R-01.1")}\n'
                      'class WeightsClient:\n'
                      '    def call(self, op, body=None):\n'
                      '        method, path, _ = OPS[op]\n'
                      '        return self._client.request(method, path)\n')
    (tmp_path / "src" / "attach.py").write_text("def run(client):\n    client.call('attach')\n")
    e = g.Exemption("POST", "/api/weights/attach", "ui", "INTERNAL", {
        "repo": "miForge", "caller": "src/client.py#WeightsClient.call", "proof": "op_table", "table": "OPS",
        "op": "attach", "call_sites_under": "src"}, "r", "D9")
    assert backings.check_internal(e, tmp_path) == []
    (tmp_path / "src" / "attach.py").write_text("def run(client):\n    pass\n")
    assert any("dead" in p for p in backings.check_internal(e, tmp_path))


def test_a_decision_must_be_dated_and_name_the_route():
    """FR-15's control as a fixture: a row that does not name the route, or has no date, or is absent, is refused."""
    table = ("## Parity decisions\n\n| Id | Date (ET) | Routes | Decision |\n|---|---|---|---|\n"
             "| PD-9 | 2026-11-30 | `POST /api/other` | x |\n| PD-8 | soon | `POST /api/x` | x |\n"
             "| PD-7 | 2026-11-30 | `POST /api/x` | x |\n")

    def e(decision):
        return g.Exemption("POST", "/api/x", "ui", "DECISION", {"decision": decision}, "r", "PW0-R1")

    assert any("does not name" in p for p in backings.check_decision(e("PD-9"), table))
    assert any("no date" in p for p in backings.check_decision(e("PD-8"), table))
    assert backings.check_decision(e("PD-7"), table) == []
    assert any("not in the PADR" in p for p in backings.check_decision(e("PD-6"), table))


# ── FR-16 to FR-18: the baseline only shrinks ────────────────────────────────────────────────────────────────────

def test_every_baseline_row_is_valid(baseline):
    problems = [p for r in baseline for p in g.validate_row(r)]
    assert not problems, problems
    keys = [r.key() for r in baseline]
    assert len(keys) == len(set(keys)), "a baseline row is listed twice"


def test_the_baseline_file_is_in_its_one_form(baseline):
    assert g.BASELINE_PATH.read_text(encoding="utf-8") == g.baseline_text(baseline), \
        "baseline.json is not in its sorted form: python -m tests.support.parity.regenerate --write"


def test_the_origin_is_sealed():
    """Q-C1 (a): a row added to the origin without re-pinning its digest and count is a red."""
    text = g.ORIGIN_PATH.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == ORIGIN_SHA256
    assert len(json.loads(text)["rows"]) == ORIGIN_ROWS


def test_the_baseline_is_a_subset_of_the_origin(baseline):
    """A new gap cannot be parked in the baseline: every row must be in the sealed origin."""
    origin = {r.key() for r in g.load_baseline(g.ORIGIN_PATH)}
    extra = sorted(r.key() for r in baseline if r.key() not in origin)
    assert not extra, f"baseline rows not in the sealed origin (a new route cannot be baselined): {extra}"


def _base_ref() -> str | None:
    """`$PARITY_BASE`, else the merge base with origin/main, else the parent (a push to main checks out depth 2)."""
    if os.environ.get("PARITY_BASE"):
        return os.environ["PARITY_BASE"]

    def git(*args: str) -> str | None:
        done = subprocess.run(["git", "-C", str(g.REPO_ROOT), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    base = git("merge-base", "HEAD", "origin/main")
    if base and base != head:
        return base
    return git("rev-parse", "HEAD~1")


def test_the_baseline_did_not_grow_against_the_merge_base(baseline):
    """Q-C1 (a), the third check: no row is added against the merge base (or the parent). The public mirror is one
    orphan commit, so this skips there; under the require switch a missing history is a red."""
    base = _base_ref()
    if base is None:
        if g.require_cross_repo():
            pytest.fail("no git history to compare the baseline with (fetch the parent: fetch-depth 2)")
        pytest.skip("UNVERIFIED, not verified-clean: no parent or merge base (the mirror is a parentless snapshot)")
    rel = g.BASELINE_PATH.relative_to(g.REPO_ROOT).as_posix()
    shown = subprocess.run(["git", "-C", str(g.REPO_ROOT), "show", f"{base}:{rel}"], capture_output=True, text=True)
    if shown.returncode != 0:
        exists = subprocess.run(["git", "-C", str(g.REPO_ROOT), "cat-file", "-e", base], capture_output=True)
        if exists.returncode != 0:
            if g.require_cross_repo():
                pytest.fail(f"{base} is not in this clone (shallow history)")
            pytest.skip(f"UNVERIFIED: {base} is not in this clone (shallow history)")
        return  # this commit introduces the baseline: the origin seal applies
    before = {r.key() for r in g.parse_baseline(shown.stdout, f"{base[:12]}:{rel}")}
    grew = sorted(r.key() for r in baseline if r.key() not in before)
    assert not grew, f"baseline rows added since {base[:12]}: {grew}"


def test_the_baseline_is_empty(baseline):
    """BR-3 / Q-C3 (a): at ENH-014's close the baseline is empty. Sealed empty at PW1-S-b's build; re-sealed with the
    ten client-plane UI rows by ENH014-PW0-R1 (operator, 2026-11-30); train S-7 built three and UI7
    (ENH015-MISERVER-UI7, 2026-12-13) the last seven, so it is empty again."""
    assert baseline == []


# ── FR-24 and FR-9's kinds, on fixtures ──────────────────────────────────────────────────────────────────────────

class TestTheRuleOnFixtures:
    ROUTE = ("POST", "/api/__parity_dummy")

    def test_a_route_with_neither_side_is_two_gaps_naming_the_fixes(self):
        """BR-1's dummy-route control as a fixture: a new write route with neither side is two gaps."""
        f = g.evaluate({self.ROUTE}, {}, {}, [], [])
        assert len(f.gaps) == 2 and all("__parity_dummy" in x for x in f.gaps)
        msg = f.message("gaps")
        assert "side ui" in msg and "side mcp" in msg and "exemptions.py" in msg and "regenerate" in msg

    def test_a_row_for_a_present_side_is_a_contradiction(self):
        row = g.BaselineRow("POST", "/api/__parity_dummy", "ui", "PW1", "sweep miServer 1")
        f = g.evaluate({self.ROUTE}, {self.ROUTE: ["src/x.ts:1"]}, {self.ROUTE: {"t"}}, [], [row])
        assert f.contradictions and "src/x.ts:1" in f.contradictions[0] and not f.gaps

    def test_a_row_for_an_unserved_route_is_stale(self):
        row = g.BaselineRow("POST", "/api/__gone", "ui", "PW1", "sweep miServer 1")
        f = g.evaluate(set(), {}, {}, [], [row])
        assert f.stale and "__gone" in f.stale[0]

    def test_an_unmounted_call_is_not_a_ui_side(self):
        index = {"entries": [], "unmounted": [{"method": "POST", "path": "/api/__parity_dummy", "site": "x:1"}]}
        assert g.ui_routes(index) == {}

    def test_the_mcp_side_cannot_be_asked_for_unread(self):
        with pytest.raises(ValueError):
            g.evaluate({self.ROUTE}, {}, None, [], [])


def test_no_input_is_miassists():
    """FR-5 / D15b: miAssist never counts. No input path of the guard is under a miAssist checkout, and no exemption
    names a miAssist caller."""
    inputs = [g.INDEX_PATH, g.ANSWERS_PATH, g.BASELINE_PATH, g.ORIGIN_PATH]
    assert not [p for p in inputs if "miassist" in str(p).lower()]
    assert all("miassist" not in str(e.backing.get("repo", "")).lower() for e in EXEMPTIONS)


# ── FR-19 (deviation): §4m stays agent documentation, and cannot disagree with the guard ─────────────────────────

_SECTION_4M = "### 4m. "
_ENDPOINT = re.compile(r"`(POST|PUT|PATCH|DELETE) (/[^`\s?]*)[^`]*`")
#: §4m's items whose write routes the guard owns, and the exemption kind each must have on the MCP side.
_4M_KINDS = {"Approving one's own requests": "OPERATOR_ONLY", "Session timeline and sampling": "INTERNAL"}


def test_every_write_route_section_4m_names_is_an_exemption_of_its_kind():
    """PW0 FR-19 asks that §4m hold no write route. §4m is the MCP contract's text for AGENTS (what they cannot reach
    and what to use instead), so it stays; the guard's record is the authority, and this test holds the two equal:
    each write route §4m lists has an MCP-side exemption of the kind its item says."""
    from tests.support.mcp_contract_rows import CONTRACT

    if not CONTRACT.is_file():
        pytest.skip("docs/mcp-contract.md is stripped on the public mirror: §4m is checked in the private CI")
    lines = CONTRACT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(_SECTION_4M))
    end = next((i for i, line in enumerate(lines[start + 1:], start + 1) if line.startswith(("## ", "### "))),
               len(lines))
    listed: dict[g.Route, str] = {}
    for line in lines[start:end]:
        if line.startswith("| ") and not line.startswith(("| Gap |", "|---")):
            item, routes = [c.strip() for c in line.strip().strip("|").split("|")][:2]
            for method, path in _ENDPOINT.findall(routes):
                listed[(method, g.normalise(path))] = item
    assert len(listed) >= 4, listed
    kinds = {e.route: e.kind for e in EXEMPTIONS if e.side == "mcp"}
    wrong = sorted((r, item, kinds.get(r)) for r, item in listed.items() if kinds.get(r) != _4M_KINDS.get(item))
    assert not wrong, f"§4m write routes without an MCP-side exemption of their item's kind: {wrong}"
