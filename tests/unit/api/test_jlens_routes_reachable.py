"""The ten J-Lens routes are in the LIVE app, and the status answers what the facts are (ENH-016 046 FR-046.24,
FR-046.25; FTASKS 7.5, 7.7, 7.8; NCs M12, M26).

The route table is the live app's OpenAPI document (`create_app()`, `register_routes`), never a scrape of the router
module: removing the `include_router` line empties it (M26). The three gated routes carry their `x-approval-action`.
The status after a mount, an override and a placement reports each fact, in the field names miForge reads
(`lenses[].{lens_id, slug, lens_sha256}`; `watchlists`, `profiles` empty until 047 and 048), and validates against its
model; the live answers-contract check of the test app also holds it to the committed contract. `lens_gate` is
carried on the readout and on the status (M12), and each gate state with its note on the lens, the list, the
status and a readout (FR-046.11).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from miserver.api.dependencies import get_inference_service
from miserver.api.schemas.jlens_answers import JLensStatus
from miserver.core.config import settings
from miserver.services import jlens_mount, jlens_readout, jlens_store, resident_identity
from tests.support import jlens_mount_fixtures as mf
from tests.support.parity.guard import live_routes
from tests.unit.batch_fixtures import app_with_db, client_for

TEN = {
    ("GET", "/api/jlens/lenses"),
    ("POST", "/api/jlens/lenses/import"),
    ("GET", "/api/jlens/lenses/{}"),
    ("DELETE", "/api/jlens/lenses/{}"),
    ("POST", "/api/jlens/lenses/{}/mount"),
    ("POST", "/api/jlens/lenses/{}/unmount"),
    ("POST", "/api/jlens/lenses/{}/override"),
    ("DELETE", "/api/jlens/lenses/{}/override/{}"),
    ("POST", "/api/jlens/readout"),
    ("GET", "/api/jlens/status"),
}
#: ENH-016 047 adds its watchlist routes phase by phase (FTDD §5); the set grows with each.
WATCHLISTS_047 = {
    ("POST", "/api/jlens/watchlists/import"),
    ("GET", "/api/jlens/watchlists"),
    ("GET", "/api/jlens/watchlists/{}"),
    ("POST", "/api/jlens/watchlists/{}/arm"),
    ("POST", "/api/jlens/watchlists/{}/disarm"),
    ("DELETE", "/api/jlens/watchlists/{}"),
    ("GET", "/api/jlens/watch-events"),
    ("GET", "/api/jlens/watch-events/{}"),
    ("DELETE", "/api/jlens/watch-events"),
}
#: Hub profiles (2026-12-18): the index read and the import of one listed file (test_jlens_hub_documents.py).
HUB_DOCUMENTS = {
    ("GET", "/api/jlens/hub-documents"),
    ("POST", "/api/jlens/hub-documents/import"),
}
GATED = {
    ("post", "/api/jlens/watchlists/{watchlist_id}/arm"): "jlens_ungated_use",
    ("post", "/api/jlens/lenses/{lens_id}/mount"): "jlens_mount",
    ("post", "/api/jlens/lenses/{lens_id}/override"): "jlens_ungated_use",
    ("delete", "/api/jlens/lenses/{lens_id}/override/{use_class}"): "jlens_override_revoke",
}


def test_the_live_app_serves_exactly_the_ten_routes():
    from miserver.main import create_app

    routes = {r for r in live_routes(create_app()) if r[1].startswith("/api/jlens")
              and not r[1].startswith("/api/jlens/profiles")}  # 048's six: test_jlens_profile_reachability.py
    assert routes == TEN | WATCHLISTS_047 | HUB_DOCUMENTS


def test_the_gated_routes_carry_their_action_in_the_openapi_document():
    from miserver.main import create_app

    paths = create_app().openapi()["paths"]
    marked = {(method, path): op["x-approval-action"] for path, ops in paths.items() if path.startswith("/api/jlens")
              and not path.startswith("/api/jlens/profiles")
              for method, op in ops.items() if isinstance(op, dict) and "x-approval-action" in op}
    assert marked == GATED


#: FR-046.27 AC "every 046 route has a typed answer": the answer model each route declares in the committed answers
#: contract (`test_answers_contract.py` pins the committed file to the live app, so this reads the registry's view).
TYPED = {
    "GET /api/jlens/lenses": "JLensList",
    "POST /api/jlens/lenses/import": "JLensDetail",
    "GET /api/jlens/lenses/{lens_id}": "JLensDetail",
    "DELETE /api/jlens/lenses/{lens_id}": "JLensDeleted",
    "POST /api/jlens/lenses/{lens_id}/mount": "JLensDetail",
    "POST /api/jlens/lenses/{lens_id}/unmount": "JLensUnmounted",
    "POST /api/jlens/lenses/{lens_id}/override": "JLensOverride",
    "DELETE /api/jlens/lenses/{lens_id}/override/{use_class}": "JLensOverrideRevoked",
    "POST /api/jlens/readout": "JLensReadout",
    "GET /api/jlens/status": "JLensStatus",
    # ENH-016 047
    "POST /api/jlens/watchlists/import": "WatchlistSummary",
    "GET /api/jlens/watchlists/{watchlist_id}": "WatchlistDetail",
    "POST /api/jlens/watchlists/{watchlist_id}/arm": "WatchlistArmed",
    "POST /api/jlens/watchlists/{watchlist_id}/disarm": "WatchlistSummary",
    "DELETE /api/jlens/watchlists/{watchlist_id}": "WatchlistDeleted",
    "GET /api/jlens/watch-events/{event_id}": "RecordedWatchEvent",
    "DELETE /api/jlens/watch-events": "WatchEventsCleared",
    "GET /api/jlens/hub-documents": "JLensHubDocumentIndex",
    "POST /api/jlens/hub-documents/import": "JLensHubDocumentImported",
}
#: The two list routes answer a typed page (`PageOf[...]`), not `ApiResponse[...]`.
PAGES = {
    "GET /api/jlens/watchlists": "PageOf_WatchlistListItem_",
    "GET /api/jlens/watch-events": "PageOf_RecordedWatchEvent_",
}


def test_every_jlens_route_has_its_typed_answer_and_the_gated_ones_their_202():
    import json
    from pathlib import Path

    doc = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miserver-answers-v1.json")
                     .read_text(encoding="utf-8"))
    jlens = {k: v for k, v in doc["responses"].items() if k.split(" ", 1)[1].startswith("/api/jlens")
             and not k.split(" ", 1)[1].startswith("/api/jlens/profiles")}
    assert {k: v["200"]["$ref"] for k, v in jlens.items()} == {
        **{k: f"#/$defs/ApiResponse_{model}_" for k, model in TYPED.items()},
        **{k: f"#/$defs/{page}" for k, page in PAGES.items()}}
    assert not [k for k in doc["excluded"] if "/api/jlens" in k]
    gated = {k: v["x-approval-action"] for k, v in jlens.items() if "202" in v}
    assert gated == {f"{m.upper()} {p}": a for (m, p), a in GATED.items()}
    assert all(jlens[k]["202"]["$ref"] == "#/$defs/ApiResponse_ApprovalPending_" for k in gated)


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()
    mf.clear()


@pytest.fixture
async def h(app_db, jroot, tmp_path, monkeypatch):
    loaded = mf.install()
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    case = mf.find_semantic_case(loaded.model, loaded.tokenizer, mf.host_of(p))
    monkeypatch.setattr(jlens_readout, "READOUT_CASES", mf.write_cases(tmp_path / "cases.json", default=case))
    mf.arm_acceptance(monkeypatch, tmp_path / "eval-sets", loaded.model, loaded.tokenizer, mf.host_of(p))
    inference = mf.RecordingInference()
    app = app_with_db(app_db, {get_inference_service: lambda: inference})
    return SimpleNamespace(app=app, db=app_db, row=row, loaded=loaded, root=jroot)


async def test_the_status_reports_each_fact_in_the_names_miforge_reads(h):
    async with client_for(h.app) as c:
        before = (await c.get("/api/jlens/status")).json()["data"]
        assert before["watchlists"] == [] and before["profiles"] == []
        assert before["weights_may_change"] is False
        assert before["served_identity"] == resident_identity.served_identity()
        lens = next(x for x in before["lenses"] if x["lens_id"] == h.row.id)
        assert (lens["mounted"], lens["placed"], lens["identity_check"], lens["uses"]) == (False, {}, None, [])
        assert (await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={"place_all": True})).status_code == 200
        granted = await c.post(f"/api/jlens/lenses/{h.row.id}/override",
                               json={"use_class": "watch", "reason": "fixture lens, no gate"})
        assert granted.status_code == 200, granted.text
        jlens_mount.register_use(h.row.id, jlens_mount.Owner("watch", "jw_0123456789ab"))
        r = await c.get("/api/jlens/status")
        listed = (await c.get("/api/jlens/lenses")).json()["data"]["lenses"]
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    JLensStatus.model_validate(data)
    lens = next(x for x in data["lenses"] if x["lens_id"] == h.row.id)
    assert {k: lens[k] for k in ("lens_id", "slug", "lens_sha256")} == {
        "lens_id": h.row.id, "slug": "tiny", "lens_sha256": h.row.lens_sha256}
    assert lens["model"] == mf.REPO and lens["lens_gate"] == "ungated"
    assert lens["mounted"] is True and lens["identity_check"] == "not_checked"
    assert lens["overrides"]["watch"]["id"] == granted.json()["data"]["id"] and lens["overrides"]["intervene"] is None
    (card, placed), = lens["placed"].items()
    assert card == "cpu" and placed["layers"] == list(mf.FITTED)
    assert placed["mb"] == round(len(mf.FITTED) * mf.D_MODEL * mf.D_MODEL * 2 / 2**20, 1)
    assert (lens["stale"], lens["stale_reason"], lens["file_changed"]) == (False, None, False)
    assert lens["uses"] == ["watch:jw_0123456789ab"]
    assert lens["validation"]["SEMANTIC"]["status"] == "pass"
    assert [x["id"] for x in listed] == [h.row.id]


async def test_weights_may_change_reads_the_attachment(h, monkeypatch):
    from miserver.services.weight_attachment import get_weight_service

    monkeypatch.setattr(get_weight_service(), "is_attached", lambda: True)
    async with client_for(h.app) as c:
        assert (await c.get("/api/jlens/status")).json()["data"]["weights_may_change"] is True


async def test_a_changed_file_reads_unmounted_and_changed_on_the_status(h):
    async with client_for(h.app) as c:
        assert (await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})).status_code == 200
        lens_file = jlens_store.lens_file(h.row)
        lens_file.write_bytes(lens_file.read_bytes() + b"\0")
        data = (await c.get("/api/jlens/status")).json()["data"]
    lens = next(x for x in data["lenses"] if x["lens_id"] == h.row.id)
    assert (lens["mounted"], lens["file_changed"]) == (False, True)


async def test_lens_gate_is_carried_on_the_readout(h):
    """M12."""
    async with client_for(h.app) as c:
        assert (await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})).status_code == 200
        r = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": mf.PROMPT, "types": ["logit"]})
    assert r.status_code == 200 and r.json()["data"]["lens_gate"] == "ungated"


GATE_CASES = [("go", None), ("go_at_larger_scale", "the claim set did not replicate at this scale"),
              ("no_go", None), (None, None)]


@pytest.mark.parametrize("decision, note", GATE_CASES, ids=["go", "go_at_larger_scale", "no_go", "ungated"])
async def test_each_gate_state_and_its_note_on_the_lens_the_status_and_a_readout(h, decision, note):
    """FR-046.11's AC: a fixture per state reads that state, and under go_at_larger_scale the note, on the lens, the
    status and a readout. The row is a handoff import: the gate bound to miWorkbench's LOCAL digest, which differs
    from the shipped one in `lens_sha256`, so nothing passes by the two agreeing (M41)."""
    import hashlib

    from sqlalchemy import update

    from miserver.db.models.jlens_lens import JLensLens
    from tests.support import jlens_fixtures as fx

    local = hashlib.sha256(b"miWorkbench's local lens file").hexdigest()
    assert local != h.row.lens_sha256
    doc = fx.handoff(shipped=h.row.lens_sha256, local=local, gate_decision=decision)
    async with h.db() as session:
        await session.execute(update(JLensLens).where(JLensLens.id == h.row.id).values(
            source="handoff", workbench_lens_sha256=local, gate=doc["gate"]))
        await session.commit()
    expected = {"lens_gate": decision or "ungated", "lens_gate_note": note}
    async with client_for(h.app) as c:
        assert (await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})).status_code == 200
        lens = (await c.get(f"/api/jlens/lenses/{h.row.id}")).json()["data"]
        listed = next(x for x in (await c.get("/api/jlens/lenses")).json()["data"]["lenses"] if x["id"] == h.row.id)
        status = next(x for x in (await c.get("/api/jlens/status")).json()["data"]["lenses"]
                      if x["lens_id"] == h.row.id)
        r = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": mf.PROMPT, "types": ["logit"]})
    assert r.status_code == 200, r.text
    for where, answer in (("lens", lens), ("list", listed), ("status", status), ("readout", r.json()["data"])):
        assert {k: answer[k] for k in expected} == expected, where


async def test_import_list_and_read_through_the_routes(h):
    directory = h.root / "incoming" / "second"
    from tests.support import jlens_fixtures as fx

    fx.write_lens_dir(directory, slug="second", payload=mf.payload(seed=7), d_model=mf.D_MODEL,
                      n_layers=mf.N_LAYERS, n_vocab=mf.VOCAB, config_extra=None)
    async with client_for(h.app) as c:
        imported = await c.post("/api/jlens/lenses/import", json={"local_path": str(directory)})
        assert imported.status_code == 200, imported.text
        new = imported.json()["data"]
        again = await c.post("/api/jlens/lenses/import", json={"local_path": str(directory)})
        both = await c.post("/api/jlens/lenses/import", json={"local_path": str(directory),
                                                              "hub": {"repo_id": "a/b", "path_in_repo": "x"}})
        outside = await c.post("/api/jlens/lenses/import", json={"local_path": "/etc"})
        read = await c.get(f"/api/jlens/lenses/{new['id']}")
        missing = await c.get("/api/jlens/lenses/jl_000000000000")
        listed = (await c.get("/api/jlens/lenses")).json()["data"]["lenses"]
    assert new["import_status"] == "imported" and new["slug"] == "second" and new["source"] == "local"
    assert again.json()["data"]["id"] == new["id"]  # one import per SHA-256
    assert both.status_code == 400 and both.json()["error"]["code"] == "JLENS_IMPORT_SOURCE"
    assert outside.status_code == 400 and outside.json()["error"]["code"] == "JLENS_PATH_OUTSIDE_ROOT"
    assert read.status_code == 200 and read.json()["data"]["lens_sha256"] == new["lens_sha256"]
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "JLENS_NOT_FOUND"
    assert {x["id"] for x in listed} == {h.row.id, new["id"]}


def test_r1_a_watchlist_with_no_lens_yet_is_a_valid_status_row():
    """Review 046 R1-9 (from the 047 build): a watchlist can be imported before its lens, so 047 lists it in the status
    with `lens_id: null`. Revision 7 carries the field nullable, so that is not a breaking change later: the model and
    the committed answers contract both accept it, and both still refuse a missing `watchlist_id`."""
    from tests.support import answer_validator

    # 047 adds `stale`, `stale_reason` and `admission`, always sent (revision 8).
    row = {"watchlist_id": "jw_0123456789ab", "name": "spiders", "armed": False, "lens_id": None, "stale": False,
           "stale_reason": None}
    status = {"served_identity": None, "weights_may_change": False, "lenses": [], "watchlists": [row], "profiles": [],
              "admission": None}
    assert JLensStatus.model_validate(status).watchlists[0].lens_id is None
    validator = answer_validator.validator_for("GET /api/jlens/status", "200")
    assert list(validator.iter_errors({"success": True, "data": status, "error": None})) == []
    broken = {**status, "watchlists": [{k: v for k, v in row.items() if k != "watchlist_id"}]}
    assert list(validator.iter_errors({"success": True, "data": broken, "error": None}))
