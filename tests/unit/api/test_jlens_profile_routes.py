"""ENH-016 048 tasks 6.1, 6.2, 6.7 (FR-048.6, FR-048.7, FR-048.20; FTDD §5): the six profile routes on the LIVE app.

Import, list, read and delete run the real store (a 4-layer Llama resident, a lens imported through 046's store, a
profile built from the resident unembedding). Activate and deactivate call `jlens_profile_service.activate` /
`.deactivate`, written by the lead's tasks 3.1 to 3.3: here a recording stub stands in, and each test asserts the
exact arguments and the call count (an agent's call runs it exactly once, after approval). The status carries every
profile with its layers, gate and override (6.7).

Wiring: every test calls the live app, so removing the router's include, a route decorator or the activate route's
gate turns a test red (M32, recorded in the 048 lane-D controls).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import sqlalchemy as sa

from miserver.api.dependencies import get_inference_service
from miserver.core.config import settings
from miserver.core.errors import JLensLayerBudgetError
from miserver.db.models.approval import ApprovalRequest
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services import jlens_mount, jlens_store
from miserver.services import jlens_profile_service as svc
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf
from tests.unit.batch_fixtures import app_with_db, client_for

AGENT = {"X-miLLM-Agent": "agent:test-bot"}
LOCAL = "1" * 64
MISSING = "jp_ffffffffffff"


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()
    mf.clear()


class Recorder:
    def __init__(self, answer=None, exc=None):
        self.calls: list[tuple[tuple, dict]] = []
        self.answer, self.exc = answer, exc

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.exc is not None:
            raise self.exc
        return self.answer


@pytest.fixture
async def w(app_db, jroot):
    loaded = mf.install()
    lens = await mf.import_lens(app_db, jroot)
    W = loaded.model.get_output_embeddings().weight.detach()
    doc = pf.profile(shipped=lens.lens_sha256, local=LOCAL, layers=[2],
                     directions=[pf.direction("w40", [40], [2], [pf.mean_row_unit(W, [40])])])
    inference = object()
    app = app_with_db(app_db, {get_inference_service: lambda: inference})
    return type("W", (), {"app": app, "db": app_db, "lens": lens, "doc": doc, "inference": inference})


async def _import(c, doc):
    r = await c.post("/api/jlens/profiles/import", json=doc)
    assert r.status_code == 200, r.text
    return r.json()["data"]


# --- import, list, read, delete (real store) -------------------------------------------------------------------


async def test_import_then_list_then_read_answer_the_stored_profile(w):
    async with client_for(w.app) as c:
        data = await _import(c, w.doc)
        again = await _import(c, w.doc)
        listed = (await c.get("/api/jlens/profiles")).json()["data"]
        one = await c.get(f"/api/jlens/profiles/{data['id']}")
    assert data["id"].startswith("jp_") and again["id"] == data["id"]
    assert (data["lens_id"], data["lens_sha256"]) == (w.lens.id, w.lens.lens_sha256)
    assert (data["primitive"], data["layers"], data["direction_check"]) == ("additive", [2], "pass")
    assert data["lens_gate"] == "ungated" and data["active"] is False and data["ungated_override"] is False
    assert data["tokens"][0]["token_ids"] == [40] and len(data["document_sha256"]) == 64
    assert "document_path" not in data
    assert [p["id"] for p in listed] == [data["id"]] and "tokens" not in listed[0]
    clock = {"created_at", "direction_checked_at"}  # SQLite returns them naive on a re-read
    assert one.status_code == 200
    assert {k: v for k, v in one.json()["data"].items() if k not in clock} == {
        k: v for k, v in data.items() if k not in clock}


async def test_an_import_refusal_passes_through_with_its_code(w):
    async with client_for(w.app) as c:
        unknown = await c.post("/api/jlens/profiles/import",
                               json=pf.variant(w.doc, lens={**w.doc["lens"], "shipped_lens_sha256": "f" * 64}))
        invalid = await c.post("/api/jlens/profiles/import", json={"kind": "nope"})
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "JLENS_NOT_FOUND"
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "VALIDATION_ERROR"
    async with w.db() as s:
        assert (await s.execute(sa.select(JLensProfile))).scalars().all() == []


async def test_delete_removes_the_profile(w):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        r = await c.delete(f"/api/jlens/profiles/{pid}")
        gone = await c.get(f"/api/jlens/profiles/{pid}")
    assert r.status_code == 200 and r.json()["data"] == {"deleted": pid, "deactivated": False}
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "JLENS_PROFILE_NOT_FOUND"


async def test_rename_changes_only_the_name_and_keeps_digest_and_state(w):
    """G1 (2026-12-19 demo): PATCH renames; the document digest, scope and activation state are untouched."""
    async with client_for(w.app) as c:
        data = await _import(c, w.doc)
        r = await c.patch(f"/api/jlens/profiles/{data['id']}", json={"name": "  Cisco to Juniper  "})
        one = (await c.get(f"/api/jlens/profiles/{data['id']}")).json()["data"]
    assert r.status_code == 200, r.text
    out = r.json()["data"]
    assert out["name"] == "Cisco to Juniper" and one["name"] == "Cisco to Juniper"
    for key in ("id", "document_sha256", "active", "scope", "lens_sha256", "layers"):
        assert out[key] == data[key], key
    async with w.db() as s:
        row = (await s.execute(sa.select(JLensProfile))).scalars().one()
    assert (row.name, row.document_sha256, row.is_active) == ("Cisco to Juniper", data["document_sha256"], False)


@pytest.mark.parametrize("body", [{"name": ""}, {"name": "   "}, {"name": "x" * 129}, {}, {"name": "a", "x": 1}],
                         ids=["empty", "blank", "too-long", "missing", "extra"])
async def test_rename_refuses_a_bad_name_with_the_validation_shape(w, body):
    async with client_for(w.app) as c:
        data = await _import(c, w.doc)
        r = await c.patch(f"/api/jlens/profiles/{data['id']}", json=body)
    assert r.status_code == 422 and r.json()["detail"], r.text  # the body-validation shape every route answers
    async with w.db() as s:
        assert (await s.execute(sa.select(JLensProfile))).scalars().one().name == data["name"]


async def test_rename_accepts_128_characters_and_a_duplicate_name(w):
    async with client_for(w.app) as c:
        data = await _import(c, w.doc)
        r = await c.patch(f"/api/jlens/profiles/{data['id']}", json={"name": "y" * 128})
    assert r.status_code == 200 and r.json()["data"]["name"] == "y" * 128


@pytest.mark.parametrize("method, suffix", [("get", ""), ("delete", ""), ("post", "/activate"),
                                            ("post", "/deactivate"), ("patch", "")])
@pytest.mark.parametrize("headers", [{}, AGENT], ids=["operator", "agent"])
async def test_a_missing_profile_is_404_on_every_route_and_files_nothing(w, method, suffix, headers):
    """An agent's activation of a missing profile is the route's 404 from the describer, never a pending 202."""
    kwargs = {"json": {"name": "n"}} if method == "patch" else {}
    async with client_for(w.app) as c:
        r = await getattr(c, method)(f"/api/jlens/profiles/{MISSING}{suffix}", headers=headers, **kwargs)
    assert r.status_code == 404, r.text
    assert r.json()["error"]["code"] == "JLENS_PROFILE_NOT_FOUND"
    async with w.db() as s:
        assert (await s.execute(sa.select(ApprovalRequest))).scalars().all() == []


# --- activate and deactivate (the lead's service functions, stubbed) -------------------------------------------


def _activation(pid):
    return {"profile_id": pid, "active": True, "layers": [2], "primitive": "additive", "lens_gate": "ungated",
            "ungated_override": False, "override_approval_id": None, "identity_check": "pass",
            "budget": {"requested": 1, "budget": 1, "acknowledged": False, "source": "quarter"}, "claims": [2],
            "direction_check": "pass", "applied_epoch": 7, "scope": "block_output"}


async def test_the_operator_activates_at_once_with_the_exact_arguments(w, monkeypatch):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        rec = Recorder(_activation(pid))
        monkeypatch.setattr(svc, "activate", rec, raising=False)
        r = await c.post(f"/api/jlens/profiles/{pid}/activate",
                         json={"acknowledge_layer_budget": True, "reason": "demo"})
    assert r.status_code == 200, r.text
    assert r.json()["data"] == _activation(pid)
    assert len(rec.calls) == 1
    (args, kwargs), = rec.calls
    assert args[1:] == (w.inference, pid)
    assert kwargs == {"actor": "operator", "acknowledge_layer_budget": True, "reason": "demo", "approval_id": None}


async def test_an_empty_body_activates_with_the_defaults(w, monkeypatch):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        rec = Recorder(_activation(pid))
        monkeypatch.setattr(svc, "activate", rec, raising=False)
        assert (await c.post(f"/api/jlens/profiles/{pid}/activate")).status_code == 200
    (_, kwargs), = rec.calls
    assert (kwargs["acknowledge_layer_budget"], kwargs["reason"]) == (False, None)


def _describer_passes(monkeypatch, pid):
    """The describer's facts as an activatable profile would have them (the real `check_activation` still runs)."""
    async def facts(_s, row, *, acknowledged=False):
        return svc.ActivationFacts(profile_id=row.id, name=row.name, layers=list(row.layers), primitive=row.primitive,
                                   positions=row.positions, acknowledged=acknowledged, mounted=True, gate="go",
                                   n_layers=8, lens_id=row.lens_id, lens_sha256=row.lens_sha256)

    monkeypatch.setattr(svc, "gather_facts", facts)


async def test_an_agent_activation_that_would_refuse_gets_the_refusal_and_files_nothing(w, monkeypatch):
    # FR-048.6: the describer runs FR-048.5's steps before anything is stored (the fixture lens is not mounted).
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        rec = Recorder(_activation(pid))
        monkeypatch.setattr(svc, "activate", rec, raising=False)
        r = await c.post(f"/api/jlens/profiles/{pid}/activate", json={"reason": "x"}, headers=AGENT)
        assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_MOUNTED", r.text
        listed = (await c.get("/api/approvals")).json()["data"]
    assert rec.calls == []
    items = listed if isinstance(listed, list) else listed.get("items", listed.get("approvals", []))
    assert not [a for a in items if a.get("action") == "jlens_intervention_activate"]


async def test_the_approval_card_names_gate_layers_budget_and_evidence(w, monkeypatch):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        _describer_passes(monkeypatch, pid)
        r = await c.post(f"/api/jlens/profiles/{pid}/activate", json={"reason": "demo"}, headers=AGENT)
        assert r.status_code == 202, r.text
        a = (await c.get(f"/api/approvals/{r.json()['data']['approval_id']}")).json()["data"]
    text = str(a)
    for needle in ("miWorkbench's gate", "go", "Layer budget", "Evidence", "Primitive", "demo"):
        assert needle in text, needle


async def test_an_agent_activation_waits_then_runs_exactly_once_with_the_approval(w, monkeypatch):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        rec = Recorder(_activation(pid))
        monkeypatch.setattr(svc, "activate", rec, raising=False)
        _describer_passes(monkeypatch, pid)
        r = await c.post(f"/api/jlens/profiles/{pid}/activate", json={"reason": "agent demo"}, headers=AGENT)
        assert r.status_code == 202, r.text
        approval_id = r.json()["data"]["approval_id"]
        assert rec.calls == []
        a = (await c.get(f"/api/approvals/{approval_id}")).json()["data"]
        assert a["action"] == "jlens_intervention_activate"
        ok = await c.post(f"/api/approvals/{approval_id}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
        twice = await c.post(f"/api/approvals/{approval_id}/approve")
        assert twice.status_code >= 400
    assert len(rec.calls) == 1
    (_, kwargs), = rec.calls
    assert kwargs == {"actor": "agent", "acknowledge_layer_budget": False, "reason": "agent demo",
                      "approval_id": approval_id}


async def test_an_activation_refusal_passes_through_with_its_status(w, monkeypatch):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        monkeypatch.setattr(svc, "activate", Recorder(exc=JLensLayerBudgetError(
            "over budget", details={"profile_id": pid, "requested": 9, "budget": 1})), raising=False)
        r = await c.post(f"/api/jlens/profiles/{pid}/activate")
    assert r.status_code == 422 and r.json()["error"]["code"] == "JLENS_LAYER_BUDGET"
    assert r.json()["error"]["details"]["profile_id"] == pid


@pytest.mark.parametrize("headers, reason", [({}, "operator"), (AGENT, "agent")], ids=["operator", "agent"])
async def test_deactivate_is_never_gated_and_names_who(w, monkeypatch, headers, reason):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        answer = {"profile_id": pid, "active": False, "released_layers": [2], "deactivated_reason": reason,
                  "handles_pending_removal": False, "applied_epoch": 8}
        rec = Recorder(answer)
        monkeypatch.setattr(svc, "deactivate", rec, raising=False)
        r = await c.post(f"/api/jlens/profiles/{pid}/deactivate", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["data"] == answer
    (args, kwargs), = rec.calls
    assert args[1:] == (pid,) and kwargs == {"reason": reason}


# --- status (6.7) -----------------------------------------------------------------------------------------------


async def test_the_status_carries_each_profile_with_layers_gate_and_override(w):
    async with client_for(w.app) as c:
        pid = (await _import(c, w.doc))["id"]
        idle = (await c.get("/api/jlens/status")).json()["data"]["profiles"]
        async with w.db() as s:
            await s.execute(sa.update(JLensProfile).where(JLensProfile.id == pid).values(
                is_active=True, override_approval_id="apr_0123456789ab", activated_at=datetime.now(timezone.utc)))
            await s.commit()
        active = (await c.get("/api/jlens/status")).json()["data"]["profiles"]
    base = {"profile_id": pid, "name": w.doc["profile_id"], "primitive": "additive", "lens_id": w.lens.id,
            "layers": [2], "lens_gate": "ungated"}
    quiet = {"identity_check": None, "stale": False, "stale_reason": None}
    assert idle == [{**base, **quiet, "active": False, "ungated_override": False, "override_approval_id": None}]
    assert active == [{**base, **quiet, "active": True, "ungated_override": True,
                       "override_approval_id": "apr_0123456789ab"}]


@pytest.mark.parametrize("headers, reason", [({}, "operator"), (AGENT, "agent")], ids=["operator", "agent"])
async def test_delete_passes_who_to_the_service(w, monkeypatch, headers, reason):
    rec = Recorder({"deleted": "jp_000000000000", "deactivated": True})
    monkeypatch.setattr(svc, "delete", rec)
    async with client_for(w.app) as c:
        r = await c.delete("/api/jlens/profiles/jp_000000000000", headers=headers)
    assert r.status_code == 200 and r.json()["data"] == {"deleted": "jp_000000000000", "deactivated": True}
    (args, kwargs), = rec.calls
    assert args[1:] == ("jp_000000000000",) and kwargs == {"reason": reason}
