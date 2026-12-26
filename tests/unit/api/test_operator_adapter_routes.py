"""The operator's adapter path (2026-12-23, migration 050; for miForge 024 11.2) against the REAL app.

`POST /api/adapter/apply` and `/remove` reach Feature 33's `AdapterService` with no weights token: the operator's call
runs at once, an agent's waits for the operator (`adapter_apply` / `adapter_remove`). What 024 11.2 depends on is
asserted directly: while the adapter is applied the served identity is the ADAPTER's (origin `adapter`, its weights
SHA-256, its base), the J-Lens stale facts see a changed adapter slot, and an adapter trained on another base is
refused. Each route's service call is asserted by payload AND call count.

MUTATION CONTROLS (recorded in the review notes): removing `include_router(operator_adapter_router)` -> the
reachability and every call test red; dropping the `adapter_apply` gate -> the agent tests red; the describer's
base check -> `test_an_agent_apply_on_another_base_is_refused_before_filing` red.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sqlalchemy import func, select

from miserver.core.weights_auth import WeightsIdentity
from miserver.db.models.approval import ApprovalRequest
from miserver.services import jlens_stale, resident_identity
from miserver.services.adapter_service import get_adapter_service, get_adapter_state
from tests.unit.adapter_service_fixtures import ADAPTER_NAME, build_env
from tests.unit.batch_fixtures import app_with_db, client_for

APPLY, REMOVE = "/api/adapter/apply", "/api/adapter/remove"
AGENT = {"X-miLLM-Agent": "agent:test-bot"}
OPERATOR = WeightsIdentity(label="operator", role="operator")


@pytest.fixture
def env(tmp_path, app_db, monkeypatch):
    from miserver.services import adapter_service

    e = build_env(tmp_path)
    # The describer reads the process service (an agent's request is described before any route runs).
    monkeypatch.setattr(adapter_service, "_service", e.service)
    e.app = app_with_db(app_db, {get_adapter_service: lambda: e.service})
    yield e
    e.close()


def _hooks(model) -> int:
    return sum(len(m._forward_hooks) for m in model.modules())


async def _approvals(app_db) -> int:
    async with app_db() as session:
        return (await session.execute(select(func.count()).select_from(ApprovalRequest))).scalar_one()


def test_both_routes_are_served_and_gated_from_the_live_app(env):
    from miserver.api.approval_gate import gated_routes

    paths = env.app.openapi()["paths"]
    assert "post" in paths[APPLY] and "post" in paths[REMOVE]
    assert ("POST", APPLY, "adapter_apply") in gated_routes(env.app)
    assert ("POST", REMOVE, "adapter_remove") in gated_routes(env.app)


async def test_the_operator_applies_with_no_token_and_the_served_identity_becomes_the_adapters(env):
    rel = env.write()
    before = resident_identity.served_identity()
    facts_before = jlens_stale.facts_now()
    async with client_for(env.app) as c:
        with patch.object(env.service, "load", wraps=env.service.load) as spy:
            r = await c.post(APPLY, json={"path": rel})
    assert r.status_code == 200, r.text
    spy.assert_awaited_once_with(OPERATOR, rel, lease_id=None)
    data = r.json()["data"]
    assert data["adapter"]["name"] == ADAPTER_NAME and data["resolved_model_name"] == ADAPTER_NAME
    assert _hooks(env.model) > 0
    applied = get_adapter_state().current
    after = resident_identity.served_identity()
    # 024 11.2's premise: the served weights are no longer the base's, so a lens fitted on the base reads stale.
    assert before is not None and before.get("origin") != "adapter"
    assert after["origin"] == "adapter" and after["weights_sha256"] == applied.weights_sha256
    assert after["base"]["repo_id"] == applied.base_name
    assert after != before
    assert facts_before["adapter"] is None and jlens_stale.facts_now()["adapter"] == ADAPTER_NAME


async def test_the_operator_removes_and_the_base_is_served_again(env):
    rel = env.write()
    base_identity = resident_identity.served_identity()
    async with client_for(env.app) as c:
        assert (await c.post(APPLY, json={"path": rel})).status_code == 200
        with patch.object(env.service, "unload", wraps=env.service.unload) as spy:
            r = await c.post(REMOVE, headers={"X-miLLM-Lease": "abc"})
    assert r.status_code == 200, r.text
    spy.assert_awaited_once_with(OPERATOR, lease_id="abc")
    assert _hooks(env.model) == 0 and get_adapter_state().current is None
    after = resident_identity.served_identity()
    assert after["origin"] == base_identity["origin"] != "adapter"
    assert after.get("weights_sha256") == base_identity.get("weights_sha256")
    assert after.get("base") == base_identity.get("base")


async def test_an_adapter_trained_on_another_base_is_refused_and_nothing_is_hooked(env):
    rel = env.write(base_name="some-org/another-base")
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "ADAPTER_BASE_MISMATCH"
    assert _hooks(env.model) == 0 and get_adapter_state().current is None


async def test_an_agent_apply_waits_then_runs_once_approved(env, app_db):
    rel = env.write()
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel}, headers=AGENT)
        assert r.status_code == 202, r.text
        approval_id = r.json()["data"]["approval_id"]
        assert _hooks(env.model) == 0 and get_adapter_state().current is None
        card = (await c.get(f"/api/approvals/{approval_id}")).json()["data"]
        assert card["action"] == "adapter_apply"
        assert card["summary"]["Trained on"] and card["summary"]["Adapter"] == ADAPTER_NAME
        with patch.object(env.service, "load", wraps=env.service.load) as spy:
            ok = await c.post(f"/api/approvals/{approval_id}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
    spy.assert_awaited_once_with(
        WeightsIdentity(label="approved:agent:test-bot", role="operator"), rel, lease_id=None)
    assert get_adapter_state().current.name == ADAPTER_NAME
    assert resident_identity.served_identity()["origin"] == "adapter"


async def test_an_agent_apply_on_another_base_is_refused_before_filing(env, app_db):
    rel = env.write(base_name="some-org/another-base")
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel}, headers=AGENT)
    assert r.status_code == 400 and r.json()["error"]["code"] == "ADAPTER_BASE_MISMATCH", r.text
    assert await _approvals(app_db) == 0


async def test_an_agent_remove_with_nothing_applied_is_refused_before_filing(env, app_db):
    async with client_for(env.app) as c:
        r = await c.post(REMOVE, headers=AGENT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "NO_ADAPTER_LOADED", r.text
    assert await _approvals(app_db) == 0


# An adapter trained on a miForge saved base imported from the Hub (2026-12-25 regression): both
# the apply and the agent describer find the base by its manifest hash under the service's roots
# and match the resident row's repository and revision.
_IMPORT_REV = "0e9e39f249a16976918f6564b8830bc894c89659"


def _imported(env, revision: str | None) -> str:
    from tests.unit.services.test_adapter_imported_base import BASE_QNAME, write_saved_base

    env.row.source, env.row.revision = "huggingface", _IMPORT_REV
    h = write_saved_base(env.root, source=env.row.repo_id, revision=revision)
    return env.write("imp/adapters/step-000020", base_name=BASE_QNAME, base_hash=h)


async def test_an_imported_base_at_the_resident_revision_applies(env):
    rel = _imported(env, _IMPORT_REV)
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel})
    assert r.status_code == 200, r.text
    assert _hooks(env.model) > 0


async def test_an_agent_apply_on_an_imported_base_at_the_resident_revision_is_filed(env, app_db):
    rel = _imported(env, _IMPORT_REV)
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel}, headers=AGENT)
    assert r.status_code == 202, r.text
    assert await _approvals(app_db) == 1


async def test_an_imported_base_at_another_revision_is_refused_before_filing(env, app_db):
    rel = _imported(env, "1" * 40)
    async with client_for(env.app) as c:
        r = await c.post(APPLY, json={"path": rel}, headers=AGENT)
        assert r.status_code == 400 and r.json()["error"]["code"] == "ADAPTER_BASE_MISMATCH", r.text
        assert r.json()["error"]["details"]["imported_base"]["reason"] == "revision_differs"
        op = await c.post(APPLY, json={"path": rel})
    assert op.status_code == 400 and op.json()["error"]["code"] == "ADAPTER_BASE_MISMATCH", op.text
    assert await _approvals(app_db) == 0 and _hooks(env.model) == 0
