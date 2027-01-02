"""A cluster imported unbound and bound late is compared with the SAE it binds to (ENH-011 X-2 follow-up, train S-1).

An import with no compatible SAE attached stores the cluster unbound (`sae_id` None); `ClusterService.activate` binds
it to the attached SAE after a successful activation. Until 2026-11-28 that late bind compared widths and member
bounds (`ProfileService._validate_activation`) but not the weights: the import-time X-2 comparison
(`ClusterService._assess_compatibility`) never ran for it, so a cluster built on SAE weights A bound silently to
an SAE of the same shape with weights B (record `0xcc/reviews/ENH-011_X-2_controls_2026-11-28.md`, "Debt").

Now the shared activation gate refuses that late bind when both hashes are known and differ, with the gate's own
refusal (`VALIDATION_ERROR`, 422, the management refusal envelope), so the answer contract does not change. An
equal hash, or either side unknown, binds as before. A cluster bound at import is not re-judged here: its import
compared the hashes and, under E11-6, warned and bound.

Controls (record `0xcc/reviews/train_s1_2026-11-28.md` §3): the call removed from `_validate_activation` (wiring),
and the comparison fed the attached SAE's own hash (payload), each turn the refusal tests red.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from miserver.api.schemas.cluster import ClusterDefinitionV1
from miserver.core.errors import ValidationError
from miserver.db.repositories.profile_repository import ProfileRepository
from miserver.services.cluster_service import ClusterService
from miserver.services.profile_service import ProfileService
from miserver.services.sae_service import AttachedSAEState
from tests.support.attached_state import wire_profile_target

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "miworkbench_export.cluster.json"
H_A = hashlib.sha256(b"sae weights, run A").hexdigest()
H_B = hashlib.sha256(b"sae weights, run B (same shape)").hexdigest()


@pytest.fixture(autouse=True)
def _registry():
    state = AttachedSAEState()
    state.reset_for_tests()
    yield state
    state.reset_for_tests()


def _definition(digest: str | None) -> ClusterDefinitionV1:
    doc = json.loads(FIXTURE.read_text())
    doc["sae"].pop("weights_sha256", None)
    if digest is not None:
        doc["sae"]["weights_sha256"] = digest
    return ClusterDefinitionV1.model_validate(doc)


def _attach(definition: ClusterDefinitionV1, weights_sha256: str | None, sae_id: str = "sae-late") -> MagicMock:
    sae = MagicMock()
    sae.d_sae = int(definition.sae.n_features)
    sae.weights_sha256 = weights_sha256
    AttachedSAEState().set(sae, sae_id, int(definition.sae.layer), None)
    return sae


@pytest.fixture
def sae_service():
    svc = MagicMock()

    def status():
        state = AttachedSAEState()
        return MagicMock(is_attached=state.is_attached, sae_id=state.attached_sae_id, layer=state.attached_layer)

    svc.get_attachment_status.side_effect = status
    wire_profile_target(svc)
    return svc


@pytest.fixture
def service(test_session, sae_service):
    repo = ProfileRepository(test_session)
    return ClusterService(ProfileService(repo, sae_service), repo, sae_service)


async def _import_unbound(service: ClusterService, digest: str | None) -> str:
    item = await service.import_definition(_definition(digest))  # nothing attached
    assert item.status == "imported_unbound", item
    return item.profile_id


async def test_a_late_bind_to_an_sae_with_other_weights_is_refused(service, sae_service):
    profile_id = await _import_unbound(service, H_A)
    _attach(_definition(H_A), H_B)

    with pytest.raises(ValidationError) as refused:
        await service.activate(profile_id)

    assert refused.value.code == "VALIDATION_ERROR" and refused.value.status_code == 422
    assert refused.value.details == {
        "profile_id": profile_id,
        "declared_weights_sha256": H_A,
        "attached_weights_sha256": H_B,
        "attached_sae_id": "sae-late",
    }
    assert H_A[:12] in refused.value.message and H_B[:12] in refused.value.message
    row = await service.repository.get(profile_id)
    assert row.sae_id is None and row.is_active is False, "a refused activation must not bind or activate"
    sae_service.steer_entry.assert_not_called()


async def test_the_generic_profile_activation_refuses_it_too(service, sae_service):
    """The gate is the one every activation path shares (`/api/profiles/{id}/activate` included)."""
    profile_id = await _import_unbound(service, H_A)
    _attach(_definition(H_A), H_B)
    with pytest.raises(ValidationError, match="weights"):
        await service.profile_service.activate_profile(profile_id)
    sae_service.steer_entry.assert_not_called()


@pytest.mark.parametrize(
    "declared, attached",
    [(H_A, H_A), (None, H_A), (H_A, None)],
    ids=["equal", "definition-silent", "sae-unknown"],
)
async def test_an_equal_or_unknown_hash_binds_late(service, declared, attached):
    profile_id = await _import_unbound(service, declared)
    _attach(_definition(declared), attached)
    await service.activate(profile_id)
    row = await service.repository.get(profile_id)
    assert row.sae_id == "sae-late" and row.is_active is True


async def test_a_cluster_bound_at_import_is_not_rejudged(service):
    """E11-6 holds for the import bind: other weights there warn and bind, and activation does not refuse it."""
    definition = _definition(H_A)
    _attach(definition, H_B)
    item = await service.import_definition(definition)
    assert item.status == "imported" and any("weights" in w for w in item.warnings)
    await service.activate(item.profile_id)
    row = await service.repository.get(item.profile_id)
    assert row.sae_id == "sae-late" and row.is_active is True


async def test_the_refusal_reaches_http_as_the_contracts_refusal_envelope(service):
    """POST /api/clusters/{id}/activate answers 422 with the management refusal envelope (`errors.management` in
    `docs/schemas/miserver-answers-v1.json`); the suite's answer validator checks the body against the contract."""
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from miserver.api.dependencies import get_cluster_service
    from miserver.api.exception_handlers import miserver_error_handler
    from miserver.api.routes.management.clusters import router
    from miserver.core.errors import MiServerError

    profile_id = await _import_unbound(service, H_A)
    _attach(_definition(H_A), H_B)
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(MiServerError, miserver_error_handler)
    app.dependency_overrides[get_cluster_service] = lambda: service
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(f"/api/clusters/{profile_id}/activate")
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["success"] is False and body["data"] is None
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["details"]["declared_weights_sha256"] == H_A
    assert body["error"]["details"]["attached_weights_sha256"] == H_B


async def test_with_two_saes_attached_the_late_bind_names_the_entry_it_steered(service, sae_service):
    """The late bind used `get_attachment_status()`, the FIRST attached SAE: with another layer's SAE attached
    first, an unbound cluster steered its own layer's SAE and was recorded as bound to the other one."""
    definition = _definition(H_A)
    profile_id = await _import_unbound(service, H_A)
    other = MagicMock(d_sae=int(definition.sae.n_features), weights_sha256=None)
    AttachedSAEState().set(other, "sae-first", int(definition.sae.layer) + 1, None)
    _attach(definition, H_A, sae_id="sae-own")
    assert AttachedSAEState().attached_sae_id == "sae-first"

    await service.activate(profile_id)

    row = await service.repository.get(profile_id)
    assert (row.sae_id, row.layer) == ("sae-own", int(definition.sae.layer))
    [(entry, _steering)] = [c.args for c in sae_service.steer_entry.call_args_list]
    assert entry.sae_id == "sae-own"
