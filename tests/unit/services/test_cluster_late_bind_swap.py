# ruff: noqa: F811 - pytest fixtures imported from the S-1/S-2 late-bind files are redefined as arguments
"""A cluster bound to one SAE and served through another is judged as a late bind (train S-3, LATE-BIND-SWAP).

Operator decision LATE-BIND-SWAP (2026-11-28, suite `0xcc/decisions_2026-11-28.md`): "bound" means the exact SAE whose
weights the bind compared, for clusters as for circuits.

What a bound cluster already did (pinned here): it targets its own `sae_id` (`profile_targeting.select_profile_entry`),
so another SAE with another id at its layer is refused, `SAENotAttachedError`, on the activation routes and on a
request naming it.

What it did not do: the same id with other weights (an SAE deleted and downloaded again from a moved revision, which
keeps its id), or a row re-pointed at another SAE (`PATCH /api/profiles/{id}` takes `sae_id`), served under the
import's warn without any comparison. Now the bind records the SAE it compared (`cluster_meta.bound_sae`, miServer-local,
stripped at export): written by the import that binds and by the late bind at a first activation. A serve through any
other SAE is judged by the late-bind rule (`profile_service.cluster_late_bind_mismatch`), with each path's existing
refusal (`VALIDATION_ERROR` 422 at activation, `invalid_feature_index` 400 on a request), naming the bind's SAE
(`import_sae_id`, `import_weights_sha256`). The same SAE keeps its warn (E11-6); an unknown hash compares the id
alone; a row from before the record (no `bound_sae`) is as before.

Controls: record `0xcc/reviews/train_s3_2026-11-28.md`.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from miserver.core.errors import InvalidFeatureIndexError, SAENotAttachedError, ValidationError
from miserver.services.profile_service import BOUND_SAE
from miserver.services.sae_service import AttachedSAEState
from tests.unit.services.test_cluster_late_bind_weights import (  # noqa: F401 - fixtures
    H_A,
    H_B,
    _attach,
    _definition,
    _import_unbound,
    _registry,
    sae_service,
    service,
)
from tests.unit.services.test_request_intensity import apply_ctx, make_profile, make_sae


@pytest.fixture
def inference():
    from miserver.services.inference_service import InferenceService

    return InferenceService(model_service=MagicMock())


async def _import_bound(service, *, declared=H_A, attached=H_A, sae_id="sae-late") -> tuple[str, MagicMock]:
    definition = _definition(declared)
    sae = _attach(definition, attached, sae_id=sae_id)
    item = await service.import_definition(definition)
    assert item.status == "imported", item
    return item.profile_id, sae


def _replace(definition_hash, sae_id: str, weights_sha256) -> MagicMock:
    """Detach whatever is attached at the definition's layer and attach `sae_id` there (same shape)."""
    definition = _definition(definition_hash)
    AttachedSAEState().clear(layer=int(definition.sae.layer))
    return _attach(definition, weights_sha256, sae_id=sae_id)


# ----------------------------------------------------------------------------- what a bound cluster already did


async def test_a_bound_cluster_refuses_an_sae_with_another_id_at_its_layer(service, sae_service):
    profile_id, _ = await _import_bound(service)
    _replace(H_A, "sae-other", H_B)
    with pytest.raises(SAENotAttachedError):
        await service.activate(profile_id)
    with pytest.raises(SAENotAttachedError):
        await service.profile_service.activate_profile(profile_id)
    sae_service.steer_entry.assert_not_called()
    assert (await service.repository.get(profile_id)).is_active is False


async def test_a_request_naming_a_bound_cluster_refuses_an_sae_with_another_id(inference):
    profile = _cluster(H_A, sae_id="sae-import", bound={"sae_id": "sae-import", "weights_sha256": H_A})
    sae = _sae(H_B)  # attached as "sae_local"
    with apply_ctx(sae, by_name=profile), pytest.raises(SAENotAttachedError):
        await inference._apply_request_steering("c", None)
    sae.set_steering_batch.assert_not_called()


# ----------------------------------------------------------------------------- the record


async def test_the_import_records_the_sae_it_compared_and_export_leaves_it_out(service):
    profile_id, _ = await _import_bound(service, attached=H_B)
    row = await service.repository.get(profile_id)
    assert row.cluster_meta[BOUND_SAE] == {"sae_id": "sae-late", "weights_sha256": H_B}
    exported = await service.export_definition(profile_id)
    assert BOUND_SAE not in exported and exported["sae"]["weights_sha256"] == H_A


async def test_an_unbound_import_records_nothing_and_its_late_bind_records_the_sae_it_compared(service):
    profile_id = await _import_unbound(service, H_A)
    assert BOUND_SAE not in (await service.repository.get(profile_id)).cluster_meta
    _attach(_definition(H_A), H_A)
    await service.activate(profile_id)
    row = await service.repository.get(profile_id)
    assert row.sae_id == "sae-late"
    assert row.cluster_meta[BOUND_SAE] == {"sae_id": "sae-late", "weights_sha256": H_A}
    assert "warnings" in row.cluster_meta and row.cluster_meta["sae"]["weights_sha256"] == H_A  # the rest kept


# ----------------------------------------------------------------------------- activation


async def test_the_same_id_with_other_weights_is_refused_at_activation(service, sae_service):
    profile_id, sae = await _import_bound(service)
    sae.weights_sha256 = H_B  # the same id, another file
    with pytest.raises(ValidationError) as refused:
        await service.activate(profile_id)
    assert refused.value.code == "VALIDATION_ERROR" and refused.value.status_code == 422
    assert refused.value.details == {
        "profile_id": profile_id,
        "declared_weights_sha256": H_A,
        "attached_weights_sha256": H_B,
        "attached_sae_id": "sae-late",
        "import_sae_id": "sae-late",
        "import_weights_sha256": H_A,
    }
    assert H_A[:12] in refused.value.message and H_B[:12] in refused.value.message
    assert "replaced" in refused.value.message
    sae_service.steer_entry.assert_not_called()
    row = await service.repository.get(profile_id)
    assert row.is_active is False and row.cluster_meta[BOUND_SAE]["weights_sha256"] == H_A


async def test_a_late_bound_cluster_is_judged_again_when_its_sae_changes(service, sae_service):
    """S-1 binds an unbound cluster at its first activation; that bind is recorded, so the row (now bound) is judged
    when the SAE under it later has other weights."""
    profile_id = await _import_unbound(service, H_A)
    sae = _attach(_definition(H_A), H_A)
    await service.activate(profile_id)
    await service.deactivate(profile_id)
    sae.weights_sha256 = H_B
    sae_service.steer_entry.reset_mock()
    with pytest.raises(ValidationError, match="replaced"):
        await service.activate(profile_id)
    sae_service.steer_entry.assert_not_called()


async def test_a_cluster_re_pointed_at_another_sae_is_judged(service, sae_service):
    """`PATCH /api/profiles/{id}` takes `sae_id`: a bound cluster pointed at another SAE compared nothing with it."""
    profile_id, _ = await _import_bound(service)
    _replace(H_A, "sae-other", H_B)
    await service.profile_service.update_profile(profile_id, sae_id="sae-other")
    with pytest.raises(ValidationError) as refused:
        await service.profile_service.activate_profile(profile_id)
    assert refused.value.details["import_sae_id"] == "sae-late"
    assert refused.value.details["attached_sae_id"] == "sae-other"
    sae_service.steer_entry.assert_not_called()


@pytest.mark.parametrize(
    "recorded, now",
    [(H_A, H_A), (None, H_B), (H_A, None)],
    ids=["same-file", "recorded-unknown", "now-unknown"],
)
async def test_the_same_sae_keeps_its_warn(service, recorded, now):
    """E11-6: the SAE the import compared, re-attached (a new object, the same id), is not re-judged; with either hash
    unknown the id alone decides. The definition's hash is B, so a re-judgement would refuse."""
    profile_id, _ = await _import_bound(service, declared=H_B, attached=recorded)
    _replace(H_B, "sae-late", now)
    await service.activate(profile_id)
    assert (await service.repository.get(profile_id)).is_active is True


async def test_another_sae_with_the_definitions_own_weights_serves(service):
    """Judged as a late bind: against the definition's hash. The import bound other weights (warn); the SAE now there,
    another file under the same id, is the one the definition was built on."""
    profile_id, sae = await _import_bound(service, declared=H_A, attached=H_B)
    sae.weights_sha256 = H_A
    await service.activate(profile_id)
    assert (await service.repository.get(profile_id)).is_active is True


async def test_a_row_from_before_the_record_is_as_before(service):
    """No `bound_sae` (imported before train S-3): the bound row is not re-judged (the documented residue)."""
    profile_id, sae = await _import_bound(service)
    row = await service.repository.get(profile_id)
    await service.repository.update(profile_id, cluster_meta={k: v for k, v in row.cluster_meta.items()
                                                              if k != BOUND_SAE})
    sae.weights_sha256 = H_B
    await service.activate(profile_id)
    assert (await service.repository.get(profile_id)).is_active is True


@pytest.mark.parametrize("recorded", ["not-a-dict", ["sae-late"], {"weights_sha256": H_A}],
                         ids=["string", "list", "no-id"])
async def test_a_malformed_record(service, recorded):
    """A record that is not a mapping is unreadable, so the row is as one from before the record; a mapping that names
    no SAE is not the SAE now attached, so the serve is judged (other weights here: refused)."""
    profile_id, sae = await _import_bound(service)
    row = await service.repository.get(profile_id)
    await service.repository.update(profile_id, cluster_meta={**row.cluster_meta, BOUND_SAE: recorded})
    sae.weights_sha256 = H_B
    if isinstance(recorded, dict):
        with pytest.raises(ValidationError, match="never compared"):
            await service.activate(profile_id)
    else:  # not a dict: unreadable, so as a row from before the record
        await service.activate(profile_id)


async def test_the_refusal_reaches_http_as_the_management_envelope(service):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from miserver.api.dependencies import get_cluster_service
    from miserver.api.exception_handlers import miserver_error_handler
    from miserver.api.routes.management.clusters import router
    from miserver.core.errors import MiServerError

    profile_id, sae = await _import_bound(service)
    sae.weights_sha256 = H_B
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(MiServerError, miserver_error_handler)
    app.dependency_overrides[get_cluster_service] = lambda: service
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(f"/api/clusters/{profile_id}/activate")
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["success"] is False and body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["details"]["import_sae_id"] == "sae-late"


# ----------------------------------------------------------------------------- a request naming the cluster


def _cluster(declared, *, sae_id=None, bound=None):
    meta = {"sae": {"n_features": 16384, **({"weights_sha256": declared} if declared else {})}}
    if bound is not None:
        meta[BOUND_SAE] = bound
    profile = make_profile(steering={"7": 50.0}, source_kind="cluster", cluster_meta=meta, name="c")
    profile.sae_id = sae_id
    return profile


def _sae(weights_sha256):
    sae = make_sae(d_sae=16384)
    sae.weights_sha256 = weights_sha256
    return sae


async def test_a_request_naming_a_bound_cluster_whose_sae_has_other_weights_is_refused(inference):
    profile = _cluster(H_A, sae_id="sae_local", bound={"sae_id": "sae_local", "weights_sha256": H_A})
    sae = _sae(H_B)
    with apply_ctx(sae, by_name=profile), pytest.raises(InvalidFeatureIndexError) as refused:
        await inference._apply_request_steering("c", None)
    assert refused.value.status_code == 400
    assert refused.value.details == {
        "profile": "c", "declared_weights_sha256": H_A, "attached_weights_sha256": H_B,
        "attached_sae_id": "sae_local", "import_sae_id": "sae_local", "import_weights_sha256": H_A,
    }
    sae.set_steering_batch.assert_not_called()
    sae.enable_steering.assert_not_called()


async def test_a_dial_over_an_active_bound_cluster_whose_sae_has_other_weights_is_refused(inference):
    profile = _cluster(H_A, sae_id="sae_local", bound={"sae_id": "sae_local", "weights_sha256": H_A})
    sae = _sae(H_B)
    with apply_ctx(sae, active=profile), pytest.raises(InvalidFeatureIndexError, match="replaced"):
        await inference._apply_request_steering(None, 1.0)
    sae.set_steering_batch.assert_not_called()


@pytest.mark.parametrize(
    "bound, now",
    [({"sae_id": "sae_local", "weights_sha256": H_B}, H_B), (None, H_B),
     ({"sae_id": "sae_local", "weights_sha256": None}, H_B)],
    ids=["same-sae", "row-from-before-the-record", "recorded-unknown"],
)
async def test_a_request_naming_the_same_sae_steers(inference, bound, now):
    sae = _sae(now)
    with apply_ctx(sae, by_name=_cluster(H_A, sae_id="sae_local", bound=bound)):
        saved = await inference._apply_request_steering("c", None)
    assert saved is not None
    sae.set_steering_batch.assert_called_once()


# ----------------------------------------------------------------------------- review/s3 (independent review, 2026-11-28)


async def test_an_unbound_cluster_bound_by_patch_is_judged(service, sae_service):
    """Review finding S3R-1: `PATCH /api/profiles/{id}` takes `sae_id`, so an unbound cluster can be bound without the
    late bind at its first activation. Its import compared nothing, and the row then read as one from before the
    record (bound, no `bound_sae`), so no serve ever compared its weights. The PATCH now records that the bind compared
    nothing, and the serve is judged."""
    profile_id = await _import_unbound(service, H_A)
    _attach(_definition(H_A), H_B, sae_id="sae-late")
    await service.profile_service.update_profile(profile_id, sae_id="sae-late")
    with pytest.raises(ValidationError) as refused:
        await service.activate(profile_id)
    assert refused.value.details == {
        "profile_id": profile_id, "declared_weights_sha256": H_A, "attached_weights_sha256": H_B,
        "attached_sae_id": "sae-late", "import_sae_id": None, "import_weights_sha256": None,
    }
    assert "by an edit" in refused.value.message
    assert (await service.repository.get(profile_id)).cluster_meta[BOUND_SAE] == {"sae_id": None,
                                                                                   "weights_sha256": None}
    with pytest.raises(ValidationError):
        await service.profile_service.activate_profile(profile_id)
    sae_service.steer_entry.assert_not_called()
    assert (await service.repository.get(profile_id)).is_active is False


async def test_an_unbound_cluster_bound_by_patch_serves_on_its_own_weights(service):
    """The positive control: equal hashes serve after the PATCH, and the row then records nothing it did not compare."""
    profile_id = await _import_unbound(service, H_A)
    _attach(_definition(H_A), H_A, sae_id="sae-late")
    await service.profile_service.update_profile(profile_id, sae_id="sae-late")
    await service.activate(profile_id)
    assert (await service.repository.get(profile_id)).is_active is True


async def test_a_document_cannot_supply_the_record(service, sae_service):
    """Review finding S3R-2: the record is miServer-local, but the import stored the raw document, so a document with a
    top-level `bound_sae` kept it on an unbound row; bound later by PATCH to that id, the row read the forged record as
    the SAE its bind compared, and was never judged. The import drops it."""
    definition = _definition(H_A)
    raw = definition.model_dump(mode="json")
    raw[BOUND_SAE] = {"sae_id": "sae-late", "weights_sha256": H_B}
    item = await service.import_definition(definition, raw_payload=raw)  # nothing attached: unbound
    assert item.status == "imported_unbound"
    assert BOUND_SAE not in (await service.repository.get(item.profile_id)).cluster_meta
    _attach(definition, H_B, sae_id="sae-late")
    await service.profile_service.update_profile(item.profile_id, sae_id="sae-late")
    with pytest.raises(ValidationError):
        await service.activate(item.profile_id)
    sae_service.steer_entry.assert_not_called()


async def test_a_row_from_before_the_record_re_pointed_by_patch_is_judged(service, sae_service):
    """S3R-1, the old-row half: a bound row with no record, PATCHed to another SAE, records the SAE it was bound to,
    so the new one is judged (the S-3 fallback had left it unjudged) and the refusal names the old one."""
    profile_id, _ = await _import_bound(service)
    row = await service.repository.get(profile_id)
    await service.repository.update(profile_id, cluster_meta={k: v for k, v in row.cluster_meta.items()
                                                              if k != BOUND_SAE})
    _replace(H_A, "sae-other", H_B)
    await service.profile_service.update_profile(profile_id, sae_id="sae-other")
    with pytest.raises(ValidationError, match="replaced") as refused:
        await service.activate(profile_id)
    assert refused.value.details["import_sae_id"] == "sae-late"
    assert refused.value.details["import_weights_sha256"] is None
    sae_service.steer_entry.assert_not_called()


async def test_a_patch_keeps_an_existing_record(service):
    """A bound row's record is the SAE its bind compared; an edit re-pointing it must not overwrite that."""
    profile_id, _ = await _import_bound(service)
    await service.profile_service.update_profile(profile_id, sae_id="sae-other")
    assert (await service.repository.get(profile_id)).cluster_meta[BOUND_SAE] == {"sae_id": "sae-late",
                                                                                   "weights_sha256": H_A}
