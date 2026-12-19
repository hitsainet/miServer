"""A request that names an UNBOUND cluster is compared with the SAE it would steer (S-1 review, 2026-11-28).

The operator's late-bind rule (suite `0xcc/decisions_2026-11-28.md`, LATE-BIND): a cluster imported unbound, whose
definition's `sae.weights_sha256` and the attached SAE's are both known and differ, is refused. Train S-1 put the
comparison in `ProfileService._validate_activation`, the gate of the activation routes. The per-request path
(`profile: <name>` on chat and completions, and a dial over the active cluster:
`InferenceService._apply_request_steering`) has its own copy of that gate's width check and steered such a cluster
through the one attached SAE without comparing the weights. It now refuses, as its width check does
(`InvalidFeatureIndexError`), before anything is steered. A cluster bound at import is not re-judged (E11-6), and an
equal or unknown hash steers as before.

Control (record `0xcc/reviews/train_s1_review_2026-11-28.md`): the new call removed -> red.
"""

from __future__ import annotations

import hashlib

import pytest

from miserver.core.errors import InvalidFeatureIndexError
from tests.unit.services.test_request_intensity import apply_ctx, make_profile, make_sae, service  # noqa: F401

H_A = hashlib.sha256(b"sae weights, run A").hexdigest()
H_B = hashlib.sha256(b"sae weights, run B (same shape)").hexdigest()


def _cluster(declared: str | None, *, sae_id: str | None = None):
    sae_ref = {"n_features": 16384}
    if declared is not None:
        sae_ref["weights_sha256"] = declared
    profile = make_profile(steering={"7": 50.0}, source_kind="cluster", cluster_meta={"sae": sae_ref}, name="c")
    profile.sae_id = sae_id
    return profile


def _sae(weights_sha256: str | None):
    sae = make_sae(d_sae=16384)
    sae.weights_sha256 = weights_sha256
    return sae


async def test_a_named_unbound_cluster_on_other_weights_is_refused(service):  # noqa: F811
    sae = _sae(H_B)
    with apply_ctx(sae, by_name=_cluster(H_A)), pytest.raises(InvalidFeatureIndexError) as refused:
        await service._apply_request_steering("c", None)
    assert refused.value.status_code == 400
    assert refused.value.details == {"profile": "c", "declared_weights_sha256": H_A,
                                     "attached_weights_sha256": H_B, "attached_sae_id": "sae_local"}
    assert H_A[:12] in refused.value.message and H_B[:12] in refused.value.message
    sae.set_steering_batch.assert_not_called()
    sae.enable_steering.assert_not_called()


async def test_a_dial_over_an_active_unbound_cluster_on_other_weights_is_refused(service):  # noqa: F811
    """`/api/profiles/{id}/activate` with `apply_steering: false` makes a cluster active without the activation gate;
    a dial-only request then steers the active row."""
    sae = _sae(H_B)
    with apply_ctx(sae, active=_cluster(H_A)), pytest.raises(InvalidFeatureIndexError, match="weights"):
        await service._apply_request_steering(None, 1.0)
    sae.set_steering_batch.assert_not_called()


@pytest.mark.parametrize("declared, attached", [(H_A, H_A), (None, H_A), (H_A, None)],
                         ids=["equal", "definition-silent", "sae-unknown"])
async def test_an_equal_or_unknown_hash_steers(service, declared, attached):  # noqa: F811
    sae = _sae(attached)
    with apply_ctx(sae, by_name=_cluster(declared)):
        saved = await service._apply_request_steering("c", None)
    assert saved is not None
    sae.set_steering_batch.assert_called_once()


async def test_a_cluster_bound_at_import_is_not_rejudged(service):  # noqa: F811
    """E11-6: other weights at the import bind warn and bind; the request path does not refuse that row."""
    sae = _sae(H_B)
    with apply_ctx(sae, by_name=_cluster(H_A, sae_id="sae_local")):
        saved = await service._apply_request_steering("c", None)
    assert saved is not None
    sae.set_steering_batch.assert_called_once()
