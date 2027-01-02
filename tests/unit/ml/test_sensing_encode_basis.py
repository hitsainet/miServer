"""FR-049.5: the member-slice paths share the full encode's basis (ENH-018 049; F-01, F-05).

M02 (drop centring in `_sense`) and M18 (drop it in `_sense_edges`) are each caught here alone.
"""

from __future__ import annotations

import pytest
import torch

from miserver.ml.sae_encode import SaeEncodeUnsupported
from miserver.ml.sae_loader import SAELoader
from miserver.ml.sae_wrapper import CircuitSensingConfig, SensingConfig
from tests.unit.ml.test_sae_encode_cases import path_edge_sensing
from tests.unit.sae_encode_fixtures import local_document, write_sae_dir

DOC = local_document()
TOL = DOC["tolerance"]
#: Centred and normalised cases: a slice that drops either step is red on them.
SLICE_CASES = ["standard_cnr", "standard_centred", "jumprelu_cnr", "gemma_scope_folded_reexport",
               "pre057_export_defective_flag"]


def _case(case_id):
    return next(c for c in DOC["cases"] if c["id"] == case_id)


@pytest.mark.parametrize("case_id", SLICE_CASES)
def test_cluster_sensing(case_id, tmp_path):
    """Real thresholds, real hits: the fired members and peaks equal those the case's codes imply."""
    case = _case(case_id)
    z = torch.tensor(case["z"])
    members = [j for j in range(z.shape[1]) if z[:, j].max() > 0][:20]
    theta = torch.stack([z[:, j].max() * 0.5 for j in members])
    sae = SAELoader().load(write_sae_dir(tmp_path / case_id, case))
    sae.arm_sensing(SensingConfig(profile_id="p", member_indices=members, thresholds=theta.clone(),
                                  threshold_mode="epsilon_max", min_k=1, context_tokens=0,
                                  max_events_per_request=10_000))
    sae.begin_sensing_request("r")
    with torch.no_grad():
        sae._sense(torch.tensor(case["x"]).unsqueeze(0))
    _, hits, _ = sae.collect_sensing_hits()
    got = {}
    for hit in hits:
        for idx, act in hit.fired:
            got[idx] = max(got.get(idx, 0.0), act)
    want = {members[j]: float(z[:, members[j]].max())
            for j in range(len(members)) if bool((z[:, members[j]] > theta[j]).any())}
    assert sorted(got) == sorted(want)
    for idx, peak in want.items():
        assert got[idx] == pytest.approx(peak, abs=TOL["atol"], rel=TOL["rtol"])


@pytest.mark.parametrize("case_id", SLICE_CASES)
def test_edge_sensing(case_id, tmp_path):
    case = _case(case_id)
    got = path_edge_sensing(write_sae_dir(tmp_path / case_id, case), torch.tensor(case["x"]))
    assert torch.allclose(got, torch.tensor(case["z"]), atol=TOL["atol"], rtol=TOL["rtol"])


def test_a_topk_sae_refuses_to_arm_either_sensing_path(tmp_path):
    sae = SAELoader().load(write_sae_dir(tmp_path / "topk", _case("topk_cnr")))
    with pytest.raises(SaeEncodeUnsupported) as err:
        sae.arm_sensing(SensingConfig(profile_id="p", member_indices=[0], thresholds=torch.zeros(1),
                                      threshold_mode="epsilon_max", min_k=1, context_tokens=0))
    assert err.value.reason == "topk_member_slice" and sae._W_enc_m is None
    with pytest.raises(SaeEncodeUnsupported):
        sae.arm_edge_sensing(CircuitSensingConfig(
            circuit_id="c", layer=0, member_indices=[0], thresholds=torch.zeros(1),
            threshold_mode="epsilon_max", edges=[], max_token_lag=1, context_tokens=0))
    assert sae._W_enc_e is None and not sae.is_edge_sensing_armed
