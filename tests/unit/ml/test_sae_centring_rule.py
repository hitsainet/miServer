"""FR-049.3: centring is decided per SAE, from four sources, first match wins (ENH-018 049; F-04, Q2)."""

from __future__ import annotations

import pytest

from miserver.ml.sae_config import SAEConfig
from miserver.ml.sae_encode import SaeEncodeUnsupported, centring_decision
from tests.unit.sae_encode_fixtures import MARKER_KEY, MARKER_VALUE, TRAINING_ID_KEY, local_document

BASE = {"d_in": 8, "d_sae": 16, "hook_name": "blocks.0.hook_resid_post"}


def _cfg(**over):
    return SAEConfig.from_dict({**BASE, **over})


def test_the_encode_marker_reads_the_flag_as_written():
    assert centring_decision(_cfg(**{MARKER_KEY: MARKER_VALUE}, apply_b_dec_to_input=False)) \
        == (False, "encode_marker")
    assert centring_decision(_cfg(**{MARKER_KEY: MARKER_VALUE}, apply_b_dec_to_input=True)) \
        == (True, "encode_marker")


def test_a_pre057_export_is_centred_whatever_its_flag_says():
    # BR-102: miWorkbench's pre-057 export wrote `false` over an encoder that centres.
    assert centring_decision(_cfg(**{TRAINING_ID_KEY: "t"}, apply_b_dec_to_input=False)) \
        == (True, "inferred_pre057_export")


def test_a_gemma_scope_npz_is_not_centred():
    cfg = SAEConfig(d_in=8, d_sae=16, model_name="m", hook_name="", hook_layer=0,
                    inferred_from_npz=True)
    assert centring_decision(cfg) == (False, "gemma_scope_npz")


def test_a_plain_cfg_field_is_read_as_written():
    assert centring_decision(_cfg(apply_b_dec_to_input=True)) == (True, "cfg_field")
    assert centring_decision(_cfg(apply_b_dec_to_input=False)) == (False, "cfg_field")


def test_nothing_stated_refuses():
    with pytest.raises(SaeEncodeUnsupported) as err:
        centring_decision(_cfg())
    assert err.value.reason == "centring_unstated"


def test_the_pre057_case_codes_are_the_centred_ones(tmp_path):
    """The defective-flag export encodes like its centred twin (same weights, flag ignored)."""
    from tests.unit.ml.test_sae_encode_cases import path_monitoring
    from tests.unit.sae_encode_fixtures import write_sae_dir
    import torch

    doc = local_document()
    case = next(c for c in doc["cases"] if c["id"] == "pre057_export_defective_flag")
    got = path_monitoring(write_sae_dir(tmp_path / "s", case), torch.tensor(case["x"]))
    assert torch.allclose(got, torch.tensor(case["z"]), atol=doc["tolerance"]["atol"],
                          rtol=doc["tolerance"]["rtol"])


def test_the_golden_gemma_scope_case_as_a_bare_params_npz(tmp_path):
    """FTID section 4 step 3: the golden `gemma_scope_style` weights as a cfg-less `params.npz` (Gemma Scope's
    published form) decide 'no centring' from the npz rule and encode to the golden codes."""
    import torch

    from miserver.ml.sae_loader import SAELoader
    from tests.unit.sae_encode_fixtures import golden_document, write_sae_dir

    doc = golden_document()
    assert doc is not None, "sae-encode-cases.json is not vendored"
    case = next(c for c in doc["cases"] if c["id"] == "gemma_scope_style")
    sae_dir = write_sae_dir(tmp_path / "layer_3", case, fmt="npz", with_cfg=False)
    sae = SAELoader().load(sae_dir)
    assert (sae.encode_params.centred, sae.encode_params.centring_source) == (False, "gemma_scope_npz")
    assert torch.allclose(sae.encode(torch.tensor(case["x"])), torch.tensor(case["z"]),
                          atol=doc["tolerance"]["atol"], rtol=doc["tolerance"]["rtol"])


def test_a_pre057_hf_upload_export_with_a_null_training_id_is_centred():
    """X117: a pre-057 miWorkbench HF-upload export writes `apply_b_dec_to_input: false` and a NULL training
    id, yet its encoder subtracts b_dec. Any producer key (`mi`+`studio_*`) marks the export, not a non-null id."""
    cfg = _cfg(apply_b_dec_to_input=False, **{TRAINING_ID_KEY: None, "mi" + "studio_checkpoint_step": None})
    assert centring_decision(cfg) == (True, "inferred_pre057_export")


def test_a_cfg_with_no_training_id_key_is_read_as_written():
    assert centring_decision(_cfg(apply_b_dec_to_input=False, other_key=None)) == (False, "cfg_field")
    # 057's `centring_unstated` refusal carries another producer key (null) and no training-id key.
    with pytest.raises(SaeEncodeUnsupported):
        centring_decision(_cfg(**{"mi" + "studio_checkpoint_step": None}))
