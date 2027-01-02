"""FR-049.1: `SAEConfig` reads the encode fields (ENH-018 049; F-01 to F-03)."""

from __future__ import annotations

import numpy as np
import pytest

from miserver.ml.sae_config import SAEConfig
from tests.unit.sae_encode_fixtures import MARKER_KEY, MARKER_VALUE, TRAINING_ID_KEY


def test_a_057_export_cfg():
    cfg = SAEConfig.from_dict({
        "d_in": 8, "d_sae": 16, "hook_name": "blocks.3.hook_resid_post", "hook_layer": 3,
        "architecture": "topk", "activation_fn_str": "topk", "activation_fn_kwargs": {"k": 5},
        "normalize_activations": "centred_constant_norm_rescale", "apply_b_dec_to_input": True,
        MARKER_KEY: MARKER_VALUE, "activation_basis": "sae_training_normalised",
    })
    assert (cfg.architecture, cfg.activation_fn_str, cfg.k) == ("topk", "topk", 5)
    assert cfg.normalize_activations == "centred_constant_norm_rescale"
    assert cfg.apply_b_dec_to_input is True and cfg.has_encode_marker is True
    assert cfg.activation_basis == "sae_training_normalised"
    assert cfg.inferred_from_npz is False and cfg.training_id is None


def test_a_saelens_cfg_with_older_names():
    cfg = SAEConfig.from_dict({
        "d_in": 8, "d_sae": 16, "hook_point": "blocks.4.hook_resid_pre", "hook_point_layer": 4,
        "architecture": "jumprelu", "apply_b_dec_to_input": False,
    })
    assert cfg.hook_name == "blocks.4.hook_resid_pre"
    assert cfg.hook_layer == 4 and cfg.hook_point_layer == 4
    assert cfg.architecture == "jumprelu" and cfg.activation_fn_str is None
    assert cfg.apply_b_dec_to_input is False and cfg.has_encode_marker is False


def test_a_pre057_export_carries_k_in_extra_metadata_and_its_training_id():
    cfg = SAEConfig.from_dict({"d_in": 8, "d_sae": 16, "architecture": "topk",
                               "extra_metadata": {"top_k": 7}, TRAINING_ID_KEY: "train_9"})
    assert cfg.k == 7 and cfg.training_id == "train_9"


def test_activation_fn_kwargs_k_wins_over_extra_metadata():
    cfg = SAEConfig.from_dict({"d_in": 8, "d_sae": 16, "activation_fn_kwargs": {"k": 3},
                               "extra_metadata": {"top_k": 7}})
    assert cfg.k == 3


def test_disagreeing_layers_refuse_layer_conflict():
    from miserver.ml.sae_encode import SaeEncodeUnsupported

    with pytest.raises(SaeEncodeUnsupported) as err:
        SAEConfig.from_dict({"d_in": 8, "d_sae": 16, "hook_layer": 3, "hook_point_layer": 4})
    assert err.value.reason == "layer_conflict"


def test_a_gemma_scope_npz_is_jumprelu_without_centring(tmp_path):
    d, m = 8, 16
    np.savez(tmp_path / "params.npz", W_enc=np.zeros((d, m), np.float32), b_enc=np.zeros(m, np.float32),
             W_dec=np.zeros((m, d), np.float32), b_dec=np.zeros(d, np.float32),
             threshold=np.ones(m, np.float32))
    cfg = SAEConfig.from_npz(tmp_path / "params.npz", dir_path=tmp_path / "layer_5")
    assert cfg.architecture == "jumprelu"
    assert cfg.apply_b_dec_to_input is False
    assert cfg.inferred_from_npz is True and cfg.hook_layer == 5


def test_an_npz_without_threshold_states_no_architecture(tmp_path):
    d, m = 8, 16
    np.savez(tmp_path / "params.npz", W_enc=np.zeros((d, m), np.float32), b_enc=np.zeros(m, np.float32),
             W_dec=np.zeros((m, d), np.float32), b_dec=np.zeros(d, np.float32))
    cfg = SAEConfig.from_npz(tmp_path / "params.npz")
    assert cfg.architecture is None and cfg.apply_b_dec_to_input is None and cfg.inferred_from_npz
