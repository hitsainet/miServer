"""FR-049.10: orientation follows the weight key, not only the shape (ENH-018 049; N-2, Q8).

A square SAE (d_in == d_sae) gives no shape signal. Before 049 an `nn.Linear` file (`encoder.weight`
is (d_sae, d_in)) was used untransposed: every feature read another feature's row.
"""

from __future__ import annotations

import pytest
import torch

from miserver.ml.sae_encode import SaeEncodeUnsupported
from miserver.ml.sae_loader import SAELoader
from miserver.services.probe_sae_slice import SaeFeatureSlice
from tests.unit.sae_encode_fixtures import MARKER_KEY, MARKER_VALUE, write_sae_dir

D = 8


def _square_case():
    gen = torch.Generator().manual_seed(7)
    W_enc = torch.randn(D, D, generator=gen)          # SAELens (d_in, d_sae)
    W_dec = torch.randn(D, D, generator=gen)          # SAELens (d_sae, d_in)
    cfg = {"d_in": D, "d_sae": D, "hook_name": "blocks.0.hook_resid_post", "hook_layer": 0,
           "architecture": "standard", "activation_fn_str": "relu", "normalize_activations": "none",
           "apply_b_dec_to_input": False, MARKER_KEY: MARKER_VALUE}
    return cfg, W_enc, W_dec


def _linear_case():
    cfg, W_enc, W_dec = _square_case()
    # nn.Linear layout: encoder.weight (d_sae, d_in) = W_enc^T; decoder.weight (d_in, d_sae) = W_dec^T
    weights = {"encoder.weight": W_enc.T.tolist(), "encoder.bias": [0.0] * D,
               "decoder.weight": W_dec.T.tolist(), "decoder.bias": [0.0] * D}
    return {"id": "linear", "cfg": cfg, "weights": weights}, W_enc, W_dec


def test_the_n2_square_linear_file_gives_feature_0s_true_direction(tmp_path):
    case, W_enc, W_dec = _linear_case()
    sae = SAELoader().load(write_sae_dir(tmp_path / "lin", case))
    assert torch.equal(sae.get_decoder_direction(0), W_dec[0])
    assert torch.equal(sae.W_enc, W_enc)


def test_a_square_saelens_file_is_used_as_is(tmp_path):
    cfg, W_enc, W_dec = _square_case()
    case = {"id": "sl", "cfg": cfg, "weights": {"W_enc": W_enc.tolist(), "b_enc": [0.0] * D,
                                                 "W_dec": W_dec.tolist(), "b_dec": [0.0] * D}}
    sae = SAELoader().load(write_sae_dir(tmp_path / "sl", case))
    assert torch.equal(sae.W_dec[0], W_dec[0]) and torch.equal(sae.W_enc, W_enc)


def test_a_square_file_under_an_ambiguous_key_refuses(tmp_path):
    cfg, W_enc, W_dec = _square_case()
    case = {"id": "amb", "cfg": cfg, "weights": {"W_e": W_enc.tolist(), "b_enc": [0.0] * D,
                                                  "W_d": W_dec.tolist(), "b_dec": [0.0] * D}}
    with pytest.raises(SaeEncodeUnsupported) as err:
        SAELoader().load(write_sae_dir(tmp_path / "amb", case))
    assert err.value.reason == "orientation_ambiguous"


def test_the_probe_slice_orients_by_key_too():
    case, W_enc, _ = _linear_case()
    state = {k: torch.tensor(v) for k, v in case["weights"].items()}
    slice_ = SaeFeatureSlice.from_state_dict(state, [0, 1], architecture="standard", centred=False)
    assert torch.equal(slice_.weight, W_enc[:, [0, 1]])
    ambiguous = {"W_e": W_enc, "b_enc": torch.zeros(D)}
    with pytest.raises(SaeEncodeUnsupported) as err:
        SaeFeatureSlice.from_state_dict(ambiguous, [0], architecture="standard")
    assert err.value.reason == "orientation_ambiguous"


@pytest.mark.parametrize("enc_key,dec_key", [("W_e", "W_dec"), ("W_enc", "W_d"), ("w_enc", "w_dec")])
def test_either_ambiguous_key_alone_refuses(tmp_path, enc_key, dec_key):
    """Each side is checked on its own: one ambiguous key on a square file is enough to refuse."""
    cfg, W_enc, W_dec = _square_case()
    case = {"id": "one", "cfg": cfg, "weights": {enc_key: W_enc.tolist(), "b_enc": [0.0] * D,
                                                  dec_key: W_dec.tolist(), "b_dec": [0.0] * D}}
    with pytest.raises(SaeEncodeUnsupported) as err:
        SAELoader().load(write_sae_dir(tmp_path / f"{enc_key}-{dec_key}", case))
    assert err.value.reason == "orientation_ambiguous"
