"""049 round 2: TopK ties go to the LOWER feature index on every path (057 FTDD 4.1 step 4).

`torch.topk` promises no order among equal values and, on CPU at small widths, returns the higher
indices; a stable descending sort gives the lower ones. Both the encoder's TopK and the per-request
top-k report must agree, or one request reports features the SAE did not keep.
"""

from __future__ import annotations

import torch

from miserver.api.schemas.miserver_extension import ReturnSaeActivations
from miserver.ml.sae_config import SAEConfig
from miserver.ml.sae_encode import EncodeParams, encode_full
from miserver.ml.sae_wrapper import LoadedSAE
from miserver.services.request_activations import RequestActivationCapture

D_IN, D_SAE = 4, 8
# Identity-like encoder: the code is the input copied into the first D_IN features, so ties are exact.
TIED = torch.tensor([[1.0, 1.0, 1.0, 1.0]])


def _topk_params(k: int) -> EncodeParams:
    return EncodeParams(activation="topk", normalization="none", centred=False,
                        centring_source="cfg_field", k=k)


def _w_enc() -> torch.Tensor:
    w = torch.zeros(D_IN, D_SAE)
    w[torch.arange(D_IN), torch.arange(D_IN)] = 1.0
    return w


class TestEncoderTopKTies:
    def test_ties_keep_the_lower_indices(self):
        z = encode_full(_topk_params(2), _w_enc(), torch.zeros(D_SAE), None, None, TIED)
        assert torch.nonzero(z[0]).flatten().tolist() == [0, 1]

    def test_all_equal_wide_row_keeps_first_k(self):
        w = torch.eye(64)
        z = encode_full(_topk_params(3), w, torch.zeros(64), None, None, torch.ones(1, 64))
        assert torch.nonzero(z[0]).flatten().tolist() == [0, 1, 2]


class TestRequestReportTies:
    def test_reported_top_k_ties_go_to_the_lower_index(self):
        sae = LoadedSAE(W_enc=_w_enc(), b_enc=torch.zeros(D_SAE), W_dec=torch.zeros(D_SAE, D_IN),
                        b_dec=torch.zeros(D_IN),
                        config=SAEConfig(d_in=D_IN, d_sae=D_SAE, model_name="t", hook_name="t",
                                         hook_layer=0))
        cap = RequestActivationCapture(spec=ReturnSaeActivations(top_k=2, positions="all"),
                                       n_prompt=1, sae=sae, sae_id="s", layer=0,
                                       read_point="post_steering", encode_chunk=4)
        _, idx = cap._encode_topk(TIED)
        assert idx.tolist() == [[0, 1]]
