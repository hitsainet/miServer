"""055 FTASKS 4.1 / 4.4: `MlpProbeHead` against miWorkbench 069's published cases, and the head protocol.

Every case of the vendored `docs/schemas/mlp-probe-cases.json` (activation × norm × every rule the `mlp` type admits,
plus the ReLU-kink case) is scored at absolute 1e-5 on CPU: per-token scores, and the row score through the shared
`combine`. M9 (FTDD §10): `gelu(approximate="tanh")` → exact turns the `gelu_tanh` cases red.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from miserver.ml.mlp_probe_head import MlpProbeHead
from miserver.ml.probe_head import ProbeHead, combine

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "mlp-probe-cases.json").read_text())


def head_of(case: dict) -> MlpProbeHead:
    p = case["params"]
    return MlpProbeHead.from_tensors(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()},
        activation=p["activation"], norm=p["norm"], norm_eps=p["norm_eps"], eps=case["eps"])


def test_the_case_file_covers_every_activation_and_norm():
    seen = {(c["params"]["activation"], c["params"]["norm"]) for c in CASES["cases"]}
    assert seen == {(a, n) for a in ("relu", "gelu", "gelu_tanh", "silu") for n in ("none", "layernorm")}


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_mlp_cases(case):
    head = head_of(case)
    acts = torch.tensor(case["activations"], dtype=torch.float32)
    scores = head.token_scores(acts)
    expected = torch.tensor(case["expected_token_scores"], dtype=torch.float32)
    assert scores.dtype == torch.float32
    assert torch.allclose(scores, expected, rtol=0, atol=1e-5), (scores - expected).abs().max()
    row = combine(case["rule"], scores.unsqueeze(0), **case["rule_params"])
    assert float(row[0]) == pytest.approx(case["expected_row_score"], abs=1e-5)


def test_a_degenerate_channels_drift_scores_as_the_mean():
    """Channel 3 has training std 0: moving it off its mean must not move the score (zeroed, never ÷ a floor)."""
    case = CASES["cases"][0]
    assert case["degenerate_channels"] == [3]
    head = head_of(case)
    at_mean = torch.tensor(case["activations"], dtype=torch.float32)
    at_mean[:, 3] = torch.tensor(case["tensors"]["mean"][3])
    drifted = at_mean.clone()
    drifted[:, 3] += 0.001
    assert torch.equal(head.token_scores(drifted), head.token_scores(at_mean))


def test_the_width_is_checked():
    head = head_of(CASES["cases"][0])
    with pytest.raises(ValueError, match="d=9"):
        head.token_scores(torch.zeros(2, 9))


def test_an_unknown_activation_refuses_at_construction():
    case = CASES["cases"][0]
    with pytest.raises(ValueError, match="unknown activation"):
        MlpProbeHead.from_tensors({k: torch.tensor(v) for k, v in case["tensors"].items()}, activation="tanh")


def test_a_missing_tensor_refuses_by_name():
    from miserver.core.errors import ProbeHeadTensorMismatchError

    tensors = {k: torch.tensor(v) for k, v in CASES["cases"][5]["tensors"].items()}  # a layernorm case
    del tensors["layers.1.norm.bias"]
    with pytest.raises(ProbeHeadTensorMismatchError) as exc:
        MlpProbeHead.from_tensors(tensors, activation="relu", norm="layernorm", norm_eps=0.01)
    assert exc.value.details["missing"] == ["layers.1.norm.bias"]


# ── 4.4: the protocol every head serves ──────────────────────────────────────────────────────────


def test_device_parameter_count_and_semantics():
    case = CASES["cases"][5]                      # layernorm: [6, 4] with two LayerNorms over d = 8
    head = head_of(case)
    assert head.device == torch.device("cpu")
    assert head.parameter_count == (8 * 6 + 6) + (6 * 4 + 4) + (4 + 1) + 2 * 6 + 2 * 4
    assert MlpProbeHead.SCORE_SEMANTICS == "raw_margin"
    linear = ProbeHead(weight=torch.ones(8), mean=torch.zeros(8), std=torch.ones(8),
                       attention_query=torch.ones(8))
    assert linear.device == torch.device("cpu")
    assert linear.parameter_count == 8 + 1 + 8
    assert ProbeHead.SCORE_SEMANTICS == "raw_margin"


def test_to_device_is_memoised_per_device():
    head = head_of(CASES["cases"][0])
    assert head.to_device(torch.device("cpu")) is head
    meta = torch.device("meta")
    first = head.to_device(meta)
    assert first.device == meta and first.norm.device == meta
    assert head.to_device(meta) is first


# ── review 2026-12-27: two survivors pinned (u_widths, u_vsrc) ─────────────────


class _DictSource:
    def __init__(self, tensors):
        self.tensors = tensors

    def load_verified(self, sha256):
        return self.tensors


def _block(case: dict, hidden_widths: list[int]) -> dict:
    p = case["params"]
    d = len(case["tensors"]["mean"])
    return {"architecture": {"type": "mlp", "params": {"activation": p["activation"], "norm": p["norm"],
                                                       "norm_eps": p["norm_eps"], "hidden_widths": hidden_widths}},
            "head": {"weights_file": {"sha256": "a" * 64}}, "read": {"layer": 0}, "model": {"d_model": d}}


def test_from_block_refuses_widths_the_architecture_does_not_declare():
    from miserver.core.errors import ProbeHeadTensorMismatchError

    case = CASES["cases"][0]
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}
    widths = [len(v) for k, v in case["tensors"].items() if k.endswith(".bias")][:-1]
    source = _DictSource(tensors)
    assert MlpProbeHead.from_block(_block(case, widths), source).layers[0][0].shape[0] == widths[0]
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        MlpProbeHead.from_block(_block(case, [w + 1 for w in widths]), source)
    assert err.value.details["reason"] == "shape"


def test_the_verified_source_serves_only_its_digest():
    from miserver.services.probe_arming import _VerifiedSource

    source = _VerifiedSource("a" * 64, {"mean": torch.zeros(1)})
    assert set(source.load_verified("a" * 64)) == {"mean"}
    with pytest.raises(ValueError):
        source.load_verified("b" * 64)
