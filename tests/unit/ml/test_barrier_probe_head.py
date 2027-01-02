"""056 FTASKS 1.1: `BarrierProbeHead` against miWorkbench 070's published cases, and its ANALYTIC gradient against
autograd (gelu exact, gelu_tanh, silu, with and without LayerNorm, the paper head, unequal widths, a degenerate channel).

NCs (FTDD §10): M9 (no ÷σ) and M10a (LayerNorm backward drops the x̂ term) → `test_analytic_gradient_matches_autograd`
red; M10 (degenerate channels not zeroed) → `test_a_degenerate_channels_derivative_is_exactly_zero` red.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from miserver.ml import probe_architectures as pa
from miserver.ml.barrier_probe_head import BarrierProbeHead

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"
CASES = json.loads((SCHEMAS / "barrier-probe-cases.json").read_text())


def head_of(case: dict, dtype=torch.float64) -> BarrierProbeHead:
    return BarrierProbeHead.from_tensors(case["params"], case["tensors"], eps=case["eps"]).to(dtype=dtype)


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_every_published_case(case):
    """b, B, token scores, per-barrier scores and ∇B, case by case (computed here in float64, as the producer did)."""
    head = head_of(case)
    acts = torch.tensor(case["activations"], dtype=torch.float64)
    e = case["expected"]

    def close(got, want, name):
        want = torch.tensor(want, dtype=torch.float64)
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-6), (name, (got - want).abs().max())

    close(head.value(acts), e["b"], "b")
    close(head.composed(acts), e["B"], "B")
    close(head.token_scores(acts), e["token_scores"], "token_scores")
    close(head.per_barrier_token_scores(acts), e["per_barrier_token_scores"], "per_barrier")
    close(head.grad_B(acts), e["grad_B"], "grad_B")
    assert float(head.token_scores(acts).max()) == pytest.approx(e["row_score"], rel=1e-5, abs=1e-6)
    assert (float(head.token_scores(acts).max()) > 0) == e["fires"]


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_every_published_case_in_float32(case):
    """The served dtype: B within 1e-4 of the producer's float64 values."""
    head = head_of(case, torch.float32)
    acts = torch.tensor(case["activations"], dtype=torch.float32)
    got = head.composed(acts).double()
    want = torch.tensor(case["expected"]["B"], dtype=torch.float64)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_the_boundary_cases_fire_as_published():
    by = {c["name"]: c for c in CASES["cases"]}
    for name, fires in (("b-zero-exact", False), ("b-next-float32-below-zero", True)):
        case = by[name]
        assert case["expected"]["fires"] is fires
        head = head_of(case, torch.float32)
        assert (float(head.token_scores(torch.tensor(case["activations"])).max()) > 0) is fires


# ── the analytic gradient ─────────────────────────────────────────────────────────────────────────

def random_head(K=3, d=12, widths=(9, 7, 5), activation="gelu", layernorm=True, degenerate=(4,), seed=0,
                dtype=torch.float64) -> BarrierProbeHead:
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale=0.6):
        return torch.randn(*shape, generator=g, dtype=dtype) * scale

    sizes = [d, *widths, 1]
    std = r(d).abs() + 0.5
    for c in degenerate:
        std[c] = 0.0
    return BarrierProbeHead(
        mean=r(d), std=std,
        weights=tuple(r(K, sizes[i + 1], sizes[i]) for i in range(len(sizes) - 1)),
        biases=tuple(r(K, sizes[i + 1]) for i in range(len(sizes) - 1)),
        norms=(tuple((1.0 + r(K, w, scale=0.3), r(K, w, scale=0.3)) for w in widths) if layernorm else None),
        activation=activation, norm_eps=1e-5, kappa=20.0, delta=0.05)


def autograd_G(head: BarrierProbeHead, h: torch.Tensor) -> torch.Tensor:
    x = h.clone().requires_grad_(True)
    b = head.value(x)
    return torch.stack([torch.autograd.grad(b[:, k].sum(), x, retain_graph=True)[0] for k in range(head.k)], dim=1)


@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh", "silu", "relu"])
@pytest.mark.parametrize("layernorm", [False, True])
@pytest.mark.parametrize("dtype,rtol", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
def test_analytic_gradient_matches_autograd(activation, layernorm, dtype, rtol):
    head = random_head(activation=activation, layernorm=layernorm, dtype=dtype)
    h = torch.randn(5, head.d_model, generator=torch.Generator().manual_seed(1), dtype=dtype) * 2
    b, G = head.value_and_grad(h)
    ref = autograd_G(head, h)
    assert G.shape == (5, head.k, head.d_model)
    assert torch.allclose(b, head.value(h))
    atol = 1e-12 if dtype == torch.float64 else 1e-6
    assert torch.allclose(G, ref, rtol=rtol, atol=atol), (G - ref).abs().max()


def test_the_paper_head_gradient_matches_autograd():
    """070's default shape (d → 2048 → 1024 → 512 → 256 → 1, LayerNorm, exact GELU, K = 4) at a small d."""
    head = random_head(K=4, d=32, widths=(2048, 1024, 512, 256), activation="gelu", layernorm=True,
                       dtype=torch.float64, degenerate=(3,))
    h = torch.randn(2, 32, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    _, G = head.value_and_grad(h)
    ref = autograd_G(head, h)
    assert torch.allclose(G, ref, rtol=1e-10, atol=1e-13), (G - ref).abs().max()


def test_a_degenerate_channels_derivative_is_exactly_zero():
    head = random_head(degenerate=(4, 7))
    h = torch.randn(3, head.d_model, dtype=torch.float64)
    _, G = head.value_and_grad(h)
    assert torch.equal(G[..., 4], torch.zeros_like(G[..., 4]))
    assert torch.equal(G[..., 7], torch.zeros_like(G[..., 7]))
    assert bool((G[..., 0] != 0).all())


def test_value_and_grad_runs_under_inference_mode():
    """PD-056-T1: the served forward runs under inference mode, where autograd is unavailable."""
    head = random_head(dtype=torch.float32)
    with torch.inference_mode():
        h = torch.randn(2, head.d_model)
        b, G = head.value_and_grad(h)
    assert b.shape == (2, head.k) and G.shape == (2, head.k, head.d_model)


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_every_published_gradient_inside_inference_mode(case):
    """FR-055.13 AC: B within 1e-5 and ∇B within 1e-4 per element, computed INSIDE `torch.inference_mode()`."""
    acts = torch.tensor(case["activations"], dtype=torch.float64)
    with torch.inference_mode():
        head = head_of(case)
        B, scores, grad = head.composed(acts), head.token_scores(acts), head.grad_B(acts)
    assert grad.is_inference() and B.is_inference()
    for got, name, atol in ((B, "B", 1e-5), (scores, "token_scores", 1e-5), (grad, "grad_B", 1e-4)):
        want = torch.tensor(case["expected"][name], dtype=torch.float64)
        assert got.shape == want.shape and (got - want).abs().max() <= atol, (name, (got - want).abs().max())


@pytest.mark.parametrize("layernorm", [False, True])
def test_the_gradient_values_inside_inference_mode_are_autograds(layernorm):
    """PD-056-T1 at the served dtype: per-barrier ∇b_k inside inference mode against autograd outside it."""
    head = random_head(layernorm=layernorm, dtype=torch.float32)
    h = torch.randn(5, head.d_model, generator=torch.Generator().manual_seed(3))
    ref = autograd_G(head, h)
    with torch.inference_mode():
        _, G = head.value_and_grad(h.clone())
    assert G.is_inference()
    assert torch.allclose(G.clone(), ref, rtol=1e-5, atol=1e-6), (G - ref).abs().max()


@pytest.mark.parametrize("kappa", [0.7, 3.0, 10.0, 100.0])
def test_k1_composes_to_exactly_b_minus_delta(kappa):
    """FR-055.13 AC: no logsumexp drift with one barrier, in the monitor's composition AND the steering rule's (the two
    must agree on the sign of B at every position)."""
    from miserver.ml import barrier_steer_math
    from miserver.ml.barrier_probe_head import compose

    b = torch.randn(4096, 1, generator=torch.Generator().manual_seed(5)) * 3
    want = b[:, 0] - 0.05
    lse = -torch.logsumexp(-kappa * (b - 0.05), dim=-1) / kappa
    assert not torch.equal(lse, want), "the general form happens to be exact here: this proves nothing"
    assert torch.equal(compose(b, kappa, 0.05), want)
    B, pi = barrier_steer_math.compose(b, 0.05, kappa)
    assert torch.equal(B, want) and torch.equal(pi, torch.ones_like(b))


def test_steerable_only_with_a_c1_activation():
    assert random_head(activation="relu").steerable is False
    for act in ("gelu", "gelu_tanh", "silu"):
        assert random_head(activation=act).steerable is True
    assert pa.capabilities("barrier_mlp", {"per_barrier": {"activation": "relu"}}).steerable is False


def test_the_head_is_registered_and_built_from_a_block():
    case = next(c for c in CASES["cases"] if c["name"] == "k2-gelu-layernorm")

    class Source:
        def load_verified(self, sha):
            assert sha == "ab" * 32
            return {k: torch.tensor(v) for k, v in case["tensors"].items()}

    doc = {"kind": "mistudio.probe-definition/v2",
           "architecture": {"type": "barrier_mlp", "params": case["params"]},
           "head": {"weights_file": {"sha256": "ab" * 32}}, "read": {"layer": 3},
           "model": {"d_model": case["d_model"]}}
    head = pa.head_from_block(doc, source=Source())
    assert isinstance(head, BarrierProbeHead) and head.layer == 3 and head.k == 2
    assert pa.score_semantics("barrier_mlp") == "barrier_margin"
    assert head.SCORE_SEMANTICS == "barrier_margin"
    assert head.parameter_count == sum(v.numel() for n, v in Source().load_verified("ab" * 32).items()
                                       if n not in ("mean", "std"))


def test_missing_tensors_refuse():
    from miserver.core.errors import ProbeHeadTensorMismatchError

    case = CASES["cases"][0]
    tensors = dict(case["tensors"])
    tensors.pop("barrier.0.layers.0.bias")
    with pytest.raises(ProbeHeadTensorMismatchError):
        BarrierProbeHead.from_tensors(case["params"], tensors)


def test_to_moves_and_memoises():
    head = random_head(dtype=torch.float32)
    h64 = head.to(dtype=torch.float64)
    assert h64.dtype == torch.float64 and head.to(dtype=torch.float64) is h64
    assert head.to(dtype=torch.float32) is head
