"""ENH-016 046 P6.1 (FTASKS 6.1, 6.3): the readout math against a hand-computed case, the chunked unembedding, and
the final norm with no fallback.

NCs (recorded in 0xcc/reviews/046_controls_2026-12-09.md): M28 unit half (the final norm skipped in `readout_math`:
the hand-computed case goes red); the running log-sum-exp replaced by the chunk's own (red whenever the vocabulary
spans more than one chunk).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from miserver.core.errors import JLensFinalNormUnresolvedError
from miserver.ml import jlens_lens


def _hand(J, h, norm, W_U, k):
    """softmax(W_U @ norm(J @ h)) per position, top-k, computed the plain way."""
    t = h @ J.T
    n = norm(t)
    probs = torch.softmax(n.float() @ W_U.float().T, dim=-1)
    vals, ids = torch.topk(probs, k, dim=-1)
    return ids, vals


@pytest.fixture
def case():
    g = torch.Generator().manual_seed(3)
    d, vocab, positions = 6, 11, 4
    J = torch.randn(d, d, generator=g)
    h = torch.randn(positions, d, generator=g)
    W_U = torch.randn(vocab, d, generator=g)
    norm = nn.LayerNorm(d)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.2, 3.0, d))  # a learned gain far from uniform: rankings depend on it
        norm.bias.copy_(torch.linspace(-0.5, 0.5, d))
    return J, h, norm, W_U


@pytest.mark.parametrize("chunk_rows", [3, 4, 11, 8192])
def test_the_readout_equals_the_hand_computed_softmax(case, chunk_rows):
    J, h, norm, W_U = case
    out = jlens_lens.readout_math(lambda layer: J, {5: h}, norm, W_U, 5, {"jacobian": [5]}, chunk_rows=chunk_rows)
    ids, probs = out["jacobian"][5]
    want_ids, want_probs = _hand(J, h, norm, W_U, 5)
    assert torch.equal(ids, want_ids)
    assert torch.allclose(probs, want_probs, atol=1e-6)


def test_logit_reads_the_residual_without_the_lens(case):
    J, h, norm, W_U = case
    out = jlens_lens.readout_math(lambda layer: (_ for _ in ()).throw(AssertionError("no matrix for logit")),
                                  {0: h}, norm, W_U, 3, {"logit": [0]})
    ids, _ = out["logit"][0]
    want = torch.topk(torch.softmax(norm(h).float() @ W_U.T, -1), 3, -1).indices
    assert torch.equal(ids, want)


def test_top_n_larger_than_the_vocabulary_is_the_vocabulary(case):
    J, h, norm, W_U = case
    ids, probs = jlens_lens.top_n_softmax(norm(h @ J.T), W_U, 64, chunk_rows=4)
    assert ids.shape == (h.shape[0], W_U.shape[0])
    assert torch.allclose(probs.sum(-1), torch.ones(h.shape[0]), atol=1e-5)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])


class _Tower(nn.Module):
    """The final norm beside a NESTED decoder list (gemma-4's layout): found from the list's parent."""

    def __init__(self, with_norm=True):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Decoder()
        if with_norm:
            self.model.language_model.norm = nn.LayerNorm(4)


def test_the_final_norm_is_found_beside_a_nested_layer_list(monkeypatch):
    tower = _Tower()
    monkeypatch.setattr(jlens_lens, "_decoder_layers", lambda model: model.model.language_model.layers)
    assert jlens_lens.final_norm(tower) is tower.model.language_model.norm


def test_no_final_norm_is_refused_with_no_fallback(monkeypatch):
    tower = _Tower(with_norm=False)
    tower.model.norm = lambda x: x  # a callable that is not a module does not count
    monkeypatch.setattr(jlens_lens, "_decoder_layers", lambda model: model.model.language_model.layers)
    with pytest.raises(JLensFinalNormUnresolvedError):
        jlens_lens.final_norm(tower)
