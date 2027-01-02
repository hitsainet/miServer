"""An attention-only GraniteMoeHybrid model generates with a KV cache, unpatched (debt 2026-12-26).

The loader used to wrap ``model.model._update_mamba_mask`` so an attention-only granite-4.0 config
would not raise on a cache without linear-attention layers. Under the pinned transformers that method
no longer exists, so the wrap returned early on every load and did nothing; it was removed. These
tests pin the live behaviour the wrap once guarded: a tiny attention-only GraniteMoeHybrid model
generates under every cache mode miServer passes (``hybrid`` is forced for hybrid model types by
``InferenceService``; ``static`` and the default come from server config), and the loader leaves the
model's methods alone.
"""

from __future__ import annotations

import pytest
import torch
from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

from miserver.ml import transformers_loader


def _tiny_attention_only() -> GraniteMoeHybridForCausalLM:
    torch.manual_seed(0)
    config = GraniteMoeHybridConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_local_experts=0,
        shared_intermediate_size=32,
        layer_types=["attention", "attention"],
        mamba_n_heads=4,
        mamba_d_head=16,
    )
    return GraniteMoeHybridForCausalLM(config).eval()


@pytest.mark.parametrize("cache_implementation", ["hybrid", "static", None])
def test_attention_only_granite_hybrid_generates_with_cache(cache_implementation):
    model = _tiny_attention_only()
    assert "hybrid" in model.config.model_type
    out = model.generate(
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=4,
        do_sample=False,
        cache_implementation=cache_implementation,
    )
    assert out.shape == (1, 7)


def test_cached_and_uncached_greedy_decode_agree():
    """The cache path must decode what a full recompute decodes: a mask fallback that drops the
    attention mask on cached steps would diverge here, not raise."""
    model = _tiny_attention_only()
    prompt = torch.tensor([[1, 2, 3]])
    cached = model.generate(prompt, max_new_tokens=4, do_sample=False, use_cache=True)
    uncached = model.generate(prompt, max_new_tokens=4, do_sample=False, use_cache=False)
    assert cached.tolist() == uncached.tolist()


def test_loader_carries_no_granite_mask_patch():
    """The dead wrap stays gone: nothing in the loader rebinds a model's mask method."""
    assert not hasattr(transformers_loader, "_patch_granite_hybrid_mamba_mask")
