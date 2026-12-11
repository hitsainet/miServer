"""A tiny REAL model, an imported lens and a semantic case for the J-Lens mount and readout tests (ENH-016 046 P5,
P6; FTID §8.1).

The model is a 4-layer Llama built from a seed (hidden 64, vocabulary 256, the WordLevel tokenizer of
`weights_fixtures`), so every 0-based layer index the lens names is a real block. The lens is fitted on layers 1 to
3 by default and imported through the real store (`jlens_store.import_lens`, local source).

**The semantic case is FOUND, not assumed** (FTID §16): `find_semantic_case` reads the real readout of a prompt and
its control through the lens and picks a token that is in the prompt's last-position top-n at some fitted layer, in
the control's at none, and not inside the prompt text. The mount then runs SEMANTIC on that case through the real
path. `find_semantic_case(..., must_fail_with=<other host>)` also requires the token to be absent under another lens
(the permuted one) at every layer, so the permuted lens fails SEMANTIC by construction of the case, not by luck.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from miserver.ml.model_loader import LoadedModel, LoadedModelState
from miserver.services import jlens_readout, jlens_store, resident_identity
from tests.support import jlens_fixtures as fx
from tests.unit.weights_fixtures import tiny_tokenizer

MODEL_ID = 41
REPO = "tiny-org/tiny-llama"
D_MODEL = 64
N_LAYERS = 4
VOCAB = 256
FITTED = (1, 2, 3)
PROMPT = "w40 w41 w42 w43"
CONTROL = "w90 w91 w92 w93"


def tiny_llama4(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(hidden_size=D_MODEL, intermediate_size=128, num_hidden_layers=N_LAYERS,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB, tie_word_embeddings=False)
    return LlamaForCausalLM(config).to(torch.float32).eval()


def install(model: Any = None, *, engine: str | None = None, quantization: str = "FP32") -> LoadedModel:
    """The resident model, with the identity basis a real load records."""
    loaded = LoadedModel(model_id=MODEL_ID, model_name="tiny-llama", model=model if model is not None else tiny_llama4(),
                         tokenizer=tiny_tokenizer(), loaded_at=datetime(2026, 12, 9), dtype="float32")
    if engine is not None:
        loaded.engine = engine
    LoadedModelState().set(loaded)
    resident_identity.record_identity_basis(MODEL_ID, {"repo_id": REPO, "revision": "a" * 40,
                                                       "revision_source": "download_metadata",
                                                       "quantization": quantization})
    return loaded


def clear() -> None:
    LoadedModelState()._loaded = None
    LoadedModelState()._unloading = False
    resident_identity._identity_basis.clear()


def payload(layers=FITTED, seed: int = 0, scale: float = 1.0) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    J = {int(x): (torch.eye(D_MODEL) + torch.randn(D_MODEL, D_MODEL, generator=g) * 0.3 * scale).to(torch.float16)
         for x in layers}
    return {"J": J, "d_model": D_MODEL, "source_layers": sorted(J), "n_prompts": 4}


def permuted(p: dict[str, Any]) -> dict[str, Any]:
    """The same matrices on rotated layers (layer i reads layer i+1's matrix)."""
    keys = sorted(p["J"])
    J = {keys[i]: p["J"][keys[(i + 1) % len(keys)]].flip(0) for i in range(len(keys))}
    return {**p, "J": J}


async def import_lens(app_db: Any, root: Path, *, slug: str = "tiny", p: dict[str, Any] | None = None,
                      identity: dict[str, Any] | None = None) -> Any:
    directory = root / "incoming" / slug
    fx.write_lens_dir(directory, slug=slug, payload=p if p is not None else payload(), d_model=D_MODEL,
                      n_layers=N_LAYERS, n_vocab=VOCAB, config_extra=None)
    cfg = directory / "config.yaml"
    cfg.write_text(cfg.read_text().replace("model: tiny-llama", f"model: {REPO}"), encoding="utf-8")
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(directory))
        if identity is not None:
            row.identity = identity
            await session.commit()
        return row


def host_of(p: dict[str, Any]) -> dict[int, torch.Tensor]:
    return {int(k): v for k, v in p["J"].items()}


def last_tops(model: Any, tokenizer: Any, host: dict[int, torch.Tensor], text: str, top_n: int = 8) -> dict[int, list[str]]:
    ids = jlens_readout.encode(tokenizer, text, True)
    positions = jlens_readout.compute(model, tokenizer, ids, {"jacobian": sorted(host)}, top_n,
                                      lambda layer: host[layer])
    return {layer: tokens for layer, tokens in zip(sorted(host), positions[-1]["results"][0]["top_tokens"])}


def find_semantic_case(model: Any, tokenizer: Any, host: dict[int, torch.Tensor], *,
                       must_fail_with: dict[int, torch.Tensor] | None = None, top_n: int = 8) -> dict[str, Any]:
    on_prompt = last_tops(model, tokenizer, host, PROMPT, top_n)
    on_control = last_tops(model, tokenizer, host, CONTROL, top_n)
    banned = {t for tokens in on_control.values() for t in tokens}
    if must_fail_with is not None:
        banned |= {t for tokens in last_tops(model, tokenizer, must_fail_with, PROMPT, top_n).values() for t in tokens}
    for layer in sorted(on_prompt):
        for token in on_prompt[layer]:
            t = token.strip()
            if t and t not in banned and t not in PROMPT:
                return {"prompt": PROMPT, "expected_intermediate": t, "control_prompt": CONTROL, "top_n": top_n,
                        "source": "found on the fixture model"}
    raise AssertionError("no discriminative token on this fixture; change the seed")


def write_cases(path: Path, *, default: dict[str, Any] | None = None,
                per_model: list[dict[str, Any]] | None = None) -> Path:
    semantic: dict[str, Any] = {}
    if default is not None:
        semantic["default"] = default
    if per_model is not None:
        semantic["per_model"] = per_model
    path.write_text(json.dumps({"version": 1, "semantic": semantic, "readout_cases": []}), encoding="utf-8")
    return path


class RecordingInference:
    """`run_model_work` as the real service shapes it (the work runs in a worker thread), counting the calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def run_model_work(self, fn):
        import asyncio

        self.calls += 1
        return await asyncio.to_thread(fn)
