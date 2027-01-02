"""Shared fixtures for the 056 hook, order and runtime tests: barrier heads with a known verdict on a tiny Llama, a
fresh ledger and runtime per test, and helpers to run a prefill and decode steps under `torch.inference_mode()`."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.ml.barrier_steer_hooker import Composition
from miserver.ml.layer_resolution import get_layer
from miserver.services.barrier_steer_ledger import BarrierSteerLedger
from miserver.services.barrier_steer_runtime import BarrierSteerRuntime

D = 64
LAYER = 0


def head(bias: float, *, K: int = 1, d: int = D, seed: int = 0, widths: Sequence[int] = (8,),
         activation: str = "gelu", dtype: torch.dtype = torch.float32, scale: float = 0.05) -> BarrierProbeHead:
    """A barrier whose output bias is `bias`: very negative → violated everywhere, very positive → never."""
    g = torch.Generator().manual_seed(seed)
    sizes = [d, *widths, 1]
    weights = tuple(torch.randn(K, sizes[i + 1], sizes[i], generator=g, dtype=dtype) * scale
                    for i in range(len(sizes) - 1))
    biases = [torch.randn(K, sizes[i + 1], generator=g, dtype=dtype) * scale for i in range(len(sizes) - 1)]
    biases[-1] = torch.full((K, 1), float(bias), dtype=dtype)
    return BarrierProbeHead(mean=torch.zeros(d, dtype=dtype), std=torch.ones(d, dtype=dtype), weights=weights,
                            biases=tuple(biases), norms=None, activation=activation, kappa=20.0, delta=0.0)


def composition(*heads: tuple[str, BarrierProbeHead, float], layer: int = LAYER, merge_rule: str = "lse",
                fail_mode: str = "flag", qp_iters: int = 200, breaker_failures: int = 3) -> Composition:
    alphas = tuple(a for _, _, a in heads)
    return Composition(layer=layer, heads=tuple((p, h) for p, h, _ in heads), kappa=heads[0][1].kappa,
                       delta=heads[0][1].delta, merge_rule=merge_rule, alpha=min(alphas), qp_iters=qp_iters,
                       fail_mode=fail_mode, breaker_failures=breaker_failures, alphas=alphas)


def fresh() -> tuple[BarrierSteerLedger, BarrierSteerRuntime]:
    ledger = BarrierSteerLedger()
    return ledger, BarrierSteerRuntime(ledger=ledger)


def install(model, runtime, comp: Composition):
    return runtime.install(comp.layer, comp, get_layer(model, comp.layer))


class NextLayerInput:
    """Records the residual entering layer ℓ+1 (= layer ℓ's output after every hook), one tensor per forward."""

    def __init__(self, model, layer: int = LAYER):
        self.seen: list[torch.Tensor] = []
        self.handle = get_layer(model, layer + 1).register_forward_pre_hook(self._pre)

    def _pre(self, _m, args):
        self.seen.append(args[0].detach().clone())

    def remove(self) -> None:
        self.handle.remove()


def generate(model, ids: torch.Tensor, steps: int, *, ledger: BarrierSteerLedger | None = None,
             runtime: BarrierSteerRuntime | None = None, chunks: Sequence[int] | None = None,
             forced: Sequence[int] | None = None) -> list[torch.Tensor]:
    """Prefill `ids` (optionally in `chunks`), then `steps` decode steps feeding `forced` tokens (else greedy).
    Opens the ledger for the request when given (the test reads its snapshot, then closes it). Returns the logits of each forward's last position."""
    if ledger is not None:
        ledger.open(in_scope=True, armed=runtime.armed_snapshot() if runtime else ("x",), n_prompt=ids.shape[-1])
    out: list[torch.Tensor] = []
    with torch.inference_mode():
        pkv = None
        pieces = list(chunks) if chunks else [ids.shape[-1]]
        start = 0
        for n in pieces:
            res = model(ids[:, start:start + n], past_key_values=pkv, use_cache=True)
            pkv = res.past_key_values
            start += n
        out.append(res.logits[:, -1].clone())
        for s in range(steps):
            nxt = (torch.full((ids.shape[0], 1), forced[s], dtype=torch.long) if forced is not None
                   else res.logits[:, -1].argmax(-1, keepdim=True))
            res = model(nxt, past_key_values=pkv, use_cache=True)
            pkv = res.past_key_values
            out.append(res.logits[:, -1].clone())
    return out
