"""The barrier probe head (070 `barrier_mlp`; 056 FTDD §6.1, FTASKS 1.1): K barrier MLPs over ONE standardisation,
composed into one barrier B, with an ANALYTIC gradient.

⚠ A SECOND IMPLEMENTATION OF A CONTRACT MIWORKBENCH OWNS (`backend/src/ml/barrier.py`, 070). Held to it by
`tests/unit/ml/test_barrier_probe_head.py`, which reproduces every case of the vendored
`docs/schemas/barrier-probe-cases.json` (b, B, token scores, ∇B) and checks the analytic gradient against autograd.

    z    = (h − μ) ⊙ r          r_i = 1/σ_i, and 0 where σ_i ≤ eps (a degenerate channel is ZEROED, `ProbeHead`'s rule)
    b_k  = MLP_k(z)            Linear → [LayerNorm] → φ per hidden block, then Linear to one output
    B    = −(1/κ)·logsumexp(−κ(b − δ))       δ once, inside B
    token score = −B (positive ⇔ violated); per-barrier score δ − b_k

The K barriers share one shape, so their weights are STACKED (`W_l` is (K, out, in)) and every barrier runs in one
batched einsum. `value_and_grad` is a hand-written backward (FTDD §6.1): it needs no autograd, so it runs under
`torch.inference_mode()`, where the served forward runs (PD-056-T1).

`steerable` is true only for a C¹ activation (gelu, gelu_tanh, silu): a ReLU barrier's gradient jumps, so it is a
monitor only (055 m5, `probe_architectures.capabilities`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
from torch import Tensor

from miserver.ml.mlp_probe_head import ACTIVATIONS

MERGE_RULES: tuple[str, ...] = ("lse", "top2", "qp")
C1_ACTIVATIONS: frozenset[str] = frozenset({"gelu", "gelu_tanh", "silu"})

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _d_gelu(x: Tensor) -> Tensor:
    """gelu′(x) = Φ(x) + x·φ(x) (exact, erf form, as `F.gelu`)."""
    return 0.5 * (1.0 + torch.erf(x * _INV_SQRT_2)) + x * _INV_SQRT_2PI * torch.exp(-0.5 * x * x)


def _d_gelu_tanh(x: Tensor) -> Tensor:
    """d/dx ½x(1 + tanh u), u = √(2/π)(x + 0.044715x³)."""
    t = torch.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x * x)


def _d_silu(x: Tensor) -> Tensor:
    """silu′(x) = σ(x)(1 + x(1 − σ(x)))."""
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _d_relu(x: Tensor) -> Tensor:
    return (x > 0).to(x.dtype)


DERIVATIVES: dict[str, Callable[[Tensor], Tensor]] = {
    "relu": _d_relu,
    "gelu": _d_gelu,
    "gelu_tanh": _d_gelu_tanh,
    "silu": _d_silu,
}


def compose(b: Tensor, kappa: float, delta: float) -> Tensor:
    """(..., K) -> (...): B = −(1/κ)·logsumexp(−κ(b − δ)) (stable at any κ). K = 1 is EXACTLY b_1 − δ (FR-055.13):
    multiplying by κ and dividing it out again would move the value by a rounding step."""
    if b.shape[-1] == 1:   # a shape, not a value
        return (b - delta)[..., 0]
    return -torch.logsumexp(-kappa * (b - delta), dim=-1) / kappa


def barrier_tensor_name(k: int, name: str) -> str:
    return f"barrier.{k}.{name}"


@dataclass(frozen=True)
class BarrierProbeHead:
    """`weights[l]` (K, out, in), `biases[l]` (K, out) per Linear (the last to one output); `norms[l]` (γ, β), each
    (K, out), per HIDDEN block or None; one `mean`/`std` (d,)."""

    mean: Tensor
    std: Tensor
    weights: tuple[Tensor, ...]
    biases: tuple[Tensor, ...]
    norms: tuple[tuple[Tensor, Tensor], ...] | None
    activation: str
    norm_eps: float = 1e-5
    kappa: float = 100.0
    delta: float = 0.0
    merge_rule_default: str = "lse"
    concepts: tuple[str, ...] = ()
    layer: int | None = None
    eps: float = 1e-6
    _memo: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    SCORE_SEMANTICS: ClassVar[str] = "barrier_margin"
    TYPE: ClassVar[str] = "barrier_mlp"

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}; known: {', '.join(ACTIVATIONS)}")
        if not self.kappa > 0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        if self.merge_rule_default not in MERGE_RULES:
            raise ValueError(f"merge_rule_default must be one of {MERGE_RULES}, got {self.merge_rule_default!r}")
        if not self.weights or len(self.weights) != len(self.biases):
            raise ValueError("a barrier head needs at least one Linear, each with a bias")
        d = self.mean.shape[0]
        if self.mean.shape != (d,) or self.std.shape != (d,):
            raise ValueError(f"mean/std must both be ({d},)")
        k = self.weights[0].shape[0]
        width = d
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            if w.ndim != 3 or w.shape[0] != k or w.shape[2] != width or tuple(b.shape) != (k, w.shape[1]):
                raise ValueError(f"layers.{i}: weight {tuple(w.shape)} / bias {tuple(b.shape)} do not chain from "
                                 f"width {width} with K={k}")
            width = w.shape[1]
        if width != 1:
            raise ValueError(f"the last Linear must have one output, has {width}")
        if self.norms is not None:
            if len(self.norms) != len(self.weights) - 1:
                raise ValueError(f"{len(self.norms)} LayerNorms for {len(self.weights) - 1} hidden blocks")
            for i, (g, beta) in enumerate(self.norms):
                shape = tuple(self.biases[i].shape)
                if tuple(g.shape) != shape or tuple(beta.shape) != shape:
                    raise ValueError(f"layers.{i}.norm: {tuple(g.shape)}/{tuple(beta.shape)}, block is {shape}")
        if self.concepts and len(self.concepts) != k:
            raise ValueError(f"{len(self.concepts)} concept names for {k} barriers")

    # ── construction ───────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_tensors(cls, params: Mapping[str, Any], tensors: Mapping[str, Any], *, layer: int | None = None,
                     eps: float = 1e-6, dtype: torch.dtype = torch.float32) -> BarrierProbeHead:
        """From a `barrier_mlp` params block (`k`, `per_barrier{hidden_widths, activation, norm, norm_eps}`, `kappa`,
        `delta`, `merge_rule_default`, `concepts`) and tensors named `mean`, `std`, `barrier.{k}.layers.{i}.…`.
        Missing or unexpected names, or wrong shapes, refuse (`ProbeHeadTensorMismatchError`)."""
        from miserver.core.errors import ProbeHeadTensorMismatchError
        from miserver.ml.probe_weights_layout import expected

        per = dict(params.get("per_barrier") or {})
        k = int(params.get("k") or 0)
        d = int(torch.as_tensor(tensors["mean"]).shape[0]) if "mean" in tensors else 0
        try:
            layout = expected({"type": "barrier_mlp", "params": dict(params)}, d)
        except ValueError as exc:
            raise ProbeHeadTensorMismatchError(
                f"the barrier block does not describe a weights layout: {exc}",
                details={"reason": "names", "fix": "Re-export the probe from miWorkbench."},
            ) from exc
        want = {t.name: t.shape for t in layout.tensors}
        got = set(tensors)
        if got != set(want):
            raise ProbeHeadTensorMismatchError(
                "the weights file's tensors are not the barrier layout its architecture block names",
                details={"reason": "names", "missing": sorted(set(want) - got), "unexpected": sorted(got - set(want)),
                         "fix": "Re-export the probe: the file and the definition must come from the same fit."},
            )

        def t(name: str) -> Tensor:
            value = torch.as_tensor(tensors[name], dtype=dtype).detach().to("cpu").contiguous()
            if tuple(value.shape) != tuple(want[name]):
                raise ProbeHeadTensorMismatchError(
                    f"{name} has shape {tuple(value.shape)}, expected {tuple(want[name])}",
                    details={"reason": "shape", "tensor": name, "shape": list(value.shape),
                             "expected": list(want[name])},
                )
            return value

        n_linear = len(per.get("hidden_widths") or []) + 1
        layernorm = per.get("norm") == "layernorm"
        weights = tuple(torch.stack([t(barrier_tensor_name(j, f"layers.{i}.weight")) for j in range(k)])
                        for i in range(n_linear))
        biases = tuple(torch.stack([t(barrier_tensor_name(j, f"layers.{i}.bias")) for j in range(k)])
                       for i in range(n_linear))
        norms = None
        if layernorm:
            norms = tuple(
                (torch.stack([t(barrier_tensor_name(j, f"layers.{i}.norm.weight")) for j in range(k)]),
                 torch.stack([t(barrier_tensor_name(j, f"layers.{i}.norm.bias")) for j in range(k)]))
                for i in range(n_linear - 1))
        return cls(
            mean=t("mean"), std=t("std"), weights=weights, biases=biases, norms=norms,
            activation=str(per.get("activation") or "relu"),
            norm_eps=float(per["norm_eps"]) if per.get("norm_eps") is not None else 1e-5,
            kappa=float(params["kappa"]) if params.get("kappa") is not None else 100.0,
            delta=float(params.get("delta") or 0.0),
            merge_rule_default=str(params.get("merge_rule_default") or "lse"),
            concepts=tuple(params.get("concepts") or ()),
            layer=layer, eps=eps,
        )

    @classmethod
    def from_block(cls, definition: Mapping[str, Any], source: Any) -> BarrierProbeHead:
        """From a stored v2 definition: tensors by digest through `source.load_verified(sha256)` (the head store in
        production), the shape from `architecture.params`, the width checked against `model.d_model`."""
        from miserver.core.errors import ProbeHeadTensorMismatchError

        params = (definition.get("architecture") or {}).get("params") or {}
        weights = definition["head"]["weights_file"]
        head = cls.from_tensors(params, source.load_verified(weights["sha256"]),
                                layer=int(definition["read"]["layer"]))
        d_model = (definition.get("model") or {}).get("d_model")
        if d_model is not None and head.d_model != int(d_model):
            raise ProbeHeadTensorMismatchError(
                "the weights file's width is not the model's d_model",
                details={"reason": "shape", "d": head.d_model, "d_model": d_model},
            )
        return head

    # ── shape and placement ────────────────────────────────────────────────────────────────────

    @property
    def k(self) -> int:
        return int(self.weights[0].shape[0])

    @property
    def d_model(self) -> int:
        return int(self.mean.shape[0])

    @property
    def device(self) -> torch.device:
        return self.weights[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.weights[0].dtype

    @property
    def steerable(self) -> bool:
        return self.activation in C1_ACTIVATIONS

    @property
    def parameter_count(self) -> int:
        """Every Linear and LayerNorm number of the K barriers; the standardisation is not counted."""
        n = sum(w.numel() + b.numel() for w, b in zip(self.weights, self.biases, strict=True))
        if self.norms is not None:
            n += sum(g.numel() + beta.numel() for g, beta in self.norms)
        return int(n)

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> BarrierProbeHead:
        """This head on `device` in `dtype` (defaults: unchanged), memoised per (device, dtype)."""
        device = torch.device(device) if device is not None else self.device
        dtype = dtype or self.dtype
        if device == self.device and dtype == self.dtype:
            return self
        key = f"{device}|{dtype}"
        cached = self._memo.get(key)
        if cached is not None:
            return cached  # type: ignore[no-any-return]

        def mv(x: Tensor) -> Tensor:
            return x.detach().to(device=device, dtype=dtype)

        copy = BarrierProbeHead(
            mean=mv(self.mean), std=mv(self.std),
            weights=tuple(mv(w) for w in self.weights), biases=tuple(mv(b) for b in self.biases),
            norms=None if self.norms is None else tuple((mv(g), mv(b)) for g, b in self.norms),
            activation=self.activation, norm_eps=self.norm_eps, kappa=self.kappa, delta=self.delta,
            merge_rule_default=self.merge_rule_default, concepts=self.concepts, layer=self.layer, eps=self.eps,
        )
        self._memo[key] = copy
        return copy

    def to_device(self, device: torch.device) -> BarrierProbeHead:
        return self.to(device=device)

    # ── forward ────────────────────────────────────────────────────────────────────────────────

    def _inv_std(self) -> Tensor:
        """r: 1/σ, and EXACTLY 0 on a degenerate channel (σ ≤ eps), so it contributes nothing (nor to ∇)."""
        cached = self._memo.get("_inv_std")
        if cached is None:
            degenerate = self.std.abs() <= self.eps
            cached = torch.where(degenerate, torch.zeros_like(self.std), 1.0 / torch.where(
                degenerate, torch.ones_like(self.std), self.std))
            self._memo["_inv_std"] = cached
        return cached

    def standardise(self, h: Tensor) -> Tensor:
        return (h.to(self.dtype) - self.mean) * self._inv_std()

    def _forward(self, h: Tensor, keep: bool) -> tuple[Tensor, list[tuple[Tensor, Tensor | None, Tensor | None]]]:
        """(..., d) -> b (..., K); with `keep`, per hidden block (q, x̂, σ) for the backward."""
        if h.shape[-1] != self.d_model:
            raise ValueError(f"activations are d_model={h.shape[-1]} but this probe is d_model={self.d_model}")
        act = ACTIVATIONS[self.activation]
        z = self.standardise(h)
        x = torch.einsum("...i,koi->...ko", z, self.weights[0]) + self.biases[0]
        saved: list[tuple[Tensor, Tensor | None, Tensor | None]] = []
        last = len(self.weights) - 1
        for i in range(last + 1):
            if i > 0:
                x = torch.einsum("...ki,koi->...ko", x, self.weights[i]) + self.biases[i]
            if i == last:
                break
            if self.norms is not None:
                mu = x.mean(dim=-1, keepdim=True)
                var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
                sigma = torch.sqrt(var + self.norm_eps)
                xhat = (x - mu) / sigma
                g, beta = self.norms[i]
                q = xhat * g + beta
            else:
                q, xhat, sigma = x, None, None
            if keep:
                saved.append((q, xhat, sigma))
            x = act(q)
        return x.squeeze(-1), saved

    def value(self, h: Tensor) -> Tensor:
        """(..., d) -> (..., K): every b_k on ONE standardisation of h."""
        return self._forward(h, keep=False)[0]

    b_values = value

    def composed(self, h: Tensor) -> Tensor:
        """(..., d) -> (...): B(h)."""
        return compose(self.value(h), self.kappa, self.delta)

    def token_scores(self, activations: Tensor) -> Tensor:
        """(..., T, d) -> (..., T): −B(h), in the head's dtype on its device (moved to the activations' device)."""
        return -self.to(device=activations.device).composed(activations)

    def per_barrier_token_scores(self, activations: Tensor) -> Tensor:
        """(..., T, d) -> (..., T, K): δ − b_k(h)."""
        return self.delta - self.to(device=activations.device).value(activations)

    def value_and_grad(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """(R, d) -> (b (R, K), G (R, K, d)) with G[r, k] = ∇_h b_k at h[r], in the RAW residual space.

        Analytic (FTDD §6.1): back through the output Linear, then per hidden block the activation (φ′(q)), the
        LayerNorm (γ, then (g − mean g − x̂·mean(g x̂))/σ), and the Linear; finally ⊙ r (÷σ, 0 on a degenerate channel).
        No autograd, so it works under `torch.inference_mode()`."""
        if h.ndim != 2:
            raise ValueError(f"value_and_grad takes (R, d), got {tuple(h.shape)}")
        b, saved = self._forward(h, keep=True)
        d_act = DERIVATIVES[self.activation]
        rows = h.shape[0]
        g = self.weights[-1][:, 0, :].unsqueeze(0).expand(rows, -1, -1)          # (R, K, d_{L-1})
        for i in range(len(self.weights) - 2, -1, -1):
            q, xhat, sigma = saved[i]
            g = g * d_act(q)
            if self.norms is not None:
                assert xhat is not None and sigma is not None
                g = g * self.norms[i][0]
                g = (g - g.mean(dim=-1, keepdim=True) - xhat * (g * xhat).mean(dim=-1, keepdim=True)) / sigma
            g = torch.einsum("rko,koi->rki", g, self.weights[i])                   # → (R, K, d_{i-1}); d at i = 0
        return b, g * self._inv_std()

    def grad_B(self, h: Tensor) -> Tensor:
        """(R, d) -> (R, d): ∇B = Σ_k softmax(−κ(b − δ))_k ∇b_k."""
        b, G = self.value_and_grad(h)
        w = torch.softmax(-self.kappa * (b - self.delta), dim=-1)
        return (w.unsqueeze(-1) * G).sum(dim=-2)

    def attention_logits(self, activations: Tensor) -> Tensor:  # noqa: ARG002 - the head protocol's signature
        raise ValueError("a barrier probe has no attention query; the `attention` rule is refused at import")


__all__ = ["BarrierProbeHead", "C1_ACTIVATIONS", "DERIVATIVES", "MERGE_RULES", "barrier_tensor_name", "compose"]
