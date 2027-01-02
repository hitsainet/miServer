"""The MLP probe head (055 FR-055.12, FTID §3.2): standardise, then Linear → [LayerNorm] → activation per hidden
block, then a Linear to one output. The per-token score is that output (``raw_margin``, like a linear head).

⚠ A SECOND IMPLEMENTATION OF A CONTRACT MIWORKBENCH OWNS (`backend/src/ml/mlp_head.py`), held to it by
`tests/unit/ml/test_mlp_probe_head.py`, which scores every case of the vendored `docs/schemas/mlp-probe-cases.json` at
absolute 1e-5, and by the parity gate at arm time.

* Standardisation is BY COMPOSITION (IC-055-3): the head holds a `ProbeHead` used only for `standardise`, so a
  degenerate channel (training std ≤ eps) is zeroed exactly as a linear probe zeroes it, never divided by a floor.
* `gelu` is the exact (erf) form, `gelu_tanh` the tanh approximation; LayerNorm uses the biased variance and the
  block's `norm_eps`. Dropout is a training device and never runs here.
* float32 regardless of the model's dtype, and memoised per device, as `ProbeHead.to_device` is.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from miserver.ml.probe_head import ProbeHead

#: The activations a hidden block may use (the v2 mirror's `ACTIVATIONS`, the vendored schema's enum).
ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "relu": F.relu,
    "gelu": F.gelu,
    "gelu_tanh": partial(F.gelu, approximate="tanh"),
    "silu": F.silu,
}

Layer = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class MlpProbeHead:
    """One MLP probe: `norm` (standardisation only), `layers` ((W [out, in], b [out]) per Linear, the last one to a
    single output), `norms` ((γ, β) per HIDDEN block, or None), `activation`, `norm_eps`."""

    norm: ProbeHead
    layers: tuple[Layer, ...]
    norms: tuple[Layer, ...] | None
    activation: str
    norm_eps: float = 1e-5
    layer: int | None = None
    SCORE_SEMANTICS: ClassVar[str] = "raw_margin"

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}; known: {', '.join(ACTIVATIONS)}")
        if len(self.layers) < 1:
            raise ValueError("an MLP head needs at least one Linear")
        width = self.norm.weight.shape[0]
        for i, (w, b) in enumerate(self.layers):
            if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
                raise ValueError(
                    f"layers.{i}: weight {tuple(w.shape)} / bias {tuple(b.shape)} do not follow a width of {width}")
            width = w.shape[0]
        if width != 1:
            raise ValueError(f"the last Linear must have one output, has {width}")
        if self.norms is not None:
            if len(self.norms) != len(self.layers) - 1:
                raise ValueError(f"{len(self.norms)} LayerNorms for {len(self.layers) - 1} hidden blocks")
            for i, (g, beta) in enumerate(self.norms):
                out = self.layers[i][0].shape[0]
                if g.shape != (out,) or beta.shape != (out,):
                    raise ValueError(f"layers.{i}.norm: shapes {tuple(g.shape)}/{tuple(beta.shape)}, block is {out}")

    # ── construction ───────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        *,
        activation: str,
        norm: str = "none",
        norm_eps: float | None = None,
        eps: float = 1e-6,
        layer: int | None = None,
    ) -> MlpProbeHead:
        """Build from tensors named as D069-15 names them (`mean`, `std`, `layers.{i}.weight|bias`,
        `layers.{i}.norm.weight|bias`). A missing or unexpected name refuses (`ProbeHeadTensorMismatchError`)."""
        from miserver.core.errors import ProbeHeadTensorMismatchError

        def f32(t: Any) -> torch.Tensor:
            return torch.as_tensor(t, dtype=torch.float32).detach().to("cpu").contiguous()

        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; known: {', '.join(ACTIVATIONS)}")
        n = 0
        while f"layers.{n}.weight" in tensors:
            n += 1
        layernorm = norm == "layernorm"
        expected = {"mean", "std"} | {f"layers.{i}.{p}" for i in range(n) for p in ("weight", "bias")}
        if layernorm:
            expected |= {f"layers.{i}.norm.{p}" for i in range(n - 1) for p in ("weight", "bias")}
        got = set(tensors)
        if n == 0 or got != expected:
            raise ProbeHeadTensorMismatchError(
                "the weights file's tensors are not the MLP layout its architecture block names",
                details={"reason": "names", "missing": sorted(expected - got), "unexpected": sorted(got - expected),
                         "fix": "Re-export the probe: the file and the definition must come from the same fit."},
            )
        mean, std = f32(tensors["mean"]), f32(tensors["std"])
        try:
            return cls(
                norm=ProbeHead(weight=torch.zeros_like(mean), mean=mean, std=std, eps=eps, layer=layer),
                layers=tuple((f32(tensors[f"layers.{i}.weight"]), f32(tensors[f"layers.{i}.bias"]))
                             for i in range(n)),
                norms=(tuple((f32(tensors[f"layers.{i}.norm.weight"]), f32(tensors[f"layers.{i}.norm.bias"]))
                             for i in range(n - 1)) if layernorm else None),
                activation=activation,
                norm_eps=float(norm_eps) if norm_eps is not None else 1e-5,
                layer=layer,
            )
        except ValueError as exc:
            raise ProbeHeadTensorMismatchError(
                f"the weights file's shapes do not chain: {exc}",
                details={"reason": "shape",
                         "fix": "Re-export the probe: the file and the definition must come from the same fit."},
            ) from exc

    @classmethod
    def from_block(cls, definition: Mapping[str, Any], source: Any) -> MlpProbeHead:
        """From a stored v2 definition: the weights by digest through `source.load_verified(sha256)` (the head store
        in production, FTID §3.6), the shape from `architecture.params`, the width from `model.d_model`."""
        from miserver.core.errors import ProbeHeadTensorMismatchError

        params = (definition.get("architecture") or {}).get("params") or {}
        weights = definition["head"]["weights_file"]
        head = cls.from_tensors(
            source.load_verified(weights["sha256"]),
            activation=params["activation"],
            norm=params.get("norm") or "none",
            norm_eps=params.get("norm_eps"),
            layer=int(definition["read"]["layer"]),
        )
        widths = [w.shape[0] for w, _ in head.layers[:-1]]
        d_model = (definition.get("model") or {}).get("d_model")
        if widths != list(params.get("hidden_widths") or []) or (
                d_model is not None and head.norm.weight.shape[0] != int(d_model)):
            raise ProbeHeadTensorMismatchError(
                "the weights file's widths are not the ones the architecture block declares",
                details={"reason": "shape", "hidden_widths": widths,
                         "declared_hidden_widths": params.get("hidden_widths"),
                         "d": head.norm.weight.shape[0], "d_model": d_model},
            )
        return head

    # ── the protocol every head serves (ProbeHeadLike) ─────────────────────────────────────────

    @property
    def device(self) -> torch.device:
        return self.layers[0][0].device

    @property
    def parameter_count(self) -> int:
        """Every fitted Linear and LayerNorm number; the standardisation statistics are not counted."""
        n = sum(w.numel() + b.numel() for w, b in self.layers)
        if self.norms is not None:
            n += sum(g.numel() + beta.numel() for g, beta in self.norms)
        return int(n)

    def token_scores(self, activations: torch.Tensor) -> torch.Tensor:
        """(..., T, d) -> (..., T), in float32 on the activations' device."""
        d = self.layers[0][0].shape[1]
        if activations.shape[-1] != d:
            raise ValueError(f"activations are d={activations.shape[-1]} but this probe is d={d}")
        head = self.to_device(activations.device)
        act = ACTIVATIONS[head.activation]
        x = head.norm.standardise(activations.to(torch.float32))
        last = len(head.layers) - 1
        for i, (w, b) in enumerate(head.layers):
            x = x @ w.T + b
            if i < last:
                if head.norms is not None:
                    g, beta = head.norms[i]
                    x = F.layer_norm(x, (x.shape[-1],), g, beta, eps=head.norm_eps)
                x = act(x)
        return x.squeeze(-1)

    def to_device(self, device: torch.device) -> MlpProbeHead:
        """This head on `device` in float32, memoised per device (a memo outside the fields, as `ProbeHead`'s)."""
        if self.device == device:
            return self
        memo: dict[str, MlpProbeHead] = self.__dict__.setdefault("_device_copies", {})
        cached = memo.get(str(device))
        if cached is not None:
            return cached

        def move(pairs: tuple[Layer, ...] | None) -> tuple[Layer, ...] | None:
            if pairs is None:
                return None
            return tuple((a.to(device=device, dtype=torch.float32), c.to(device=device, dtype=torch.float32))
                         for a, c in pairs)

        moved = move(self.layers)
        assert moved is not None
        memo[str(device)] = copy = MlpProbeHead(
            norm=self.norm.to_device(device), layers=moved, norms=move(self.norms),
            activation=self.activation, norm_eps=self.norm_eps, layer=self.layer,
        )
        return copy

    def attention_logits(self, activations: torch.Tensor) -> torch.Tensor:
        """Refused: an MLP head has no attention query, and its import refuses the `attention` rule (PD-055-10)."""
        raise ValueError("an MLP probe has no attention query; the `attention` rule is refused at import")
