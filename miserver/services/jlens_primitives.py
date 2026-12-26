"""The four primitives a J-Lens intervention profile serves (ENH-016 048 FR-048.2, D47; FTID §3.4).

Invariants kept here:
- **Exhaustive dispatch.** ``apply`` is a ``match`` with one arm per primitive and a raising default: an unknown
  primitive never falls through to another's arithmetic (M2). ``coordinate_swap`` has its OWN arm: the miWorkbench
  defect that routed the swap to the additive branch (``jlens_intervention.py:156-163``) is what M1 breaks.
- **Out of place.** ``apply`` returns a new tensor and never writes into ``h`` (a read hook that ran first keeps the
  exact tensor it saw, FR-048.8).
- **Float32 arithmetic.** The math runs in float32 whatever the served dtype and the result is cast back to ``h``'s
  dtype, so a 16-bit model gets the float32 answer rounded once.

With ``û``, ``â``, ``b̂`` unit directions and ``h`` one position's hidden state:
``additive`` ``h + s·û``; ``projective_ablation`` ``h − (h·û)·û``; ``clamp`` ``h + (v − h·û)·û`` (``v`` the authored
value, ``clamp_basis: "authored_value"``); ``coordinate_swap`` the PSEUDOINVERSE EXCHANGE (ENH-016 B2, the published
method): ``V = [â b̂]``, ``c = V⁺h`` (``V⁺ = (VᵀV)⁻¹Vᵀ``), ``h' = h + V(σ(c) − c)`` with ``σ`` swapping the two
coordinates. It is exact for a non-orthogonal pair (after the swap ``V⁺h' = σ(V⁺h)``), leaves the orthogonal complement
of ``span(V)`` untouched, and equals the unit-projection exchange only when ``â ⟂ b̂``. A near-parallel pair (the
Gram determinant at zero) is refused at import (``MAX_SWAP_COSINE``) and raises here rather than divide by ~0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from miserver.core.errors import JLensPrimitiveUnsupportedError

#: The served primitives (FR-048.2), in miWorkbench's spelling.
SERVED: tuple[str, ...] = ("additive", "projective_ablation", "clamp", "coordinate_swap")
#: Named in the refusal as out of scope (BRD §8).
OUT_OF_SCOPE: tuple[str, ...] = ("dynamic_topk_ablation",)
#: miWorkbench's `MAX_SWAP_COSINE` (`jlens_intervention.py:146`): a swap pair closer than this is refused at import.
MAX_SWAP_COSINE = 0.99


@dataclass(frozen=True)
class PrimitiveSpec:
    """One layer's primitive. ``u`` for additive, ablation and clamp; ``a`` and ``b`` for the swap. Vectors are unit,
    float32, already on the layer's device (the hooker places them once at install)."""

    primitive: str
    u: Optional[torch.Tensor] = None
    a: Optional[torch.Tensor] = None
    b: Optional[torch.Tensor] = None
    strength: Optional[float] = None
    value: Optional[float] = None


def refuse_unsupported(primitive: str) -> None:
    """FR-048.1: the import-time allow-list check."""
    if primitive in OUT_OF_SCOPE:
        raise JLensPrimitiveUnsupportedError(
            f"Primitive '{primitive}' is out of scope for served profiles; miServer serves {list(SERVED)}.",
            details={"primitive": primitive, "served": list(SERVED), "out_of_scope": list(OUT_OF_SCOPE)},
        )
    if primitive not in SERVED:
        raise JLensPrimitiveUnsupportedError(
            f"Primitive '{primitive}' is not served; miServer serves {list(SERVED)}.",
            details={"primitive": primitive, "served": list(SERVED), "out_of_scope": list(OUT_OF_SCOPE)},
        )


def apply(spec: PrimitiveSpec, h: torch.Tensor) -> torch.Tensor:
    """``h`` is ``[..., d]``; returns a NEW tensor of ``h``'s dtype."""
    x = h.float()
    match spec.primitive:
        case "additive":
            out = x + float(spec.strength) * spec.u
        case "projective_ablation":
            out = x - (x @ spec.u)[..., None] * spec.u
        case "clamp":
            out = x + (float(spec.value) - x @ spec.u)[..., None] * spec.u
        case "coordinate_swap":
            out = x + pinv_swap_delta(x, spec.a, spec.b)
        case _:
            raise JLensPrimitiveUnsupportedError(
                f"Primitive '{spec.primitive}' has no served arithmetic.",
                details={"primitive": spec.primitive, "served": list(SERVED)},
            )
    return out.to(h.dtype)


#: The Gram determinant below which a swap pair is treated as one direction. A unit pair at cosine 0.99 (the import
#: refusal) has determinant 1 − 0.99² ≈ 0.0199, far above this.
MIN_SWAP_GRAM_DET = 1e-6


def pinv_swap_delta(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``V(σ(c) − c)`` with ``c = V⁺x``, per row of ``x`` (``[..., d]``, float32). Closed form of the 2×2 solve."""
    a, b = a.float(), b.float()
    aa, bb, ab = float(a @ a), float(b @ b), float(a @ b)
    det = aa * bb - ab * ab
    if det <= MIN_SWAP_GRAM_DET * aa * bb:
        raise JLensPrimitiveUnsupportedError(
            "The swap pair is (nearly) one direction; the pseudoinverse exchange is undefined.",
            details={"primitive": "coordinate_swap", "gram_det": det},
        )
    p, q = x @ a, x @ b
    c_a = (bb * p - ab * q) / det
    c_b = (aa * q - ab * p) / det
    d = c_b - c_a
    return d[..., None] * a - d[..., None] * b
