"""Directions of a J-Lens intervention profile: recompute, shape, bytes and the check (ENH-016 048 FR-048.3,
FR-048.4; PD-048-3, PD-048-4; FTID §3.5; Reconciled 2026-12-09 (R1, R8-final)).

Invariants kept here:
- **Each basis from its own source.** ``unembedding_row_mean_unit`` is ``u/‖u‖`` with ``u`` the mean of the served
  model's output-embedding rows over the token's pieces; ``jacobian_pullback`` is ``J_Lᵀu/‖J_Lᵀu‖`` with ``J_L`` the
  host copy of the MOUNTED lens whose shipped SHA-256 the profile names (``jlens_mount.host_matrix``; never resolved by
  slug, M35). The ``match`` has two arms and a raising default (M33, M34).
- **The carried tolerance is the one applied** (M37): ``doc.direction_tolerance.min``, never a constant.
- **Shape before arithmetic** (M38, M39): a pull-back direction has one vector per layer; an unembedding-row direction
  one, or one per layer; every direction shares one ``positions`` value, which is the profile's.
- **Bytes are hashed as carried** (IC-048-2): SHA-256 over the base64-decoded float32 little-endian bytes, at import
  and again at activation on the bytes re-read from the stored file (M36).
- Nothing is placed on a card: the pull-back is one ``d×d`` matrix-vector product per (direction, layer) on the CPU.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import torch

from miserver.core.errors import (
    JLensDirectionBasisUnsupportedError,
    JLensDirectionMismatchError,
)
from miserver.services import jlens_mount

BASES: tuple[str, ...] = ("unembedding_row_mean_unit", "jacobian_pullback")


def refuse_unknown_basis(doc: Any) -> None:
    for d in doc.directions:
        if d.direction_basis not in BASES:
            raise JLensDirectionBasisUnsupportedError(
                f"Direction basis '{d.direction_basis}' is not served; miServer recomputes {list(BASES)}.",
                details={"token": d.token, "direction_basis": d.direction_basis, "served": list(BASES)},
            )


def mean_row(model: Any, token_ids: Iterable[int]) -> torch.Tensor:
    """Mean of the output-embedding rows over the pieces, float32, CPU. Rows are indexed on their own device."""
    emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weight = getattr(emb, "weight", None)
    if weight is None:
        name = getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
        raise JLensDirectionBasisUnsupportedError(
            "The served model has no output embedding to recompute a direction from.",
            details={"model": name, "reason": "no_output_embeddings"},
        )
    ids = torch.as_tensor(list(token_ids), dtype=torch.long, device=weight.device)
    with torch.no_grad():
        return weight.index_select(0, ids).float().mean(dim=0).cpu()


def recompute(basis: str, model: Any, token_ids: Iterable[int], lens_sha256: str, layer: int) -> torch.Tensor:
    u = mean_row(model, token_ids)
    match basis:
        case "unembedding_row_mean_unit":
            v = u
        case "jacobian_pullback":
            J = jlens_mount.host_matrix(lens_sha256, layer)
            v = J.float().cpu().T @ u
        case _:
            raise JLensDirectionBasisUnsupportedError(
                f"Direction basis '{basis}' is not served.", details={"direction_basis": basis, "served": list(BASES)}
            )
    return v / v.norm()


def decode(vector: Any) -> torch.Tensor:
    raw = base64.b64decode(vector.data_b64)
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())


def verify_bytes(doc: Any) -> None:
    """Every carried vector's bytes hash to its stated SHA-256 (IC-048-2)."""
    for d in doc.directions:
        for i, v in enumerate(d.vectors):
            raw = base64.b64decode(v.data_b64)
            if hashlib.sha256(raw).hexdigest() != v.sha256:
                layer = d.layers[i] if i < len(d.layers) and len(d.vectors) > 1 else None
                raise JLensDirectionMismatchError(
                    f"The carried vector for '{d.token}' does not hash to its stated SHA-256.",
                    details={"token": d.token, "layer": layer, "layers": list(d.layers), "vector_index": i,
                             "basis": d.direction_basis, "reason": "sha256"},
                )
            if len(raw) != 4 * int(v.shape[0]):
                raise JLensDirectionMismatchError(
                    f"The carried vector for '{d.token}' is {len(raw)} bytes, not {4 * int(v.shape[0])}.",
                    details={"token": d.token, "vector_index": i, "basis": d.direction_basis, "reason": "shape"},
                )


def shape_check(doc: Any) -> str:
    """Vector count fits the basis; one shared ``positions`` value, returned (R8-final)."""
    for d in doc.directions:
        n, k = len(d.vectors), len(d.layers)
        ok = (n == k) if d.direction_basis == "jacobian_pullback" else n in (1, k)
        if not ok:
            raise JLensDirectionBasisUnsupportedError(
                f"Direction '{d.token}' ({d.direction_basis}) carries {n} vectors for layers {list(d.layers)}.",
                details={"token": d.token, "reason": "vector_count", "vectors": n, "layers": list(d.layers),
                         "direction_basis": d.direction_basis},
            )
    values = {d.positions for d in doc.directions}
    if len(values) != 1:
        raise JLensDirectionBasisUnsupportedError(
            f"The profile's directions disagree on positions: {sorted(values)}.",
            details={"reason": "positions_disagree", "positions": sorted(values)},
        )
    return values.pop()


def carried_at(direction: Any, layer: int) -> torch.Tensor:
    """The carried vector for ``layer``: the one vector, or the one at the layer's index."""
    if len(direction.vectors) == 1:
        return decode(direction.vectors[0])
    return decode(direction.vectors[list(direction.layers).index(int(layer))])


@dataclass(frozen=True)
class DirectionResult:
    token: str
    layer: int
    basis: str
    cosine: float
    ok: bool


def check(doc: Any, model: Any, *, lens_sha256: Optional[str] = None) -> list[DirectionResult]:
    """Recompute every (direction, layer) and compare with the carried vector at the carried tolerance. Raises
    ``JLensDirectionMismatchError`` on the first miss; returns the per-(token, layer) results when all pass.

    ``lens_sha256`` defaults to the profile's ``lens.shipped_lens_sha256`` (the SHA-256 the pull-back reads by)."""
    shape_check(doc)
    verify_bytes(doc)
    tol = doc.direction_tolerance
    threshold = float(tol.min)
    sha = lens_sha256 or doc.lens.shipped_lens_sha256
    out: list[DirectionResult] = []
    for d in doc.directions:
        for layer in d.layers:
            got = recompute(d.direction_basis, model, d.token_ids, sha, int(layer))
            carried = carried_at(d, int(layer)).float()
            carried = carried / carried.norm()
            cos = float(torch.dot(got.float(), carried))
            ok = cos >= threshold
            if not ok:
                raise JLensDirectionMismatchError(
                    f"Direction '{d.token}' at layer {layer} ({d.direction_basis}) has cosine {cos:.6f} with "
                    f"miServer's recomputation, below the profile's {threshold}.",
                    details={"token": d.token, "layer": int(layer), "basis": d.direction_basis, "cosine": cos,
                             "min": threshold},
                )
            out.append(DirectionResult(d.token, int(layer), d.direction_basis, cos, ok))
    return out
