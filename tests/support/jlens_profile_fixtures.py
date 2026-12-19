"""Builders for J-Lens intervention profile tests (ENH-016 048 P2).

`vector(v)` encodes a float32 vector in the handoff encoding (IC-048-2); `profile(...)` builds a
`miworkbench.jlens-intervention-profile/v1` document in 051's final spellings (R8-final), from vectors the caller
computes (from a model's own unembedding, or a case file); `mount_host(...)` puts a mounted lens with a given host copy
into 046's registry for the pull-back tests; `stub_model(W)` is a model whose output embedding is `W`.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch

from miserver.services import jlens_mount

CASES = Path(__file__).resolve().parents[1] / "fixtures" / "jlens" / "jlens-profile-cases.staged.json"


def cases() -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in json.loads(CASES.read_text())["direction_cases"]}


def vector(v: Any) -> dict[str, Any]:
    raw = np.asarray(v, dtype="<f4").tobytes()
    return {"dtype": "float32", "byteorder": "little", "shape": [len(raw) // 4],
            "data_b64": base64.b64encode(raw).decode("ascii"), "sha256": hashlib.sha256(raw).hexdigest()}


def unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / v.norm()


def mean_row_unit(W: torch.Tensor, ids: list[int]) -> torch.Tensor:
    return unit(W[ids].float().mean(0))


def direction(token: str, ids: list[int], layers: list[int], vectors: list[Any], *, role: str = "direction",
              basis: str = "unembedding_row_mean_unit", positions: str = "all") -> dict[str, Any]:
    return {"role": role, "token": token, "token_ids": list(ids), "direction_basis": basis, "positions": positions,
            "layers": list(layers), "vectors": [vector(v) for v in vectors]}


def profile(*, shipped: str, local: str, directions: list[dict[str, Any]], layers: list[int],
            primitive: str = "additive", strength: Optional[float] = 4.0, clamp: Optional[dict] = None,
            tol_min: float = 0.9999, rung: int = 2, separated: Optional[bool] = True,
            ack: Optional[dict] = None, profile_id: str = "pr_test", slug: str = "tiny") -> dict[str, Any]:
    return {
        "kind": "miworkbench.jlens-intervention-profile/v1", "profile_id": profile_id,
        "lens": {"slug": slug, "lens_sha256": local, "shipped_lens_sha256": shipped},
        "primitive": primitive, "layers": list(layers), "strength": strength, "clamp": clamp,
        "direction_tolerance": {"metric": "cosine", "min": tol_min, "dtype": "float32"},
        "directions": directions,
        "evidence": {"record_key": "rk_test", "evidence_rung": rung, "separated_from_control": separated,
                     "measured_positions": "last-per-prompt"},
        "acknowledged_unvalidated": ack,
        "gate": {"applies": True, "decision": "go", "state": "go", "lens_sha256": local},
    }


def variant(doc: dict[str, Any], **changes: Any) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out.update(changes)
    return out


def stub_model(W: torch.Tensor, n_layers: int = 8) -> Any:
    emb = torch.nn.Linear(W.shape[1], W.shape[0], bias=False)
    with torch.no_grad():
        emb.weight.copy_(W)
    return SimpleNamespace(get_output_embeddings=lambda: emb,
                           config=SimpleNamespace(_name_or_path="stub", num_hidden_layers=n_layers))


def mount_host(lens_id: str, sha256: str, host: dict[int, torch.Tensor], *, slug: str = "tiny", size: int = 0,
               mtime_ns: int = 0) -> jlens_mount.MountedLens:
    lens = jlens_mount.MountedLens(lens_id=lens_id, sha256=sha256, slug=slug, size=size, mtime_ns=mtime_ns,
                                   fitted=sorted(host), host=dict(host), fact={})
    jlens_mount.add_mounted(lens)
    return lens
