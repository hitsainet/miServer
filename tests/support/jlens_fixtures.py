"""Builders for J-Lens fixture files (ENH-016 046, FTID §8.1). Every file is built at test time from a seed: no
binary fixture is committed, and a builder's arguments say what each variant breaks."""

from __future__ import annotations

import hashlib
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch


def lens_payload(d_model: int = 8, layers=(0, 1), seed: int = 0, dtype=torch.float16) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    J = {int(x): (torch.randn(d_model, d_model, generator=g) * 0.1).to(dtype) for x in layers}
    return {"J": J, "d_model": d_model, "source_layers": sorted(J), "n_prompts": 4}


def write_config(directory: Path, *, d_model: int = 8, n_layers: int = 2, n_vocab: int = 32, dtype: str = "fp16",
                 model: str = "tiny-llama", extra: Optional[dict[str, Any]] = None) -> None:
    lines = [f"model: {model}", f"d_model: {d_model}", f"n_layers: {n_layers}", f"n_vocab: {n_vocab}",
             f"dtype: {dtype}"]
    for key, value in (extra or {}).items():
        lines.append(f"{key}: {json.dumps(value)}")
    (directory / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_lens_dir(directory: Path, *, slug: str = "tiny", payload: Any = None, d_model: int = 8,
                   n_layers: int = 2, n_vocab: int = 32, layers=(0, 1), seed: int = 0,
                   config_extra: Optional[dict[str, Any]] = None) -> tuple[Path, str]:
    """A lens directory as miWorkbench publishes it. Returns (lens file, its SHA-256)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug}_jacobian_lens.pt"
    torch.save(payload if payload is not None else lens_payload(d_model, layers, seed), path)
    write_config(directory, d_model=d_model, n_layers=n_layers, n_vocab=n_vocab, extra=config_extra)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class Planted:
    """Unpickled WITHOUT weights_only, this opens (creates) `marker` for writing: the callable runs."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):  # noqa: D105
        return (open, (self.marker, "w"))


def write_planted(directory: Path, marker: Path, slug: str = "tiny") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug}_jacobian_lens.pt"
    payload = lens_payload()
    payload["planted"] = Planted(str(marker))
    torch.save(payload, path)
    write_config(directory)
    return path


def write_zip_bomb(directory: Path, declared_bytes: int, slug: str = "tiny") -> Path:
    """A zip whose member DECLARES `declared_bytes` (zeros compress to almost nothing)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug}_jacobian_lens.pt"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", b"\0" * declared_bytes)
    write_config(directory)
    return path


def write_legacy_pickle(directory: Path, slug: str = "tiny") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug}_jacobian_lens.pt"
    path.write_bytes(pickle.dumps({"J": {0: [[0.0]]}}))
    write_config(directory)
    return path


def handoff(*, shipped: str, local: str, gate_decision: Optional[str] = None, gate_digest: Optional[str] = None,
            override: Optional[dict[str, Any]] = None, identity: Optional[dict[str, Any]] = None,
            slug: str = "tiny") -> dict[str, Any]:
    """A `miworkbench.jlens-handoff/v1` with the staged fields (051 FTDD §4.1). The local and shipped digests of a
    real publication DIFFER; fixtures keep them different so nothing passes by their agreeing (M41)."""
    gate = None
    if gate_decision is not None:
        gate = {"applies": True, "slug": slug, "decision": gate_decision, "state": gate_decision,
                "lens_sha256": gate_digest if gate_digest is not None else local, "identity_check": "match"}
    return {
        "kind": "miworkbench.jlens-handoff/v1", "handoff_id": "ho_fixture",
        "lens": {"slug": slug, "lens_sha256": local,
                 "publication": {"repo": "org/lenses", "revision": "c" * 40, "path_in_repo": slug,
                                 "files": [f"{slug}_jacobian_lens.pt", "config.yaml"],
                                 "local_lens_sha256": local, "shipped_lens_sha256": shipped}},
        "weights_identity": identity, "identity_check": "match", "gate": gate,
        "lens_gate": gate_decision or "ungated", "override": override, "watchlists": [], "profiles": [],
    }
