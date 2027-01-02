"""055 test helpers: real safetensors weights files for a layout, and v2 documents that declare them.

The file is written by `safetensors.torch.save` (the library's own writer), never by hand, so a header the store
accepts is one the library writes. Values are deterministic (`arange`), so a one-byte flip changes the digest.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save

from miserver.ml.probe_weights_layout import Layout, expected

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "schemas"
_IDENTITY = json.loads((SCHEMAS / "probe-identity-cases.json").read_text())


def weights_bytes(layout: Layout) -> bytes:
    tensors = {}
    for i, spec in enumerate(layout.tensors):
        tensors[spec.name] = (torch.arange(spec.numel, dtype=torch.float32) * 0.001 + i).reshape(spec.shape)
    return save(tensors)


def v2_document(*, hf_id: str | None = None) -> tuple[dict[str, Any], bytes]:
    """miWorkbench 069's published `mlp` case, its weights reference pointing at a real file. `(doc, file bytes)`."""
    doc = copy.deepcopy(next(c for c in _IDENTITY["cases"] if c["name"] == "mlp")["document"])
    if hf_id is not None:
        doc["model"]["hf_id"] = hf_id
    layout = expected(doc["architecture"], doc["model"]["d_model"])
    data = weights_bytes(layout)
    ref = doc["head"]["weights_file"]
    ref["bytes"] = len(data)
    ref["sha256"] = hashlib.sha256(data).hexdigest()
    ref["tensors"] = [t.as_dict() for t in layout.tensors]
    doc.pop("identity", None)  # the digests change with the reference
    return doc, data


def layout_of(doc: dict[str, Any]) -> Layout:
    return expected(doc.get("architecture"), doc["model"]["d_model"])
