"""056 (amendment 2026-12-28, the steer-parity sidecar): steerable `barrier_mlp` documents whose weights file and
`<stem>.steer-parity.safetensors` sidecar are REAL files built from miWorkbench 070's vendored cases.

The head is the `k2-gelu-layernorm` head of `docs/schemas/barrier-steer-cases.json` (two barriers, LayerNorm), whose
cases miWorkbench's `generate_barrier_cases.py` computed with its own `steer_step`. The sidecar holds two of those cases
per merge rule (the `-first-step` case, h_prev = h_t, and the moving one), `h_new` being miWorkbench's expected value
stored as float32: exactly what 070's `write_parity_sidecar` writes. Nothing here is computed by miServer's steer code,
so a sidecar that passes is miServer agreeing with miWorkbench's numbers, not with itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save as st_save

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "schemas"
STEER_CASES = {c["name"]: c for c in json.loads((SCHEMAS / "barrier-steer-cases.json").read_text())["cases"]}
HEAD_CASE = "k2-gelu-layernorm"
PARTS = ("h_prev", "h_t", "h_new")


def case_names(rule: str) -> list[str]:
    return [f"{HEAD_CASE}-{rule}-first-step", f"{HEAD_CASE}-{rule}"]


def head_tensors() -> dict[str, torch.Tensor]:
    case = STEER_CASES[case_names("lse")[0]]
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}


def sidecar_tensors(rule: str, *, nudge: float = 0.0, case: int = 0) -> dict[str, torch.Tensor]:
    """The rule's two cases as 070 writes them; `nudge` moves case `case`'s first h_new number."""
    out: dict[str, torch.Tensor] = {}
    for i, name in enumerate(case_names(rule)):
        c = STEER_CASES[name]
        out[f"case.{i}.h_prev"] = torch.tensor(c["h_prev"], dtype=torch.float32)
        out[f"case.{i}.h_t"] = torch.tensor(c["h_t"], dtype=torch.float32)
        h_new = torch.tensor(c["expected"]["h_new"], dtype=torch.float32)
        if nudge and i == case:
            h_new[0] += nudge
        out[f"case.{i}.h_new"] = h_new
    return out


def parity_ref(data: bytes, n_cases: int, d_model: int = 8, stem: str = "barrier-probe") -> dict[str, Any]:
    return {"format": "safetensors", "path": f"{stem}.steer-parity.safetensors",
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "tensors": [{"name": f"case.{i}.{p}", "dtype": "F32", "shape": [d_model]}
                        for i in range(n_cases) for p in PARTS]}


def steering_block(rule: str, ref: dict[str, Any]) -> dict[str, Any]:
    alpha = STEER_CASES[case_names(rule)[0]]["alpha"]
    return {
        "rule": "mi.barrier-steer/1", "rule_digest": "b" * 64, "merge_rule": rule, "alpha_recommended": alpha,
        "alpha_range": [0.05, max(alpha, 0.5)],
        "acceptance": {"id": "pba_0123456789ab", "completed_at": "2026-12-20T00:00:00Z", "grid": [alpha],
                       "limits": {"capability_drop_max": 0.02, "refusal_rise_max": 0.05},
                       "per_alpha": [{"alpha": alpha, "harm_rate": 0.01, "passed": True}],
                       "sets": {"unsafe": {"hf_id": "example-org/unsafe-prompts"},
                                "capability": {"hf_id": "example-org/capability-prompts"}}},
        "parity_file": ref,
    }


def steerable_document(rule: str = "lse", *, nudge: float = 0.0, name: str = "barrier-probe",
                       layer: int = 11) -> tuple[dict[str, Any], bytes, bytes]:
    """`(document, weights file bytes, sidecar bytes)`: a v2 steerable barrier (κ, δ from the case's params; α and the
    merge rule from the cases) whose test vectors are its own head's scores (scoring parity passes by construction)."""
    from tests.unit.probe_v2_fixtures import FakeSource, barrier_document

    source = FakeSource()
    doc = barrier_document(source, case_name=HEAD_CASE, name=name, layer=layer, tensors=head_tensors())
    weights = source.files[doc["head"]["weights_file"]["sha256"]]
    sidecar = st_save(sidecar_tensors(rule, nudge=nudge))
    doc["architecture"]["capabilities"] = {"streamable": True, "differentiable": True, "steerable": True}
    doc["steering"] = steering_block(rule, parity_ref(sidecar, 2, stem=name))
    doc.pop("identity", None)
    return doc, weights, sidecar
