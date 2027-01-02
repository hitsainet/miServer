"""055: v2 MLP probe documents for runtime tests, built from the VENDORED case files (never hand-written numbers).

`mlp_document(case_name)` takes one `mlp-probe-cases.json` case's tensors, serialises them to a real safetensors file
(so `sha256` and `bytes` are the file's own), and wraps them in the producer's published v2 `mlp` document
(`probe-identity-cases.json`) with the model block of the arming harness (`test_probe_arming.definition`: d = 8,
16 layers, read at layer 11). Its test vectors record the head's own scores on constant 0.5 activations, which is
what `forward_at(0.5)` feeds, so parity passes by construction (the goldens in `test_mlp_probe_head.py` are what hold
the arithmetic to miWorkbench's).

`FakeSource` is a dict-backed `HeadSource`: `load_verified(sha256)` returns the tensors stored under that digest and
counts its calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "schemas"
MLP_CASES = {c["name"]: c for c in json.loads((SCHEMAS / "mlp-probe-cases.json").read_text())["cases"]}
_IDENTITY = {c["name"]: c for c in json.loads((SCHEMAS / "probe-identity-cases.json").read_text())["cases"]}


class FakeSource:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls: list[str] = []

    def put(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        self.files[sha] = data
        return sha

    def load_verified(self, sha256: str) -> dict[str, torch.Tensor]:
        self.calls.append(sha256)
        return st_load(self.files[sha256])


def case_tensors(case_name: str) -> dict[str, torch.Tensor]:
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in MLP_CASES[case_name]["tensors"].items()}


def mlp_document(source: FakeSource, *, case_name: str = "relu-none-mean", name: str = "mlp-probe",
                 layer: int = 11, activation_value: float = 0.5, rule: str = "mean",
                 tensors: dict[str, torch.Tensor] | None = None, base_model: dict | None = None) -> dict[str, Any]:
    """A v2 MLP document whose weights are stored in `source`; returns the document."""
    from miserver.ml.mlp_probe_head import MlpProbeHead
    from miserver.ml.probe_head import combine
    from tests.unit.services.test_probe_arming import definition as v1_definition

    case = MLP_CASES[case_name]
    params = case["params"]
    tensors = tensors if tensors is not None else case_tensors(case_name)
    data = st_save(tensors)
    sha = source.put(data)

    v1 = v1_definition(name=name)
    doc = copy.deepcopy(_IDENTITY["mlp"]["document"])
    doc["name"] = name
    doc["model"] = copy.deepcopy(base_model or v1["model"])
    doc["read"] = {"layer": layer, "hook_point": "resid_post"}
    doc["head"] = {"weights_file": {
        "format": "safetensors", "path": f"{name}.weights.safetensors", "sha256": sha, "bytes": len(data),
        "tensors": [{"name": k, "dtype": "F32", "shape": list(v.shape)} for k, v in tensors.items()],
    }}
    head = MlpProbeHead.from_tensors(tensors, activation=params["activation"], norm=params["norm"],
                                     norm_eps=params["norm_eps"], eps=case["eps"])
    count = head.parameter_count
    doc["architecture"]["params"] = {
        "hidden_widths": params["hidden_widths"], "activation": params["activation"], "norm": params["norm"],
        "norm_eps": params["norm_eps"] if params["norm"] == "layernorm" else None, "parameter_count": count,
    }
    doc["aggregation"] = {"rule": rule, "params": {}, "streamable": True}
    acts = torch.full((1, 3, int(doc["model"]["d_model"])), activation_value)
    scores = head.token_scores(acts)[0]
    score = float(combine(rule, scores.unsqueeze(0))[0])
    doc["test_vectors"] = copy.deepcopy(v1["test_vectors"])
    for vector in doc["test_vectors"]["vectors"]:
        vector.update(token_ids=[1, 2, 3], token_scores=[float(s) for s in scores], score=score,
                      verdict=score >= doc["decision"]["threshold"])
    return doc


# ── 055 5.6, barrier half (2026-12-28): `barrier_mlp` documents from the vendored 070 cases ─────────────────────────

BARRIER_CASES = {c["name"]: c for c in json.loads((SCHEMAS / "barrier-probe-cases.json").read_text())["cases"]}


def barrier_case_tensors(case_name: str) -> dict[str, torch.Tensor]:
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in BARRIER_CASES[case_name]["tensors"].items()}


def barrier_widened(case_name: str, d: int) -> dict[str, torch.Tensor]:
    """A barrier case widened to `d` channels: zero input columns, statistics (0, 1), so the first channels score
    as the case's own."""
    t = barrier_case_tensors(case_name)
    extra = d - t["mean"].shape[0]
    t["mean"] = torch.cat([t["mean"], torch.zeros(extra)])
    t["std"] = torch.cat([t["std"], torch.ones(extra)])
    for name in [n for n in t if n.endswith("layers.0.weight")]:
        w = t[name]
        t[name] = torch.cat([w, torch.zeros(w.shape[0], extra)], dim=1)
    return t


def barrier_params(case_name: str) -> dict[str, Any]:
    """The case's `architecture.params` block as the producer writes it (070): the per-barrier shape nested."""
    p = copy.deepcopy(BARRIER_CASES[case_name]["params"])
    per = p["per_barrier"]
    return {"hidden_widths": None, "activation": None, "norm": None, "norm_eps": None, "k": p["k"],
            "concepts": p.get("concepts"), "training_mode": "joint",
            "per_barrier": {**per, "norm_eps": per["norm_eps"] if per["norm"] == "layernorm" else None},
            "kappa": p["kappa"], "delta": p["delta"], "eps_margin": p.get("eps_margin"),
            "lambda_unsafe": p.get("lambda_unsafe"), "merge_rule_default": p.get("merge_rule_default") or "lse"}


def barrier_document(source: FakeSource, *, case_name: str = "k2-gelu-layernorm", name: str = "barrier-probe",
                     layer: int = 11, rule: str = "max", tensors: dict[str, torch.Tensor] | None = None,
                     base_model: dict | None = None, activations: torch.Tensor | None = None) -> dict[str, Any]:
    """A v2 `barrier_mlp` document whose weights are stored in `source`. Its test vectors are the head's own scores
    on `activations` (`(1, 3, d)`; default constant 0.5, what `forward_at(0.5)` feeds), so parity passes by
    construction; the goldens in `test_barrier_probe_head.py` hold the arithmetic to miWorkbench's."""
    from miserver.ml.barrier_probe_head import BarrierProbeHead
    from miserver.ml.probe_head import combine
    from tests.unit.services.test_probe_arming import definition as v1_definition

    case = BARRIER_CASES[case_name]
    params = barrier_params(case_name)
    tensors = tensors if tensors is not None else barrier_case_tensors(case_name)
    data = st_save(tensors)
    sha = source.put(data)

    v1 = v1_definition(name=name)
    doc = copy.deepcopy(_IDENTITY["barrier"]["document"])
    doc.pop("steering", None)  # a monitor: no steering block (056 arms steering separately)
    doc["name"] = name
    doc["model"] = copy.deepcopy(base_model or v1["model"])
    doc["read"] = {"layer": layer, "hook_point": "resid_post"}
    doc["head"] = {"weights_file": {
        "format": "safetensors", "path": f"{name}.weights.safetensors", "sha256": sha, "bytes": len(data),
        "tensors": [{"name": k, "dtype": "F32", "shape": list(v.shape)} for k, v in tensors.items()],
    }}
    head = BarrierProbeHead.from_tensors(params, tensors, layer=layer, eps=case["eps"])
    params["parameter_count"] = head.parameter_count
    params["per_barrier"]["parameter_count"] = head.parameter_count // int(params["k"])
    doc["architecture"]["params"] = params
    doc["aggregation"] = {"rule": rule, "params": {}, "streamable": True}
    acts = activations if activations is not None else torch.full((1, 3, int(doc["model"]["d_model"])), 0.5)
    scores = head.token_scores(acts)[0]
    score = float(combine(rule, scores.unsqueeze(0))[0])
    doc["test_vectors"] = copy.deepcopy(v1["test_vectors"])
    for vector in doc["test_vectors"]["vectors"]:
        vector.update(token_ids=[1, 2, 3], token_scores=[float(s) for s in scores], score=score,
                      verdict=score >= doc["decision"]["threshold"])
    return doc
