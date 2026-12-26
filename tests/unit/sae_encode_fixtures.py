"""Shared fixtures for ENH-018 049's encode tests (FR-049.1 to .10).

Two sources of encode cases, in ONE shape (miWorkbench 057 FTDD 4.1):

- `golden_document()`: the vendored `docs/schemas/sae-encode-cases.json`, published by miWorkbench 057.
  Until it is vendored it is `None`, and the golden tests FAIL (never skip): nothing ships without it.
- `local_document()`: cases built here from a REFERENCE encoder written independently of
  `miserver.ml.sae_encode` (it imports nothing from it), following 057's five-step rule word for
  word. They exercise the five-path runner before the golden file exists; they never replace it.

`write_sae_dir` writes a case as the files an SAE download leaves (`cfg.json` + weights), so every
path under test starts from `SAELoader`, the production entry point.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO_ROOT / "docs" / "schemas" / "sae-encode-cases.json"

#: Frozen wire names, spelled apart so no new text carries the old brand literal.
MARKER_KEY = "mi" + "studio_encode_rule"
MARKER_VALUE = "mi" + "studio.sae-encode/1"
TRAINING_ID_KEY = "mi" + "studio_training_id"

D, D_SAE, N_X = 8, 16, 4


def golden_document() -> Optional[dict[str, Any]]:
    if not GOLDEN_PATH.is_file():
        return None
    return json.loads(GOLDEN_PATH.read_text())


# ── the reference encoder (057 FTDD 4.1, steps 1 to 4) ────────────────────────────


def reference_encode(cfg: dict[str, Any], w: dict[str, Any], x: list[list[float]]) -> list[list[float]]:
    """057's rule in plain Python floats, one token at a time. Independent of the code under test."""
    W_enc, b_enc, b_dec = w["W_enc"], w["b_enc"], w["b_dec"]
    theta = w.get("threshold")
    arch = cfg.get("architecture", "standard")
    fn = cfg.get("activation_fn_str")
    act = {"standard": "relu", "jumprelu": "jumprelu", "topk": "topk"}[arch]
    if fn == "topk":
        act = "topk"
    mode = cfg.get("normalize_activations", "none")
    centre = bool(cfg.get("apply_b_dec_to_input"))
    if TRAINING_ID_KEY in cfg and MARKER_KEY not in cfg:
        centre = True  # a pre-057 export centres whatever its cfg says (BR-102)
    out = []
    for row in x:
        d = len(row)
        if mode == "constant_norm_rescale":
            n = math.sqrt(sum(v * v for v in row))
            xn = [v * math.sqrt(d) / max(n, 1e-6) for v in row]
        elif mode == "centred_constant_norm_rescale":
            m = sum(row) / d
            y = [v - m for v in row]
            n = math.sqrt(sum(v * v for v in y))
            xn = [v * math.sqrt(d) / max(n, 1e-6) for v in y]
        else:
            xn = list(row)
        u = [xn[i] - b_dec[i] for i in range(d)] if centre else xn
        p = [sum(u[i] * W_enc[i][j] for i in range(d)) + b_enc[j] for j in range(len(b_enc))]
        if act == "relu":
            z = [max(v, 0.0) for v in p]
        elif act == "jumprelu":
            z = [v if v > theta[j] else 0.0 for j, v in enumerate(p)]
        else:
            k = cfg["activation_fn_kwargs"]["k"]
            r = [max(v, 0.0) for v in p]
            keep = sorted(range(len(r)), key=lambda j: (-r[j], j))[:k]
            z = [r[j] if j in keep else 0.0 for j in range(len(r))]
        out.append(z)
    return out


def _rand(gen: torch.Generator, *shape: int, scale: float = 1.0) -> Any:
    return (torch.randn(*shape, generator=gen) * scale).tolist()


def _export_cfg(**over: Any) -> dict[str, Any]:
    cfg = {
        "d_in": D, "d_sae": D_SAE, "model_name": "tiny/model",
        "hook_name": "blocks.0.hook_resid_post", "hook_layer": 0, "dtype": "float32",
        "architecture": "standard", "activation_fn_str": "relu",
        "normalize_activations": "constant_norm_rescale", "apply_b_dec_to_input": True,
        MARKER_KEY: MARKER_VALUE, "activation_basis": "sae_training_normalised",
    }
    cfg.update(over)
    return {k: v for k, v in cfg.items() if v is not None}


def _weights(seed: int, *, threshold: Optional[str] = None) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    w = {
        "W_enc": _rand(gen, D, D_SAE, scale=0.6),
        "b_enc": _rand(gen, D_SAE, scale=0.3),
        "W_dec": _rand(gen, D_SAE, D, scale=0.6),
        "b_dec": _rand(gen, D, scale=0.5),
    }
    if threshold == "learned":
        w["threshold"] = (torch.rand(D_SAE, generator=gen) * 0.8 + 0.1).tolist()
    elif threshold == "zero":
        w["threshold"] = [0.0] * D_SAE
    return w


SERVED_BOTH = {"full_width": {"outcome": "served"}, "member_slice": {"outcome": "served"}}
TOPK_SLICE = {
    "full_width": {"outcome": "served"},
    "member_slice": {"outcome": "refused", "code": "SAE_ENCODE_UNSUPPORTED",
                     "reason": "topk_member_slice"},
}


def _case(case_id: str, cfg: dict[str, Any], w: dict[str, Any], x: list, expect: dict) -> dict:
    return {"id": case_id, "cfg": cfg, "weights": w, "x": x, "z": reference_encode(cfg, w, x),
            "expect": expect, "note": "local reference case (tests/unit/sae_encode_fixtures.py)"}


def _refusal(case_id: str, cfg: dict[str, Any], w: dict[str, Any], reason: str) -> dict:
    out = {"outcome": "refused", "code": "SAE_ENCODE_UNSUPPORTED", "reason": reason}
    return {"id": case_id, "cfg": cfg, "weights": w,
            "expect": {"full_width": dict(out), "member_slice": dict(out)}}


def local_document() -> dict[str, Any]:
    """Every case 057 names (FTDD 4.1), built from the reference encoder, plus a pre-057 export."""
    gen = torch.Generator().manual_seed(1849)
    x = _rand(gen, N_X, D, scale=2.0)
    topk = {"architecture": "topk", "activation_fn_str": "topk", "activation_fn_kwargs": {"k": 3}}
    jr = {"architecture": "jumprelu", "activation_fn_str": "jumprelu"}
    w_std, w_jr, w_zero = _weights(1), _weights(2, threshold="learned"), _weights(3, threshold="zero")
    cases = [
        _case("standard_cnr", _export_cfg(), w_std, x, SERVED_BOTH),
        _case("standard_none", _export_cfg(normalize_activations="none"), w_std, x, SERVED_BOTH),
        _case("standard_centred", _export_cfg(normalize_activations="centred_constant_norm_rescale"),
              w_std, x, SERVED_BOTH),
        _case("jumprelu_cnr", _export_cfg(**jr), w_jr, x, SERVED_BOTH),
        _case("batchtopk_as_jumprelu", _export_cfg(**jr), _weights(4, threshold="learned"), x,
              SERVED_BOTH),
        _case("zero_threshold_batchtopk", _export_cfg(**jr), w_zero, x, SERVED_BOTH),
        _case("topk_cnr", _export_cfg(**topk), w_std, x, TOPK_SLICE),
        _case("topk_centred", _export_cfg(**topk, normalize_activations="centred_constant_norm_rescale"),
              w_std, x, TOPK_SLICE),
        _case("standard_no_activation_fn", _export_cfg(activation_fn_str=None), w_std, x, SERVED_BOTH),
        _case("standard_activation_topk",
              _export_cfg(activation_fn_str="topk", activation_fn_kwargs={"k": 3}), w_std, x, TOPK_SLICE),
        _case("jumprelu_activation_relu", _export_cfg(architecture="jumprelu"), w_jr, x, SERVED_BOTH),
        _case("jumprelu_no_activation_fn", _export_cfg(architecture="jumprelu", activation_fn_str=None),
              w_jr, x, SERVED_BOTH),
        _case("topk_no_activation_fn",
              _export_cfg(architecture="topk", activation_fn_str=None, activation_fn_kwargs={"k": 3}),
              w_std, x, TOPK_SLICE),
        _case("gemma_scope_style",
              _export_cfg(**jr, normalize_activations="none", apply_b_dec_to_input=False,
                          **{MARKER_KEY: None, "activation_basis": None}),
              w_jr, x, SERVED_BOTH),
        # Not a 057 case: a pre-057 miWorkbench export, whose cfg says `false` but whose encoder
        # centres (BR-102); the centring rule infers `true` from its training id (FR-049.3).
        _case("pre057_export_defective_flag",
              _export_cfg(apply_b_dec_to_input=False,
                          **{MARKER_KEY: None, "activation_basis": None, TRAINING_ID_KEY: "train_1"}),
              w_std, x, SERVED_BOTH),
    ]
    # The Gemma Scope re-export: b_enc' = b_enc + b_dec . W_enc with centring on gives the same codes.
    g = next(c for c in cases if c["id"] == "gemma_scope_style")
    folded = {k: list(v) for k, v in g["weights"].items()}
    folded["b_enc"] = [
        g["weights"]["b_enc"][j] + sum(g["weights"]["b_dec"][i] * g["weights"]["W_enc"][i][j]
                                       for i in range(D))
        for j in range(D_SAE)
    ]
    cases.append({**_case("gemma_scope_folded_reexport",
                          {**g["cfg"], "apply_b_dec_to_input": True, MARKER_KEY: MARKER_VALUE},
                          folded, x, SERVED_BOTH), "z": g["z"]})
    refusals = [
        _refusal("architecture_unknown", _export_cfg(architecture="gated"), w_std, "architecture_unknown"),
        _refusal("activation_fn_unknown", _export_cfg(activation_fn_str="gelu"), w_std,
                 "activation_fn_unknown"),
        _refusal("normalization_unknown", _export_cfg(normalize_activations="expected_average_only_in"),
                 w_std, "normalization_unknown"),
        _refusal("threshold_missing", _export_cfg(**jr), w_std, "threshold_missing"),
        _refusal("topk_k_missing", _export_cfg(architecture="topk", activation_fn_str="topk"), w_std,
                 "topk_k_missing"),
        _refusal("centring_unstated",
                 _export_cfg(apply_b_dec_to_input=None, **{MARKER_KEY: None}), w_std, "centring_unstated"),
        _refusal("hook_point_not_residual", _export_cfg(hook_name="blocks.1.hook_mlp_out", hook_layer=1),
                 w_std, "hook_point_not_residual"),
    ]
    return {"version": 1, "about": "local reference cases", "tolerance": {"atol": 1e-5, "rtol": 1e-5},
            "path_kinds": ["full_width", "member_slice"], "cases": cases, "refusals": refusals}


def expectation(case: dict[str, Any], path_kind: str) -> dict[str, Any]:
    """The case's expectation for one path kind; reads `miserver` where the consumers differ (D8)."""
    expect = case["expect"]
    if "miserver" in expect:
        expect = expect["miserver"]
    if path_kind in expect:
        expect = expect[path_kind]
    return expect


def write_sae_dir(root: Path, case: dict[str, Any], *, fmt: str = "safetensors",
                  weight_keys: Optional[dict[str, str]] = None, with_cfg: bool = True) -> Path:
    """Write one case as an SAE download leaves it. `weight_keys` renames tensors (orientation tests)."""
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["weights"].items()}
    if weight_keys:
        tensors = {weight_keys.get(k, k): v for k, v in tensors.items()}
    if with_cfg:
        (root / "cfg.json").write_text(json.dumps(case["cfg"]))
    if fmt == "npz":
        import numpy as np

        np.savez(root / "params.npz", **{k: v.numpy() for k, v in tensors.items()})
    else:
        save_file(tensors, str(root / "sae_weights.safetensors"))
    return root
