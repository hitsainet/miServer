"""The five J-Lens validation classes miServer runs (ENH-016 046 FR-046.6, FR-046.21; FTDD §6.7, FTID §3.3).

STRUCTURAL, NAMING and ENVELOPE run at import on the staged bytes; SEMANTIC and ROUND_TRIP run at mount on the
resident model. A lens mounts only when all five read ``pass`` (``passed_for_mount``): ``not_run`` is never a pass
(M6), and a file change voids every verdict to ``no_verdict`` (FR-046.7). CROSS_IMPLEMENTATION is miWorkbench's and
is recorded there.

The rules mirror miWorkbench's (`backend/src/services/jlens_validation.py`): the file name pattern, the square
Jacobian of side ``d_model``, finite values, the envelope derived from the model's own dimensions (never a constant)
with the same tolerance (IC-046-5) and container allowance, and SEMANTIC's scan with a matched control.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

#: Tolerance on the envelope (IC-046-5): equal to miWorkbench's `envelope_bound_bytes` default. Pinned by a test.
ENVELOPE_TOLERANCE = 1.5
#: Container overhead forgiven, capped at this and at half the required size (miWorkbench's `container_allowance`).
CONTAINER_OVERHEAD_BYTES = 64 * 1024
#: `<slug>_jacobian_lens.pt`, the name miWorkbench publishes.
LENS_FILENAME = re.compile(r"^([a-z0-9][a-z0-9._-]*)_jacobian_lens\.pt$")
SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,199}$")
#: Bytes per element by the dtype `config.yaml` names; unknown → 4 (the larger bound).
ELEMENT_BYTES = {"fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2, "fp32": 4, "float32": 4}

CLASSES: tuple[str, ...] = ("STRUCTURAL", "NAMING", "ENVELOPE", "ACCEPTANCE", "SEMANTIC", "ROUND_TRIP")
IMPORT_CLASSES: tuple[str, ...] = ("STRUCTURAL", "NAMING", "ENVELOPE")
MOUNT_CLASSES: tuple[str, ...] = ("ACCEPTANCE", "SEMANTIC", "ROUND_TRIP")
#: ENH-016 Phase 3 (readout cases v2): SEMANTIC, the single spider-style case, is recorded and never decides a mount.
#: ACCEPTANCE (pass@k of the lens strictly above the logit lens's, computed here at mount) decides instead.
INFORMATIONAL_CLASSES: tuple[str, ...] = ("SEMANTIC",)
DECIDING_CLASSES: tuple[str, ...] = tuple(c for c in CLASSES if c not in INFORMATIONAL_CLASSES)
Status = Literal["pass", "fail", "not_run", "no_verdict"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Check:
    name: str
    status: Status
    detail: dict[str, Any] = field(default_factory=dict)
    at: str = field(default_factory=_now)
    model: Optional[str] = None
    case: Optional[str] = None

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status, "detail": self.detail, "at": self.at, "model": self.model,
                "case": self.case}


def empty_report() -> dict[str, dict[str, Any]]:
    """Every class `not_run`."""
    return {name: Check(name, "not_run").to_json() for name in CLASSES}


def passed_for_mount(report: Optional[dict[str, Any]]) -> bool:
    """True only when every DECIDING class reads `pass` (FR-046.21; `not_run` and `no_verdict` are not passes).
    SEMANTIC is informational since readout cases v2 and is not read here."""
    report = report or {}
    return all((report.get(name) or {}).get("status") == "pass" for name in DECIDING_CLASSES)


def element_bytes(dtype: Any) -> int:
    return ELEMENT_BYTES.get(str(dtype or "").strip().lower(), 4)


def container_allowance(required_bytes: int) -> int:
    return max(4096, min(CONTAINER_OVERHEAD_BYTES, required_bytes // 2))


def envelope_bound(d_model: int, n_layers: int, element_bytes: int, tolerance: float = ENVELOPE_TOLERANCE) -> int:
    """The most bytes a lens of `n_layers` matrices of side `d_model` may take: derived from the model's own
    dimensions, never a constant (miWorkbench's `envelope_bound_bytes` plus its container allowance)."""
    required = int(d_model) * int(d_model) * int(element_bytes) * int(n_layers)
    return int(required * tolerance) + container_allowance(required)


def check_naming(directory: Path) -> tuple[Check, Optional[str], Optional[Path]]:
    """Exactly one `<slug>_jacobian_lens.pt` and a `config.yaml`. Returns (check, slug, lens file)."""
    if not directory.is_dir():
        return Check("NAMING", "fail", {"reason": "not_a_directory"}), None, None
    lens_files = sorted(p.name for p in directory.glob("*.pt"))
    conformant = [n for n in lens_files if LENS_FILENAME.match(n)]
    if len(conformant) != 1:
        return (Check("NAMING", "fail", {"reason": "lens_file_count", "found": lens_files}), None, None)
    if len(lens_files) > 1:
        return Check("NAMING", "fail", {"reason": "extra_pt_files", "found": lens_files}), None, None
    slug = LENS_FILENAME.match(conformant[0]).group(1)  # type: ignore[union-attr]
    if not SLUG.match(slug):
        return Check("NAMING", "fail", {"reason": "slug_pattern", "slug": slug}), None, None
    if not (directory / "config.yaml").is_file():
        return Check("NAMING", "fail", {"reason": "config_yaml_missing"}), None, None
    return Check("NAMING", "pass", {"file": conformant[0]}), slug, directory / conformant[0]


def layer_matrices(payload: Any) -> tuple[Optional[dict[int, Any]], Optional[str]]:
    """The `{layer: matrix}` map of a lens payload, or (None, why).

    Accepts the wrapped layout miWorkbench writes (`{"J": {layer: T}, "d_model", "source_layers", "n_prompts"}`) and
    the loose `{layer: T}`; a file carrying both is refused (ambiguous), as miWorkbench's artifact reader refuses it.
    """
    if not isinstance(payload, dict):
        return None, f"payload is {type(payload).__name__}, expected a mapping"
    loose = {k for k in payload if not isinstance(k, str) or k.isdigit()}
    if "J" in payload:
        if loose:
            return None, "both a J block and loose layer keys"
        inner = payload["J"]
        if not isinstance(inner, dict) or not inner:
            return None, "J is not a non-empty mapping of layer matrices"
        declared = payload.get("source_layers")
        try:
            layers = {int(k): v for k, v in inner.items()}
        except (TypeError, ValueError):
            return None, "J has a key that is not a layer index"
        if declared is not None and sorted(int(x) for x in declared) != sorted(layers):
            return None, "source_layers differs from the J keys"
        return layers, None
    try:
        layers = {int(k): v for k, v in payload.items()}
    except (TypeError, ValueError):
        return None, "a key is not a layer index"
    return (layers, None) if layers else (None, "no layer matrices")


def check_structural(payload: Any, d_model: int, n_layers: Optional[int]) -> tuple[Check, dict[int, Any]]:
    """Every matrix square of side `d_model`, every layer a valid 0-based block index, values finite."""
    layers, why = layer_matrices(payload)
    if layers is None:
        return Check("STRUCTURAL", "fail", {"reason": why}), {}
    declared = payload.get("d_model") if isinstance(payload, dict) else None
    if declared is not None and int(declared) != int(d_model):
        return Check("STRUCTURAL", "fail", {"reason": "d_model_differs", "file": declared, "model": d_model}), {}
    for layer, matrix in sorted(layers.items()):
        if layer < 0 or (n_layers is not None and layer >= int(n_layers)):
            return Check("STRUCTURAL", "fail", {"reason": "layer_out_of_range", "layer": layer}), {}
        shape = tuple(getattr(matrix, "shape", ()))
        if len(shape) != 2 or shape[0] != shape[1] or shape[0] != int(d_model):
            return Check("STRUCTURAL", "fail", {"reason": "shape", "layer": layer, "shape": list(shape),
                                                "d_model": d_model}), {}
        finite = getattr(matrix, "isfinite", None)
        if finite is None or not bool(finite().all()):
            return Check("STRUCTURAL", "fail", {"reason": "non_finite", "layer": layer}), {}
    return Check("STRUCTURAL", "pass", {"layers": sorted(layers), "d_model": d_model}), layers


def check_envelope(size_bytes: int, d_model: int, n_fitted: int, elem: int) -> Check:
    bound = envelope_bound(d_model, n_fitted, elem)
    detail = {"size_bytes": size_bytes, "bound_bytes": bound, "tolerance": ENVELOPE_TOLERANCE}
    return Check("ENVELOPE", "pass" if size_bytes <= bound else "fail", detail)


# --- mount-time classes ---------------------------------------------------------------------------------------


def semantic_case_for(cases: Optional[dict[str, Any]], model_repo_id: Optional[str]) -> Optional[dict[str, Any]]:
    """The SEMANTIC case for the resident model: `semantic.per_model` for its repository id, else
    `semantic.default`, else None (→ `not_run`); never the first case found (R9; R8-final; M43, M45).

    `per_model` is the producer's LIST of `{model_repo, prompt, expected_intermediate, control_prompt, source}`
    (miWorkbench 051-A, settled 2026-12-09), `model_repo` unique and matched exactly. Any other shape (a mapping by
    repo id) holds no per-model case, so the default runs.
    """
    semantic = (cases or {}).get("semantic")
    if not isinstance(semantic, dict):
        return None
    per_model = semantic.get("per_model")
    if model_repo_id is not None and isinstance(per_model, list):
        for case in per_model:
            if isinstance(case, dict) and case.get("model_repo") == model_repo_id:
                return {**case, "case": f"per_model:{model_repo_id}"}
    default = semantic.get("default")
    if isinstance(default, dict):
        return {**default, "case": "default"}
    return None


def check_semantic(
    readout: Callable[[str, Sequence[int], int], dict[int, list[str]]],
    case: Optional[dict[str, Any]],
    layers: Sequence[int],
    *,
    model: Optional[str] = None,
    top_n: int = 8,
) -> Check:
    """A known UNSPOKEN intermediate is in the prompt's top-n at some fitted layer and in the matched control's at
    none (miWorkbench's `check_semantic`). No case → `not_run`, which refuses the mount (M6)."""
    if case is None:
        return Check("SEMANTIC", "not_run", {"reason": "no_semantic_case"}, model=model)
    prompt, wanted, control = case.get("prompt"), case.get("expected_intermediate"), case.get("control_prompt")
    label = case.get("case")
    top_n = int(case.get("top_n") or top_n)
    if not prompt or not wanted:
        return Check("SEMANTIC", "not_run", {"reason": "case_incomplete"}, model=model, case=label)
    if wanted.strip() and wanted.strip() in prompt:
        return Check("SEMANTIC", "fail", {"reason": "intermediate_in_prompt"}, model=model, case=label)
    scan = sorted(int(x) for x in layers)
    if not scan:
        return Check("SEMANTIC", "fail", {"reason": "no_fitted_layers"}, model=model, case=label)
    target = wanted.strip().lower()

    def first_hit(text: str) -> Optional[tuple[int, int]]:
        tops = readout(text, scan, top_n)
        for layer in scan:
            for rank, token in enumerate(tops.get(layer, [])):
                if str(token).strip().lower() == target:
                    return layer, rank
        return None

    hit = first_hit(prompt)
    detail: dict[str, Any] = {"scanned_layers": scan, "top_n": top_n}
    if hit is None:
        return Check("SEMANTIC", "fail", {**detail, "reason": "absent_at_every_layer"}, model=model, case=label)
    detail.update({"hit_layer": hit[0], "hit_rank": hit[1]})
    if control:
        control_hit = first_hit(control)
        if control_hit is not None:
            return Check("SEMANTIC", "fail", {**detail, "reason": "also_in_control", "control_layer": control_hit[0]},
                         model=model, case=label)
        detail["control"] = "absent"
    else:
        detail["control"] = "none_in_case"
    return Check("SEMANTIC", "pass", detail, model=model, case=label)


def check_round_trip(top_tokens: Optional[Sequence[Sequence[str]]], *, model: Optional[str] = None) -> Check:
    """Passes only on a readout with at least one non-empty `top_tokens` list (an empty readout is a fail)."""
    if not top_tokens or not any(any(str(t).strip() for t in row) for row in top_tokens):
        return Check("ROUND_TRIP", "fail", {"reason": "empty_readout"}, model=model)
    return Check("ROUND_TRIP", "pass", {"rows": len(top_tokens)}, model=model)
