"""The one SAE encode rule every served path uses (ENH-018, feature 049, FR-049.1 to .10).

    z = act(pre),   pre = (n(x) - c * b_dec) @ W_enc + b_enc

`n` is the SAE's training normalisation, `c` the centring decision and `act` the activation the
rule table gives the cfg's `(architecture, activation_fn_str)`. miWorkbench 057 publishes the same
rule with golden cases (`docs/schemas/sae-encode-cases.json`); miServer runs every case through all
five of its encode paths (`tests/unit/ml/test_sae_encode_cases.py`).

⚠ ONE MODULE OWNS THE MATHS (049 FTID IC-1). `sae_wrapper`, `probe_sae_slice` and the loader import
from here; this module imports nothing from them. Before 049 four paths computed
`relu(x @ W_enc + b_enc)`: no normalisation, no centring, and ReLU for JumpReLU and TopK SAEs. The
features fired and the numbers were plausible; the basis was wrong.

Path kinds (057 FTDD 4.1): `full_width` paths encode every feature (monitoring, `LoadedSAE.forward`,
per-request activations); `member_slice` paths encode only the members' columns (cluster sensing,
circuit edge sensing, the probe SAE slice). A slice cannot rank every feature, so a TopK SAE is
refused on a slice (`topk_member_slice`, 049 FPRD Q1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
from torch import Tensor

from miserver.core import next_tools
from miserver.core.errors import MiServerError

if TYPE_CHECKING:  # pragma: no cover
    from miserver.ml.sae_config import SAEConfig

#: Normalisation modes. The first two are the same operation (per-row rescale to ||x|| = sqrt(d));
#: miWorkbench measured them agreeing to 7.2e-7 (MIS-E2E-085).
RESCALE_MODES = ("constant_norm_rescale", "anthropic_rescale")
#: Subtract the per-row mean, then rescale (057 FTDD 4.1 step 1). Served, not refused (coordinator D7).
CENTRED_MODES = ("centred_constant_norm_rescale",)
NO_NORMALIZATION = "none"
GATE_ACTIVATIONS = ("relu", "jumprelu", "topk")

#: The weight-file keys a JumpReLU threshold is stored under (as `services/probe_sae_slice.py` read them).
THRESHOLD_KEYS = ("threshold", "thresholds", "jumprelu_threshold", "theta")

#: The cfg key 057's export writes to say "this file states the encode rule" (frozen wire name).
ENCODE_MARKER_KEY = "mi" + "studio_encode_rule"
ENCODE_MARKER_VALUE = "mi" + "studio.sae-encode/1"
#: A pre-057 miWorkbench export carries its training id under this key (frozen wire name).
TRAINING_ID_KEY = "mi" + "studio_training_id"

#: The closed rule table (049 FTDD 4.1): (architecture, activation_fn_str) -> activation.
#: `None` is an absent `activation_fn_str`, read as the architecture's default activation.
#: miServer 053 cites this table as "049's list". A pair here that no golden case covers fails
#: `test_sae_encode_cases.py`.
ENCODE_RULES: dict[tuple[str, Optional[str]], str] = {
    ("standard", "relu"): "relu",
    ("standard", None): "relu",
    ("jumprelu", "jumprelu"): "jumprelu",
    ("jumprelu", "relu"): "jumprelu",
    ("jumprelu", None): "jumprelu",
    ("topk", "topk"): "topk",
    ("topk", None): "topk",
    ("standard", "topk"): "topk",
}

#: Architecture spellings read as one of the table's names. BatchTopK is served as JumpReLU when the
#: file carries its threshold (miWorkbench exports it that way, 049 FTID T10); without one it refuses.
_ARCHITECTURE_ALIASES = {"jump_relu": "jumprelu", "batchtopk": "jumprelu", "batch_topk": "jumprelu"}

#: Every `reason` an `SAE_ENCODE_UNSUPPORTED` refusal may carry (049 FTDD section 8).
REASONS = (
    "architecture_unknown",
    "activation_fn_unknown",
    "normalization_unknown",
    "threshold_missing",
    "topk_k_missing",
    "centring_unstated",
    "topk_member_slice",
    "hook_point_not_residual",
    "hook_point_unparseable",
    "hook_layer_mismatch",
    "layer_conflict",
    "orientation_ambiguous",
)

_NEXT = "re-export the SAE from miWorkbench (057) with a cfg that states its encode rule"


class SaeEncodeUnsupported(MiServerError):
    """The SAE's cfg does not state an encode rule miServer serves, so nothing is attached or armed."""

    code = "SAE_ENCODE_UNSUPPORTED"
    status_code = 400
    message_is_client_safe = True
    next_tool = next_tools.ATTACH_SAE

    def __init__(
        self,
        reason: str,
        *,
        field: Optional[str] = None,
        value: Any = None,
        next: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        if reason not in REASONS:  # a typo here would ship an undocumented reason
            raise ValueError(f"unknown SAE_ENCODE_UNSUPPORTED reason {reason!r}")
        self.reason = reason
        text = message or f"SAE encode unsupported ({reason})" + (
            f": {field}={value!r}" if field is not None else "")
        super().__init__(
            text,
            details={"reason": reason, "field": field, "value": _jsonable(value),
                     "next": next or _NEXT},
        )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


@dataclass(frozen=True)
class EncodeParams:
    """Everything an encode path needs to know about one SAE, decided once at load."""

    activation: Literal["relu", "jumprelu", "topk"]
    normalization: Literal["none", "rescale", "centred_rescale"]
    centred: bool
    centring_source: Literal[
        "encode_marker", "inferred_pre057_export", "gemma_scope_npz", "cfg_field", "unchecked"
    ]
    k: Optional[int] = None
    hook_kind: Literal["resid_post", "resid_pre", "unstated"] = "unstated"
    hook_layer: Optional[int] = None

    @classmethod
    def unchecked_relu(cls) -> "EncodeParams":
        """ReLU, no normalisation, no centring: only for a `LoadedSAE` built by hand (tests, tools).

        `SAELoader.load` always passes the cfg's checked params; `test_sae_encode_cases.py` pins that
        wiring, so production never reaches this default.
        """
        return cls(activation="relu", normalization="none", centred=False,
                   centring_source="unchecked")

    def describe(self) -> dict[str, Any]:
        return {
            "rule": ENCODE_MARKER_VALUE,
            "activation": self.activation,
            "normalization": self.normalization,
            "centring": self.centred,
            "centring_source": self.centring_source,
            "k": self.k,
            "hook_kind": self.hook_kind,
            "hook_layer": self.hook_layer,
        }


# ── cfg reading ──────────────────────────────────────────────────────────────────


def centring_decision(cfg: "SAEConfig") -> tuple[bool, str]:
    """Whether the encoder subtracts `b_dec` first, and why. First match wins (049 FTID section 4)."""
    if cfg.has_encode_marker:
        if cfg.apply_b_dec_to_input is None:
            raise SaeEncodeUnsupported("centring_unstated", field="apply_b_dec_to_input")
        return bool(cfg.apply_b_dec_to_input), "encode_marker"
    if cfg.has_producer_keys:
        # A pre-057 miWorkbench export: its encoder centres, whatever its (defective) cfg says (BR-102).
        # Keyed on the PRESENCE of the training-id key, not a non-null id: an HF-upload export writes
        # `apply_b_dec_to_input: false` and a NULL training id and still subtracts b_dec (X117).
        return True, "inferred_pre057_export"
    if cfg.inferred_from_npz:
        return False, "gemma_scope_npz"
    if cfg.apply_b_dec_to_input is not None:
        return bool(cfg.apply_b_dec_to_input), "cfg_field"
    raise SaeEncodeUnsupported("centring_unstated", field="apply_b_dec_to_input")


_NOT_RESIDUAL = re.compile(r"(hook_mlp_out|hook_attn_out|hook_z\b|\.mlp\b|\.self_attn\b|\.attn\b)")
_LAYER_ONLY = re.compile(r"^(blocks|model\.layers|layers|transformer\.h)\.\d+$")


def parse_hook(hook_name: Optional[str]) -> str:
    """The hook kind a cfg's hook name states: `resid_post`, `resid_pre` or `unstated`; else refuse."""
    name = (hook_name or "").strip()
    if not name:
        return "unstated"
    if name.endswith("hook_resid_post"):
        return "resid_post"
    if name.endswith("hook_resid_pre"):
        return "resid_pre"
    if _NOT_RESIDUAL.search(name):
        raise SaeEncodeUnsupported("hook_point_not_residual", field="hook_name", value=name,
                                   next="attach an SAE trained on the residual stream")
    if _LAYER_ONLY.match(name):
        return "resid_post"
    raise SaeEncodeUnsupported("hook_point_unparseable", field="hook_name", value=name)


def check_encodable(
    cfg: "SAEConfig",
    tensor_names: frozenset[str] | set[str] | tuple[str, ...],
    *,
    from_npz_only: bool = False,
    path_kind: Literal["full_width", "member_slice"] = "full_width",
) -> EncodeParams:
    """The SAE's encode params, or `SaeEncodeUnsupported` naming the first thing it cannot serve."""
    names = frozenset(tensor_names)
    has_threshold = any(key in names for key in THRESHOLD_KEYS)

    raw_arch = (cfg.architecture or "").strip().lower() or None
    if raw_arch is None:
        if has_threshold and not (from_npz_only or cfg.inferred_from_npz):
            # A threshold tensor under a cfg that names no architecture: which gate it feeds is a guess.
            raise SaeEncodeUnsupported("architecture_unknown", field="architecture", value=None)
        raw_arch = "jumprelu" if (from_npz_only or cfg.inferred_from_npz) and has_threshold else "standard"
    if raw_arch in ("batchtopk", "batch_topk") and not has_threshold:
        raise SaeEncodeUnsupported("architecture_unknown", field="architecture", value=raw_arch)
    arch = _ARCHITECTURE_ALIASES.get(raw_arch, raw_arch)
    if arch not in {a for a, _ in ENCODE_RULES}:
        raise SaeEncodeUnsupported("architecture_unknown", field="architecture", value=cfg.architecture)

    fn = (cfg.activation_fn_str or "").strip().lower() or None
    activation = ENCODE_RULES.get((arch, fn))
    if activation is None:
        raise SaeEncodeUnsupported("activation_fn_unknown", field="activation_fn_str",
                                   value=cfg.activation_fn_str)

    mode = (cfg.normalize_activations or NO_NORMALIZATION).strip().lower() or NO_NORMALIZATION
    if mode == NO_NORMALIZATION:
        normalization = "none"
    elif mode in RESCALE_MODES:
        normalization = "rescale"
    elif mode in CENTRED_MODES:
        normalization = "centred_rescale"
    else:
        raise SaeEncodeUnsupported("normalization_unknown", field="normalize_activations",
                                   value=cfg.normalize_activations)

    if activation == "jumprelu" and not has_threshold:
        raise SaeEncodeUnsupported("threshold_missing", field="threshold")
    k = cfg.k
    if activation == "topk" and (k is None or int(k) <= 0):
        raise SaeEncodeUnsupported("topk_k_missing", field="activation_fn_kwargs.k", value=k)

    centred, source = centring_decision(cfg)
    hook_kind = parse_hook(cfg.hook_name)

    if path_kind == "member_slice" and activation == "topk":
        raise SaeEncodeUnsupported(
            "topk_member_slice", field="architecture", value=cfg.architecture,
            next="a TopK SAE serves monitoring and request activations; sensing and probe slices "
                 "cannot rank every feature",
        )
    return EncodeParams(
        activation=activation,  # type: ignore[arg-type]
        normalization=normalization,  # type: ignore[arg-type]
        centred=centred,
        centring_source=source,  # type: ignore[arg-type]
        k=int(k) if activation == "topk" and k is not None else None,
        hook_kind=hook_kind,  # type: ignore[arg-type]
        hook_layer=cfg.hook_layer,
    )


def require_member_slice(p: EncodeParams) -> None:
    """Refuse a slice path for a TopK SAE (a slice cannot rank every feature)."""
    if p.activation == "topk":
        raise SaeEncodeUnsupported(
            "topk_member_slice", field="architecture", value="topk",
            next="a TopK SAE serves monitoring and request activations; sensing and probe slices "
                 "cannot rank every feature",
        )


def attach_block(p: EncodeParams, requested_layer: int) -> int:
    """The block whose OUTPUT carries the residual the SAE was trained on; refuse a mismatch.

    `hook_resid_pre` at L is the output of block L-1 (L = 0 is the embedding output, which no block
    hook reaches). `hook_resid_post` at L, or an unstated hook, is block L, and a different
    requested layer stays a compatibility warning as before 049.
    """
    if p.hook_kind != "resid_pre" or p.hook_layer is None:
        return requested_layer
    if p.hook_layer == 0:
        raise SaeEncodeUnsupported(
            "hook_point_not_residual", field="hook_name", value="blocks.0.hook_resid_pre",
            next="resid_pre at layer 0 is the embedding output; no block output carries it")
    needed = p.hook_layer - 1
    if requested_layer != needed:
        raise SaeEncodeUnsupported(
            "hook_layer_mismatch", field="layer", value=requested_layer,
            next=f"this SAE reads hook_resid_pre at layer {p.hook_layer}, the output of block "
                 f"{needed}: attach it at layer {needed}",
        )
    return needed


# ── the maths ────────────────────────────────────────────────────────────────────


def normalize(x: Tensor, mode: str) -> tuple[Tensor, Tensor, Optional[Tensor]]:
    """(x_n, scale, mean): the SAE's training normalisation per row (049 FTID section 3, eq. 1).

    `mode` is a cfg spelling (`none`, `constant_norm_rescale`, `anthropic_rescale`,
    `centred_constant_norm_rescale`) or an `EncodeParams.normalization` (`none`, `rescale`,
    `centred_rescale`). `scale` is (..., 1); `mean` is (..., 1) in the centred mode, else None.
    A zero row is left at zero (057's `max(||x||, 1e-6)` gives the same result).
    """
    if mode in (NO_NORMALIZATION, "", None):
        return x, torch.ones((*x.shape[:-1], 1), dtype=x.dtype, device=x.device), None
    d = x.shape[-1]
    if mode in RESCALE_MODES or mode == "rescale":
        norm = x.norm(dim=-1, keepdim=True)
        # Scalar `1.0` rather than ones_like(norm): one fill kernel fewer per pass (024 10.4).
        scale = torch.where(norm > 0, (d**0.5) / norm.clamp_min(torch.finfo(x.dtype).tiny), 1.0)
        return x * scale, scale, None
    if mode in CENTRED_MODES or mode == "centred_rescale":
        mean = x.mean(dim=-1, keepdim=True)
        y = x - mean
        scale = (d**0.5) / y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return y * scale, scale, mean
    raise ValueError(
        f"unknown normalization mode {mode!r}; known: "
        f"{', '.join((*RESCALE_MODES, *CENTRED_MODES, NO_NORMALIZATION))}"
    )


def _centre(p: EncodeParams, x_n: Tensor, b_dec: Optional[Tensor]) -> Tensor:
    if p.centred and b_dec is not None:
        return x_n - b_dec
    return x_n


def _jumprelu(pre: Tensor, theta: Tensor) -> Tensor:
    # Strict H (arXiv 2407.14435 eq. 8), compared in float32 so a 16-bit cast cannot move the gate.
    # ReLU under the mask, as Gemma Scope's reference encoder: with a negative θ a negative
    # pre-activation would otherwise pass through as a negative code.
    return torch.where(pre.float() > theta.float(), torch.relu(pre),
                       torch.zeros((), dtype=pre.dtype, device=pre.device))


def _topk(pre: Tensor, k: int) -> Tensor:
    # As miWorkbench's TopKSAE.encode: ReLU, then keep the k largest; ties go to the lower index
    # (057 FTDD 4.1 step 4), which a stable descending sort gives and torch.topk does not promise.
    r = torch.relu(pre)
    k = min(int(k), r.shape[-1])
    order = torch.sort(r.float(), dim=-1, descending=True, stable=True).indices[..., :k]
    out = torch.zeros_like(r)
    return out.scatter(-1, order, r.gather(-1, order))


def encode_with_scale(
    p: EncodeParams, W_enc: Tensor, b_enc: Tensor, b_dec: Optional[Tensor],
    gate_threshold: Optional[Tensor], x: Tensor,
) -> tuple[Tensor, Tensor, Optional[Tensor]]:
    """(z, scale, mean): `encode_full` plus what `forward` needs to denormalise its reconstruction."""
    x_n, scale, mean = normalize(x, p.normalization)
    pre = _centre(p, x_n, b_dec) @ W_enc + b_enc
    if p.activation == "relu":
        z = torch.relu(pre)
    elif p.activation == "jumprelu":
        if gate_threshold is None:
            raise SaeEncodeUnsupported("threshold_missing", field="threshold")
        z = _jumprelu(pre, gate_threshold)
    else:
        if p.k is None:
            raise SaeEncodeUnsupported("topk_k_missing", field="activation_fn_kwargs.k")
        z = _topk(pre, p.k)
    return z, scale, mean


def encode_full(
    p: EncodeParams, W_enc: Tensor, b_enc: Tensor, b_dec: Optional[Tensor],
    gate_threshold: Optional[Tensor], x: Tensor,
) -> Tensor:
    """Every feature's code for `x` (..., d) -> (..., d_sae) (FR-049.4)."""
    return encode_with_scale(p, W_enc, b_enc, b_dec, gate_threshold, x)[0]


def centre_input(p: EncodeParams, x: Tensor, b_dec: Optional[Tensor]) -> Tensor:
    """`n(x) - c * b_dec`: the vector every encoder row is applied to (049 FTID section 3, eqs. 1-2)."""
    x_n, _scale, _mean = normalize(x, p.normalization)
    return _centre(p, x_n, b_dec)


def pre_slice(p: EncodeParams, W_enc_m: Tensor, b_enc_m: Tensor, b_dec: Optional[Tensor],
              x: Tensor) -> Tensor:
    """The members' pre-activations, same normalisation and centring as the full width (FR-049.5)."""
    return centre_input(p, x, b_dec) @ W_enc_m + b_enc_m


def activate_slice(p: EncodeParams, pre: Tensor, gate_threshold_m: Optional[Tensor]) -> Tensor:
    """The members' codes from their pre-activations; TopK cannot be sliced and refuses."""
    if p.activation == "relu":
        return torch.relu(pre)
    if p.activation == "jumprelu":
        if gate_threshold_m is None:
            raise SaeEncodeUnsupported("threshold_missing", field="threshold")
        return _jumprelu(pre, gate_threshold_m)
    require_member_slice(p)
    raise AssertionError("unreachable")  # pragma: no cover
