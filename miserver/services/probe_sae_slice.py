"""A private copy of the encoder columns a k-sparse probe reads (FR-24.15, D14).

A k-sparse probe was fitted on SAE feature activations, so miServer has to encode the residual into
that basis before the head can read it. It does **not** attach the SAE: the slice is private to the
probe, it never steers, and attaching, detaching or steering with any SAE — including this one —
does not affect it.

## Why this cannot reuse `LoadedSAE.encode`

Two reasons, both established by spike 0.4:

1. `LoadedSAE.encode` is `relu(x @ W_enc + b_enc)` with **no training normalization**. miWorkbench's
   `encode_with_training_normalization` applies the SAE's own rescale first, and the reason that
   helper exists is MIS-E2E-083 — five of six call sites reached for bare `encode()` and mined
   every circuit from activations the dictionary was never trained to decode. "The features fire,
   the numbers are plausible, and the basis is wrong."
2. **miServer has never loaded a JumpReLU threshold.** `sae_loader` reads `W_enc, b_enc, W_dec, b_dec`
   and nothing else, so the learned θ that JumpReLU's activation needs is not available through any
   existing path. `torch.relu` is not `(pre > θ) · pre`, and it destroys negative pre-activations
   before any threshold comparison.

So the normative target is **miWorkbench's** encode, not `LoadedSAE`'s — which is why FTASKS 4A.4 was
reworded. Compared against `LoadedSAE.encode`, "the slice equals the full encode restricted to
`idx`" is an assertion that is satisfiable *and wrong*.

## Normalization needs no new contract fields

`constant_norm_rescale` and `anthropic_rescale` are the **same** operation — a per-sample rescale
to ‖x‖ = √d. miWorkbench measured the two formulations agreeing to 7.2e-7 and records that the second
is an alias, not a second method (MIS-E2E-085). `none` is a no-op. So the definition's `mode` is
everything the runtime needs, and `sae.normalization` already carries it.

## Memory

k × d_model per probe. At k=128 and d=2048 in fp16 that is about 0.5 MB.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

# Normalization modes and the normalisation itself live in `ml/sae_encode` (049 FTID IC-1), the one
# module that owns the encode maths; these names are re-exported so existing imports keep working.
from miserver.ml.sae_encode import (  # noqa: E402
    CENTRED_MODES,
    NO_NORMALIZATION,
    RESCALE_MODES,
    ENCODE_RULES,
    SaeEncodeUnsupported,
)
from miserver.ml.sae_encode import normalize as _normalize_triple  # noqa: E402
from miserver.ml import sae_encode as _enc  # noqa: E402

#: Architectures whose activation is a hard threshold rather than a relu.
JUMPRELU_ARCHITECTURES = ("jumprelu", "jump_relu")

#: How far apart a producer's and a consumer's residual are, relative, at `resid_post`.
#:
#: ⚠ THIS IS A MEASURED CONSTANT, NOT A TUNING KNOB. miWorkbench scores probes in **float16**;
#: miServer serves **bfloat16**, deliberately, because fp16 overflows on bf16-trained models. Its
#: own record of that difference at `resid_post` is *"about 1.5% relative"*. It is used for one
#: purpose only — deciding which positions a JumpReLU gate could plausibly have resolved the
#: other way — and never to widen a tolerance. See `flip_risk`.
PRODUCER_PRECISION_GAP: float = 0.015

#: How many standard deviations of that gap's effect on one pre-activation to treat as at risk.
#:
#: ⚠ **THREE, BECAUSE ONE WAS MEASURED TO LEAK.** `W_enc_j . dx` for an unaligned `dx` is a
#: random variable with standard deviation `||W_enc_j|| ||dx|| / sqrt(d_model)`, so a one-sigma
#: band is exceeded by roughly a third of features. Measured over 40 draws at the reference
#: probe's own sparsity (its `norm_mean`/`norm_std` imply each selected feature fires on 0.79% of
#: tokens, about 1.01 active of 128): at one sigma **141 of 1,040 real flips fell outside the
#: band**, at three sigma **none did**, twice, at d_model 64 and at 2048. A flip outside the band
#: lands in the subset the gate trusts and refuses a correct build — the safe direction, and
#: still a flaky gate.
FLIP_RISK_SIGMAS: float = 3.0


def normalize(x: torch.Tensor, mode: str) -> torch.Tensor:
    """miWorkbench's training-time activation normalization, per sample (`ml/sae_encode.normalize`).

    Rescales each row so ‖x‖ = √d (and, in the centred mode, subtracts the row mean first). An
    all-zero row is left alone rather than divided by zero.
    """
    return _normalize_triple(x, mode)[0]


def slice_activation(architecture: str, has_threshold: bool,
                     activation_fn: Optional[str] = None) -> str:
    """The activation a probe slice applies, from the encode rule table (FR-049.6).

    `topk` refuses (`topk_member_slice`): a slice holds k columns and cannot rank every feature, and
    before 049 it fell back to ReLU, which reads 28.2 features where the SAE fires 8 (N-3). A pair
    the table does not list refuses instead of falling back to ReLU.
    """
    arch = (architecture or "standard").strip().lower()
    if arch in ("batchtopk", "batch_topk") and has_threshold:
        arch = "jumprelu"  # miWorkbench exports BatchTopK as JumpReLU with its threshold (T10)
    arch = {"jump_relu": "jumprelu", "top_k": "topk", "relu": "standard"}.get(arch, arch)
    fn = (activation_fn or "").strip().lower() or None
    activation = ENCODE_RULES.get((arch, fn))
    if activation == "topk" or arch in ("topk", "batchtopk", "batch_topk"):
        raise SaeEncodeUnsupported(
            "topk_member_slice", field="architecture", value=architecture,
            next="a TopK SAE cannot back a k-sparse probe slice; rebuild the probe on a ReLU or "
                 "JumpReLU SAE")
    if activation is None:
        reason = "activation_fn_unknown" if any(a == arch for a, _ in ENCODE_RULES) \
            else "architecture_unknown"
        raise SaeEncodeUnsupported(reason, field="architecture", value=architecture)
    return activation


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SaeFeatureSlice:
    """`W_enc[:, idx]`, `b_enc[idx]` and (for JumpReLU) `threshold[idx]` — nothing else."""

    weight: torch.Tensor          # (d_model, k)
    bias: torch.Tensor            # (k,)
    architecture: str
    normalization_mode: str = NO_NORMALIZATION
    thresholds: Optional[torch.Tensor] = None   # (k,), JumpReLU only
    feature_indices: tuple[int, ...] = ()
    #: (d_model,) — the DECODER bias, kept because the encoder centers by it. See `encode`.
    decoder_bias: Optional[torch.Tensor] = None
    #: `activation_fn_str` as the definition states it; None reads the architecture's default.
    activation_fn: Optional[str] = None
    #: Whether the encoder subtracts `b_dec` first (FR-049.3). True for every miWorkbench probe
    #: definition before 057 (their SAEs centre); a definition stating `apply_b_dec_to_input` wins.
    centred: bool = True

    def __post_init__(self) -> None:
        # Refuse at build, i.e. at probe arm, never per pass (FR-049.6).
        slice_activation(self.architecture, self.thresholds is not None, self.activation_fn)

    @property
    def k(self) -> int:
        return int(self.weight.shape[1])

    @property
    def d_model(self) -> int:
        return int(self.weight.shape[0])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(..., d_model) -> (..., k), in the basis the probe's weights were fitted in.

        ⚠ **THE SLICE MOVES TO `x`, NEVER `x` TO THE SLICE.** `ProbeRequestContext.observe`
        scores where the model's tensor already is, so that a 4k-token residual is not copied
        to the host — 33.6 MB per forward pass. Pulling `x` to this slice's device would undo
        exactly that, and it would do it silently, because the numbers would be right.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"activations are d_model={x.shape[-1]} but this slice is d_model={self.d_model}"
            )
        here = self.to_device(x.device)
        p = here._encode_params()
        pre = _enc.pre_slice(p, here.weight, here.bias, here.decoder_bias, x.to(here.weight.dtype))
        return _enc.activate_slice(p, pre, here.thresholds)

    def to_device(self, device: torch.device) -> "SaeFeatureSlice":
        """This slice with its tensors on `device`. Returns self when already there.

        The dtype is preserved: an SAE probe's weights pair with the dictionary it was fitted
        against, and re-casting them is the kind of silent basis change that produces
        plausible features with different meanings.
        """
        if self.weight.device == device:
            return self
        # ⚠ MEMOISED PER DEVICE (024 10.4, 2026-10-17). `encode` asks for the device copy on
        # EVERY pass; building it each time re-uploaded the slice (~1 MB at k=128) through a
        # pageable copy that blocks the host until the stream reaches it. Measured on the RTX 3090
        # (LFM2.5-1.2B, a 2,985-token prompt): 86 ms of host time on the prefill pass, ~0.5 ms
        # on each decode pass. The slice is frozen; its device copy is uploaded once and kept.
        memo: dict[str, SaeFeatureSlice] = self.__dict__.setdefault("_device_copies", {})
        cached = memo.get(str(device))
        if cached is not None:
            return cached
        # `replace` carries EVERY field (activation_fn, centred, ...): a hand-listed constructor here
        # dropped two and silently encoded a stated-uncentred probe centred on every GPU pass.
        memo[str(device)] = copy = replace(
            self,
            weight=self.weight.to(device),
            bias=self.bias.to(device),
            thresholds=None if self.thresholds is None else self.thresholds.to(device),
            decoder_bias=None if self.decoder_bias is None else self.decoder_bias.to(device),
        )
        return copy

    @property
    def is_stepped(self) -> bool:
        """Whether this basis gates on a LEARNED THRESHOLD rather than at zero.

        A relu basis has a gate too, but its boundary is 0, so crossing it costs nothing — the
        feature is worth ~0 on both sides. A JumpReLU's boundary is θ, and crossing it moves the
        feature between θ and 0. That discontinuity is the whole reason `flip_risk` exists.
        """
        return (
            self.architecture.lower() in JUMPRELU_ARCHITECTURES and self.thresholds is not None
        )

    def flip_risk(
        self,
        x: torch.Tensor,
        *,
        precision_gap: float = PRODUCER_PRECISION_GAP,
        sigmas: float = FLIP_RISK_SIGMAS,
    ) -> torch.Tensor:
        """(..., T, d_model) -> (..., T) of bool: positions whose gate is not reproducible.

        ⚠ **THIS IS NOT A TOLERANCE. IT IS A STATEMENT ABOUT WHICH POSITIONS CANNOT BE
        COMPARED AT ALL**, and it is computed from THIS build's own pre-activations and the
        slice's own thresholds — never from a difference against the producer's numbers, so it
        cannot be tuned to make a failure go away.

        A JumpReLU feature is `pre * H(pre - θ)`. Producer and consumer see residuals that differ
        by `PRODUCER_PRECISION_GAP` relative, so a feature whose pre-activation sits inside that
        band of its own θ may be active for one and inactive for the other. That is not a small
        disagreement: the feature moves between θ and 0, which after the head's `norm_std`
        (median 0.203 on the reference probe) and weight (median 0.689) shifts THAT ONE token's
        score by ~20-40. Measured at real width (2048 -> 16384, k=128, L0 ~ 60) against a 1.5%
        residual difference: 6 flips in 49,920 slots, per-token max 27.3, per-token **median
        0.0000**, combined 0.156 — while the uncentered-basis defect of 2026-09-27 gave combined
        1.45 over the SAME tokens. The two are indistinguishable on the combined score and
        separate by 630x once these positions are set aside.

        The band on one feature's pre-activation is `||W_enc_j|| * ||dx_n||` by Cauchy-Schwarz,
        with `||dx_n|| ~= gap * ||x_n||`; a residual difference is not aligned with any one
        encoder row, so the expected projection carries the `1/sqrt(d_model)` factor. Using the
        aligned worst case instead was measured and REJECTED: it marks 4.7% of slots at risk and
        admits a combined band of **85.8**, which is 59x the defect it is supposed to leave
        visible. Every position is judged by its own residual norm, not a corpus average.
        """
        here = self.to_device(x.device)
        if not here.is_stepped:
            return torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)
        p = here._encode_params()
        centred = _enc.centre_input(p, x.to(here.weight.dtype), here.decoder_bias)
        pre = centred @ here.weight + here.bias
        # (k,) per-feature sensitivity x (..., T, 1) per-position residual scale.
        slack = (
            sigmas
            * precision_gap
            * here.weight.norm(dim=0)
            * centred.norm(dim=-1, keepdim=True)
            / (here.d_model ** 0.5)
        )
        return ((pre - here.thresholds).abs() <= slack).any(dim=-1)

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        """(..., d_model) -> (..., k): `z` BEFORE the gate, in the basis the probe was fitted in.

        The same normalisation and the same `- b_dec` centring `encode` applies, because a
        threshold judged against anything else is judged in a different space — which is the
        defect of 2026-09-27 wearing another hat.
        """
        here = self.to_device(x.device)
        return _enc.pre_slice(here._encode_params(), here.weight, here.bias, here.decoder_bias,
                              x.to(here.weight.dtype))

    def _encode_params(self) -> "_enc.EncodeParams":
        """This slice's rule as `ml/sae_encode` states it: ONE encode function for every path (049 review
        round 1). Normalisation, centring by the decoder bias, and the gate (compared in float32) all
        come from there; the slice keeps only its k columns.

        ⚠ CENTRING (2026-09-27): the slice once omitted `- b_dec` for a centring SAE and produced sparse,
        plausible features in another basis; only the hardware parity gate caught it (per-token median
        58.3 against 0.96). `centred` is now decided per SAE (FR-049.3), never assumed.
        """
        activation = slice_activation(self.architecture, self.thresholds is not None, self.activation_fn)
        if activation == "jumprelu" and self.thresholds is None:
            raise ValueError(
                "a JumpReLU slice needs its learned thresholds; falling back to relu would "
                "encode in a different basis than the probe was fitted in"
            )
        mode = (self.normalization_mode or NO_NORMALIZATION)
        normalization = ("none" if mode in (NO_NORMALIZATION, "") else
                         "centred_rescale" if mode in CENTRED_MODES else
                         "rescale" if mode in RESCALE_MODES else None)
        if normalization is None:
            raise ValueError(f"unknown normalization mode {mode!r}; known: "
                             f"{', '.join((*RESCALE_MODES, *CENTRED_MODES, NO_NORMALIZATION))}")
        return _enc.EncodeParams(activation=activation, normalization=normalization,  # type: ignore[arg-type]
                                 centred=self.centred, centring_source="cfg_field")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    # ── loading ────────────────────────────────────────────────────────────────────

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        feature_indices: Sequence[int],
        *,
        architecture: str,
        normalization_mode: str = NO_NORMALIZATION,
        dtype: torch.dtype = torch.float32,
        activation_fn: Optional[str] = None,
        centred: bool = True,
    ) -> "SaeFeatureSlice":
        """Slice an already-loaded state dict. Keeps only the k columns this probe reads."""
        weight = _pick(state, ("W_enc", "encoder.weight", "W_e", "w_enc", "W"))
        bias = _pick(state, ("b_enc", "encoder.bias", "b_e", "bias_enc"))
        # (d_model,) and kept WHOLE — it is subtracted before the projection, so it is not
        # sliced to k. 8 KB at d_model 2048.
        decoder_bias = _pick(state, ("b_dec", "decoder.bias", "b_d", "bias_dec"))
        if weight is None or bias is None:
            raise ValueError("the SAE weights carry no encoder (W_enc / b_enc)")

        # ORIENTATION BY KEY FIRST (FR-049.10, 049 FTID section 5). SAELens stores (d_model,
        # n_features); `nn.Linear` stores (n_features, d_model) and is always transposed. On a square
        # SAE the shape says nothing, so any other key refuses rather than guess (N-2).
        weight_key = next(k for k in ("W_enc", "encoder.weight", "W_e", "w_enc", "W") if k in state)
        if weight_key == "encoder.weight":
            weight = weight.t()
        elif weight.shape[0] == weight.shape[1] and weight_key != "W_enc":
            raise SaeEncodeUnsupported("orientation_ambiguous", field="weights", value=weight_key)
        elif weight.shape[0] == bias.shape[0] and weight.shape[1] != bias.shape[0]:
            # The d_model side is the one that is NOT the feature count.
            weight = weight.t()

        index = torch.tensor(list(feature_indices), dtype=torch.long)
        thresholds = _pick(state, ("threshold", "thresholds", "jumprelu_threshold", "theta"))
        return cls(
            weight=weight.to(dtype)[:, index].contiguous(),
            bias=bias.to(dtype)[index].contiguous(),
            architecture=architecture,
            normalization_mode=normalization_mode,
            thresholds=(thresholds.to(dtype)[index].contiguous() if thresholds is not None else None),
            feature_indices=tuple(int(i) for i in feature_indices),
            # NOT sliced: it is subtracted in d_model space, before the projection.
            decoder_bias=(decoder_bias.to(dtype).contiguous() if decoder_bias is not None else None),
            activation_fn=activation_fn,
            centred=centred,
        )

    @classmethod
    def load(
        cls,
        weights_path: str | Path,
        feature_indices: Sequence[int],
        *,
        architecture: str,
        normalization_mode: str = NO_NORMALIZATION,
        expected_sha256: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        activation_fn: Optional[str] = None,
        centred: bool = True,
    ) -> "SaeFeatureSlice":
        """Read one SAE weights file and keep only this probe's columns.

        ⚠ The SHA is verified before anything is read into the basis. A dictionary that is not the
        one the probe was fitted against produces features that are plausible and mean something
        else — the failure has no symptom, so the hash is the only thing that catches it.
        """
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"SAE weights not found at {path}")
        if expected_sha256:
            actual = sha256_of(path)
            if actual != expected_sha256:
                raise ValueError(
                    f"SAE weights sha256 is {actual}, but the probe was fitted against "
                    f"{expected_sha256}"
                )

        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            import numpy as np

            data = np.load(str(path))
            state = {key: torch.from_numpy(data[key].copy()) for key in data.files}

        return cls.from_state_dict(
            state,
            feature_indices,
            architecture=architecture,
            normalization_mode=normalization_mode,
            dtype=dtype,
            activation_fn=activation_fn,
            centred=centred,
        )


def _pick(state: dict[str, Any], names: Sequence[str]) -> Optional[torch.Tensor]:
    for name in names:
        if name in state:
            value = state[name]
            return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return None
