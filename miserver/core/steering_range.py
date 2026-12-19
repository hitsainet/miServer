"""
Single source of truth for the steering range (Feature 8; ENH-018 049 FR-049.11).

ENH-018 (049, 2026-12-18): the range is REFUSED, never clamped. The rule is miWorkbench 057's, word for word:
a document is refused at create, import, export and apply when, for any member, `|strength| x
intensity_range[1]` exceeds `STEERING_RANGE` (`intensity_range[1]` is 1.0 when absent); exactly the bound
passes. A clamp turned a multi-feature direction (two members clamped by different factors) and served a
different vector from the one the author calibrated (findings F-09, F-10).

`STEERING_RANGE` is `to_be_measured` (experiment `relative-strength-study`); the shared value is in
miWorkbench's `docs/schemas/steering-document-cases.json` (`effective_bound`).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

from miserver.core.errors import MiServerError

#: Its source (to_be_measured, relative-strength-study) is in `core/threshold_sources.py` (FR-049.23).
STEERING_RANGE: float = 300.0


class SteeringStrengthOutOfRange(MiServerError):
    """A strength times its dial exceeds the steering range: refused, nothing applied (FR-049.11)."""

    code = "STEERING_STRENGTH_OUT_OF_RANGE"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, *, feature_idx: Optional[int], value: float, layer: Optional[int] = None,
                 intensity: Optional[float] = None, max_intensity: Optional[float] = None,
                 where: str = "apply") -> None:
        at = f" at layer {layer}" if layer is not None else ""
        dial = f" (intensity {intensity:g})" if intensity is not None else ""
        hint = (f"; the largest intensity that fits is {max_intensity:g}"
                if max_intensity is not None else "")
        super().__init__(
            f"Steering strength {value:+g} for feature {feature_idx}{at}{dial} exceeds "
            f"±{STEERING_RANGE:g} at {where}; nothing was applied{hint}",
            details={"feature_idx": feature_idx, "layer": layer, "value": value,
                     "intensity": intensity, "max_intensity": max_intensity,
                     "range": STEERING_RANGE, "where": where},
        )


def _round_down(x: float, places: int = 6) -> float:
    q = 10 ** places
    return math.floor(x * q) / q


def max_intensity(directional_strengths: Iterable[float]) -> Optional[float]:
    """The largest dial at which every strength stays within the range; None when nothing steers."""
    peak = max((abs(float(s)) for s in directional_strengths), default=0.0)
    if peak == 0.0:
        return None
    return _round_down(STEERING_RANGE / peak)


def document_intensity_hi(payload: Optional[dict[str, Any]]) -> float:
    """The authored `budget.intensity_range[1]` from the RAW document; 1.0 when absent (057's rule).

    Read from the raw document, never the pydantic mirror, whose default `[0, 2]` hides absence.
    """
    budget = (payload or {}).get("budget") if isinstance(payload, dict) else None
    rng = budget.get("intensity_range") if isinstance(budget, dict) else None
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        try:
            return max(float(rng[0]), float(rng[1]))
        except (TypeError, ValueError):
            return 1.0
    return 1.0


def check_document_range(members: Iterable[tuple[int, Optional[int], float]],
                         intensity_hi: Optional[float], *, where: str = "import") -> None:
    """Refuse when any member's `|strength| x intensity_hi` exceeds the range (057's rule; 300 passes).

    `members` are `(feature_idx, layer, strength)`; `intensity_hi` None means 1.0.
    """
    hi = 1.0 if intensity_hi is None else float(intensity_hi)
    items = [(f, lay, float(s)) for f, lay, s in members]
    limit = max_intensity(s for _f, _l, s in items)
    for feature_idx, layer, strength in items:
        if abs(strength) * hi > STEERING_RANGE:
            raise SteeringStrengthOutOfRange(
                feature_idx=feature_idx, layer=layer, value=strength * hi, intensity=hi,
                max_intensity=limit, where=where)


def check_effective(value: float, *, feature_idx: Optional[int], layer: Optional[int] = None,
                    intensity: Optional[float] = None, max_intensity: Optional[float] = None,
                    where: str = "apply") -> float:
    """Return `value` unchanged when it is within the range; refuse otherwise. Never clamps."""
    v = float(value)
    if abs(v) > STEERING_RANGE:
        raise SteeringStrengthOutOfRange(feature_idx=feature_idx, layer=layer, value=v,
                                         intensity=intensity, max_intensity=max_intensity, where=where)
    return v


def check_dial(members: "Iterable[tuple[Any, Optional[int], float]]", intensity: float, *,
               where: str = "set intensity") -> None:
    """Refuse a dial at which any stored (λ = 1) value `(feature_idx, layer, value)` would leave the range; the
    refusal names the largest intensity that fits."""
    items = [(f, lay, float(v)) for f, lay, v in members]
    limit = max_intensity(v for _f, _l, v in items)
    for f, lay, v in items:
        check_effective(v * float(intensity), feature_idx=f, layer=lay, intensity=float(intensity),
                        max_intensity=limit, where=where)


def declared_intensity_range(
    cluster_meta: "dict | None",
) -> "tuple[float, float] | None":
    """
    The cluster's authored budget.intensity_range as an ordered float pair,
    or None when absent/malformed.

    Single interpreter for the range document (review 010 R2: three services
    each parsed it differently). cluster_meta stores the RAW imported
    definition (lossless storage), so nothing about the shape, types, or
    ordering can be assumed: a swapped pair is normalized ascending,
    non-numeric content degrades to None (callers fall back to the config
    envelope) rather than raising into a 500, and the result is INTERSECTED
    with the [0, 2] dial envelope (010 R3: an authored [0.5, 9] or [-1, 1.5]
    must never smuggle overdrive or sign-inverted steering past the /v1
    schema's own bounds). An authored range entirely outside [0, 2]
    degrades to None.

    Consumer contracts (deliberately different post-processing):
    - management API (cluster_service._intensity_bounds): dial anywhere in
      [0, hi] — the floor exists only as the symbolic "min" position;
    - /v1 dial (inference_service): symbolic "min"/"max" resolve to lo/hi,
      numeric lambda capped at hi, dial-to-0 always allowed.
    """
    if not cluster_meta:
        return None
    budget = cluster_meta.get("budget") or {}
    candidate = budget.get("intensity_range")
    if not isinstance(candidate, list) or len(candidate) != 2:
        return None
    try:
        lo, hi = float(candidate[0]), float(candidate[1])
    except (TypeError, ValueError):
        return None
    if lo > hi:
        lo, hi = hi, lo
    lo, hi = max(lo, 0.0), min(hi, 2.0)
    if lo > hi:
        return None
    return (lo, hi)
