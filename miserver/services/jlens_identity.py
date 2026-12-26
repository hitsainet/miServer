"""Compare a lens's recorded weights identity with the served one (ENH-016 046 FR-046.9, FR-046.10; FTID §3.4).

The rules are miWorkbench 050's (FTDD §4.3), run in this order, the first that applies wins (Reconciled 2026-12-09
(R8-final), M46):

1. the lens identity is absent, or one of its tiers is null → ``not_checked`` (D50);
2. the served identity is ``instantiated`` (``origin: null``, ``unrecorded.origin == "instantiated"``) →
   ``not_checked``: such weights have no identity to compare, so never ``match`` and never ``stale`` (R9);
3. any differing field among the compared ones → ``stale``, every one listed with both values;
4. else ``match``.

A tier is ``repo_id``, ``origin``, ``dtype`` and the tier that identifies the origin's weights: ``revision`` for a
``hub`` lens, ``weights_sha256`` for every other origin (miWorkbench's published cases file, build-W note of
2026-12-09). A null ``commits_since_load`` reads as 0 on both sides. ``quantization`` compares by class
(``quantization_class``, miWorkbench's rule of 2026-12-09 at ``ee4725448``). The vendored
``model-weights-identity-cases.json`` holds every case; ``tests/unit/services/test_jlens_identity.py`` walks them all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

COMPARED_FIELDS: tuple[str, ...] = (
    "repo_id", "revision", "quantization", "dtype", "origin", "weights_sha256", "base", "commits_since_load",
)
TIERS: tuple[str, ...] = ("repo_id", "origin", "dtype")
#: The tier that identifies an origin's weights: a Hub load's commit; every other origin's weights hash.
IDENTIFYING_TIER: dict[str, str] = {"hub": "revision"}
NOT_A_HOLE = "hub_identified_by_revision"

#: The quantization rule (miWorkbench, the identity cases' producer, 2026-12-09 at ``ee4725448``; build-W
#: ``contracts:``): ``quantization`` names how the loader quantized, ``dtype`` names precision. The full-precision
#: loads and weights at rest (``quantization: null`` with ``unrecorded.quantization == "unquantized"``, as miForge
#: records a stored checkpoint or adapter) compare as ONE class, ``unquantized``; Q8, Q4 and Q2 compare as
#: themselves; any other null (nothing recorded) compares as null, so it is stale against every recorded value.
UNQUANTIZED = "unquantized"
FULL_PRECISION = frozenset({"FP16", "BF16", "FP32"})


def quantization_class(identity: Optional[dict[str, Any]]) -> Optional[str]:
    """The value ``quantization`` compares as (see ``UNQUANTIZED``)."""
    identity = identity or {}
    q = identity.get("quantization")
    if q in FULL_PRECISION:
        return UNQUANTIZED
    if q is None and (identity.get("unrecorded") or {}).get("quantization") == UNQUANTIZED:
        return UNQUANTIZED
    return q


@dataclass
class IdentityCheck:
    result: Literal["match", "stale", "not_checked"]
    mismatches: list[dict[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> list[str]:
        return [m["field"] for m in self.mismatches]

    def to_json(self) -> dict[str, Any]:
        return {"result": self.result, "mismatches": self.mismatches}


def _tier_null(lens: dict[str, Any]) -> bool:
    if any(lens.get(tier) is None for tier in TIERS):
        return True
    return lens.get(IDENTIFYING_TIER.get(str(lens.get("origin")), "weights_sha256")) is None


def _instantiated(served: Optional[dict[str, Any]]) -> bool:
    served = served or {}
    return served.get("origin") is None and (served.get("unrecorded") or {}).get("origin") == "instantiated"


def compare(lens_identity: Optional[dict[str, Any]], served: Optional[dict[str, Any]]) -> IdentityCheck:
    """The comparison, in the fixed order of the module docstring."""
    if not isinstance(lens_identity, dict) or _tier_null(lens_identity):
        return IdentityCheck("not_checked")
    if _instantiated(served):
        return IdentityCheck("not_checked")
    served = served or {}
    mismatches = []
    for name in COMPARED_FIELDS:
        expected, actual = lens_identity.get(name), served.get(name)
        if name == "commits_since_load":
            expected, actual = expected or 0, actual or 0
        elif name == "quantization":
            expected, actual = quantization_class(lens_identity), quantization_class(served)
        if expected != actual:
            mismatches.append({"field": name, "expected": lens_identity.get(name), "actual": served.get(name)})
    return IdentityCheck("stale", mismatches) if mismatches else IdentityCheck("match")


def not_base_reason(lens_identity: Optional[dict[str, Any]], served_fact: Any) -> Optional[dict[str, Any]]:
    """D46 (FR-046.10): why a mount is refused `JLENS_NOT_BASE_WEIGHTS`, or None.

    A lens whose recorded origin is not `hub` (checkpoint, adapter, merge, an attached run), or served weights that
    are not the base (`served_weights().differs_from_base`: a commit since load, a checkpoint or instantiated origin)
    or carry an applied adapter.
    """
    origin = (lens_identity or {}).get("origin") if isinstance(lens_identity, dict) else None
    if origin is not None and origin != "hub":
        return {"rule": "D46", "reason": "lens_not_fitted_on_base", "origin": origin}
    if getattr(served_fact, "differs_from_base", False):
        return {"rule": "D46", "reason": "served_weights_not_base", "origin": getattr(served_fact, "origin", None),
                "commits_since_load": getattr(served_fact, "commits_since_load", None)}
    try:
        from miserver.services.adapter_service import applied_adapter_name

        adapter = applied_adapter_name()
    except Exception:  # noqa: BLE001
        adapter = None
    if adapter is not None:
        return {"rule": "D46", "reason": "adapter_applied", "origin": "adapter"}
    return None
