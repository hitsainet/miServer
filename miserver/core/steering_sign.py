"""The one steering sign rule (ENH-018 049 FR-049.12; miWorkbench 057 `mistudio.steering-sign/1`).

`directional(strength, sign)`: a negative strength is already directional (its sign is redundant); a
non-negative strength takes its direction from `sign`. This reads v1 documents from both producer
conventions (signed strengths with a derived sign, and magnitude plus sign) and is the only implementation:
cluster import, circuit serving and the import range check call it.

`check_sign_conflict`: in a new-version document (cluster and circuit `"2"`, steering definition `"1"`)
the strength carries its own sign and `sign` must agree with it (0 counts as +1), else the document is
refused `STEERING_SIGN_CONFLICT`, naming the member. v1 documents are never refused by it.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from miserver.core.errors import MiServerError

SIGN_RULE_ID = "mistudio.steering-sign/1"


class SteeringSignConflict(MiServerError):
    code = "STEERING_SIGN_CONFLICT"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, *, feature_idx: Any, layer: Optional[int], strength: float, sign: Any) -> None:
        at = f" at layer {layer}" if layer is not None else ""
        super().__init__(
            f"Member feature {feature_idx}{at} has strength {strength:+g} but sign {sign}: in this "
            f"document version ({SIGN_RULE_ID}) the sign must equal the strength's own sign",
            details={"feature_idx": feature_idx, "layer": layer, "strength": strength, "sign": sign,
                     "sign_rule": SIGN_RULE_ID},
        )


def directional(strength: float, sign: Optional[int]) -> float:
    """The signed value that steers: a negative strength as stored; otherwise `sign x strength`."""
    s = float(strength)
    if s < 0:
        return s
    return s if sign is None else float(sign) * s


def strength_sign(strength: float) -> int:
    """The sign of a strength, 0 counting as +1."""
    return -1 if float(strength) < 0 else 1


def check_sign_conflict(members: Iterable[tuple[Any, Optional[int], float, Any]]) -> None:
    """Refuse the first member `(feature_idx, layer, strength, sign)` whose sign contradicts its strength."""
    for feature_idx, layer, strength, sign in members:
        if sign is None:
            continue
        if int(sign) != strength_sign(strength):
            raise SteeringSignConflict(feature_idx=feature_idx, layer=layer, strength=float(strength), sign=sign)
