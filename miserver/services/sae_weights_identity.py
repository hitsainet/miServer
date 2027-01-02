"""Is the attached SAE the one a circuit or cluster definition was built on? (ENH-011 X-2, #12)

A definition binds by `mistudio_sae_id`, `layer`, `hook_type`, `n_features` and `d_model`, which another SAE of the
same shape (another training run, another release of one repository) matches just as well. miWorkbench now writes
`DefinitionSAERef.weights_sha256`, the sha256 of the weights file the definition was built on; the attached SAE's is
`LoadedSAE.weights_sha256`, recorded by `SAELoader.load` from the file it read.

When both are known and differ, the bind says so. At import it is a WARNING, never a refusal (planner decision
E11-6): the circuit keeps its `warn` verdict (still serveable) and the cluster still binds. A cluster imported UNBOUND
and bound late, at its first activation, is refused instead (operator decision 2026-11-28, suite
`0xcc/decisions_2026-11-28.md`; `ProfileService._validate_activation` calls `weights_differ`), and so is a circuit
layer its import did not bind, on every serve (LATE-BIND-CIRCUITS; `circuit_service.late_bind_weight_mismatches`).
"Bound" means the exact SAE the bind compared (LATE-BIND-SWAP, 2026-11-28): each bind records it (`sae_identity`), and
a serve through another SAE (`is_same_sae` false) is judged as a late bind, for circuits and clusters. When either is
unknown (an older export, an SAE with no local copy, a loader that recorded nothing) nothing is said: absent means
"not recorded", never a mismatch.
"""

from __future__ import annotations

import re
from typing import Any

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _known(value: Any) -> str | None:
    """`value` when it is a sha256 in lowercase hex, else None (a test double's attribute is not a hash)."""
    return value if isinstance(value, str) and _SHA256.fullmatch(value) else None


def weights_differ(declared: Any, attached_sae: Any) -> tuple[str, str] | None:
    """(the definition's hash, the attached SAE's) when both are known and differ, else None: the one rule."""
    want = _known(declared)
    have = _known(getattr(attached_sae, "weights_sha256", None))
    if want is None or have is None or want == have:
        return None
    return want, have


def weights_mismatch(declared: Any, attached_sae: Any) -> str | None:
    """The warning text when the definition's hash and the attached SAE's are both known and differ, else None."""
    differ = weights_differ(declared, attached_sae)
    if differ is None:
        return None
    want, have = differ
    return (
        f"the definition was built on SAE weights sha256 {want[:12]}…, but the attached SAE's weights are "
        f"{have[:12]}…: a different SAE of the same shape (bound anyway; a warning, not a refusal)"
    )


def known_sha256(value: Any) -> str | None:
    """`value` when it is a sha256 in lowercase hex, else None."""
    return _known(value)


def sae_identity(sae_id: Any, sae: Any) -> dict[str, Any]:
    """`{"sae_id", "weights_sha256"}`: the SAE a bind compared, as the bind records it (the hash None when unknown)."""
    return {"sae_id": sae_id, "weights_sha256": _known(getattr(sae, "weights_sha256", None))}


def is_same_sae(recorded: Any, sae_id: Any, sae: Any) -> bool:
    """Is the attached SAE (`sae_id`, `sae`) the one a bind recorded (`sae_identity`)? (LATE-BIND-SWAP, 2026-11-28)

    The same id, and not two known hashes that differ (the same id re-downloaded from a moved revision is another
    file). A recorded hash that is unknown, or an attached SAE with none, compares by id alone.
    """
    if not isinstance(recorded, dict) or recorded.get("sae_id") != sae_id:
        return False
    then = _known(recorded.get("weights_sha256"))
    now = _known(getattr(sae, "weights_sha256", None))
    return then is None or now is None or then == now
