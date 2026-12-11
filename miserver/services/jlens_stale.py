"""The stale rule, the lens half (ENH-016 046 FR-046.23; FTDD §4.4, §6.5, FTID §3.7).

At mount a lens records its **mount fact** (``fact_now()``): the served identity, the served-weights fact, the base
epoch and the applied adapter's name. The lens is **stale** once the fact no longer holds:

* ``base_replaced``: the base epoch advanced (a load, an unload, an in-place copy such as a checkpoint load in place:
  the epoch moves inside it, so by IC-046-7's precedence it reads ``base_replaced``);
* ``checkpoint_loaded``: the served origin changed (a save re-identified the set as a checkpoint);
* ``adapter_applied``: the applied adapter's name changed;
* ``weights_committed``: the commit counter differs, or cannot be read (unreadable is "differs", as
  ``resident_identity.ServedWeights`` rules: a false positive costs a stale mark, a false negative would read an
  edited model through a lens fitted on its base).

``evaluate()`` runs in ``InferenceService._admit()`` on the admitted branch, never for the weight barrier's own holder
task (FTID §3.8), so no request runs between a commit and the check. It compares every mounted, not-yet-stale lens and,
on a transition, marks it stale in memory and on its row, emits ``jlens:changed`` and calls every ``register_on_stale``
callback ONCE with ``(lens_id, lens_sha256, stale_reason)``. Stale is sticky for the mount: only an unmount (and a mount
on the exact weights) clears it. ``on_base_replaced`` is registered with ``resident_identity`` at import (``main.py``
imports this module) and marks every mounted lens ``base_replaced`` inside the replacement; it never raises, because a
raising base-replaced callback aborts the replacement.

``state_of(lens)`` is the rule read without a transition: the status route and the readout answer with it.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any, Callable, Optional

from miserver.core.logging import get_logger
from miserver.services import resident_identity

logger = get_logger("miserver.jlens")

#: The four stale reasons, in IC-046-7's precedence (the first that holds is the one recorded).
STALE_REASONS: tuple[str, ...] = ("base_replaced", "checkpoint_loaded", "adapter_applied", "weights_committed")

_LOCK = threading.Lock()
_ON_STALE: list[Callable[[str, str, str], None]] = []


def register_on_stale(cb: Callable[[str, str, str], None]) -> None:
    """IC-046-13: ``on_stale(lens_id, lens_sha256, stale_reason)``, synchronous, run in registration order, guarded."""
    with _LOCK:
        if cb not in _ON_STALE:
            _ON_STALE.append(cb)


def stale_callbacks() -> tuple[Callable[[str, str, str], None], ...]:
    with _LOCK:
        return tuple(_ON_STALE)


def _adapter_name() -> str | None:
    try:
        from miserver.services.adapter_service import applied_adapter_name

        return applied_adapter_name()
    except Exception:  # noqa: BLE001 - an unreadable adapter slot reads as none
        return None


def facts_now() -> dict[str, Any]:
    """The part of the mount fact the rule compares, read now: one barrier snapshot, one epoch read, the adapter slot."""
    return {
        "served": resident_identity.served_weights().as_dict(),
        "base_epoch": resident_identity.base_epoch(),
        "adapter": _adapter_name(),
    }


def fact_now(identity_check: dict[str, Any] | None = None) -> dict[str, Any]:
    """The mount fact (FTDD §4.4), JSON-ready: stored on the row and held in memory."""
    return {
        "identity": resident_identity.served_identity(),
        **facts_now(),
        "identity_check": identity_check,
        "at": datetime.now(UTC).isoformat(),
    }


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def compare(fact: dict[str, Any], now: dict[str, Any]) -> tuple[bool, Optional[str]]:
    """``(stale, stale_reason)`` of a mount fact against the facts now, in IC-046-7's precedence. Pure."""
    fact, now = fact or {}, now or {}
    if fact.get("base_epoch") != now.get("base_epoch"):
        return True, "base_replaced"
    then_served, now_served = fact.get("served") or {}, now.get("served") or {}
    if then_served.get("origin") != now_served.get("origin"):
        return True, "checkpoint_loaded"
    if fact.get("adapter") != now.get("adapter"):
        return True, "adapter_applied"
    then_commits, now_commits = _count(then_served.get("commits_since_load")), _count(
        now_served.get("commits_since_load"))
    if then_commits is None or now_commits is None or now_commits != then_commits:
        return True, "weights_committed"
    return False, None


def state_of(lens: Any, now: dict[str, Any] | None = None) -> tuple[bool, Optional[str]]:
    """The rule for one mounted lens without a transition: its sticky state, else ``compare`` against now."""
    if lens.stale:
        return True, lens.stale_reason
    return compare(lens.fact, facts_now() if now is None else now)


def _transition(lens: Any, reason: str) -> bool:
    """Mark ``lens`` stale (memory, then its row, then ``jlens:changed``) and call each callback once. False when
    another caller made the transition first (sticky)."""
    from miserver.services import jlens_mount

    if not jlens_mount.mark_stale(lens.lens_id, reason):
        return False
    logger.info("jlens_stale", lens_id=lens.lens_id, sha=lens.sha256[:12], reason=reason)
    jlens_mount._schedule(_persist_stale(lens, reason, datetime.now(UTC)))
    jlens_mount._emit(lens.lens_id, mounted=True, stale=True)
    for cb in stale_callbacks():
        jlens_mount._guarded(cb, lens.lens_id, lens.sha256, reason)
    return True


async def _persist_stale(lens: Any, reason: str, since: datetime) -> None:
    """The row half, written only while THIS mount is still the mounted one (an unmount or a re-mount since the
    transition has written its own state)."""
    from miserver.db import base
    from miserver.db.models.jlens_lens import JLensLens
    from miserver.services import jlens_mount

    if jlens_mount.get(lens.lens_id) is not lens:
        return
    async with base.async_session_factory() as session:
        row = await session.get(JLensLens, lens.lens_id)
        if row is None or not row.mounted or jlens_mount.get(lens.lens_id) is not lens:
            return
        row.stale, row.stale_reason, row.stale_since = True, reason, since
        await session.commit()


def evaluate() -> list[tuple[str, str]]:
    """The check ``_admit()`` runs: every mounted, not-yet-stale lens against the facts now. Returns the
    transitions this call made, ``(lens_id, stale_reason)``. Returns before reading anything when nothing is
    mounted. Never raises (an admission is never refused by the lens bookkeeping)."""
    from miserver.services import jlens_mount

    if not jlens_mount.any_mounted():
        return []
    try:
        lenses = jlens_mount.mounted_not_stale()
        if not lenses:
            return []
        now = facts_now()
        made = []
        for lens in lenses:
            stale, reason = compare(lens.fact, now)
            if stale and reason is not None and _transition(lens, reason):
                made.append((lens.lens_id, reason))
        return made
    except Exception:  # noqa: BLE001
        logger.error("jlens_stale_evaluate_failed", exc_info=True)
        return []


def on_base_replaced(reason: str) -> None:
    """Registered with ``resident_identity``: inside every base replacement, every mounted lens reads
    ``base_replaced`` (a following unload then unmounts it). Never raises: a raising callback aborts the
    replacement."""
    try:
        from miserver.services import jlens_mount

        for lens in jlens_mount.mounted_not_stale():
            _transition(lens, "base_replaced")
    except Exception:  # noqa: BLE001
        logger.error("jlens_stale_base_replaced_failed", replacement=reason, exc_info=True)


resident_identity.register_on_base_replaced(on_base_replaced)


def reset_for_tests() -> None:
    with _LOCK:
        _ON_STALE.clear()
