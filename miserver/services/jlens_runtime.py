"""The in-memory map of installed J-Lens intervention profiles (ENH-016 048, FTID §11).

`JLensRuntime` is what the write hooks actually do this request: which profile holds which layers, and whether it is
inert. The per-request checks read it (`held_layers()`; PD-048-2, FR-048.12) so no request reads the database, and
the CBM routing reads `any_active()` (PD-048-T4).

Invariants kept:
- One process-wide instance (the server runs one process, `Dockerfile`), guarded by a `threading.Lock`: hooks run on
  worker threads.
- A profile is held from `install` until `forget`; `disable` makes it inert at once (its hooks return their input
  untouched) and drops it from `held_layers()`, so a request admitted after a deactivation never meets it.
- `refuse_if_held` is the one in-memory coexistence check every per-request and manual steering writer calls.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class InstalledProfile:
    profile_id: str
    name: Optional[str]
    layers: tuple[int, ...]
    primitive: str = ""
    positions: str = "all"
    #: `block_output` (the block's output) or `write` (its two write matrices); fixed at activation (2026-12-19).
    scope: str = "block_output"
    inert: bool = False
    #: (layer -> hook handle); filled by the hooker (P3).
    handles: dict[int, Any] = field(default_factory=dict)
    removal_pending: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    #: What the report and the result carry (FR-048.13, FR-048.14, IC-048-7): fixed at activation.
    lens_id: Optional[str] = None
    lens_sha256: Optional[str] = None
    gate: str = "ungated"
    override: bool = False
    override_approval_id: Optional[str] = None
    identity: Optional[str] = None
    #: The lens mount's identity check (`match` / `not_checked`) read at activation: the intervention result's
    #: `identity_check` (F2). `identity` above is the header's flag and is set only for an unrecorded identity.
    identity_check: Optional[str] = None
    #: G-G (2026-12-19): what this installed profile did since it was installed (activation, or the restore at
    #: startup), counted at the intervention result's counting point (`jlens_results.intervention`). In memory only.
    requests_steered: int = 0
    positions_changed: int = 0


class JLensRuntime:
    _instance: Optional["JLensRuntime"] = None
    _cls_lock = threading.Lock()

    def __new__(cls) -> "JLensRuntime":
        with cls._cls_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._lock = threading.Lock()
                inst._profiles = {}
                cls._instance = inst
        return cls._instance

    _lock: threading.Lock
    _profiles: dict[str, InstalledProfile]

    # ── writes ────────────────────────────────────────────────────────────
    def install(self, profile: InstalledProfile) -> None:
        with self._lock:
            self._profiles[profile.profile_id] = profile

    def disable(self, profile_id: str) -> bool:
        """Inert at once. Returns whether the profile was installed and live."""
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is None or p.inert:
                return False
            p.inert = True
            return True

    def count(self, profile_id: str, positions: int) -> None:
        """G-G: one request this profile changed, and how many positions it changed in it."""
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is not None:
                p.requests_steered += 1
                p.positions_changed += max(0, int(positions))

    def counters(self, profile_id: str) -> Optional[dict[str, int]]:
        """G-G: `{requests_steered, positions_changed}` since installation; None when not installed live."""
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is None or p.inert:
                return None
            return {"requests_steered": p.requests_steered, "positions_changed": p.positions_changed}

    def forget(self, profile_id: str) -> Optional[InstalledProfile]:
        with self._lock:
            return self._profiles.pop(profile_id, None)

    def mark_for_removal(self, profile_id: str) -> None:
        """Deactivated without the slot (FTDD §6.4): the hooks are already inert; the next admission's `reap`
        removes the handles and forgets the profile."""
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is not None:
                p.inert = True
                p.removal_pending = True

    def reap(self, remover: Any = None) -> list[str]:
        """Remove the handles of every profile marked for removal and forget it. Called with the slot held
        (`InferenceService._admit`, before `jlens_stale.evaluate()`). Returns the profile ids reaped."""
        with self._lock:
            pending = [p for p in self._profiles.values() if p.removal_pending]
        reaped: list[str] = []
        for p in pending:
            remove_handles(p, remover)
            with self._lock:
                if self._profiles.get(p.profile_id) is p:
                    self._profiles.pop(p.profile_id)
            reaped.append(p.profile_id)
        return reaped

    def reset(self) -> None:
        """Tests and restart only: nothing installed."""
        with self._lock:
            self._profiles.clear()

    # ── reads ─────────────────────────────────────────────────────────────
    def get(self, profile_id: str) -> Optional[InstalledProfile]:
        with self._lock:
            return self._profiles.get(profile_id)

    def installed(self) -> list[InstalledProfile]:
        with self._lock:
            return list(self._profiles.values())

    def held_layers(self) -> dict[int, tuple[str, Optional[str]]]:
        """{layer: (profile_id, name)} for every live (not inert) profile."""
        with self._lock:
            return {
                layer: (p.profile_id, p.name)
                for p in self._profiles.values()
                if not p.inert
                for layer in p.layers
            }

    def needs_position_scope(self) -> bool:
        """A live profile scoped `prompt` or `generated`: the request decodes without a speculative draft."""
        with self._lock:
            return any(not p.inert and p.positions != "all" for p in self._profiles.values())

    def handle_count(self, profile_id: Optional[str] = None) -> int:
        with self._lock:
            return sum(len(p.handles) for p in self._profiles.values()
                       if profile_id is None or p.profile_id == profile_id)

    def any_active(self) -> bool:
        with self._lock:
            return any(not p.inert for p in self._profiles.values())

    def refuse_if_held(self, layer: int, requested: dict[str, Any]) -> None:
        """Raise `JLENS_LAYER_CONTENTION` when a live profile holds `layer` (PD-048-2)."""
        held = self.held_layers().get(int(layer))
        if held is None:
            return
        from miserver.core.errors import JLensLayerContentionError

        profile_id, name = held
        raise JLensLayerContentionError(
            contended_layers=[int(layer)],
            incumbents=[{"kind": "jlens_profile", "id": profile_id, "name": name, "layers": [int(layer)]}],
            requested=requested,
        )


def remove_handles(profile: InstalledProfile, remover: Any = None) -> int:
    """Remove every hook handle `profile` holds; asserts none remain. `remover` (the hooker) may be given; a bare
    handle's own `.remove()` is used otherwise, so removal never depends on which module installed it."""
    removed = 0
    for layer in list(profile.handles):
        handle = profile.handles.pop(layer)
        handle.remove()
        removed += 1
    assert not profile.handles, f"J-Lens handles remain for {profile.profile_id}"
    if removed:
        try:
            from miserver.ml.layer_resolution import reset_dynamo_for_hook_change

            reset_dynamo_for_hook_change()
        except Exception:  # noqa: BLE001 - a compile-cache reset never blocks a removal
            pass
    return removed
