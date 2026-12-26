"""What the resident model IS, as served, and when its weights were last replaced.

Shared by Features 031, 032 and 033 (contract: 0xcc/reviews/attachable_weights_impl_addendum_2026-10-14.md §2.1).

- The **served name** is what every `/v1` response reports as its model. It is the
  resident identity's name, or a name an overlay supplies (033 registers one while an
  adapter is applied). Callers read it through `served_name()`, never from the row.
- The **base epoch** advances every time the resident parameter set is replaced (a load,
  an unload, an in-place copy) and never on a save or a commit. 033 compares it across
  its verification and its pause, because the base can change in between.
- **Base-replaced callbacks** run inside the replacement, before the first write, so a
  replaced base never serves state that belonged to the old one (033 drops its adapter).

The chokepoints are `LoadedModelState.set` and `LoadedModelState.clear` (`model_loader.py`),
which call `begin_base_replacement` before they touch the old weights, and 032's in-place copy,
which calls it before its first write. `set_identity` is a compare-and-set under
`LoadedModelState._lock`, so a save that finishes after a newer load cannot relabel the new
weights (032 review 5.1). Every identity change writes one `weights_identity_changed` line.

Lock order: `LoadedModelState._lock` may be held while this module's `_lock` is taken (to read
the epoch), never the reverse; callbacks run with NEITHER lock held, so a callback may read the
resident model or call `set_identity`.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Literal, Optional

import structlog

logger = structlog.get_logger()

Origin = Literal["model", "checkpoint", "instantiated"]


@dataclass(frozen=True)
class ResidentIdentity:
    """The identity of the resident parameter set (032 FTDD §4.4)."""

    name: str
    base_model: str
    origin: Origin
    checkpoint_dir: Optional[str]
    manifest_sha256: Optional[str]
    expected_parent: Optional[str]
    commits_at_identity: int
    seed: Optional[int] = None
    dtype: Optional[str] = None
    #: The manifest's `weights_sha256` (the safetensors bytes), as miForge serves it (ENH-016 X1). NOT
    #: `manifest_sha256`, which is the digest of the manifest file and names the checkpoint as a base.
    weights_sha256: Optional[str] = None


_lock = threading.Lock()
_epoch = 0
_overlays: list[Callable[[], Optional[str]]] = []
_base_replaced: list[Callable[[str], object]] = []
#: miForge 026: the UTC time the served weights were last loaded or attached (a model load, an in-place
#: checkpoint copy, an adapter applied or removed); None when nothing is resident. ISO 8601 with `Z`.
_loaded_at: Optional[str] = None
#: The chokepoint calls, `(reason, model_id)`, an open `covered_base_replacement` already
#: accounts for. Each is CONSUMED by the first matching call: a second call for the same model
#: inside the scope is another operation (a concurrent unload) and advances as usual.
_covered: Optional[set[tuple[str, int]]] = None
_covered_reason: Optional[str] = None


def mark_served_weights_changed(reason: str) -> str:
    """Stamp `loaded_at` with now (UTC): the served weights were just loaded or attached (miForge 026)."""
    global _loaded_at
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    with _lock:
        _loaded_at = stamp
    logger.info("served_weights_loaded_at", reason=reason, loaded_at=stamp)
    return stamp


def clear_loaded_at() -> None:
    """Nothing is served: `loaded_at` reads null (an unload)."""
    global _loaded_at
    with _lock:
        _loaded_at = None


def loaded_at() -> Optional[str]:
    with _lock:
        return _loaded_at


def _current_loaded() -> Any:
    from miserver.ml.model_loader import LoadedModelState

    return LoadedModelState().current


def identity_of(loaded: Any) -> Optional[ResidentIdentity]:
    """The resident identity of `loaded`, or None for a plain row load (origin `model`)."""
    if loaded is None:
        return None
    identity: Optional[ResidentIdentity] = loaded.weights_identity
    return identity


def _describe(loaded: Any) -> dict[str, Any]:
    """The fields one side of an identity-change line names."""
    if loaded is None:
        return {"name": None, "origin": None, "model_id": None}
    identity = identity_of(loaded)
    return {
        "name": identity.name if identity is not None else loaded.model_name,
        "origin": identity.origin if identity is not None else "model",
        "model_id": loaded.model_id,
    }


def _log_change(before: dict[str, Any], after: dict[str, Any], reason: str) -> None:
    logger.info(
        "weights_identity_changed",
        reason=reason,
        epoch=base_epoch(),
        old_name=before["name"],
        old_origin=before["origin"],
        old_model_id=before["model_id"],
        new_name=after["name"],
        new_origin=after["origin"],
        new_model_id=after["model_id"],
    )


def log_identity_change(old: Any, new: Any, reason: str) -> None:
    """Write the one `weights_identity_changed` line for a change from `old` to `new`.

    `old` and `new` are a `LoadedModel` (read for its identity, else its row name) or None.
    """
    _log_change(_describe(old), _describe(new), reason)


def set_identity(
    loaded: Any, identity: Optional[ResidentIdentity], *, expected_epoch: Optional[int] = None
) -> bool:
    """Set `loaded.weights_identity`, compare-and-set: True if written, False if superseded.

    Refused (False, nothing written) when `loaded` is no longer the resident model, or when
    `expected_epoch` is given and the base epoch has moved since the caller captured it — a
    load completed in between, so the identity the caller computed describes weights that are
    no longer served. Checked and written under `LoadedModelState._lock`, the lock every
    replacement of the resident model takes.
    """
    from miserver.ml.model_loader import LoadedModelState

    state = LoadedModelState()
    superseded: Optional[str] = None
    with LoadedModelState._lock:
        if loaded is None or state.current is not loaded:
            superseded = "not_resident"
        elif expected_epoch is not None and base_epoch() != expected_epoch:
            superseded = "epoch_moved"
        else:
            before = _describe(loaded)
            loaded.weights_identity = identity
            after = _describe(loaded)
    if superseded is not None:
        logger.info(
            "weights_identity_superseded",
            reason=superseded,
            expected_epoch=expected_epoch,
            epoch=base_epoch(),
            name=identity.name if identity is not None else None,
        )
        return False
    _log_change(before, after, "set_identity")
    return True


def unsaved_commits(steps_since_load: Any, loaded: Any = None) -> int:
    """Commits the resident weights carry that no checkpoint records (addendum D-45, F-A).

    Derived from state that already exists, never kept beside it:

    * the barrier's `steps_since_load` counts commit-ends since the parameter set was last
      replaced (a load of any kind resets it to 0);
    * a save sets the resident identity with `commits_at_identity` = that counter at the save
      (`weights_checkpoint_service._save_locked`), and a checkpoint load sets it to 0 with the
      counter reset.

    So the unsaved count is the counter minus `commits_at_identity` (0 for a plain row load,
    which has no identity). When the counter is BELOW `commits_at_identity`, it was reset after
    the identity was recorded and no save has run since (a save would have recorded a value no
    larger than the counter), so every commit it counts is unsaved. Nothing resident, or a
    counter that is not an int, is 0: commits exist only through the barrier.
    """
    loaded = _current_loaded() if loaded is None else loaded
    if loaded is None:
        return 0
    if not isinstance(steps_since_load, int) or isinstance(steps_since_load, bool):
        return 0
    identity = identity_of(loaded)
    at_identity = identity.commits_at_identity if identity is not None else 0
    if not isinstance(at_identity, int) or isinstance(at_identity, bool):
        at_identity = 0
    if steps_since_load < at_identity:
        return max(steps_since_load, 0)
    return steps_since_load - at_identity


@dataclass(frozen=True)
class ServedWeights:
    """Whether the resident parameter set is the BASE a plain row load produced (043 FR-043.1).

    A probe was fitted on the base's residual stream. After a commit, a save or a checkpoint load,
    the resident weights are not that base, so every verdict is provisional (043 FR-043.2).

    ⚠ TWO TERMS, EACH NEEDED. The ORIGIN term is what keeps a save or a checkpoint load from reading
    as the base: the origin then reads `checkpoint` (a checkpoint load resets the counter, and a
    save with zero commits never moved it). The COUNTER term covers a plain row load that has taken
    commits. The counter is the barrier's `steps_since_load` (since load, always defined), not
    `inference_service._commits_since` (since identity; None after a reset): with origin `model`
    the two agree, so the choice matters only where `_commits_since` cannot answer.

    ⚠ AN UNREADABLE COUNTER IS NOT 0. A barrier that cannot answer reads as "differs": a false
    positive costs a provisional mark, a false negative would present an edited model's verdict as
    the base's. Only a plain reload of the base clears the fact (D43-2).
    """

    name: Optional[str]
    origin: str
    commits_since_load: Optional[int]
    differs_from_base: bool

    def as_dict(self) -> dict[str, Any]:
        """The ONE serializer: every surface (status, parity, scoring) calls this (FTID §11)."""
        return {
            "name": self.name,
            "origin": self.origin,
            "commits_since_load": self.commits_since_load,
            "differs_from_base": self.differs_from_base,
        }


#: Nothing resident: there are no weights to differ, and no verdict will be produced.
NOTHING_LOADED = ServedWeights(None, "none", None, False)
#: Every `Origin` other than `model` names a parameter set that is not a plain row load.
#: `tests/unit/services/test_served_weights.py` reads `typing.get_args(Origin)` so a new origin
#: cannot be added without being placed here or declared the base.
DIFFERENT_ORIGINS: frozenset[str] = frozenset({"checkpoint", "instantiated"})


def served_weights(loaded: Any = None) -> ServedWeights:
    """The weights fact for `loaded` (default: the resident model), read at call time."""
    loaded = _current_loaded() if loaded is None else loaded
    if loaded is None:
        return NOTHING_LOADED
    identity = identity_of(loaded)
    origin: str = identity.origin if identity is not None else "model"
    steps: Optional[int]
    try:
        from miserver.services.weight_barrier import get_weight_barrier

        steps = get_weight_barrier().snapshot().steps_since_load
    except Exception:  # noqa: BLE001 - a read that fails is "unknown", and unknown is "differs"
        steps = None
    if not isinstance(steps, int) or isinstance(steps, bool):
        steps = None
    differs = origin in DIFFERENT_ORIGINS or steps != 0
    return ServedWeights(base_served_name(loaded), origin, steps, differs)


#: ENH-016 046 (FTDD §4.3, §6.8): the model-row facts a weights identity needs, recorded ONCE per load by
#: `model_service._update_load_complete` (the revision resolution reads witness files; never per status call).
#: Keyed by the loaded model's id so a later load never reads an earlier load's facts.
_identity_basis: dict[int, dict[str, Any]] = {}


def record_identity_basis(model_id: int, basis: dict[str, Any]) -> None:
    """Record `{repo_id, revision, revision_source, quantization}` for the load of `model_id`."""
    with _lock:
        _identity_basis.clear()
        _identity_basis[int(model_id)] = dict(basis)


def identity_basis(loaded: Any = None) -> Optional[dict[str, Any]]:
    loaded = _current_loaded() if loaded is None else loaded
    if loaded is None:
        return None
    with _lock:
        basis = _identity_basis.get(int(getattr(loaded, "model_id", -1)))
    return dict(basis) if basis is not None else None


#: Why a field of a miForge artifact's identity is null: miForge's reasons (024 `weights_identity.py`), so the
#: identity miServer serves for a loaded artifact is the one miForge serves for it (ENH-016 X1).
REVISION_UNRECORDED = "revision_unrecorded"
DTYPE_UNRECORDED = "dtype_unrecorded"
WEIGHTS_UNRECORDED = "weights_unrecorded"
#: A load whose model row records no quantization (miWorkbench's reason name in the identity cases).
QUANTIZATION_UNRECORDED = "model_row_records_none"


def _adapter_repo_id(name: str) -> Optional[str]:
    """The base model named by an adapter's qualified name `<base_model>:<run_id>:adapter-<step>`, split from the
    RIGHT (a checkpoint base's own name contains colons), as miForge's `parse_adapter_name` reads it."""
    head, _, step = name.rpartition(":")
    if not head or not step.startswith("adapter-"):
        return None
    base_model, _, run_id = head.rpartition(":")
    return base_model if base_model and run_id else None


def _applied_adapter() -> Any:
    try:
        from miserver.services.adapter_service import get_adapter_state

        return get_adapter_state().current
    except Exception:  # noqa: BLE001 - an unreadable adapter slot reads as none
        return None


def served_identity(loaded: Any = None) -> Optional[dict[str, Any]]:
    """The served weights as the vendored `WeightsIdentity` (miWorkbench 050 FTDD §4.3); None only when nothing is
    resident (ENH-016 046 FR-046.8, FTID §3.10).

    Mapping from `ResidentIdentity` (PD-046-T1):

    * origin `model` → `hub`: the repository id and the commit resolved from the download metadata,
      `weights_sha256: null` with `unrecorded.weights_sha256 = "hub_identified_by_revision"`.
    * `checkpoint` → `checkpoint`, EXACTLY as miForge serves the artifact (ENH-016 X1, miForge 024
      `identity_from_checkpoint_manifest`, golden `docs/schemas/examples/weights-identity/expected-identity.json`):
      `repo_id` the manifest's `base_model`, `revision` null (`revision_unrecorded`), `weights_sha256` the
      manifest's `weights_sha256` (never the manifest file's digest), `base` null, `dtype` the served dtype.
    * `quantization` is the one the model was LOADED at (the model row's, recorded in the identity basis), for every
      origin: miWorkbench's rule of 2026-12-09 (`ee4725448`) has miServer write the quantization it loaded at and
      miForge keep `null` + `unrecorded.quantization = "unquantized"` for weights at rest; the comparison reads both
      by class (`jlens_identity.quantization_class`). A load that recorded none is `null` with
      `unrecorded.quantization = "model_row_records_none"` (unknown: stale against any recorded value).
    * an applied adapter → `adapter`, from its manifest as miForge serves it: `repo_id` from the qualified name,
      `weights_sha256` the manifest's, `base` `{repo_id: base.name, revision: null, manifest_sha256}` where the
      digest is the base CHECKPOINT's manifest SHA-256 (64 hex) or null for a Hub base — never a name.
    * `instantiated` → `origin: null` with `unrecorded.origin = "instantiated"` (R9: such weights have no identity
      to compare, so a comparison reads `not_checked`, never `match`; M42).
    """
    loaded = _current_loaded() if loaded is None else loaded
    if loaded is None:
        return None
    rid = identity_of(loaded)
    basis = identity_basis(loaded) or {}
    fact = served_weights(loaded)
    unrecorded: dict[str, str] = {}
    dtype = getattr(loaded, "dtype", None)
    dtype = dtype if dtype in ("bfloat16", "float16", "float32") else None
    repo_id: Optional[str]
    revision: Optional[str] = None
    quantization: Optional[str] = None
    origin: Optional[str]
    weights_sha256: Optional[str] = None
    base: Optional[dict[str, Any]] = None
    applied = _applied_adapter()
    if rid is not None and rid.origin == "instantiated":  # nothing identifies these weights
        repo_id = basis.get("repo_id") or getattr(loaded, "model_name", None)
        origin = None
        unrecorded["origin"] = "instantiated"
        unrecorded["weights_sha256"] = "instantiated"
        revision = basis.get("revision")
        if revision is None:
            unrecorded["revision"] = str(basis.get("revision_source") or "not_resolved")
        quantization = basis.get("quantization")
    elif applied is not None:
        repo_id = _adapter_repo_id(str(applied.name)) or str(applied.base_name)
        origin = "adapter"
        dtype = None  # miForge records no dtype for an adapter (its manifest names none)
        weights_sha256 = applied.weights_sha256
        base_digest = applied.base_manifest_sha256
        base = {"repo_id": str(applied.base_name), "revision": None,
                "manifest_sha256": base_digest if isinstance(base_digest, str) else None}
        unrecorded.update(revision=REVISION_UNRECORDED)
        quantization = basis.get("quantization")
        if base["manifest_sha256"] is None:
            unrecorded["base.revision"] = REVISION_UNRECORDED
    elif rid is not None and rid.origin == "checkpoint":
        repo_id = rid.base_model
        origin = "checkpoint"
        weights_sha256 = rid.weights_sha256
        unrecorded.update(revision=REVISION_UNRECORDED)
        quantization = basis.get("quantization")
        if weights_sha256 is None:
            unrecorded["weights_sha256"] = WEIGHTS_UNRECORDED
    else:  # a plain row load: a Hub identity
        repo_id = basis.get("repo_id") or getattr(loaded, "model_name", None)
        origin = "hub"
        revision = basis.get("revision")
        if revision is None:
            unrecorded["revision"] = str(basis.get("revision_source") or "not_resolved")
        quantization = basis.get("quantization")
        unrecorded["weights_sha256"] = "hub_identified_by_revision"
    if dtype is None:
        unrecorded["dtype"] = DTYPE_UNRECORDED
    if quantization is None:
        unrecorded["quantization"] = QUANTIZATION_UNRECORDED
    return {
        "repo_id": repo_id,
        "revision": revision,
        "quantization": quantization,
        "dtype": dtype,
        "origin": origin,
        "weights_sha256": weights_sha256,
        "base": base,
        "commits_since_load": fact.commits_since_load,
        "loaded_at": loaded_at(),
        "unrecorded": unrecorded,
    }


def base_served_name(loaded: Any = None) -> Optional[str]:
    """The base's served name, ignoring overlays: the identity name, else the row name."""
    loaded = _current_loaded() if loaded is None else loaded
    if loaded is None:
        return None
    identity = identity_of(loaded)
    return identity.name if identity is not None else loaded.model_name


def served_name(loaded: Any = None) -> Optional[str]:
    """The name `/v1` reports for the resident model, overlays applied (last registered wins)."""
    base = base_served_name(loaded)
    if base is None:
        return None
    with _lock:
        overlays = list(_overlays)
    for overlay in reversed(overlays):
        name = overlay()
        if name:
            return name
    return base


def register_served_name_overlay(fn: Callable[[], Optional[str]]) -> None:
    """Register a function that may replace the served name (returns None to decline)."""
    with _lock:
        if fn not in _overlays:
            _overlays.append(fn)


def served_name_overlays() -> tuple[Callable[[], Optional[str]], ...]:
    """The registered overlays, for live-registry reachability tests."""
    with _lock:
        return tuple(_overlays)


def matches_resident(requested: str, loaded: Any = None) -> bool:
    """Whether a `/v1` request naming `requested` means the resident model.

    True for the served name (overlays applied) and for the bare base name, so a client
    naming the base keeps working while an adapter is applied (033 D12). `loaded` defaults to
    the singleton's resident; callers holding their own state object pass it.
    """
    if not requested:
        return False
    return requested in {served_name(loaded), base_served_name(loaded)} - {None}


def base_epoch() -> int:
    """A counter that advances each time the resident parameter set is replaced."""
    with _lock:
        return _epoch


def advance_base_epoch(reason: str) -> int:
    """Advance the base epoch. Called at the replacement chokepoints only."""
    global _epoch
    with _lock:
        _epoch += 1
        value = _epoch
    logger.info("weights_base_epoch_advanced", epoch=value, reason=reason)
    return value


def register_on_base_replaced(callback: Callable[[str], object]) -> None:
    """Register a callback run inside every base replacement, before the first write."""
    with _lock:
        if callback not in _base_replaced:
            _base_replaced.append(callback)


def base_replaced_callbacks() -> tuple[Callable[[str], object], ...]:
    """The registered callbacks, for live-registry reachability tests."""
    with _lock:
        return tuple(_base_replaced)


def fire_base_replaced(reason: str) -> None:
    """Run every base-replaced callback. A raising callback propagates: the caller aborts
    before its first write, so the state is unchanged."""
    for callback in base_replaced_callbacks():
        callback(reason)


def begin_base_replacement(reason: str) -> int:
    """What every chokepoint calls BEFORE it moves, frees or overwrites the resident weights:
    advance the base epoch, then run the base-replaced callbacks. Returns the new epoch.

    The epoch moves first, so anything that observes a callback's effect (033's adapter
    dropped) also sees the new epoch. If a callback raises, the replacement aborts with the
    weights untouched; the epoch has still moved, which only makes a concurrent comparison
    refuse — conservative, never a mislabel. Call it with no `LoadedModelState` lock held.
    """
    epoch = advance_base_epoch(reason)
    fire_base_replaced(reason)
    return epoch


@contextmanager
def covered_base_replacement(
    reason: str, chokepoints: Iterable[tuple[str, int]]
) -> Iterator[int]:
    """One replacement made of several chokepoint calls (032's full reload: an unload then a
    load). The epoch advances and the callbacks run ONCE, here, before the caller's first
    write; inside the scope each expected chokepoint call — `("model_unload", id)` from
    `LoadedModelState.clear`, `("model_load", id)` from `.set` — does neither, ONCE. A raising
    callback raises before the scope opens, so the caller aborts with nothing changed.

    Scoped by call, not process-wide: a chokepoint for any other model, or a second call for a
    covered one (another operation's unload inside the scope), still advances and still runs
    the callbacks. Not reentrant; the refusal comes before any side effect. The cover is
    removed when the scope exits, however it exits."""
    global _covered, _covered_reason
    with _lock:
        if _covered is not None:
            raise RuntimeError("covered_base_replacement is not reentrant")
        # Reserved, covering nothing yet: chokepoints inside the callbacks still advance.
        _covered, _covered_reason = set(), reason
    try:
        epoch = begin_base_replacement(reason)
        with _lock:
            _covered = {(str(r), int(m)) for r, m in chokepoints}
        yield epoch
    finally:
        with _lock:
            _covered = _covered_reason = None


def begin_chokepoint_replacement(reason: str, model_id: Optional[int]) -> int:
    """What `LoadedModelState.set` and `.clear` call: `begin_base_replacement`, unless an open
    `covered_base_replacement` expects exactly this call and has not yet seen it (then the call
    consumes the cover and does nothing: the scope already advanced and ran the callbacks)."""
    with _lock:
        key = (reason, model_id)
        covered = False
        if _covered is not None and key in _covered:
            _covered.discard(key)
            covered = True
        by, epoch = _covered_reason, _epoch
    if covered:
        logger.info("weights_base_replacement_covered", reason=reason, by=by, model_id=model_id)
        return epoch
    return begin_base_replacement(reason)
