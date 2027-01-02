"""Mounted J-Lens lenses: the in-process registry, placement, uses and unmount (ENH-016 046 FR-046.14 to FR-046.17;
FTDD §6.4, FTID §3.6).

**The registry.** ``_MOUNTED`` holds one ``MountedLens`` per mounted lens: the host copy (the verified bytes, loaded
at mount, PD-046-T8), the layers placed on cards, the owners of each placed layer and the uses. A ``threading.Lock``
guards it: hooks (047) read placed tensors from worker threads.

**Placement** (D15, FR-046.15) is lazy and reference-counted by ``Owner``. ``place_layers`` re-checks the file, projects
each new layer's bytes on the card that holds that layer, checks EVERY card first (``card_room``), and only then
copies; a failure part-way releases what the call placed. A layer is freed when its last owner releases it.

**Uses** are what an agent's unmount must not cut under: ``watch`` and ``profile`` owners (047, 048), and uses
registered without a placement (048's profiles in the unembedding basis). ``readout`` and ``mount_all`` owners are not
uses.

**Callbacks** (IC-046-13), synchronous, in registration order, each guarded: ``on_unmount(lens_id, lens_sha256,
reason)`` and ``on_lens_changed(lens_id, lens_sha256)``. 047 and 048 register theirs at import.

Mount order (FR-046.14; the ordering test fails each step in turn): engine, resident model, file re-hash, identity
and shape, D46 base weights, host copy, SEMANTIC and ROUND_TRIP, the mount fact, then (``place_all``) placement.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Literal, NamedTuple, Optional

import torch

from miserver.core import next_tools
from miserver.core.errors import (
    InsufficientMemoryError,
    JLensEngineUnsupportedError,
    JLensIdentityMismatchError,
    JLensInUseError,
    JLensLayerNotFittedError,
    JLensNotBaseWeightsError,
    JLensNotMountedError,
    JLensSha256MismatchError,
    JLensValidationFailedError,
    JLensRecipeUnsupportedError,
    ModelNotResidentError,
)
from miserver.core.logging import get_logger

logger = get_logger("miserver.jlens")


class Owner(NamedTuple):
    """Who holds a placed layer or a use (IC-046-12). 047: ``Owner("watch", watchlist_id)``; 048:
    ``Owner("profile", profile_id)``."""

    kind: Literal["watch", "profile", "readout", "mount_all"]
    id: str


USE_KINDS = ("watch", "profile")


@dataclass
class MountedLens:
    lens_id: str
    sha256: str
    slug: str
    size: int
    mtime_ns: int
    fitted: list[int]
    host: dict[int, torch.Tensor]
    fact: dict[str, Any]
    placed: dict[int, torch.Tensor] = field(default_factory=dict)
    owners: dict[int, set[Owner]] = field(default_factory=dict)
    uses: set[Owner] = field(default_factory=set)
    registered_uses: set[Owner] = field(default_factory=set)
    stale: bool = False
    stale_reason: Optional[str] = None
    mounted_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def placed_bytes_by_device(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for layer, tensor in sorted(self.placed.items()):
            entry = out.setdefault(str(tensor.device), {"layers": [], "bytes": 0})
            entry["layers"].append(layer)
            entry["bytes"] += tensor.numel() * tensor.element_size()
        return out


_LOCK = threading.RLock()
_MOUNTED: dict[str, MountedLens] = {}
_ON_UNMOUNT: list[Callable[[str, str, str], None]] = []
_ON_LENS_CHANGED: list[Callable[[str, str], None]] = []


# --- registries -----------------------------------------------------------------------------------------------


def register_on_unmount(cb: Callable[[str, str, str], None]) -> None:
    with _LOCK:
        if cb not in _ON_UNMOUNT:
            _ON_UNMOUNT.append(cb)


def unmount_callbacks() -> tuple[Callable[[str, str, str], None], ...]:
    with _LOCK:
        return tuple(_ON_UNMOUNT)


def register_on_lens_changed(cb: Callable[[str, str], None]) -> None:
    with _LOCK:
        if cb not in _ON_LENS_CHANGED:
            _ON_LENS_CHANGED.append(cb)


def lens_changed_callbacks() -> tuple[Callable[[str, str], None], ...]:
    with _LOCK:
        return tuple(_ON_LENS_CHANGED)


def _guarded(cb: Callable[..., Any], *args: Any) -> Optional[str]:
    try:
        cb(*args)
        return None
    except Exception:  # noqa: BLE001 - one failing consumer never blocks the cascade
        name = getattr(cb, "__qualname__", repr(cb))
        logger.error("jlens_callback_failed", callback=name, lens_id=args[0] if args else None, exc_info=True)
        return name


# --- reads ----------------------------------------------------------------------------------------------------


def get(lens_id: str) -> Optional[MountedLens]:
    with _LOCK:
        return _MOUNTED.get(lens_id)


def require(lens_id: str) -> MountedLens:
    lens = get(lens_id)
    if lens is None:
        raise JLensNotMountedError("The lens is not mounted.", details={"lens_id": lens_id})
    return lens


def any_mounted() -> bool:
    with _LOCK:
        return bool(_MOUNTED)


def mounted() -> list[MountedLens]:
    with _LOCK:
        return list(_MOUNTED.values())


def mounted_not_stale() -> list[MountedLens]:
    with _LOCK:
        return [m for m in _MOUNTED.values() if not m.stale]


def by_sha(sha256: str) -> Optional[MountedLens]:
    with _LOCK:
        return next((m for m in _MOUNTED.values() if m.sha256 == sha256), None)


def uses(lens_id: str) -> list[Owner]:
    lens = get(lens_id)
    if lens is None:
        return []
    with _LOCK:
        return sorted(lens.uses | lens.registered_uses)


def placed_count(lens_id: Optional[str] = None) -> int:
    with _LOCK:
        lenses = [_MOUNTED[lens_id]] if lens_id in _MOUNTED else ([] if lens_id else list(_MOUNTED.values()))
        return sum(len(m.placed) for m in lenses)


def host_matrix(lens_sha256: str, layer: int) -> torch.Tensor:
    """The verified host copy of ``J[layer]`` of the MOUNTED lens whose shipped SHA-256 is ``lens_sha256`` (046
    FR-046.15a, IC-046-21; built in 048 beside its only caller, ``jlens_directions.recompute``, R1).

    Resolved by SHA-256, never by slug (M35). The file is re-checked first (M44): a changed file unmounts the lens and
    raises, as a placement does. CPU, the file's dtype, read-only: no owner, no placement, nothing copied to a card.
    """
    lens = by_sha(lens_sha256)
    if lens is None:
        raise JLensNotMountedError(
            "No mounted lens has this SHA-256; mount it first.",
            details={"lens_sha256": lens_sha256, "layer": int(layer)},
        )
    if int(layer) not in lens.host:
        raise JLensLayerNotFittedError(
            "The lens has no matrix for this layer.", details={"layers": [int(layer)], "fitted": lens.fitted}
        )
    if not _file_ok(lens):
        changed_in_thread(lens.lens_id)
        raise JLensNotMountedError(
            "The lens file changed on disk; the lens was unmounted.",
            details={"lens_id": lens.lens_id, "lens_sha256": lens_sha256, "reason": "lens_changed"},
        )
    return lens.host[int(layer)]


# --- placement ------------------------------------------------------------------------------------------------


def _resident_model() -> Any:
    from miserver.ml.model_loader import LoadedModelState

    current = LoadedModelState().current
    return getattr(current, "model", None)


def _layer_device(model: Any, layer: int) -> Any:
    from miserver.ml.layer_resolution import layer_device

    return layer_device(model, layer)


def _file_ok(lens: MountedLens) -> bool:
    from miserver.services import jlens_store

    same, moved = jlens_store.file_unchanged(lens.sha256, lens.slug, lens.size, lens.mtime_ns)
    if same and moved is not None:
        lens.size, lens.mtime_ns = moved
    return same


def place_layers(lens_id: str, layers: Iterable[int], owner: Owner) -> dict[int, torch.Tensor]:
    """Place `layers` for `owner`: re-check the file, room-check every card first, then copy (FR-046.15)."""
    from miserver.services import card_room

    lens = require(lens_id)
    wanted = sorted({int(x) for x in layers})
    unfitted = [x for x in wanted if x not in lens.host]
    if unfitted:
        raise JLensLayerNotFittedError(
            "The lens has no matrix for these layers.", details={"layers": unfitted, "fitted": lens.fitted}
        )
    if not _file_ok(lens):
        changed_in_thread(lens_id)
        raise JLensNotMountedError(
            "The lens file changed on disk; the lens was unmounted.", details={"lens_id": lens_id,
                                                                               "reason": "lens_changed"}
        )
    model = _resident_model()
    with _LOCK:
        new = [x for x in wanted if x not in lens.placed]
        by_device: dict[str, tuple[Any, int]] = {}
        for x in new:
            device = _layer_device(model, x)
            t = lens.host[x]
            prev = by_device.get(str(device), (device, 0))
            by_device[str(device)] = (device, prev[1] + t.numel() * t.element_size())
        for device, need in by_device.values():  # EVERY card first, before any copy (M18)
            if getattr(device, "type", str(device)) != "cpu" and str(device) != "cpu":
                try:
                    card_room.refuse_without_room(
                        model, device, int(need / (1024 * 1024)) + 1, f"J-Lens layers {new}",
                    )
                except InsufficientMemoryError as exc:  # 046 12.1: another lens on the card is the agent's lever
                    raise InsufficientMemoryError(exc.message, exc.details,
                                                  next_tool=next_tools.UNMOUNT_JLENS_LENS) from exc
        placed_now: list[int] = []
        try:
            for x in new:
                lens.placed[x] = lens.host[x].to(_layer_device(model, x))
                placed_now.append(x)
        except Exception:
            for x in placed_now:
                lens.placed.pop(x, None)
            raise
        for x in wanted:
            lens.owners.setdefault(x, set()).add(owner)
        if owner.kind in USE_KINDS:
            lens.uses.add(owner)
        return {x: lens.placed[x] for x in wanted}


def release_layers(lens_id: str, owner: Owner, layers: Optional[Iterable[int]] = None) -> None:
    """Remove `owner` from `layers` (all when None); a layer with no owner left is freed (M21)."""
    lens = get(lens_id)
    if lens is None:
        return
    with _LOCK:
        targets = list(lens.owners) if layers is None else [int(x) for x in layers]
        for x in targets:
            holders = lens.owners.get(x)
            if holders is None:
                continue
            holders.discard(owner)
            if not holders:
                lens.owners.pop(x, None)
                lens.placed.pop(x, None)
        if owner.kind in USE_KINDS and not any(owner in h for h in lens.owners.values()):
            lens.uses.discard(owner)


def register_use(lens_id: str, owner: Owner) -> None:
    """A use that places nothing (048's unembedding-basis profiles) still holds the lens."""
    lens = require(lens_id)
    with _LOCK:
        lens.registered_uses.add(owner)


def release_use(lens_id: str, owner: Owner) -> None:
    lens = get(lens_id)
    if lens is None:
        return
    with _LOCK:
        lens.registered_uses.discard(owner)
        lens.uses.discard(owner)


# --- mount (FR-046.14) ----------------------------------------------------------------------------------------

#: FR-046.14's order. `mount` runs the steps by NAME, in this order, so the ordering test can fail each in turn
#: (FTID §7); moving SEMANTIC after the mount fact turns that test red.
MOUNT_ORDER: tuple[str, ...] = (
    "_step_engine", "_step_resident", "_step_file", "_step_recipe", "_step_identity", "_step_base_weights", "_step_host_copy",
    "_step_semantic", "_step_fact", "_step_placement",
)


@dataclass
class MountContext:
    row: Any
    inference: Any
    place_all: bool
    loaded: Any = None
    identity_check: Optional[dict[str, Any]] = None
    host: dict[int, torch.Tensor] = field(default_factory=dict)
    fact: Optional[dict[str, Any]] = None
    recipe: Optional[dict[str, Any]] = None


def _state() -> Any:
    from miserver.ml.model_loader import LoadedModelState

    return LoadedModelState()


def lens_model_names(row: Any) -> set[str]:
    """The names a lens gives its model: `config.yaml`'s `model` and the recorded identity's `repo_id`."""
    names = {row.model_id, (row.identity or {}).get("repo_id") if isinstance(row.identity, dict) else None}
    return {str(n) for n in names if n}


def resident_names(loaded: Any) -> set[str]:
    from miserver.services import resident_identity

    basis = resident_identity.identity_basis(loaded) or {}
    names = {basis.get("repo_id"), getattr(loaded, "model_name", None), resident_identity.base_served_name(loaded)}
    return {str(n) for n in names if n}


def require_resident_for(row: Any) -> Any:
    """The resident model when it is the lens's model; else `MODEL_NOT_RESIDENT` (409; miWorkbench relays it as
    `model_not_resident`). Never loads or swaps a model."""
    state = _state()
    loaded = state.current
    if loaded is None or state.is_unloading:
        raise ModelNotResidentError("The lens's model is not the resident model; load it first.",
                                    details={"lens_id": row.id, "lens_model": sorted(lens_model_names(row)),
                                             "resident": None})
    wanted = lens_model_names(row)
    if not wanted or not (wanted & resident_names(loaded)):
        raise ModelNotResidentError("The lens's model is not the resident model; load it first.",
                                    details={"lens_id": row.id, "lens_model": sorted(wanted),
                                             "resident": getattr(loaded, "model_name", None)})
    if not getattr(loaded, "supports_hooks", True):
        raise JLensEngineUnsupportedError("The resident engine exposes no module tree to read a lens through.",
                                          details={"engine": getattr(loaded, "engine", None)})
    return loaded


async def _step_engine(session: Any, ctx: MountContext) -> None:
    loaded = _state().current
    if loaded is not None and not loaded.supports_hooks:
        raise JLensEngineUnsupportedError("The resident engine exposes no module tree to read a lens through.",
                                          details={"engine": getattr(loaded, "engine", None)})


async def _step_resident(session: Any, ctx: MountContext) -> None:
    ctx.loaded = require_resident_for(ctx.row)


async def _step_file(session: Any, ctx: MountContext) -> None:
    from miserver.services import jlens_store

    if ctx.row.import_status != "imported" or not ctx.row.lens_sha256:
        raise JLensValidationFailedError("The lens has not finished importing.",
                                         details={"class": "IMPORT", "import_status": ctx.row.import_status})
    if not await jlens_store.recheck(session, ctx.row):
        raise JLensSha256MismatchError("The lens file changed on disk; it was not mounted.",
                                       details={"expected": ctx.row.lens_sha256, "reason": "file_changed"})


#: ENH-018 049 (FR-049.19): the fit aggregations whose lens miServer mounts.
MOUNTABLE_AGGREGATIONS: frozenset[str] = frozenset({"mean", "median"})


def recipe_aggregation(config: dict[str, Any]) -> dict[str, Any]:
    """``{aggregation, aggregation_defaulted}`` from the lens's stored raw ``config.yaml`` (T12: the parsed mirror
    defaults ``aggregation`` to ``mean`` and hides absence). Refuses ``JLENS_RECIPE_UNSUPPORTED`` for any other value."""
    recipe = config.get("recipe") if isinstance(config.get("recipe"), dict) else {}
    value = recipe.get("aggregation", config.get("aggregation"))
    if value is None:
        return {"aggregation": "mean", "aggregation_defaulted": True}
    if not isinstance(value, str) or value not in MOUNTABLE_AGGREGATIONS:
        raise JLensRecipeUnsupportedError(
            "The lens was fitted with an aggregation miServer does not mount.",
            details={"aggregation": value, "mountable": sorted(MOUNTABLE_AGGREGATIONS)})
    return {"aggregation": value, "aggregation_defaulted": False}


async def _step_recipe(session: Any, ctx: MountContext) -> None:
    """FR-049.19: read the stored raw recipe; `mean` and `median` mount, another value refuses, an absent one mounts
    with `aggregation_defaulted` in the mount report (`mount_fact.recipe`)."""
    from miserver.services import jlens_store

    ctx.recipe = recipe_aggregation(jlens_store.read_config(jlens_store.lens_dir(ctx.row.lens_sha256)))


async def _step_identity(session: Any, ctx: MountContext) -> None:
    from miserver.ml.layer_resolution import get_layer_count, text_hidden_size
    from miserver.services import jlens_identity, resident_identity

    check = jlens_identity.compare(ctx.row.identity, resident_identity.served_identity(ctx.loaded))
    if check.result == "stale":
        raise JLensIdentityMismatchError("The lens was fitted on weights other than the served ones.",
                                         details={"mismatches": check.mismatches})
    model = ctx.loaded.model
    d_model = text_hidden_size(getattr(model, "config", None))
    n_layers = get_layer_count(model)
    fitted = [int(x) for x in (ctx.row.fitted_layers or [])]
    if (d_model is not None and ctx.row.d_model is not None and int(d_model) != int(ctx.row.d_model)) or any(
            x < 0 or x >= n_layers for x in fitted):
        raise JLensIdentityMismatchError("The lens's shape does not fit the served model.",
                                         details={"reason": "shape", "lens_d_model": ctx.row.d_model,
                                                  "model_d_model": d_model, "fitted": fitted,
                                                  "model_layers": n_layers})
    ctx.identity_check = check.to_json()


async def _step_base_weights(session: Any, ctx: MountContext) -> None:
    from miserver.services import jlens_identity, resident_identity

    reason = jlens_identity.not_base_reason(ctx.row.identity, resident_identity.served_weights(ctx.loaded))
    if reason is not None:
        raise JLensNotBaseWeightsError("The served weights are not the base the lens was fitted on.", details=reason)


async def _step_host_copy(session: Any, ctx: MountContext) -> None:
    import asyncio

    from miserver.services import jlens_store
    from miserver.services import jlens_validation as jv

    row = ctx.row
    fitted = [int(x) for x in (row.fitted_layers or [])]
    bound = jv.envelope_bound(int(row.d_model or 1), max(len(fitted), 1), jv.element_bytes(row.file_dtype))
    loaded = await asyncio.to_thread(jlens_store.load_verified, jlens_store.lens_file(row), row.lens_sha256,
                                     bound=bound)
    layers, why = jv.layer_matrices(loaded.payload)
    if layers is None:
        raise JLensValidationFailedError("The lens file no longer reads as a lens.",
                                         details={"class": "STRUCTURAL", "detail": {"reason": why}})
    ctx.host = {int(k): v for k, v in layers.items()}


async def _step_semantic(session: Any, ctx: MountContext) -> None:
    from miserver.services import jlens_readout, resident_identity
    from miserver.services import jlens_validation as jv

    row, loaded = ctx.row, ctx.loaded
    repo_id = (resident_identity.served_identity(loaded) or {}).get("repo_id")
    case = jv.semantic_case_for(jlens_readout.readout_cases(), repo_id)  # informational since v2
    cases = jlens_readout.readout_cases()
    acceptance, semantic, trip = await ctx.inference.run_model_work(lambda: jlens_readout.mount_checks(
        loaded.model, loaded.tokenizer, ctx.host, case, model_name=repo_id,
        acceptance=(cases or {}).get("acceptance")))
    report = dict(row.validation or jv.empty_report())
    report["ACCEPTANCE"], report["SEMANTIC"], report["ROUND_TRIP"] = (acceptance.to_json(), semantic.to_json(),
                                                                      trip.to_json())
    row.validation = report
    await session.commit()
    if not jv.passed_for_mount(report):
        failed = next((name for name in jv.DECIDING_CLASSES if (report.get(name) or {}).get("status") != "pass"), None)
        raise JLensValidationFailedError(f"The lens did not pass {failed}; it was not mounted.",
                                         details={"class": failed, "detail": report.get(failed)})


async def _step_fact(session: Any, ctx: MountContext) -> None:
    from miserver.services import jlens_stale

    row = ctx.row
    ctx.fact = jlens_stale.fact_now(ctx.identity_check)
    if ctx.recipe is not None:
        ctx.fact["recipe"] = dict(ctx.recipe)
    add_mounted(MountedLens(
        lens_id=row.id, sha256=row.lens_sha256, slug=row.slug, size=int(row.size_bytes or 0),
        mtime_ns=int(row.file_mtime_ns or 0), fitted=sorted(ctx.host), host=ctx.host, fact=ctx.fact,
    ))
    row.mounted, row.mount_fact = True, ctx.fact
    row.mounted_at = datetime.now(timezone.utc)
    row.stale, row.stale_reason, row.stale_since = False, None, None
    await session.commit()
    _emit(row.id, mounted=True, stale=False)


async def _step_placement(session: Any, ctx: MountContext) -> None:
    if not ctx.place_all:
        return
    import asyncio

    fresh = ctx.fact is not None  # this call mounted the lens: a refused placement undoes the mount
    try:
        await asyncio.to_thread(place_layers, ctx.row.id, require(ctx.row.id).fitted, Owner("mount_all", ctx.row.id))
    except Exception:
        if fresh:
            await unmount(session, ctx.row.id, reason="mount_failed")
        raise


async def mount(session: Any, inference: Any, lens_id: str, *, place_all: bool = False) -> Any:
    """FR-046.14, in `MOUNT_ORDER`. An already-mounted lens answers as it stands (`place_all` places then)."""
    from miserver.services import jlens_store

    row = await jlens_store.get_row(session, lens_id)
    ctx = MountContext(row=row, inference=inference, place_all=place_all)
    if get(lens_id) is not None:
        await _step_placement(session, ctx)
        return row
    for name in MOUNT_ORDER:
        await globals()[name](session, ctx)
    logger.info("jlens_mounted", lens_id=row.id, sha=(row.lens_sha256 or "")[:12], layers=len(ctx.host),
                place_all=place_all, identity=(ctx.identity_check or {}).get("result"))
    return row


# --- registry writes ------------------------------------------------------------------------------------------


def add_mounted(lens: MountedLens) -> None:
    with _LOCK:
        _MOUNTED[lens.lens_id] = lens


def mark_stale(lens_id: str, reason: str) -> bool:
    """Memory side of a stale transition; True when this call made the transition (sticky)."""
    lens = get(lens_id)
    if lens is None:
        return False
    with _LOCK:
        if lens.stale:
            return False
        lens.stale, lens.stale_reason = True, reason
        return True


def unmount_memory(lens_id: str, reason: str, *, agent: bool = False) -> Optional[list[str]]:
    """The in-memory unmount: an agent under uses is refused `JLENS_IN_USE`; else every unmount callback once with
    `(lens_id, lens_sha256, reason)`, then every placed layer and the host copy released. Returns the uses stopped,
    or None when the lens was not mounted."""
    lens = get(lens_id)
    if lens is None:
        return None
    current = uses(lens_id)
    if agent and current:
        raise JLensInUseError(
            "The lens has uses; an agent may not unmount it under them.",
            details={"lens_id": lens_id, "uses": [f"{u.kind}:{u.id}" for u in current]},
        )
    for cb in unmount_callbacks():  # outside the lock: a callback may release layers
        _guarded(cb, lens_id, lens.sha256, reason)
    with _LOCK:
        _MOUNTED.pop(lens_id, None)
        lens.placed.clear()
        lens.owners.clear()
        lens.host.clear()
    logger.info("jlens_unmounted", lens_id=lens_id, sha=lens.sha256[:12], reason=reason, uses=len(current))
    return [f"{u.kind}:{u.id}" for u in current]


async def unmount(session: Any, lens_id: str, *, reason: str, agent: bool = False) -> list[str]:
    """FR-046.16: the in-memory unmount, then the row (`mounted = false`) and `jlens:changed`."""
    stopped = unmount_memory(lens_id, reason, agent=agent)
    if stopped is None:
        raise JLensNotMountedError("The lens is not mounted.", details={"lens_id": lens_id})
    await _persist_unmounted(session, lens_id)
    _emit(lens_id, mounted=False, stale=False)
    return stopped


async def _persist_unmounted(session: Any, lens_id: str) -> None:
    from miserver.db.models.jlens_lens import JLensLens

    if session is None:
        from miserver.db import base

        async with base.async_session_factory() as own:
            await _persist_unmounted(own, lens_id)
        return
    row = await session.get(JLensLens, lens_id)
    if row is not None:
        row.mounted, row.mount_fact, row.mounted_at = False, None, None
        row.stale, row.stale_reason, row.stale_since = False, None, None
        await session.commit()


def _emit(lens_id: str, *, mounted: bool, stale: bool) -> None:
    try:
        from miserver.sockets.progress import emit_jlens_changed

        emit_jlens_changed(lens_id, mounted=mounted, stale=stale)
    except Exception:  # noqa: BLE001 - a socket that cannot emit never fails a state change
        logger.warning("jlens_emit_failed", lens_id=lens_id, exc_info=True)


def _fire_lens_changed(lens_id: str, sha256: str) -> None:
    for cb in lens_changed_callbacks():
        _guarded(cb, lens_id, sha256)


async def lens_changed(lens_id: str) -> None:
    """FR-046.7 cascade after the store voided the row: the lens-changed callbacks, then the operator-path unmount
    with `reason = "lens_changed"` (PD-046-1)."""
    lens = get(lens_id)
    if lens is None:
        return
    _fire_lens_changed(lens_id, lens.sha256)
    if unmount_memory(lens_id, "lens_changed") is not None:
        await _persist_unmounted(None, lens_id)
        _emit(lens_id, mounted=False, stale=False)


def changed_in_thread(lens_id: str) -> None:
    """A placement found the file changed (possibly in a worker thread): the memory cascade now, the row's void and
    override ends on the event loop (`jlens_store.persist_file_changed`)."""
    lens = get(lens_id)
    if lens is None:
        return
    sha = lens.sha256
    _fire_lens_changed(lens_id, sha)
    unmount_memory(lens_id, "lens_changed")

    async def _persist() -> None:
        from miserver.db import base
        from miserver.services import jlens_store

        async with base.async_session_factory() as session:
            await jlens_store.persist_file_changed(session, lens_id, sha)
        await _persist_unmounted(None, lens_id)
        _emit(lens_id, mounted=False, stale=False)

    _schedule(_persist())


_PENDING: set[Any] = set()
_LOOP: Optional[Any] = None


def bind_loop(loop: Any) -> None:
    """The event loop a worker thread hands row writes to (startup binds it)."""
    global _LOOP
    _LOOP = loop


def _schedule(coro: Any) -> None:
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        task = loop.create_task(coro)
        _PENDING.add(task)
        task.add_done_callback(_PENDING.discard)
    elif _LOOP is not None and _LOOP.is_running():
        asyncio.run_coroutine_threadsafe(coro, _LOOP)
    else:
        asyncio.run(coro)


async def settle() -> None:
    """Await row writes a placement scheduled (tests; the status route)."""
    import asyncio

    while _PENDING:
        await asyncio.gather(*list(_PENDING), return_exceptions=True)


def reset_for_tests() -> None:
    with _LOCK:
        _MOUNTED.clear()
