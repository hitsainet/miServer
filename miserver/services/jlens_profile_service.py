"""J-Lens intervention profiles: store, import, activation and coexistence (ENH-016 048).

P1 (coexistence) lands the shared pieces first:
- `COEXISTENCE_LOCK` (IC-048-12): one module `asyncio.Lock` held by a J-Lens activation from its checks to its claim,
  and by `ProfileService.activate_profile` from its J-Lens check to `set_active`, so neither can interleave between
  the other's check and write. `profile_service` imports this module inside the function body (no import cycle).
- `live_jlens_layers(session)`: the live J-Lens claims by layer, read from `circuit_layer_claims` (the database is
  authoritative for a hold that is mid-activation; the runtime is for per-request checks).
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import sqlalchemy as sa

from miserver.db.models.circuit_layer_claim import CircuitLayerClaim

#: IC-048-12. Never held across a model forward pass.
COEXISTENCE_LOCK = asyncio.Lock()


async def live_jlens_layers(session: Any) -> dict[int, tuple[str, Optional[str]]]:
    """{layer: (profile_id, name)} for every live J-Lens claim."""
    from miserver.db.models.jlens_profile import JLensProfile

    rows = (
        await session.execute(
            sa.select(CircuitLayerClaim.layer, CircuitLayerClaim.jlens_profile_id, JLensProfile.name)
            .join(JLensProfile, JLensProfile.id == CircuitLayerClaim.jlens_profile_id, isouter=True)
            .where(
                CircuitLayerClaim.owner_kind == "jlens_profile",
                CircuitLayerClaim.released_at.is_(None),
            )
        )
    ).all()
    return {int(layer): (pid, name) for layer, pid, name in rows}


# =============================================================================
# P2 (tasks 2.1, 2.2, 2.5, 2.6): the store, import, the layer budget and delete.
#
# Import invariants (FR-048.1, IC-048-6, IC-048-10):
# - every refusal happens BEFORE anything is written: no row and no file on any refusal;
# - the document is stored as a file `<JLENS_ROOT>/profiles/<jp_id>.json` (canonical JSON of the received document);
#   the row holds its SHA-256 and never a vector;
# - a re-import of the same `document_sha256` answers the existing profile (idempotent), never a second row;
# - the file is written first and removed again when the row write fails.
# =============================================================================

import hashlib  # noqa: E402
import json  # noqa: E402
import secrets  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

from pydantic import ValidationError as _PydValidationError  # noqa: E402

from miserver.core import next_tools  # noqa: E402
from miserver.core.errors import (  # noqa: E402
    InvalidParameterError,
    JLensLayerBudgetError,
    JLensNotFoundError,
    JLensNotMountedError,
    JLensProfileNotFoundError,
    JLensSha256MismatchError,
    JLensSwapDirectionsTooSimilarError,
    ModelNotResidentError,
    ValidationError,
)
from miserver.core.logging import get_logger  # noqa: E402

logger = get_logger("miserver.jlens")

PROFILES_DIR = "profiles"

#: The served primitives (FR-048.2), in miWorkbench's spelling. The import allow-list lives here; the arithmetic is
#: `jlens_primitives.apply` (lane C, task 2.3), which dispatches exhaustively over the same four.
SERVED_PRIMITIVES: tuple[str, ...] = ("additive", "projective_ablation", "clamp", "coordinate_swap")
#: Named in the refusal as out of scope (BRD §8).
OUT_OF_SCOPE_PRIMITIVES: tuple[str, ...] = ("dynamic_topk_ablation",)
#: miWorkbench's `MAX_SWAP_COSINE` (`jlens_intervention.py:146`): a swap pair closer than this is refused at import.
MAX_SWAP_COSINE = 0.99


def refuse_unsupported_primitive(primitive: str) -> None:
    """FR-048.1: the import-time allow-list check (NC: drop the `dynamic_topk_ablation` branch)."""
    from miserver.core.errors import JLensPrimitiveUnsupportedError

    details = {"primitive": primitive, "served": list(SERVED_PRIMITIVES),
               "out_of_scope": list(OUT_OF_SCOPE_PRIMITIVES)}
    if primitive in OUT_OF_SCOPE_PRIMITIVES:
        raise JLensPrimitiveUnsupportedError(
            f"Primitive '{primitive}' is out of scope for served profiles; miServer serves {list(SERVED_PRIMITIVES)}.",
            details=details,
        )
    if primitive not in SERVED_PRIMITIVES:
        raise JLensPrimitiveUnsupportedError(
            f"Primitive '{primitive}' is not served; miServer serves {list(SERVED_PRIMITIVES)}.", details=details,
        )


def new_profile_id() -> str:
    return "jp_" + secrets.token_hex(6)


def profiles_dir() -> Path:
    from miserver.services import jlens_store

    return jlens_store.root() / PROFILES_DIR


def canonical_bytes(document: dict[str, Any]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# --- the layer budget (FR-048.10, IC-048-9) -------------------------------------------------------------------


BUDGET_SOURCE_BAND = "workspace_band"
BUDGET_SOURCE_QUARTER = "quarter"


def workspace_band(lens_sha256: Optional[str], fitted: list[int]) -> Optional[dict[str, Any]]:
    """The lens's workspace band from its band report: the fitted layers `L` with `workspace_start <= L < motor_start`.

    None when the lens carries no report, the report has no boundaries (miWorkbench draws none), it is unreadable, or no
    fitted layer falls inside the band. Never a constant and never another model's figures (miWorkbench BR-002).
    """
    from miserver.services import jlens_store

    if not lens_sha256:
        return None
    path = jlens_store.lens_dir(lens_sha256) / jlens_store.BAND_REPORT_FILENAME
    if not path.is_file():
        return None
    try:
        bounds = json.loads(path.read_text(encoding="utf-8")).get("boundaries")
        start, motor = int(bounds["workspace_start"]), int(bounds["motor_start"])
    except Exception:  # noqa: BLE001 - an unreadable report is no band, said in the log, never a guess
        logger.warning("jlens_band_report_unreadable", lens_sha256=lens_sha256[:12])
        return None
    layers = sorted(int(x) for x in fitted if start <= int(x) < motor)
    if not layers:
        logger.warning("jlens_band_has_no_fitted_layer", lens_sha256=lens_sha256[:12], workspace_start=start,
                       motor_start=motor)
        return None
    return {"workspace_start": start, "motor_start": motor, "layers": layers}


def layer_budget(n_layers: int, band: Optional[dict[str, Any]] = None) -> int:
    """With a workspace band (ENH-016 B2): the number of fitted layers in it, the published method's swap band.
    Without one: `max(1, n_layers // 4)`, with `n_layers` the served model's own layer count. Never a model's name or a
    constant (D57)."""
    if band:
        return len(band["layers"])
    return max(1, int(n_layers) // 4)


def default_swap_layers(fitted: list[int], n_layers: int, band: Optional[dict[str, Any]] = None) -> list[int]:
    """The workspace band's fitted layers when the lens carries a band; else the deepest `max(1, n_layers // 4)`."""
    if band:
        return list(band["layers"])
    return sorted(sorted(int(x) for x in fitted)[-layer_budget(n_layers):])


def refuse_over_budget(requested: list[int], n_layers: int, *, acknowledged: bool, profile_id: str,
                       band: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """`JLENS_LAYER_BUDGET` unless acknowledged; returns the budget facts the answer echoes. Never caps silently."""
    budget = layer_budget(n_layers, band)
    source = BUDGET_SOURCE_BAND if band else BUDGET_SOURCE_QUARTER
    facts = {"requested": len(requested), "budget": budget, "acknowledged": bool(acknowledged),
             "n_layers": int(n_layers), "source": source}
    if band:
        facts["band"] = {"workspace_start": band["workspace_start"], "motor_start": band["motor_start"]}
    if len(requested) > budget and not acknowledged:
        why = (f"the lens's workspace band (layers {band['workspace_start']}-{band['motor_start'] - 1}) holds {budget} "
               "fitted layers" if band else f"the budget for this {n_layers}-layer model is {budget} (a quarter)")
        raise JLensLayerBudgetError(
            f"The profile wants {len(requested)} layers; {why}. "
            "Activate with acknowledge_layer_budget: true to go over it.",
            details={"profile_id": profile_id, **facts, "layers": sorted(requested)},
        )
    return facts


# --- import (FR-048.1) ----------------------------------------------------------------------------------------


def parse_document(document: Any) -> Any:
    """The mirror's validation refusal (422 `VALIDATION_ERROR`), naming each failing field."""
    from miserver.api.schemas.jlens_handoff import JLensInterventionProfileV1

    try:
        return JLensInterventionProfileV1.model_validate(document)
    except _PydValidationError as exc:
        errors = [{"field": ".".join(str(p) for p in e["loc"]) or "document", "message": e["msg"]}
                  for e in exc.errors()]
        raise ValidationError(
            "The intervention profile does not validate against miworkbench.jlens-intervention-profile/v1.",
            details={"errors": errors, "fields": [e["field"] for e in errors]},
        ) from None


def _unit(v: Any) -> Any:
    return v / v.norm()


def refuse_similar_swap(doc: Any) -> None:
    """A swap pair whose carried unit vectors have |cosine| > MAX_SWAP_COSINE, at any layer (FR-048.1)."""
    from miserver.services import jlens_directions as jd

    if doc.primitive != "coordinate_swap":
        return
    a = [d for d in doc.directions if d.role == "direction"]
    b = [d for d in doc.directions if d.role == "partner"]
    if len(a) != 1 or len(b) != 1:
        raise ValidationError(
            "A coordinate swap carries exactly one 'direction' and one 'partner' direction.",
            details={"fields": ["directions"], "roles": [d.role for d in doc.directions]},
        )
    for layer in doc.layers:
        if layer not in a[0].layers or layer not in b[0].layers:
            continue
        cos = float(_unit(jd.carried_at(a[0], layer)) @ _unit(jd.carried_at(b[0], layer)))
        if abs(cos) > MAX_SWAP_COSINE:
            raise JLensSwapDirectionsTooSimilarError(
                f"The swap pair '{a[0].token}' / '{b[0].token}' has |cosine| {abs(cos):.4f} at layer {layer}, above "
                f"{MAX_SWAP_COSINE}.",
                details={"tokens": [a[0].token, b[0].token], "layer": int(layer), "cosine": cos,
                         "max": MAX_SWAP_COSINE},
            )


def _all_layers(doc: Any) -> list[int]:
    return sorted({int(x) for x in doc.layers} | {int(x) for d in doc.directions for x in d.layers})


def refuse_layers(doc: Any, lens_row: Any, n_layers: Optional[int]) -> None:
    fitted = {int(x) for x in (lens_row.fitted_layers or [])}
    for layer in _all_layers(doc):
        if layer < 0 or (n_layers is not None and layer >= n_layers):
            raise InvalidParameterError(
                f"Layer {layer} is outside the served model's stack (0..{(n_layers or 0) - 1}).",
                details={"layer": layer, "n_layers": n_layers, "field": "layers"},
            )
        if fitted and layer not in fitted:
            raise InvalidParameterError(
                f"Layer {layer} is not one the lens fitted.",
                details={"layer": layer, "fitted": sorted(fitted), "field": "layers"},
            )


async def lens_for(session: Any, doc: Any) -> Any:
    from miserver.db.models.jlens_lens import JLensLens

    shipped = doc.lens.shipped_lens_sha256
    row = (await session.execute(sa.select(JLensLens).where(JLensLens.lens_sha256 == shipped))).scalars().first()
    if row is None:
        raise JLensNotFoundError(
            "No imported lens has the profile's shipped SHA-256; import the lens first.",
            details={"shipped_lens_sha256": shipped, "field": "lens.shipped_lens_sha256"},
        )
    if row.workbench_lens_sha256 and row.workbench_lens_sha256 != doc.lens.lens_sha256:
        raise JLensSha256MismatchError(
            "The profile's lens.lens_sha256 is not the local digest this lens was handed off with.",
            details={"profile_lens_sha256": doc.lens.lens_sha256,
                     "workbench_lens_sha256": row.workbench_lens_sha256, "lens_id": row.id,
                     "field": "lens.lens_sha256"},
        )
    return row


def resident_model_for(lens_row: Any) -> Any:
    """The lens's model when resident, else None (import stores `not_checked`; activation refuses)."""
    from miserver.services import jlens_mount

    try:
        return jlens_mount.require_resident_for(lens_row).model
    except (ModelNotResidentError, Exception) as exc:  # noqa: BLE001 - any absence is "not checked" at import
        logger.info("jlens_profile_direction_source_absent", lens_id=getattr(lens_row, "id", None),
                    reason=type(exc).__name__)
        return None


def _n_layers(model: Any) -> Optional[int]:
    if model is None:
        return None
    from miserver.ml.layer_resolution import get_layer_count

    return int(get_layer_count(model))


def direction_check_at_import(doc: Any, model: Any) -> str:
    """`pass` when every source is present and every direction meets the tolerance; `not_checked` when a source is
    absent (no resident model; a pull-back lens not mounted). A mismatch raises (nothing stored)."""
    from miserver.services import jlens_directions as jd

    if model is None:
        return "not_checked"
    try:
        jd.check(doc, model)
    except JLensNotMountedError:
        return "not_checked"
    return "pass"


async def import_(session: Any, document: Any, *, scope: Optional[str] = None) -> Any:
    """FR-048.1. Returns the stored `JLensProfile` row (the existing one on an idempotent re-import).

    `scope` (2026-12-19): `block_output` (the default) or `write`; stored on the row, not in the document. A re-import
    that names a scope sets it as `set_scope` would."""
    from miserver.db.models.jlens_profile import JLensProfile
    from miserver.ml.jlens_write_points import DEFAULT_SCOPE, refuse_write_scope
    from miserver.services import jlens_directions as jd

    doc = parse_document(document)
    refuse_unsupported_primitive(doc.primitive)
    if scope is not None:
        refuse_write_scope(doc.primitive, scope)
    jd.refuse_unknown_basis(doc)
    positions = jd.shape_check(doc)
    jd.verify_bytes(doc)
    lens_row = await lens_for(session, doc)
    refuse_similar_swap(doc)
    model = resident_model_for(lens_row)
    n_layers = _n_layers(model) or (int(lens_row.n_layers) if lens_row.n_layers else None)
    refuse_layers(doc, lens_row, n_layers)

    raw = canonical_bytes(document if isinstance(document, dict) else doc.model_dump(mode="json"))
    digest = hashlib.sha256(raw).hexdigest()
    existing = (await session.execute(
        sa.select(JLensProfile).where(JLensProfile.document_sha256 == digest))).scalars().first()
    if existing is not None:
        logger.info("jlens_profile_reimported", profile_id=existing.id, sha=digest[:12])
        if scope is not None and scope != existing.scope:
            return await set_scope(session, existing.id, scope)
        return existing

    check = direction_check_at_import(doc, model)
    pid = new_profile_id()
    directory = profiles_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pid}.json"
    path.write_bytes(raw)
    try:
        row = JLensProfile(
            id=pid, name=doc.profile_id, lens_id=lens_row.id, lens_sha256=doc.lens.shipped_lens_sha256,
            primitive=doc.primitive, direction_basis=doc.directions[0].direction_basis,
            clamp_basis=(doc.clamp.clamp_basis if doc.clamp is not None else None), positions=positions,
            scope=scope or DEFAULT_SCOPE,
            strength=doc.strength, layers=sorted(int(x) for x in doc.layers), layers_stated=True,
            tokens=[{"text": d.token, "token_ids": list(d.token_ids), "role": d.role,
                     "direction_basis": d.direction_basis, "layers": list(d.layers)} for d in doc.directions],
            document_path=str(path), document_sha256=digest, evidence=doc.evidence.model_dump(mode="json"),
            acknowledgement=(doc.acknowledged_unvalidated.model_dump(mode="json")
                             if doc.acknowledged_unvalidated is not None else None),
            direction_check=check,
            direction_checked_at=(datetime.now(timezone.utc) if check == "pass" else None),
        )
        session.add(row)
        await session.commit()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    logger.info("jlens_profile_imported", profile_id=pid, primitive=doc.primitive, layers=row.layers,
                direction_check=check)
    return row


async def rename(session: Any, profile_id: str, name: str) -> Any:
    """Rename a stored profile (2026-12-19, demo gap G1). Only the display name changes: the imported document, its
    `document_sha256`, the scope and the activation state stay as they were, active or not. Names are not unique."""
    row = await get(session, profile_id)
    old = row.name
    if old == name:
        return row
    row.name = name
    await session.commit()
    logger.info("jlens_profile_renamed", profile_id=row.id, old=old, name=name)
    return row


async def set_scope(session: Any, profile_id: str, scope: str) -> Any:
    """Set where an INACTIVE profile acts (2026-12-19): `block_output` or `write`. Refused while active
    (`JLENS_PROFILE_ACTIVE`: deactivate first), for an unknown scope and for `write` with a non-linear primitive
    (`JLENS_WRITE_SCOPE_UNSUPPORTED`). The write points themselves are resolved against the model at activation."""
    from miserver.core.errors import JLensProfileActiveError
    from miserver.ml.jlens_write_points import refuse_write_scope

    row = await get(session, profile_id)
    refuse_write_scope(row.primitive, scope)
    if row.scope == scope:
        return row
    if row.is_active:
        raise JLensProfileActiveError(
            f"Profile {row.id} is active; deactivate it before changing its scope.",
            details={"profile_id": row.id, "scope": row.scope, "requested": scope})
    old = row.scope
    row.scope = scope
    await session.commit()
    logger.info("jlens_profile_scope_set", profile_id=row.id, old=old, scope=scope)
    return row


def read_document(row: Any) -> Any:
    """The stored document, re-parsed, after its file hash is re-checked against the row (activation's source)."""
    raw = Path(row.document_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row.document_sha256:
        from miserver.core.errors import JLensDirectionMismatchError

        raise JLensDirectionMismatchError(
            "The stored profile document changed after import.",
            details={"profile_id": row.id, "reason": "sha256", "document_path": row.document_path},
        )
    return parse_document(json.loads(raw))


# --- get and delete (tasks 2.6) -------------------------------------------------------------------------------


async def get(session: Any, profile_id: str) -> Any:
    from miserver.db.models.jlens_profile import JLensProfile

    row = await session.get(JLensProfile, profile_id)
    if row is None:
        raise JLensProfileNotFoundError("No J-Lens intervention profile has this id.",
                                        details={"profile_id": profile_id})
    return row


async def deactivate_core(session: Any, row: Any, reason: str, *, defer_removal: bool = False) -> list[int]:
    """Inert at once, the epoch bumped, this profile's claims released, the row inactive with a reason (FR-048.7,
    FR-048.9). Handles: removed now (the caller holds the slot), or with `defer_removal` marked for the next
    admission's `reap()`. Does not commit."""
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry
    from miserver.services.jlens_runtime import JLensRuntime, remove_handles

    runtime = JLensRuntime()
    runtime.disable(row.id)
    installed = runtime.get(row.id)
    if installed is not None:
        if defer_removal:
            runtime.mark_for_removal(row.id)
        else:
            remove_handles(installed)
            runtime.forget(row.id)
    _bump_epoch("jlens_deactivate")
    _drop_lens(row.lens_id, row.id)
    released = await CircuitClaimRegistry(session).release_jlens(row.id)
    row.is_active = False
    row.deactivated_at = datetime.now(timezone.utc)
    row.deactivated_reason = reason
    return released


async def delete(session: Any, profile_id: str, *, reason: str = "operator") -> dict[str, Any]:
    """Removes the row and the file; an active profile is deactivated first and the answer says so."""
    row = await get(session, profile_id)
    deactivated = False
    if row.is_active:
        await deactivate_core(session, row, reason)
        deactivated = True
    path = Path(row.document_path)
    await session.delete(row)
    await session.commit()
    path.unlink(missing_ok=True)
    logger.info("jlens_profile_deleted", profile_id=profile_id, deactivated=deactivated)
    return {"deleted": profile_id, "deactivated": deactivated}


# =============================================================================
# P3 (tasks 3.1, 3.3): activation and deactivation (FR-048.5, FR-048.7, FR-048.9; FTDD §6.4).
#
# Invariants kept:
# - `check_activation` is PURE over gathered facts and raises in FR-048.5's order (1 resident and engine, 2 mounted,
#   bound and not stale, 3 gate or override, 4 coexistence, 5 budget, 6 directions, 7 card room). The route and the
#   approval describer run the same function, so an agent whose activation would refuse gets the refusal, never a
#   pending approval (FR-048.6).
# - Activation runs inside `inference.hold_admission()` (queues behind in-flight work; `MODEL_BUSY` while unloading)
#   and the coexistence lock, then claims, installs the hooks, marks the row active and bumps the epoch. A failure
#   after the claim unwinds in reverse (handles removed, runtime forgotten, the claim rolled back) before raising.
# - The directions are RE-READ from the stored file and re-checked at every activation, whatever the row's
#   `direction_check` says (M18), after the file's own hash (M36): a model swapped or a file altered after import is
#   refused here.
# - Deactivation makes the hooks inert at once, bumps the epoch, releases the profile's claims and no one else's, marks
#   the row inactive, then removes the handles under the slot, or marks them for the next admission's `reap()`.
# =============================================================================

from dataclasses import dataclass, field as _field  # noqa: E402

USE_CLASS = "intervene"


@dataclass
class ActivationFacts:
    profile_id: str
    name: Optional[str]
    layers: list[int]
    primitive: str
    positions: str
    acknowledged: bool = False
    resident_error: Optional[Exception] = None
    model: Any = None
    lens_id: Optional[str] = None
    lens_sha256: Optional[str] = None
    mounted: bool = False
    stale: bool = False
    stale_reason: Optional[str] = None
    gate: str = "ungated"
    identity: Optional[str] = None
    identity_check: Optional[str] = None
    override_id: Optional[str] = None
    override_approval_id: Optional[str] = None
    incumbents: list[dict[str, Any]] = _field(default_factory=list)
    n_layers: Optional[int] = None
    direction_error: Optional[Exception] = None
    room_error: Optional[Exception] = None
    doc: Any = None
    band: Optional[dict[str, Any]] = None


def check_activation(f: ActivationFacts) -> dict[str, Any]:
    """FR-048.5 steps 1-7, in order. Raises the first refusal; returns the facts the answer and the card carry."""
    from miserver.core.errors import (
        JLensLayerContentionError,
        JLensLensStaleError,
        JLensNoGoError,
        JLensUngatedError,
    )
    from miserver.services import jlens_gate

    # 1. resident, on an engine with hooks
    if f.resident_error is not None:
        raise f.resident_error
    # 2. mounted (bound: a mount refuses an identity mismatch, 046 FR-046.14) and not stale
    if not f.mounted:
        raise JLensNotMountedError(
            "The profile's lens is not mounted; mount it first.",
            details={"profile_id": f.profile_id, "lens_id": f.lens_id, "lens_sha256": f.lens_sha256},
        )
    if f.stale:
        raise JLensLensStaleError(
            "The profile's lens is stale for the served weights; remount it after checking it still applies.",
            details={"profile_id": f.profile_id, "lens_id": f.lens_id, "stale_reason": f.stale_reason},
        )
    # 3. the gate opens use, or a standing `intervene` override exists (an unrecorded identity is ungated, D50)
    override = False
    if jlens_gate.is_blocking(f.gate):
        if f.override_id is None:
            details = {"profile_id": f.profile_id, "lens_id": f.lens_id, "lens_gate": f.gate,
                       "use_class": USE_CLASS, "identity": f.identity}
            if f.gate == "no_go":
                raise JLensNoGoError(
                    "miWorkbench's gate decided NO-GO for this lens; an operator override for `intervene` is needed.",
                    details=details)
            raise JLensUngatedError(
                "This lens's gate does not open intervention; an operator override for `intervene` is needed.",
                details=details)
        override = True
    # 4. coexistence (FR-048.11)
    if f.incumbents:
        raise JLensLayerContentionError(
            contended_layers=sorted({int(x) for i in f.incumbents for x in i["layers"]}),
            incumbents=f.incumbents,
            requested={"kind": "jlens_profile", "id": f.profile_id, "name": f.name},
        )
    # 5. the layer budget (FR-048.10)
    budget = refuse_over_budget(f.layers, int(f.n_layers or len(f.layers)), acknowledged=f.acknowledged,
                                profile_id=f.profile_id, band=f.band)
    # 6. directions, recomputed now (FR-048.3)
    if f.direction_error is not None:
        raise f.direction_error
    # 7. room on each layer's card
    if f.room_error is not None:
        raise f.room_error
    return {"profile_id": f.profile_id, "lens_id": f.lens_id, "lens_sha256": f.lens_sha256, "lens_gate": f.gate,
            "ungated_override": override, "override_approval_id": f.override_approval_id if override else None,
            "identity": f.identity, "identity_check": f.identity_check, "primitive": f.primitive, "positions": f.positions, "layers": list(f.layers),
            "budget": budget}


async def _incumbents(session: Any, profile_id: str, layers: set[int]) -> list[dict[str, Any]]:
    """Every other holder on `layers`: claims of either kind (circuits, J-Lens), then live SAE steering (an active
    SAE profile or cluster names itself; any other steered entry is `manual`)."""
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry

    out = [h for h in await CircuitClaimRegistry(session).jlens_holders(layers)
           if not (h["kind"] == "jlens_profile" and h["id"] == profile_id)]
    try:
        from miserver.services.sae_service import AttachedSAEState

        entries = AttachedSAEState().entries()
    except Exception:  # noqa: BLE001 - no SAE service means no SAE steering
        entries = []
    steered = [e for e in entries
               if int(e.layer) in layers and e.sae.is_steering_enabled and any(
                   float(v) != 0.0 for v in e.sae.get_steering_values().values())]
    if steered:
        active = None
        try:
            from miserver.db.repositories.profile_repository import ProfileRepository

            active = await ProfileRepository(session).get_active()
        except Exception:  # noqa: BLE001 - an unreadable profile table still names the layer, as `manual`
            active = None
        for e in steered:
            if active is not None and str(getattr(active, "sae_id", "")) == str(e.sae_id):
                kind = "cluster" if getattr(active, "is_cluster", False) else "profile"
                out.append({"kind": kind, "id": active.id, "name": active.name, "layers": [int(e.layer)]})
            else:
                out.append({"kind": "manual", "id": str(e.sae_id), "name": None, "layers": [int(e.layer)]})
    return out


def _direction_bytes_by_device(doc: Any, model: Any, layers: list[int]) -> dict[str, tuple[Any, int]]:
    from miserver.ml.layer_resolution import layer_device

    per_layer = sum(4 * int(d.vectors[0].shape[0]) for d in doc.directions)
    out: dict[str, tuple[Any, int]] = {}
    for layer in layers:
        device = layer_device(model, int(layer))
        prev = out.get(str(device), (device, 0))
        out[str(device)] = (device, prev[1] + per_layer)
    return out


def _room_error(doc: Any, model: Any, layers: list[int]) -> Optional[Exception]:
    from miserver.core.errors import InsufficientMemoryError
    from miserver.services import card_room

    try:
        for device, need in _direction_bytes_by_device(doc, model, layers).values():
            if getattr(device, "type", str(device)) != "cpu" and str(device) != "cpu":
                card_room.refuse_without_room(model, device, int(need / (1024 * 1024)) + 1,
                                              f"J-Lens profile directions on layers {sorted(layers)}")
    except InsufficientMemoryError as exc:  # 048 9.1: unmounting a lens on that card frees room
        return InsufficientMemoryError(exc.message, exc.details, next_tool=next_tools.UNMOUNT_JLENS_LENS)
    return None


async def gather_facts(session: Any, row: Any, *, acknowledged: bool = False) -> ActivationFacts:
    """Everything `check_activation` reads, read now. Never raises a refusal itself: each failing source is stored
    for `check_activation` to raise in its step."""
    from miserver.core.errors import JLensEngineUnsupportedError, JLensError
    from miserver.db.models.jlens_lens import JLensLens
    from miserver.services import jlens_directions as jd
    from miserver.services import jlens_gate, jlens_mount

    layers = sorted(int(x) for x in row.layers)
    f = ActivationFacts(profile_id=row.id, name=row.name, layers=layers, primitive=row.primitive,
                        positions=row.positions, acknowledged=bool(acknowledged), lens_id=row.lens_id,
                        lens_sha256=row.lens_sha256)
    lens_row = await session.get(JLensLens, row.lens_id)
    if lens_row is None:
        raise JLensNotFoundError("The profile's lens is no longer imported.",
                                 details={"profile_id": row.id, "lens_id": row.lens_id})
    try:
        f.model = jlens_mount.require_resident_for(lens_row).model
    except (ModelNotResidentError, JLensEngineUnsupportedError) as exc:
        f.resident_error = exc
    mounted = jlens_mount.by_sha(row.lens_sha256)
    f.mounted = mounted is not None
    if mounted is not None:
        f.stale, f.stale_reason = bool(mounted.stale), mounted.stale_reason
    f.identity = None if lens_row.identity else "not_checked"
    # F2: the identity check the mount ran against the served weights (a mismatch never mounts, FR-046.14).
    f.identity_check = "not_checked" if mounted is None else \
        ((mounted.fact or {}).get("identity_check") or {}).get("result") or "not_checked"
    f.gate = "ungated" if f.identity == "not_checked" else jlens_gate.state(lens_row)
    standing = await jlens_gate.standing_override(session, row.lens_sha256, USE_CLASS)
    if standing is not None:
        f.override_id, f.override_approval_id = standing.id, standing.approval_id
    f.incumbents = await _incumbents(session, row.id, set(layers))
    f.n_layers = _n_layers(f.model)
    f.band = workspace_band(row.lens_sha256, list(lens_row.fitted_layers or []))
    if f.model is not None:
        try:
            f.doc = read_document(row)      # the stored file's own hash (M36)
            jd.verify_bytes(f.doc)          # each carried vector's bytes
            jd.check(f.doc, f.model)        # recomputed now, whatever the row says (M18)
        except JLensError as exc:
            f.direction_error = exc
        if f.direction_error is None:
            f.room_error = _room_error(f.doc, f.model, layers)
    return f


def build_specs(doc: Any, layers: list[int], spec_factory: Any = None) -> dict[int, Any]:
    """One primitive spec per intervened layer, from the carried unit vectors (lane C's `PrimitiveSpec`)."""
    from miserver.services import jlens_directions as jd

    if spec_factory is None:
        from miserver.services.jlens_primitives import PrimitiveSpec as spec_factory  # type: ignore[no-redef]

    def unit_at(direction: Any, layer: int) -> Any:
        v = jd.carried_at(direction, layer).float()
        return v / v.norm()

    main = [d for d in doc.directions if d.role == "direction"]
    partner = [d for d in doc.directions if d.role == "partner"]
    out: dict[int, Any] = {}
    for layer in layers:
        if doc.primitive == "coordinate_swap":
            out[layer] = spec_factory(primitive="coordinate_swap", a=unit_at(main[0], layer),
                                      b=unit_at(partner[0], layer))
        elif doc.primitive == "clamp":
            token = main[0].token
            value = next(v.value for v in doc.clamp.values if v.token == token and int(v.layer) == int(layer))
            out[layer] = spec_factory(primitive="clamp", u=unit_at(main[0], layer), value=float(value))
        else:
            out[layer] = spec_factory(primitive=doc.primitive, u=unit_at(main[0], layer),
                                      strength=(float(doc.strength) if doc.strength is not None else None))
    return out


def _bump_epoch(reason: str) -> None:
    from miserver.services.sae_service import AttachedSAEState

    AttachedSAEState().bump_steering_epoch(reason)


def _answer(row: Any, facts: dict[str, Any], *, already_active: bool = False) -> dict[str, Any]:
    """The `JLensProfileActivation` answer (FTDD §5; `api/schemas/jlens_profiles.py`)."""
    from miserver.services.jlens_runtime import JLensRuntime

    budget = facts.get("budget") or {}
    live = JLensRuntime().get(row.id)
    try:
        from miserver.services.sae_service import AttachedSAEState

        epoch: Optional[int] = int(AttachedSAEState().steering_epoch)
    except Exception:  # noqa: BLE001 - the epoch is informative only
        epoch = None
    layers = list(facts.get("layers") or row.layers)
    return {
        "profile_id": row.id, "active": bool(row.is_active), "layers": layers, "primitive": row.primitive,
        "scope": getattr(row, "scope", None) or "block_output",
        "lens_gate": facts.get("lens_gate"), "ungated_override": bool(facts.get("ungated_override")),
        "override_approval_id": facts.get("override_approval_id"),
        "identity_check": facts.get("identity_check", live.identity_check if live else None),
        "budget": {"requested": int(budget.get("requested", len(layers))), "budget": budget.get("budget"),
                   "acknowledged": bool(budget.get("acknowledged", row.budget_acknowledged)),
                   "source": budget.get("source")},
        "claims": layers, "direction_check": row.direction_check, "applied_epoch": epoch,
        "already_active": already_active,
    }


async def activate(session: Any, inference: Any, profile_id: str, *, actor: str = "operator",
                   acknowledge_layer_budget: bool = False, reason: Optional[str] = None,
                   approval_id: Optional[str] = None, hooker: Any = None, spec_factory: Any = None) -> dict[str, Any]:
    """FR-048.5. Idempotent on an active profile."""
    from miserver.services import jlens_stale
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry
    from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime, remove_handles
    from miserver.services.jlens_write_ledger import LEDGER

    if hooker is None:
        from miserver.ml.jlens_write_hooker import JLensWriteHooker

        hooker = JLensWriteHooker()
    runtime = JLensRuntime()
    async with inference.hold_admission():
        async with COEXISTENCE_LOCK:
            row = await get(session, profile_id)
            live = runtime.get(row.id)
            if row.is_active and live is not None and not live.inert:
                return _answer(row, {"lens_gate": live.gate, "ungated_override": live.override,
                                     "override_approval_id": live.override_approval_id, "layers": list(live.layers),
                                     "primitive": live.primitive}, already_active=True)
            facts = await gather_facts(session, row, acknowledged=acknowledge_layer_budget)
            result = check_activation(facts)
            installed = None
            scope = getattr(row, "scope", None) or "block_output"
            if scope != "block_output":
                from miserver.ml.jlens_write_points import refuse_write_scope, write_modules

                refuse_write_scope(row.primitive, scope)
                for layer in facts.layers:
                    write_modules(facts.model, layer)  # every layer's write points resolve before anything installs
            try:
                await CircuitClaimRegistry(session).claim_for_jlens(row.id, set(facts.layers))
                specs = build_specs(facts.doc, facts.layers, spec_factory)
                installed = InstalledProfile(
                    profile_id=row.id, name=row.name, layers=tuple(facts.layers), primitive=row.primitive,
                    positions=row.positions, scope=scope, lens_id=row.lens_id, lens_sha256=row.lens_sha256,
                    gate=facts.gate,
                    override=result["ungated_override"], override_approval_id=result["override_approval_id"],
                    identity=facts.identity, identity_check=facts.identity_check)
                runtime.install(installed)
                _hold_lens(row.lens_id, row.id)
                for layer in facts.layers:
                    hooker.install(facts.model, layer, row.id, specs[layer], positions=row.positions, ledger=LEDGER,
                                   runtime=runtime, scope=scope)
                now = datetime.now(timezone.utc)
                row.is_active = True
                row.activated_at = now
                row.activated_by = actor
                row.approval_id = approval_id
                row.override_approval_id = result["override_approval_id"]
                row.budget_acknowledged = bool(result["budget"]["acknowledged"]
                                               and result["budget"]["requested"] > result["budget"]["budget"])
                row.mount_fact = jlens_stale.fact_now()
                row.direction_check = "pass"
                row.direction_checked_at = now
                row.deactivated_at = None
                row.deactivated_reason = None
                await session.commit()
            except BaseException:
                if installed is not None:
                    installed.inert = True
                    remove_handles(installed)
                    runtime.forget(profile_id)
                    _drop_lens(installed.lens_id, profile_id)
                await session.rollback()
                try:  # the claim may already be flushed past its savepoint: release it explicitly
                    if await CircuitClaimRegistry(session).release_jlens(profile_id):
                        await session.commit()
                except Exception:  # noqa: BLE001 - the original error is what the caller needs
                    logger.error("jlens_profile_unwind_release_failed", profile_id=profile_id, exc_info=True)
                raise
            _bump_epoch("jlens_activate")
    if row.budget_acknowledged:
        logger.info("jlens_profile_budget_acknowledged", profile_id=row.id, **result["budget"])
    logger.info("jlens_profile_activated", profile_id=row.id, layers=facts.layers, primitive=row.primitive, scope=scope,
                lens_gate=facts.gate, ungated_override=result["ungated_override"], actor=actor, reason=reason)
    return _answer(row, result)


def _resolve_inference() -> Any:
    try:
        from miserver.api.dependencies import get_inference_service

        return get_inference_service()
    except Exception:  # noqa: BLE001 - no service: the next admission reaps
        return None


async def deactivate(session: Any, profile_id: str, *, reason: str = "operator", inference: Any = "resolve",
                     slot_timeout: float = 5.0) -> dict[str, Any]:
    """FR-048.7. Never gated. Inert at once; handles removed under the slot, or at the next admission (`reap`).
    Answers `JLensProfileDeactivation`."""
    import asyncio as _asyncio

    from miserver.core.errors import MiServerError
    from miserver.services.jlens_runtime import JLensRuntime

    if inference == "resolve":
        inference = _resolve_inference()
    row = await get(session, profile_id)
    if not row.is_active:
        return {"profile_id": row.id, "active": False, "released_layers": [],
                "deactivated_reason": row.deactivated_reason or reason, "handles_pending_removal": False,
                "applied_epoch": None}
    released = await deactivate_core(session, row, reason, defer_removal=True)
    await session.commit()
    if inference is not None:
        try:
            async with _asyncio.timeout(slot_timeout):
                async with inference.hold_admission():
                    JLensRuntime().reap()
        except (TimeoutError, MiServerError) as exc:  # the slot is busy: the next admission reaps
            logger.info("jlens_profile_handles_deferred", profile_id=row.id, reason=type(exc).__name__)
    pending = JLensRuntime().get(row.id) is not None
    try:
        from miserver.services.sae_service import AttachedSAEState

        epoch: Optional[int] = int(AttachedSAEState().steering_epoch)
    except Exception:  # noqa: BLE001
        epoch = None
    logger.info("jlens_profile_deactivated", profile_id=row.id, reason=reason, released=released,
                handles_pending_removal=pending)
    return {"profile_id": row.id, "active": False, "released_layers": released, "deactivated_reason": reason,
            "handles_pending_removal": pending, "applied_epoch": epoch}


# =============================================================================
# P4 (tasks 4.1 to 4.6): stale, revocation, lens change, unmount, unload, restart (FR-048.16, FR-048.17; FTDD §6.7).
#
# Invariants kept:
# - 046's registries call back SYNCHRONOUSLY (the stale rule runs inside `_admit()` with the slot held, an unmount
#   inside the route), so each callback makes the lens's live profiles inert at once in memory (the request being
#   admitted runs unsteered) and marks their handles for the next admission's `reap()`; the rows, the claims and the
#   lens use are written on the event loop (`jlens_mount._schedule`) through `deactivate_core`, the same path an
#   operator deactivation takes.
# - Each callback acts only on profiles of THAT lens; revocation only on profiles that activated on an `intervene`
#   override (an open gate never needed it).
# - `wire()` registers the four callbacks once; `main.lifespan` calls it.
# =============================================================================

STALE_PREFIX = "stale:"
REVOKED_REASON = "override_revoked"
LENS_CHANGED_REASON = "lens_changed"
UNMOUNTED_REASON = "lens_unmounted"
UNLOAD_REASON = "unload"
RESTART_REASON = "restart"


def _lens_owner(profile_id: str) -> Any:
    from miserver.services import jlens_mount

    return jlens_mount.Owner("profile", profile_id)


def _hold_lens(lens_id: Optional[str], profile_id: str) -> None:
    """An active profile is a use of its lens (IC-046-12): an agent's unmount is refused under it."""
    from miserver.services import jlens_mount

    if lens_id:
        jlens_mount.register_use(lens_id, _lens_owner(profile_id))


def _drop_lens(lens_id: Optional[str], profile_id: str) -> None:
    from miserver.services import jlens_mount

    if lens_id:
        jlens_mount.release_use(lens_id, _lens_owner(profile_id))


async def _persist_deactivated(profile_ids: list[str], reason: str) -> None:
    """The row half of a callback's deactivation: each still-active row through `deactivate_core`."""
    from miserver.db import base
    from miserver.db.models.jlens_profile import JLensProfile

    async with base.async_session_factory() as session:
        for pid in profile_ids:
            try:
                row = await session.get(JLensProfile, pid)
                if row is None or not row.is_active:
                    continue
                await deactivate_core(session, row, reason, defer_removal=True)
                await session.commit()
            except Exception:  # noqa: BLE001 - one row never blocks the others; never silent
                logger.error("jlens_profile_callback_persist_failed", profile_id=pid, reason=reason, exc_info=True)
                await session.rollback()


def _deactivate_admitted(lens_id: str, reason: str, *, only: Any = None) -> list[str]:
    """Every live profile on `lens_id` (filtered by `only`): inert now, handles marked for `reap()`, the rows
    deactivated with `reason` on the event loop. Returns the profile ids stopped."""
    from miserver.services import jlens_mount
    from miserver.services.jlens_runtime import JLensRuntime

    runtime = JLensRuntime()
    ids = [p.profile_id for p in runtime.installed()
           if p.lens_id == lens_id and not p.inert and (only is None or only(p))]
    for pid in ids:
        runtime.mark_for_removal(pid)
        _drop_lens(lens_id, pid)
    if ids:
        _bump_epoch(f"jlens_{reason}")
        jlens_mount._schedule(_persist_deactivated(ids, reason))
        logger.info("jlens_profile_stale_deactivated" if reason.startswith(STALE_PREFIX)
                    else "jlens_profiles_deactivated", lens_id=lens_id, reason=reason, profiles=ids)
    return ids


def _on_stale(lens_id: str, lens_sha256: str, stale_reason: str) -> None:
    """046 `register_on_stale`: the lens's profiles are deactivated `stale:<stale_reason>` (IC-046-8)."""
    _deactivate_admitted(lens_id, f"{STALE_PREFIX}{stale_reason}")


def _on_revoked(lens_id: str, use_class: str, override: Any) -> list[str]:
    """046 `register_on_revoked`: a revoked `intervene` override stops every profile that activated on it."""
    if use_class != USE_CLASS:
        return []
    return _deactivate_admitted(lens_id, REVOKED_REASON, only=lambda p: p.override)


def _on_lens_changed(lens_id: str, lens_sha256: str) -> None:
    """046 `register_on_lens_changed`: the file changed; runs before the unmount that follows it."""
    _deactivate_admitted(lens_id, LENS_CHANGED_REASON)


def _on_unmount(lens_id: str, lens_sha256: str, reason: str) -> None:
    """046 `register_on_unmount`: the lens's profiles go before its layers and host copy (task 4.3)."""
    _deactivate_admitted(lens_id, UNMOUNTED_REASON)


def wire() -> None:
    """Register 048's four callbacks on 046's registries (FTDD §6.7). Called once from `main.lifespan`;
    idempotent (each registry ignores a second registration)."""
    from miserver.services import jlens_gate, jlens_mount, jlens_stale

    jlens_stale.register_on_stale(_on_stale)
    jlens_gate.register_on_revoked(_on_revoked)
    jlens_mount.register_on_lens_changed(_on_lens_changed)
    jlens_mount.register_on_unmount(_on_unmount)


async def active_profiles(session: Any, lens_id: Optional[str] = None) -> list[Any]:
    """Every active row (on `lens_id` when given), by id."""
    from miserver.db.models.jlens_profile import JLensProfile

    q = sa.select(JLensProfile).where(JLensProfile.is_active.is_(True)).order_by(JLensProfile.id)
    if lens_id is not None:
        q = q.where(JLensProfile.lens_id == lens_id)
    return list((await session.execute(q)).scalars().all())


async def deactivate_for_unload(session: Any) -> list[Any]:
    """Unload teardown's first step (task 4.4): every active profile through `deactivate_core`, handles removed now
    (the unload has closed admission and drained it). Returns the rows deactivated. Raises on a failure (the
    teardown guards and reports it)."""
    rows = await active_profiles(session)
    for row in rows:
        await deactivate_core(session, row, UNLOAD_REASON)
    await session.commit()
    # A profile live in memory with no active row still loses its hooks with the model.
    from miserver.services.jlens_runtime import JLensRuntime, remove_handles

    runtime = JLensRuntime()
    for p in runtime.installed():
        p.inert = True
        remove_handles(p)
        runtime.forget(p.profile_id)
    return rows
