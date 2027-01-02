"""The J-Lens routes (ENH-016 046, FTDD §5): lenses, mount, overrides, readout and status, under `/api/jlens`.

Gated routes (`jlens_mount`, `jlens_ungated_use`, `jlens_override_revoke`) take only plain values so the approval
executor can replay them; their describers run the route's own refusals first (`approval_facts`). An override always
names a real `apr_` id: an agent's approved request (`executing_actor().approval_id`), or the operator's own grant
recorded as a decided request (`approval_service.record_operator_decision`, PD-046-T7, IC-046-15).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Body, Path, Query, Request
from sqlalchemy import select

from miserver.api.routes.management._bounded_body import object_body, read_counted_object
from miserver.api.approval_gate import (
    executing_actor,
    gated_responses,
    is_agent_call,
    requires_approval_when_agent,
)
from miserver.api.dependencies import DbSession, InferenceServiceDep
from miserver.api.schemas.common import ApiResponse, PageOf, PageResponse
from miserver.api.schemas.jlens_answers import (
    JLensCallbackFailure,
    JLensDeleted,
    JLensDetail,
    JLensImportRequest,
    JLensHubDocumentImportRequest,
    JLensHubDocumentImported,
    JLensHubDocumentIndex,
    JLensList,
    JLensMountRequest,
    JLensStatus,
    JLensStatusLens,
    JLensStatusWatchlist,
    ReaderAdmission,
    WatchlistArmed,
    WatchlistArmRequest,
    WatchlistDeleted,
    WatchlistDetail,
    WatchlistListItem,
    WatchlistSummary,
    RecordedWatchEvent,
    WatchEventsCleared,
    watchlist_summary,
    JLensStatusProfile,
    placed_answer,
    JLensReadout,
    JLensReadoutRequest,
    JLensUnmounted,
    detail_answer,
    JLensOverride,
    JLensOverrideRequest,
    JLensOverrideRevoked,
    UseClass,
    override_answer,
)
from miserver.core.errors import (
    JLensInUseError,
    JLensOverrideNotFoundError,
    ValidationError,
    WatchEventNotFoundError,
)
from miserver.db.models.jlens_lens import JLensLens
from miserver.db.models.jlens_watchlist import JLensWatchlist
from miserver.api.schemas.jlens_profiles import (
    JLensProfileActivateRequest,
    JLensProfileActivation,
    JLensProfileDeactivation,
    JLensProfileDeleted,
    JLensProfileDetail,
    JLensProfileRenameRequest,
    JLensProfileScopeRequest,
    JLensProfileSummary,
)
from miserver.api.schemas.jlens_profiles import detail_answer as profile_detail_answer
from miserver.api.schemas.jlens_profiles import summary_answer as profile_summary_answer
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services import (
    approval_facts,
    approval_service,
    jlens_gate,
    jlens_hub_documents,
    jlens_mount,
    jlens_profile_service,
    jlens_readout,
    jlens_stale,
    jlens_store,
    jlens_watch_arming,
    jlens_watch_registry,
    jlens_watch_store,
    resident_identity,
)

router = APIRouter(prefix="/api/jlens", tags=["jlens"])


def _definition_bound() -> int:
    """DEBT-055-b: the bound a J-Lens document body is counted against before it is parsed (a runtime setting)."""
    from miserver.core.config import settings as _settings

    return int(_settings.PROBE_DEFINITION_MAX_BYTES)

WatchlistId = Annotated[str, Path(min_length=1, max_length=24,
                                  description="The watchlist id (`jw_` and 12 hex characters)")]
LensId = Annotated[str, Path(min_length=1, max_length=32, description="The lens id (`jl_` and 12 hex characters)")]


# --- lenses: list, import, read (FR-046.3) ----------------------------------------------------------------------


@router.get("/lenses", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[JLensList], "description": "Every imported lens"}})
async def list_lenses(db: DbSession) -> ApiResponse:
    """Every imported J-Lens lens, newest first: its source, validation, miWorkbench's gate and its mount state."""
    rows = (await db.execute(select(JLensLens).order_by(JLensLens.created_at.desc(), JLensLens.id))).scalars().all()
    return ApiResponse.ok(JLensList(lenses=[detail_answer(row) for row in rows]))


@router.post("/lenses/import", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensDetail], "description": "The lens (`import_status`)"}})
async def import_lens(body: Annotated[JLensImportRequest, Body()], db: DbSession) -> ApiResponse:
    """Import a lens from exactly one source (FR-046.3): a directory under `JLENS_ROOT` (at once), the Hugging Face
    Hub or a miWorkbench handoff document (in the background: poll the lens until `import_status` is `imported`).
    The file is loaded weights-only from the hashed bytes and validated (STRUCTURAL, NAMING, ENVELOPE); one import
    per SHA-256. Not gated: an import places nothing and changes no served behaviour."""
    row = await jlens_store.import_lens(db, hub=body.hub.model_dump() if body.hub else None,
                                        local_path=body.local_path, handoff=body.handoff)
    return ApiResponse.ok(detail_answer(row))


@router.get("/lenses/{lens_id}", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[JLensDetail], "description": "The lens"}})
async def get_lens(lens_id: LensId, db: DbSession) -> ApiResponse:
    """One lens. `JLENS_NOT_FOUND` (404) when no lens has this id."""
    return ApiResponse.ok(detail_answer(await jlens_store.get_row(db, lens_id)))


# --- status (FR-046.24) -------------------------------------------------------------------------------------------


async def status_answer(db: Any) -> JLensStatus:
    """The served identity, whether a trainer may change the weights, and every lens with the stale rule read now
    (IC-046-16: the registry is read under its lock; the files only through `recheck`'s stat)."""
    from miserver.services.weight_attachment import get_weight_service

    rows = (await db.execute(select(JLensLens).order_by(JLensLens.created_at, JLensLens.id))).scalars().all()
    now = jlens_stale.facts_now() if jlens_mount.any_mounted() else None
    lenses = []
    lens_facts: dict[str, tuple[Any, bool, Any]] = {}
    for row in rows:
        if jlens_mount.get(row.id) is not None:
            await jlens_store.recheck(db, row)  # a changed file unmounts the lens before it is reported
        mounted = jlens_mount.get(row.id)
        overrides = {use: await jlens_gate.standing_override(db, row.lens_sha256, use) for use in ("watch", "intervene")}
        stale, reason = jlens_stale.state_of(mounted, now) if mounted is not None else (False, None)
        fact = (mounted.fact if mounted is not None else None) or {}
        lens_facts[row.id] = ((fact.get("identity_check") or {}).get("result") if mounted is not None else None,
                              stale, reason)
        lenses.append(JLensStatusLens(
            lens_id=row.id, slug=row.slug, lens_sha256=row.lens_sha256, model=row.model_id,
            lens_gate=(gate := jlens_gate.state(row)), lens_gate_note=jlens_gate.note(gate),
            overrides={use: (override_answer(o) if o is not None else None) for use, o in overrides.items()},
            workbench_override=row.workbench_override,
            identity_check=(fact.get("identity_check") or {}).get("result") if mounted is not None else None,
            validation=row.validation, mounted=mounted is not None, placed=placed_answer(mounted),
            stale=stale, stale_reason=reason, file_changed=bool(row.file_changed),
            uses=[f"{u.kind}:{u.id}" for u in jlens_mount.uses(row.id)],
        ))
    by_id = {r.id: r for r in rows}
    profile_rows = (await db.execute(select(JLensProfile).order_by(JLensProfile.created_at, JLensProfile.id))
                    ).scalars().all()
    profiles = [JLensStatusProfile(
        profile_id=p.id, name=p.name, active=bool(p.is_active), primitive=p.primitive, lens_id=p.lens_id,
        layers=list(p.layers or []),
        lens_gate=jlens_gate.state(by_id[p.lens_id]) if p.lens_id in by_id else None,
        ungated_override=bool(p.is_active and p.override_approval_id),
        override_approval_id=p.override_approval_id if p.is_active else None,
        identity_check=lens_facts.get(p.lens_id, (None, False, None))[0] if p.is_active else None,
        stale=lens_facts.get(p.lens_id, (None, False, None))[1],
        stale_reason=lens_facts.get(p.lens_id, (None, False, None))[2],
    ) for p in profile_rows]
    lens_by_sha = {row.lens_sha256: row.id for row in rows if row.lens_sha256}
    watchlists = (await db.execute(
        select(JLensWatchlist).order_by(JLensWatchlist.created_at, JLensWatchlist.id))).scalars().all()
    return JLensStatus(served_identity=resident_identity.served_identity(),
                       weights_may_change=get_weight_service().is_attached(), lenses=lenses,
                       # Every watchlist is listed (046 R1-9 made `lens_id` nullable in revision 7): one imported
                       # before its lens answers `lens_id: null`.
                       watchlists=[JLensStatusWatchlist(watchlist_id=w.id, name=w.name, armed=bool(w.armed),
                                                        lens_id=lens_by_sha.get(w.lens_sha256),
                                                        **watch_stale(w.id))
                                   for w in watchlists],
                       profiles=profiles,
                       admission=await _admission(db))


def watch_stale(watchlist_id: str) -> dict[str, Any]:
    """047 FR-047.25: an armed watchlist's stale state as 046's `on_stale` recorded it on the watch registry (the
    callback is the only writer, so a missing registration shows here)."""
    from miserver.services.jlens_watch_runtime import JLensWatchState

    reason = JLensWatchState().stale_of(watchlist_id)
    return {"stale": reason is not None, "stale_reason": reason}


async def _admission(db: Any) -> ReaderAdmission:
    """047 FR-047.14: the projection a new arm is admitted against (`ProbeRuntimeState.projected_cost`, every armed
    reader), with the resident model's budget: the figure `GET /api/probes/status` shows."""
    from miserver.services.probe_limits import effective_for_model, resident_model_id
    from miserver.services.probe_runtime import ProbeRuntimeState

    limits = await effective_for_model(db, resident_model_id())
    return ReaderAdmission(projected=ProbeRuntimeState().projected_cost(), budget=limits.budget())


@router.get("/status", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[JLensStatus], "description": "The J-Lens status"}})
async def jlens_status(db: DbSession) -> ApiResponse:
    """What miServer's J-Lens state is now (FR-046.24): the served weights' identity, `weights_may_change` (a trainer
    is attached), and per lens its gate, overrides, identity check, validation, mount, placement per card, the stale
    rule read now and its uses. miForge reads it to say which lenses a weight change would leave stale."""
    return ApiResponse.ok(await status_answer(db))


def _approval_by(action: str) -> tuple[str, str] | None:
    """`(approval_id, requested_by)` of an approved agent request now running, or None for the operator's own call."""
    actor = executing_actor()
    if actor is not None and actor.approval_id:
        return actor.approval_id, actor.agent or "agent"
    return None


@router.post("/lenses/{lens_id}/override", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensOverride], "description": "The standing override"},
                        **gated_responses(JLensOverride)})
@requires_approval_when_agent("jlens_ungated_use", describe=approval_facts.jlens_ungated_use)
async def override_lens(lens_id: LensId, db: DbSession,
                        body: Annotated[JLensOverrideRequest, Body()]) -> ApiResponse:
    """Allow one use class of a lens whose miWorkbench gate does not open it (FR-046.12).

    Refused `JLENS_OVERRIDE_NOT_NEEDED` (409) on an open gate. A grant while one stands answers the standing one. An
    AI agent's call waits for the operator (202, `jlens_ungated_use`).
    """
    row = await jlens_store.get_row(db, lens_id)
    jlens_gate.refuse_if_open(row, jlens_gate.state(row))
    standing = await jlens_gate.standing_override(db, row.lens_sha256, body.use_class)
    if standing is not None:
        return ApiResponse.ok(override_answer(standing))
    by = _approval_by("jlens_ungated_use")
    if by is None:
        decision = await approval_service.record_operator_decision(
            db, action="jlens_ungated_use", executor_key=f"{__name__}.override_lens",
            payload={"lens_id": lens_id, "body": body.model_dump()},
            summary={"Lens": f"{row.slug} ({row.id})", "Use it allows": body.use_class},
            reason=body.reason, commit=False)
        by = (decision.id, "operator")
    override = await jlens_gate.record_override(db, row, body.use_class, reason=body.reason, approval_id=by[0],
                                                requested_by=by[1])
    return ApiResponse.ok(override_answer(override))


@router.delete("/lenses/{lens_id}/override/{use_class}", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[JLensOverrideRevoked],
                                "description": "The ended override, the uses stopped and any callback failures"},
                          **gated_responses(JLensOverrideRevoked)})
@requires_approval_when_agent("jlens_override_revoke", describe=approval_facts.jlens_override_revoke)
async def revoke_override(lens_id: LensId, use_class: UseClass, db: DbSession) -> ApiResponse:
    """End a standing override (FR-046.13): every use it allowed stops; the answer names each and any callback that
    failed (the revocation stands). `JLENS_OVERRIDE_NOT_FOUND` (404) when none stands. An AI agent's call waits for
    the operator (202, `jlens_override_revoke`)."""
    row = await jlens_store.get_row(db, lens_id)
    by = _approval_by("jlens_override_revoke")
    if by is None:
        if await jlens_gate.standing_override(db, row.lens_sha256, use_class) is None:
            raise JLensOverrideNotFoundError("No standing override for this lens and use class.",
                                             details={"lens_id": row.id, "use_class": use_class})
        decision = await approval_service.record_operator_decision(
            db, action="jlens_override_revoke", executor_key=f"{__name__}.revoke_override",
            payload={"lens_id": lens_id, "use_class": use_class},
            summary={"Lens": f"{row.slug} ({row.id})", "Use it ends": use_class}, reason=None, commit=False)
        by = (decision.id, "operator")
    report = await jlens_gate.revoke(db, row, use_class, approval_id=by[0])
    return ApiResponse.ok(JLensOverrideRevoked(
        override=override_answer(report.override), uses_stopped=report.uses_stopped,
        failures=[JLensCallbackFailure(**f) for f in report.failures]))


# --- mount, unmount, delete (FR-046.14, FR-046.16, FR-046.18) ---------------------------------------------------


@router.post("/lenses/{lens_id}/mount", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensDetail], "description": "The mounted lens"},
                        **gated_responses(JLensDetail)})
@requires_approval_when_agent("jlens_mount", describe=approval_facts.jlens_mount)
async def mount_lens(lens_id: LensId, db: DbSession, inference: InferenceServiceDep,
                     body: Annotated[JLensMountRequest, Body()] = JLensMountRequest()) -> ApiResponse:
    """Mount an imported lens on the resident model (FR-046.14), in order: the engine, the resident model, the
    file's SHA-256, the identity and shape, the base weights (D46), the host copy, ACCEPTANCE (pass@10 above the
    logit lens's, computed here on the vendored multihop set), SEMANTIC (recorded only) and ROUND_TRIP, the mount fact; then, with `place_all`, every fitted layer on its card (room-checked per card, 507 naming the
    card's UUID). An AI agent's call waits for the operator (202, `jlens_mount`)."""
    row = await jlens_mount.mount(db, inference, lens_id, place_all=body.place_all)
    return ApiResponse.ok(detail_answer(row))


@router.post("/lenses/{lens_id}/unmount", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensUnmounted], "description": "The uses the unmount stopped"}})
async def unmount_lens(lens_id: LensId, db: DbSession, request: Request) -> ApiResponse:
    """Unmount a lens (FR-046.16): every unmount callback once, then every placed layer and the host copy released.
    Not gated; an AI agent's call is refused `JLENS_IN_USE` (409) while a watchlist or profile uses the lens."""
    row = await jlens_store.get_row(db, lens_id)
    stopped = await jlens_mount.unmount(db, row.id, reason="operator" if not is_agent_call(request) else "agent",
                                        agent=is_agent_call(request))
    return ApiResponse.ok(JLensUnmounted(lens_id=row.id, uses_stopped=stopped))


@router.delete("/lenses/{lens_id}", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[JLensDeleted], "description": "The deleted lens"}})
async def delete_lens(lens_id: LensId, db: DbSession) -> ApiResponse:
    """Delete an unmounted lens (FR-046.18): its row, its validation results and its managed file. Refused
    `JLENS_IN_USE` (409) while it is mounted. The override history stays."""
    row = await jlens_store.get_row(db, lens_id)
    if row.mounted or jlens_mount.get(row.id) is not None:
        raise JLensInUseError("The lens is mounted; unmount it before deleting it.",
                              details={"lens_id": row.id, "uses": ["mounted"]})
    # 048 IC-048-8: the profile foreign key cascades; never cascade away a profile that holds claims and hooks.
    from miserver.services import jlens_profile_service

    active = await jlens_profile_service.active_profiles(db, row.id)
    if active:
        raise JLensInUseError("An active J-Lens intervention profile uses the lens; deactivate it first.",
                              details={"lens_id": row.id, "uses": [f"profile:{p.id}" for p in active]})
    sha = row.lens_sha256
    await db.delete(row)
    await db.commit()
    if sha:
        await jlens_store.delete_files(sha)
    return ApiResponse.ok(JLensDeleted(lens_id=lens_id, lens_sha256=sha))


# --- readout (FR-046.19) ----------------------------------------------------------------------------------------


@router.post("/readout", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensReadout], "description": "The readout (stored nowhere)"}})
async def readout(body: Annotated[JLensReadoutRequest, Body()], db: DbSession,
                  inference: InferenceServiceDep) -> ApiResponse:
    """Read what the served model is poised to say at each layer and position, through a mounted lens
    (FR-046.19). Not gated; one admission slot; never loads a model. The text and the answer are not logged or
    stored."""
    answer = await jlens_readout.readout(db, inference, body)
    return ApiResponse.ok(JLensReadout.model_validate(answer))


# --- watchlists (047, FTDD §5) ----------------------------------------------------------------------------------


async def _lens_id_for(db: Any, lens_sha256: str) -> str | None:
    return (await db.execute(select(JLensLens.id).where(JLensLens.lens_sha256 == lens_sha256))).scalars().first()


@router.post("/watchlists/import", response_model=ApiResponse, openapi_extra=object_body("Payload"),
             responses={200: {"model": ApiResponse[WatchlistSummary], "description": "The imported watchlist"}})
async def import_watchlist(request: Request, db: DbSession,
                           on_conflict: Annotated[str, Query(pattern="^(rename|fail)$")] = "rename") -> ApiResponse:
    """Import one watchlist entry of a miWorkbench J-Lens handoff: the watchlist document and its scoring block
    (FR-047.2). Refused `WATCHLIST_UNSCORABLE` (422) naming every missing field (`details.missing`), an unadmitted
    value (`details.unsupported`) or two fields that disagree (`details.mismatch`); `WATCHLIST_DEFINITION_UNKNOWN`
    (422) for a scoring definition miServer does not hold; `WATCHLIST_CONFLICT` (409) for the same entry again, or
    the same name under `on_conflict=fail` (`rename` adds a suffix). A bare watchlist document is refused: it carries
    no token ids. Not gated: an import arms nothing and needs no lens."""
    # DEBT-055-b: counted before it is parsed, against the entry's own cap (`PROBE_MAX_IMPORT_BYTES`, the bound
    # `import_entry` applies); it was `Body(...)`, parsed in full first and measured by re-encoding.
    from miserver.core.config import settings as _settings

    payload, raw_bytes = await read_counted_object(request, int(_settings.PROBE_MAX_IMPORT_BYTES))
    row = await jlens_watch_registry.import_entry(db, payload, raw_bytes=raw_bytes, on_conflict=on_conflict)
    return ApiResponse.ok(watchlist_summary(row, await _lens_id_for(db, row.lens_sha256)))


async def _watchlist_item(db: Any, row: Any, model: type = WatchlistListItem, **extra: Any) -> Any:
    """One stored watchlist with its live arm/stale state and its recorded results' counts (047 FR-047.18)."""
    counts = await jlens_watch_store.counts(db, row.id)
    stale = watch_stale(row.id)
    return model(**watchlist_summary(row, await _lens_id_for(db, row.lens_sha256)).model_dump(), **stale,
                 disarmed_reason=row.disarmed_reason, **counts, **extra)


@router.get("/watchlists", response_model=PageResponse,
            responses={200: {"model": PageOf[WatchlistListItem],
                             "description": "Imported watchlists, by id"}})
async def list_watchlists(
    db: DbSession,
    armed: Annotated[Optional[bool], Query(description="Only armed (true) or only not armed (false)")] = None,
    lens_sha256: Annotated[Optional[str], Query(pattern="^[0-9a-f]{64}$",
                                                description="Only watchlists on this shipped lens digest")] = None,
    cursor: Annotated[Optional[str], Query(max_length=2048)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> PageResponse:
    """One page of imported J-Lens watchlists (by id, `meta.next` for more), each with its arm and stale state
    and how many results it recorded. No concept token text: that is only in one watchlist's detail."""
    from miserver.api.pagination import decode_cursor, encode_cursor, page_meta

    after = decode_cursor("watchlists", cursor, arity=1)
    q = select(JLensWatchlist)
    if armed is not None:
        q = q.where(JLensWatchlist.armed.is_(armed))
    if lens_sha256 is not None:
        q = q.where(JLensWatchlist.lens_sha256 == lens_sha256)
    if after:
        q = q.where(JLensWatchlist.id > str(after[0]))
    rows = list((await db.execute(q.order_by(JLensWatchlist.id).limit(limit + 1))).scalars().all())
    more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = encode_cursor("watchlists", [rows[-1].id]) if more and rows else None
    return PageResponse.page([(await _watchlist_item(db, r)).model_dump(mode="json") for r in rows],
                             page_meta(next_cursor, limit))


@router.get("/watchlists/{watchlist_id}", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[WatchlistDetail], "description": "One watchlist, as stored"}})
async def get_watchlist(watchlist_id: WatchlistId, db: DbSession) -> ApiResponse:
    """One watchlist: the stored entry, its arm state, the lens gate and any override it armed under, stale, the
    last arm's cost and parity, and its results' counts. `WATCHLIST_NOT_FOUND` (404)."""
    from miserver.services.jlens_watch_runtime import JLensWatchState

    row = await jlens_watch_registry.get_row(db, watchlist_id)
    lens = (await db.execute(select(JLensLens).where(JLensLens.lens_sha256 == row.lens_sha256))).scalars().first()
    gate = jlens_gate.state(lens) if lens is not None else None
    armed = JLensWatchState().get(row.id)
    extra = (armed.extra or {}) if armed is not None else {}
    return ApiResponse.ok(await _watchlist_item(
        db, row, WatchlistDetail, entry=row.entry, armed_at=row.armed_at, armed_by=row.armed_by,
        armed_windows=row.armed_windows, arm_reason=row.arm_reason, lens_gate=gate,
        lens_gate_note=jlens_gate.note(gate) if gate is not None else None,
        ungated_override=bool(extra.get("ungated_override", row.override_approval_id is not None)),
        override_approval_id=extra.get("override_approval_id", row.override_approval_id),
        identity_check=extra.get("identity_check"), last_cost=row.last_cost, parity=row.parity))


@router.post("/watchlists/{watchlist_id}/arm", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[WatchlistArmed], "description": "The armed watchlist"},
                        **gated_responses(WatchlistArmed)})
@requires_approval_when_agent("jlens_ungated_use", when=jlens_watch_arming.lens_blocking_without_watch_override,
                              when_marker="state:jlens_lens_blocking_no_watch_override")
async def arm_watchlist(watchlist_id: WatchlistId, db: DbSession, inference: InferenceServiceDep,
                        body: Annotated[WatchlistArmRequest, Body()] = WatchlistArmRequest()) -> ApiResponse:
    """Arm a watchlist on live traffic (FR-047.5). Gates, in order, nothing hooked until all pass: the advisory
    budget (`WATCHLIST_OVER_BUDGET`), the lens's identity (`JLENS_NOT_MOUNTED`, `JLENS_IDENTITY_MISMATCH`,
    `JLENS_LENS_STALE`, `JLENS_ENGINE_UNSUPPORTED`, `WATCHLIST_UNSCORABLE` for a token), miWorkbench's gate or a
    standing `watch` override (`JLENS_UNGATED`, `JLENS_NO_GO`: arm with `acknowledge_ungated` and a `reason`, or grant
    the override), parity on the resident model (`WATCHLIST_PARITY_FAILED`); then the cost is measured and the shared
    budget admitted under the model pin (`MODEL_CHANGED`), and exactly the watched layers are placed (507 naming the
    card). An AI agent's arm on a blocking lens with no standing override waits for the operator (202,
    `jlens_ungated_use`); once approved, the override carries that approval's id."""
    actor = executing_actor()
    arm_actor = (jlens_watch_arming.ArmActor(kind="agent", approval_id=actor.approval_id,
                                             requested_by=actor.agent or "agent")
                 if actor is not None and actor.approval_id else jlens_watch_arming.ArmActor())
    result = await jlens_watch_arming.arm(db, watchlist_id, windows=body.windows,
                                          acknowledge_ungated=body.acknowledge_ungated, reason=body.reason,
                                          actor=arm_actor, executor=inference.run_model_work)
    armed = result["armed"]
    extra = armed.extra
    return ApiResponse.ok(WatchlistArmed(
        watchlist_id=armed.watchlist_id, windows=list(armed.windows), layers=list(armed.layers),
        layers_placed_now=result["placed_now"], cost_lines=result["cost_lines"], projection=result["projection"],
        lens_id=armed.lens_id, lens_gate=extra["lens_gate"], lens_gate_note=extra["lens_gate_note"],
        ungated_override=extra["ungated_override"], override_approval_id=extra["override_approval_id"],
        identity_check=extra["identity_check"], parity=result["parity"]))


@router.post("/watchlists/{watchlist_id}/disarm", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[WatchlistSummary], "description": "The disarmed watchlist"}})
async def disarm_watchlist(watchlist_id: WatchlistId, db: DbSession) -> ApiResponse:
    """Disarm a watchlist: its hooks go, and the lens layers nothing else needs are released (FR-047.7)."""
    row = await jlens_watch_arming.disarm(db, watchlist_id, "operator")
    return ApiResponse.ok(watchlist_summary(row, await _lens_id_for(db, row.lens_sha256)))


@router.delete("/watchlists/{watchlist_id}", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[WatchlistDeleted], "description": "The deleted watchlist"}})
async def delete_watchlist(watchlist_id: WatchlistId, db: DbSession) -> ApiResponse:
    """Delete a watchlist and its recorded results. Refused `JLENS_IN_USE` (409) while it is armed."""
    removed = await jlens_watch_arming.delete(db, watchlist_id)
    return ApiResponse.ok(WatchlistDeleted(watchlist_id=watchlist_id, events_removed=removed))


# --- 047: recorded watch results (FR-047.18, PD-047-7: no text) -------------------------------------------------


@router.get("/watch-events", response_model=PageResponse,
            responses={200: {"model": PageOf[RecordedWatchEvent],
                             "description": "Recorded watch results, newest first"}})
async def list_watch_events(
    db: DbSession,
    watchlist_id: Annotated[Optional[str], Query(max_length=24)] = None,
    since: Annotated[Optional[datetime], Query(description="ISO 8601")] = None,
    until: Annotated[Optional[datetime], Query(description="ISO 8601")] = None,
    fired_only: Annotated[bool, Query(description="Only results where a concept fired")] = False,
    cursor: Annotated[Optional[str], Query(max_length=2048)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> PageResponse:
    """One page of recorded J-Lens watch results, newest first, plus `meta.next`. Each is the stored
    `mi.probe.result/v1` object (`kind: "jlens"`) with its event id; concepts are named by index, never by text."""
    from miserver.api.pagination import decode_cursor, encode_cursor, page_meta

    after = decode_cursor("watch-events", cursor, arity=1)
    rows = await jlens_watch_store.page(db, watchlist_id=watchlist_id, since=since, until=until,
                                       fired_only=fired_only, after_id=int(after[0]) if after else None,
                                       limit=limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = encode_cursor("watch-events", [rows[-1].id]) if more and rows else None
    return PageResponse.page([jlens_watch_store.watch_summary(r) for r in rows], page_meta(next_cursor, limit))


@router.get("/watch-events/{event_id}", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[RecordedWatchEvent], "description": "One recorded watch result"}})
async def get_watch_event(event_id: Annotated[int, Path(ge=1)], db: DbSession) -> ApiResponse:
    """One recorded watch result: the stored object exactly, plus its event id. `WATCH_EVENT_NOT_FOUND` (404)."""
    row = await jlens_watch_store.get(db, event_id)
    if row is None:
        raise WatchEventNotFoundError(f"no recorded watch result has id {event_id}", details={"event_id": event_id})
    return ApiResponse.ok(jlens_watch_store.watch_summary(row))


@router.delete("/watch-events", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[WatchEventsCleared],
                                "description": "How many recorded watch results were removed"}})
async def clear_watch_events(
    db: DbSession,
    watchlist_id: Annotated[Optional[str], Query(max_length=24)] = None,
    all: Annotated[bool, Query(description="Clear every watchlist's results (required when no watchlist_id)")] = False,
) -> ApiResponse:
    """Delete one watchlist's recorded results (`watchlist_id`), or every watchlist's (`all=true`). A scope is
    required: with neither, `VALIDATION_ERROR` (422) and nothing is removed."""
    if watchlist_id is None and not all:
        raise ValidationError("name a watchlist_id, or pass all=true to clear every watchlist's results",
                              details={"scope": "required"})
    removed = await jlens_watch_store.clear(db, watchlist_id=None if all and watchlist_id is None else watchlist_id)
    return ApiResponse.ok(WatchEventsCleared(removed=removed, watchlist_id=watchlist_id))


# --- intervention profiles (ENH-016 048, FR-048.1, FR-048.5 to FR-048.7, FR-048.20) -----------------------------
#
# The six profile routes. Import, list, read and delete change nothing served; activation is gated for an agent
# (`jlens_intervention_activate`, FR-048.6) and its describer runs the activation's own refusals first; deactivation
# is never gated (FR-048.7). The service functions are resolved at call time (`jlens_profile_service.<name>`).

ProfileId = Annotated[str, Path(min_length=1, max_length=32, description="The profile id (`jp_` and 12 hex "
                                                                       "characters)")]


async def _lens_rows(db: Any, lens_ids: set[str]) -> dict[str, Any]:
    if not lens_ids:
        return {}
    rows = (await db.execute(select(JLensLens).where(JLensLens.id.in_(lens_ids)))).scalars().all()
    return {r.id: r for r in rows}


async def _profile_detail(db: Any, row: Any) -> JLensProfileDetail:
    return profile_detail_answer(row, (await _lens_rows(db, {row.lens_id})).get(row.lens_id))


@router.post("/profiles/import", response_model=ApiResponse, openapi_extra=object_body("Document"),
             responses={200: {"model": ApiResponse[JLensProfileDetail], "description": "The stored profile"}})
async def import_profile(
    request: Request, db: DbSession,
    scope: Annotated[Optional[Literal["block_output", "write"]], Query(
        description="Where the profile acts: `block_output` (default) or `write` (the block's two write matrices)")]
    = None,
) -> ApiResponse:
    """Import one `miworkbench.jlens-intervention-profile/v1` document (FR-048.1) as a `jp_` profile. The lens it
    names by its shipped SHA-256 must be imported (`JLENS_NOT_FOUND`); refused too: `JLENS_PRIMITIVE_UNSUPPORTED`,
    `JLENS_DIRECTION_BASIS_UNSUPPORTED`, `JLENS_DIRECTION_MISMATCH`, `JLENS_SWAP_DIRECTIONS_TOO_SIMILAR`,
    `JLENS_SHA256_MISMATCH` and a validation 422 naming each field. The same document again answers the stored
    profile. `scope` (query, optional): `block_output` (the default) or `write`, refused for a primitive that is not
    linear (`JLENS_WRITE_SCOPE_UNSUPPORTED`). Not gated: an import changes nothing served."""
    # DEBT-055-b: counted before it is parsed, against the definition-document bound (a runtime setting).
    document, _raw = await read_counted_object(
        request, int(_definition_bound()), setting="PROBE_DEFINITION_MAX_BYTES")
    row = await jlens_profile_service.import_(db, document, scope=scope)
    return ApiResponse.ok(await _profile_detail(db, row))


@router.get("/hub-documents", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[JLensHubDocumentIndex],
                             "description": "The documents index beside a published lens"}})
async def list_hub_documents(
    db: DbSession,
    repo_id: Annotated[str, Query(min_length=1, max_length=200, description="The repository holding the lens")],
    path_in_repo: Annotated[str, Query(min_length=1, max_length=500, description="The lens's directory in it")],
    revision: Annotated[Optional[str], Query(max_length=200, description="Branch, tag or commit; default `main`")]
    = None,
) -> ApiResponse:
    """The `documents-index.json` miWorkbench published beside a lens, read at the commit `revision` resolves to:
    each profile and watchlist file with its SHA-256 and the shipped lens digest it binds to, and whether miServer
    holds that lens (`lens_held`). `JLENS_HUB_INDEX_INVALID` (422) when the path holds no readable index. A read."""
    answer = await jlens_hub_documents.read_index(db, repo_id, path_in_repo, revision)
    return ApiResponse.ok(JLensHubDocumentIndex.model_validate(answer))


@router.post("/hub-documents/import", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensHubDocumentImported],
                              "description": "The imported profile or watchlist"}})
async def import_hub_document(body: Annotated[JLensHubDocumentImportRequest, Body()], db: DbSession) -> ApiResponse:
    """Import one profile or watchlist file published beside a lens on the Hub. The file must be listed in the
    lens directory's index (`JLENS_HUB_INDEX_INVALID`), its bytes must be the listed SHA-256
    (`JLENS_SHA256_MISMATCH`) and the lens it binds to must be imported here (`JLENS_HUB_LENS_NOT_HELD`, 409); then
    the ordinary profile or watchlist import runs with every refusal of its own. Imports stay inactive: nothing is
    activated or armed. Not gated."""
    done = await jlens_hub_documents.import_document(db, repo_id=body.repo_id, path_in_repo=body.path_in_repo,
                                                     file=body.file, revision=body.revision,
                                                     on_conflict=body.on_conflict)
    row = done.pop("row")
    key = "profile_id" if done["kind"] == "profile" else "watchlist_id"
    return ApiResponse.ok(JLensHubDocumentImported(**done, **{key: row.id}))


@router.get("/profiles", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[list[JLensProfileSummary]], "description": "Every stored profile"}})
async def list_profiles(db: DbSession) -> ApiResponse:
    """Every stored intervention profile, newest first, each with its lens's gate and whether it is active."""
    rows = (await db.execute(select(JLensProfile).order_by(JLensProfile.created_at.desc(), JLensProfile.id))
            ).scalars().all()
    lenses = await _lens_rows(db, {r.lens_id for r in rows})
    return ApiResponse.ok([profile_summary_answer(r, lenses.get(r.lens_id)) for r in rows])


@router.get("/profiles/{profile_id}", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[JLensProfileDetail], "description": "The profile"}})
async def get_profile(profile_id: ProfileId, db: DbSession) -> ApiResponse:
    """One profile. `JLENS_PROFILE_NOT_FOUND` (404) when no profile has this id."""
    return ApiResponse.ok(await _profile_detail(db, await jlens_profile_service.get(db, profile_id)))


@router.post("/profiles/{profile_id}/scope", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensProfileDetail], "description": "The profile"}})
async def set_profile_scope(profile_id: ProfileId, body: Annotated[JLensProfileScopeRequest, Body()],
                            db: DbSession) -> ApiResponse:
    """Set where an inactive profile acts (2026-12-19): `block_output` (the block's output, the default) or `write`
    (the output of the block's two write matrices before the residual add, which a weight edit of those matrices
    reproduces exactly). Refused: `JLENS_PROFILE_ACTIVE` (409; deactivate first), `JLENS_WRITE_SCOPE_UNSUPPORTED`
    (422; `write` serves `projective_ablation` and `coordinate_swap` only), `JLENS_PROFILE_NOT_FOUND` (404). The
    write points are found from the loaded model at activation. Not gated: an inactive profile serves nothing."""
    row = await jlens_profile_service.set_scope(db, profile_id, body.scope)
    return ApiResponse.ok(await _profile_detail(db, row))


@router.patch("/profiles/{profile_id}", response_model=ApiResponse,
              responses={200: {"model": ApiResponse[JLensProfileDetail], "description": "The renamed profile"}})
async def rename_profile(profile_id: ProfileId, body: Annotated[JLensProfileRenameRequest, Body()],
                         db: DbSession) -> ApiResponse:
    """Rename a profile (2026-12-19): `{name}`, trimmed, 1 to 128 characters (422 otherwise). Only the display name
    changes; the document, its digest, the scope and whether it is active stay as they were. Names need not be
    unique. `JLENS_PROFILE_NOT_FOUND` (404). Not gated: a name serves nothing."""
    row = await jlens_profile_service.rename(db, profile_id, body.name)
    return ApiResponse.ok(await _profile_detail(db, row))


@router.post("/profiles/{profile_id}/activate", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensProfileActivation], "description": "The active profile"},
                        **gated_responses(JLensProfileActivation)})
@requires_approval_when_agent("jlens_intervention_activate", describe=approval_facts.jlens_intervention_activate)
async def activate_profile(profile_id: ProfileId, db: DbSession, inference: InferenceServiceDep,
                           body: Annotated[JLensProfileActivateRequest, Body()] = JLensProfileActivateRequest()
                           ) -> ApiResponse:
    """Activate a profile on the served model (FR-048.5): it changes what the model writes on the profile's layers
    for every request until it is deactivated. Refused in order: `JLENS_NOT_MOUNTED`, `JLENS_UNGATED`,
    `JLENS_LENS_STALE`, `JLENS_DIRECTION_MISMATCH`, `JLENS_LAYER_BUDGET` (unless `acknowledge_layer_budget`),
    `JLENS_LAYER_CONTENTION` (naming the incumbent), and a missing card room; `JLENS_PROFILE_NOT_FOUND` (404). An AI
    agent's call waits for the operator (202, `jlens_intervention_activate`)."""
    await jlens_profile_service.get(db, profile_id)  # the route's 404 before the activation pipeline
    actor = executing_actor()
    answer = await jlens_profile_service.activate(
        db, inference, profile_id,
        # 049-C D1: `activated_by` is String(16) checked to ("operator", "agent"); the agent's name ("agent:…") is in
        # the approval record (`requested_by`), never in this column.
        actor="agent" if actor is not None else "operator",
        acknowledge_layer_budget=body.acknowledge_layer_budget, reason=body.reason,
        approval_id=actor.approval_id if actor is not None else None)
    return ApiResponse.ok(JLensProfileActivation.model_validate(answer))


@router.post("/profiles/{profile_id}/deactivate", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[JLensProfileDeactivation], "description": "The inactive profile"}})
async def deactivate_profile(profile_id: ProfileId, db: DbSession, request: Request) -> ApiResponse:
    """Deactivate a profile (FR-048.7): its hooks are inert at once, their handles removed, its claims (and no one
    else's) released, the steering epoch bumped. Never gated. `JLENS_PROFILE_NOT_FOUND` (404)."""
    await jlens_profile_service.get(db, profile_id)  # the route's 404
    answer = await jlens_profile_service.deactivate(
        db, profile_id, reason="agent" if is_agent_call(request) else "operator")
    return ApiResponse.ok(JLensProfileDeactivation.model_validate(answer))


@router.delete("/profiles/{profile_id}", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[JLensProfileDeleted], "description": "The deleted profile"}})
async def delete_profile(profile_id: ProfileId, db: DbSession, request: Request) -> ApiResponse:
    """Delete a profile's row and stored document. An active profile is deactivated first and the answer says so.
    Not gated: it removes an imported document, not recorded text. `JLENS_PROFILE_NOT_FOUND` (404)."""
    result = await jlens_profile_service.delete(db, profile_id,
                                                reason="agent" if is_agent_call(request) else "operator")
    return ApiResponse.ok(JLensProfileDeleted(**result))
