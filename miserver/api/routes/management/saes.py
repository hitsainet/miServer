"""
SAE management API endpoints.

Provides endpoints for downloading, attaching, steering, and managing SAEs.
"""

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Path, Query, Request

from miserver.api.approval_gate import refuse_agent_token
from miserver.api.dependencies import MonitoringServiceDep, SAEServiceDep
from miserver.sockets.progress import progress_emitter
from miserver.api.schemas.common import SAE_ID_MAX_LENGTH, ApiResponse
from miserver.api.schemas.sae import (
    AttachedEntrySchema,
    AttachmentStatusSet,
    AttachResponse,
    AttachSAERequest,
    AttachSetRequest,
    AttachSetResponse,
    CancelResponse,
    CompatibilityResult,
    SAEEncodeFacts,
    SAEEncodeRefusal,
    DeleteResponse,
    DetachResponse,
    DownloadResponse,
    DownloadSAERequest,
    MonitoringRequest,
    PreviewSAERequest,
    PreviewSAEResponse,
    SAEFileInfo,
    SAEListResponse,
    SAEMetadata,
    SteeringBatchRequest,
    SteeringRequest,
    SteeringFeatureNorm,
    SteeringRangeInfo,
    SteeringStatus,
)
from miserver.api.schemas.sae import AttachmentStatus as AttachmentStatusSchema

router = APIRouter(prefix="/api/saes", tags=["saes"])


# Type alias for SAE ID path parameter
SAEId = Annotated[str, Path(description="SAE ID", max_length=SAE_ID_MAX_LENGTH)]


def _with_encode(service: Any, sae: Any) -> SAEMetadata:
    """The SAE answer with its encode facts (ENH-018 049): the SAE page and `miserver_list_saes`/`miserver_sae` read
    them here, with no model loaded."""
    encode, refusal = service.encode_facts(sae)
    return SAEMetadata.from_sae(sae).model_copy(update={
        "encode": SAEEncodeFacts.model_validate(encode) if encode else None,
        "encode_refusal": SAEEncodeRefusal.model_validate(refusal) if refusal else None,
    })


@router.get(
    "",
    response_model=ApiResponse[SAEListResponse],
    summary="List all SAEs",
    description="Returns a list of all downloaded SAEs and current attachment status.",
)
async def list_saes(
    service: SAEServiceDep,
) -> ApiResponse[SAEListResponse]:
    """
    List all downloaded SAEs.

    Returns all SAEs in the database and their current status,
    along with the current attachment status.
    """
    saes = await service.list_saes()
    attachment = service.get_attachment_status()

    response = SAEListResponse(
        saes=[_with_encode(service, s) for s in saes],
        total=len(saes),
        attachment=AttachmentStatusSchema(
            is_attached=attachment.is_attached,
            sae_id=attachment.sae_id,
            layer=attachment.layer,
            memory_usage_mb=attachment.memory_usage_mb,
            steering_enabled=attachment.steering_enabled,
            monitoring_enabled=attachment.monitoring_enabled,
            steering_apply_count=attachment.steering_apply_count,
        ),
    )
    return ApiResponse.ok(response)


@router.post(
    "/download",
    response_model=ApiResponse[DownloadResponse],
    status_code=202,
    summary="Download an SAE",
    description="Start downloading an SAE from HuggingFace.",
)
async def download_sae(
    request: DownloadSAERequest,
    service: SAEServiceDep,
    http: Request,
) -> ApiResponse[DownloadResponse]:
    """
    Start downloading an SAE.

    Downloads the SAE from HuggingFace in the background.
    If file_path is provided, only that specific SAE is downloaded.
    Progress updates are sent via WebSocket.

    Returns status indicating actual state:
    - "downloading": New download started
    - "cached": SAE already downloaded
    - "attached": SAE already attached to model
    - "already_downloading": Download already in progress

    ENH-014 PW1 (BRD D1): an AI agent's body carrying `hf_token` is refused (403 `hf_token_from_agent`) before the
    Hub is called; miServer uses the saved token.
    """
    refuse_agent_token(http, request.hf_token)
    result = await service.start_download(
        repository_id=request.repository_id,
        revision=request.revision,
        file_path=request.file_path,
        token=request.hf_token,
    )
    return ApiResponse.ok(DownloadResponse(
        sae_id=result.sae_id,
        status=result.status,
        message=result.message,
    ))


@router.post(
    "/{sae_id}/cancel",
    response_model=ApiResponse[CancelResponse],
    summary="Cancel SAE download",
    description="Cancel an in-progress SAE download.",
)
async def cancel_download(
    sae_id: SAEId,
    service: SAEServiceDep,
) -> ApiResponse[CancelResponse]:
    """
    Cancel an in-progress SAE download.

    Only works for SAEs with status: downloading.
    The SAE's status will be changed to error.
    """
    sae = await service.cancel_download(sae_id)
    return ApiResponse.ok(CancelResponse(
        sae_id=sae.id,
        status=sae.status.value,
        message="Download cancelled" if sae.status.value == "error" else "Download not in progress",
    ))


@router.post(
    "/preview",
    response_model=ApiResponse[PreviewSAEResponse],
    summary="Preview SAE repository",
    description="List SAE files in a HuggingFace repository without downloading.",
)
async def preview_sae_repository(
    request: PreviewSAERequest,
    service: SAEServiceDep,
    http: Request,
) -> ApiResponse[PreviewSAEResponse]:
    """
    Preview SAE repository contents.

    Lists all SAE files available in the repository, including
    layer information and file sizes. ENH-014 PW1 (BRD D1): an AI agent's body carrying `hf_token` is refused
    (403 `hf_token_from_agent`).
    """
    refuse_agent_token(http, request.hf_token)
    result = await service.preview_repository(
        repository_id=request.repository_id,
        revision=request.revision,
        token=request.hf_token,
    )
    return ApiResponse.ok(PreviewSAEResponse(
        repository_id=result["repository_id"],
        revision=result["revision"],
        model_id=result.get("model_id"),
        files=[
            SAEFileInfo(
                path=f["path"],
                size_bytes=f["size_bytes"],
                layer=f.get("layer"),
                width=f.get("width"),
            )
            for f in result["files"]
        ],
        total_files=result["total_files"],
    ))


@router.get(
    "/attachment",
    response_model=ApiResponse[AttachmentStatusSchema],
    summary="Get attachment status",
    description="Get the current SAE attachment status.",
)
async def get_attachment_status(
    service: SAEServiceDep,
) -> ApiResponse[AttachmentStatusSchema]:
    """
    Get current SAE attachment status.

    Returns information about the currently attached SAE,
    or indicates no SAE is attached.
    """
    status = service.get_attachment_status()
    return ApiResponse.ok(AttachmentStatusSchema(
        is_attached=status.is_attached,
        sae_id=status.sae_id,
        layer=status.layer,
        memory_usage_mb=status.memory_usage_mb,
        steering_enabled=status.steering_enabled,
        monitoring_enabled=status.monitoring_enabled,
        steering_apply_count=status.steering_apply_count,
    ))


@router.get(
    "/attachments",
    response_model=ApiResponse[AttachmentStatusSet],
    summary="Get multi-SAE attachment status",
    description=(
        "Get the plural attachment status across all attached (sae_id, layer) "
        "entries (Feature 12 multi-SAE circuit serving)."
    ),
)
async def get_attachment_status_set(
    service: SAEServiceDep,
) -> ApiResponse[AttachmentStatusSet]:
    """Get the plural attachment status (all attached SAEs)."""
    from miserver.core.config import settings

    status = service.get_attachment_status_set()
    return ApiResponse.ok(AttachmentStatusSet(
        is_attached=status.is_attached,
        count=status.count,
        entries=[
            AttachedEntrySchema(
                sae_id=e.sae_id,
                layer=e.layer,
                memory_usage_mb=e.memory_usage_mb,
                steering_enabled=e.steering_enabled,
                monitoring_enabled=e.monitoring_enabled,
                steering_apply_count=e.steering_apply_count,
            )
            for e in status.entries
        ],
        total_memory_usage_mb=status.total_memory_usage_mb,
        vram_envelope_mb=int(settings.MULTISAE_VRAM_ENVELOPE_MB),
        vram_warning=(
            status.total_memory_usage_mb is not None
            and status.total_memory_usage_mb > int(settings.MULTISAE_VRAM_ENVELOPE_MB)
        ),
    ))


@router.post(
    "/attach-set",
    response_model=ApiResponse[AttachSetResponse],
    summary="Attach a set of SAEs (multi-SAE)",
    description=(
        "Attach several SAEs at once for cross-layer circuit serving. Loads "
        "only the referenced SAEs (fp16) and installs one hook per "
        "(sae_id, layer). Idempotent per key."
    ),
)
async def attach_sae_set(
    request: AttachSetRequest,
    service: SAEServiceDep,
) -> ApiResponse[AttachSetResponse]:
    """Attach a multi-SAE set for circuit serving (Feature 12)."""
    result = await service.attach_set(
        [(item.sae_id, item.layer) for item in request.saes]
    )
    return ApiResponse.ok(AttachSetResponse(
        status=result["status"],
        entries=result["entries"],
        attached_count=result["attached_count"],
        total_memory_usage_mb=result["total_memory_usage_mb"],
        vram_envelope_mb=result["vram_envelope_mb"],
        vram_warning=result["vram_warning"],
    ))


# =============================================================================
# Steering endpoints (MUST be before /{sae_id} routes to avoid path conflicts)
# =============================================================================


async def _emit_steering_update(service: "SAEServiceDep", enabled: bool) -> None:
    """Emit steering:update WebSocket event after steering changes.

    The event has no SAE field and describes the FIRST attached SAE (DEF-8). Its switch is read from that SAE, so a
    write naming another attached SAE never broadcasts that SAE's switch beside the first SAE's values (review S-7
    F1); without a target the route's ``enabled`` already is the first SAE's state."""
    first = service.steering_target()
    if first is not None and first.sae is not None:
        enabled = bool(first.sae.is_steering_enabled)
    values = service.get_steering_values() if service.get_attachment_status().is_attached else {}
    str_values = {str(k): v for k, v in values.items()}
    await progress_emitter.emit_steering_changed(
        enabled=enabled,
        values=str_values,
        active_count=len(values),
    )


# DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7): the attached SAE the global steering routes act on. Neither
# named -> the first attached, as before; a name matching no attached entry, or several, is refused.
TargetSae = Annotated[Optional[str], Query(max_length=SAE_ID_MAX_LENGTH,
                                           description="The attached SAE to act on (default: the first attached)")]
TargetLayer = Annotated[Optional[int], Query(ge=0, description="The layer of the attached SAE to act on")]


def _status(service, enabled: bool, values: dict[int, float], sae_id: Optional[str],
            layer: Optional[int]) -> SteeringStatus:
    """The answer, naming the attached entry the values belong to (null when none is attached)."""
    entry = service.steering_target(sae_id, layer)
    return SteeringStatus(enabled=enabled, values=values,
                          sae_id=entry.sae_id if entry is not None else None,
                          layer=entry.layer if entry is not None else None,
                          norms=_norms(entry, values), range=_range_info())


def _range_info() -> SteeringRangeInfo:
    from miserver.core import threshold_sources
    from miserver.core.steering_range import STEERING_RANGE

    return SteeringRangeInfo(value=STEERING_RANGE, source=threshold_sources.source_of("STEERING_RANGE"))


def _norms(entry, values: dict[int, float]) -> dict[int, SteeringFeatureNorm]:
    """‖d_i‖ and |s_i|·‖d_i‖ for each steered feature (ENH-018 049 FR-049.15)."""
    if entry is None or not values:
        return {}
    w_dec = entry.sae.W_dec
    out: dict[int, SteeringFeatureNorm] = {}
    for idx, strength in values.items():
        i = int(idx)
        if not 0 <= i < w_dec.shape[0]:
            continue
        norm = float(w_dec[i, :].float().norm().item())
        out[i] = SteeringFeatureNorm(decoder_norm=norm, push_norm=abs(float(strength)) * norm)
    return out


@router.get(
    "/steering",
    response_model=ApiResponse[SteeringStatus],
    summary="Get steering status",
    description="Get current steering configuration.",
)
async def get_steering(
    service: SAEServiceDep,
    sae_id: TargetSae = None,
    layer: TargetLayer = None,
) -> ApiResponse[SteeringStatus]:
    """
    Get current steering status.

    Returns whether steering is enabled and current steering values, and the attached SAE they belong to.
    """
    entry = service.steering_target(sae_id, layer)
    if entry is None:
        return ApiResponse.ok(SteeringStatus(enabled=False, values={}, range=_range_info()))
    return ApiResponse.ok(_status(service, entry.sae.is_steering_enabled,
                                  service.get_steering_values(sae_id=sae_id, layer=layer), sae_id, layer))


@router.post(
    "/steering",
    response_model=ApiResponse[SteeringStatus],
    summary="Set steering value",
    description="Set steering value for a single feature.",
)
async def set_steering(
    request: SteeringRequest,
    service: SAEServiceDep,
) -> ApiResponse[SteeringStatus]:
    """
    Set steering value for a feature.

    Positive values amplify the feature, negative values suppress it.
    """
    target = {"sae_id": request.sae_id, "layer": request.layer}
    service.set_steering(request.feature_idx, request.value, **target)
    service.enable_steering(True, **target)

    await _emit_steering_update(service, True)
    return ApiResponse.ok(_status(service, True, service.get_steering_values(**target), **target))


@router.post(
    "/steering/batch",
    response_model=ApiResponse[SteeringStatus],
    summary="Set multiple steering values",
    description="Set steering values for multiple features at once.",
)
async def set_steering_batch(
    request: SteeringBatchRequest,
    service: SAEServiceDep,
) -> ApiResponse[SteeringStatus]:
    """
    Set steering values for multiple features.

    More efficient than setting individually when configuring many features.
    """
    target = {"sae_id": request.sae_id, "layer": request.layer}
    service.set_steering_batch(request.steering, **target)
    service.enable_steering(True, **target)

    await _emit_steering_update(service, True)
    return ApiResponse.ok(_status(service, True, service.get_steering_values(**target), **target))


@router.post(
    "/steering/enable",
    response_model=ApiResponse[SteeringStatus],
    summary="Enable steering",
    description="Enable steering to apply configured feature strengths.",
)
async def enable_steering(
    service: SAEServiceDep,
    sae_id: TargetSae = None,
    layer: TargetLayer = None,
) -> ApiResponse[SteeringStatus]:
    """
    Enable steering.

    Activates the steering configuration so feature strengths are applied
    during inference.
    """
    service.enable_steering(True, sae_id=sae_id, layer=layer)
    values = service.get_steering_values(sae_id=sae_id, layer=layer)

    await _emit_steering_update(service, True)
    return ApiResponse.ok(_status(service, True, values, sae_id, layer))


@router.post(
    "/steering/disable",
    response_model=ApiResponse[SteeringStatus],
    summary="Disable steering",
    description="Disable steering without clearing values.",
)
async def disable_steering(
    service: SAEServiceDep,
    sae_id: TargetSae = None,
    layer: TargetLayer = None,
) -> ApiResponse[SteeringStatus]:
    """
    Disable steering.

    Steering values are preserved but not applied during inference.
    """
    service.enable_steering(False, sae_id=sae_id, layer=layer)
    values = service.get_steering_values(sae_id=sae_id, layer=layer)

    await _emit_steering_update(service, False)
    return ApiResponse.ok(_status(service, False, values, sae_id, layer))


@router.delete(
    "/steering/{feature_idx}",
    response_model=ApiResponse[SteeringStatus],
    summary="Clear single feature steering",
    description="Clear steering for a single feature.",
)
async def clear_feature_steering(
    feature_idx: int,
    service: SAEServiceDep,
    sae_id: TargetSae = None,
    layer: TargetLayer = None,
) -> ApiResponse[SteeringStatus]:
    """
    Clear steering for a single feature.

    Removes steering configuration for the specified feature index.  If that was
    the last steered feature, steering is disabled so the reported state is not
    "enabled" with an empty (no-op) delta.
    """
    service.clear_steering(feature_idx, sae_id=sae_id, layer=layer)
    values = service.get_steering_values(sae_id=sae_id, layer=layer)

    # Disable steering if nothing remains steered.
    if not values:
        service.enable_steering(False, sae_id=sae_id, layer=layer)
        enabled = False
    else:
        entry = service.steering_target(sae_id, layer)
        enabled = bool(entry is not None and entry.sae.is_steering_enabled)

    await _emit_steering_update(service, enabled)
    return ApiResponse.ok(_status(service, enabled, values, sae_id, layer))


@router.delete(
    "/steering",
    response_model=ApiResponse[SteeringStatus],
    summary="Clear all steering",
    description="Clear all steering values.",
)
async def clear_steering(
    service: SAEServiceDep,
    sae_id: TargetSae = None,
    layer: TargetLayer = None,
) -> ApiResponse[SteeringStatus]:
    """
    Clear all steering values.

    Removes all feature steering configurations and disables steering so the
    reported state matches reality (previously the response said enabled=false
    while steering remained enabled with an empty — hence no-op — delta).
    """
    service.clear_steering(sae_id=sae_id, layer=layer)
    service.enable_steering(False, sae_id=sae_id, layer=layer)

    await _emit_steering_update(service, False)
    return ApiResponse.ok(_status(service, False, {}, sae_id, layer))


# =============================================================================
# Monitoring endpoints (MUST be before /{sae_id} routes)
# =============================================================================


@router.post(
    "/monitoring",
    response_model=ApiResponse[None],
    summary="Configure monitoring (deprecated)",
    description="Enable or disable feature activation monitoring. Deprecated (ENH-014 PW1, decision PW1-D19): use "
                "POST /api/monitoring/configure, which reaches the same MonitoringService.configure. This alias has "
                "no known caller and is retired in a later release.",
    deprecated=True,
)
async def configure_monitoring(
    request: MonitoringRequest,
    monitoring: MonitoringServiceDep,
) -> ApiResponse[None]:
    """
    Configure feature monitoring.

    When enabled, feature activations are captured during forward passes.
    Optionally specify specific features to monitor for efficiency.

    Delegates to MonitoringService.configure so the monitored-feature list is
    set in a single place — both on the SAE (which positionally compacts the
    captured activations) and on the MonitoringService (which maps those
    positions back to real feature indices).  Setting only the SAE side here
    (as this endpoint previously did) desynced the two and made the history and
    statistics report positions 0..N-1 as if they were feature indices.
    """
    monitoring.configure(enabled=request.enabled, features=request.features)
    return ApiResponse.ok(None)


# =============================================================================
# SAE-specific endpoints (with {sae_id} path parameter)
# =============================================================================


@router.get(
    "/{sae_id}",
    response_model=ApiResponse[SAEMetadata],
    summary="Get SAE details",
    description="Returns details for a single SAE.",
)
async def get_sae(
    sae_id: SAEId,
    service: SAEServiceDep,
) -> ApiResponse[SAEMetadata]:
    """
    Get details for a single SAE.

    Args:
        sae_id: The SAE's unique identifier.
    """
    sae = await service.get_sae(sae_id)
    return ApiResponse.ok(_with_encode(service, sae))


@router.delete(
    "/{sae_id}",
    response_model=ApiResponse[DeleteResponse],
    summary="Delete an SAE",
    description="Delete an SAE from disk and database.",
)
async def delete_sae(
    sae_id: SAEId,
    service: SAEServiceDep,
) -> ApiResponse[DeleteResponse]:
    """
    Delete an SAE.

    Removes the SAE from the database and deletes cached files.
    Cannot delete an SAE that is currently attached.
    """
    result = await service.delete_sae(sae_id)
    return ApiResponse.ok(DeleteResponse(
        status=result["status"],
        sae_id=result["sae_id"],
        freed_disk_mb=result["freed_disk_mb"],
    ))


@router.get(
    "/{sae_id}/compatibility",
    response_model=ApiResponse[CompatibilityResult],
    summary="Check SAE compatibility",
    description="Check if an SAE is compatible with the currently loaded model.",
)
async def check_compatibility(
    sae_id: SAEId,
    layer: int,
    service: SAEServiceDep,
) -> ApiResponse[CompatibilityResult]:
    """
    Check SAE compatibility with loaded model.

    Validates dimensions, layer range, and trained model match.
    """
    result = await service.check_compatibility(sae_id, layer)
    return ApiResponse.ok(CompatibilityResult(
        compatible=result.compatible,
        errors=result.errors,
        warnings=result.warnings,
        encode=result.encode,
        encode_refusal=result.encode_refusal,
    ))


@router.post(
    "/{sae_id}/attach",
    response_model=ApiResponse[AttachResponse],
    summary="Attach an SAE",
    description="Attach an SAE to the currently loaded model.",
)
async def attach_sae(
    sae_id: SAEId,
    request: AttachSAERequest,
    service: SAEServiceDep,
) -> ApiResponse[AttachResponse]:
    """
    Attach an SAE to the model.

    Loads the SAE into GPU memory and installs a forward hook
    at the specified layer.
    """
    result = await service.attach_sae(sae_id, request.layer)
    # RR-9 (2026-11-21): the socket event the admin UI listens for. It had no caller anywhere.
    await progress_emitter.emit_sae_attached(
        sae_id=result["sae_id"], layer=result["layer"], memory_mb=result["memory_usage_mb"])
    return ApiResponse.ok(AttachResponse(
        status=result["status"],
        sae_id=result["sae_id"],
        layer=result["layer"],
        memory_usage_mb=result["memory_usage_mb"],
        warnings=result.get("warnings", []),
        layer_module_path=result.get("layer_module_path"),
    ))


@router.post(
    "/{sae_id}/detach",
    response_model=ApiResponse[DetachResponse],
    summary="Detach an SAE",
    description="Detach an SAE from the model.",
)
async def detach_sae(
    sae_id: SAEId,
    service: SAEServiceDep,
) -> ApiResponse[DetachResponse]:
    """
    Detach an SAE from the model.

    Removes the forward hook and frees GPU memory.
    """
    result = await service.detach_sae(sae_id)
    # RR-9: as for attach. An unload's detaches emit theirs from `unload_teardown`.
    await progress_emitter.emit_sae_detached(sae_id=result["sae_id"])
    return ApiResponse.ok(DetachResponse(
        status=result["status"],
        sae_id=result["sae_id"],
        memory_freed_mb=result["memory_freed_mb"],
        deactivated_circuits=result.get("deactivated_circuits", []),
        deactivated_profiles=result.get("deactivated_profiles", []),
        warnings=result.get("warnings", []),
    ))
