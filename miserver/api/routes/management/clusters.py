"""
Cluster management API endpoints (Feature 8).

Import `mistudio.cluster-definition/v1` documents (file/paste or Hugging Face
consume-only browse), list/activate/deactivate cluster-typed profiles, adjust
the lambda intensity dial, and re-export lossless definitions.
"""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Path, Query, Request
from pydantic import ValidationError as PydanticValidationError

from miserver.api.routes.management._bounded_body import object_body, read_counted_object
from miserver.api.dependencies import ClusterHubServiceDep, ClusterServiceDep
from miserver.api.schemas.cluster import (
    BUNDLE_KIND,
    DEFINITION_KIND,
    MAX_IMPORT_BYTES,
    ClusterBundleV1,
    ClusterDefinitionV1,
    ClusterImportItem,
    ClusterImportResult,
    ClusterListResponse,
    HubDefinitionRef,
    HubImportRequest,
    HubRepoInfo,
    SetIntensityRequest,
)
from miserver.api.schemas.common import ApiResponse
from miserver.core.error_reference import contract_errors
from miserver.core.errors import ValidationError
from miserver.core.document_versions import v1_view
from miserver.services.cluster_service import parse_cluster_document
from miserver.api.schemas.cluster_answers import (
    CLUSTER_DEFINITION_ID,
    CLUSTER_DEFINITION_V2_ID,
    ClusterActivated,
    ClusterDeactivated,
    ClusterDeleted,
    ClusterIntensitySet,
)

router = APIRouter(prefix="/api/clusters", tags=["clusters"])

ClusterId = Annotated[str, Path(description="Cluster profile ID")]


@router.get(
    "",
    response_model=ApiResponse[ClusterListResponse],
    summary="List imported clusters",
)
async def list_clusters(service: ClusterServiceDep) -> ApiResponse[ClusterListResponse]:
    """List cluster-typed profiles with bound state, warnings, and intensity."""
    clusters = await service.list_clusters()
    active = next((c.id for c in clusters if c.is_active), None)
    return ApiResponse.ok(
        ClusterListResponse(clusters=clusters, active_cluster_id=active)
    )


@router.post(
    "/import",
    response_model=ApiResponse[ClusterImportResult],
    summary="Import a cluster definition or bundle",
    openapi_extra=object_body("Payload", "Definition or bundle JSON"),
)
async def import_clusters(
    request: Request,
    service: ClusterServiceDep,
    on_conflict: str = Query("rename", pattern="^(rename|fail)$"),
    activate: bool = Query(False, description="Activate after import (single definition only)"),
) -> ApiResponse[ClusterImportResult]:
    """
    Import a `mistudio.cluster-definition/v1` document or a
    `mistudio.cluster-bundle/v1` (per-item isolated). Kind-keyed; strict
    validation against the frozen v1 contract.
    """
    # Size gate BEFORE parse (DEBT-055-b, 2026-12-28): a counted read refused past the cap before `json.loads`
    # sees a byte (it was `Body(...)`, read and parsed in full first). The answer shape is kept.
    from miserver.core.errors import ValidationError as _ValidationError

    try:
        payload, _raw = await read_counted_object(request, MAX_IMPORT_BYTES)
    except _ValidationError as exc:
        if (exc.details or {}).get("code") != "PAYLOAD_TOO_LARGE":
            raise
        return ApiResponse.fail(
            code="PAYLOAD_TOO_LARGE",
            message=f"Import exceeds {MAX_IMPORT_BYTES} bytes",
        )
    if len(json.dumps(payload, separators=(",", ":"))) > MAX_IMPORT_BYTES:
        return ApiResponse.fail(
            code="PAYLOAD_TOO_LARGE",
            message=f"Import exceeds {MAX_IMPORT_BYTES} bytes",
        )

    kind = payload.get("kind")
    try:
        if kind == BUNDLE_KIND:
            # Each item is checked by version in `import_bundle` (per-item isolation); the bundle wrapper reads
            # their v1 projections (ENH-018 049).
            projected = dict(payload)
            if isinstance(payload.get("definitions"), list):
                projected["definitions"] = [v1_view(d) if isinstance(d, dict) else d
                                            for d in payload["definitions"]]
            bundle = ClusterBundleV1.model_validate(projected)
            result = await service.import_bundle(bundle, raw_payload=payload, on_conflict=on_conflict)
        elif kind == DEFINITION_KIND:
            # ENH-018 049: version, scope, unit, sign and range are read or refused on the raw document first.
            definition = parse_cluster_document(payload)
            item = await service.import_definition(
                definition, raw_payload=payload,
                on_conflict=on_conflict, activate=activate,
            )
            result = ClusterImportResult(
                results=[item],
                imported=int(item.status in ("imported", "imported_unbound")),
                blocked=int(item.status == "blocked"),
                errors=int(item.status == "error"),
            )
        else:
            return ApiResponse.fail(
                code="UNKNOWN_KIND",
                message=(
                    f"kind {kind!r} is not a supported cluster document "
                    f"(expected {DEFINITION_KIND!r} or {BUNDLE_KIND!r})"
                ),
            )
    except PydanticValidationError as e:
        # Debt D-R1-a: a 422 (raised through `miserver_error_handler`), not 200 + `success: false`;
        # and `contract_errors` drops each error's `input`, which for a model-level validator
        # is the whole document.
        raise ValidationError(
            f"Payload does not match the v1 contract: {e.error_count()} error(s)",
            details={"errors": contract_errors(e, 10)},
        ) from e
    return ApiResponse.ok(result)


# ── Hugging Face consume-only ────────────────────────────────────────────────

@router.get(
    "/hub/search",
    response_model=ApiResponse[list[HubRepoInfo]],
    summary="Search public cluster packs on Hugging Face",
)
async def hub_search(
    hub: ClusterHubServiceDep,
    q: str | None = Query(None, description="Free-text query"),
    base_model: str | None = Query(None, description="Filter by base model id"),
    limit: int = Query(30, ge=1, le=50),
) -> ApiResponse[list[HubRepoInfo]]:
    """Anonymous, tag-filtered (`mistudio-cluster-definition`) repo search."""
    return ApiResponse.ok(await hub.search(query=q, base_model=base_model, limit=limit))


@router.get(
    "/hub/{repo_id:path}/definitions",
    response_model=ApiResponse[list[HubDefinitionRef]],
    summary="List a repo's cluster definitions",
)
async def hub_definitions(
    hub: ClusterHubServiceDep,
    repo_id: str = Path(..., description="Hub repo id (org/name)"),
    revision: str | None = Query(None),
) -> ApiResponse[list[HubDefinitionRef]]:
    """manifest.jsonl preferred; falls back to loose *.cluster.json files."""
    return ApiResponse.ok(await hub.list_definitions(repo_id, revision=revision))


@router.post(
    "/hub/import",
    response_model=ApiResponse[ClusterImportItem],
    summary="Import one definition from a Hub repo",
)
async def hub_import(
    request: HubImportRequest,
    hub: ClusterHubServiceDep,
    service: ClusterServiceDep,
) -> ApiResponse[ClusterImportItem]:
    """Fetch, validate, and import a single `.cluster.json` (anonymous)."""
    definition, raw_payload, hub_ref = await hub.fetch_definition(
        request.repo_id, request.filename, revision=request.revision
    )
    item = await service.import_definition(
        definition, raw_payload=raw_payload,
        hub_ref=hub_ref, activate=request.activate,
        on_conflict=request.on_conflict,
    )
    return ApiResponse.ok(item)


# ── Activation / intensity / export ─────────────────────────────────────────

@router.post(
    "/{cluster_id}/activate",
    response_model=ApiResponse[dict[str, Any]],
    responses={200: {"model": ApiResponse[ClusterActivated],
                     "description": "The activation outcome: steering applied, sensing armed"}},
    summary="Activate a cluster (hard compatibility gate)",
)
async def activate_cluster(
    cluster_id: ClusterId, service: ClusterServiceDep
) -> ApiResponse[dict[str, Any]]:
    """All members apply at directional(strength, sign) * lambda (core/steering_sign.py); a value outside the
    steering range refuses the activation (STEERING_STRENGTH_OUT_OF_RANGE, never clamped). Blocks on
    feature-space mismatch or out-of-bounds member indices."""
    return ApiResponse.ok(await service.activate(cluster_id))


@router.post(
    "/{cluster_id}/deactivate",
    response_model=ApiResponse[dict[str, Any]],
    responses={200: {"model": ApiResponse[ClusterDeactivated],
                     "description": "Whether the cluster's live steering was cleared"}},
    summary="Deactivate a cluster",
)
async def deactivate_cluster(
    cluster_id: ClusterId, service: ClusterServiceDep
) -> ApiResponse[dict[str, Any]]:
    return ApiResponse.ok(await service.deactivate(cluster_id))


@router.delete(
    "/{cluster_id}",
    response_model=ApiResponse[dict[str, Any]],
    responses={200: {"model": ApiResponse[ClusterDeleted],
                     "description": "The deleted cluster and whether it was active"}},
    summary="Delete a cluster profile",
)
async def delete_cluster(
    cluster_id: ClusterId, service: ClusterServiceDep
) -> ApiResponse[dict[str, Any]]:
    """Permanently removes the cluster (and its sensing events via FK
    cascade). Deleting the active cluster deactivates it first — live
    steering is cleared and sensing disarmed."""
    return ApiResponse.ok(await service.delete(cluster_id))


@router.put(
    "/active/intensity",
    response_model=ApiResponse[dict[str, Any]],
    responses={200: {"model": ApiResponse[ClusterIntensitySet],
                     "description": "The active cluster's new lambda and whether it was re-applied"}},
    summary="Set the ACTIVE cluster's intensity (GLOBAL dial)",
)
async def set_active_intensity(
    request: SetIntensityRequest, service: ClusterServiceDep
) -> ApiResponse[dict[str, Any]]:
    """
    GLOBAL: persists lambda on the active cluster and re-applies steering.
    Per-request isolation is the OpenAI-API `steering_intensity` extension
    (Feature 10) — this endpoint serves the Admin UI and MCP tools.
    """
    active = await service.get_active_cluster()
    if active is None:
        return ApiResponse.fail(
            code="NO_ACTIVE_CLUSTER",
            message="No cluster profile is currently active",
        )
    return ApiResponse.ok(
        await service.set_intensity(active.id, request.intensity, reapply=request.reapply)
    )


@router.put(
    "/{cluster_id}/intensity",
    response_model=ApiResponse[dict[str, Any]],
    responses={200: {"model": ApiResponse[ClusterIntensitySet],
                     "description": "The cluster's new lambda and whether it was re-applied"}},
    summary="Set a cluster's intensity (lambda)",
)
async def set_intensity(
    cluster_id: ClusterId,
    request: SetIntensityRequest,
    service: ClusterServiceDep,
) -> ApiResponse[dict[str, Any]]:
    return ApiResponse.ok(
        await service.set_intensity(cluster_id, request.intensity, reapply=request.reapply)
    )


@router.get(
    "/{cluster_id}/export",
    summary="Re-export the lossless original definition",
    response_model=dict[str, Any],
    responses={200: {"description": "The stored cluster definition, losslessly (no envelope)",
                     "content": {"application/json": {"schema": {"oneOf": [{"$ref": CLUSTER_DEFINITION_ID}, {"$ref": CLUSTER_DEFINITION_V2_ID}]}}}}},
)
async def export_cluster(
    cluster_id: ClusterId, service: ClusterServiceDep
) -> dict[str, Any]:
    """Returns the raw `mistudio.cluster-definition/v1` document (no envelope —
    the response IS the portable artifact). Deliberately NO response_model:
    the mirror's extra="ignore" would strip unknown additive fields from
    newer producers (round-2 find)."""
    return await service.export_definition(cluster_id)
