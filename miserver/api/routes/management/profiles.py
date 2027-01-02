"""
Profile management API endpoints.

Provides endpoints for creating, updating, activating, and deleting
steering configuration profiles. Includes import/export for miWorkbench compatibility.
"""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Path, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError

from miserver.api.routes.management._bounded_body import object_body, read_counted_object
from miserver.api.dependencies import ProfileServiceDep
from miserver.api.schemas.common import SAE_ID_MAX_LENGTH, ApiResponse
from miserver.api.schemas.profile import (
    ActivateProfileRequest,
    ActivateProfileResponse,
    CreateProfileRequest,
    DeactivateProfileResponse,
    DeleteProfileResponse,
    ProfileListResponse,
    ProfileResponse,
    SaveCurrentRequest,
    UpdateProfileRequest,
)

router = APIRouter(prefix="/api/profiles", tags=["profiles"])


# Type alias for profile ID path parameter
ProfileId = Annotated[str, Path(description="Profile ID")]


@router.get(
    "",
    response_model=ApiResponse[ProfileListResponse],
    summary="List all profiles",
    description="Get all steering configuration profiles.",
)
async def list_profiles(
    service: ProfileServiceDep,
) -> ApiResponse[ProfileListResponse]:
    """
    List all profiles.

    Returns all steering configuration profiles ordered by name.
    Includes the currently active profile ID if one is set.
    """
    profiles = await service.list_profiles()
    active = await service.get_active_profile()

    return ApiResponse.ok(ProfileListResponse(
        profiles=[ProfileResponse.from_profile(p) for p in profiles],
        total=len(profiles),
        active_profile_id=active.id if active else None,
    ))


@router.post(
    "",
    response_model=ApiResponse[ProfileResponse],
    summary="Create a profile",
    description="Create a new steering configuration profile.",
)
async def create_profile(
    request: CreateProfileRequest,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse]:
    """
    Create a new profile.

    Creates a profile with the specified name and optional steering values.
    The profile is not activated until explicitly requested.
    """
    profile = await service.create_profile(
        name=request.name,
        description=request.description,
        steering=request.steering,
        model_id=request.model_id,
        sae_id=request.sae_id,
        layer=request.layer,
    )

    return ApiResponse.ok(ProfileResponse.from_profile(profile))


@router.post(
    "/save-current",
    response_model=ApiResponse[ProfileResponse],
    summary="Save current steering as profile",
    description="Save the current SAE steering configuration as a new profile.",
)
async def save_current_steering(
    request: SaveCurrentRequest,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse]:
    """
    Save current steering as a profile.

    Creates a new profile from the currently active SAE's steering values.
    Requires an SAE to be attached.
    """
    profile = await service.save_current_steering(
        name=request.name,
        description=request.description,
    )

    return ApiResponse.ok(ProfileResponse.from_profile(profile))


@router.get(
    "/active",
    response_model=ApiResponse[ProfileResponse | None],
    summary="Get active profile",
    description="Get the currently active profile, if any.",
)
async def get_active_profile(
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse | None]:
    """
    Get the currently active profile.

    Returns the active profile or null if no profile is active.
    """
    active = await service.get_active_profile()
    if active:
        return ApiResponse.ok(ProfileResponse.from_profile(active))
    return ApiResponse.ok(None)


@router.get(
    "/{profile_id}",
    response_model=ApiResponse[ProfileResponse],
    summary="Get a profile",
    description="Get a single profile by ID.",
)
async def get_profile(
    profile_id: ProfileId,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse]:
    """
    Get a profile by ID.

    Returns the profile with the specified ID.
    """
    profile = await service.get_profile(profile_id)
    return ApiResponse.ok(ProfileResponse.from_profile(profile))


@router.patch(
    "/{profile_id}",
    response_model=ApiResponse[ProfileResponse],
    summary="Update a profile",
    description="Update an existing profile's properties.",
)
async def update_profile(
    profile_id: ProfileId,
    request: UpdateProfileRequest,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse]:
    """
    Update a profile.

    Updates the specified properties of an existing profile.
    Only provided fields are updated.
    """
    profile = await service.update_profile(
        profile_id=profile_id,
        name=request.name,
        description=request.description,
        steering=request.steering,
        model_id=request.model_id,
        sae_id=request.sae_id,
        layer=request.layer,
        barrier_ids=request.barrier_ids,
    )

    return ApiResponse.ok(ProfileResponse.from_profile(profile))


@router.post(
    "/{profile_id}/activate",
    response_model=ApiResponse[ActivateProfileResponse],
    summary="Activate a profile",
    description="Activate a profile and optionally apply its steering values.",
)
async def activate_profile(
    profile_id: ProfileId,
    request: ActivateProfileRequest,
    service: ProfileServiceDep,
) -> ApiResponse[ActivateProfileResponse]:
    """
    Activate a profile.

    Sets the profile as active and optionally applies its steering
    values to the currently attached SAE.
    """
    result = await service.activate_profile(
        profile_id=profile_id,
        apply_steering=request.apply_steering,
    )

    return ApiResponse.ok(ActivateProfileResponse(
        profile_id=result["profile_id"],
        applied_steering=result["applied_steering"],
        feature_count=result["feature_count"],
    ))


@router.post(
    "/{profile_id}/deactivate",
    response_model=ApiResponse[DeactivateProfileResponse],
    summary="Deactivate a profile",
    description="Deactivate a profile and optionally clear steering values.",
)
async def deactivate_profile(
    profile_id: ProfileId,
    service: ProfileServiceDep,
    clear_steering: bool = True,
) -> ApiResponse[DeactivateProfileResponse]:
    """
    Deactivate a profile.

    Removes the profile from active status. Optionally clears the
    current SAE steering values.
    """
    result = await service.deactivate_profile(
        profile_id=profile_id,
        clear_steering=clear_steering,
    )

    return ApiResponse.ok(DeactivateProfileResponse(
        profile_id=result["profile_id"],
        cleared_steering=result["cleared_steering"],
    ))


@router.delete(
    "/{profile_id}",
    response_model=ApiResponse[DeleteProfileResponse],
    summary="Delete a profile",
    description="Permanently delete a profile.",
)
async def delete_profile(
    profile_id: ProfileId,
    service: ProfileServiceDep,
) -> ApiResponse[DeleteProfileResponse]:
    """
    Delete a profile.

    Permanently removes the profile from the database.
    If the profile is active, it will be deactivated first.
    """
    result = await service.delete_profile(profile_id)

    return ApiResponse.ok(DeleteProfileResponse(
        profile_id=result["profile_id"],
        was_active=result["was_active"],
    ))


# =============================================================================
# Export/Import endpoints (miWorkbench compatible)
# =============================================================================


class ProfileExportData(BaseModel):
    """miWorkbench-compatible profile export format."""

    version: str = "1.0"
    name: str
    description: str | None = None
    model_id: str | None = None
    sae_id: str | None = None
    layer: int | None = None
    steering: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None


class ProfileImportRequest(BaseModel):
    """The flat profile format (`version` "1.0"), exactly as `GET /api/profiles/{id}/export` writes it.

    ENH-018 049 (FR-049.13, CROSS_CHAIN_LOG X58): unknown keys are refused (`extra="forbid"`) and any `version`
    other than "1.0" is refused, so a newer document can never import as an empty profile with its scope dropped.
    A cluster document, a circuit document and miWorkbench 057's steering definition are dispatched on the raw
    body BEFORE this model reads it (FTID T6).
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(default="1.0", description="Export format version")
    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None
    # Both are written to String(100) columns (`profiles.model_id`, `profiles.sae_id`): longer was a database error
    # (a 500 on PostgreSQL) instead of a refusal (train S-4).
    model_id: str | None = Field(default=None, max_length=100)
    sae_id: str | None = Field(default=None, max_length=SAE_ID_MAX_LENGTH)
    layer: int | None = Field(default=None, ge=0)
    steering: dict[str, Any] = Field(default_factory=dict)
    #: Written by the export; read and ignored, so an export imports unchanged.
    created_at: str | None = None
    updated_at: str | None = None


@router.get(
    "/{profile_id}/export",
    response_model=ApiResponse[ProfileExportData],
    summary="Export a profile",
    description="Export a profile in miWorkbench-compatible JSON format.",
)
async def export_profile(
    profile_id: ProfileId,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileExportData]:
    """
    Export a profile as miWorkbench-compatible JSON.

    Returns the profile data in a portable format for sharing or miWorkbench import.
    """
    profile = await service.get_profile(profile_id)

    # Imported clusters export through /api/clusters/{id}/export — the flat
    # format has no intensity/sign/budget fields, so exporting one here would
    # silently drop the lambda dial (recipient gets a different steering
    # effect than the exporter hears; review find).
    if profile.source_kind == "cluster":
        return ApiResponse.fail(
            code="IS_CLUSTER",
            message=(
                "This profile is an imported cluster — export the lossless "
                f"portable definition via /api/clusters/{profile_id}/export"
            ),
        )

    return ApiResponse.ok(ProfileExportData(
        name=profile.name,
        description=profile.description,
        model_id=profile.model_id,
        sae_id=profile.sae_id,
        layer=profile.layer,
        steering=profile.steering or {},
        created_at=profile.created_at.isoformat() if profile.created_at else None,
        updated_at=profile.updated_at.isoformat() if profile.updated_at else None,
    ))


@router.post(
    "/import",
    response_model=ApiResponse[ProfileResponse],
    summary="Import a profile",
    description="Import a profile from miWorkbench-compatible JSON format.",
    openapi_extra=object_body("Payload", (
        "A flat profile (version \"1.0\", as the export writes it) or a miWorkbench "
        "`mistudio.steering-definition/v1` document (its `schema` envelope)")),
)
async def import_profile(
    request: Request,
    service: ProfileServiceDep,
) -> ApiResponse[ProfileResponse]:
    """
    Import a profile from miWorkbench-compatible JSON.

    ENH-018 049 (FR-049.13, FTID T6): the raw body is dispatched by kind first. A cluster document is pointed at
    /api/clusters/import; 057's steering definition is read (scope, unit, sign and range checked) as a profile;
    any other `kind` refuses `DOCUMENT_VERSION_UNSUPPORTED`; the flat format refuses unknown keys and any version
    but "1.0". Steering values are range-checked at create.
    """
    # DEBT-055-b: the body (a flat profile or a `mistudio.steering-definition/v1` document) is counted before it is
    # parsed, against the definition-document bound (a runtime setting); it was `Body(...)`, parsed in full first.
    from miserver.core.config import settings as _settings

    payload, _raw = await read_counted_object(
        request, int(_settings.PROBE_DEFINITION_MAX_BYTES), setting="PROBE_DEFINITION_MAX_BYTES")
    return await import_profile_document(service, payload)


async def import_profile_document(service: Any, payload: dict[str, Any]) -> ApiResponse[ProfileResponse]:
    """`import_profile` after its counted read: the parsed document, dispatched by kind (see the route)."""
    from miserver.core.document_versions import (
        STEERING_KIND, DocumentVersionUnsupported, check_document, kind_and_version,
    )
    from miserver.core.errors import ValidationError
    from miserver.core.steering_sign import directional

    raw_kind = payload.get("kind")
    # A cluster definition pasted into the flat import would "succeed" as an
    # empty 0-feature profile (unknown fields ignored, steering defaults {});
    # detect the kind marker and point at the right endpoint (review find).
    if isinstance(raw_kind, str) and raw_kind.startswith("mistudio.cluster"):
        return ApiResponse.fail(
            code="IS_CLUSTER_DOCUMENT",
            message=(
                "This is a cluster definition/bundle — import it via "
                "/api/clusters/import (the flat profile format has no members/"
                "budget semantics)"
            ),
        )

    kind, version = kind_and_version(payload)
    if kind == STEERING_KIND:
        spec, _block = check_document(payload, expect_kind=STEERING_KIND)
        body = payload["definition"]
        features = list(body.get("features") or [])
        layers = sorted({int(f["layer"]) for f in features})
        if len(layers) > 1:
            raise ValidationError(
                f"This steering definition spans layers {layers}; a profile steers one layer. Import it as a "
                "circuit, or export one layer from miWorkbench",
                details={"layers": layers},
            )
        profile = await service.create_profile(
            name=str(body["name"])[:100],
            description=None,
            steering={int(f["feature_idx"]): directional(f["strength"], f.get("sign")) for f in features},
            model_id=(body.get("model") or {}).get("hf_id"),
            sae_id=(body.get("sae") or {}).get("mistudio_sae_id"),
            layer=layers[0] if layers else (body.get("sae") or {}).get("layer"),
        )
        return ApiResponse.ok(ProfileResponse.from_profile(profile))
    if raw_kind is not None or "schema" in payload:
        raise DocumentVersionUnsupported(kind, version)

    try:
        request = ProfileImportRequest.model_validate(payload)
    except PydanticValidationError as e:
        raise ValidationError(
            f"Payload is not a version 1.0 flat profile: {e.error_count()} error(s)",
            details={"errors": [{"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
                                for err in e.errors()[:10]]},
        ) from e

    # Convert string keys to int keys for steering; reject on any conversion failure
    # rather than silently dropping invalid entries — the caller must know if data
    # was not imported.
    steering = {}
    invalid_entries = []
    for k, v in request.steering.items():
        try:
            steering[int(k)] = float(v)
        except (ValueError, TypeError):
            invalid_entries.append(str(k))

    if invalid_entries:
        return ApiResponse.fail(
            code="VALIDATION_ERROR",
            message=f"Invalid steering entries (cannot convert to int→float): {invalid_entries}",
            details={"invalid_keys": invalid_entries},
        )

    profile = await service.create_profile(
        name=request.name,
        description=request.description,
        steering=steering,
        model_id=request.model_id,
        sae_id=request.sae_id,
        layer=request.layer,
    )

    return ApiResponse.ok(ProfileResponse.from_profile(profile))
