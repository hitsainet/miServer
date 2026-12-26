"""
Model management API endpoints.

Provides endpoints for downloading, loading, unloading, and managing LLM models.
"""

from typing import Annotated

from fastapi import APIRouter, Body, Header, Path, Request

from miserver.api.approval_gate import gated_responses, refuse_agent_token, requires_approval_when_agent
from miserver.api.dependencies import DbSession, ModelServiceDep
from miserver.api.schemas.common import ApiResponse
from miserver.api.schemas.lease import (
    EndedLeaseResponse,
    LeaseCreateRequest,
    LeaseGrantResponse,
    LeaseRenewRequest,
    LeaseStatusEnvelope,
    LeaseStatusResponse,
    ended_lease_response,
    lease_grant_response,
    lease_summary,
)
from miserver.ml.gpu_placement import require_live_gpu_uuid
from miserver.services import approval_facts
from miserver.services.model_lease import get_lease_registry
from miserver.api.schemas.model import (
    ModelDownloadRequest,
    ContextCeilingRequest,
    ModelLoadRequest,
    ModelPreviewRequest,
    GGUFFileInfo,
    GGUFQuantInfo,
    ModelPlacement,
    ModelPreviewResponse,
    ModelResponse,
    SizeEstimate,
)

router = APIRouter(prefix="/api/models", tags=["models"])


# Type alias for model ID path parameter
ModelId = Annotated[int, Path(description="Model ID", ge=1)]

#: The lease ID, carried as a header and never in a path: paths reach access logs (FR-29.1.6).
LeaseHeader = Annotated[
    str | None,
    Header(alias="X-miLLM-Lease", description="The lease ID returned by the grant"),
]


@router.get(
    "",
    response_model=ApiResponse[list[ModelResponse]],
    summary="List all models",
    description="Returns a list of all downloaded models.",
)
async def list_models(
    service: ModelServiceDep,
) -> ApiResponse[list[ModelResponse]]:
    """
    List all downloaded models.

    Returns all models in the database, including their current status.
    Download progress is included for models currently downloading.
    Runtime properties (num_parameters, device, etc.) included for loaded models.
    """
    models = await service.list_models()
    loaded_info = service.get_loaded_model_info()

    responses = []
    for m in models:
        response = ModelResponse.from_model(m)
        # Inject download progress for downloading models
        progress = service.get_download_progress(m.id)
        if progress is not None:
            response.download_progress = progress
        # Inject runtime properties for loaded model
        responses.append(_with_lease(_with_runtime(response, loaded_info)))
    return ApiResponse.ok(responses)


@router.post(
    "",
    response_model=ApiResponse[ModelResponse],
    status_code=202,
    summary="Download a model",
    description="Start downloading a model from HuggingFace or register a local model.",
)
async def download_model(
    request: ModelDownloadRequest,
    service: ModelServiceDep,
    http: Request,
) -> ApiResponse[ModelResponse]:
    """
    Start downloading a model.

    For HuggingFace models, this starts a background download and returns immediately
    with status: downloading. Progress updates are sent via WebSocket.

    For local models, this validates the path and registers the model immediately.

    ENH-014 PW1 (BRD D1): an AI agent's body carrying `hf_token` is refused (403 `hf_token_from_agent`) before
    anything is downloaded; miServer uses the saved token.
    """
    refuse_agent_token(http, request.hf_token)
    model = await service.download_model(request)
    return ApiResponse.ok(ModelResponse.from_model(model))


def _with_lease(response: ModelResponse) -> ModelResponse:
    """Add the model's live lease (holder, reason, expiry; never the ID), FR-29.5.3.

    ONE copy for the list and the single-model route, through the one serialiser the lease
    `GET` and the health endpoint use. Read from the process registry: no database access.
    """
    record = get_lease_registry().current(response.id)
    response.lease = lease_summary(record) if record is not None else None
    return response


def _with_runtime(response: ModelResponse, loaded_info: dict | None) -> ModelResponse:
    """Add the loaded model's runtime properties, placement included.

    ONE copy for the list and the single-model route. The single route had
    none, so GET /api/models/{id} reported `placement: null` for the model
    that was loaded while the list reported its card (found on the node,
    2026-09-13).
    """
    if loaded_info and loaded_info["model_id"] == response.id:
        response.num_parameters = loaded_info["num_parameters"]
        response.memory_footprint = loaded_info["memory_footprint"]
        response.device = loaded_info["device"]
        response.dtype = loaded_info["dtype"]
        # Validated into the schema's type: assigning the raw dict serialised
        # correctly but logged PydanticSerializationUnexpectedValue on every
        # model listing (seen on the node, 2026-09-13).
        placement = loaded_info.get("placement")
        response.placement = ModelPlacement.model_validate(placement) if placement else None
        response.context_length = loaded_info.get("context_length")
        response.kv_cache_type = loaded_info.get("kv_cache_type") or None
        response.supports_embeddings = loaded_info.get("supports_embeddings")
        response.gguf_load = loaded_info.get("gguf_load") or None
    return response


@router.get(
    "/{model_id}",
    response_model=ApiResponse[ModelResponse],
    summary="Get model details",
    description="Returns details for a single model.",
)
async def get_model(
    model_id: ModelId,
    service: ModelServiceDep,
    db: DbSession,
) -> ApiResponse[ModelResponse]:
    """
    Get details for a single model.

    Args:
        model_id: The model's unique identifier.
    """
    model = await service.get_model(model_id)
    response = ModelResponse.from_model(model)
    # Inject download progress for downloading models
    progress = service.get_download_progress(model_id)
    if progress is not None:
        response.download_progress = progress
    # Per-model probe limits (operator 2026-10-21): readable wherever the model is — including the
    # MCP `miserver_get_model` tool, which reads this route. Never fails the model read.
    try:
        from miserver.services.probe_limits import capacity

        response.probe_capacity = await capacity(db, model)
    except Exception:  # noqa: BLE001 - capacity is additive; the model read must not depend on it
        response.probe_capacity = None
    return ApiResponse.ok(
        _with_lease(_with_runtime(response, service.get_loaded_model_info()))
    )


@router.delete(
    "/{model_id}",
    response_model=ApiResponse[None],
    responses=gated_responses(None),
    summary="Delete a model",
    description="Delete a model from disk and database.",
)
# ENH-008: an agent's delete waits for the operator in the Approvals page.
@requires_approval_when_agent("model_delete", describe=approval_facts.model_delete)
async def delete_model(
    model_id: ModelId,
    service: ModelServiceDep,
) -> ApiResponse[None]:
    """
    Delete a model.

    Removes the model from the database and deletes cached files.
    Cannot delete a model that is currently loaded.
    """
    await service.delete_model(model_id)
    return ApiResponse.ok(None)


@router.post(
    "/{model_id}/load",
    response_model=ApiResponse[ModelResponse],
    status_code=202,
    responses=gated_responses(ModelResponse, status_code=202),
    summary="Load a model",
    description="Load a model into GPU memory.",
)
# ENH-008: an agent's load waits for the operator. The lease id goes to `secret_payload` only
# and is checked again by the load itself when the approved request runs.
@requires_approval_when_agent("model_load", describe=approval_facts.model_load,
                              secret=("x_miserver_lease",))
async def load_model(
    model_id: ModelId,
    service: ModelServiceDep,
    request: Annotated[ModelLoadRequest | None, Body()] = None,
    x_miserver_lease: LeaseHeader = None,
) -> ApiResponse[ModelResponse]:
    """
    Load a model into GPU memory.

    If another model is already loaded, it will be unloaded first.
    Progress updates are sent via WebSocket.

    The body is optional: without one (or with `gpu` null / "auto") the model
    goes on the card with the most free memory that fits. `gpu_uuid` names one card
    by UUID, checked against the live cards (422 GPU_UUID_UNKNOWN with
    `details.live_gpu_uuids`), again when an approved load runs.

    Feature 29: refused with 409 MODEL_LEASED while another holder leases the resident model;
    the holder sends its lease ID in `X-miLLM-Lease`. `X-miLLM-Load-Policy` has no effect here
    — this route loads by explicit request (FR-29.4.6).
    """
    # G4 (2026-12-19): a named card is checked against the live enumeration HERE, so an operator's call, an
    # agent's (the describer checks before filing) and the approved re-run each see the cards present now.
    if request is not None and request.gpu_uuid is not None:
        require_live_gpu_uuid(request.gpu_uuid)
    model = await service.load_model(
        model_id,
        gpu=request.wanted_gpu if request else None,
        lease_id=x_miserver_lease,
        context_ceiling=request.context_ceiling if request else None,
    )
    return ApiResponse.ok(ModelResponse.from_model(model))


@router.put(
    "/{model_id}/context-ceiling",
    response_model=ApiResponse[ModelResponse],
    responses=gated_responses(ModelResponse),
    summary="Set a GGUF model's context ceiling",
    description=(
        "The most context this GGUF model is loaded with at every later load: tokens, 'max' "
        "(as large as fits, up to the declared length) or null (the server's "
        "GGUF_CONTEXT_LENGTH). The loaded window changes at the next load."
    ),
)
# An agent's write waits for the operator: it changes every later load of the model, the OpenAI
# path's auto-loads included, none of which is approved one by one.
@requires_approval_when_agent("model_context_write", describe=approval_facts.model_context_write)
async def put_context_ceiling(
    model_id: ModelId,
    request: ContextCeilingRequest,
    service: ModelServiceDep,
) -> ApiResponse[ModelResponse]:
    """Store the model's context ceiling (migration 042)."""
    model = await service.set_context_ceiling(model_id, request.context_ceiling)
    return ApiResponse.ok(
        _with_lease(_with_runtime(ModelResponse.from_model(model), service.get_loaded_model_info()))
    )


@router.post(
    "/{model_id}/unload",
    response_model=ApiResponse[ModelResponse],
    responses=gated_responses(ModelResponse),
    summary="Unload a model",
    description="Unload a model from GPU memory.",
)
# ENH-008: an agent's unload waits for the operator.
@requires_approval_when_agent("model_unload", describe=approval_facts.model_unload,
                              secret=("x_miserver_lease",))
async def unload_model(
    model_id: ModelId,
    service: ModelServiceDep,
    x_miserver_lease: LeaseHeader = None,
) -> ApiResponse[ModelResponse]:
    """
    Unload a model from GPU memory.

    Waits for any pending inference requests to complete before unloading. Refused with
    409 MODEL_LEASED while another holder leases the model (Feature 29).
    """
    model = await service.unload_model(model_id, lease_id=x_miserver_lease)
    return ApiResponse.ok(ModelResponse.from_model(model))


@router.post(
    "/{model_id}/lock",
    response_model=ApiResponse[ModelResponse],
    summary="Lock a model",
    description="Lock a loaded model for steering (prevents auto-unload by inference requests).",
)
async def lock_model(
    model_id: ModelId,
    service: ModelServiceDep,
) -> ApiResponse[ModelResponse]:
    """
    Lock a model for steering.

    The model must be in LOADED state. Only one model can be locked at a time.
    While locked, the model is the only one returned by /v1/models and cannot
    be auto-unloaded by inference requests targeting other models.
    """
    model = await service.lock_model(model_id)
    return ApiResponse.ok(ModelResponse.from_model(model))


@router.post(
    "/{model_id}/unlock",
    response_model=ApiResponse[ModelResponse],
    summary="Unlock a model",
    description="Unlock a model to allow auto-unload by inference requests.",
)
async def unlock_model(
    model_id: ModelId,
    service: ModelServiceDep,
) -> ApiResponse[ModelResponse]:
    """
    Unlock a model.

    After unlocking, all downloaded models are visible via /v1/models and
    inference requests can auto-load any available model.
    """
    model = await service.unlock_model(model_id)
    return ApiResponse.ok(ModelResponse.from_model(model))


@router.post(
    "/{model_id}/cancel",
    response_model=ApiResponse[ModelResponse],
    summary="Cancel download",
    description="Cancel an in-progress model download.",
)
async def cancel_download(
    model_id: ModelId,
    service: ModelServiceDep,
) -> ApiResponse[ModelResponse]:
    """
    Cancel an in-progress download.

    Only works for models with status: downloading.
    The model's status will be changed to error.
    """
    model = await service.cancel_download(model_id)
    return ApiResponse.ok(ModelResponse.from_model(model))


@router.post(
    "/preview",
    response_model=ApiResponse[ModelPreviewResponse],
    summary="Preview a model",
    description="Get model information from HuggingFace without downloading.",
)
async def preview_model(
    request: ModelPreviewRequest,
    service: ModelServiceDep,
    http: Request,
) -> ApiResponse[ModelPreviewResponse]:
    """
    Preview a model before downloading.

    Returns model metadata including size estimates for different quantization levels.
    ENH-014 PW1 (BRD D1): an AI agent's body carrying `hf_token` is refused (403 `hf_token_from_agent`).
    """
    refuse_agent_token(http, request.hf_token)
    info = await service.preview_model(request)

    # Calculate estimated sizes based on params
    estimated_sizes = None
    params_str = info.get("params", "")
    if params_str:
        # Parse params like "2.5B", "9B", "3B" to estimate memory
        try:
            if params_str.endswith("B"):
                params_num = float(params_str[:-1])
            elif params_str.endswith("M"):
                params_num = float(params_str[:-1]) / 1000
            elif params_str.endswith("T"):
                params_num = float(params_str[:-1]) * 1000
            else:
                params_num = float(params_str)

            # Estimates include ~20% overhead for inference runtime
            base_gb = params_num  # params in billions
            estimated_sizes = {
                "FP32": SizeEstimate(
                    disk_mb=int(base_gb * 4000),  # ~4 bytes/param
                    memory_mb=int(base_gb * 4800),
                ),
                "FP16": SizeEstimate(
                    disk_mb=int(base_gb * 2000),  # ~2 bytes/param
                    memory_mb=int(base_gb * 2400),
                ),
                "Q8": SizeEstimate(
                    disk_mb=int(base_gb * 1000),  # ~1 byte/param
                    memory_mb=int(base_gb * 1200),
                ),
                "Q4": SizeEstimate(
                    disk_mb=int(base_gb * 500),  # ~0.5 bytes/param
                    memory_mb=int(base_gb * 600),
                ),
                "Q2": SizeEstimate(
                    disk_mb=int(base_gb * 250),  # ~0.25 bytes/param
                    memory_mb=int(base_gb * 300),
                ),
            }
        except (ValueError, TypeError):
            pass

    # The GGUF catalogue, if this is a GGUF repo.
    #
    # MEASURED sizes replace the estimates above. The estimate multiplies a
    # parameter count by bytes-per-parameter, which is meaningless for a
    # mixed-precision quantization — and on a GGUF repo it usually does not even
    # run, because `_extract_params` reads `info.safetensors`, which is None
    # here, then falls back to scanning the repo id and returns "unknown".
    quants = info.get("gguf_quants") or []
    gguf_quants = (
        [
            GGUFQuantInfo(
                label=q.label,
                files=[GGUFFileInfo(path=f.path, size_bytes=f.size_bytes) for f in q.files],
                total_size_bytes=q.total_size_bytes,
                is_split=q.is_split,
                quant_parsed=q.quant_parsed,
            )
            for q in quants
        ]
        if quants
        else None
    )
    if gguf_quants:
        estimated_sizes = None

    companions = info.get("gguf_companions") or []
    gguf_companions = (
        [GGUFFileInfo(path=c.path, size_bytes=c.size_bytes) for c in companions]
        if companions
        else None
    )

    # Build preview response with all available metadata
    preview = ModelPreviewResponse(
        name=info.get("name", ""),
        params=info.get("params"),
        architecture=info.get("architecture"),
        is_gated=info.get("is_gated", False),
        requires_trust_remote_code=info.get("requires_trust_remote_code", False),
        estimated_sizes=estimated_sizes,
        revision=info.get("revision"),
        gguf_quants=gguf_quants,
        gguf_companions=gguf_companions,
        gguf_architecture=info.get("gguf_architecture"),
        gguf_context_length=info.get("gguf_context_length"),
        gguf_total_params=info.get("gguf_total_params"),
        downloads=info.get("downloads", 0),
        likes=info.get("likes", 0),
        tags=info.get("tags"),
        pipeline_tag=info.get("pipeline_tag"),
        model_type=info.get("model_type"),
        architectures=info.get("architectures"),
        license=info.get("license"),
        language=info.get("language"),
    )

    return ApiResponse.ok(preview)


# =============================================================================
# Model lease (Feature 29, 029 FTDD §5.1)
# =============================================================================


@router.post(
    "/{model_id}/lease",
    response_model=ApiResponse[LeaseGrantResponse],
    status_code=201,
    summary="Lease the resident model",
    description=(
        "Pin the resident model for a holder until the TTL (default and maximum 7200 s). "
        "The response is the only one that carries lease_id; send it as X-miLLM-Lease."
    ),
)
async def acquire_lease(
    model_id: ModelId,
    body: LeaseCreateRequest,
    service: ModelServiceDep,
) -> ApiResponse[LeaseGrantResponse]:
    grant = await service.acquire_lease(
        model_id, body.holder, body.reason, ttl_seconds=body.ttl_seconds
    )
    return ApiResponse.ok(lease_grant_response(grant.lease_id, grant.record))


@router.get(
    "/{model_id}/lease",
    response_model=ApiResponse[LeaseStatusEnvelope],
    summary="Read the lease on a model",
    description="The live lease (or null) and the last one that ended. Never the lease ID.",
)
async def get_lease(
    model_id: ModelId,
    service: ModelServiceDep,
) -> ApiResponse[LeaseStatusEnvelope]:
    live, ended = await service.get_lease(model_id)
    return ApiResponse.ok(
        LeaseStatusEnvelope(
            lease=lease_summary(live) if live is not None else None,
            last_ended=ended_lease_response(ended) if ended is not None else None,
        )
    )


@router.post(
    "/{model_id}/lease/renew",
    response_model=ApiResponse[LeaseStatusResponse],
    summary="Renew a lease",
    description="New expiry = now + ttl_seconds. The lease ID travels in X-miLLM-Lease.",
)
async def renew_lease(
    model_id: ModelId,
    service: ModelServiceDep,
    x_miserver_lease: LeaseHeader = None,
    body: Annotated[LeaseRenewRequest | None, Body()] = None,
) -> ApiResponse[LeaseStatusResponse]:
    record = await service.renew_lease(
        model_id, x_miserver_lease, ttl_seconds=body.ttl_seconds if body else None
    )
    return ApiResponse.ok(lease_summary(record))


@router.delete(
    "/{model_id}/lease",
    response_model=ApiResponse[EndedLeaseResponse],
    summary="Release a lease",
    description="End the lease at once. The lease ID travels in X-miLLM-Lease.",
)
async def release_lease(
    model_id: ModelId,
    service: ModelServiceDep,
    x_miserver_lease: LeaseHeader = None,
) -> ApiResponse[EndedLeaseResponse]:
    ended = await service.release_lease(model_id, x_miserver_lease)
    return ApiResponse.ok(ended_lease_response(ended))
