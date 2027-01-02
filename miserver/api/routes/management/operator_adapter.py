"""The operator's adapter path (2026-12-23, operator decision for miForge 024 11.2).

Feature 33's ``/api/weights/adapter/load`` and ``/unload`` need a ``trainer`` or ``operator`` WEIGHTS token, which the
admin UI does not hold and an agent must never hold, so an adapter trained by miForge could not be served from the UI
or through MCP at all. These two routes are the operator's path to the SAME ``AdapterService``: every refusal of
Feature 33 applies unchanged (a loaded, unquantized, hookable model; continuous batching off; the lease; clean
weights; one adapter at a time; the artifact read, hashed and validated; **the adapter's base must be the served
model**, D-09). The applied adapter changes the served name and the served weights' identity
(``resident_identity.served_identity`` reads origin ``adapter``), so a mounted J-Lens lens reads stale
``adapter_applied`` (046 FR-046.23) and every verdict reads provisional.

The operator's own call (the admin UI) runs at once. An agent's call waits for the operator in miServer's Approvals
page (``adapter_apply`` / ``adapter_remove``, migration 050). The identity the audit records is
``operator:<actor>``: ``operator`` for the UI, the agent's name for an approved agent request.
"""

from typing import Annotated, Optional

from fastapi import APIRouter, Body, Depends, Header

from miserver.api.approval_gate import (
    executing_actor,
    gated_responses,
    requires_approval_when_agent,
)
from miserver.api.schemas.common import ApiResponse
from miserver.api.schemas.weights_adapters import (
    AdapterLoadRequest,
    AdapterLoadResponse,
    AdapterUnloadRequest,
    AdapterUnloadResponse,
)
from miserver.core.weights_auth import WeightsIdentity
from miserver.services import approval_facts
from miserver.services.adapter_service import AdapterService, get_adapter_service

router = APIRouter(prefix="/api/adapter", tags=["adapter"])

AdapterServiceDep = Annotated[AdapterService, Depends(get_adapter_service)]
LeaseHeader = Annotated[
    Optional[str],
    Header(alias="X-miLLM-Lease", description="The lease ID, when the caller holds the lease"),
]


def operator_identity() -> WeightsIdentity:
    """Who applied it, for the weights audit: the operator, or the agent whose request the operator approved."""
    running = executing_actor()
    if running is not None and running.origin == "agent":
        return WeightsIdentity(label=f"approved:{running.agent or 'agent'}", role="operator")
    return WeightsIdentity(label="operator", role="operator")


@router.post(
    "/apply",
    response_model=ApiResponse[AdapterLoadResponse],
    responses=gated_responses(AdapterLoadResponse),
    summary="Apply a LoRA adapter to the served model (the operator's path)",
    description=(
        "Applies the adapter directory `path` (relative to a checkpoint root) to the served model, as "
        "`POST /api/weights/adapter/load` does, with no weights token. The served name and identity become the "
        "adapter's. Refused when the adapter's base is not the served model (`ADAPTER_BASE_MISMATCH`). An agent's "
        "call waits for the operator (`adapter_apply`)."
    ),
)
@requires_approval_when_agent("adapter_apply", describe=approval_facts.adapter_apply,
                              secret=("x_miserver_lease",))
async def apply_adapter(
    body: AdapterLoadRequest,
    service: AdapterServiceDep,
    x_miserver_lease: LeaseHeader = None,
) -> ApiResponse[AdapterLoadResponse]:
    result = await service.load(operator_identity(), body.path, lease_id=x_miserver_lease)
    return ApiResponse.ok(AdapterLoadResponse.model_validate(result))


@router.post(
    "/remove",
    response_model=ApiResponse[AdapterUnloadResponse],
    responses=gated_responses(AdapterUnloadResponse),
    summary="Remove the applied LoRA adapter (the operator's path)",
    description=(
        "Removes the applied adapter, as `POST /api/weights/adapter/unload` does, with no weights token. Refused "
        "`NO_ADAPTER_LOADED` when none is applied. An agent's call waits for the operator (`adapter_remove`)."
    ),
)
@requires_approval_when_agent("adapter_remove", describe=approval_facts.adapter_remove,
                              secret=("x_miserver_lease",))
async def remove_adapter(
    service: AdapterServiceDep,
    x_miserver_lease: LeaseHeader = None,
    body: Annotated[Optional[AdapterUnloadRequest], Body()] = None,  # noqa: ARG001
) -> ApiResponse[AdapterUnloadResponse]:
    result = await service.unload(operator_identity(), lease_id=x_miserver_lease)
    return ApiResponse.ok(AdapterUnloadResponse.model_validate(result))
