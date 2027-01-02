"""What coding agents asked for since miServer started (057 FR-057.30; FTDD section 6).

- `GET /api/agent-endpoints/status`: requests and errors per endpoint, tool calls that did not fit their schema, how
  much of each prompt was read, and the model names in force. MCP `miserver_agent_endpoints_status` (miWorkbench).

Read only, no approval.
"""

from __future__ import annotations

from fastapi import APIRouter

from miserver.api.schemas.agent_answers import AgentEndpointsStatus
from miserver.api.schemas.common import ApiResponse
from miserver.core.config import settings
from miserver.services.agent_requests.stats import STATS

router = APIRouter(prefix="/api/agent-endpoints", tags=["agent-endpoints"])


@router.get("/status", response_model=ApiResponse[AgentEndpointsStatus], summary="What coding agents asked for")
async def get_agent_endpoints_status() -> ApiResponse:
    return ApiResponse.ok(AgentEndpointsStatus.model_validate(
        {**STATS.snapshot(), "model_names": list(settings.AGENT_MODEL_NAMES)}))
