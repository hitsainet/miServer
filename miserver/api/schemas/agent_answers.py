"""Typed answer of `/api/agent-endpoints` (057 FR-057.30).

The route (`miserver/api/routes/management/agent_endpoints.py`):

* `GET /api/agent-endpoints/status` -> `ApiResponse[AgentEndpointsStatus]`

Names, keywords and counts only: never text from a prompt or an answer.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class AgentEndpointCounts(BaseModel):
    """One endpoint that has been asked for something."""

    endpoint: str = Field(description="`messages` or `responses`")
    requests: int
    errors: dict[str, int] = Field(description="Answers that ended in an error, by error code")


class AgentCallMismatch(BaseModel):
    """Tool calls that were delivered although their arguments did not fit the tool's own schema."""

    tool: str = Field(description="The tool's name; `other` once 200 tools are counted")
    keyword: str = Field(description="The schema rule that was broken, or why it was not checked")
    count: int


class AgentPromptTokens(BaseModel):
    """How much of the prompts the engine had to read."""

    total: int = Field(description="Prompt tokens of every answer, measured or not")
    read: int | None = Field(description="Tokens the engine read; null when nothing was measured")
    reused: int | None = Field(description="Tokens it still held from before; null when nothing was measured")


class AgentEndpointsStatus(BaseModel):
    """What coding agents asked for. Kept in memory, so it starts again at each restart."""

    since: datetime = Field(description="When counting began: the server's start")
    model_names: list[str] = Field(description="`AGENT_MODEL_NAMES`: extra names that mean the loaded model")
    endpoints: list[AgentEndpointCounts] = Field(description="Empty until an agent sends a request")
    mismatches: list[AgentCallMismatch]
    prompt_tokens: AgentPromptTokens
