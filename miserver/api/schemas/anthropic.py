"""The Anthropic Messages form (Feature 058): what a client sends, and what miServer answers.

Requests keep the fields they do not declare: `miserver/api/request_policy.py` refuses or reports them by name.
A content block stays a plain object here. `anthropic_map` reads it by its `type`, so that a block miServer does
not know is refused with its type and its place, which one big union could not say.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from miserver.api.schemas.agent_request import AgentRequestBody

Blocks = Union[str, list[dict[str, Any]]]

#: Chat's own limit on stop strings (`ChatCompletionRequest.validate_stop_sequences`).
MAX_STOP_SEQUENCES = 4


class MessageIn(BaseModel):
    """One turn. Claude Code also sends `system` turns inside the conversation."""

    model_config = ConfigDict(extra="allow")
    role: Literal["user", "assistant", "system"]
    content: Blocks


class ToolIn(BaseModel):
    """A tool. `type` is absent or `custom` for the client's own; any other value is a hosted tool."""

    model_config = ConfigDict(extra="allow")
    name: str = Field(min_length=1, max_length=256)
    type: Optional[str] = None
    description: Optional[str] = None
    input_schema: Optional[Any] = None
    defer_loading: bool = False


class ToolChoiceIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["auto", "any", "none", "tool"]
    name: Optional[str] = None
    disable_parallel_tool_use: bool = False


class ThinkingIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["adaptive", "enabled", "disabled"]
    budget_tokens: Optional[int] = Field(default=None, gt=0)
    display: Optional[str] = None


class CountTokensRequest(AgentRequestBody):
    """`POST /v1/messages/count_tokens`: everything that shapes the prompt."""

    messages: list[MessageIn] = Field(min_length=1)
    system: Optional[Blocks] = None
    tools: Optional[list[ToolIn]] = None
    tool_choice: Optional[ToolChoiceIn] = None
    thinking: Optional[ThinkingIn] = None
    #: `effort` is used when the model's template reads it. Any other key is refused by name.
    output_config: Optional[dict[str, Any]] = None
    stop_sequences: Optional[list[str]] = None

    @field_validator("stop_sequences")
    @classmethod
    def _stops(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v and len(v) > MAX_STOP_SEQUENCES:
            raise ValueError(f"at most {MAX_STOP_SEQUENCES} stop sequences are supported")
        if v and any(not s for s in v):
            raise ValueError("a stop sequence must not be empty")
        return v


class MessagesRequest(CountTokensRequest):
    """`POST /v1/messages`. `max_tokens` may be absent: the answer then gets the rest of the window."""

    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: bool = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    #: Empty when the client asked for `display: "omitted"`.
    thinking: str
    signature: str = ""


class ToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    #: The arguments as the model wrote them. An object, unless the model wrote something else.
    input: Any


class MessagesUsage(BaseModel):
    #: The whole prompt. How much of it the engine still had is in `miserver` and on the Monitoring page.
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class MessagesResponse(BaseModel):
    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    model: str
    content: list[Annotated[Union[TextBlock, ThinkingBlock, ToolUseBlock], Field(discriminator="type")]]
    stop_reason: Optional[Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]] = None
    stop_sequence: Optional[str] = None
    usage: MessagesUsage
    #: What chat states in its `X-miLLM-*` headers. Left out when there is nothing to state.
    miserver: Optional[dict[str, str]] = Field(default=None, exclude_if=lambda v: v is None)


class CountTokensResponse(BaseModel):
    input_tokens: int


class AnthropicErrorDetail(BaseModel):
    type: str
    message: str


class AnthropicErrorResponse(BaseModel):
    type: Literal["error"] = "error"
    error: AnthropicErrorDetail
    request_id: str
