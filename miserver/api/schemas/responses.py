"""The OpenAI Responses form (Feature 059): what a client sends, and what miServer answers.

An input item stays a plain object here. `responses_map` reads it by its `type`, so that an item miServer does not
know is refused with its type and its place, which one big union could not say.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from miserver.api.schemas.agent_request import AgentRequestBody

ToolMode = Literal["auto", "none", "required"]


class ResponsesToolIn(BaseModel):
    """A tool. `function` is the client's own, and `namespace` holds more of them; any other type is not offered."""

    model_config = ConfigDict(extra="allow")
    type: str
    name: Optional[str] = Field(default=None, min_length=1, max_length=256)
    description: Optional[str] = None
    parameters: Optional[Any] = None
    tools: Optional[list["ResponsesToolIn"]] = None

    @model_validator(mode="after")
    def _named(self) -> "ResponsesToolIn":
        if self.type in ("function", "namespace") and self.name is None:
            raise ValueError(f"a {self.type} needs a name")
        return self


class ResponsesToolChoiceIn(BaseModel):
    """The one tool to call."""

    model_config = ConfigDict(extra="allow")
    type: str
    name: Optional[str] = None
    namespace: Optional[str] = None


class ResponsesRequest(AgentRequestBody):
    """`POST /v1/responses`. `max_output_tokens` may be absent: the answer then gets the rest of the window."""

    #: Absent from a request for a stored prompt or conversation, which is refused for that and not for this.
    input: Optional[Union[str, list[Any]]] = None
    instructions: Optional[str] = None
    tools: Optional[list[ResponsesToolIn]] = None
    tool_choice: Optional[Union[ToolMode, ResponsesToolChoiceIn]] = None
    parallel_tool_calls: Optional[bool] = None
    #: `effort` is used when the model's template reads it. Any other key is reported.
    reasoning: Optional[dict[str, Any]] = None
    #: A `format` other than plain text is refused. Any other key is reported.
    text: Optional[dict[str, Any]] = None
    max_output_tokens: Optional[int] = Field(default=None, gt=0)
    stream: Optional[bool] = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------------------------

ItemStatus = Literal["in_progress", "completed", "incomplete"]


class OutputText(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str
    #: Always empty: this server cites nothing.
    annotations: list[dict[str, Any]] = Field(default_factory=list)
    #: Always empty: scoring is served on chat.
    logprobs: list[dict[str, Any]] = Field(default_factory=list)


class MessageItem(BaseModel):
    type: Literal["message"] = "message"
    id: str
    role: Literal["assistant"] = "assistant"
    status: ItemStatus
    content: list[OutputText]


class ReasoningText(BaseModel):
    type: Literal["reasoning_text"] = "reasoning_text"
    text: str


class SummaryText(BaseModel):
    type: Literal["summary_text"] = "summary_text"
    text: str


class ReasoningItem(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    id: str
    status: ItemStatus
    #: Always empty: this server writes no summaries. The reasoning itself is in `content`.
    summary: list[SummaryText] = Field(default_factory=list)
    content: list[ReasoningText]
    #: Always null, also when the client asks for it: nothing here is encrypted.
    encrypted_content: None = None


class FunctionCallItem(BaseModel):
    type: Literal["function_call"] = "function_call"
    id: str
    #: What the client sends back with the result.
    call_id: str
    name: str
    #: Left out when the tool is in no namespace.
    namespace: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    #: JSON text, as the model wrote it.
    arguments: str
    status: ItemStatus


class InputTokensDetails(BaseModel):
    cached_tokens: int


class OutputTokensDetails(BaseModel):
    reasoning_tokens: int


class ResponsesUsage(BaseModel):
    input_tokens: int
    #: Left out where the engine does not measure what it reused.
    input_tokens_details: Optional[InputTokensDetails] = Field(default=None, exclude_if=lambda v: v is None)
    output_tokens: int
    #: Left out when the reasoning was not counted.
    output_tokens_details: Optional[OutputTokensDetails] = Field(default=None, exclude_if=lambda v: v is None)
    total_tokens: int


class ResponsesFailure(BaseModel):
    code: str
    message: str


class IncompleteDetails(BaseModel):
    reason: Literal["max_output_tokens"]


class NamedFunction(BaseModel):
    type: Literal["function"] = "function"
    name: str
    namespace: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)


class ResponsesResponse(BaseModel):
    """The answer, and the settings it was made with."""

    id: str
    object: Literal["response"] = "response"
    created_at: int
    status: Literal["in_progress", "completed", "incomplete", "failed"]
    model: str
    output: list[Annotated[Union[MessageItem, ReasoningItem, FunctionCallItem], Field(discriminator="type")]]
    error: Optional[ResponsesFailure] = None
    incomplete_details: Optional[IncompleteDetails] = None
    #: Null until the answer has ended.
    usage: Optional[ResponsesUsage] = None
    #: The limit that was used, which can be lower than the one asked for.
    max_output_tokens: Optional[int] = None
    tool_choice: Union[ToolMode, NamedFunction]
    parallel_tool_calls: bool
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    #: Always false: this server keeps no conversations.
    store: Literal[False] = False
    #: What chat states in its `X-miLLM-*` headers. Left out when there is nothing to state.
    miserver: Optional[dict[str, str]] = Field(default=None, exclude_if=lambda v: v is None)
