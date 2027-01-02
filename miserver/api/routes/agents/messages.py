"""The Anthropic Messages endpoint, for Claude Code (Feature 058).

- POST /v1/messages
- POST /v1/messages/count_tokens

Neither can load, unload or change a model (ENH-020 D4): there is no load path in this module.
"""

from __future__ import annotations

from typing import Annotated, Any, Union

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import JSONResponse

from miserver.api.dependencies import ModelServiceDep, get_inference_service
from miserver.api.probe_request_meta import ORIGIN_HEADER, SESSION_HEADER
from miserver.api.request_policy import IGNORED_FIELDS_HEADER, Endpoint
from miserver.api.routes.agents.errors import anthropic_error
from miserver.api.routes.agents.serve import Protocol, answer, map_request, refuse_if_replaced, report
from miserver.api.schemas.anthropic import (
    AnthropicErrorResponse,
    CountTokensRequest,
    CountTokensResponse,
    MessagesRequest,
    MessagesResponse,
)
from miserver.services.agent_requests.anthropic_map import map_choice, map_parts, map_settings, map_tools
from miserver.services.agent_requests.anthropic_write import AnthropicWriter, collect
from miserver.services.agent_requests.prepare import count_prompt
from miserver.services.inference_service import InferenceService

router = APIRouter()

_MESSAGES = Protocol(
    Endpoint.MESSAGES, map_tools, lambda body: map_choice(body.tool_choice), map_parts, map_settings,
    writer=lambda body, prepared: AnthropicWriter(
        prepared, omit_thinking=body.thinking is not None and body.thinking.display == "omitted"),
    collect=collect,
    error=lambda failed, headers: anthropic_error(
        failed.status, failed.message, code=failed.code, retry_after=failed.retry_after, headers=headers),
    own_name={"max_reasoning_tokens": "thinking.budget_tokens", "reasoning_effort": "output_config.effort"},
)
_ERRORS: dict[Union[int, str], dict[str, Any]] = {
    code: {"model": AnthropicErrorResponse} for code in (400, 404, 500, 503, 529)}


@router.post(
    "/messages",
    response_model=MessagesResponse,
    responses={
        200: {"content": {"text/event-stream": {
            "x-reason": "stream=true answers Server-Sent Events (message_start to message_stop)"}}},
        **_ERRORS,
    },
)
async def create_message(
    body: MessagesRequest,
    service: ModelServiceDep,
    response: Response,
    http_request: Request,
    inference: InferenceService = Depends(get_inference_service),
    x_miserver_session: Annotated[str | None, Header(alias=SESSION_HEADER)] = None,
    x_miserver_origin: Annotated[str | None, Header(alias=ORIGIN_HEADER)] = None,
) -> Any:
    """
    Answer a conversation in the Anthropic Messages form, streamed or whole.

    Only the loaded model answers. A name that is neither its own nor mapped to it is refused.
    """
    return await answer(_MESSAGES, body, body.max_tokens, http_request, response, service, inference,
                        x_miserver_session, x_miserver_origin)


@router.post("/messages/count_tokens", response_model=CountTokensResponse, responses=_ERRORS)
async def count_tokens(
    body: CountTokensRequest,
    service: ModelServiceDep,
    response: Response,
    http_request: Request,
    inference: InferenceService = Depends(get_inference_service),
) -> Union[CountTokensResponse, JSONResponse]:
    """
    Count the tokens of a prompt, as `/v1/messages` would count them.

    Takes no slot and generates nothing. A prompt that is too long for the model gets its number too.
    """
    mapped = await map_request(_MESSAGES, body, http_request, service, inference)
    tokens, unused = await count_prompt(mapped.request, inference)
    refuse_if_replaced(mapped.loaded, body.model, inference)
    ignored = report(_MESSAGES, mapped, unused, http_request)
    if ignored:
        response.headers[IGNORED_FIELDS_HEADER] = ignored
    return CountTokensResponse(input_tokens=tokens)
