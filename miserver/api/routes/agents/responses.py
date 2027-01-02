"""The OpenAI Responses endpoint, for Codex (Feature 059).

- POST /v1/responses

It cannot load, unload or change a model (ENH-020 D4), and keeps nothing of a conversation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response

from miserver.api.dependencies import ModelServiceDep, get_inference_service
from miserver.api.probe_request_meta import ORIGIN_HEADER, SESSION_HEADER
from miserver.api.request_policy import Endpoint
from miserver.api.routes.agents.serve import Protocol, answer
from miserver.api.routes.openai.errors import create_openai_error
from miserver.api.schemas.responses import ResponsesRequest, ResponsesResponse
from miserver.services.agent_requests.responses_map import map_choice, map_parts, map_settings, map_tools
from miserver.services.agent_requests.responses_write import ResponsesWriter, collect
from miserver.services.agent_requests.stream import Failed
from miserver.services.inference_service import InferenceService

router = APIRouter()


def _error(failed: Failed, headers: Mapping[str, str]) -> Response:
    response = create_openai_error(
        failed.message, "server_error" if failed.status >= 500 else "invalid_request_error", failed.code.lower(),
        status_code=failed.status, retry_after=failed.retry_after)
    response.headers.update(headers)
    return response


_RESPONSES = Protocol(
    Endpoint.RESPONSES, map_tools, map_choice, map_parts, map_settings,
    writer=lambda body, prepared: ResponsesWriter(prepared),
    collect=collect,
    error=_error,
    own_name={"max_tokens": "max_output_tokens", "reasoning_effort": "reasoning.effort"},
    usual=frozenset({"include", "prompt_cache_key", "client_metadata", "service_tier", "metadata", "reasoning.summary",
                     "text.verbosity"}),
)


@router.post(
    "/responses",
    response_model=ResponsesResponse,
    responses={200: {"content": {"text/event-stream": {
        "x-reason": "stream=true answers Server-Sent Events (response.created to one ending)"}}}},
)
async def create_response(
    body: ResponsesRequest,
    service: ModelServiceDep,
    response: Response,
    http_request: Request,
    inference: InferenceService = Depends(get_inference_service),
    x_miserver_session: Annotated[str | None, Header(alias=SESSION_HEADER)] = None,
    x_miserver_origin: Annotated[str | None, Header(alias=ORIGIN_HEADER)] = None,
) -> Any:
    """
    Answer a conversation in the OpenAI Responses form, streamed or whole.

    Only the loaded model answers. Nothing is stored, so each request carries the whole conversation.
    """
    return await answer(_RESPONSES, body, body.max_output_tokens, http_request, response, service, inference,
                        x_miserver_session, x_miserver_origin)
