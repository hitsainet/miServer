"""The Anthropic error form (058 FTDD §6), the paths that answer in it, and the count of refusals."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from miserver.core.logging import get_logger
from miserver.services.agent_requests.anthropic_write import error_type, wire_status
from miserver.services.agent_requests.stats import STATS

logger = get_logger(__name__)

MESSAGES_PATH = "/v1/messages"
RESPONSES_PATH = "/v1/responses"
#: The paths that answer a conversation, and the name the status view counts each under.
_COUNTED = {MESSAGES_PATH: "messages", RESPONSES_PATH: "responses"}


def is_anthropic_route(request: Request) -> bool:
    """`/v1/messages` and the paths below it, by whole segments."""
    path = request.url.path
    return path == MESSAGES_PATH or path.startswith(MESSAGES_PATH + "/")


def anthropic_error(
    status: int, message: str, *, code: str, retry_after: Optional[int] = None, headers: Optional[Mapping[str, str]] = None,
) -> JSONResponse:
    status = wire_status(status, retry_after)
    kind, request_id = error_type(status), f"req_{uuid.uuid4().hex[:24]}"
    # The line that ties the id a user reads in the client to this server's log.
    logger.info("anthropic_error", request_id=request_id, status_code=status, error_type=kind, code=code.lower())
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": kind, "message": message}, "request_id": request_id},
        headers={"request-id": request_id, **({"retry-after": str(retry_after)} if retry_after else {}),
                 **(headers or {})})


def count_refusal(request: Request, code: str) -> None:
    """A request refused before its answer began. Counted here: nothing later will. Not an agent's: nothing happens."""
    endpoint = _COUNTED.get(request.url.path) if request.method == "POST" else None
    if endpoint:
        STATS.request(endpoint)
        STATS.error(endpoint, code.lower())


def anthropic_refusal(
    request: Request, status: int, message: str, *, code: str, retry_after: Optional[int] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> JSONResponse:
    """The answer to a request refused before its answer began."""
    count_refusal(request, code)
    return anthropic_error(status, message, code=code, retry_after=retry_after, headers=headers)
