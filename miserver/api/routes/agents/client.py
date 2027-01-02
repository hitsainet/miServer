"""What the agent routes do when the client leaves: the model stops and its slot is free, on every engine."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Coroutine
from typing import Any, Optional, TypeVar

import anyio
from fastapi import Request
from fastapi.responses import StreamingResponse

from miserver.core.logging import get_logger
from miserver.services.generation_stop import ClientWatch

logger = get_logger(__name__)
T = TypeVar("T")


class EventStream(StreamingResponse):
    """Closes its events when the client leaves. Starlette leaves an unfinished body to the garbage collector."""

    def __init__(self, lines: AsyncGenerator[str, None], headers: dict[str, str]) -> None:
        super().__init__(lines, media_type="text/event-stream", headers=headers)
        self._lines = lines

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._lines.aclose()


async def unless_client_leaves(work: Coroutine[Any, Any, T], http_request: Request) -> Optional[T]:
    """The result of `work`, or None when the client left first: `work` is then cancelled and has ended.

    For a whole answer. Nothing is written until it is complete, so nothing else notices that the client has gone,
    and the transformers stream takes no `ClientWatch`.
    """
    working = asyncio.ensure_future(work)
    watching = asyncio.ensure_future(ClientWatch.from_request(http_request).wait())
    try:
        await asyncio.wait({working, watching}, return_when=asyncio.FIRST_COMPLETED)
        if not working.done() and watching.exception() is None:
            logger.info("agent_client_left", path=http_request.url.path)
            return None
        return await working  # a broken watch must never fail the request
    finally:
        watching.cancel()
        working.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.wait({working, watching})
