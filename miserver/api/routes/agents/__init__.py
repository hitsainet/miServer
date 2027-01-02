"""The endpoints coding agents use (ENH-020). One internal request behind them: `miserver.services.agent_requests`."""

from fastapi import APIRouter

from miserver.api.routes.agents.messages import router as messages_router
from miserver.api.routes.agents.responses import router as responses_router

agents_router = APIRouter(tags=["agents"])
agents_router.include_router(messages_router)
agents_router.include_router(responses_router)

__all__ = ["agents_router"]
