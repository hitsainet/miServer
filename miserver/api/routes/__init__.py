"""
API route registration.

Collects all route modules and registers them with the FastAPI application.
"""

from fastapi import FastAPI

from miserver.api.approval_gate import mark_gated_routes
from miserver.api.routes.agents import agents_router
from miserver.api.routes.management.agent_endpoints import router as agent_endpoints_router
from miserver.api.routes.management.approvals import router as approvals_router
from miserver.api.routes.management.model_probe_capacity import router as model_probe_capacity_router
from miserver.api.routes.management.models import router as models_router
from miserver.api.routes.management.monitoring import router as monitoring_router
from miserver.api.routes.management.probe_sessions import router as probe_sessions_router
from miserver.api.routes.management.probes import router as probes_router
from miserver.api.routes.management.rule_sets import router as rule_sets_router
from miserver.api.routes.management.profiles import router as profiles_router
from miserver.api.routes.management.clusters import router as clusters_router
from miserver.api.routes.management.environment import router as environment_router
from miserver.api.routes.management.circuits import router as circuits_router
from miserver.api.routes.management.jlens import router as jlens_router
from miserver.api.routes.management.circuit_sensing import (
    router as circuit_sensing_router,
)
from miserver.api.routes.management.sensing import router as sensing_router
from miserver.api.routes.management.saes import router as saes_router
from miserver.api.routes.management.serving_math import router as serving_math_router
from miserver.api.routes.management.settings import router as settings_router
from miserver.api.routes.management.weights import router as weights_router
from miserver.api.routes.management.weights_adapters import router as weights_adapters_router
from miserver.api.routes.management.operator_adapter import router as operator_adapter_router
from miserver.api.routes.management.weights_checkpoints import (
    router as weights_checkpoints_router,
)
from miserver.api.routes.openai import openai_router
from miserver.api.routes.system.health import router as health_router


def register_routes(app: FastAPI) -> None:
    """
    Register all API routes with the application.

    Args:
        app: The FastAPI application instance.
    """
    # System routes (health, status, etc.)
    app.include_router(health_router)

    # Management API routes (models, SAE, steering, monitoring, profiles, etc.)
    app.include_router(models_router)
    # Per-model probe limits and measured capacity (operator 2026-10-21).
    app.include_router(model_probe_capacity_router)
    app.include_router(saes_router)
    app.include_router(monitoring_router)
    # Feature 36: BEFORE the probes router, whose `GET /api/probes/{probe_id}` would otherwise
    # match `sessions` as a probe id (pinned by test_probe_session_routes_are_served).
    app.include_router(probe_sessions_router)
    app.include_router(probes_router)
    # 039 S2: rule sets as data (FR-39.17); the attachment routes ride `probes_router`.
    app.include_router(rule_sets_router)
    app.include_router(profiles_router)
    app.include_router(clusters_router)
    app.include_router(circuits_router)
    app.include_router(sensing_router)
    app.include_router(circuit_sensing_router)
    # ENH-016 046 (FTDD §5): the J-Lens routes, after circuit sensing.
    app.include_router(jlens_router)
    # ENH-018 049 (FR-049.25, .26): the served math and the re-run list.
    app.include_router(serving_math_router)
    # ENH-020 057 (FR-057.30): what coding agents asked for since the start.
    app.include_router(agent_endpoints_router)
    # Feature 34: operator settings (the saved Hugging Face token).
    app.include_router(settings_router)
    # Feature 35: environment settings, and the 30 that may change while miServer runs.
    app.include_router(environment_router)
    # Attachable weights (Features 31, 32, 33): three routers under one /api/weights prefix,
    # one per feature, so no two features edit one router file.
    app.include_router(weights_router)
    app.include_router(weights_checkpoints_router)
    app.include_router(weights_adapters_router)
    app.include_router(operator_adapter_router)
    # ENH-008: the approval queue an agent's gated request waits in.
    app.include_router(approvals_router)

    # OpenAI-compatible API routes (mounted at /v1)
    app.include_router(openai_router, prefix="/v1")
    # Coding-agent API routes (ENH-020 058), beside them
    app.include_router(agents_router, prefix="/v1")

    # ENH-008: publish each gated route's action (`x-approval-action`) in the OpenAPI document,
    # from the live table; the coverage guard and `GET /api/approvals/actions` read it.
    mark_gated_routes(app)
