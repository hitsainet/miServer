"""
Health check endpoints.

Provides health and readiness checks for load balancers, monitoring,
and container orchestration systems.
"""

import re
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

import structlog
from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from miserver import __version__
from miserver.api.dependencies import get_inference_service, get_model_loader
from miserver.api.schemas.lease import LeaseStatusResponse, lease_summary
from miserver.api.schemas.weights import WeightsHealthSummary
from miserver.core.backpressure import retry_after_for
from miserver.core.error_reference import new_error_id
from miserver.core.resilience import CircuitBreaker, huggingface_circuit
from miserver.services.sae_service import AttachedSAEState
from miserver.api.schemas.health_answers import InferenceBackendInfo, VersionInfo

router = APIRouter(prefix="/api/health", tags=["system"])

logger = structlog.get_logger()


class HealthStatus(str, Enum):
    """Health status values."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class ComponentHealth(BaseModel):
    """Health status of a single component."""

    name: str = Field(..., description="Component name")
    status: HealthStatus = Field(..., description="Component status")
    message: Optional[str] = Field(None, description="Additional status message")
    latency_ms: Optional[float] = Field(None, description="Check latency in milliseconds")


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: HealthStatus = Field(..., description="Overall health status")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(..., description="Current server time (UTC)")
    uptime_seconds: Optional[float] = Field(None, description="Server uptime in seconds")


class ReadinessResponse(BaseModel):
    """Response schema for readiness check."""

    ready: bool = Field(..., description="Whether the service is ready to accept requests")
    status: HealthStatus = Field(..., description="Overall health status")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(..., description="Current server time (UTC)")
    components: list[ComponentHealth] = Field(
        default_factory=list,
        description="Health status of individual components",
    )
    model_loaded: bool = Field(False, description="Whether a model is currently loaded")
    sae_attached: bool = Field(False, description="Whether an SAE is currently attached")


class CircuitBreakerStatus(BaseModel):
    """Status of a circuit breaker."""

    name: str = Field(..., description="Circuit breaker name")
    state: str = Field(..., description="Current state (closed, open, half_open)")
    failure_count: int = Field(..., description="Current failure count")
    is_open: bool = Field(..., description="Whether circuit is currently blocking requests")


class ActiveProfileInfo(BaseModel):
    """The active steering profile, surfaced for the unified MCP server
    (Feature 9): agents answer 'what is steering right now?' from one
    detailed-health call instead of a second round-trip."""

    id: str = Field(..., description="Profile ID")
    name: str = Field(..., description="Profile display name")
    source_kind: str = Field("manual", description="'manual' or 'cluster'")
    intensity: float = Field(1.0, description="Current lambda dial (clusters)")
    sensing_enabled: bool = Field(False, description="Sensing intent (Feature 11)")


class InferenceState(BaseModel):
    """The request queue and backend, as a stable contract (Feature 29, FR-29.7).

    ⚠ `queue_pending` counts requests WAITING PLUS HOLDING a slot (it is incremented before the
    semaphore is taken); `queue_waiting` is the waiting part alone. Unmeasured is null, never 0:
    `in_flight`, `queue_waiting` and `estimated_wait_seconds` are null while continuous batching
    runs (its requests hold no queue slot, and it exposes no active count — T-90), and
    `batch_backlog_rows` is null until a batch API registers a provider (Feature 26).
    """

    model_config = ConfigDict(extra="forbid")

    backend: Optional[str] = Field(None, description="'queue' (serial) or 'cbm'")
    cbm_enabled: Optional[bool] = Field(None, description="Continuous batching configured")
    cbm_running: Optional[bool] = Field(None, description="Continuous batching serving now")
    queue_pending: Optional[int] = Field(
        None, description="Interactive requests waiting PLUS holding a slot"
    )
    queue_max_concurrent: Optional[int] = Field(None, description="Slots (MAX_CONCURRENT_REQUESTS)")
    queue_max_pending: Optional[int] = Field(None, description="MAX_PENDING_REQUESTS")
    in_flight: Optional[int] = Field(
        None,
        description=(
            "Slots held now, the idle cache release included (T-90), plus batch chunks once "
            "Feature 26 ships; null while continuous batching runs"
        ),
    )
    queue_waiting: Optional[int] = Field(
        None,
        description="Interactive requests waiting: queue_pending - holding; null under CBM",
    )
    batch_backlog_rows: Optional[int] = Field(
        None, description="Rows not yet run across in-progress batches; null with no batch API"
    )
    estimated_wait_seconds: Optional[float] = Field(
        None,
        description=(
            "ESTIMATE of a new request's wait for a slot: median recent slot-holding time x "
            "(queue_waiting + in_flight) / queue_max_concurrent; null below 3 samples or under CBM"
        ),
    )
    error: Optional[str] = Field(
        None, description="Set when the block could not be read; the other fields are then null"
    )


def read_inference_state(inference_service: Any) -> InferenceState:
    """The typed `inference` block. Always returns one: a failure is reported in `error`."""
    from miserver.core.backpressure import backlog_rows, estimate_wait_seconds

    try:
        queue = inference_service.request_queue
        cbm_enabled = inference_service._cbm_backend is not None
        cbm_running = bool(inference_service._use_cbm())
        holding = queue.holding_count
        return InferenceState(
            backend="cbm" if cbm_running else "queue",
            cbm_enabled=cbm_enabled,
            cbm_running=cbm_running,
            queue_pending=queue.pending_count,
            queue_max_concurrent=queue.max_concurrent,
            queue_max_pending=queue.max_pending,
            in_flight=None if cbm_running else holding + queue.background_holding_count,
            queue_waiting=None if cbm_running else max(queue.pending_count - holding, 0),
            batch_backlog_rows=backlog_rows(),
            estimated_wait_seconds=estimate_wait_seconds(queue, cbm_running),
        )
    except Exception as e:  # noqa: BLE001 - the block is reported, never silently omitted
        # The exception's text stays in the log; the block says it is unavailable and which
        # log line explains why (error id), never the text itself.
        error_id = new_error_id()
        logger.warning("health_inference_state_unavailable", error_id=error_id, error_type=type(e).__name__, error=str(e))
        return InferenceState(error=f"unavailable (error id {error_id}); see the server log")


class _Ignoring(BaseModel):
    #: ⚠ `extra="ignore"`: a key the telemetry snapshot carries that is NOT named here is DROPPED
    #: from the response, so only the fields below can ever reach a caller (038 FTDD §5.7).
    model_config = ConfigDict(extra="ignore")


class TelemetryErrorView(_Ignoring):
    type: str = Field(..., description="The error's CLASS (or HTTPnnn) — never its message")
    at: Optional[str] = None


class TelemetryQueueView(_Ignoring):
    used: int = 0
    capacity: int = 0


class TelemetrySignalHealth(_Ignoring):
    state: str = Field(..., description="disabled | healthy | degraded | unavailable")
    exported: int = 0
    failed: int = 0
    dropped: int = 0
    last_success_at: Optional[str] = None
    last_error: Optional[TelemetryErrorView] = None
    queue: TelemetryQueueView = Field(default_factory=TelemetryQueueView)


class TelemetrySamplerView(_Ignoring):
    kind: str
    ratio: float


class TelemetryLogFilterView(_Ignoring):
    origins: list[str] = Field(default_factory=list)


class TelemetryConfigView(_Ignoring):
    """The effective, NON-SECRET configuration: credentials only as set/not set; the endpoint with
    userinfo, query and fragment stripped."""

    endpoint: Optional[str] = None
    protocol: str = "http/protobuf"
    transport: Optional[str] = None
    headers_set: bool = False
    tls_ca_file_set: bool = False
    tls_client_cert_set: bool = False
    tls_client_key_set: bool = False
    service_name: Optional[str] = None
    service_instance_id: Optional[str] = None
    deployment_environment: Optional[str] = None
    sampler: Optional[TelemetrySamplerView] = None
    series_cap: Optional[int] = None
    queue_size: Optional[int] = None
    batch_size: Optional[int] = None
    export_timeout_s: Optional[float] = None
    retry_horizon_s: Optional[float] = None
    drain_deadline_s: Optional[float] = None
    metric_interval_s: Optional[float] = None
    stateless_export_permitted: bool = False
    result_log_filter: Optional[TelemetryLogFilterView] = None
    sdk_disabled: bool = False
    sdk_version: Optional[str] = None
    semconv_schema_url: Optional[str] = None


class TelemetryHealth(_Ignoring):
    """038 FR-38.13: OpenTelemetry export state. Every signal reads `disabled` unless the operator
    switched it on. `error` (a class name) only when the snapshot itself failed."""

    enabled: Optional[bool] = None
    config: Optional[TelemetryConfigView] = None
    signals: Optional[dict[str, TelemetrySignalHealth]] = None
    series_overflow: Optional[int] = None
    attributes_dropped: Optional[int] = None
    deletion_note: Optional[str] = None
    error: Optional[str] = None


def read_telemetry_health() -> TelemetryHealth:
    """The `telemetry` block (038 FTDD §5.7). Never raises."""
    try:
        from miserver.telemetry import health as telemetry_health

        return TelemetryHealth.model_validate(telemetry_health.snapshot())
    except Exception as exc:  # noqa: BLE001 - reported, never the route failed
        return TelemetryHealth(error=type(exc).__name__)


# ── 040 FR-040.12 (BR-023, PD-S1, CF-4, CF-24): old names still in use ──────────────────


class LegacyNameInUse(BaseModel):
    """One old name set now or used within `in_use_window_hours`. Names only, never a value."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["env", "host"]
    old: str
    new: str
    last_seen: datetime


class LegacyNamePair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    old: str
    new: str


class LegacyNamesHealth(BaseModel):
    """The suite's one `legacy_names` block (BR-023): exactly these four keys in every app."""

    model_config = ConfigDict(extra="forbid")
    in_use: list[LegacyNameInUse]
    also_set: list[LegacyNamePair]
    conflicts: list[LegacyNamePair]
    retired_but_set: list[str]


class LegacyNamesMeta(BaseModel):
    """Diagnostics beside the shared block, so "nothing seen", "nothing watched" and "could not
    read" stay distinguishable. ALWAYS present, `error` always emitted (null when clean): S001
    reads a missing block or a missing `error` key as an unmeasured day (CF-24)."""

    model_config = ConfigDict(extra="forbid")
    observing_since: Optional[datetime]
    last_flush_at: Optional[datetime]
    watching: dict[str, int]
    in_use_window_hours: int
    transition_hosts: list[str]
    unobserved_hosts: list[str]
    #: Each transition host's new host (040 FR-040.31): the admin UI's old-address notice reads it.
    new_host_for: dict[str, str]
    retire_on: Optional[date]
    error: Optional[str]


async def read_legacy_names() -> tuple[Optional[LegacyNamesHealth], LegacyNamesMeta]:
    """Both blocks, from the store (never raises): a store or shape failure is `meta.error`, and the
    route still answers 200 (the `read_telemetry_health` rule)."""
    from miserver.db import base as _db_base
    from miserver.services.legacy_names_store import read_block

    try:
        block, meta = await read_block(_db_base.async_session_factory)
        return LegacyNamesHealth.model_validate(block), LegacyNamesMeta.model_validate(meta)
    except Exception as exc:  # noqa: BLE001 - reported, never the route failed
        from miserver.core import legacy_names
        from miserver.services.legacy_names_store import IN_USE_WINDOW

        return None, LegacyNamesMeta(
            observing_since=None, last_flush_at=None, watching={}, error=type(exc).__name__,
            in_use_window_hours=int(IN_USE_WINDOW.total_seconds() // 3600),
            transition_hosts=sorted(a.old for a in legacy_names.HOST_ALIASES),
            unobserved_hosts=sorted(a.old for a in legacy_names.HOST_ALIASES if not a.observed),
            new_host_for={a.old: a.new for a in legacy_names.HOST_ALIASES},
            retire_on=None)


class RuleRunnerHealth(BaseModel):
    """The `rule-runner` sidecar as the API process sees it (039 S3; F-1 of the 039 desk review, 2026-11-28).

    Read through `runner_client.health`, the worker's own `health` frame: `ok` (it answered and its guest bundle
    loaded), `refused` (it answered and is failing closed: `reason` is its status, e.g. a bundle it refused), or
    `unreachable` (no answer within the wait: `reason` `rule_worker_unavailable`). Reported only: code rules run
    after the response (D41), so the block never changes the overall `status`.
    """

    model_config = ConfigDict(extra="forbid")
    state: Literal["ok", "refused", "unreachable"]
    reason: Optional[str]


#: Seconds the detailed health waits for the worker's `health` frame (the client's own wait is longer).
RULE_RUNNER_HEALTH_WAIT_S = 1.0
#: The only `reason` a refused worker's status may pass on: one lower-case word of at most 64 characters.
_STATUS_WORD = re.compile(r"[a-z][a-z0-9_]{0,63}")


async def read_rule_runner_health() -> RuleRunnerHealth:
    """The `rule_runner` block. Never raises: whatever goes wrong reads `unreachable`."""
    import asyncio

    from miserver.core.config import settings
    from miserver.rules import runner_client

    try:
        frame = await asyncio.wait_for(runner_client.health(settings.RULE_RUNNER_SOCKET),
                                       timeout=RULE_RUNNER_HEALTH_WAIT_S)
    except Exception:  # noqa: BLE001 - reported, never the route failed
        frame = None
    if not isinstance(frame, dict):
        return RuleRunnerHealth(state="unreachable", reason=runner_client.WORKER_UNAVAILABLE)
    status = frame.get("status")
    if status == "ok":
        return RuleRunnerHealth(state="ok", reason=None)
    # The worker's own status WORD (`bundle_mismatch`, `seccomp_unavailable`); nothing else from its frame is passed
    # on. Anything that is not one word (a path, a message, a traceback, a non-string, an over-long value) reads
    # `rule_error`: a cut of free text could still carry the runner's internals (review of train S-2).
    word = isinstance(status, str) and _STATUS_WORD.fullmatch(status) is not None
    return RuleRunnerHealth(state="refused", reason=status if word else runner_client.RULE_ERROR)


class DetailedHealthResponse(BaseModel):
    """Detailed health response with all system information."""

    status: HealthStatus = Field(..., description="Overall health status")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(..., description="Current server time (UTC)")
    components: list[ComponentHealth] = Field(
        default_factory=list,
        description="Health status of individual components",
    )
    circuit_breakers: list[CircuitBreakerStatus] = Field(
        default_factory=list,
        description="Circuit breaker statuses",
    )
    model_loaded: bool = Field(False, description="Whether a model is currently loaded")
    model_name: Optional[str] = Field(None, description="Name of loaded model")
    model_placement: Optional[dict[str, Any]] = Field(
        None,
        description=(
            "Card(s) the loaded model is on: mode, reason, devices, gpu_indices "
            "and memory_by_device_mb"
        ),
    )
    sae_attached: bool = Field(False, description="Whether an SAE is currently attached")
    sae_id: Optional[str] = Field(
        None,
        description=(
            "ID of the FIRST attached SAE (back-compat singular view). With a "
            "multi-SAE circuit attached, see sae_count/sae_ids for the full set."
        ),
    )
    sae_count: int = Field(
        0, description="Number of attached (sae_id, layer) entries (Feature 12)"
    )
    sae_ids: list[str] = Field(
        default_factory=list,
        description="Every attached SAE id, in attachment order (Feature 12)",
    )
    inference: InferenceState = Field(
        ..., description="Request queue and backend state (typed contract, Feature 29)"
    )
    lease: Optional[LeaseStatusResponse] = Field(
        None,
        description=(
            "The live lease on the resident model (holder, reason, expiry), or null. Never "
            "the lease ID (Feature 29)."
        ),
    )
    active_profile: Optional[ActiveProfileInfo] = Field(
        None, description="Currently active steering profile (null when none)"
    )
    weights: Optional[WeightsHealthSummary] = Field(
        None,
        description=(
            "Weight state and attachment (Feature 31): weights_state, barrier, attached, "
            "attachment_state; `error` when they could not be read. Never the attachment ID."
        ),
    )
    telemetry: Optional[TelemetryHealth] = Field(
        None,
        description=(
            "OpenTelemetry export (Feature 38): per-signal state (disabled unless switched on), "
            "counters, the non-secret effective configuration and the deletion note."
        ),
    )
    legacy_names: Optional[LegacyNamesHealth] = Field(
        None,
        description=(
            "Environment names and hosts from before the rename that are still in use (040, BR-023): in_use, "
            "also_set, conflicts, retired_but_set. Names only, never values."
        ),
    )
    legacy_names_meta: LegacyNamesMeta = Field(
        ...,
        description=(
            "Diagnostics for legacy_names: observing_since, last_flush_at, watching, the window, "
            "the transition and unobserved hosts, each one's new host, retire_on, and error (null "
            "when the read worked)."
        ),
    )
    rule_runner: Optional[RuleRunnerHealth] = Field(
        None,
        description=(
            "The rule-runner sidecar (039 S3), from its own health frame: state ok, refused (failing closed, "
            "reason its status) or unreachable (reason rule_worker_unavailable). Reported only; it never changes "
            "status."
        ),
    )


def read_weights_summary() -> WeightsHealthSummary:
    """The `weights` block (FR-31.16.3). Never raises: a read error is reported, not the
    endpoint failed (the FR-29.7.1 rule)."""
    try:
        from miserver.services.weight_attachment import get_weight_service
        from miserver.services.weight_barrier import get_weight_barrier

        snap = get_weight_barrier().snapshot()
        view = get_weight_service().attachment_view()
        return WeightsHealthSummary(
            weights_state=snap.weights_state,
            barrier=snap.barrier,
            attached=view is not None,
            attachment_state=(None if view is None else ("stale" if view.stale else "active")),
        )
    except Exception as e:  # noqa: BLE001 - reporting, not a component check
        # The exception's text stays in the log; the block says it is unavailable and which
        # log line explains why (error id), never the text itself.
        error_id = new_error_id()
        logger.warning("health_weights_unavailable", error_id=error_id, error_type=type(e).__name__, error=str(e))
        return WeightsHealthSummary(error=f"unavailable (error id {error_id}); see the server log")


# Track server start time for uptime calculation
_start_time: Optional[datetime] = None


def get_start_time() -> datetime:
    """Get or initialize server start time."""
    global _start_time
    if _start_time is None:
        _start_time = datetime.now(timezone.utc)
    return _start_time


def get_circuit_breaker_status(circuit: CircuitBreaker) -> CircuitBreakerStatus:
    """Get status of a circuit breaker."""
    return CircuitBreakerStatus(
        name=circuit.name,
        state=circuit.state.state.value,
        failure_count=circuit.state.failure_count,
        is_open=circuit.is_open,
    )


@router.get(
    "",
    response_model=HealthResponse,
    summary="Liveness check",
    description="Simple liveness check for container orchestration. Returns 200 if server is running.",
)
async def liveness_check() -> HealthResponse:
    """
    Liveness check endpoint.

    This is a lightweight check that confirms the server is running.
    Use /readiness for a more comprehensive check.
    """
    start_time = get_start_time()
    uptime = (datetime.now(timezone.utc) - start_time).total_seconds()

    return HealthResponse(
        status=HealthStatus.HEALTHY,
        version=__version__,
        timestamp=datetime.now(timezone.utc),
        uptime_seconds=uptime,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        200: {"description": "Service is ready"},
        503: {"description": "Service is not ready"},
    },
    summary="Readiness check",
    description="Comprehensive readiness check. Returns 200 if service is ready to accept requests.",
)
async def readiness_check(
    inference_service=Depends(get_inference_service),
    model_loader=Depends(get_model_loader),
) -> JSONResponse:
    """
    Readiness check endpoint.

    Checks if the service is ready to accept inference requests.
    Returns 503 if any critical components are unhealthy.
    """
    components: list[ComponentHealth] = []
    overall_status = HealthStatus.HEALTHY

    # Check model loader
    try:
        is_loaded = model_loader.is_loaded
        model_name = model_loader.model_name if is_loaded else None
        components.append(ComponentHealth(
            name="model_loader",
            status=HealthStatus.HEALTHY if is_loaded else HealthStatus.DEGRADED,
            message=f"Model loaded: {model_name}" if is_loaded else "No model loaded",
        ))
        if not is_loaded:
            overall_status = HealthStatus.DEGRADED
    except Exception as e:
        logger.error("health_check_error", component="model_loader", error=str(e))
        components.append(ComponentHealth(
            name="model_loader",
            status=HealthStatus.UNHEALTHY,
            message="Component check failed — see server logs",
        ))
        overall_status = HealthStatus.UNHEALTHY

    # Check HuggingFace circuit breaker
    hf_circuit_status = get_circuit_breaker_status(huggingface_circuit)
    if hf_circuit_status.is_open:
        components.append(ComponentHealth(
            name="huggingface_circuit",
            status=HealthStatus.DEGRADED,
            message=f"Circuit open after {hf_circuit_status.failure_count} failures",
        ))
        if overall_status == HealthStatus.HEALTHY:
            overall_status = HealthStatus.DEGRADED
    else:
        components.append(ComponentHealth(
            name="huggingface_circuit",
            status=HealthStatus.HEALTHY,
            message=f"Circuit {hf_circuit_status.state}",
        ))

    # Determine if ready (healthy or degraded is acceptable)
    is_ready = overall_status != HealthStatus.UNHEALTHY

    # Get model and SAE status
    model_loaded = False
    try:
        model_loaded = model_loader.is_loaded
    except Exception:
        pass

    sae_attached = AttachedSAEState().is_attached

    response = ReadinessResponse(
        ready=is_ready,
        status=overall_status,
        version=__version__,
        timestamp=datetime.now(timezone.utc),
        components=components,
        model_loaded=model_loaded,
        sae_attached=sae_attached,
    )

    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    # Feature 29: a 503 says when to retry (FR-29.6.1); the readiness probe has its own value.
    headers = (
        {"Retry-After": str(retry_after_for("READINESS"))} if not is_ready else None
    )
    return JSONResponse(
        content=response.model_dump(mode="json"), status_code=status_code, headers=headers
    )


def _model_placement(model_loader: Any) -> Optional[dict[str, Any]]:
    """The loaded model's placement, or None. Never fails the health check."""
    try:
        current = model_loader.current_model
        placement = getattr(current, "placement", None)
        if not isinstance(placement, dict):
            return None
        return {
            **placement,
            "memory_by_device_mb": dict(getattr(current, "memory_by_device_mb", {}) or {}),
        }
    except Exception as e:  # noqa: BLE001 - reporting, not a component check
        logger.warning("health_placement_unavailable", error=str(e))
        return None


class GpuProcess(BaseModel):
    """One compute process on a card, as nvidia-smi counts it (CUDA context included)."""

    model_config = ConfigDict(extra="forbid")

    pid: int
    used_mb: int


class GpuCardMemory(BaseModel):
    """One card's memory (Feature 29, FR-29.8). Unmeasured is null, never 0."""

    model_config = ConfigDict(extra="forbid")

    smi_index: int = Field(..., description="nvidia-smi's index")
    uuid: Optional[str] = None
    name: Optional[str] = None
    total_mb: Optional[int] = None
    used_mb: Optional[int] = None
    free_mb: Optional[int] = None
    torch_index: Optional[int] = Field(
        None, description="torch's index, matched by UUID; null when torch cannot see the card"
    )
    torch_measured: bool = Field(
        ..., description="True only on a card miServer placed a transformers model on"
    )
    millm_allocated_mb: Optional[int] = Field(None, description="torch allocated; null unmeasured")
    millm_reserved_mb: Optional[int] = Field(
        None, description="torch reserved (excludes the CUDA context); null unmeasured"
    )
    engine_memory: Optional[str] = Field(
        None, description="'not_measured_by_torch' on cards a resident GGUF model occupies"
    )
    processes: Optional[list[GpuProcess]] = Field(
        None, description="nvidia-smi's per-process list for this card; null when unavailable"
    )
    processes_reason: Optional[str] = None


class GpuMemoryResponse(BaseModel):
    """`GET /api/health/gpus`."""

    model_config = ConfigDict(extra="forbid")

    read_at: datetime
    cards: list[GpuCardMemory]
    reason: Optional[str] = Field(None, description="Why `cards` is empty, when it is")


@router.get(
    "/gpus",
    response_model=GpuMemoryResponse,
    summary="Per-card GPU memory",
    description=(
        "Total, used and free memory per card from nvidia-smi, and miServer's own allocated and "
        "reserved memory on the cards it placed a transformers model on. Never creates a CUDA "
        "context; takes no request-queue slot."
    ),
)
async def gpu_memory() -> GpuMemoryResponse:
    """nvidia-smi can take its five-second timeout, so the read runs in a worker thread."""
    import asyncio

    from miserver.services.gpu_memory import read_gpu_memory

    return GpuMemoryResponse.model_validate(await asyncio.to_thread(read_gpu_memory))


@router.get(
    "/detailed",
    response_model=DetailedHealthResponse,
    summary="Detailed health check",
    description="Detailed health status including all components and circuit breakers.",
)
async def detailed_health_check(
    inference_service=Depends(get_inference_service),
    model_loader=Depends(get_model_loader),
) -> DetailedHealthResponse:
    """
    Detailed health check endpoint.

    Returns comprehensive health information including:
    - Component health status
    - Circuit breaker states
    - Model and SAE status
    """
    components: list[ComponentHealth] = []
    circuit_breakers: list[CircuitBreakerStatus] = []
    overall_status = HealthStatus.HEALTHY

    # F19 R2-19: circuit claims. Reported as DEGRADED rather than unhealthy —
    # the server serves fine, but activations on the affected layers will be
    # refused until it restarts, and a readiness probe should be able to see
    # that.
    if CIRCUIT_CLAIMS_DEGRADED["degraded"]:
        components.append(ComponentHealth(
            name="circuit_claims",
            status=HealthStatus.DEGRADED,
            message=(
                "Startup could not reconcile layer claims — activations on "
                "affected layers will be refused until this process restarts: "
                f"{CIRCUIT_CLAIMS_DEGRADED['reason']}"
            ),
        ))
        if overall_status == HealthStatus.HEALTHY:
            overall_status = HealthStatus.DEGRADED
    else:
        components.append(ComponentHealth(
            name="circuit_claims",
            status=HealthStatus.HEALTHY,
            message="Layer claims reconciled at startup",
        ))

    # Check model loader
    model_loaded = False
    model_name = None
    try:
        model_loaded = model_loader.is_loaded
        if model_loaded:
            model_name = model_loader.model_name
        components.append(ComponentHealth(
            name="model_loader",
            status=HealthStatus.HEALTHY,
            message=f"Model: {model_name}" if model_loaded else "No model loaded",
        ))
    except Exception as e:
        logger.error("health_check_error", component="model_loader", error=str(e))
        components.append(ComponentHealth(
            name="model_loader",
            status=HealthStatus.UNHEALTHY,
            message="Component check failed — see server logs",
        ))
        overall_status = HealthStatus.UNHEALTHY

    # Get all circuit breaker statuses
    hf_status = get_circuit_breaker_status(huggingface_circuit)
    circuit_breakers.append(hf_status)

    if hf_status.is_open:
        if overall_status == HealthStatus.HEALTHY:
            overall_status = HealthStatus.DEGRADED

    # Inference backend info: typed and always present (FR-29.7.1). It vanished silently on any
    # error before Feature 29.
    inference_info = read_inference_state(inference_service)

    # The resident model's lease (FR-29.5.1), through the one lease serialiser. No nvidia-smi
    # and no database on this path.
    lease_info: Optional[LeaseStatusResponse] = None
    try:
        from miserver.services.model_lease import get_lease_registry

        record = get_lease_registry().current(model_loader.loaded_model_id)
        lease_info = lease_summary(record) if record is not None else None
    except Exception as e:  # noqa: BLE001 - reporting, not a component check
        logger.warning("health_lease_unavailable", error=str(e))

    sae_state = AttachedSAEState()
    # Active steering profile (Feature 9: one-call status for MCP agents).
    # Best-effort: a DB hiccup must not fail the health endpoint.
    active_profile: Optional[ActiveProfileInfo] = None
    try:
        from miserver.db.base import async_session_factory
        from miserver.db.repositories.profile_repository import ProfileRepository

        async with async_session_factory() as session:
            active = await ProfileRepository(session).get_active()
        if active is not None:
            active_profile = ActiveProfileInfo(
                id=active.id,
                name=active.name,
                source_kind=active.source_kind or "manual",
                intensity=active.intensity if active.intensity is not None else 1.0,
                sensing_enabled=bool(active.sensing_enabled),
            )
    except Exception as e:
        logger.warning("health_active_profile_lookup_failed", error=str(e))

    legacy_names_block, legacy_names_meta = await read_legacy_names()
    return DetailedHealthResponse(
        status=overall_status,
        version=__version__,
        timestamp=datetime.now(timezone.utc),
        components=components,
        circuit_breakers=circuit_breakers,
        model_loaded=model_loaded,
        model_name=model_name,
        model_placement=_model_placement(model_loader) if model_loaded else None,
        sae_attached=sae_state.is_attached,
        sae_id=sae_state.attached_sae_id,
        # Multi-SAE aware (Feature 12/13): a cross-layer circuit attaches
        # several SAEs, so the singular id alone under-reports what is live.
        sae_count=sae_state.count,
        sae_ids=[e.sae_id for e in sae_state.entries()],
        inference=inference_info,
        lease=lease_info,
        active_profile=active_profile,
        weights=read_weights_summary(),
        # 038 FR-38.13: never null after S2 (control M13 deletes this line).
        telemetry=read_telemetry_health(),
        # 040 FR-040.12: control NC-52 deletes this line.
        legacy_names=legacy_names_block,
        legacy_names_meta=legacy_names_meta,
        # 039 desk F-1 (train S-2): the runner's health frame had no production reader.
        rule_runner=await read_rule_runner_health(),
    )


@router.get(
    "/circuits",
    response_model=list[CircuitBreakerStatus],
    summary="Circuit breaker status",
    description="Get status of all circuit breakers.",
)
async def get_circuit_breaker_statuses() -> list[CircuitBreakerStatus]:
    """
    Get circuit breaker statuses.

    Returns the current state of all circuit breakers in the system.
    """
    return [
        get_circuit_breaker_status(huggingface_circuit),
    ]


@router.post(
    "/circuits/{name}/reset",
    response_model=CircuitBreakerStatus,
    summary="Reset circuit breaker",
    description="Manually reset a circuit breaker to closed state.",
)
async def reset_circuit_breaker(name: str) -> CircuitBreakerStatus:
    """
    Reset a circuit breaker.

    Manually resets the circuit breaker to closed state.
    Use with caution - only reset if you know the underlying issue is resolved.
    """
    circuits = {
        "huggingface": huggingface_circuit,
    }

    if name not in circuits:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=404,
            detail=f"Circuit breaker '{name}' not found",
        )

    circuits[name].reset()
    logger.info("circuit_breaker_reset", name=name)

    return get_circuit_breaker_status(circuits[name])


# ============================================================================
# Metrics Endpoints
# ============================================================================


class MetricsResponse(BaseModel):
    """Application metrics for observability."""

    # Request metrics
    total_requests: int = Field(0, description="Total requests processed")
    active_requests: int = Field(0, description="Currently active requests")
    request_errors: int = Field(0, description="Total request errors")

    # Model metrics
    model_loaded: bool = Field(False, description="Whether a model is loaded")
    model_name: Optional[str] = Field(None, description="Name of loaded model")
    model_load_count: int = Field(0, description="Total model loads since startup")
    model_unload_count: int = Field(0, description="Total model unloads since startup")

    # SAE metrics
    sae_attached: bool = Field(False, description="Whether an SAE is attached")
    sae_id: Optional[str] = Field(None, description="ID of attached SAE")

    # Steering metrics
    steering_enabled: bool = Field(False, description="Whether steering is enabled")
    #: Feature 19. How many circuits are steering right now, over how many
    #: layers, and how many of those layers carry MORE THAN ONE circuit.
    #: `circuit_layers_composed > 0` is the alertable condition: on a composed
    #: layer the rung header is suppressed, because no single circuit's
    #: evidence describes the response.
    circuits_serving: int = Field(0, description="Circuits currently steering")
    circuit_layers_served: int = Field(
        0, description="Distinct layers steered by circuits"
    )
    circuit_layers_composed: int = Field(
        0, description="Layers carrying more than one circuit (rung suppressed)"
    )
    #: R2-16: unrepaired claim/steering divergences. Alert on the RATE.
    circuit_claim_faults: int = Field(
        0, description="Claim/steering divergences that could not be repaired"
    )
    #: R3-17: what the CLAIMS TABLE says is composed — which is what actually
    #: suppresses the rung header. `circuit_layers_composed` is the RUNTIME
    #: view. Equal is healthy; a gap means the gate and the runtime disagree.
    circuit_layers_composed_claimed: int = Field(
        0, description="Layers the claims table records as composed"
    )
    active_features: int = Field(0, description="Number of active steering features")

    # Monitoring metrics
    monitoring_enabled: bool = Field(False, description="Whether monitoring is enabled")
    monitored_features: int = Field(0, description="Number of monitored features")

    # Circuit breaker metrics
    circuit_breaker_open: bool = Field(False, description="Whether any circuit is open")
    circuit_breaker_trips: int = Field(0, description="Total circuit breaker trips")

    # System metrics
    uptime_seconds: float = Field(0.0, description="Server uptime in seconds")
    timestamp: datetime = Field(..., description="Current server time (UTC)")


# Simple in-memory counters for metrics
#: F19 R2-19. Set when startup could not release or reconcile layer claims.
#:
#: The app comes up and serves either way — refusing to start over a
#: bookkeeping table would be worse — but stale claims REFUSE every activation
#: on their layers for the life of the process, with no runtime remedy. Without
#: this the only clue was one WARNING in startup logs that has already scrolled
#: away, and /health reported a fully healthy system.
CIRCUIT_CLAIMS_DEGRADED: dict[str, Any] = {"degraded": False, "reason": None}


def circuit_serving_snapshot() -> tuple[int, int, int]:
    """`(circuits_serving, layers_served, layers_composed)` — ONE definition.

    F19 R2-20: the JSON and Prometheus surfaces each re-implemented this scan,
    and already differed in how they derived `layers_served` (a set of layers
    vs the length of a holder map). Two surfaces computing the same three
    numbers independently is a place for them to drift, and an operator whose
    dashboard reads one and whose alert reads the other would have no way to
    tell which was right.

    Read from the in-memory owner map, not the claims table: /metrics is
    scraped continuously and must not add a DB round-trip per scrape, and the
    owner map is what is ACTUALLY steering.

    F19 R3-17 — WHICH AUTHORITY THIS IS, stated precisely, because there are
    three and they can disagree:

      1. the OWNER MAP — what is contributing to each layer right now;
      2. the CLAIMS TABLE — what the gate recorded and, via
         `_any_layer_composed`, what actually SUPPRESSES the rung header;
      3. the claim gate's own verdict at activation time.

    R2-11 widened this metric to count non-circuit co-tenants so it would
    "agree with header suppression". It does not: suppression reads the CLAIMS
    TABLE, so a cluster co-tenant makes this metric report composed while the
    header is still emitted.

    That is the same two-authorities-disagreeing defect R2-11 set out to
    remove, inverted. The honest fix is not to pick one — the runtime truth and
    the recorded truth are both worth knowing, and a divergence between them is
    itself the interesting signal. `circuit_layers_composed` reports the
    RUNTIME (this map); `circuit_layers_composed_claimed` reports what the
    claims table says. Equal is healthy; a gap means the gate and the runtime
    have drifted.
    """
    state = AttachedSAEState()
    circuit_owners = [o for o in state._owners if o.startswith("circuit:")]

    circuit_held: set[int] = set()
    for owner in circuit_owners:
        circuit_held.update(state.owner_keys(owner))

    # EVERY owner on a circuit-held layer counts (R2-11): a slice-fallback
    # co-tenant is a cluster profile, not a circuit owner, and composing with
    # one still suppresses the rung header.
    holders: dict[int, int] = {}
    for owner in state._owners:
        for layer in state.owner_keys(owner):
            if layer in circuit_held:
                holders[layer] = holders.get(layer, 0) + 1

    return (
        len(circuit_owners),
        len(circuit_held),
        sum(1 for n in holders.values() if n > 1),
    )


async def _claimed_composed_count() -> int:
    """Layers the CLAIMS TABLE records as composed (F19 R3-17).

    This is the authority that drives rung-header suppression, so reporting it
    beside the runtime count is what makes a drift between them visible.

    Costs one indexed read on the JSON metrics surface only — the Prometheus
    surface is scraped far more often and stays DB-free. Degrades to 0 rather
    than failing the endpoint: a metrics read must never be the reason /metrics
    is down.
    """
    try:
        from miserver.db.base import async_session_factory
        from miserver.services.circuit_claim_registry import CircuitClaimRegistry

        async with async_session_factory() as session:
            claims = await CircuitClaimRegistry(session).live_claims()
        return len({c.layer for c in claims if c.composed})
    except Exception:
        return 0


def note_claims_degraded(reason: str) -> None:
    """Record that layer claims are in an unknown state."""
    CIRCUIT_CLAIMS_DEGRADED["degraded"] = True
    CIRCUIT_CLAIMS_DEGRADED["reason"] = reason


def note_claims_healthy() -> None:
    """Clear the degraded flag once claims are known-good again.

    F19 R3-01: `note_claims_degraded` had no counterpart, so the flag was a
    LATCH, not a status. Once set it reported DEGRADED for the life of the
    process — including after an operator had already resolved the problem
    with `POST /circuits/claims/release`, which is the documented remedy.

    A health signal that cannot recover trains operators to ignore it, and it
    would keep a Kubernetes readiness probe unhappy over a condition that no
    longer exists. Cleared whenever the claims subsystem is demonstrably
    working again.
    """
    CIRCUIT_CLAIMS_DEGRADED["degraded"] = False
    CIRCUIT_CLAIMS_DEGRADED["reason"] = None


class MetricsCounter:
    """Simple metrics counter for application observability."""

    def __init__(self) -> None:
        self.total_requests: int = 0
        self.active_requests: int = 0
        self.request_errors: int = 0
        self.model_load_count: int = 0
        self.model_unload_count: int = 0
        self.circuit_breaker_trips: int = 0
        #: F19 R2-16. Every one of F19's failure handlers logged and continued,
        #: so a claim leak, a failed rollback, or a bypassed gate was
        #: discoverable ONLY by grepping structured logs for a specific event
        #: name. An operator watching a dashboard saw a fully green system.
        #: These are the states where the DB and the runtime can disagree —
        #: exactly the divergence F19 exists to remove — so they need a number.
        self.circuit_claim_faults: int = 0

    def increment_requests(self) -> None:
        """Increment total and active request counts."""
        self.total_requests += 1
        self.active_requests += 1

    def decrement_active(self) -> None:
        """Decrement active request count."""
        self.active_requests = max(0, self.active_requests - 1)

    def increment_errors(self) -> None:
        """Increment error count."""
        self.request_errors += 1

    def increment_model_loads(self) -> None:
        """Increment model load count."""
        self.model_load_count += 1

    def increment_model_unloads(self) -> None:
        """Increment model unload count."""
        self.model_unload_count += 1

    def increment_circuit_trips(self) -> None:
        """Increment circuit breaker trip count."""
        self.circuit_breaker_trips += 1

    def increment_circuit_claim_faults(self) -> None:
        """A claim/steering divergence was detected and could not be repaired.

        Non-zero means the claims table and what is actually steering may
        disagree: a claim that could not be released, a rollback that could not
        complete, or the claim gate running without a session. Alert on the
        RATE, not the value — one fault during a DB blip is recoverable; a
        rising count means layers are leaking.
        """
        self.circuit_claim_faults += 1


# Global metrics counter instance
metrics_counter = MetricsCounter()


def get_metrics_counter() -> MetricsCounter:
    """Get the global metrics counter."""
    return metrics_counter


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Application metrics",
    description="Get application metrics for monitoring and observability.",
)
async def get_metrics(
    model_loader=Depends(get_model_loader),
) -> MetricsResponse:
    """
    Get application metrics.

    Returns metrics for monitoring dashboards and alerting systems.
    Includes request counts, model status, and circuit breaker state.
    """
    start_time = get_start_time()
    uptime = (datetime.now(timezone.utc) - start_time).total_seconds()

    # Get model status
    model_loaded = False
    model_name = None
    try:
        model_loaded = model_loader.is_loaded
        if model_loaded:
            model_name = model_loader.model_name
    except Exception:
        pass

    # Get circuit breaker status
    hf_status = get_circuit_breaker_status(huggingface_circuit)
    circuit_open = hf_status.is_open

    sae_state = AttachedSAEState()
    sae_attached = sae_state.is_attached
    # Multi-SAE aware (Feature 12): aggregate steering/monitoring/active-feature
    # counts across ALL attached SAEs so a cross-layer circuit is not
    # under-reported to only its first entry.
    _entries = sae_state.entries()
    steering_enabled = any(e.sae.is_steering_enabled for e in _entries if e.sae)
    monitoring_enabled = any(e.sae.is_monitoring_enabled for e in _entries if e.sae)
    active_features = sum(
        len(e.sae.get_steering_values())
        for e in _entries
        if e.sae and e.sae.is_steering_enabled
    )

    # F19 R1-11: circuit-serving metrics. Composition — the state in which the
    # runtime deliberately STOPS making evidence claims — was invisible to
    # every dashboard and unalertable, and the only "circuit" metric on this
    # surface is the unrelated HuggingFace HTTP breaker, which is an active
    # trap for an operator alerting on the word.
    #
    # Read from the in-memory owner map rather than the claims table: /metrics
    # is scraped continuously and must not add a DB round-trip per scrape, and
    # the owner map is the authority on what is ACTUALLY steering right now.
    # R2-20: ONE definition, shared with the Prometheus surface.
    _serving, _served, _composed = circuit_serving_snapshot()

    return MetricsResponse(
        circuits_serving=_serving,
        circuit_layers_served=_served,
        circuit_layers_composed=_composed,
        circuit_claim_faults=metrics_counter.circuit_claim_faults,
        circuit_layers_composed_claimed=await _claimed_composed_count(),
        total_requests=metrics_counter.total_requests,
        active_requests=metrics_counter.active_requests,
        request_errors=metrics_counter.request_errors,
        model_loaded=model_loaded,
        model_name=model_name,
        model_load_count=metrics_counter.model_load_count,
        model_unload_count=metrics_counter.model_unload_count,
        sae_attached=sae_attached,
        sae_id=sae_state.attached_sae_id,
        steering_enabled=steering_enabled,
        active_features=active_features,
        monitoring_enabled=monitoring_enabled,
        monitored_features=0,
        circuit_breaker_open=circuit_open,
        circuit_breaker_trips=metrics_counter.circuit_breaker_trips,
        uptime_seconds=uptime,
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/metrics/prometheus",
    summary="Prometheus metrics",
    description="Get metrics in Prometheus text format.",
    # 044 FR-044.9: the route answers text, not JSON; the declaration says so.
    response_class=PlainTextResponse,
    responses={200: {"description": "Prometheus text exposition format"}},
)
async def get_prometheus_metrics(
    model_loader=Depends(get_model_loader),
) -> str:
    """
    Get metrics in Prometheus text exposition format.

    Returns metrics in the format expected by Prometheus scrapers.
    """
    from fastapi.responses import PlainTextResponse

    start_time = get_start_time()
    uptime = (datetime.now(timezone.utc) - start_time).total_seconds()

    # Get model status
    model_loaded = 1 if model_loader.is_loaded else 0

    # Get circuit breaker status
    hf_status = get_circuit_breaker_status(huggingface_circuit)
    circuit_open = 1 if hf_status.is_open else 0

    # R2-20: the SAME definition the JSON surface uses.
    (
        circuits_serving,
        circuit_layers_served,
        circuit_layers_composed,
    ) = circuit_serving_snapshot()

    # Build Prometheus format
    lines = [
        "# HELP millm_requests_total Total number of requests processed",
        "# TYPE millm_requests_total counter",
        f"millm_requests_total {metrics_counter.total_requests}",
        "",
        "# HELP millm_requests_active Currently active requests",
        "# TYPE millm_requests_active gauge",
        f"millm_requests_active {metrics_counter.active_requests}",
        "",
        # F19: composition is the alertable condition — on a composed layer
        # the rung header is suppressed because no single circuit's evidence
        # describes the response. NOTE for anyone alerting on "circuit":
        # `millm_circuit_breaker_*` below is the HuggingFace HTTP breaker and
        # is UNRELATED to circuit serving.
        "# HELP millm_circuits_serving Circuits currently steering",
        "# TYPE millm_circuits_serving gauge",
        f"millm_circuits_serving {circuits_serving}",
        "",
        "# HELP millm_circuit_layers_served Distinct layers steered by circuits",
        "# TYPE millm_circuit_layers_served gauge",
        f"millm_circuit_layers_served {circuit_layers_served}",
        "",
        "# HELP millm_circuit_layers_composed Layers carrying more than one circuit (rung header suppressed)",
        "# TYPE millm_circuit_layers_composed gauge",
        f"millm_circuit_layers_composed {circuit_layers_composed}",
        "",
        "# HELP millm_circuit_claim_faults_total Claim/steering divergences that could not be repaired",
        "# TYPE millm_circuit_claim_faults_total counter",
        f"millm_circuit_claim_faults_total {metrics_counter.circuit_claim_faults}",
        "",
        "# HELP millm_request_errors_total Total number of request errors",
        "# TYPE millm_request_errors_total counter",
        f"millm_request_errors_total {metrics_counter.request_errors}",
        "",
        "# HELP millm_model_loaded Whether a model is currently loaded",
        "# TYPE millm_model_loaded gauge",
        f"millm_model_loaded {model_loaded}",
        "",
        "# HELP millm_model_loads_total Total number of model loads",
        "# TYPE millm_model_loads_total counter",
        f"millm_model_loads_total {metrics_counter.model_load_count}",
        "",
        "# HELP millm_model_unloads_total Total number of model unloads",
        "# TYPE millm_model_unloads_total counter",
        f"millm_model_unloads_total {metrics_counter.model_unload_count}",
        "",
        "# HELP millm_circuit_breaker_open Whether circuit breaker is open",
        "# TYPE millm_circuit_breaker_open gauge",
        f'millm_circuit_breaker_open{{name="huggingface"}} {circuit_open}',
        "",
        "# HELP millm_circuit_breaker_trips_total Total circuit breaker trips",
        "# TYPE millm_circuit_breaker_trips_total counter",
        f"millm_circuit_breaker_trips_total {metrics_counter.circuit_breaker_trips}",
        "",
        "# HELP millm_uptime_seconds Server uptime in seconds",
        "# TYPE millm_uptime_seconds gauge",
        f"millm_uptime_seconds {uptime:.2f}",
        "",
    ]
    # 038 FR-38.18: the probe coverage counters, appended AFTER every existing line (a golden test
    # pins those byte for byte). Present with OpenTelemetry export off.
    try:
        from miserver.telemetry import counters as probe_counters

        lines.extend(probe_counters.STORE.render_prometheus())
    except Exception as exc:  # noqa: BLE001 - the existing lines still answer
        logger.warning("prometheus_probe_counters_failed", error_type=type(exc).__name__)

    return PlainTextResponse(content="\n".join(lines), media_type="text/plain")


@router.get("/version", summary="Get application version", response_model=None,
            responses={200: {"model": VersionInfo, "description": "The application version"}})
def get_version():
    """Return application version from VERSION file, falling back to package __version__."""
    from pathlib import Path
    for candidate in [
        Path(__file__).parents[5] / "VERSION",
        Path(__file__).parents[4] / "VERSION",
        Path(__file__).parents[3] / "VERSION",
    ]:
        if candidate.exists():
            version = candidate.read_text().strip()
            break
    else:
        version = __version__
    return {"version": version, "app": "miServer"}


@router.get(
    "/inference",
    summary="Inference backend status",
    description=(
        "Returns the active inference backend (serial queue or CBM), its "
        "capabilities, and known limitations.  Useful for diagnosing latency "
        "jitter when requests fall back from CBM to the serial path, and for "
        "understanding which features are available under each backend.  "
        "The X-miLLM-Backend response header on /v1/* endpoints reports the "
        "same information per request."
    ),
    tags=["system"],
    response_model=dict[str, Any],
    responses={200: {"model": InferenceBackendInfo,
                     "description": "The active backend, its capabilities and limitations"}},
)
def get_inference_status(
    inference=Depends(get_inference_service),
) -> dict[str, Any]:
    """
    Describe the active inference backend and its per-request capabilities.

    Serial backend capabilities:
      - Per-request temperature / top_p
      - No KV cache survives a request: each `generate` builds its own, so no
        prefix is reused across requests (Feature 31 relies on this: a weight
        change must never be served from a cache built on the old weights)
      - Per-request steering profile override (request.profile)
      - Speculative decoding (if SPECULATIVE_MODEL is configured)

    CBM (ContinuousBatchingManager) backend capabilities:
      - Higher throughput via request batching
      - Fixed temperature / top_p (set at manager creation, not per request)
      - No prefix cache, no profile override, no speculative decoding
      - Requests with non-matching sampling params fall back to serial silently
        (logged at INFO as cbm_routing_fallback_to_serial)
    """
    return inference.get_backend_info()
