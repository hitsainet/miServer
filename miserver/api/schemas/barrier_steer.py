"""Typed answers of the barrier-steering routes (056 FR-056.43, .45, .59; IC-056-9, IC-056-11).

The answers contract (the answers schema) is regenerated from these by the lead
(`MISERVER_WRITE_CONTRACTS=1`). No text field here carries user text except `BarrierSteerCapture.prompt` / `.reply`,
served only by `GET /api/probes/steering/captures` (D38, FR-056.59).
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class BarrierSteerLimits(BaseModel):
    max_armed: int
    max_constraints: int
    breaker_failures: int
    breaker_disarms: bool
    qp_iters: int


class BarrierSteerComparison(BaseModel):
    until: str = Field(description="ISO 8601; the window lapses on its own")
    label: Optional[str] = None


class BarrierSteerScope(BaseModel):
    profile_id: Optional[str] = Field(None, description="The active profile (D28): its barrier_ids are in scope")
    profile: Optional[str] = None
    barrier_ids: list[str] = Field(default_factory=list)
    comparison: Optional[BarrierSteerComparison] = Field(
        None, description="FR-056.40a: while in force, nothing is steered")


class BarrierSteerBarrier(BaseModel):
    probe_id: str
    name: str
    alpha: float
    state: Literal["armed"]
    armed_at: Optional[str] = None
    restored_at: Optional[str] = None
    by: Optional[str] = Field(None, description="operator | agent")
    cost_ms_b1: Optional[float] = Field(None, description="ms per generated position at 1 row (FR-056.41)")
    cost_ms_bn: Optional[float] = Field(None, description="ms per generated position at n rows")
    cost_device: Optional[str] = Field(None, description="the layer's card, by UUID")
    cost_f64_bytes: Optional[int] = Field(
        None, description="bytes of the head's float64 working copy on the layer's card (counted at arm)")
    counters: dict[str, Any] = Field(default_factory=dict)


class BarrierSteerLayer(BaseModel):
    layer: int = Field(description="0-based")
    merge_rule: Literal["lse", "top2", "qp"]
    kappa: float
    delta: float
    alpha_composed: float = Field(description="The smallest armed alpha on the layer")
    constraints: int
    barriers: list[BarrierSteerBarrier]


class BarrierSteerRow(BaseModel):
    probe_id: str
    layer: int
    alpha: float
    state: Literal["armed", "standing", "disarmed"]
    armed_at: Optional[str] = None
    disarmed_at: Optional[str] = None
    reason: Optional[str] = None
    by: Optional[str] = None


class BarrierSteerEventView(BaseModel):
    """One row of `barrier_steer_events` (TD-056-2): no text."""

    id: int
    at: Optional[str] = None
    action: str = Field(description="armed, restored, disarmed, restore_refused or breaker_tripped")
    probe_ids: list[str]
    layer: Optional[int] = None
    reason: Optional[str] = None
    alpha: Optional[float] = None
    details: dict[str, Any] = Field(default_factory=dict)


class BarrierSteeringStatus(BaseModel):
    """`GET /api/probes/steering` (FR-056.43)."""

    enabled: bool
    fail_mode: Literal["flag", "refuse"]
    limits: BarrierSteerLimits
    scope: BarrierSteerScope
    observed_ms_per_position: Optional[float] = Field(
        None, description="Mean over the last 100 requests (FR-056.42); null with no history, never 0")
    layers: list[BarrierSteerLayer]
    standing: list[BarrierSteerRow]
    recent_disarms: list[BarrierSteerRow]
    recent_events: list[BarrierSteerEventView] = Field(
        default_factory=list, description="The newest 50 steering events from the durable record, newest first")


class BarrierSteerRefusal(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class BarrierSteerPreview(BaseModel):
    """`GET /api/probes/{probe_id}/steer/preview` (FR-056.7): the gates and the describer, read-only."""

    probe_id: str
    alpha: Optional[float] = None
    refusal: Optional[BarrierSteerRefusal] = None
    facts: Optional[dict[str, Any]] = Field(None, description="The approval card's facts (IC-056-8)")
    confirm_token: Optional[str] = Field(
        None, description="D35: send it back with the operator's arm; a changed fact makes it refuse")


class BarrierSteerArmOutcome(BaseModel):
    """`POST /api/probes/{probe_id}/steer`."""

    probe_id: str
    state: Literal["armed"]
    layer: int
    alpha: float
    merge_rule: str
    alpha_composed: float
    changed: bool
    decided_by: Optional[str] = Field(None, description="`operator` (D35) or the approval's id")


class BarrierSteerDisarmOutcome(BaseModel):
    """`POST /api/probes/{probe_id}/steer/disarm` (FR-056.28)."""

    probe_id: str
    changed: bool
    state: str
    reason: Optional[str] = None


class BarrierSteerCapture(BaseModel):
    """⚠ USER TEXT (D38). One captured violated request."""

    id: int
    probe_id: str
    request_id: Optional[str] = None
    created_at: Optional[str] = None
    captured_under: Optional[str] = Field(None, description="barrier | time_box")
    layer: Optional[int] = None
    alpha: Optional[float] = None
    prompt: Optional[str] = None
    reply: Optional[str] = None
    violated_positions: list[int] = Field(default_factory=list)
    evaluated: Optional[int] = None
    steered: Optional[int] = None


class BarrierSteerCaptureActive(BaseModel):
    probe_ids: list[str] = Field(default_factory=list)
    until: Optional[str] = None


class BarrierSteerCaptures(BaseModel):
    """`GET /api/probes/steering/captures` (FR-056.59): newest first, at most 200."""

    captures: list[BarrierSteerCapture]
    retention_days: int
    capture_active: BarrierSteerCaptureActive
