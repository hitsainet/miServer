"""Environment settings (Feature 35; ENH-003 §3.2, decision D3): what configures miServer, and the
settings the operator may change while it runs (`runtime_settings.RUNTIME_KEYS`).

    GET    /api/environment                 every setting: in-force value, environment value, source,
                                            group, when a change takes effect, last change
    PUT    /api/environment                 save several at once  {values: {key: value}, reset: [key],
                                            reason?} — validated as a whole, one commit (D75)
    PUT    /api/environment/{key}           save an override  {value, reason?}
    DELETE /api/environment/{key}?reason=   use the environment's value again
    GET    /api/environment/history?limit=  the change history, newest first (default 50)

Only `runtime_settings.RUNTIME_KEYS` are writable: any other setting answers 422
`SETTING_NOT_RUNTIME`, an unknown name 404 `SETTING_NOT_FOUND`, a refused value 422
`SETTING_INVALID` with the rule that refused it. SECRETS ARE NEVER RETURNED: a secret's row carries
only whether it is set. No auth gate (the suite's no-login decision).

ENH-006 D76: a write (any of the three) by an AI agent (`X-miLLM-Agent`) that names a TELEMETRY
setting is not run: it waits in miServer's approval queue as `telemetry_write` (202,
`X-miLLM-Approval: pending`) and runs once, as written, when the operator approves it. The
operator's own write applies at once. Other keys keep Feature 35's posture (D5).

ENH-014 PW1 (FPRD FR-23): an agent's write naming an operator-only key (`runtime_settings.AGENT_REFUSED_KEYS`: kept
text and events, transcripts, approval and sandbox limits) is refused 403 `settings_operator_only` on all three
routes, before the gate files anything and before anything is written.
"""

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from miserver.api.approval_gate import (
    Actor,
    AlsoGate,
    actor_of,
    executing_actor,
    gated_responses,
    requires_approval_when_agent,
)
from miserver.api.dependencies import DbSession
from miserver.api.schemas.common import ApiResponse
from miserver.services import approval_facts, runtime_settings

router = APIRouter(prefix="/api/environment", tags=["environment"])


class EnvironmentRow(BaseModel):
    key: str
    label: str
    description: Optional[str] = None
    group: str = Field(description="runtime | model_load | restart | environment")
    effect: str = Field(description="When a change takes effect")
    type: Optional[str] = Field(None, description="int | float | choice (writable keys only)")
    secret: bool
    set: Optional[bool] = Field(None, description="Secrets only: whether a value is configured")
    value: Any = Field(None, description="The value in force (null for a secret)")
    env_value: Any = Field(None, description="The environment's value (null for a secret)")
    source: str = Field(description="env | override")
    runtime_writable: bool
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[list[str]] = None
    updated_at: Optional[str] = None
    updated_by: Optional[str] = None
    reason: Optional[str] = None


class EnvironmentListing(BaseModel):
    settings: list[EnvironmentRow]
    counts: dict[str, int]
    runtime_keys: list[str]


class EnvironmentChange(BaseModel):
    id: int
    key: str
    action: str = Field(description="set | reset")
    previous_value: Any = None
    new_value: Any = None
    actor: str
    approval_id: Optional[str] = None
    reason: Optional[str] = None
    changed_at: Optional[str] = None


class EnvironmentHistory(BaseModel):
    changes: list[EnvironmentChange]


class EnvironmentWrite(BaseModel):
    value: Any = Field(description="The new value, typed as the setting is (number or text)")
    reason: Optional[str] = Field(
        None, max_length=runtime_settings.REASON_MAX_CHARS,
        description="Optional: why, kept in the change history",
    )


class EnvironmentSave(BaseModel):
    """ENH-006 D75: one save of several settings."""

    values: dict[str, Any] = Field(
        default_factory=dict, description="Settings to change: key -> new value")
    reset: list[str] = Field(
        default_factory=list, description="Settings to return to the environment's value")
    reason: Optional[str] = Field(
        None, max_length=runtime_settings.REASON_MAX_CHARS,
        description="Optional: why, kept in the change history",
    )


class EnvironmentSaved(BaseModel):
    settings: list[EnvironmentRow]


@router.get("", response_model=ApiResponse[EnvironmentListing])
async def list_environment() -> ApiResponse[EnvironmentListing]:
    return ApiResponse.ok(EnvironmentListing(**runtime_settings.listing()))


@router.get("/history", response_model=ApiResponse[EnvironmentHistory])
async def environment_history(
    session: DbSession, limit: int = Query(50, ge=1, le=200)
) -> ApiResponse[EnvironmentHistory]:
    changes = await runtime_settings.history(session, limit)
    return ApiResponse.ok(EnvironmentHistory(changes=[EnvironmentChange(**c) for c in changes]))


def request_actor(request: Request) -> Actor:
    """Who sent the request, from its `X-miLLM-Agent` header (rebuilt as the operator when an
    approved request is replayed; `executing_actor()` then names the agent)."""
    return actor_of(request)


RequestActor = Annotated[Actor, Depends(request_actor)]


def _who(sender: Actor) -> tuple[str, Optional[str]]:
    """(actor, approval_id) for the history: an approved agent request records `agent:<name>` and
    its approval (ENH-006 D76); an agent's ungated write (a non-telemetry key) records its name;
    anything else is the operator."""
    running = executing_actor()
    if running is not None:
        return running.agent or "agent", running.approval_id
    if sender.origin == "agent":
        return sender.agent or "agent", None
    return runtime_settings.ACTOR_OPERATOR, None


def _refuse_agent_keys(sender: Actor, keys: list[str]) -> None:
    """FR-23: an agent's write (or an approved agent request's replay) naming an operator-only key is refused."""
    running = executing_actor()
    if sender.origin == "agent" or (running is not None and running.origin == "agent"):
        runtime_settings.refuse_agent_keys(keys)


def _names_telemetry_key(values: dict[str, Any]) -> bool:
    return runtime_settings.is_telemetry_key(values.get("key"))


def _names_guard_key(values: dict[str, Any]) -> bool:
    return runtime_settings.is_guard_key(values.get("key"))


#: 055 D36: a guard setting (PROBE_HEAD_MAX_BYTES) written by an agent waits as `guard_setting_write`.
_GUARD_BODY = (AlsoGate("guard_setting_write", approval_facts.names_guard,
                        "guard:body.values,guard:body.reset", approval_facts.guard_setting_write),)
_GUARD_KEY = (AlsoGate("guard_setting_write", _names_guard_key, "guard:path.key",
                       approval_facts.guard_setting_write),)


@router.put("", response_model=ApiResponse[EnvironmentSaved],
            responses=gated_responses(EnvironmentSaved))
@requires_approval_when_agent("telemetry_write", when=approval_facts.names_telemetry,
                              when_marker="field:body.values,field:body.reset",
                              describe=approval_facts.telemetry_write, also=_GUARD_BODY)
async def save_environment(
    body: EnvironmentSave, session: DbSession, sender: RequestActor
) -> ApiResponse[EnvironmentSaved]:
    """ENH-006 D75: several settings in ONE save, validated as a whole and committed together;
    the export pipeline is rebuilt once however many telemetry keys change. An agent's save that
    names a telemetry key waits for the operator (202, `telemetry_write`)."""
    _refuse_agent_keys(sender, [*body.values, *body.reset])
    actor, approval_id = _who(sender)
    keys = await runtime_settings.save_changes(
        session, body.values, body.reset, reason=body.reason, actor=actor,
        approval_id=approval_id)
    return ApiResponse.ok(EnvironmentSaved(
        settings=[EnvironmentRow(**runtime_settings.row_for(k)) for k in keys]))


@router.put("/{key}", response_model=ApiResponse[EnvironmentRow],
            responses=gated_responses(EnvironmentRow))
@requires_approval_when_agent("telemetry_write", when=_names_telemetry_key,
                              when_marker="field:path.key",
                              describe=approval_facts.telemetry_write, also=_GUARD_KEY)
async def set_environment(
    key: str, body: EnvironmentWrite, session: DbSession, sender: RequestActor
) -> ApiResponse[EnvironmentRow]:
    _refuse_agent_keys(sender, [key])
    actor, approval_id = _who(sender)
    row = await runtime_settings.set_override(session, key, body.value, reason=body.reason,
                                              actor=actor, approval_id=approval_id)
    return ApiResponse.ok(EnvironmentRow(**row))


@router.delete("/{key}", response_model=ApiResponse[EnvironmentRow],
               responses=gated_responses(EnvironmentRow))
@requires_approval_when_agent("telemetry_write", when=_names_telemetry_key,
                              when_marker="field:path.key",
                              describe=approval_facts.telemetry_write, also=_GUARD_KEY)
async def reset_environment(
    key: str,
    session: DbSession,
    sender: RequestActor,
    reason: Optional[str] = Query(None, max_length=runtime_settings.REASON_MAX_CHARS),
) -> ApiResponse[EnvironmentRow]:
    _refuse_agent_keys(sender, [key])
    actor, approval_id = _who(sender)
    row = await runtime_settings.reset_override(session, key, reason=reason, actor=actor,
                                                approval_id=approval_id)
    return ApiResponse.ok(EnvironmentRow(**row))
