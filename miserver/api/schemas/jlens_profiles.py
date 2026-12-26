"""Route bodies and answers of the J-Lens intervention profiles (ENH-016 048, FTDD §5, FR-048.20).

Declared on each route of 046's router so the answers contract (044) carries them. A served intervention is steering,
not evidence (FR-048.19): no field or description here makes a claim about it beyond what ran (the copy audit
holds the word list); miWorkbench's experiment record is carried read-only as `evidence`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from miserver.services import jlens_gate


class JLensProfileActivateRequest(BaseModel):
    """`POST /api/jlens/profiles/{profile_id}/activate` (FR-048.20): both fields optional."""

    model_config = ConfigDict(extra="forbid")

    acknowledge_layer_budget: bool = Field(
        False, description="Activate although the profile's layer count exceeds the budget (the lens's workspace band, "
                           "or `max(1, n_layers // 4)` when it carries no band report); "
                           "echoed in the answer, logged and stored on the row")
    reason: Optional[str] = Field(None, max_length=500, description="Why, kept with the activation")


class JLensProfileScopeRequest(BaseModel):
    """`POST /api/jlens/profiles/{profile_id}/scope` (2026-12-19)."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["block_output", "write"] = Field(
        description="`block_output` (the block's output) or `write` (the block's two write matrices; "
                    "`projective_ablation` and `coordinate_swap` only)")


class JLensProfileRenameRequest(BaseModel):
    """`PATCH /api/jlens/profiles/{profile_id}` (2026-12-19, demo gap G1): rename a stored profile."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] = Field(
        description="The new display name, trimmed, 1 to 128 characters. Names need not be unique. The profile's "
                    "document, its digest and whether it is active are unchanged")


class JLensProfileSummary(BaseModel):
    """One stored profile, as the list shows it."""

    id: str = Field(description="`jp_` and 12 hex characters")
    name: str = Field(description="The document's own `profile_id` (miWorkbench's name)")
    lens_id: str
    lens_sha256: str = Field(description="The SHA-256 of the lens file miServer received (the shipped digest)")
    primitive: str = Field(description="`additive`, `projective_ablation`, `clamp` or `coordinate_swap`")
    direction_basis: str
    clamp_basis: Optional[str] = None
    positions: str = Field(description="`all`, `prompt` or `generated`")
    scope: str = Field("block_output", description="Where the profile acts: `block_output` (the block's output, the "
                                                   "default) or `write` (the output of the block's two write "
                                                   "matrices, attention and MLP, before the residual add; a weight "
                                                   "edit of those matrices serves the same output)")
    strength: Optional[float] = None
    layers: list[int] = Field(description="0-based block indices the profile writes on")
    layers_stated: bool = True
    direction_check: str = Field(description="`pass` or `not_checked` (no resident model or unmounted lens at import)")
    lens_gate: Optional[str] = Field(None, description="miWorkbench's gate of the profile's lens, read now")
    active: bool
    activated_at: Optional[datetime] = None
    activated_by: Optional[str] = None
    ungated_override: bool = Field(False, description="Active through a standing override of an ungated lens")
    deactivated_reason: Optional[str] = None
    requests_served: int = Field(0, description="Requests this profile changed, over its whole life (stored)")
    last_served_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    counters: Optional["JLensProfileCounters"] = Field(
        None, description="What the profile did since it was installed live (its activation, or the restore at "
                          "startup), counted in this process; null when it is not active (2026-12-19, G-G)")


class JLensProfileCounters(BaseModel):
    """An active profile's intervention counters since activation (2026-12-19, demo gap G-G). In memory: a restart
    or a deactivation starts them again."""

    requests_steered: int = Field(description="Requests whose output this profile's hooks changed")
    positions_changed: int = Field(description="Token positions changed, summed over those requests (each one's "
                                               "intervention result's `n_scored_tokens`)")


class JLensProfileDetail(JLensProfileSummary):
    """`GET /api/jlens/profiles/{profile_id}` and the import's answer: the summary plus the stored facts."""

    tokens: list[dict[str, Any]] = Field(default_factory=list, description="Each direction's token, ids, role, basis "
                                                                           "and layers")
    document_sha256: str = Field(description="SHA-256 of the stored canonical document")
    evidence: Optional[dict[str, Any]] = Field(None, description="miWorkbench's experiment record, shown read-only")
    acknowledgement: Optional[dict[str, Any]] = None
    direction_checked_at: Optional[datetime] = None
    approval_id: Optional[str] = None
    override_approval_id: Optional[str] = None
    budget_acknowledged: bool = False
    mount_fact: Optional[dict[str, Any]] = None
    identity_check: Optional[str] = Field(None, description="The lens mount's identity check recorded at activation")
    claims: list[int] = Field(default_factory=list, description="The layers held while active")
    budget: Optional["JLensProfileBudget"] = Field(None, description="Set on the activation answer; null here")
    deactivated_at: Optional[datetime] = None


class JLensProfileBudget(BaseModel):
    requested: int
    budget: Optional[int] = Field(description="The fitted layers in the lens's workspace band when the lens carries a band "
                                              "report (`source: workspace_band`), else `max(1, n_layers // 4)` "
                                              "(`source: quarter`); null when no model is resident to count")
    acknowledged: bool
    source: Optional[str] = Field(
        None, description="Where the budget came from: `workspace_band` (the lens's band report) or `quarter` (the "
                          "`max(1, n_layers // 4)` rule, when the lens carries no band)")


class JLensProfileActivation(BaseModel):
    """`POST /api/jlens/profiles/{profile_id}/activate` (FTDD §5)."""

    profile_id: str
    active: bool
    layers: list[int]
    primitive: str
    scope: str = Field("block_output", description="`block_output` or `write` (see `JLensProfileSummary.scope`)")
    lens_gate: Optional[str] = None
    ungated_override: bool = False
    override_approval_id: Optional[str] = None
    identity_check: Optional[str] = None
    budget: JLensProfileBudget
    claims: list[int] = Field(description="The layers this profile now holds in the claim registry")
    direction_check: str
    applied_epoch: Optional[int] = Field(None, description="The steering epoch the activation bumped to")


class JLensProfileDeactivation(BaseModel):
    """`POST /api/jlens/profiles/{profile_id}/deactivate` (FR-048.7)."""

    profile_id: str
    active: bool = False
    released_layers: list[int] = Field(description="The layers whose claims this profile released")
    deactivated_reason: str = Field(description="`operator` or `agent`")
    handles_pending_removal: bool = Field(
        False, description="The hooks are inert; their handles are removed at the next admission (no slot now)")
    applied_epoch: Optional[int] = None


class JLensProfileDeleted(BaseModel):
    """`DELETE /api/jlens/profiles/{profile_id}`."""

    deleted: str
    deactivated: bool = Field(description="The profile was active and was deactivated first")


def _gate(lens_row: Any) -> Optional[str]:
    return jlens_gate.state(lens_row) if lens_row is not None else None


def _fields(row: Any, lens_row: Any) -> dict[str, Any]:
    return dict(
        id=row.id, name=row.name, lens_id=row.lens_id, lens_sha256=row.lens_sha256, primitive=row.primitive,
        direction_basis=row.direction_basis, clamp_basis=row.clamp_basis, positions=row.positions,
        scope=getattr(row, "scope", None) or "block_output",
        strength=row.strength, layers=list(row.layers or []), direction_check=row.direction_check,
        lens_gate=_gate(lens_row), active=bool(row.is_active), activated_at=row.activated_at,
        activated_by=row.activated_by, ungated_override=bool(row.is_active and row.override_approval_id),
        layers_stated=bool(row.layers_stated), deactivated_reason=row.deactivated_reason,
        requests_served=int(row.requests_served or 0), last_served_at=row.last_served_at,
        created_at=row.created_at, counters=_counters(row),
    )


def _counters(row: Any) -> Optional[JLensProfileCounters]:
    if not row.is_active:
        return None
    from miserver.services.jlens_runtime import JLensRuntime

    live = JLensRuntime().counters(row.id)
    return JLensProfileCounters(**live) if live is not None else None


def summary_answer(row: Any, lens_row: Any) -> JLensProfileSummary:
    return JLensProfileSummary(**_fields(row, lens_row))


def detail_answer(row: Any, lens_row: Any) -> JLensProfileDetail:
    return JLensProfileDetail(
        **_fields(row, lens_row), tokens=list(row.tokens or []),
        document_sha256=row.document_sha256, evidence=row.evidence, acknowledgement=row.acknowledgement,
        direction_checked_at=row.direction_checked_at, approval_id=row.approval_id,
        override_approval_id=row.override_approval_id, budget_acknowledged=bool(row.budget_acknowledged),
        mount_fact=row.mount_fact, deactivated_at=row.deactivated_at,
        identity_check=((row.mount_fact or {}).get("identity_check") or {}).get("result") if row.is_active else None,
        claims=list(row.layers or []) if row.is_active else [],
    )


JLensProfileSummary.model_rebuild()
JLensProfileDetail.model_rebuild()
