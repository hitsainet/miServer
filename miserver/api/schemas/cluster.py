"""
Cluster-definition interchange contract + cluster API DTOs (Feature 8).

The interchange models mirror the FROZEN `mistudio.cluster-definition/v1`
contract (vendored JSON Schema: docs/schemas/cluster-definition-v1.json).
Field definitions must stay byte-compatible with the miWorkbench originals —
the sync test regenerates the JSON Schema from these models and compares it
to the vendored file. Never "fix" the vendored file; fix the mirror.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import ConfigDict, BaseModel, Field, field_validator

SCHEMA_VERSION = "1"
DEFINITION_KIND = "mistudio.cluster-definition"
BUNDLE_KIND = "mistudio.cluster-bundle"

MAX_MEMBERS = 20
MAX_BUNDLE = 50
MAX_NAME = 120
MAX_NARRATIVE = 10_000
MAX_IMPORT_BYTES = 1_048_576  # 1 MB — definitions are a few KB; near this is hostile


# ── Interchange contract (frozen v1 — mirrors miWorkbench exactly) ─────────────

class MemberExample(BaseModel):
    """One representative activating snippet (span = the prime token)."""

    model_config = ConfigDict(extra="allow")

    text: str | None = Field(None, max_length=500)
    span: str | None = Field(None, max_length=100)


class MemberMeta(BaseModel):
    """Optional display/interpretability metadata for a member — additive
    contract revision 2026-07-17 (standardized so importing apps can render
    feature tiles without a miWorkbench round-trip).

    EVERY field is optional and unknown keys are preserved (extra="allow"):
    consumers render what they understand and pass the rest through. Nothing
    here may be load-bearing for steering math — it is display/reference
    data only."""

    model_config = ConfigDict(extra="allow")

    description: str | None = Field(None, max_length=1000)
    category: str | None = Field(None, max_length=50)
    label_source: str | None = Field(None, max_length=50)
    interpretability: float | None = Field(None, ge=0.0, le=1.0)
    mean_activation: float | None = None
    top_tokens: list[str] | None = Field(None, max_length=10)
    signature: str | None = Field(None, max_length=200)
    example: MemberExample | None = None
    neuronpedia: str | None = Field(None, max_length=500)

    @field_validator("neuronpedia")
    @classmethod
    def http_only(cls, v: str | None) -> str | None:
        """Portable references only — never filesystem paths."""
        if v and not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("neuronpedia must be an http(s) URL")
        return v


class ProfileMember(BaseModel):
    """A cluster member snapshot with its tuned strength."""

    feature_idx: int = Field(..., ge=0)
    label: str | None = None
    similarity: float | None = Field(None, ge=0.0, le=1.0)
    activation_frequency: float | None = None
    max_activation: float | None = None
    strength: float = Field(..., ge=-300.0, le=300.0)
    sign: Literal[1, -1] = 1
    pinned: bool = False
    meta: MemberMeta | None = None


class ProfileBudget(BaseModel):
    """Allocation snapshot from Feature 013 (self-describing: formula + constants travel)."""

    B: float | None = None
    B_dir: float | None = None
    G: float | None = None
    f_eff: float | None = None
    formula_id: str | None = None
    constants: dict[str, float] | None = None
    intensity: float = Field(1.0, ge=0.0, le=2.0)
    intensity_range: list[float] = Field(default_factory=lambda: [0.0, 2.0])


class DefinitionModelRef(BaseModel):
    hf_id: str | None = None
    mistudio_model_id: str | None = None
    # The precision the members' activations were measured at (miWorkbench 2026-10-03). Declared so
    # a re-export keeps it — an undeclared field is dropped by this mirror on the round trip.
    load_dtype: Literal["float16", "bfloat16", "float32"] | None = None


class DefinitionSAERef(BaseModel):
    """One SAE the definition references.

    `mistudio_sae_id` is the wire name, and `sae_id` is accepted as an input
    alias because that is what every other tool in this codebase calls the same
    value (`start_circuit_capture` takes `[{layer, sae_id}]`). Pydantic's
    default `extra="ignore"` used to turn a caller's `sae_id` into a SILENTLY
    NULL `mistudio_sae_id`: the definition validated, persisted and exported
    clean, then failed much later at miServer as an unbound SAE, with nothing
    pointing back here.

    An entry that names no SAE id at all is rejected by `CircuitService`, not
    by this model — see the implementation comment below for why the check
    cannot live in the schema without publishing a contract that lies.
    """

    mistudio_sae_id: str | None = None
    layer: int | None = None
    hook_type: str | None = None
    n_features: int | None = None
    d_model: int | None = None
    source_hint: str | None = Field(
        None, description="e.g. 'hf:repo/path' — NEVER an absolute local path"
    )
    #: ENH-011 X-2 (#12, 2026-11-28): additive and optional, as miWorkbench publishes it (`ef678700b`). Without it
    #: here the field is dropped wherever miServer re-dumps a PARSED definition: the per-layer slice a circuit
    #: serves through (`CircuitService.to_layer_slice`) is built from this model. Compared at bind, as a warning
    #: (E11-6): `CircuitService.assess_compatibility`, `ClusterService._assess_compatibility`; refused on a LATE bind
    #: (2026-11-28): `ProfileService._validate_activation`, `circuit_service.late_bind_weight_mismatches`; and on a
    #: serve through an SAE other than the one the bind compared (LATE-BIND-SWAP, train S-3).
    weights_sha256: str | None = Field(
        None,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "sha256 (lowercase hex) of the SAE weights file the definition was built on, as the probe "
            "definition's `sae.weights_sha256`. Absent = not recorded (an older export, or an SAE with no "
            "local copy to hash). A consumer binding an SAE whose weights hash differs is binding a "
            "different SAE of the same shape."
        ),
    )

    @field_validator("source_hint")
    @classmethod
    def no_local_paths(cls, v: str | None) -> str | None:
        """Reject absolute/relative filesystem paths — the format must stay portable."""
        if v and (v.startswith("/") or v.startswith("~") or v.startswith("..") or ":\\" in v):
            raise ValueError("source_hint must not be a filesystem path")
        return v


class DefinitionProvenance(BaseModel):
    created_at: datetime | None = None
    exported_at: datetime | None = None
    mistudio_version: str | None = None
    source_note: str | None = Field(None, max_length=500)


class ClusterDefinitionV1(BaseModel):
    """One portable cluster definition (the mobile artifact — IDL-30)."""

    kind: Literal["mistudio.cluster-definition"] = DEFINITION_KIND
    schema_version: Literal["1"] = SCHEMA_VERSION
    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    narrative: str | None = Field(None, max_length=MAX_NARRATIVE)
    display_token: str | None = None
    model: DefinitionModelRef = Field(default_factory=DefinitionModelRef)
    sae: DefinitionSAERef = Field(default_factory=DefinitionSAERef)
    members: list[ProfileMember] = Field(..., min_length=1, max_length=MAX_MEMBERS)
    budget: ProfileBudget | None = None
    provenance: DefinitionProvenance = Field(default_factory=DefinitionProvenance)


class ClusterBundleV1(BaseModel):
    """A multi-cluster export: an array of definitions in one file."""

    kind: Literal["mistudio.cluster-bundle"] = BUNDLE_KIND
    schema_version: Literal["1"] = SCHEMA_VERSION
    definitions: list[ClusterDefinitionV1] = Field(..., min_length=1, max_length=MAX_BUNDLE)


# ── Cluster API DTOs (miServer-local; not part of the frozen contract) ─────────

class ClusterImportItem(BaseModel):
    """Per-definition import outcome (bundle imports aggregate these)."""

    name: str
    status: Literal["imported", "imported_unbound", "blocked", "error"]
    profile_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    #: ENH-018 049 (FR-049.11), information only: the largest intensity at which every member stays within the
    #: steering range (±300). None when nothing steers.
    max_servable_intensity: float | None = None


class ClusterImportResult(BaseModel):
    results: list[ClusterImportItem]
    imported: int
    blocked: int
    errors: int


class ClusterSummary(BaseModel):
    """One cluster-typed profile row for the Clusters page.

    Built manually by ClusterService._summarize (member_count/bound/warnings
    are derived, not ORM attributes) — deliberately NOT from_attributes.
    """

    id: str
    name: str
    description: str | None = None
    model_id: str | None = None
    sae_id: str | None = None
    layer: int | None = None
    is_active: bool
    intensity: float
    sensing_enabled: bool
    member_count: int = 0
    # (feature_idx, label|None, strength) triples for member tiles/chips —
    # labels arrive via the contract-rev meta enrichment (2026-07-17)
    members: list[tuple[int, str | None, float]] = Field(default_factory=list)
    display_token: str | None = None
    bound: bool = False
    warnings: list[str] = Field(default_factory=list)
    hub_ref: dict[str, Any] | None = None
    intensity_range: list[float] | None = None
    budget_b: float | None = None
    formula_id: str | None = None
    #: ENH-018 049 (FR-049.11), information only: the largest intensity at which every stored member strength stays
    #: within the steering range (±300); a serve above it is refused. None when nothing steers.
    max_servable_intensity: float | None = None
    created_at: datetime
    updated_at: datetime


class ClusterListResponse(BaseModel):
    clusters: list[ClusterSummary]
    active_cluster_id: str | None = None


class SetIntensityRequest(BaseModel):
    intensity: float = Field(..., ge=0.0, le=2.0)
    reapply: bool = Field(True, description="Re-apply steering now if this cluster is active")


class HubRepoInfo(BaseModel):
    repo_id: str
    likes: int = 0
    downloads: int = 0
    last_modified: datetime | None = None
    tags: list[str] = Field(default_factory=list)


class HubDefinitionRef(BaseModel):
    file: str
    name: str | None = None
    member_count: int | None = None
    base_model: str | None = None


class HubImportRequest(BaseModel):
    repo_id: str = Field(..., min_length=3, max_length=200)
    filename: str = Field(..., min_length=1, max_length=300)
    revision: str | None = None
    activate: bool = False
    # 009 R2: agents' dedupe guard — parity with the inline import route
    on_conflict: Literal["rename", "fail"] = "rename"
