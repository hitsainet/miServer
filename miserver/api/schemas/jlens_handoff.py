"""Mirror of miWorkbench's J-Lens handoff document, the parts 046 reads (ENH-016 046 task 1.3; FTDD §6.2).

``miworkbench.jlens-handoff/v1`` (miWorkbench 051 FTDD §4.1, as STAGED on 2026-12-09): the lens block (slug, the
local digest ``lens.lens_sha256``, the artifact, the publication with ``local_lens_sha256`` and
``shipped_lens_sha256``), the weights identity, the gate record, miWorkbench's own override. A handoff's watchlists
and profiles are kept as received on the lens import (``extra="allow"``); 047 mirrors one watchlist ENTRY below
(``WatchlistEntry``: the ``mistudio.jspace-watchlist/v1`` document and its scoring block, 051 FTDD §4.2, the final
spellings of the reconciliation of 2026-12-09, R8-final), which ``POST /api/jlens/watchlists/import`` reads through
``miserver.services.jlens_watch_registry``. 048 mirrors profiles.

miWorkbench published ``docs/schemas/miworkbench-jlens-handoff-v1.json`` (051-A, ``8a2101472``); it is vendored
byte-identically here, and ``tests/unit/test_jlens_vendored_contracts.py`` checks this mirror's fields against it.

Rule R3 (051): ``lens.publication.local_lens_sha256 == lens.lens_sha256``. The two digests of a real publication
DIFFER (the shipped file is re-serialised), so nothing here assumes they agree (R1, M41).
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from miserver.api.schemas.jspace import JLensArtifactDocument, WatchlistDocument

JLENS_HANDOFF_KIND = "miworkbench.jlens-handoff/v1"
_SHA256 = r"^[0-9a-f]{64}$"


class JLensPublication(BaseModel):
    model_config = ConfigDict(extra="allow")

    repo: str = Field(min_length=1)
    #: A commit, so the download is the recorded bytes.
    revision: str = Field(min_length=1)
    path_in_repo: str = Field(min_length=1)
    files: list[str] = Field(default_factory=list)
    local_lens_sha256: str = Field(pattern=_SHA256)
    shipped_lens_sha256: str = Field(pattern=_SHA256)
    published_at: Optional[str] = None


class JLensHandoffLens(BaseModel):
    model_config = ConfigDict(extra="allow")

    slug: str = Field(min_length=1)
    #: miWorkbench's LOCAL digest: the one its gate is bound to (stored as `workbench_lens_sha256`).
    lens_sha256: str = Field(pattern=_SHA256)
    band_report_sha256: Optional[str] = None
    artifact: Optional[JLensArtifactDocument] = None
    publication: JLensPublication


class JLensHandoff(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: Literal["miworkbench.jlens-handoff/v1"]
    handoff_id: Optional[str] = None
    created_at: Optional[str] = None
    producer: Optional[dict[str, Any]] = None
    lens: JLensHandoffLens
    weights_identity: Optional[dict[str, Any]] = None
    identity_check: Optional[Literal["match", "not_checked"]] = None
    #: miWorkbench's gate record (050 GateBlock), stored as received; miServer never writes a decision.
    gate: Optional[dict[str, Any]] = None
    lens_gate: Optional[Literal["go", "go_at_larger_scale", "no_go", "ungated"]] = None
    #: miWorkbench's own override: stored and shown, never used by miServer (M13).
    override: Optional[dict[str, Any]] = None
    watchlists: list[dict[str, Any]] = Field(default_factory=list)
    profiles: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _r3_local_digest_consistent(self) -> "JLensHandoff":
        if self.lens.publication.local_lens_sha256 != self.lens.lens_sha256:
            raise ValueError(
                "R3: lens.publication.local_lens_sha256 must equal lens.lens_sha256 (the local digest the gate binds)"
            )
        return self


def gate_bound_digest(gate: Optional[dict[str, Any]]) -> Optional[str]:
    """The lens digest a gate record is bound to: the gate block's top-level ``lens_sha256`` (miWorkbench 051-A,
    settled 2026-12-09: the handoff's ``gate`` is the 050 gate block as stamped on results; there is no
    ``gate.bound``). A field named ``lens_sha256`` is always miWorkbench's LOCAL digest (validator rule R3:
    ``gate.lens_sha256 == lens.lens_sha256 == lens.publication.local_lens_sha256``); the file miServer mounts is
    ``shipped_lens_sha256``. Any other shape binds to nothing.
    """
    if not isinstance(gate, dict):
        return None
    value = gate.get("lens_sha256")
    return value if isinstance(value, str) else None


def gate_decision(gate: Optional[dict[str, Any]]) -> Optional[str]:
    """The record's decision (`go`, `go_at_larger_scale`, `no_go`) or None."""
    if not isinstance(gate, dict):
        return None
    decision = gate.get("decision")
    return decision if decision in ("go", "go_at_larger_scale", "no_go") else None


# --- 047: one watchlist entry of a handoff (051 FTDD §4.2; FR-047.1, FR-047.2) ----------------------------------
#
# STAGED SHAPE, as 051 FTDD §4.2 writes it on 2026-12-09 (R8-final). miWorkbench has not published the handoff schema
# yet (047 FTASKS 0.3): the field-level test against the vendored `$defs` lands with the vendored file; until then
# `tests/unit/api/test_jlens_watchlist_mirror.py` holds these models to the staged field lists.
#
# Required fields are required here; `jlens_watch_registry.validate_entry` walks the RAW body first so a refusal
# names every missing field by its 051 name (`details.missing`) instead of Pydantic's first error. `window_aggregation`
# and `calibration.window_aggregation` are plain strings here, not literals, so an unadmitted value is refused by the
# registry with `details.unsupported` rather than a generic validation error.

#: The window names a calibration scope or a test vector may name (the probe set, `api/schemas/probe_result.py`).
WATCH_WINDOW_NAMES: tuple[str, ...] = ("all", "prompt", "response", "last_user")


class WatchlistLensRef(BaseModel):
    """The lens a scoring block was computed through: miWorkbench's LOCAL digest and the SHIPPED one miServer's lens
    rows carry (R1)."""

    model_config = ConfigDict(extra="allow")

    slug: str = Field(min_length=1)
    lens_sha256: str = Field(pattern=_SHA256)
    shipped_lens_sha256: str = Field(pattern=_SHA256)


class WatchlistControlSet(BaseModel):
    model_config = ConfigDict(extra="allow")

    tokens: list[str] = Field(default_factory=list)
    #: One list of piece ids per control token; the definition reads the FIRST piece of each.
    token_ids: list[list[int]] = Field(min_length=1)
    source: Optional[dict[str, Any]] = None


class WatchlistScoringConcept(BaseModel):
    model_config = ConfigDict(extra="allow")

    concept_index: int = Field(ge=0)
    #: The token string. Kept in the stored entry only: no result, event, socket message or signal carries it.
    token: Optional[str] = None
    token_ids: list[int] = Field(min_length=1)
    threshold: float = Field(allow_inf_nan=False)


class WatchlistCalibration(BaseModel):
    """054's calibration record as a handoff carries it; 047 reads `scope`, `window_aggregation` and
    `independence_warnings` (D49) and keeps the rest as received."""

    model_config = ConfigDict(extra="allow")

    scope: str = Field(min_length=1)
    window_aggregation: str = "mean"
    independence_warnings: list[str] = Field(default_factory=list)


class WatchlistTestVectorExpected(BaseModel):
    model_config = ConfigDict(extra="allow")

    concept_index: int = Field(ge=0)
    per_position: list[float] = Field(default_factory=list)
    aggregated: float = Field(allow_inf_nan=False)


class WatchlistTestVector(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_index: int = Field(ge=0)
    prompt_token_ids: list[int] = Field(min_length=1)
    window: str = "all"
    expected: list[WatchlistTestVectorExpected] = Field(default_factory=list)


class WatchlistTestVectors(BaseModel):
    """Arm-time parity (FR-047.8): `tolerance` is ABSOLUTE, on the aggregated score (051 TQ10)."""

    model_config = ConfigDict(extra="allow")

    tolerance: float = Field(gt=0, allow_inf_nan=False)
    tolerance_rule: Optional[str] = None
    tolerance_measured_difference: Optional[float] = None
    served_dtype: Optional[str] = None
    vectors: list[WatchlistTestVector] = Field(default_factory=list)


class WatchlistScoring(BaseModel):
    model_config = ConfigDict(extra="allow")

    definition_id: str = Field(min_length=1)
    #: `mean` or `max` (absent reads `mean`); must equal `calibration.window_aggregation` (R8-final).
    window_aggregation: str = "mean"
    lens: WatchlistLensRef
    layers: list[int] = Field(min_length=1)
    control_set: Optional[WatchlistControlSet] = None
    concepts: list[WatchlistScoringConcept] = Field(min_length=1)
    calibration: WatchlistCalibration
    test_vectors: WatchlistTestVectors


class WatchlistEntry(BaseModel):
    """One watchlist of a handoff: the unchanged document and its scoring block (051 FTDD §4.1)."""

    model_config = ConfigDict(extra="allow")

    document: WatchlistDocument
    scoring: WatchlistScoring


# =============================================================================
# ENH-016 048 task 2.1: `miworkbench.jlens-intervention-profile/v1` (miWorkbench JSPACE-002 BR-121; 051's final
# spellings, R8-final). STAGED against miWorkbench's unpushed draft (051 A1, `d95cb26d6`): every model mirrors its
# `$defs` entry field for field with `additionalProperties: false` (`extra="forbid"`). The field-level pin against the
# VENDORED schema waits for miWorkbench's push (048 FTASKS 0.3 ⏸); until then
# `tests/unit/api/test_jlens_profile_mirror.py` compares these fields with the staged defs.
#
# Deliberately NOT validated here, so the service answers its own code (FR-048.1): `primitive` (a str, refused
# `JLENS_PRIMITIVE_UNSUPPORTED` naming `dynamic_topk_ablation`) and `direction_basis` (a str, refused
# `JLENS_DIRECTION_BASIS_UNSUPPORTED`). The vector count and the positions agreement are `jlens_directions
# .shape_check`'s (their own code and `reason`). What IS the mirror's validation refusal (422 validation): the
# tolerance (required, `cosine`, `float32`), the clamp block, the vector encoding, and the BR-122 acknowledgement.
# =============================================================================

JLENS_PROFILE_KIND = "miworkbench.jlens-intervention-profile/v1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JLensProfileVector(_Strict):
    """A float32 vector as bytes: little-endian, row-major, base64; `sha256` over the raw bytes (IC-048-2)."""

    dtype: Literal["float32"]
    byteorder: Literal["little"]
    shape: list[int] = Field(min_length=1, max_length=1)
    data_b64: str
    sha256: str = Field(pattern=_SHA256)


class JLensProfileDirection(_Strict):
    role: Literal["direction", "partner", "target"]
    token: str
    token_ids: list[int] = Field(min_length=1)
    #: A str on purpose: an unknown basis is the service's `JLENS_DIRECTION_BASIS_UNSUPPORTED`, not a 422 validation.
    direction_basis: str
    layers: list[int] = Field(min_length=1)
    positions: Literal["all", "prompt", "generated"] = "all"
    vectors: list[JLensProfileVector] = Field(min_length=1)


class JLensDirectionTolerance(_Strict):
    metric: Literal["cosine"] = "cosine"
    min: float = Field(default=0.9999, gt=0, le=1)
    dtype: Literal["float32"] = "float32"


class JLensClampValue(_Strict):
    token: str
    layer: int
    value: float


class JLensClamp(_Strict):
    clamp_basis: Literal["authored_value"]
    values: list[JLensClampValue] = Field(min_length=1)


class JLensLensRef(_Strict):
    slug: str = Field(min_length=1)
    #: miWorkbench's LOCAL digest (display; must equal the row's `workbench_lens_sha256` when it has one).
    lens_sha256: str = Field(pattern=_SHA256)
    #: The digest of the bytes miServer received: how the profile names its lens (R1).
    shipped_lens_sha256: str = Field(pattern=_SHA256)


class JLensEvidenceControl(_Strict):
    construction: Optional[str] = None
    k: Optional[int] = None
    seed: Optional[int] = None


class JLensEvidence(_Strict):
    record_key: str
    evidence_rung: int = Field(ge=0)
    separated_from_control: Optional[bool]
    measured_positions: Any
    n_trials: Optional[int] = None
    excess_top1_over_control: Optional[float] = None
    excess_top5_over_control: Optional[float] = None
    control: Optional[JLensEvidenceControl] = None


class JLensAcknowledgement(_Strict):
    reason: str = Field(min_length=1)
    at: str
    by: str


class JLensInterventionProfileV1(_Strict):
    kind: Literal["miworkbench.jlens-intervention-profile/v1"]
    profile_id: str
    lens: JLensLensRef
    #: A str on purpose (see the section header).
    primitive: str
    layers: list[int] = Field(min_length=1)
    strength: Optional[float] = Field(...)
    clamp: Optional[JLensClamp] = Field(...)
    #: Required (rule R5): `null` is refused here.
    direction_tolerance: Optional[JLensDirectionTolerance] = Field(...)
    directions: list[JLensProfileDirection] = Field(min_length=1)
    evidence: JLensEvidence
    acknowledged_unvalidated: Optional[JLensAcknowledgement] = Field(...)
    #: The 050 gate block as stamped by miWorkbench: stored as received, never a decision miServer acts on.
    gate: dict[str, Any]

    @model_validator(mode="after")
    def _rules(self) -> "JLensInterventionProfileV1":
        if self.direction_tolerance is None:
            raise ValueError("direction_tolerance is required (rule R5): {metric: cosine, min, dtype: float32}")
        if self.primitive == "clamp":
            if self.clamp is None:
                raise ValueError("a clamp profile carries clamp {clamp_basis: authored_value, values}")
            authored = {v.token for v in self.clamp.values}
            missing = sorted({d.token for d in self.directions} - authored)
            if missing:
                raise ValueError(f"a clamp profile needs an authored value for every direction; none for {missing}")
        ev = self.evidence
        if (ev.evidence_rung < 2 or ev.separated_from_control is not True) and self.acknowledged_unvalidated is None:
            raise ValueError(
                "evidence below rung 2 or not separated from its control must carry acknowledged_unvalidated "
                "(JSPACE-002 BR-122)"
            )
        return self
