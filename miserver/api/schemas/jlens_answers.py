"""Answer models of the J-Lens routes (ENH-016 046, FTDD §5). Declared on each route so the answers contract
carries them; refusals use real statuses (FTDD §6.10)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from miserver.db.models.jlens_lens import JLENS_REASON_MAX_CHARS
from miserver.api.schemas.probe_result import JLensResult

UseClass = Literal["watch", "intervene"]


class JLensOverrideRequest(BaseModel):
    """`POST /api/jlens/lenses/{lens_id}/override`: allow one use class although miWorkbench's gate does not open it."""

    model_config = ConfigDict(extra="forbid")

    use_class: UseClass = Field(description="The use the override allows: `watch` (watchlists) or `intervene` "
                                            "(intervention profiles)")
    #: Not blank (review 046 R1-6): the stored reason is stripped and the table refuses an empty one, so a blank
    #: reason is refused here, before an approval row is written.
    reason: str = Field(min_length=1, max_length=JLENS_REASON_MAX_CHARS, pattern=r"\S",
                        description="Why this lens may be used without an open gate; kept with the override")


class JLensOverride(BaseModel):
    """A J-Lens override: miServer's record that one lens may be used for one use class without an open gate."""

    id: str = Field(description="`jo_` and 12 hex characters")
    lens_sha256: str = Field(description="The SHA-256 of the lens file the override is bound to")
    use_class: UseClass = Field(description="The use the override allows")
    approval_id: str = Field(description="The `apr_` approval that granted it (the operator's own grant is recorded "
                                         "as a decided approval)")
    approved_at: datetime = Field(description="When it was granted")
    reason: str = Field(description="The reason given")
    requested_by: str = Field(description="`operator` or `agent:<name>`")
    ended_at: Optional[datetime] = Field(None, description="When it ended; null while it stands")
    ended_reason: Optional[Literal["revoked", "lens_changed"]] = Field(
        None, description="Why it ended: revoked, or the lens file changed")
    ended_approval_id: Optional[str] = Field(None, description="The `apr_` approval of the revocation, if any")


class JLensCallbackFailure(BaseModel):
    callback: str = Field(description="The callback that raised")
    error: str = Field(description="The exception's type")


class JLensOverrideRevoked(BaseModel):
    """What a revocation ended: the override, the uses it stopped and any callback that failed (the revocation
    stands regardless)."""

    override: JLensOverride = Field(description="The override, now ended")
    uses_stopped: list[str] = Field(description="Each use the revocation stopped (watchlists disarmed, profiles "
                                                "deactivated)")
    failures: list[JLensCallbackFailure] = Field(description="Callbacks that raised; each is logged at ERROR")


def override_answer(row: object) -> JLensOverride:
    return JLensOverride.model_validate(row, from_attributes=True)


# --- lenses, mount, unmount, delete (FR-046.14 to FR-046.18) ---------------------------------------------------


class JLensMountRequest(BaseModel):
    """`POST /api/jlens/lenses/{lens_id}/mount`."""

    model_config = ConfigDict(extra="forbid")

    place_all: bool = Field(False, description="Place every fitted layer on its card now (room-checked per card). "
                                               "Default: place nothing until a use needs a layer")


class JLensPlacedCard(BaseModel):
    layers: list[int] = Field(description="The lens layers placed on this card")
    mb: float = Field(description="Their bytes on the card, in MiB, one decimal")


class JLensDetail(BaseModel):
    """One J-Lens lens: where it came from, its validation, miWorkbench's gate and miServer's mount state."""

    id: str = Field(description="`jl_` and 12 hex characters")
    slug: Optional[str] = Field(None, description="The lens's slug (its file is `<slug>_jacobian_lens.pt`)")
    lens_sha256: Optional[str] = Field(None, description="SHA-256 of the file miServer received; null while a "
                                                         "Hub download runs")
    workbench_lens_sha256: Optional[str] = Field(None, description="A handoff's local digest in miWorkbench (the "
                                                                   "one its gate is bound to); null otherwise")
    source: Literal["hub", "local", "handoff"] = Field(description="Where the lens was imported from")
    model_id: Optional[str] = Field(None, description="The lens's model as its config.yaml names it")
    d_model: Optional[int] = Field(None, description="The residual width the lens was fitted at")
    fitted_layers: Optional[list[int]] = Field(None, description="The 0-based layers the lens has a matrix for")
    file_dtype: Optional[str] = Field(None, description="The matrices' dtype in the file")
    size_bytes: Optional[int] = Field(None, description="The file's size")
    identity: Optional[dict] = Field(None, description="The weights identity the lens was fitted on (null: not "
                                                       "recorded, the identity check reads not_checked)")
    identity_conflict: Optional[dict] = Field(
        None, description="On a handoff import of bytes already here: the handoff named another weights identity "
                          "than the lens's. {kept, offered}: the lens keeps `kept`; null when they agree")
    lens_gate: str = Field(description="miWorkbench's gate for this lens's bytes: go, go_at_larger_scale, no_go "
                                       "or ungated (computed, never stored)")
    lens_gate_note: Optional[str] = Field(description="Under go_at_larger_scale, the note \"the claim set did "
                                                        "not replicate at this scale\"; null otherwise")
    workbench_override: Optional[dict] = Field(None, description="miWorkbench's own override, shown and never "
                                                                 "used by miServer")
    validation: Optional[dict] = Field(None, description="Per class (STRUCTURAL, NAMING, ENVELOPE, "
                                                         "ACCEPTANCE, SEMANTIC, ROUND_TRIP): status (pass, fail, "
                                                         "not_run, no_verdict), detail, when, model and case. "
                                                         "SEMANTIC is informational; ACCEPTANCE decides")
    import_status: Literal["importing", "imported", "failed"] = Field(description="The import's state")
    import_error: Optional[dict] = Field(None, description="Why the import failed")
    mounted: bool = Field(description="Mounted on the resident model now")
    mount_fact: Optional[dict] = Field(None, description="What the served weights were at mount (the stale rule "
                                                         "compares against it)")
    mounted_at: Optional[datetime] = Field(None, description="When it was mounted")
    placed: dict[str, JLensPlacedCard] = Field(default_factory=dict, description="Layers placed per card (the "
                                                                                 "card's UUID; `cpu` off-card)")
    stale: bool = Field(description="The served weights changed after the mount")
    stale_reason: Optional[str] = Field(None, description="base_replaced, checkpoint_loaded, adapter_applied or "
                                                          "weights_committed")
    file_changed: bool = Field(description="The file on disk is no longer the imported bytes")


class JLensUnmounted(BaseModel):
    lens_id: str = Field(description="The lens unmounted")
    uses_stopped: list[str] = Field(description="Each use (`watch:<id>`, `profile:<id>`) the unmount stopped")


class JLensDeleted(BaseModel):
    lens_id: str = Field(description="The lens deleted (its row, validation and managed file; override history "
                                     "stays)")
    lens_sha256: Optional[str] = Field(None, description="The deleted file's SHA-256")


# --- readout (FR-046.19) ----------------------------------------------------------------------------------------

ReadoutType = Literal["jacobian", "logit"]


class JLensReadoutRequest(BaseModel):
    """`POST /api/jlens/readout`: exactly one of `text` (no chat template) or `token_ids`."""

    model_config = ConfigDict(extra="forbid")

    lens_id: str = Field(min_length=1, max_length=32, description="The mounted lens to read through")
    text: Optional[str] = Field(None, description="Text, tokenized without a chat template")
    token_ids: Optional[list[int]] = Field(None, description="Token ids in the served model's vocabulary")
    layers: Optional[list[int]] = Field(None, description="0-based layers; default the lens's fitted layers")
    top_n: int = Field(8, ge=1, le=64, description="Tokens per layer and position")
    types: list[ReadoutType] = Field(default_factory=lambda: ["jacobian", "logit"], min_length=1,
                                     description="`jacobian` (through the lens) and/or `logit` (the residual "
                                                 "unembedded directly)")
    add_special_tokens: bool = Field(True, description="Whether the tokenizer adds its special tokens to `text`")


class JLensReadoutMeta(BaseModel):
    model: str = Field(description="The served model")
    types: list[ReadoutType] = Field(description="The lens types read")
    layers_by_type: dict[str, list[int]] = Field(description="The layers read, per type")
    top_n: int = Field(description="Tokens per layer and position")
    prompt_len: int = Field(description="Positions read")


class JLensReadoutResult(BaseModel):
    type: ReadoutType = Field(description="The lens type")
    top_tokens: list[list[str]] = Field(description="Per layer (in `layers_by_type` order), the top tokens")
    top_probs: list[list[float]] = Field(description="Their probabilities")


class JLensReadoutPosition(BaseModel):
    position: int = Field(description="0-based position")
    token: str = Field(description="The token at this position")
    id: int = Field(description="Its id")
    is_generated: bool = Field(description="Always false: a readout reads the input")
    results: list[JLensReadoutResult] = Field(description="One entry per type")


class JLensReadout(BaseModel):
    """What the model is poised to say at each layer and position, read through the lens. Stored nowhere."""

    request_id: str = Field(description="`jr_` and 12 hex characters")
    meta: JLensReadoutMeta
    positions: list[JLensReadoutPosition]
    add_special_tokens: Optional[bool] = Field(None, description="As tokenized (null for token ids)")
    lens_id: str
    lens_sha256: Optional[str]
    lens_gate: str = Field(description="miWorkbench's gate for the lens")
    lens_gate_note: Optional[str] = Field(description="Under go_at_larger_scale, the note \"the claim set did "
                                                        "not replicate at this scale\"; null otherwise")
    ungated_override: dict[str, Optional[str]] = Field(description="Per use class, the standing override's id or "
                                                                   "null")
    identity_check: Optional[str] = Field(None, description="match or not_checked at mount")
    stale: bool = Field(description="The served weights changed after the mount (the readout is still served)")
    stale_reason: Optional[str] = None
    #: ENH-018 049 (FR-049.20, F-17, F-18): declared, not computed. Text readouts read the residual uncentred and the
    #: lens is linear (no affine term); no readout number changes.
    reference_centring: str = Field("none", description="Declared: `none`, the residual is read uncentred (text)")
    affine_bias: str = Field("none", description="Declared: `none`, the lens is linear (no affine bias term)")


# --- list, import (FR-046.3) -------------------------------------------------------------------------------------


class JLensHubSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=1, max_length=200, description="The Hugging Face repository holding the lens")
    revision: Optional[str] = Field(None, max_length=200, description="A branch, tag or commit; default `main`. "
                                                                      "The commit it resolves to is recorded")
    path_in_repo: str = Field(min_length=1, max_length=500, description="The lens directory or file in the repository")


class JLensImportRequest(BaseModel):
    """`POST /api/jlens/lenses/import`: exactly one source."""

    model_config = ConfigDict(extra="forbid")

    hub: Optional[JLensHubSource] = Field(None, description="Download from the Hugging Face Hub (in the background; "
                                                            "poll the lens until `import_status` is `imported`)")
    local_path: Optional[str] = Field(None, max_length=1000, description="A directory under `JLENS_ROOT` holding "
                                                                         "`<slug>_jacobian_lens.pt` and `config.yaml`")
    handoff: Optional[dict] = Field(None, description="A miWorkbench J-Lens handoff document "
                                                      "(`miworkbench.jlens-handoff/v1`), downloaded in the background")


class JLensList(BaseModel):
    lenses: list[JLensDetail] = Field(description="Every imported lens, newest first")


# --- status (FR-046.24) ------------------------------------------------------------------------------------------


class JLensStatusLens(BaseModel):
    """One lens as the status route reports it. miForge reads `lens_id`, `slug` and `lens_sha256` (024-2)."""

    lens_id: str = Field(description="`jl_` and 12 hex characters")
    slug: Optional[str] = Field(None, description="The lens's slug")
    lens_sha256: Optional[str] = Field(None, description="SHA-256 of the lens file")
    model: Optional[str] = Field(None, description="The lens's model as its config.yaml names it")
    lens_gate: str = Field(description="miWorkbench's gate for the lens: go, go_at_larger_scale, no_go or ungated")
    lens_gate_note: Optional[str] = Field(description="Under go_at_larger_scale, the note \"the claim set did "
                                                        "not replicate at this scale\"; null otherwise")
    overrides: dict[str, Optional[JLensOverride]] = Field(description="Per use class (watch, intervene), the "
                                                                      "standing override or null")
    workbench_override: Optional[dict] = Field(None, description="miWorkbench's own override, shown and never used")
    identity_check: Optional[str] = Field(None, description="match or not_checked at mount; null when not mounted")
    validation: Optional[dict] = Field(None, description="Per class: status, detail, when, model and case "
                                                         "(SEMANTIC informational, ACCEPTANCE decides)")
    mounted: bool = Field(description="Mounted on the resident model now")
    placed: dict[str, JLensPlacedCard] = Field(description="Layers placed per card (the card's UUID)")
    stale: bool = Field(description="The served weights changed after the mount (the stale rule, read now)")
    stale_reason: Optional[str] = Field(None, description="base_replaced, checkpoint_loaded, adapter_applied or "
                                                          "weights_committed")
    file_changed: bool = Field(description="The file on disk is no longer the imported bytes")
    uses: list[str] = Field(description="Each use of the mounted lens: `watch:<id>`, `profile:<id>`")


class JLensStatusWatchlist(BaseModel):
    """A J-Lens watchlist (ENH-016 047): the names miForge's impact check reads."""

    watchlist_id: str = Field(description="`jw_` and 12 hex characters")
    name: str = Field(description="The watchlist's name")
    armed: bool = Field(description="Armed now")
    #: Null for a watchlist imported before its lens (review 046 R1-9, from the 047 build): the status lists every
    #: watchlist, so the field is nullable from revision 7 rather than a breaking change later.
    lens_id: Optional[str] = Field(None, description="The imported lens holding the digest the watchlist names; null "
                                                     "while it names no imported lens")
    stale: bool = Field(False, description="The served weights changed under the armed watchlist's lens: it keeps "
                                           "scoring and every result is provisional (FR-047.25); false when not armed")
    stale_reason: Optional[str] = Field(None, description="base_replaced, checkpoint_loaded, adapter_applied or "
                                                          "weights_committed")


class JLensStatusProfile(BaseModel):
    """A J-Lens intervention profile (ENH-016 048 fills the list)."""

    profile_id: str
    name: str
    active: bool
    primitive: str
    lens_id: str
    #: 048 task 6.7 (additive): what an active profile writes on and under which gate.
    layers: list[int] = Field(default_factory=list, description="0-based block indices the profile writes on")
    lens_gate: Optional[str] = Field(None, description="miWorkbench's gate of the profile's lens, read now")
    ungated_override: bool = Field(False, description="Active through a standing override of an ungated lens")
    override_approval_id: Optional[str] = Field(None, description="The override's approval while active")
    identity_check: Optional[str] = Field(None, description="The lens mount's identity check while active")
    stale: bool = Field(False, description="The profile's lens is stale (the stale rule read now)")
    stale_reason: Optional[str] = None


class JLensStatus(BaseModel):
    """`GET /api/jlens/status`: the served weights, whether a trainer may change them, and every lens. miForge's
    impact check and miWorkbench's `miserver_status` read it."""

    served_identity: Optional[dict] = Field(None, description="The served weights' identity; null when nothing is "
                                                              "resident")
    weights_may_change: bool = Field(description="A trainer is attached to the resident weights (miForge)")
    lenses: list[JLensStatusLens] = Field(description="Every imported lens")
    watchlists: list[JLensStatusWatchlist] = Field(default_factory=list, description="J-Lens watchlists (047)")
    profiles: list[JLensStatusProfile] = Field(default_factory=list, description="J-Lens profiles (048)")
    admission: Optional["ReaderAdmission"] = Field(None, description="The armed readers' projected per-pass cost "
                                                                     "(probes and watchlists, 047 FR-047.14): the "
                                                                     "figure a new arm is admitted against, and "
                                                                     "the same one `GET /api/probes/status` shows")


def placed_answer(mounted: object) -> dict[str, JLensPlacedCard]:
    """IC-046-17: per card UUID, the layers and their MiB (one decimal)."""
    placed: dict[str, JLensPlacedCard] = {}
    if mounted is not None:
        for device, entry in mounted.placed_bytes_by_device().items():  # type: ignore[attr-defined]
            placed[_card_key(device)] = JLensPlacedCard(layers=entry["layers"], mb=round(entry["bytes"] / 2**20, 1))
    return placed


def detail_answer(row: object) -> JLensDetail:
    """The lens as it stands; for a mounted lens `stale` is the stale rule read now (as the status reads it)."""
    from miserver.services import jlens_gate, jlens_mount, jlens_stale

    mounted = jlens_mount.get(row.id)  # type: ignore[attr-defined]
    data = {name: getattr(row, name) for name in JLensDetail.model_fields if hasattr(row, name)}
    gate = jlens_gate.state(row)  # type: ignore[arg-type]
    data.update(lens_gate=gate, lens_gate_note=jlens_gate.note(gate), placed=placed_answer(mounted))
    if mounted is not None:
        data["stale"], data["stale_reason"] = jlens_stale.state_of(mounted)
    return JLensDetail.model_validate(data)


def _card_key(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch

            from miserver.services.card_room import gpu_uuid_of

            return gpu_uuid_of(torch.device(device)) or device
        except Exception:  # noqa: BLE001
            return device
    return device


# --- 047: watchlists (FTDD §5) ----------------------------------------------------------------------------------


class WatchlistSummary(BaseModel):
    """A J-Lens watchlist as stored: what it scores and through which lens. Never a concept's token text: concepts
    are named by `concept_index` everywhere but the stored entry (`GET /api/jlens/watchlists/{watchlist_id}`)."""

    watchlist_id: str = Field(description="`jw_` and 12 hex characters")
    name: str = Field(description="The watchlist's name (renamed with a suffix on a name conflict)")
    entry_sha256: str = Field(description="SHA-256 of the imported entry (canonical JSON)")
    definition_id: str = Field(description="The scoring definition, e.g. `jlens.concept_minus_mean_control_logit/1`")
    window_aggregation: Literal["mean", "max"] = Field(description="How a window's score is made from its "
                                                                   "positions' scores, as the thresholds were "
                                                                   "calibrated")
    lens_slug: str = Field(description="The lens the scores were computed through, by miWorkbench's slug")
    lens_sha256: str = Field(description="The SHIPPED lens file's SHA-256 (the digest miServer's lens rows carry)")
    lens_local_sha256: str = Field(description="miWorkbench's local lens digest (its gate binds this one)")
    lens_id: Optional[str] = Field(None, description="The imported lens holding `lens_sha256`; null while not "
                                                     "imported")
    layers: list[int] = Field(description="The watched layers, 0-based block indices")
    n_concepts: int = Field(description="Concepts scored")
    n_controls: int = Field(description="Control tokens whose mean is subtracted")
    calibration_scope: str = Field(description="The window the thresholds were cut under; other windows report "
                                               "provisional results")
    judge_warnings: list[str] = Field(description="Judge-independence warnings from the calibration record")
    armed: bool = Field(description="Armed now")
    created_at: datetime = Field(description="When it was imported")


def watchlist_summary(row: object, lens_id: Optional[str] = None) -> WatchlistSummary:
    return WatchlistSummary(
        watchlist_id=row.id, name=row.name, entry_sha256=row.entry_sha256,  # type: ignore[attr-defined]
        definition_id=row.definition_id, window_aggregation=row.window_aggregation,  # type: ignore[attr-defined]
        lens_slug=row.lens_slug, lens_sha256=row.lens_sha256,  # type: ignore[attr-defined]
        lens_local_sha256=row.lens_local_sha256, lens_id=lens_id,  # type: ignore[attr-defined]
        layers=list(row.layers), n_concepts=row.n_concepts, n_controls=row.n_controls,  # type: ignore[attr-defined]
        calibration_scope=row.calibration_scope,  # type: ignore[attr-defined]
        judge_warnings=list(row.judge_warnings or []), armed=bool(row.armed),  # type: ignore[attr-defined]
        created_at=row.created_at,  # type: ignore[attr-defined]
    )


class WatchlistListItem(WatchlistSummary):
    """`GET /api/jlens/watchlists`: a stored watchlist, its arm and stale state, and its recorded results' counts."""

    stale: bool = Field(description="Armed on a lens the served weights changed under (results are provisional)")
    stale_reason: Optional[str] = Field(None, description="base_replaced, checkpoint_loaded, adapter_applied or "
                                                          "weights_committed")
    disarmed_reason: Optional[str] = Field(None, description="Why it last stopped: operator, model_unloaded, restart, "
                                                             "generation_thread_hung, jlens_override_revoked or "
                                                             "jlens_lens_unmounted")
    results_total: int = Field(description="Recorded results (every window, live and batch)")
    results_fired: int = Field(description="Recorded results where a concept was over its threshold")
    last_result_at: Optional[datetime] = Field(None, description="When the newest recorded result was finalized")


class WatchlistDetail(WatchlistListItem):
    """`GET /api/jlens/watchlists/{watchlist_id}`: everything stored for one watchlist. `entry` is the imported handoff
    entry as stored (its concept tokens included: the one surface that carries them, PD-047-7)."""

    entry: dict = Field(description="The imported watchlist entry (document and scoring block) as stored")
    armed_at: Optional[datetime] = None
    armed_by: Optional[str] = Field(None, description="`operator` or the agent's `requested_by`")
    armed_windows: Optional[list[str]] = Field(None, description="The windows each request reports while armed")
    arm_reason: Optional[str] = Field(None, description="The reason given with an override acknowledgement")
    lens_gate: Optional[Literal["go", "go_at_larger_scale", "no_go", "ungated"]] = Field(
        None, description="The lens's gate now; null while the lens is not imported")
    lens_gate_note: Optional[str] = None
    ungated_override: bool = Field(description="Armed under a standing operator override of a blocking gate")
    override_approval_id: Optional[str] = Field(None, description="The `apr_` id of that override")
    identity_check: Optional[str] = Field(None, description="`match` or `not_checked` at the last arm; null if never "
                                                            "armed")
    last_cost: Optional[dict] = Field(None, description="The cost lines measured at the last arm, by card UUID")
    parity: Optional[dict] = Field(None, description="The parity report of the last arm")


class ReaderAdmission(BaseModel):
    """The shared per-pass budget as every reader sees it (047 FR-047.14)."""

    projected: dict[str, float] = Field(description="`{decode, prefill}`: ms per decode pass and per 1,000 prompt "
                                                    "tokens, every armed probe and watchlist, each layer's shared "
                                                    "part once")
    budget: Optional[dict[str, float]] = Field(None, description="`{decode_ms_per_pass, prefill_ms_per_1k, "
                                                                 "headroom}` of the resident model")


JLensStatus.model_rebuild()


class WatchlistArmRequest(BaseModel):
    """`POST /api/jlens/watchlists/{watchlist_id}/arm`."""

    model_config = ConfigDict(extra="forbid")

    windows: Optional[list[str]] = Field(None, description="Windows to report; absent → `all`, `prompt`, `response`")
    acknowledge_ungated: bool = Field(False, description="The operator arms on a NO-GO or ungated lens; records the "
                                                         "standing `watch` override (needs `reason`)")
    reason: Optional[str] = Field(None, max_length=JLENS_REASON_MAX_CHARS, description="Why (recorded with the "
                                                                                       "override)")


class WatchlistArmed(BaseModel):
    """An armed watchlist: what it reads, what it cost, under which gate."""

    watchlist_id: str
    windows: list[str] = Field(description="The windows each request reports")
    layers: list[int] = Field(description="The watched layers (0-based)")
    layers_placed_now: list[int] = Field(description="Layers this arm placed on a card (the rest were placed already)")
    cost_lines: list[dict] = Field(description="One measured cost line per watched layer, by card UUID")
    projection: dict = Field(description="`{projected, budget}` the arm was admitted against")
    lens_id: str
    lens_gate: Literal["go", "go_at_larger_scale", "no_go", "ungated"]
    lens_gate_note: Optional[str] = None
    ungated_override: bool = Field(description="Armed under a standing operator override of a blocking gate")
    override_approval_id: Optional[str] = Field(None, description="The `apr_` id of that override")
    identity_check: Optional[str] = Field(None, description="`match` or `not_checked`")
    parity: dict = Field(description="The parity report: per vector and concept, tolerance, dtype notes")


class WatchlistDeleted(BaseModel):
    watchlist_id: str
    events_removed: int


# --- 047: recorded watch results (FR-047.18) --------------------------------------------------------------------


class RecordedWatchEvent(JLensResult):
    """One recorded J-Lens watch result (`jlens_watch_store.watch_summary`): the stored `mi.probe.result/v1` object
    (`kind: "jlens"`) plus its row id. Concepts are named by index: no token text, no prompt text (PD-047-7)."""

    id: int = Field(description="The event id (`source_event_id`)")
    created_at: str = Field(description="When the result was finalized (ISO 8601)")
    serving_math_version: Optional[str] = Field(None, description="ENH-018 049 (FR-049.24): `049.2`; `049.1` "
                                                                    "(special tokens still averaged in) or null for a "
                                                                    "result recorded before the fix")
    computed_before: Optional[str] = Field(None, description="For a result recorded before its current version, the fixes it predates "
                                                             "(re-arm the watchlist to re-run it); null otherwise")


class WatchEventsCleared(BaseModel):
    """`DELETE /api/jlens/watch-events`: how many recorded watch results were removed, and from which scope."""

    removed: int
    watchlist_id: Optional[str] = Field(default=None, description="The watchlist cleared; null when `all=true`")


# --- Hub documents: profiles and watchlists published beside a lens (2026-12-18) -----------------------------------


class JLensHubDocumentsQuery(BaseModel):
    """Where a lens was published: its repository, its directory in it and, optionally, a revision."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=1, max_length=200, description="The Hugging Face repository holding the lens")
    path_in_repo: str = Field(min_length=1, max_length=500, description="The lens's directory in the repository, "
                                                                        "e.g. `<model>/jlens/<dataset>`")
    revision: Optional[str] = Field(None, max_length=200, description="A branch, tag or commit; default `main`. "
                                                                      "Resolved to a commit before anything is read")


class JLensHubDocumentImportRequest(JLensHubDocumentsQuery):
    """`POST /api/jlens/hub-documents/import`: one file the lens directory's `documents-index.json` lists."""

    file: str = Field(min_length=1, max_length=200, description="The listed file: `profiles/<name>.json` or "
                                                                "`watchlists/<name>.json`")
    on_conflict: Literal["rename", "fail"] = Field("rename", description="A watchlist whose name is taken: `rename` "
                                                                         "(a suffix is added) or `fail`")


class JLensHubDocument(BaseModel):
    file: str = Field(description="Path under the lens directory, `profiles/…json` or `watchlists/…json`")
    kind: Literal["profile", "watchlist"] = Field(description="What the file holds")
    id: Optional[str] = Field(None, description="miWorkbench's id of the document (`pr_…` or the watchlist id)")
    name: Optional[str] = Field(None, description="Its name, when stated")
    sha256: str = Field(description="SHA-256 of the file's bytes; an import refuses other bytes")
    lens_sha256: str = Field(description="The shipped lens digest the document binds to")
    handoff_id: Optional[str] = Field(None, description="The miWorkbench handoff it was published from")


class JLensHubDocumentIndex(BaseModel):
    """`GET /api/jlens/hub-documents`: the index read at a pinned commit."""

    repo_id: str = Field(description="The repository")
    path_in_repo: str = Field(description="The lens directory")
    revision: str = Field(description="The commit the index was read at")
    lens_sha256: str = Field(description="The shipped lens digest every listed document binds to")
    lens_held: bool = Field(description="Whether miServer holds that lens, imported (an import refuses otherwise)")
    lens_id: Optional[str] = Field(None, description="The held lens's id, when held")
    documents: list[JLensHubDocument] = Field(description="Every listed document")


class JLensHubDocumentImported(BaseModel):
    """`POST /api/jlens/hub-documents/import`: what was imported. Nothing is activated or armed."""

    kind: Literal["profile", "watchlist"] = Field(description="What the file held")
    file: str = Field(description="The file imported")
    sha256: str = Field(description="SHA-256 of the bytes imported (equal to the index's)")
    revision: str = Field(description="The commit read")
    lens_id: str = Field(description="The held lens the document binds to")
    profile_id: Optional[str] = Field(None, description="The stored profile (`jp_…`) for a profile")
    watchlist_id: Optional[str] = Field(None, description="The stored watchlist (`jw_…`) for a watchlist")
