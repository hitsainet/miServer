"""Probe monitors and their events (Feature 24).

The whole imported document lives in ``Probe.definition``. Every typed column beside it is a
PROJECTION of that document, kept for queries and for the arm-time identity check — never a second
source of truth. When the two could disagree, the definition wins, and nothing writes a projected
column without writing the definition in the same transaction.

⚠ ``ProbeEvent.rung`` is denormalised at write time, exactly as ``CircuitEdgeSensingEvent``
denormalises ``edge_rung``. A probe's rung rises when more evidence arrives; an event must keep
describing the evidence that was true WHEN IT WAS OBSERVED. Joining to the probe's current rung
would retroactively upgrade what a month-old observation claimed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import false as sa_false, true as sa_true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from miserver.db.base import Base

#: The v1 kind (the default for every row written before 055; `api/schemas/probe.py` `KIND`).
KIND_V1 = "mistudio.probe-definition/v1"
#: `Probe.head_state` values (migration 051's CHECK).
HEAD_STATES = ("ready", "awaiting_weights")
#: `Probe.steer_parity_state` values (migration 052's CHECK; NULL = the definition names no steer-parity sidecar).
STEER_PARITY_STATES = ("ready", "awaiting_sidecar")

# JSONB on PostgreSQL, plain JSON elsewhere (SQLite test DBs).
JSONVariant = JSON().with_variant(JSONB(), "postgresql")


class Probe(Base):
    """One imported probe definition, and its runtime state."""

    __tablename__ = "probes"

    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)

    #: The full `mistudio.probe-definition/v1` document, additive fields included.
    definition: Mapped[dict[str, Any]] = mapped_column(JSONVariant, nullable=False)

    # --- identity: all of these are compared at arm time (FR-24.3) --------------------
    hf_id: Mapped[str] = mapped_column(String(255), nullable=False)
    #: What the definition says it was fitted on. May be a commit SHA or a branch name; when it is
    #: not a 40-hex SHA the arm-time check records REVISION_UNVERIFIED and allows.
    revision: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    d_model: Mapped[int] = mapped_column(Integer, nullable=False)
    n_layers: Mapped[int] = mapped_column(Integer, nullable=False)
    template_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # --- read point and readout -------------------------------------------------------
    layer: Mapped[int] = mapped_column(Integer, nullable=False)
    rule: Mapped[str] = mapped_column(String(32), nullable=False)
    streamable: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_false()
    )
    scope: Mapped[str] = mapped_column(String(32), nullable=False)
    basis: Mapped[str] = mapped_column(
        String(32), nullable=False, default="residual", server_default="residual"
    )
    #: The definition's `sae` block for a k-sparse probe; NULL for a dense one.
    sae_ref: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)

    # --- decision ----------------------------------------------------------------------
    #: ⚠ NULL means no threshold was placed — the probe ranks but does not decide. It is NOT a
    #: threshold of 0, and a runtime that treats it as one turns a probe that has said nothing
    #: into one that fires on half its input.
    threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_fpr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    #: WHICH CUT OF THE BAR THIS IS. 1 is the one the producer's training run placed; every
    #: recalibration increments it.
    #:
    #: ⚠ IT EXISTS BECAUSE A SCORE AND A BAR FAIL DIFFERENTLY. `probe_events` records the
    #: threshold each verdict was judged against, so two verdicts under different bars are
    #: already distinguishable BY NUMBER — until two cuts happen to land on the same number, or
    #: a reader wants to know whether a `provisional` marker disappeared because a window got
    #: its own bar or because it never needed one. The revision answers both, and it is the key
    #: `threshold_history` is joined on.
    threshold_revision: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    #: The producer's identity for the calibration this bar was cut from, when it sent one.
    #: NULL is "not stated", which is different from "never re-cut" — that is revision 1.
    threshold_calibration_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: EVERY BAR THIS PROBE HAS SERVED, append-only, oldest first.
    #:
    #: ⚠ WITHOUT IT AN EVENT STAMPED `revision 3` IS UNANSWERABLE once the probe reaches 7: the
    #: row carries only the current bar. Seeded at import with revision 1 from the definition's
    #: own `decision`, so the history is complete from the first event rather than from the
    #: first re-cut.
    threshold_history: Mapped[Optional[list[Any]]] = mapped_column(JSONVariant, nullable=True)

    # --- evidence -----------------------------------------------------------------------
    rung: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The acknowledgement carried IN the definition (miWorkbench's operator).
    definition_acknowledgement: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONVariant, nullable=True
    )
    #: The acknowledgement given HERE when arming below rung 2. Two separate consents on purpose:
    #: the person exporting a weak probe and the person arming it on live traffic are not
    #: necessarily the same person, and only the second one is choosing to monitor with it.
    arm_acknowledgement: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONVariant, nullable=True
    )
    #: WHICH BAR WAS IN FORCE WHEN THIS PROBE WAS ARMED.
    #:
    #: ⚠ THE ACKNOWLEDGEMENT RECORDS A RUNG, NOT A BAR, AND THAT IS RIGHT — the operator consented
    #: to monitoring with a probe whose evidence is rung N, and a re-cut changes neither the rung
    #: nor the evidence. But a bar can now move under an armed probe, so consent given against
    #: one operating point can silently carry to another. Annotating is the proportionate answer:
    #: invalidating the consent would force a disarm/re-arm, which overwrites the acknowledgement
    #: anyway and resets it to NULL above rung 1 — losing the record in order to protect it.
    #:
    #: NULL for a probe armed before this column existed. Defaulting it to 1 would claim a fact
    #: nobody recorded, which is the `chat_format NOT NULL DEFAULT 'auto'` mistake.
    armed_threshold_revision: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- runtime -------------------------------------------------------------------------
    #: The last parity report: max deviation, per-vector, and tokenization drift.
    parity: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    armed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_false()
    )
    #: Why an armed probe is not currently scoring (`speculative_decoding`, `model_changed`, ...).
    #: Armed-but-paused is a real state and it must be visible, not inferred from silence.
    paused_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    provenance: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    #: ENH-011 X-1 (Q1): stamped by migration 043 on every row that existed when it ran, i.e. recorded before
    #: layer resolution took the text decoder first. NULL for a row recorded after. A stamped row is refused for
    #: arming and activation on a model where its layer indices now name a different module
    #: (`services/layer_meaning.py`).
    recorded_before_text_tower: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    #: PROJECTION of `definition.behaviour.key` (Feature 36, D18/D23), for the timeline's grouping
    #: and the `behaviour` filters. NULL = the definition names no behaviour. Written only with
    #: the definition (import) and backfilled from it once by migration 029.
    behaviour_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: PROJECTION of `definition.behaviour.version` (039 S1, migration 034). NULL = uncatalogued,
    #: which the one selector (`probe_selection`) treats as a version of its own (OQ-39.3 (a)).
    #: Written only with the definition (import) and backfilled from it once by migration 034.
    behaviour_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    #: What this probe costs per forward pass on its layer's card, measured when it was armed
    #: (Feature 37, migration 030): `{decode_ms, prefill_ms_per_1k, layer_fixed_ms, …, device,
    #: measured_at, k}`, the device by UUID. NULL whenever it is not armed. The live registry is
    #: the authority for projections; this is the record.
    cost: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    #: The LATEST arm or dry-run cost measurement, with the fingerprint (`{repo_id, quantization,
    #: dtype, devices[]}`) it was taken under (039 TD39-11). ⚠ EVIDENCE, NOT ARM STATE: never
    #: cleared by a disarm, an unload or a restart (unlike `cost`), so the capacity preview can
    #: read a measured figure for a probe that is not armed.
    last_cost: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)

    # --- identity digests (Feature 038, migration 032; FR-38.7) ------------------------
    #: `mistudio.probe-identity/1` over the definition's detector projection, computed at import
    #: (and by migration 032 for every probe that existed before it). NULL = not digestible.
    detector_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: `producer` (miWorkbench's, verified), `computed` (miServer's) or `unknown`.
    detector_digest_source: Mapped[str] = mapped_column(
        String(8), nullable=False, default="unknown", server_default="unknown"
    )
    identity_algorithm: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    #: miWorkbench's own detector digest, as carried in `identity` (NULL until miWorkbench 039).
    producer_detector_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: Over the CURRENT `decision` block; recomputed on every re-cut, beside `threshold_revision`.
    decision_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: miWorkbench's revision of the decision when the producer stated one (`identity` or the
    #: recalibrate push); NULL = not stated. Not miServer's `threshold_revision` (two namespaces).
    decision_revision: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- architecture (055, migration 051; FR-055.11) ------------------------------------
    #: `mistudio.probe-definition/v1` or `/v2`: which mirror reads `definition`.
    definition_kind: Mapped[str] = mapped_column(
        String(48), nullable=False, default=KIND_V1, server_default=KIND_V1
    )
    #: `architecture.type` (`linear` for every v1 row and a v2 document without the block).
    architecture_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default="linear", server_default="linear"
    )
    #: The capabilities THIS server derived at import (`probe_architectures.capabilities`), never the claim.
    capabilities: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    parameter_count: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    #: The weights file's SHA-256 (v2); NULL for v1, whose weights are inline. The head store's reference count.
    head_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: The weights file's exact declared byte count (v2); the upload is held to it.
    head_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    #: `ready` (inline weights, or the file is in the store) or `awaiting_weights` (imported, not uploaded yet).
    head_state: Mapped[str] = mapped_column(
        String(24), nullable=False, default="ready", server_default="ready"
    )
    #: Why the Hub import left the probe `awaiting_weights` (055 debt, 2026-12-28; migration 052):
    #: `{code, message, details}` of the weights fetch's refusal, NULL otherwise. Cleared when the head is stored.
    head_refusal: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)

    # --- steer-parity sidecar (056, migration 052; amendment 2026-12-28) ------------------
    #: A steerable barrier's `steering.parity_file` (miWorkbench 070 D070-14): its SHA-256 (the head store's reference
    #: count, beside `head_sha256`), its exact byte count, and whether its bytes have arrived. All NULL when the
    #: definition names no sidecar.
    steer_parity_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    steer_parity_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    #: `ready` (stored and verified) or `awaiting_sidecar` (named, not uploaded yet: the barrier cannot arm to steer).
    steer_parity_state: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    #: Why a Hub import left the sidecar awaited (`{code, message, details}`); cleared when it is stored.
    steer_parity_refusal: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    events: Mapped[list["ProbeEvent"]] = relationship(
        "ProbeEvent", back_populates="probe", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        Index("ix_probes_name", "name", unique=True),
        Index("ix_probes_armed", "armed"),
        Index("ix_probes_behaviour_key", "behaviour_key"),
        # 039: the one selector, the behaviour listing and the scale test read this pair in SQL.
        Index("ix_probes_behaviour_key_version", "behaviour_key", "behaviour_version"),
        # 055 (migration 051): the head store counts references by digest.
        Index("ix_probes_head_sha256", "head_sha256"),
        CheckConstraint("head_state IN ('ready', 'awaiting_weights')", name="ck_probes_head_state"),
        # 056 (migration 052): the steer-parity sidecar is counted by digest like the head.
        Index("ix_probes_steer_parity_sha256", "steer_parity_sha256"),
        CheckConstraint("steer_parity_state IN ('ready', 'awaiting_sidecar')", name="ck_probes_steer_parity_state"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "armed" if self.armed else "idle"
        return f"<Probe {self.id} {self.name!r} L{self.layer} {self.rule} rung={self.rung} {state}>"


class ProbeEvent(Base):
    """One request, as one armed probe saw it — scored or explicitly not."""

    __tablename__ = "probe_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    probe_id: Mapped[str] = mapped_column(
        String(24), ForeignKey("probes.id", ondelete="CASCADE"), nullable=False
    )
    #: The `/v1` completion id (`chatcmpl-…`). The only link between a response and its verdict.
    request_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    #: ⚠ `scored=False` ALWAYS carries `not_scored_reason`. An unscored request that does not say
    #: why is the failure this feature exists to prevent (BR-006).
    scored: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=sa_true()
    )
    not_scored_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    verdict: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    #: The rung AS OF THIS OBSERVATION. See the module docstring.
    rung: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    top_positions: Mapped[Optional[list[Any]]] = mapped_column(JSONVariant, nullable=True)
    n_scored_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    #: ⚠ NEVER emitted on the socket. Fetched on demand from the event detail route only.
    context_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    context_token_ids: Mapped[Optional[list[int]]] = mapped_column(JSONVariant, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)

    #: WHICH SLICE OF THE REQUEST THIS VERDICT READ — `all`, `prompt` or `response`. One probe now
    #: reports several, because averaging the person's words together with the model's answer
    #: answers neither question: a long reply drags the mean down and the same conversation
    #: scores differently depending on how much the model said.
    window: Mapped[str] = mapped_column(String(16), nullable=False, server_default="all")
    #: The threshold was calibrated under the probe's own scope. This verdict was not read under
    #: it, so the number fires against a bar that was never cut for this slice.
    provisional: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_false())
    #: WHICH CUT OF THE BAR JUDGED THIS VERDICT. Denormalised per the module docstring, and taken
    #: from the ARMED probe rather than the row — see `probe_runtime._verdict_for`.
    #:
    #: ⚠ THE DEFAULT OF 1 IS TRUE OF EVERY ROW IT LANDS ON: no probe had ever been re-cut when
    #: this column was added, so every existing event really was judged under revision 1.
    threshold_revision: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )

    #: THE MODEL WHOSE RESIDUAL THIS VERDICT READ: the served name when it was observed — the
    #: adapter's own name while one was applied (033 D-14, addendum D-36, migration 022). With an
    #: adapter applied the verdict is also `provisional`, and this column is the reason a reader
    #: of the history can see. NULL = not recorded (every row written before migration 022), never
    #: a backfilled base name.
    served_model: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    #: ENH-018 049 (FR-049.24): `049.1` on rows written after the serving-math fixes; null = computed before.
    serving_math_version: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)

    #: `live` for interactive traffic, `batch` for a Feature 26 batch row (T-70, FR-26.4.8).
    #: ⚠ The two have SEPARATE caps: a 50,000-row batch would otherwise evict every live event
    #: under PROBE_MAX_EVENTS_PER_PROBE, and an operator's monitoring history would be replaced by
    #: a labelling run's. The default `live` is true of every row it lands on: no batch API
    #: existed before this column.
    origin: Mapped[str] = mapped_column(
        String(8), nullable=False, default="live", server_default="live"
    )
    #: The batch and its 1-based input line, for `origin='batch'`; NULL for live events.
    batch_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    batch_line: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    #: The conversation this verdict belongs to and its place in it (Feature 36). NULL = not
    #: recorded: nothing was armed when sessions began, a judge call, a batch row, or every row
    #: written before migration 029. SET NULL on a session delete that keeps its events, which then
    #: keep `turn_index`.
    session_id: Mapped[Optional[str]] = mapped_column(
        String(24), ForeignKey("probe_sessions.id", ondelete="SET NULL"), nullable=True
    )
    turn_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- the result contract (Feature 038, migration 032; FR-38.8, FR-38.10, FR-38.11) ------
    #: THE stored `mi.probe.result/v1` object, as recorded, WITHOUT `source_event_id` (the id is
    #: this row's own; `probe_result.recorded_from_row` injects it). Every column below is a
    #: projection of it, written in the same statement (T-S1-10).
    result: Mapped[dict[str, Any]] = mapped_column(JSONVariant, nullable=False)
    #: UUIDv7 minted at finalization (UUIDv5 from the row's own fields for migrated rows).
    result_id: Mapped[str] = mapped_column(String(36), nullable=False)
    trace_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    span_id: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    #: When the result was FINALIZED — not the insert time, which is later on the detached record
    #: path. `created_at` for migrated rows, flagged by `event_time_source = 'inserted'`.
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_time_source: Mapped[str] = mapped_column(
        String(9), nullable=False, default="finalized", server_default="finalized"
    )
    #: `completed`, `skipped`, `failed` or `interrupted`.
    outcome: Mapped[str] = mapped_column(String(12), nullable=False)
    #: A code from `probe_reasons.REASONS` (kept equal to `not_scored_reason` for the life of v1).
    reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        String(12), nullable=False, default="final", server_default="final"
    )
    persistence: Mapped[str] = mapped_column(
        String(14), nullable=False, default="persisted", server_default="persisted"
    )
    detector_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    detector_digest_source: Mapped[str] = mapped_column(
        String(8), nullable=False, default="unknown", server_default="unknown"
    )
    identity_algorithm: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    decision_digest: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    decision_revision: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    #: True for a row that existed before migration 032 and was put into contract form by it.
    migrated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_false()
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    probe: Mapped["Probe"] = relationship("Probe", back_populates="events")

    __table_args__ = (
        Index("ix_probe_events_probe_created", "probe_id", "created_at"),
        Index("ix_probe_events_request_id", "request_id"),
        Index("ix_probe_events_probe_origin_created", "probe_id", "origin", "created_at"),
        Index("ix_probe_events_session_turn", "session_id", "turn_index"),
        # Feature 038 (migration 032): the result's id is unique; trace, time, outcome and
        # detector are the filters a reader joins by (FR-38.11, D38.6).
        Index("uq_probe_events_result_id", "result_id", unique=True),
        Index("ix_probe_events_trace_id", "trace_id"),
        Index("ix_probe_events_event_time", "event_time"),
        Index("ix_probe_events_outcome", "outcome"),
        Index("ix_probe_events_detector_digest", "detector_digest"),
        # A batch row re-run after a crash (its chunk was never recorded) must not record a
        # second event for the same (probe, line, window): FR-26.4.8 / FTDD TD12.
        Index(
            "uq_probe_events_batch_line",
            "probe_id", "batch_id", "batch_line", "window",
            unique=True,
            postgresql_where=text("batch_id IS NOT NULL"),
            sqlite_where=text("batch_id IS NOT NULL"),
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        if not self.scored:
            return f"<ProbeEvent {self.id} {self.probe_id} not_scored={self.not_scored_reason!r}>"
        return f"<ProbeEvent {self.id} {self.probe_id} score={self.score} verdict={self.verdict}>"
