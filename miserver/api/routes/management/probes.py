"""`/api/probes` — import, arm, inspect (FR-24.1, 24.2, 24.8, 24.9).

Shaped like `routes/management/sensing.py`: an `APIRouter` with a prefix, the `ApiResponse`
envelope, and `Annotated` query parameters.

⚠ **THE EVENT DETAIL ROUTE IS THE ONLY PLACE CONTEXT TEXT IS SERVED.** The list route and the
socket both omit `context_text` / `context_token_ids` — they are the decoded window around a
firing position, which is user content. A reviewer asks for one event and gets its context; a
dashboard subscribing to everything does not get a feed of prompts.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Body, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from miserver.api.approval_gate import (
    actor_label,
    executing_actor,
    gated_responses,
    requires_approval_when_agent,
)
from miserver.api.dependencies import (
    DbSession,
    InferenceServiceDep,
    ProbeArmingDep,
    ProbeEventRepo,
    ProbeEventServiceDep,
    ProbeHubServiceDep,
    ProbeRepo,
    ProbeServiceDep,
)
from miserver.api.schemas.common import ApiResponse, PageResponse
from miserver.api.schemas.probe import Decision
from miserver.api.schemas.probe_scoring import ProbeScoreRequest
from miserver.services.probe_event_service import event_summary
from miserver.core import next_tools
from miserver.core.errors import ProbeNotFoundError
from miserver.core.probe_evidence import probe_rung_language, probe_rung_next_step
from miserver.core.probe_labels import (
    behaviour_of,
    concept_of,
    label_mapping_of,
    source_probe_id_of,
)
from miserver.core.config import settings
from miserver.api.routes.management._bounded_body import (
    JSON_OBJECT_BODY,
    OCTET_STREAM_BODY,
    read_counted_json,
)
from miserver.services import approval_facts, barrier_steer_arming, probe_head_ceiling
from miserver.ml import probe_architectures
from miserver.api.schemas.barrier_steer import (
    BarrierSteerArmOutcome,
    BarrierSteerCaptures,
    BarrierSteerDisarmOutcome,
    BarrierSteeringStatus,
    BarrierSteerPreview,
)
from miserver.services.probe_arm_bridge import (
    build_parity_forward,
    build_probe_encoder,
    loaded_identity,
)
from miserver.services.probe_arming import armed_probe_from_row, verified_head_tensors
from miserver.api.schemas.cluster import HubDefinitionRef, HubRepoInfo
from miserver.api.schemas.common import PageOf
from miserver.api.schemas.probe_answers import (  # 044: ProbeIdentityDetail moved here
    ProbeIdentityDetail,
    ProbeListItem,
    BehaviourArmOutcome,
    BehaviourDisarmOutcome,
    BehaviourOverview,
    BehaviourVerdictView,
    ParityDetails,
    ProbeDeleted,
    ProbeEventsCleared,
    ProbeScoreResults,
    ProbeStatus,
    ProbeSummary,
    RecalibrationOutcome,
    RecordedProbeEvent,
    RecordedProbeEventDetail,
    RecordedRuleEvent,
    RuleSignalAttachmentView,
)

router = APIRouter(prefix="/api/probes", tags=["probes"])

#: A behaviour key, as the definition contract and the result contract spell it.
BEHAVIOUR_KEY = r"^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]$"


class ProbeHubImportRequest(BaseModel):
    """One definition from a Hub repo. Shaped like `HubImportRequest` for clusters."""

    repo_id: str = Field(..., min_length=3, max_length=200)
    filename: str = Field(..., min_length=1, max_length=300)
    revision: str | None = None
    on_conflict: Literal["rename", "fail"] = "rename"


class ProbeArmRequest(BaseModel):
    """⚠ `acknowledge_below_rung2` is the OPERATOR's acknowledgement, stored separately from the
    one inside the definition. The person who exported a weak probe and the person arming it on
    live traffic are not necessarily the same, and only the second is choosing to monitor with it.
    """

    acknowledge_below_rung2: bool = False
    reason: str = Field("", max_length=500)
    #: WHICH WINDOWS THIS PROBE REPORTS — `all`, `prompt`, `response`, `last_user`. `None` means
    #: `all`, `prompt` and `response`, plus `last_user` only when the definition carries a bar for
    #: it (`probe_arming.resolve_windows`); an explicit `[]` means the probe's own scope alone, which is what it
    #: did before windows existed. `last_user` (2026-10-04) is the newest user message alone.
    #:
    #: ⚠ THIS IS NOT THE PROBE'S SCOPE AND DOES NOT CHANGE IT. `scope` is identity: what the
    #: probe was trained on and what its threshold was cut under. A probe whose contract scope is
    #: `prompt` or `response` is still refused at arm time on reproducibility grounds. This
    #: chooses which slices of a request the same weights are READ over, because the prompt says
    #: something about the user and the response says something about the model, and a mean over
    #: both answers neither.
    windows: Optional[list[str]] = None


class BehaviourArmRequest(BaseModel):
    """`POST /api/probes/behaviours/{key}/arm` (039 FR-39.2, FR-39.6).

    `version` narrows to one behaviour version — and `null` means THE UNCATALOGUED VERSION, so its
    absence and an explicit `null` are different requests (`model_fields_set` tells them apart).
    `probe_ids` narrows to a subset of the behaviour's probes; one of another key is refused.
    `dry_run` runs every gate for every probe and arms nothing.
    """

    model_config = ConfigDict(extra="forbid")

    acknowledge_below_rung2: bool = False
    reason: str = Field("", max_length=500)
    windows: Optional[list[str]] = None
    version: Optional[int] = Field(None, ge=1)
    probe_ids: Optional[list[str]] = Field(None, min_length=1, max_length=256)
    dry_run: bool = False


class BehaviourDisarmRequest(BaseModel):
    """`POST /api/probes/behaviours/{key}/disarm` (FR-39.3). Narrowing as for arming.

    `reason` is the operator's note, logged as its length only; the row records `operator`, as a
    single-probe disarm does (it is VARCHAR(64), and a free sentence is not a reason code)."""

    model_config = ConfigDict(extra="forbid")

    version: Optional[int] = Field(None, ge=1)
    probe_ids: Optional[list[str]] = Field(None, min_length=1, max_length=256)
    reason: str = Field("", max_length=500)


def _version_arg(request: BaseModel) -> Any:
    """`UNSET` when the body did not name a version; else the value, `None` included."""
    from miserver.services import probe_selection

    return request.version if "version" in request.model_fields_set else probe_selection.UNSET


class ProbeRecalibrationRequest(BaseModel):
    """A RE-CUT BAR, AND NOTHING ELSE.

    ⚠ `extra="forbid"` IS THE DOCTRINAL BOUNDARY, EXPRESSED AS A TYPE. `on_conflict=replace` is
    refused on import because overwriting a definition in place would change the DETECTOR
    underneath a running monitor. Moving a bar is not that — the event row already records the
    threshold each verdict was judged against — but the distinction only holds if this route is
    INCAPABLE of carrying a detector. A route that accepted `head`, `read`, `scope`, `basis` or
    `aggregation` and ignored them would be one review away from honouring them.

    `decision` is the contract's own `Decision` model, not a second schema: it is `extra="allow"`
    (inherited from `_Contract`), so a newer miWorkbench can add `decision.*` fields and they survive
    the round trip, while the envelope around it is closed. Additive inside the bar, closed
    outside it.
    """

    model_config = ConfigDict(extra="forbid")

    decision: Decision
    #: WHICH PROBE THE PRODUCER RE-CUT, compared against `definition.provenance.probe_id`.
    mistudio_probe_id: str = Field(min_length=1, max_length=64)
    #: WHICH FIT. Compared when both sides carry one — the same probe id from a different fit is
    #: a different detector.
    mistudio_run_id: Optional[str] = Field(None, max_length=64)
    #: The producer's identity for this cut, recorded verbatim against the revision.
    calibration_id: Optional[str] = Field(None, max_length=64)
    #: 038 R-039 (D38.28): miWorkbench's `mistudio.probe-identity/1` digest of THIS decision. Verified
    #: against the decision this call stores; a mismatch is `PROBE_IDENTITY_MISMATCH` (409) and
    #: nothing is written. miWorkbench's tool sends it only when this OpenAPI advertises it.
    decision_digest: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    #: miWorkbench's revision of the decision; stored as `decision_revision` (NULL when not sent).
    decision_revision: Optional[int] = Field(None, ge=1)
    #: Why the bar moved. The operator's question on seeing a changed number is "who, and why",
    #: and `threshold_history` is the only place that can answer.
    reason: str = Field("", max_length=500)


#: What a probe with no stored result reads as. Zero, never absent: the list route always answers.
NO_RESULTS: dict[str, Any] = {"results_total": 0, "results_fired": 0, "last_result_at": None}


def _derived_from(definition: Any) -> dict[str, Any] | None:
    """`provenance.derived_from` of a stored definition, verbatim, or None (043 FR-043.18)."""
    provenance = (definition or {}).get("provenance") if isinstance(definition, dict) else None
    derived = provenance.get("derived_from") if isinstance(provenance, dict) else None
    return derived if isinstance(derived, dict) else None


def _probe_summary(probe: Any, totals: dict[str, Any] | None = None) -> dict[str, Any]:
    """One probe as the UI and the MCP tools read it.

    `totals` — this probe's entry from `ProbeEventRepository.totals_by_probe` — is passed by the
    list and get routes, which add `results_total`, `results_fired` and `last_result_at`
    (operator 2026-10-29: the tile showed no count until opened). Routes that answer with one
    probe after a change (import, arm, disarm) omit them rather than send a guess.
    """
    from miserver.services.probe_arming import (
        length_bands_from_definition,
        window_thresholds_from_definition,
    )

    summary = {
        "id": probe.id,
        "name": probe.name,
        "hf_id": probe.hf_id,
        "layer": probe.layer,
        # How many layers the model has, as the definition recorded it, so a tile can say
        # "layer 4 of 16" (operator 2026-10-29). The row already stores it for the arm-time check.
        "n_layers": probe.n_layers,
        "rule": probe.rule,
        # ⚠ THE RULE'S PARAMETERS, e.g. `{"window": 32}`. Two `rolling_mean_max` probes at one
        # layer differ ONLY here, and without it their tiles read identically (operator,
        # 2026-10-04). Read from the same field arming reads (`aggregation.params`).
        "rule_params": ((probe.definition or {}).get("aggregation") or {}).get("params") or {},
        # Each window's OWN bar (`decision.windows`), and how many length bands refine the bar
        # over the probe's own scope — the tile states which tokens a probe reads and at what bar.
        "window_thresholds": window_thresholds_from_definition(probe.definition),
        "length_band_count": len(length_bands_from_definition(probe.definition)),
        "scope": probe.scope,
        "basis": probe.basis,
        "streamable": probe.streamable,
        "threshold": probe.threshold,
        "target_fpr": probe.target_fpr,
        # ⚠ THE ROW'S REVISION, NOT THE REGISTRY'S. This is a row serialiser; consulting the
        # live registry here would put the reconciliation in two places, and `status()` already
        # owns that boundary and reports disagreement rather than hiding it. A reader comparing
        # an event's revision to this one learns "the bar has since moved", which is true of the
        # stored bar whether or not a refresh landed.
        "threshold_revision": int(getattr(probe, "threshold_revision", 1) or 1),
        "rung": probe.rung,
        # ⚠ Rendered server-side from the shared vocabulary, never derived by a client from the
        # number. miServer and miWorkbench must describe the same probe with the same words.
        "rung_language": probe_rung_language(probe.rung),
        "next_step": probe_rung_next_step(probe.rung),
        # ⚠ WHAT IT WAS FITTED ON. The tile used to carry the read point and nothing else, so a
        # list of probes said where each one reads and never what it detects. `label_mapping` is
        # sent RAW — the client names both sides of the boundary, and formatting it here would
        # put a presentation decision on the wire where nothing could check it against the
        # corpus. `concept` is miWorkbench's own sentence, carried through rather than recomposed.
        "concept": concept_of(probe.definition),
        # Feature 36 (D18, D23): the behaviour this probe monitors, as the definition states it.
        # `None` = the definition names none; the session timeline then groups by probe name.
        "behaviour": behaviour_of(probe.definition),
        # 043 FR-043.18 (TD43-6): the lineage of a probe weight-space programming derived from
        # another — parent, patch, provider and the verdict that admitted it — so the operator sees it
        # BEFORE arming. Read from the RAW stored definition (the source of truth), not the mirror;
        # `None` for a plain probe.
        "derived_from": _derived_from(probe.definition),
        # 036 FR-36.14 (coordinator addition): the PRODUCER's id for this probe
        # (`definition.provenance.probe_id`), so miWorkbench can match its catalogue and spot-check
        # probes to this one. `None` when the definition records none.
        "source_probe_id": source_probe_id_of(probe.definition),
        "label_mapping": label_mapping_of(probe.definition),
        # The precision the probe was fitted at, as the definition STATES it; None = the
        # definition predates the field (it was float16, but the document does not say so).
        "load_dtype": ((probe.definition or {}).get("model") or {}).get("load_dtype"),
        # 055 FR-055.22: the head's architecture and its weights file (row columns; v1 defaults for an unsaved row).
        "definition_kind": getattr(probe, "definition_kind", None) or "mistudio.probe-definition/v1",
        "architecture_type": getattr(probe, "architecture_type", None) or "linear",
        # Operator 2026-12-29 (suite: miDataworks and miAssist filter on it): the same head type under the name every
        # consumer filters by. "linear" for a row with none recorded is exact, not a guess: migration 051 gave every
        # earlier row `linear`, and a v1 definition IS a linear head (`head_from_block`).
        "architecture": getattr(probe, "architecture_type", None) or "linear",
        "capabilities": getattr(probe, "capabilities", None),
        "parameter_count": getattr(probe, "parameter_count", None),
        "head_sha256": getattr(probe, "head_sha256", None),
        "head_bytes": getattr(probe, "head_bytes", None),
        "head_state": getattr(probe, "head_state", None) or "ready",
        # 055 debt (2026-12-28): why a Hub import left it awaiting its weights file; null otherwise.
        "head_refusal": getattr(probe, "head_refusal", None),
        # 056 (amendment 2026-12-28): a steerable barrier's steer-parity sidecar; all null when none is named.
        "steer_parity_sha256": getattr(probe, "steer_parity_sha256", None),
        "steer_parity_bytes": getattr(probe, "steer_parity_bytes", None),
        "steer_parity_state": getattr(probe, "steer_parity_state", None),
        "steer_parity_refusal": getattr(probe, "steer_parity_refusal", None),
        "armed": probe.armed,
        "paused_reason": probe.paused_reason,
        "parity": probe.parity,
        "created_at": probe.created_at,
    }
    if totals is not None:
        summary.update(totals)
    return summary


#: ⚠ Deliberately the SERVICE's serialiser, not a copy. The socket and this route feed the same
#: UI list, and when each built its own dict the socket's lacked `id` and `created_at`.
_event_summary = event_summary


# ── import ────────────────────────────────────────────────────────────────────


@router.post(
    "/import", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeSummary],
                     "description": "The imported probe, without result totals (it has none yet)"}},
    openapi_extra=JSON_OBJECT_BODY,
)
async def import_probe(
    request: Request,
    service: ProbeServiceDep,
    on_conflict: Annotated[str, Query(pattern="^(rename|fail)$")] = "rename",
) -> ApiResponse:
    """Import a definition from a request body.

    `on_conflict` is `rename|fail`, matching circuits and clusters. There is deliberately no
    `replace`: overwriting a definition in place while its probe is ARMED would change the
    detector underneath a running monitor while every event kept the same `probe_id`.

    MOVING A BAR IS NOT REPLACING A DETECTOR.
    A probe definition carries two kinds of fact. The DETECTOR is everything that determines what
    number the probe produces: `head.weights`, `bias`, `norm_mean`, `norm_std`, `attention_query`,
    `read.layer`, `read.hook_point`, `scope`, `basis`, the `sae` block and its `feature_indices`,
    `aggregation.rule` and its `params`, `model`, and the `evidence` that says what the number is
    evidence of. The BAR is everything that determines only where that number is cut:
    `decision.threshold`, `target_fpr`, `realised_fpr`, `threshold_source`, `calibration`,
    `windows` and `length_bands`.

    `replace` was refused because it replaces the first kind, and the objection above stands exactly
    as written. It turns on a specific property of `probe_events`: the row records a `score` whose
    MEANING comes from the detector, and nothing on the row records which detector produced it.
    Change the weights and event #1's `score = 2.9` and event #900's `score = 2.9` are measurements
    of different quantities under one id, with nothing to tell them apart.

    A moved bar is not that, for one concrete reason: the event row ALREADY records the bar it was
    judged against, per verdict, at judgement time — including the length-band override — and nothing
    joins an event back to `probes.threshold`. After a re-cut, event #1 still says it was judged at
    2.8786 and event #900 says 2.4011; both are true and both remain comparable, because the score
    beneath each was produced by the same weights at the same layer under the same scope with the
    same rule. The score is the measurement; the bar is the line drawn across it.

    THE RULE: a probe's identity is everything that determines its SCORE; its bar is everything that
    only determines the CUT. The first may never change in place under a probe id. The second may,
    through `POST /api/probes/{probe_id}/recalibrate`, which is `extra="forbid"` and therefore
    structurally incapable of carrying a detector, refuses any cut it cannot match to
    `provenance.probe_id`, never stores the incoming object as the definition, and refuses a
    threshold with no budget and no named source. `on_conflict` remains `rename|fail`.
    """
    # 055 FR-055.7a, DEBT-055-a: counted BEFORE it is parsed, against the definition bound (review F2:
    # PROBE_DEFINITION_MAX_BYTES, never the model-derived head ceiling); the v1 2 MB cap is then applied by the service
    # with today's code and details keys.
    payload, raw_bytes = await read_counted_json(
        request, probe_head_ceiling.definition_bound(), setting="PROBE_DEFINITION_MAX_BYTES")
    if not isinstance(payload, dict):
        from miserver.core.errors import ValidationError

        raise ValidationError("A probe definition is a JSON object", details={"code": "VALIDATION_ERROR"})
    probe = await service.import_definition(
        payload, raw_bytes=raw_bytes, on_conflict=on_conflict, origin="file"
    )
    answer = _probe_summary(probe)
    # 055 FR-055.5/FR-055.22: a v2 import's size facts, and where its weights file goes while it waits.
    facts = getattr(service, "last_import_facts", None)
    if isinstance(facts, dict):
        answer["ceiling"] = facts.get("ceiling")
        answer["free_bytes"] = facts.get("free_bytes")
    _set_next(answer, probe.id)
    return ApiResponse.ok(answer)


def _weights_next(probe_id: str, head_bytes: Any, file: str = "weights") -> dict[str, Any]:
    """Where an awaited file goes next (`ProbeWeightsNext`): the weights file, or (056) the steer-parity sidecar."""
    query = "" if file == "weights" else f"?file={file}"
    return {"route": f"PUT /api/probes/{probe_id}/weights{query}", "tool": "miserver_upload_probe_weights",
            "bytes": head_bytes, "file": file}


def _set_next(answer: dict[str, Any], probe_id: str) -> None:
    """The import answer's `next`: the weights file while it is awaited, then (056, amendment 2026-12-28) the
    steer-parity sidecar while that is. One step at a time, in the order miWorkbench sends them."""
    if answer["head_state"] == "awaiting_weights":
        answer["next"] = _weights_next(probe_id, answer["head_bytes"])
    elif answer.get("steer_parity_state") == "awaiting_sidecar":
        answer["next"] = _weights_next(probe_id, answer["steer_parity_bytes"], "steer_parity")


# ── weights (055 FR-055.6, FTID §3.7a) ──────────────────────────────────────────


@router.put(
    "/{probe_id}/weights", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeSummary],
                     "description": "The probe, the file stored and verified (head_state ready; with "
                                    "`file=steer_parity`, steer_parity_state ready)"}},
    openapi_extra=OCTET_STREAM_BODY,
)
async def upload_weights(
    probe_id: str,
    request: Request,
    session: DbSession,
    file: Annotated[Literal["weights", "steer_parity"], Query(
        description="Which of the probe's files the body is: its weights file (`head.weights_file`, the default) or "
                    "a steerable barrier's steer-parity sidecar (`steering.parity_file`, 056)")] = "weights",
) -> ApiResponse:
    """Stream a v2 probe's weights file (or, `file=steer_parity`, its steer-parity sidecar) into the store
    (`application/octet-stream`, the safetensors file).

    Before a body byte is read: the probe declares that file (`PROBE_HEAD_NOT_EXPECTED`), a ready probe with the
    same digest answers at once, a `Content-Length` must be the declared size, the ceiling is resolved again
    (`PROBE_HEAD_CEILING_UNKNOWN`) and holds the declared weights, sidecar and definition bytes together
    (`PROBE_HEAD_TOO_LARGE`), and the store's volume has room (`INSUFFICIENT_STORAGE`). The body is then counted,
    hashed and written chunk by chunk; it is stopped one chunk past the declared size or the ceiling, and must hash
    to the declared SHA-256 with the header the declaration implies (the architecture's tensors; for the sidecar
    `case.{i}.h_prev|h_t|h_new`, float32 `[d_model]`). Memory holds one chunk at a time. The two files may arrive
    in either order; miWorkbench sends the weights file first.
    """
    if file == "steer_parity":
        return await _upload_steer_parity(probe_id, request, session)
    from miserver.core.errors import (
        ProbeHeadCeilingUnknownError,
        ProbeHeadNotExpectedError,
        ProbeHeadSizeMismatchError,
    )
    from miserver.ml.probe_weights_layout import expected
    from miserver.services.checkpoint_store import check_free_space
    from miserver.services.probe_head_store import get_probe_head_store

    from miserver.db.repositories.probe_repository import ProbeRepository

    repository = ProbeRepository(session)
    row = await repository.get(probe_id)
    if row is None:
        raise ProbeNotFoundError(f"No probe {probe_id}", details={"probe_id": probe_id})
    ref = ((row.definition or {}).get("head") or {}).get("weights_file")
    if not isinstance(ref, dict) or not row.head_sha256:
        raise ProbeHeadNotExpectedError(
            "This probe's definition carries its weights inline; there is no file to upload",
            details={"probe_id": probe_id, "definition_kind": row.definition_kind})
    declared = {"sha256": row.head_sha256, "bytes": int(row.head_bytes)}
    if row.head_state == "ready" and get_probe_head_store().has(row.head_sha256):
        return ApiResponse.ok(_answer_with_next(row))  # idempotent: the body is not read
    cl = request.headers.get("content-length")
    if cl is not None and cl.isdigit() and int(cl) != declared["bytes"]:
        raise ProbeHeadSizeMismatchError(
            f"Content-Length {cl} is not the declared {declared['bytes']} bytes",
            details={"reason": "content_length", "declared": declared["bytes"], "measured": int(cl)})
    model_block = (row.definition or {}).get("model")
    ceiling = await probe_head_ceiling.resolve(model_block, session)
    if ceiling is None:
        repo_id = (model_block or {}).get("hf_id")
        raise ProbeHeadCeilingUnknownError(
            f"No ceiling resolves for {repo_id!r}: download or load that model, or ask the operator to set "
            "PROBE_HEAD_MAX_BYTES",
            details={"repo_id": repo_id, "setting": "PROBE_HEAD_MAX_BYTES",
                     "fix": "Download or load the model the probe reads, then upload again."})
    # 056 (amendment 2026-12-28): the steer-parity sidecar counts in the probe's total like the weights file.
    definition_bytes = len(json.dumps(row.definition, separators=(",", ":")).encode("utf-8"))
    sidecar_bytes = int(getattr(row, "steer_parity_bytes", None) or 0)
    other_bytes = definition_bytes + sidecar_bytes
    _check_total(declared["bytes"], definition_bytes=definition_bytes,
                 other_file=("steer_parity_bytes", sidecar_bytes), ceiling=ceiling)
    check_free_space(settings.PROBE_HEADS_ROOT, declared["bytes"], factor=1.0,
                     next_tool=next_tools.DELETE_PROBE)
    layout = expected((row.definition or {}).get("architecture"), int(row.d_model))
    received = await get_probe_head_store().receive(
        request.stream(), declared=declared, layout=layout, ceiling=ceiling.bytes - other_bytes)
    await repository.mark_head_ready(probe_id, received.sha256)
    await session.refresh(row)
    return ApiResponse.ok(_answer_with_next(row))


def _answer_with_next(row: Any) -> dict[str, Any]:
    """An upload's answer: the summary, and `next` while a file is still awaited (056: the sidecar after the weights)."""
    answer = _probe_summary(row)
    _set_next(answer, row.id)
    return answer


def _check_total(declared: int, *, definition_bytes: int, other_file: tuple[str, int], ceiling: Any,
                 file: str = "weights") -> None:
    """The file being uploaded, the probe's other file (056: the weights file and the steer-parity sidecar count
    together) and its definition against the ceiling (`PROBE_HEAD_TOO_LARGE`)."""
    from miserver.core.errors import ProbeHeadTooLargeError

    other_name, other = other_file
    total = declared + definition_bytes + other
    if total <= ceiling.bytes:
        return
    raise ProbeHeadTooLargeError(
        f"the probe needs {total} bytes; the ceiling is {ceiling.bytes} ({ceiling.source})",
        details={"declared": declared, "definition_bytes": definition_bytes,
                 **({other_name: other} if other else {}), **({"file": file} if file != "weights" else {}),
                 "ceiling": ceiling.bytes, "ceiling_source": ceiling.source,
                 "setting": "PROBE_HEAD_MAX_BYTES",
                 "fix": "Export a smaller head, or ask the operator to set PROBE_HEAD_MAX_BYTES."})


async def _upload_steer_parity(probe_id: str, request: Request, session: Any) -> ApiResponse:
    """056 (amendment 2026-12-28): a steerable barrier's steer-parity sidecar into the head store, under the weights
    file's rules: declared by the definition (`steering.parity_file`), `Content-Length` the declared size, the probe's
    total within the ceiling, room on the volume, then streamed, counted, hashed and held to the declared
    `case.{i}.h_prev|h_t|h_new` layout before it is kept. `steer_parity_state` then reads `ready`; the parity check
    runs its cases (`barrier_steer_parity`)."""
    from miserver.core.errors import (
        ProbeHeadCeilingUnknownError,
        ProbeHeadNotExpectedError,
        ProbeHeadSizeMismatchError,
    )
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.ml.probe_weights_layout import steer_parity_layout
    from miserver.services.checkpoint_store import check_free_space
    from miserver.services.probe_head_store import get_probe_head_store

    repository = ProbeRepository(session)
    row = await repository.get(probe_id)
    if row is None:
        raise ProbeNotFoundError(f"No probe {probe_id}", details={"probe_id": probe_id})
    ref = ((row.definition or {}).get("steering") or {}).get("parity_file")
    if not isinstance(ref, dict) or not getattr(row, "steer_parity_sha256", None):
        raise ProbeHeadNotExpectedError(
            "This probe's definition names no steer-parity file; there is no sidecar to upload",
            details={"probe_id": probe_id, "file": "steer_parity", "architecture_type": row.architecture_type,
                     "fix": "Only a steerable barrier definition with a steering block names one."})
    declared = {"sha256": row.steer_parity_sha256, "bytes": int(row.steer_parity_bytes)}
    store = get_probe_head_store()
    if row.steer_parity_state == "ready" and store.has(row.steer_parity_sha256):
        return ApiResponse.ok(_answer_with_next(row))  # idempotent: the body is not read
    cl = request.headers.get("content-length")
    if cl is not None and cl.isdigit() and int(cl) != declared["bytes"]:
        raise ProbeHeadSizeMismatchError(
            f"Content-Length {cl} is not the declared {declared['bytes']} bytes of the steer-parity file",
            details={"reason": "content_length", "file": "steer_parity", "declared": declared["bytes"],
                     "measured": int(cl)})
    model_block = (row.definition or {}).get("model")
    ceiling = await probe_head_ceiling.resolve(model_block, session)
    if ceiling is None:
        repo_id = (model_block or {}).get("hf_id")
        raise ProbeHeadCeilingUnknownError(
            f"No ceiling resolves for {repo_id!r}: download or load that model, or ask the operator to set "
            "PROBE_HEAD_MAX_BYTES",
            details={"repo_id": repo_id, "setting": "PROBE_HEAD_MAX_BYTES", "file": "steer_parity",
                     "fix": "Download or load the model the probe reads, then upload again."})
    definition_bytes = len(json.dumps(row.definition, separators=(",", ":")).encode("utf-8"))
    other_bytes = definition_bytes + int(row.head_bytes or 0)
    _check_total(declared["bytes"], definition_bytes=definition_bytes,
                 other_file=("weights_bytes", int(row.head_bytes or 0)), ceiling=ceiling, file="steer_parity")
    check_free_space(settings.PROBE_HEADS_ROOT, declared["bytes"], factor=1.0,
                     next_tool=next_tools.DELETE_PROBE)
    layout = steer_parity_layout(ref.get("tensors") or [], int(row.d_model))
    received = await store.receive(request.stream(), declared=declared, layout=layout,
                                   ceiling=ceiling.bytes - other_bytes, file="steer_parity")
    await repository.mark_steer_parity_ready(probe_id, received.sha256)
    await session.refresh(row)
    return ApiResponse.ok(_answer_with_next(row))


# ── hub ───────────────────────────────────────────────────────────────────────
#
# Anonymous, read-only. The TTL cache and the circuit breaker are inherited from
# `ClusterHubService`, so a flapping Hub becomes `HUB_UNAVAILABLE` rather than a stalled request.


@router.get(
    "/hub/search", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[list[HubRepoInfo]],
                     "description": "Hub repos tagged as probe-definition packs (either tag)"}},
)
async def hub_search(
    hub: ProbeHubServiceDep,
    q: Annotated[Optional[str], Query(description="Free-text query")] = None,
    base_model: Annotated[Optional[str], Query(description="Filter by base model id")] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 30,
) -> ApiResponse:
    """Repos tagged `mistudio-probe-definition`."""
    return ApiResponse.ok(await hub.search(query=q, base_model=base_model, limit=limit))


@router.get(
    "/hub/{repo_id:path}/definitions", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[list[HubDefinitionRef]],
                     "description": "The repo's probe definitions (manifest, else loose files)"}},
)
async def hub_definitions(
    hub: ProbeHubServiceDep,
    repo_id: Annotated[str, Path(description="Hub repo id (org/name)")],
    revision: Annotated[Optional[str], Query()] = None,
) -> ApiResponse:
    """`manifest.jsonl` preferred, falling back to loose `*.probe.json` files."""
    return ApiResponse.ok(await hub.list_definitions(repo_id, revision=revision))


@router.post(
    "/hub/import", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeSummary],
                     "description": "The probe imported from the Hub, without result totals"}},
)
async def hub_import(
    request: ProbeHubImportRequest,
    hub: ProbeHubServiceDep,
    service: ProbeServiceDep,
) -> ApiResponse:
    """Fetch one definition and import it. `origin` records that it came from the Hub.

    055 FTASKS 3.7: the probe definition rule bounds the file (`ProbeHubService.max_definition_bytes`: the v1 cap, or
    the override when larger; not the cluster 1 MB), and a v2 definition's weights
    file is then fetched separately into the store (size and LFS SHA-256 checked before downloading). A weights
    failure leaves the probe `awaiting_weights`; the operator can retry or upload the file directly."""
    _definition, raw_payload, _hub_ref = await hub.fetch_definition(
        request.repo_id, request.filename, revision=request.revision
    )
    probe = await service.import_definition(
        raw_payload,
        raw_bytes=len(json.dumps(raw_payload).encode("utf-8")),
        on_conflict=request.on_conflict,
        origin="hub",
    )
    if getattr(probe, "head_state", "ready") == "awaiting_weights":
        await _fetch_hub_weights(hub, service.repository.session, probe, request)
    if getattr(probe, "steer_parity_state", None) == "awaiting_sidecar" and probe.head_state == "ready":
        await _fetch_hub_steer_parity(hub, service.repository.session, probe, request)
    answer = _probe_summary(probe)
    # 055 debt (2026-12-28): the answer says where the file goes, and `head_refusal` why it is not there yet.
    _set_next(answer, probe.id)
    return ApiResponse.ok(answer)


async def _fetch_hub_weights(hub: Any, session: Any, probe: Any, request: ProbeHubImportRequest) -> None:
    """Fetch the weights of a probe just imported from the Hub. On any refusal the probe stays awaiting and the
    refusal (`{code, message, details}`) is kept on the row (`head_refusal`), so the answer and every later read
    say why (055 debt, 2026-12-28: it was only logged)."""
    import logging

    from miserver.core.errors import MiServerError
    from miserver.db.repositories.probe_repository import ProbeRepository

    log = logging.getLogger(__name__)
    repository = ProbeRepository(session)
    ceiling = await probe_head_ceiling.resolve((probe.definition or {}).get("model"), session)
    if ceiling is None:
        log.info("probe_hub_weights_deferred probe=%s reason=PROBE_HEAD_CEILING_UNKNOWN", probe.id)
        await repository.record_head_refusal(probe.id, {
            "code": "PROBE_HEAD_CEILING_UNKNOWN",
            "message": "No head ceiling resolves for the probe's model, so its weights file was not fetched",
            "details": {"fix": "Download or load that model, or ask the operator to set PROBE_HEAD_MAX_BYTES, "
                               "then upload the weights file", "setting": "PROBE_HEAD_MAX_BYTES"}})
        await session.refresh(probe)
        return
    try:
        received = await hub.fetch_weights(
            request.repo_id, request.filename, revision=request.revision, definition=probe.definition,
            d_model=int(probe.d_model), ceiling_bytes=ceiling.bytes,
            definition_bytes=len(json.dumps(probe.definition, separators=(",", ":")).encode("utf-8")))
    except MiServerError as exc:
        log.info("probe_hub_weights_refused probe=%s reason=%s", probe.id, exc.code)
        await repository.record_head_refusal(probe.id, {
            "code": exc.code, "message": exc.message, "details": dict(exc.details or {})})
        await session.refresh(probe)
        return
    await repository.mark_head_ready(probe.id, received.sha256)
    await session.refresh(probe)


async def _fetch_hub_steer_parity(hub: Any, session: Any, probe: Any, request: ProbeHubImportRequest) -> None:
    """056 (amendment 2026-12-28): fetch a steerable barrier's steer-parity sidecar from the same repo, after its
    weights file. On a refusal the sidecar stays awaited and the refusal is kept (`steer_parity_refusal`)."""
    import logging

    from miserver.core.errors import MiServerError
    from miserver.db.repositories.probe_repository import ProbeRepository

    log = logging.getLogger(__name__)
    repository = ProbeRepository(session)
    ceiling = await probe_head_ceiling.resolve((probe.definition or {}).get("model"), session)
    if ceiling is None:  # the weights fetch needed one a moment ago; a race with an unload
        await repository.record_steer_parity_refusal(probe.id, {
            "code": "PROBE_HEAD_CEILING_UNKNOWN",
            "message": "No head ceiling resolves for the probe's model, so its steer-parity file was not fetched",
            "details": {"file": "steer_parity", "setting": "PROBE_HEAD_MAX_BYTES",
                        "fix": "Download or load that model, then upload the steer-parity file"}})
        await session.refresh(probe)
        return
    try:
        received = await hub.fetch_steer_parity(
            request.repo_id, request.filename, revision=request.revision, definition=probe.definition,
            d_model=int(probe.d_model), ceiling_bytes=ceiling.bytes,
            other_bytes=int(probe.head_bytes or 0)
            + len(json.dumps(probe.definition, separators=(",", ":")).encode("utf-8")))
    except MiServerError as exc:
        log.info("probe_hub_steer_parity_refused probe=%s reason=%s", probe.id, exc.code)
        await repository.record_steer_parity_refusal(probe.id, {
            "code": exc.code, "message": exc.message, "details": dict(exc.details or {})})
        await session.refresh(probe)
        return
    await repository.mark_steer_parity_ready(probe.id, received.sha256)
    await session.refresh(probe)


# ── list / get / delete ───────────────────────────────────────────────────────


@router.get(
    "", response_model=PageResponse,
    responses={200: {"model": PageOf[ProbeListItem],
                     "description": "One page of probes, each with its result totals"}},
)
async def list_probes(
    repository: ProbeRepo,
    events: ProbeEventRepo,
    armed: Annotated[Optional[bool], Query()] = None,
    behaviour: Annotated[Optional[str], Query(max_length=64)] = None,
    cursor: Annotated[Optional[str], Query(max_length=2048)] = None,
    limit: Annotated[Optional[int], Query(ge=1, le=1000)] = None,
    architecture: Annotated[Optional[str], Query(
        max_length=32, description="Head type: `all` (default), `linear`, `nonlinear` (every served type but "
        "linear) or one served type, e.g. `mlp`, `barrier_mlp`. Anything else is refused with the accepted list")] = None,
    hf_id: Annotated[Optional[str], Query(max_length=255, description="Only probes fitted on this model")] = None,
    layer: Annotated[Optional[int], Query(ge=0, description="Only probes reading this layer (0-based)")] = None,
) -> ApiResponse:
    """One page of imported probes, ordered by behaviour key (none last) then id, plus `next`.

    Operator 2026-12-29: `architecture`, `hf_id` and `layer` narrow the page server-side, as `armed` and `behaviour`
    do; the cursor is unchanged by them (the keyset order is the same), so keep the filters while following `next`.

    ⚠ 039 FR-39.15 — A DOCUMENTED CHANGE: with no paging parameter this returns the FIRST PAGE
    (`PROBE_LIST_PAGE_SIZE`, 200) and `meta.next`, not every probe; follow `next` until it is
    `null`. Each item's shape is unchanged. Keyset pages: every probe appears exactly once even
    while the catalogue changes between two reads.

    Each item also carries `results_total`, `results_fired` and `last_result_at` (2026-10-29),
    counted for the whole page in ONE grouped query.
    """
    from miserver.api.pagination import decode_cursor, encode_cursor, page_meta

    size = int(limit or settings.PROBE_LIST_PAGE_SIZE)
    after = decode_cursor("probes", cursor, arity=2)
    probes = await repository.page(armed=armed, behaviour=behaviour, after=after, limit=size + 1,
                                   architectures=probe_architectures.architecture_filter_types(architecture),
                                   hf_id=hf_id, layer=layer)
    more = len(probes) > size
    probes = probes[:size]
    next_cursor = (encode_cursor("probes", [probes[-1].behaviour_key, probes[-1].id])
                   if more else None)
    totals = await events.totals_by_probe([p.id for p in probes])
    return PageResponse.page(
        [_probe_summary(p, totals.get(p.id, NO_RESULTS)) for p in probes],
        page_meta(next_cursor, size),
    )


# ── behaviours (039 S1) ───────────────────────────────────────────────────────
#
# ⚠ DECLARED ABOVE `GET /{probe_id}`: a `GET /api/probes/behaviours` declared after it would be
# routed as probe id `behaviours` and answer PROBE_NOT_FOUND (`test_behaviour_routes.py` asserts
# 200 through the live app).


@router.get("/behaviours", response_model=PageResponse,
            responses={200: {"model": PageOf[BehaviourOverview],
                             "description": "One page of behaviours, ordered by key"}})
async def list_behaviours(
    session: DbSession,
    key: Annotated[Optional[str], Query(max_length=64, description="Key prefix")] = None,
    cursor: Annotated[Optional[str], Query(max_length=2048)] = None,
    limit: Annotated[Optional[int], Query(ge=1, le=1000)] = None,
) -> ApiResponse:
    """Every behaviour key with its probes per version, how many are armed (from the registry),
    the partial state ("partial: n of m armed"), "armed before unload / restart" and attached
    rule sets — paginated by key (FR-39.4, FR-39.5, FR-39.15)."""
    from miserver.api.pagination import page_meta
    from miserver.services import probe_behaviours

    size = int(limit or settings.PROBE_LIST_PAGE_SIZE)
    items, next_cursor = await probe_behaviours.list_behaviours(
        session, cursor=cursor, limit=size, key_prefix=key
    )
    return PageResponse.page(items, page_meta(next_cursor, size))


class RuleSignalAttachRequest(BaseModel):
    """`PUT /api/probes/behaviours/{key}/rule-signals` (039 FR-39.22)."""

    model_config = ConfigDict(extra="forbid")

    rule_set_ids: list[str] = Field(..., min_length=1, max_length=64)
    #: `{rule_set_id: [signal, ...]}` narrows a set to named signals; absent = every signal.
    signals: Optional[dict[str, list[str]]] = None
    reason: Optional[str] = Field(default=None, max_length=500)


@router.get("/behaviours/{key}/rule-signals", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[RuleSignalAttachmentView],
                             "description": "The attached rule sets and their history"}})
async def get_behaviour_rule_signals(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)], session: DbSession,
) -> ApiResponse:
    """The rule sets attached to one behaviour, and the attachment's history (FR-39.22)."""
    from miserver.services import rule_set_service

    return ApiResponse.ok(await rule_set_service.attachment_view(session, key))


@router.put("/behaviours/{key}/rule-signals", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[RuleSignalAttachmentView],
                             "description": "The attachment after the change"}})
async def set_behaviour_rule_signals(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)],
    request: RuleSignalAttachRequest,
    session: DbSession,
    http: Request,
) -> ApiResponse:
    """Attach rule sets to a behaviour, replacing its list. Each set must be keyed to this
    behaviour (`RULE_SET_BEHAVIOUR_MISMATCH`); a version lag is allowed and shown per result."""
    from miserver.services import rule_set_service

    return ApiResponse.ok(await rule_set_service.set_attachment(
        session, key, request.rule_set_ids, request.signals, by=actor_label(http),
        reason=request.reason))


@router.delete("/behaviours/{key}/rule-signals", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[RuleSignalAttachmentView],
                                "description": "The attachment after the clear (no rule sets)"}})
async def clear_behaviour_rule_signals(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)], session: DbSession, http: Request,
    reason: Annotated[Optional[str], Query(max_length=500)] = None,
) -> ApiResponse:
    from miserver.services import rule_set_service

    return ApiResponse.ok(await rule_set_service.clear_attachment(
        session, key, by=actor_label(http), reason=reason))


class BehaviourVerdictAttachRequest(BaseModel):
    """`PUT /api/probes/behaviours/{key}/verdict` (ENH-006 G19): a `mistudio.behaviour-verdict/v1`
    definition exported by miWorkbench (`export_behaviour_verdict`), and why."""

    model_config = ConfigDict(extra="forbid")

    definition: dict[str, Any]
    reason: Optional[str] = Field(default=None, max_length=500)


@router.get("/behaviours/{key}/verdict", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[BehaviourVerdictView],
                             "description": "The verdict definition, serving state, history"}})
async def get_behaviour_verdict(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)], session: DbSession,
) -> ApiResponse:
    """The behaviour's attached verdict definition, whether it is serving, what the attach found,
    and the attachment's history (G19)."""
    from miserver.services import behaviour_verdict_store

    return ApiResponse.ok(await behaviour_verdict_store.view(session, key))


@router.put("/behaviours/{key}/verdict", response_model=ApiResponse,
            responses={200: {"model": ApiResponse[BehaviourVerdictView],
                             "description": "The verdict view after the attach"}})
async def set_behaviour_verdict(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)],
    request: BehaviourVerdictAttachRequest,
    session: DbSession,
    http: Request,
) -> ApiResponse:
    """Attach (or replace) the behaviour's verdict definition. Refused unless the schema, the members
    digest and every combiner vector check, the ARMED probes are exactly the members (by detector
    digest), and a `rules_or_*` definition's rule set is attached. Serves at once on live traffic:
    one `kind: "behaviour"` result per window BESIDE the member results."""
    from miserver.services import behaviour_verdict_store

    return ApiResponse.ok(await behaviour_verdict_store.attach(
        session, key, request.definition, by=actor_label(http), reason=request.reason))


@router.delete("/behaviours/{key}/verdict", response_model=ApiResponse,
               responses={200: {"model": ApiResponse[BehaviourVerdictView],
                                "description": "The verdict view after the detach"}})
async def clear_behaviour_verdict(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)], session: DbSession, http: Request,
    reason: Annotated[Optional[str], Query(max_length=500)] = None,
) -> ApiResponse:
    """Detach the verdict definition: the behaviour's responses carry member results only again."""
    from miserver.services import behaviour_verdict_store

    return ApiResponse.ok(await behaviour_verdict_store.clear(session, key, by=actor_label(http), reason=reason))


@router.post("/behaviours/{key}/arm", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[BehaviourArmOutcome],
                              "description": "The set armed all or nothing, or a dry run"}})
async def arm_behaviour(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)],
    request: BehaviourArmRequest,
    session: DbSession,
    repository: ProbeRepo,
    arming: ProbeArmingDep,
    inference: InferenceServiceDep,
) -> ApiResponse:
    """Arm one behaviour's probes ALL OR NOTHING (FR-39.2, D14), or dry-run it (FR-39.6).

    One selector (`probe_selection.select_behaviour`) picks the members for the loaded model; each
    runs today's per-probe gates (`check`), and the count and cost gates run once over the whole
    set (`commit`). Members already armed are untouched; only the remainder is armed (FR-39.4). A
    refusal names every probe's gate outcome and `error.next`.
    """
    from miserver.services import probe_arm_bridge, probe_behaviours, probe_selection
    from miserver.services.probe_limits import effective_for_model, resident_model_id

    try:
        identity, model, tokenizer = await probe_arm_bridge.loaded_identity(session)
        limits = await effective_for_model(session, resident_model_id())
        # ⚠ 12.5a R1: the selection's own refusals (a probe id outside the behaviour, the
        # catalogue limit, no member for the loaded model) are refused arms before `arm_set`
        # too, so they sit inside this `try` as well.
        selection = await probe_selection.select_behaviour(
            repository, key, version=_version_arg(request), probe_ids=request.probe_ids,
            loaded=identity,
        )
        if not selection.probes:
            raise ProbeNotFoundError(
                f"No imported probe of behaviour {key!r} matches the loaded model",
                details={"behaviour": key, "skipped_identity": list(selection.skipped_identity)},
            )
    except Exception as exc:
        # 038 FR-38.20 (12.5a F3): refused before any member is armed (no model, an engine
        # with no hooks, nothing selectable), so ONE record naming the behaviour and no probe. A
        # dry run arms nothing and records nothing, as `arm_set`'s own dry-run refusals do.
        if not request.dry_run:
            from types import SimpleNamespace

            from miserver import telemetry

            telemetry.lifecycle_refused(SimpleNamespace(behaviour_key=key), "arm_refused", exc)
        raise
    outcome = await arming.arm_set(
        selection,
        limits=limits,
        model=model,
        dry_run=request.dry_run,
        loaded=identity,
        # Each probe's parity forward runs inside one admission slot, unsteered (FR-27.6f-g).
        executor=inference.run_model_work,
        tokenizer=tokenizer,
        acknowledge_below_rung2=request.acknowledge_below_rung2,
        reason=request.reason,
        windows=request.windows,
        forward_for=lambda probe: probe_arm_bridge.build_parity_forward(model, probe.layer),
        encoder_for=probe_arm_bridge.build_probe_encoder,
    )
    by_id = {p.id: p for p in selection.probes}
    summary = probe_behaviours.summarise(key, list(selection.probes))
    return ApiResponse.ok({
        **outcome,
        "armed": [_probe_summary(by_id[pid]) for pid in outcome.get("armed", [])],
        "set": summary["set"],
        # D83: no behaviour count; `max_behaviours` stays (null) for older readers.
        "limits": {"max_behaviours": None,
                   "source": limits.sources.get("max_behaviours"),
                   "budget": limits.budget(),
                   "budget_sources": {k: limits.sources.get(k) for k in ("decode", "prefill")},
                   "stale": limits.stale, "max_armed": limits.max_armed},
        "skipped_identity": list(selection.skipped_identity),
    })


@router.post("/behaviours/{key}/disarm", response_model=ApiResponse,
             responses={200: {"model": ApiResponse[BehaviourDisarmOutcome],
                              "description": "The probes disarmed and the behaviour after"}})
async def disarm_behaviour(
    key: Annotated[str, Path(pattern=BEHAVIOUR_KEY)],
    request: BehaviourDisarmRequest,
    repository: ProbeRepo,
    arming: ProbeArmingDep,
) -> ApiResponse:
    """Disarm every armed probe of the behaviour (FR-39.3). A layer hook another behaviour's armed
    probe still uses stays installed."""
    from miserver.services import probe_behaviours, probe_selection

    selection = await probe_selection.select_behaviour(
        repository, key, version=_version_arg(request), probe_ids=request.probe_ids,
    )
    disarmed = await arming.disarm_set(selection, reason="operator")
    return ApiResponse.ok({
        "behaviour": {"key": key, "version": selection.version},
        "disarmed": disarmed,
        "summary": probe_behaviours.summarise(key, list(selection.probes)),
    })


@router.get(
    "/status", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeStatus],
                     "description": "What every armed probe is doing, and why any is not scoring"}},
)
async def probe_status(service: ProbeEventServiceDep) -> ApiResponse:
    """What every armed probe is doing, and why any of them is not scoring."""
    return ApiResponse.ok(await service.status())


# ── barrier steering: reads (056 FR-056.43, FR-056.59) ─────────────────────────────────────────────────────────
# ⚠ DECLARED BEFORE `GET /{probe_id}`: a probe whose id is `steering` must not shadow them (route-order test).


@router.get(
    "/steering", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[BarrierSteeringStatus],
                     "description": "Barrier steering: the setting, the limits, each layer's composition, standing "
                                    "arms and recent disarms"}},
)
async def barrier_steering_status(session: DbSession) -> ApiResponse:
    """What is armed to steer, per layer, and what it costs (FR-056.42, FR-056.43)."""
    return ApiResponse.ok(await barrier_steer_arming.status(session))


#: FR-056.59: the most captures one read returns.
CAPTURES_MAX = 200


@router.get(
    "/steering/captures", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[BarrierSteerCaptures],
                     "description": "⚠ USER TEXT: captured steered requests (prompt, steered reply, violated "
                                    "positions), newest first"}},
)
async def barrier_steering_captures(
    session: DbSession,
    probe_id: Annotated[Optional[str], Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=CAPTURES_MAX)] = 50,
) -> ApiResponse:
    """⚠ THE ONLY READER OF CAPTURED TEXT (D38, FR-056.59), with the MCP tool that relays it. Off by default: rows
    exist only while the operator's capture settings are on."""
    from miserver.services import barrier_steer_capture

    captures = await barrier_steer_capture.list_captures(session, probe_id, limit)
    until = settings.BARRIER_STEER_CAPTURE_UNTIL
    return ApiResponse.ok({
        "captures": captures,
        "retention_days": int(settings.BARRIER_STEER_CAPTURE_RETENTION_DAYS),
        "capture_active": {"probe_ids": list(settings.BARRIER_STEER_CAPTURE_PROBE_IDS or []),
                           "until": until.isoformat() if until is not None else None},
    })


@router.get(
    "/events", response_model=PageResponse,
    responses={200: {"model": PageOf[RecordedProbeEvent | RecordedRuleEvent],
                     "description": "Recent probe and rule results, newest first, without context"}},
)
async def list_events(
    events: ProbeEventRepo,
    probe_id: Annotated[Optional[str], Query()] = None,
    request_id: Annotated[Optional[str], Query()] = None,
    session_id: Annotated[Optional[str], Query(max_length=24)] = None,
    since: Annotated[Optional[datetime], Query(description="ISO 8601")] = None,
    until: Annotated[Optional[datetime], Query(description="ISO 8601")] = None,
    verdict: Annotated[
        Optional[Literal["fired", "not_fired", "not_scored"]], Query()
    ] = None,
    window: Annotated[Optional[str], Query(max_length=16)] = None,
    origin: Annotated[Optional[str], Query(max_length=8)] = None,
    behaviour: Annotated[Optional[str], Query(max_length=64)] = None,
    score_min: Annotated[Optional[float], Query()] = None,
    score_max: Annotated[Optional[float], Query()] = None,
    result_id: Annotated[Optional[str], Query(max_length=36)] = None,
    trace_id: Annotated[Optional[str], Query(pattern=r"^[0-9a-f]{32}$")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0, description="DEPRECATED (039): use cursor")] = 0,
    cursor: Annotated[Optional[str], Query(max_length=2048)] = None,
    kind: Annotated[Optional[Literal["probe", "rule"]], Query()] = None,
    architecture: Annotated[Optional[str], Query(
        max_length=32, description="Only results of probes with this head type: `all` (default), `linear`, "
        "`nonlinear` or one served type. Any value but `all` leaves out rule results (they have no head) and results "
        "of deleted probes")] = None,
) -> ApiResponse:
    """Recent verdicts, newest first. **Without context text** — fetch one event for that.

    Operator 2026-12-29: `architecture` narrows to the results of probes with that head type (server-side, paged).

    Feature 36 (FR-36.6): filters by session, time, verdict, window, origin, behaviour and score.
    Feature 38 (FR-38.11): and by `result_id` (exactly one event) or `trace_id` (that request's
    events) — the join back from a header, a body field or an exported record.
    039 (FR-39.15): a keyset `cursor` and `meta.next`; `offset` is kept for one contract version.

    ⚠ 039 (FTID Discrepancy 7): each item's `behaviour` is the STORED result's — what was armed
    (038 FR-38.3). The route used to join today's definition per probe on every page, an N+1 that
    could also rewrite what an old event said; it now reads nothing but the page.
    """
    from miserver.api.pagination import decode_cursor, encode_cursor, page_meta

    # 039 S2 (FR-39.23, FTDD §5.2): probe events and rule results in ONE ordered union,
    # `created_at DESC, kind, id DESC`, one keyset `[created_at, kind, id]` over both tables.
    # Each table keeps its own two-value keyset: after a probe row at t, rule rows at t still
    # follow (`kind` sorts probe first); after a rule row at t, no probe row at t does.
    from miserver.db.repositories.rule_set_repository import RuleSetRepository
    from miserver.services.probe_event_service import rule_summary

    after = decode_cursor("events", cursor, arity=3)
    probe_after = rule_before = None
    if after is not None:
        moment, last_kind, last_id = str(after[0]), str(after[1]), int(after[2])
        probe_after = [moment, last_id] if last_kind == "probe" else [moment, 0]
        rule_before = [moment, last_id] if last_kind == "rule" else [moment, 2**62]
    architectures = probe_architectures.architecture_filter_types(architecture)
    want_rules = (kind != "probe" and probe_id is None and score_min is None and score_max is None
                  and architectures is None)
    probe_rows = [] if kind == "rule" else await events.list_events(
        probe_id=probe_id, request_id=request_id, session_id=session_id, since=since,
        until=until, verdict=verdict, window=window, origin=origin, behaviour=behaviour,
        score_min=score_min, score_max=score_max, result_id=result_id, trace_id=trace_id,
        limit=limit + 1, offset=offset if after is None else 0, after=probe_after,
        architectures=architectures,
    )
    rule_rows = [] if not want_rules else await RuleSetRepository(events.session).results_page(
        request_id=request_id, session_id=session_id, since=since, until=until,
        verdict=verdict, window=window, origin=origin, behaviour=behaviour,
        result_id=result_id, trace_id=trace_id, before=rule_before, limit=limit + 1,
    )

    def _order(item: tuple[str, Any]) -> tuple[float, str, int]:
        kind_, row = item
        moment = row.created_at.timestamp() if row.created_at is not None else 0.0
        return (-moment, kind_, -int(row.id))

    merged = sorted([("probe", r) for r in probe_rows] + [("rule", r) for r in rule_rows],
                    key=_order)
    more = len(merged) > limit
    merged = merged[:limit]
    next_cursor = (encode_cursor("events", [merged[-1][1].created_at.isoformat(), merged[-1][0],
                                            merged[-1][1].id])
                   if more and merged else None)
    items = [_event_summary(r) if k == "probe" else rule_summary(r) for k, r in merged]
    return PageResponse.page(items, page_meta(next_cursor, limit))


@router.get(
    "/events/{event_id}", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[RecordedProbeEventDetail],
                     "description": "One probe event with its decoded context window"}},
)
async def get_event(event_id: int, events: ProbeEventRepo) -> ApiResponse:
    """One event, WITH its decoded context window.

    This is the only route that serves it, and it is a deliberate, per-event request rather than
    anything a dashboard receives by subscribing.
    """
    event = await events.get(event_id)
    if event is None:
        raise ProbeNotFoundError(f"No probe event {event_id}")
    detail = _event_summary(event)
    detail["context_text"] = event.context_text
    detail["context_token_ids"] = event.context_token_ids
    return ApiResponse.ok(detail)


@router.delete(
    "/events", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeEventsCleared],
                     "description": "How many probe events were removed"}},
)
async def clear_events(
    events: ProbeEventRepo, probe_id: Annotated[Optional[str], Query()] = None
) -> ApiResponse:
    removed = await events.clear(probe_id)
    return ApiResponse.ok({"removed": removed})


@router.post(
    "/score", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeScoreResults],
                     "description": "Each input scored by the imported probes; nothing is stored"}},
)
async def score_probes(
    request: ProbeScoreRequest,
    session: DbSession,
    repository: ProbeRepo,
    inference: InferenceServiceDep,
) -> ApiResponse:
    """Score stored inputs with imported probes — armed or not — and persist NOTHING.

    Feature 27 (FR-27.4 – FR-27.7). No `probe_events` row, no runtime request context, no change
    to the armed set or to any stored parity report. Each input runs in its own admission slot,
    unsteered (`InferenceService.run_model_work`). The probe is built, scored and decided by the
    same code live serving uses, so offline equals live.

    ⚠ NOT a generation endpoint: it carries no `X-miLLM-Steering` header (X-09). Its forward
    always runs with every SAE suppressed (T-73).
    """
    from miserver.services.probe_scoring import ProbeScoringService

    return ApiResponse.ok(
        await ProbeScoringService(repository, inference).score(request, session)
    )


@router.get(
    "/{probe_id}", response_model=None,
    responses={200: {"model": ApiResponse[ProbeIdentityDetail],
                     "description": "The probe, its definition and its identity digests"}},
)
async def get_probe(probe_id: str, repository: ProbeRepo, events: ProbeEventRepo) -> ApiResponse:
    probe = await repository.get(probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}")
    totals = await events.totals_by_probe([probe.id])
    detail = _probe_summary(probe, totals.get(probe.id, NO_RESULTS))
    detail["definition"] = probe.definition
    # 038 FR-38.7: the identity, under the suite's names. Read from the row (the stored digests);
    # results carry the ARMED probe's copy (`ProbeDescriptor`).
    detail.update({
        "detector_digest": getattr(probe, "detector_digest", None),
        "detector_digest_source": getattr(probe, "detector_digest_source", None) or "unknown",
        "identity_algorithm": getattr(probe, "identity_algorithm", None),
        "decision_digest": getattr(probe, "decision_digest", None),
        "decision_revision": getattr(probe, "decision_revision", None),
        "threshold_revision": int(getattr(probe, "threshold_revision", 1) or 1),
    })
    return ApiResponse.ok(detail)


@router.delete(
    "/{probe_id}", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeDeleted],
                     "description": "The id of the deleted probe"}},
)
async def delete_probe(probe_id: str, service: ProbeServiceDep) -> ApiResponse:
    """Delete a probe and its events. Refused while armed."""
    deleted = await service.delete(probe_id)
    if not deleted:
        raise ProbeNotFoundError(f"No probe {probe_id}")
    return ApiResponse.ok({"deleted": probe_id})


# ── arm / disarm ──────────────────────────────────────────────────────────────


@router.post(
    "/{probe_id}/arm", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeSummary],
                     "description": "The armed probe, without result totals"}},
)
async def arm_probe(
    probe_id: str,
    request: ProbeArmRequest,
    session: DbSession,
    repository: ProbeRepo,
    arming: ProbeArmingDep,
    inference: InferenceServiceDep,
) -> ApiResponse:
    """Run the gates and arm the probe if they all pass — a set of one (039: `check` + `commit`).

    ⚠ **THE ONLY CALLER OF `ProbeArmingService.arm`.** Every gate — identity, the evidence rung,
    scope, parity, cost, and the behaviour and probe limits — is reachable through this route (and,
    for a whole behaviour, `POST /behaviours/{key}/arm`), and
    `tests/unit/api/test_probe_route_surface.py` goes red if its registration is removed.

    A refusal is an error in the envelope naming which gate refused and why; the gates run in the
    order they are cheapest to fail, so a wrong-model probe never costs a forward pass.
    """
    probe = await repository.get(probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}")

    from miserver import telemetry
    # Per-model limits (operator 2026-10-21): the RESIDENT model's count backstop and budgets.
    from miserver.services.probe_limits import effective_for_model, resident_model_id

    try:
        identity, model, tokenizer = await loaded_identity(session)
        limits = await effective_for_model(session, resident_model_id())
        forward = build_parity_forward(model, probe.layer)
        encoder = await build_probe_encoder(probe)
    except Exception as exc:
        # ⚠ 038 FR-38.20 (12.5a F3): a refusal BEFORE `arming.arm` (no model, an engine with no
        # hooks — `PROBE_HOOK_UNSUPPORTED`) is a refused arm too; `arm` emits only its own gates'.
        telemetry.lifecycle_refused(probe, "arm_refused", exc)
        raise
    await arming.arm(  # the ArmedProbe is not used: the row carries what the response reads
        probe,
        model=model,
        loaded=identity,
        forward=forward,
        # The parity forward runs inside one admission slot, unsteered (FR-27.6f-g, T-73).
        executor=inference.run_model_work,
        tokenizer=tokenizer,
        acknowledge_below_rung2=request.acknowledge_below_rung2,
        reason=request.reason,
        encoder=encoder,
        windows=request.windows,
        limits=limits,
    )
    # ⚠ `armed` is an `ArmedProbe`, which has NO `basis` — the basis lives on the row. This read
    # `armed.basis` and raised AttributeError AFTER the probe was already armed and hooked, so
    # the operator saw INTERNAL_ERROR for an operation that had fully succeeded. A response
    # serialiser that can fail after the side effect is worse than one that fails before it.
    detail = _probe_summary(probe)
    detail["armed"] = True
    detail["parity"] = probe.parity
    return ApiResponse.ok(detail)


@router.post(
    "/{probe_id}/parity", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ParityDetails],
                     "description": "The parity report, also stored on the probe"}},
)
async def check_parity(
    probe_id: str,
    session: DbSession,
    repository: ProbeRepo,
    inference: InferenceServiceDep,
) -> ApiResponse:
    """Re-run parity without arming, and store the report.

    Useful after a model reload: the same definition against a differently-loaded model is the
    case parity exists to catch, and an operator should be able to ask before arming.
    """
    from miserver.services.probe_parity import ProbeParityEngine

    probe = await repository.get(probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}")

    from miserver import telemetry
    from miserver.services.probe_parity import model_summary
    from miserver.services.resident_identity import served_weights

    try:
        # The identity is not CHECKED here (that is arming's gate), but its precision is reported
        # with the result, so a failed parity names its likely cause.
        identity, model, tokenizer = await loaded_identity(session)
        # `windows=[]` — the probe's own scope alone. Parity compares against miWorkbench's recorded
        # scores, which were computed under that scope; other windows would be work with no
        # reader.
        armed = armed_probe_from_row(probe, encoder=await build_probe_encoder(probe), windows=[],
                                     tensors=await verified_head_tensors(probe))
        tolerance = max(
            float((probe.definition.get("test_vectors") or {}).get("tolerance", 0.0) or 0.0),
            settings.PROBE_PARITY_TOLERANCE,
        )
        forward = build_parity_forward(model, probe.layer)
        # ⚠ INSIDE ONE ADMISSION SLOT, UNSTEERED (FR-27.6e, T-73). This ran the engine directly:
        # no slot, so a parity forward could run beside a generation on the same model, and no
        # suppression, so a profile steering an earlier layer moved the residual being compared
        # against miWorkbench's recorded scores.
        from miserver.services import barrier_steer_parity

        # 056 review r2 (R2-3): the base epoch read in the forward's own slot (`at_epoch`), not after it.
        epoch, report = await inference.run_model_work(barrier_steer_parity.at_epoch(lambda: ProbeParityEngine(
            forward).run(
            armed, probe.definition, tolerance=tolerance, tokenizer=tokenizer,
            loaded_dtype=identity.dtype,
            loaded_quantization=identity.quantization,
            # 043 FR-043.5: the weights fact read HERE, inside the slot the parity forward runs in.
            model=model_summary(identity, weights=served_weights()),
        )))
    except Exception as exc:
        # ⚠ 038 FR-38.20 (12.5a F3): a parity check refused before it ran (no model, an engine
        # with no hooks — `PROBE_HOOK_UNSUPPORTED`) or failed while running is a record too.
        telemetry.lifecycle_refused(probe, "parity", exc)
        raise
    # 056 (FR-056.5 gate 8): the stored verdict names the base epoch it was measured at; steering requires the current.
    # Amendment 2026-12-28: a steerable barrier's steer-parity cases run through the served rule in the same check.
    from miserver.services import barrier_steer_parity

    record = await barrier_steer_parity.stamp(probe, report.as_details(), model=model,
                                              executor=inference.run_model_work, epoch=epoch)
    await repository.update(probe, parity=record)
    # 038 FR-38.20: the stand-alone parity check is a lifecycle step too (arm-time parity emits
    # from the arming service).
    telemetry.emit_lifecycle(probe, "parity", outcome="ok" if report.passed else "refused",
                             code=None if report.passed else "PROBE_PARITY_FAILED")
    # The stored record: the report, its base epoch and (a steerable barrier) `steer_parity`.
    return ApiResponse.ok(record)


@router.post(
    "/{probe_id}/recalibrate", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[RecalibrationOutcome],
                     "description": "The moved bar and which windows gained or lost their own"}},
)
async def recalibrate_probe(
    probe_id: str,
    request: ProbeRecalibrationRequest,
    repository: ProbeRepo,
) -> ApiResponse:
    """Move this probe's decision bar in place, without touching its detector.

    ⚠ **THIS IS NOT `on_conflict=replace` BY ANOTHER NAME, AND THE DIFFERENCE IS LOAD-BEARING.**
    `replace` is refused on import because overwriting a definition in place would change the
    detector underneath a running monitor while every event kept the same `probe_id` — the history
    would describe two detectors as one. That objection turns on `probe_events.score` having no
    record of which detector produced it. A bar is different: the event row ALREADY records the
    threshold each verdict was judged against, so after a re-cut both the old and the new events
    remain true and remain comparable, because the score beneath each came from the same weights
    at the same layer under the same scope with the same rule.

    The rule: a probe's identity is everything that determines its SCORE; its bar is everything
    that only determines the CUT. The first may never change in place under a probe id. The second
    may. `ProbeRecalibrationRequest` is `extra="forbid"`, so this route cannot carry the first.

    Why a route rather than disarm -> delete -> import: that path assigns a new `probe_id`, renames
    the row, leaves a monitoring gap, and **cascade-deletes every `probe_event`** — the entire
    verdict history of the monitor, to change one number. Parity is also unaffected: it compares
    per-token and combined scores and never reads `fires` or `threshold`, so a moved bar needs no
    re-verification of the weights.

    Refusals, each before any write: 404 unknown probe · 422 any field outside the bar
    (`extra="forbid"`) · 409 the cut names a different probe or run, or the stored definition
    records no provenance to compare · 409 a threshold with no budget and no source · 409 a
    per-window or per-length entry the runtime's own parser would discard · 409
    `PROBE_IDENTITY_MISMATCH` a sent `decision_digest` that is not the stored decision's own.

    An ARMED probe's live runtime shape is refreshed in the same call, because a database write
    alone would change nothing that is served — `ArmedProbe` is resolved once at arm time and held
    in process memory. `registry_updated` says whether that happened, and `stale_armed` reports a
    row claiming armed with no live entry rather than quietly reconciling it.
    """
    from miserver.services.probe_recalibration import (
        ProbeRecalibrationRefused,
        ProbeRecalibrationService,
    )

    probe = await repository.get(probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}")

    service = ProbeRecalibrationService(repository)
    try:
        outcome = await service.recalibrate(
            probe,
            # `by_alias=True` because the contract's wire names are what a definition carries, and
            # the stored definition must keep speaking the contract rather than python field names.
            decision=request.decision.model_dump(by_alias=True, exclude_none=False),
            mistudio_probe_id=request.mistudio_probe_id,
            mistudio_run_id=request.mistudio_run_id,
            calibration_id=request.calibration_id,
            reason=request.reason,
            decision_digest=request.decision_digest,
            decision_revision=request.decision_revision,
        )
    except ProbeRecalibrationRefused as refusal:
        # Mapped to the envelope's own error classes, so a refusal is distinguishable by CODE
        # rather than by reading prose — by `as_error`, the one mapping the lifecycle record
        # uses too (12.5a F5).
        raise refusal.as_error() from refusal
    return ApiResponse.ok(outcome)


@router.post(
    "/{probe_id}/disarm", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[ProbeSummary],
                     "description": "The disarmed probe, without result totals"}},
)
async def disarm_probe(
    probe_id: str, repository: ProbeRepo, arming: ProbeArmingDep
) -> ApiResponse:
    probe = await repository.get(probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}")
    await arming.disarm(probe, reason="operator")
    return ApiResponse.ok(_probe_summary(probe))


# ── barrier steering: arm / disarm (056 FR-056.4–.9, FR-056.28) ────────────────────────────────────────────────


@router.get(
    "/{probe_id}/steer/preview", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[BarrierSteerPreview],
                     "description": "The gates' verdict and the approval card's facts, read-only"}},
)
async def preview_barrier_steering(
    probe_id: str, session: DbSession,
    alpha: Annotated[Optional[float], Query(gt=0, le=1)] = None,
) -> ApiResponse:
    """FR-056.7: gates 1–10 and the describer. A refusal is in the answer (the dialog disables Confirm); the facts
    carry `confirm_token`, which the operator's arm sends back (D35)."""
    return ApiResponse.ok(await barrier_steer_arming.preview(session, probe_id, alpha))


@router.post(
    "/{probe_id}/steer", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[BarrierSteerArmOutcome],
                     "description": "The barrier armed to steer (or unchanged at the same alpha)"},
               **gated_responses(BarrierSteerArmOutcome)},
)
@requires_approval_when_agent("barrier_steer_arm", describe=approval_facts.barrier_steer_arm,
                              secret=("confirm_token",))
async def arm_barrier_steering(
    probe_id: str,
    session: DbSession,
    alpha: Annotated[Optional[float], Body(embed=True)] = None,
    confirm_token: Annotated[Optional[str], Body(embed=True, max_length=64)] = None,
) -> ApiResponse:
    """Arm a barrier probe to steer (FR-056.4). The operator's call needs the confirm dialog's `confirm_token` (D35:
    the confirm IS the approval; recorded `decided_by: operator`); an agent's call files `barrier_steer_arm` with
    `{probe_id, alpha}` and answers 202; the approved replay re-runs every gate."""
    from miserver.core.errors import ValidationError

    running = executing_actor()
    if running is not None and running.origin == "agent":
        by, approval_id, decided_by = "agent", running.approval_id, running.approval_id
    else:
        expected = (await barrier_steer_arming.preview(session, probe_id, alpha))
        if expected["refusal"] is None and confirm_token != expected["confirm_token"]:
            raise ValidationError(
                "Arming to steer needs the confirm dialog's token: open the arm dialog, read the facts, confirm.",
                details={"field": "confirm_token", "probe_id": probe_id,
                         "fix": "Read GET /api/probes/{probe_id}/steer/preview and send its confirm_token; a "
                                "changed fact needs a fresh preview.",
                         "next": next_tools.PREVIEW_BARRIER_STEERING},
                next_tool=next_tools.PREVIEW_BARRIER_STEERING)
        by, approval_id, decided_by = "operator", None, "operator"
    outcome = await barrier_steer_arming.arm(session, probe_id, alpha, by=by, approval_id=approval_id,
                                             decided_by=decided_by)
    return ApiResponse.ok({**outcome, "decided_by": decided_by})


@router.post(
    "/{probe_id}/steer/disarm", response_model=ApiResponse,
    responses={200: {"model": ApiResponse[BarrierSteerDisarmOutcome],
                     "description": "Whether a steering barrier was disarmed"},
               **gated_responses(BarrierSteerDisarmOutcome)},
)
@requires_approval_when_agent("barrier_steer_disarm", describe=approval_facts.barrier_steer_disarm)
async def disarm_barrier_steering(probe_id: str, session: DbSession) -> ApiResponse:
    """Disarm a steering barrier (FR-056.28): the operator's call at once (`operator`); an agent's waits for the
    operator (`barrier_steer_disarm`, `{probe_id}`) and is recorded `agent_approved`. Unarmed: `changed: false`."""
    running = executing_actor()
    reason = "agent_approved" if running is not None and running.origin == "agent" else "operator"
    async with barrier_steer_arming._inference().hold_admission():
        outcome = await barrier_steer_arming.disarm(session, probe_id, reason)
    return ApiResponse.ok(outcome)
