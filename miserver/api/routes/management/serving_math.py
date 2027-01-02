"""The served math and what to re-run after it changed (ENH-018 049 FR-049.25, .26; FTDD section 5).

- `GET /api/serving-math`: the fix version, the served conventions (by miWorkbench 057's registered names), the
  threshold sources and the encode rules. MCP `miserver_get_serving_math` is planned (miWorkbench 057-D adds it,
  FR-057.47); miServer registers no such tool.
- `GET /api/serving-math/rerun`: per stored kind, the rows computed before the fix (count and up to 200 ids), the SAE
  rows that now refuse with their reason, and the clusters and circuits whose served values change or now refuse.
  MCP `miserver_list_rerun_items` is planned (miWorkbench 057-D); not registered yet. `batch_activations` counts only
  the batches whose stored results carry SAE activations.

CPU only, read only, no approval.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from miserver.api.dependencies import DbSession
from miserver.api.schemas.common import ApiResponse

router = APIRouter(prefix="/api/serving-math", tags=["serving-math"])

#: Ids listed per kind; the count is always whole.
IDS_CAP = 200
#: The old clamp: a value beyond it was served clamped before 049.
OLD_RANGE = 200.0


class ServingMath(BaseModel):
    fix_version: str = Field(description="`049.1`")
    conventions: dict[str, Any] = Field(description="The served conventions by 057's registered names")
    thresholds: list[dict[str, Any]] = Field(description="Each threshold with its value and source")
    encode_rules: list[dict[str, Optional[str]]] = Field(description="Each served (architecture, activation) rule")


class RerunKind(BaseModel):
    kind: str
    label: str = Field(description="The 'computed before' text a row of this kind carries")
    count: int
    ids: list[Any]
    truncated: bool
    next: dict[str, str] = Field(description="Where to re-run it: `{ui, tool}`")


class RefusedSae(BaseModel):
    sae_id: str
    reason: str


class SteeringChanged(BaseModel):
    id: str
    kind: str = Field(description="`cluster` or `circuit`")
    max_abs: float = Field(description="Largest |strength| x intensity_range[1] in the stored document")
    max_servable_intensity: Optional[float]
    outcome: str = Field(description="`served_differently` (was clamped at 200) or `now_refused` (beyond 300)")


class RerunList(BaseModel):
    fix_version: str
    kinds: list[RerunKind]
    refused_saes: list[RefusedSae]
    steering_changed: list[SteeringChanged]


@router.get("", response_model=ApiResponse[ServingMath], summary="The served math and its sources")
async def get_serving_math() -> ApiResponse:
    from miserver.core import serving_math, threshold_sources
    from miserver.core.served_conventions import conventions
    from miserver.ml.sae_encode import ENCODE_RULES

    rules = [{"architecture": arch, "activation_fn": fn, "rule": rule}
             for (arch, fn), rule in sorted(ENCODE_RULES.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))]
    return ApiResponse.ok(ServingMath(fix_version=serving_math.FIX_VERSION, conventions=conventions(),
                                      thresholds=threshold_sources.all_entries(), encode_rules=rules))


async def _kind(db: Any, kind: str, model: Any) -> RerunKind:
    from miserver.core import serving_math

    current = serving_math.version_for(kind)
    # A row stamped with an earlier version of its kind was computed before it too (`KIND_VERSION`).
    where = model.serving_math_version.is_(None) | (model.serving_math_version != current)
    count = int((await db.execute(select(func.count()).select_from(model).where(where))).scalar_one())
    ids = list((await db.execute(select(model.id).where(where).order_by(model.id).limit(IDS_CAP))).scalars())
    return RerunKind(kind=kind, label=serving_math.label(kind), count=count, ids=ids, truncated=count > len(ids),
                     next=serving_math.KIND_RERUN[kind])


def _line_has_activations(line: Any) -> bool:
    """One stored batch result line (`{custom_id, response: {body: {..., millm: {sae_activations}}}}`) carries SAE
    activations."""
    body = ((line or {}).get("response") or {}).get("body") if isinstance(line, dict) else None
    ext = body.get("millm") if isinstance(body, dict) else None
    return isinstance(ext, dict) and ext.get("sae_activations") is not None


def _output_has_activations(path: Any) -> bool:
    import json

    try:
        with open(path, "rb") as fh:
            for raw in fh:
                if b"sae_activations" in raw and _line_has_activations(json.loads(raw)):
                    return True
    except (OSError, ValueError):
        return False
    return False


async def _batch_kind(db: Any) -> RerunKind:
    """049-C review F4: `batch_activations` counts only the pre-049 batches whose STORED results carry SAE
    activations (a row not yet finalised, or a line of the output file still on disk). A batch that never asked
    for activations stores no number the encode fix changes."""
    from miserver.core import serving_math
    from miserver.db.models.batch import Batch, BatchFile, BatchRow
    from miserver.services.batch.files import get_file_store

    store = get_file_store()
    ids: list[str] = []
    batches = (await db.execute(select(Batch.id, Batch.output_file_id)
                                .where(Batch.serving_math_version.is_(None)).order_by(Batch.id))).all()
    for bid, output_id in batches:
        rows = (await db.execute(select(BatchRow.result).where(BatchRow.batch_id == bid))).scalars()
        found = any(_line_has_activations(r) for r in rows)
        if not found and output_id is not None:
            path = (await db.execute(select(BatchFile.storage_path).where(
                BatchFile.id == output_id, BatchFile.deleted_at.is_(None)))).scalar_one_or_none()
            if path is not None:
                try:
                    found = _output_has_activations(store.absolute(path))
                except ValueError:
                    found = False
        if found:
            ids.append(bid)
    return RerunKind(kind="batch_activations", label=serving_math.label("batch_activations"), count=len(ids),
                     ids=ids[:IDS_CAP], truncated=len(ids) > IDS_CAP,
                     next=serving_math.KIND_RERUN["batch_activations"])


def _steering_change(row_id: str, kind: str, meta: Any) -> Optional[SteeringChanged]:
    from miserver.core import document_versions as dv
    from miserver.core.steering_range import STEERING_RANGE, document_intensity_hi, max_intensity

    if not isinstance(meta, dict):
        return None
    try:
        spec = dv.reader_for(meta)
        strengths = [abs(s) for s in dv.effective_strengths(meta, spec)]
    except Exception:  # noqa: BLE001 - a stored document this build cannot read is the import's concern
        return None
    if not strengths:
        return None
    body = meta.get("definition") if spec.kind == dv.STEERING_KIND else meta
    hi = document_intensity_hi(body if isinstance(body, dict) else {})
    worst = max(strengths) * hi
    if worst <= OLD_RANGE:
        return None
    return SteeringChanged(id=row_id, kind=kind, max_abs=worst, max_servable_intensity=max_intensity(strengths),
                           outcome="now_refused" if worst > STEERING_RANGE else "served_differently")


def _refused_saes(rows: list[Any]) -> list[RefusedSae]:
    from miserver.ml.sae_encode import SaeEncodeUnsupported
    from miserver.ml.sae_loader import SAELoader

    loader, out = SAELoader(), []
    for sae_id, cache_path in rows:
        try:
            loader.encode_params_for(cache_path)
        except SaeEncodeUnsupported as exc:
            out.append(RefusedSae(sae_id=sae_id, reason=exc.reason))
        except Exception:  # noqa: BLE001 - a missing or unreadable cache is not an encode refusal
            continue
    return out


@router.get("/rerun", response_model=ApiResponse[RerunList], summary="Stored numbers computed before the fix")
async def get_rerun_list(db: DbSession) -> ApiResponse:
    from miserver.core import serving_math
    from miserver.db.models.circuit import Circuit
    from miserver.db.models.circuit_edge_sensing_event import CircuitEdgeSensingEvent
    from miserver.db.models.jlens_watchlist import JLensWatchEvent
    from miserver.db.models.probe import ProbeEvent
    from miserver.db.models.profile import Profile
    from miserver.db.models.sae import SAE
    from miserver.db.models.sensing_event import SensingEvent

    kinds = [await _kind(db, "sensing_event", SensingEvent),
             await _kind(db, "circuit_edge_event", CircuitEdgeSensingEvent),
             await _kind(db, "watch_event", JLensWatchEvent),
             await _kind(db, "probe_event", ProbeEvent),
             await _batch_kind(db)]
    changed: list[SteeringChanged] = []
    for pid, meta in (await db.execute(select(Profile.id, Profile.cluster_meta)
                                       .where(Profile.source_kind == "cluster"))).all():
        item = _steering_change(pid, "cluster", meta)
        if item is not None:
            changed.append(item)
    for cid, meta in (await db.execute(select(Circuit.id, Circuit.circuit_meta))).all():
        item = _steering_change(cid, "circuit", meta)
        if item is not None:
            changed.append(item)
    sae_rows = (await db.execute(select(SAE.id, SAE.cache_path))).all()
    return ApiResponse.ok(RerunList(fix_version=serving_math.FIX_VERSION, kinds=kinds,
                                    refused_saes=_refused_saes(list(sae_rows)), steering_changed=changed))
