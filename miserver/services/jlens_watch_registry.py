"""The watchlist scoring-definition registry and the strict import (ENH-016 047, FR-047.2, FR-047.3; FTID §3.3).

A watchlist is scored by a DEFINITION chosen by id from a closed, versioned registry in code. v1 holds one entry,
used verbatim from miWorkbench 051 (FR-051.7, TQ1; reconciliation of 2026-12-09, R8 and R8-final):

    ``jlens.concept_minus_mean_control_logit/1``: per position and watched layer, the concept token's RAW lens logit
    (no final norm, first token piece, float32) minus the mean of the control tokens' raw lens logits, then the mean
    over the watchlist's layers. The definition is per position; a window's score is the entry's
    ``window_aggregation`` (``mean`` or ``max``) over the window's positions.

The kernel that computes it is ``jlens_watch_kernel``; this module only decides whether an entry CAN be scored as
miWorkbench scored it and stores it. Import is CPU bookkeeping: no lens is needed, nothing is armed.

Refusals, in order (each names its fields by their 051 names, never Pydantic's locations):
1. ``WATCHLIST_UNSCORABLE`` with ``details.missing``: every absent field, all at once. A bare
   ``mistudio.jspace-watchlist/v1`` document (no scoring block) names the whole block, ``window_aggregation`` included
   (there is no calibration to default it from); a block that omits only ``window_aggregation`` reads ``mean``.
2. ``WATCHLIST_DEFINITION_UNKNOWN``: the id is not in ``DEFINITIONS``.
3. ``WATCHLIST_UNSCORABLE`` with ``details.unsupported``: an aggregation the definition does not admit, a calibration
   scope or test-vector window that is not a window name.
4. ``WATCHLIST_UNSCORABLE`` with ``details.mismatch``: ``window_aggregation`` differs from
   ``calibration.window_aggregation`` (the thresholds were cut on scores aggregated the other way; M53).
5. ``VALIDATION_ERROR``: a field present with the wrong type (Pydantic, ``details.errors``).
6. ``WATCHLIST_UNSCORABLE`` with ``details.invalid``: duplicate concept indices or layers, an empty or negative piece
   id list, a test vector naming a concept the entry does not hold, layers the imported lens has not fitted.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from typing import Any, Optional

import structlog
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select

from miserver.api.schemas.jlens_handoff import WATCH_WINDOW_NAMES, WatchlistEntry
from miserver.api.schemas.jspace import WATCHLIST_KIND
from miserver.core.config import settings
from miserver.core.errors import (
    ValidationError,
    WatchlistConflictError,
    WatchlistDefinitionUnknownError,
    WatchlistNotFoundError,
    WatchlistUnscorableError,
)

logger = structlog.get_logger()

#: Longest name `on_conflict=rename` will try before giving up (as probe import).
MAX_NAME_DEDUPE_ATTEMPTS = 50


@dataclass(frozen=True)
class Definition:
    """One scoring definition. Every field that changes the number a watchlist produces is stated here, so a change
    to the arithmetic is a new id (``/2``), never an edit under the same id."""

    id: str
    version: int
    #: Subtract the mean of the control tokens' logits (needs ``control_set.token_ids``).
    uses_controls: bool
    #: Apply the model's final norm to ``J_L · h`` before the unembedding rows. ``False`` for ``/1`` (R8, PD-051-9).
    final_norm: bool
    #: Which piece of a multi-piece token is read.
    token_rule: str
    #: ENH-018 049 (FR-049.18): the unembedding bias is never added (miWorkbench 057's field). The only value.
    unembedding_bias: str
    #: The window aggregations an entry may carry (PD-047-2). Applied as carried, never hard-wired.
    admitted_aggregations: frozenset[str]
    formula: str


REFERENCE_DEFINITION_ID = "jlens.concept_minus_mean_control_logit/1"

DEFINITIONS: dict[str, Definition] = {
    REFERENCE_DEFINITION_ID: Definition(
        id=REFERENCE_DEFINITION_ID,
        version=1,
        uses_controls=True,
        final_norm=False,
        token_rule="first_piece",
        unembedding_bias="excluded",
        admitted_aggregations=frozenset({"mean", "max"}),
        formula=(
            "per position and watched layer: the concept token's raw lens logit (no final norm, first token piece, "
            "float32, no unembedding bias) minus the mean of the control tokens' raw lens logits; then the mean over the watchlist's "
            "layers. A window's score is the entry's window_aggregation (mean or max) over the window's positions."
        ),
    ),
}

DEFAULT_WINDOW_AGGREGATION = "mean"


def lookup(definition_id: Any) -> Definition:
    """The registry entry for ``definition_id``, or ``WATCHLIST_DEFINITION_UNKNOWN`` naming it."""
    definition = DEFINITIONS.get(definition_id) if isinstance(definition_id, str) else None
    if definition is None:
        raise WatchlistDefinitionUnknownError(
            "The watchlist names a scoring definition miServer does not hold; it cannot be scored as miWorkbench "
            "scored it.",
            details={"definition_id": definition_id, "known": sorted(DEFINITIONS)},
        )
    return definition


def canonical_sha256(obj: Any) -> str:
    """SHA-256 over canonical JSON: sorted keys, no spaces, UTF-8 (FTID §3.3)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_watchlist_id() -> str:
    """``jw_<12 hex>`` (IC-047-3)."""
    return "jw_" + secrets.token_hex(6)


# --- the missing-field walk (FR-047.2) ----------------------------------------------------------------------------


def _absent(container: Any, key: str) -> bool:
    return not isinstance(container, dict) or container.get(key) is None


def _split(body: dict[str, Any]) -> tuple[Any, Any, bool]:
    """``(document, scoring, bare)``: a bare ``mistudio.jspace-watchlist/v1`` document is its own document."""
    if body.get("kind") == WATCHLIST_KIND:
        return body, None, True
    scoring = body.get("scoring")
    return body.get("document"), scoring, scoring is None


def missing_fields(body: dict[str, Any]) -> list[str]:
    """Every field FR-047.2 requires that the body lacks, by its handoff name (a null counts as absent)."""
    document, scoring, bare = _split(body)
    missing: list[str] = []
    if document is None:
        missing.append("document")
    block = scoring if isinstance(scoring, dict) else {}
    definition = DEFINITIONS.get(block.get("definition_id")) if isinstance(block.get("definition_id"), str) else None
    if _absent(block, "definition_id"):
        missing.append("definition_id")
    if bare:
        # No block and so no calibration to default it from: the producer must say which aggregation its thresholds
        # were cut on.
        missing.append("window_aggregation")
    lens = block.get("lens")
    for key in ("slug", "lens_sha256", "shipped_lens_sha256"):
        if _absent(lens, key):
            missing.append(f"lens.{key}")
    if _absent(block, "layers"):
        missing.append("layers")
    # A definition that is unknown or unnamed is read as needing controls: the refusal must not under-report.
    if (definition is None or definition.uses_controls) and _absent(block.get("control_set"), "token_ids"):
        missing.append("control_set.token_ids")
    concepts = block.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        missing.append("concepts")
    else:
        for i, concept in enumerate(concepts):
            for key in ("concept_index", "token_ids", "threshold"):
                if _absent(concept, key):
                    missing.append(f"concepts[{i}].{key}")
    calibration = block.get("calibration")
    if calibration is None:
        missing.append("calibration")
    if _absent(calibration, "scope"):
        missing.append("calibration.scope")
    test_vectors = block.get("test_vectors")
    if test_vectors is None:
        missing.append("test_vectors")
    if _absent(test_vectors, "tolerance"):
        missing.append("test_vectors.tolerance")
    return missing


@dataclass(frozen=True)
class ValidatedEntry:
    entry: WatchlistEntry
    definition: Definition
    window_aggregation: str


def validate_entry(body: Any) -> ValidatedEntry:
    """Refuse, in the module docstring's order, anything that cannot be scored exactly as miWorkbench scored it."""
    if not isinstance(body, dict):
        raise ValidationError("A watchlist import is one JSON object: a handoff watchlist entry.",
                              details={"type": type(body).__name__})
    missing = missing_fields(body)
    if missing:
        raise WatchlistUnscorableError(
            "The watchlist cannot be scored as miWorkbench scored it: fields are missing. A bare watchlist document "
            "is not enough; import the entry from a miWorkbench J-Lens handoff (its scoring block).",
            details={"missing": missing},
        )
    block = body["scoring"]
    definition = lookup(block["definition_id"])

    aggregation = block.get("window_aggregation")
    aggregation = DEFAULT_WINDOW_AGGREGATION if aggregation is None else aggregation
    calibration = block["calibration"]
    calibrated_as = calibration.get("window_aggregation")
    calibrated_as = DEFAULT_WINDOW_AGGREGATION if calibrated_as is None else calibrated_as
    unsupported: list[str] = []
    if aggregation not in definition.admitted_aggregations:
        unsupported.append("window_aggregation")
    if calibrated_as not in definition.admitted_aggregations:
        unsupported.append("calibration.window_aggregation")
    if calibration.get("scope") not in WATCH_WINDOW_NAMES:
        unsupported.append("calibration.scope")
    vectors = (block.get("test_vectors") or {}).get("vectors")
    if isinstance(vectors, list):
        for i, vector in enumerate(vectors):
            if isinstance(vector, dict) and vector.get("window", "all") not in WATCH_WINDOW_NAMES:
                unsupported.append(f"test_vectors.vectors[{i}].window")
    if unsupported:
        raise WatchlistUnscorableError(
            "The watchlist carries a value the scoring definition does not admit.",
            details={"unsupported": unsupported, "definition_id": definition.id,
                     "admitted_aggregations": sorted(definition.admitted_aggregations),
                     "window_names": list(WATCH_WINDOW_NAMES)},
        )
    if aggregation != calibrated_as:
        raise WatchlistUnscorableError(
            "The watchlist's window aggregation differs from the one its thresholds were calibrated with.",
            details={"mismatch": ["window_aggregation", "calibration.window_aggregation"],
                     "window_aggregation": aggregation, "calibration.window_aggregation": calibrated_as},
        )

    try:
        entry = WatchlistEntry.model_validate(body)
    except PydanticValidationError as exc:
        raise ValidationError(
            "The watchlist entry does not match the handoff contract.",
            details={"errors": [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                                for e in exc.errors()]},
        ) from None

    scoring = entry.scoring
    invalid: list[str] = []
    indices = [c.concept_index for c in scoring.concepts]
    if len(set(indices)) != len(indices):
        invalid.append("concepts[].concept_index (duplicate)")
    if len(set(scoring.layers)) != len(scoring.layers) or any(layer < 0 for layer in scoring.layers):
        invalid.append("layers (duplicate or negative)")
    if any(t < 0 for c in scoring.concepts for t in c.token_ids):
        invalid.append("concepts[].token_ids (negative)")
    if definition.uses_controls and scoring.control_set is not None:
        if any(not ids or any(t < 0 for t in ids) for ids in scoring.control_set.token_ids):
            invalid.append("control_set.token_ids (empty or negative)")
    known = set(indices)
    for i, vector in enumerate(scoring.test_vectors.vectors):
        if any(e.concept_index not in known for e in vector.expected):
            invalid.append(f"test_vectors.vectors[{i}].expected[].concept_index (not in concepts)")
    if invalid:
        raise WatchlistUnscorableError("The watchlist entry is not internally consistent.",
                                       details={"invalid": invalid})
    return ValidatedEntry(entry=entry, definition=definition, window_aggregation=aggregation)


# --- import and the row (FR-047.2, IC-047-3) ----------------------------------------------------------------------


async def _dedupe_name(session: Any, name: str, on_conflict: str) -> str:
    from miserver.db.models.jlens_watchlist import JLensWatchlist

    async def taken(candidate: str) -> Optional[JLensWatchlist]:
        return (await session.execute(
            select(JLensWatchlist).where(JLensWatchlist.name == candidate))).scalars().first()

    existing = await taken(name)
    if existing is None:
        return name
    if on_conflict == "fail":
        raise WatchlistConflictError(f"A watchlist named '{name}' already exists.",
                                     details={"reason": "name", "name": name, "existing_id": existing.id})
    for n in range(2, MAX_NAME_DEDUPE_ATTEMPTS + 2):
        candidate = f"{name} ({n})"
        if await taken(candidate) is None:
            return candidate
    raise ValidationError(f"Could not find a free name for '{name}' after {MAX_NAME_DEDUPE_ATTEMPTS} attempts",
                          details={"name": name})


async def import_entry(session: Any, body: Any, *, raw_bytes: Optional[int] = None,
                       on_conflict: str = "rename") -> Any:
    """Validate and store one handoff watchlist entry (FR-047.2). Size before parse beyond JSON, as probe import."""
    from miserver.db.models.jlens_lens import JLensLens
    from miserver.db.models.jlens_watchlist import JLensWatchlist

    if on_conflict not in ("rename", "fail"):
        raise ValidationError(f"Unknown on_conflict {on_conflict!r}: expected 'rename' or 'fail'",
                              details={"on_conflict": on_conflict})
    if raw_bytes is not None and raw_bytes > settings.PROBE_MAX_IMPORT_BYTES:
        raise ValidationError(
            f"The watchlist entry exceeds the {settings.PROBE_MAX_IMPORT_BYTES} byte cap",
            details={"bytes": raw_bytes, "max_bytes": settings.PROBE_MAX_IMPORT_BYTES, "code": "PAYLOAD_TOO_LARGE"},
        )
    validated = validate_entry(body)
    scoring = validated.entry.scoring

    # Layers within the declared lens: checked now when the lens is already imported, else at arm (import before
    # lens is allowed: the reference is by digest, not a foreign key).
    lens = (await session.execute(
        select(JLensLens).where(JLensLens.lens_sha256 == scoring.lens.shipped_lens_sha256))).scalars().first()
    if lens is not None and isinstance(lens.fitted_layers, list):
        unfitted = sorted(set(scoring.layers) - set(lens.fitted_layers))
        if unfitted:
            raise WatchlistUnscorableError(
                "The watchlist reads layers the lens it names has not fitted.",
                details={"invalid": ["layers (not fitted by the lens)"], "layers": unfitted,
                         "fitted": sorted(lens.fitted_layers), "lens_id": lens.id},
            )

    digest = canonical_sha256(body)
    same = (await session.execute(
        select(JLensWatchlist).where(JLensWatchlist.entry_sha256 == digest))).scalars().first()
    if same is not None:
        raise WatchlistConflictError("This watchlist entry is already imported.",
                                     details={"reason": "same_entry", "existing_id": same.id,
                                              "entry_sha256": digest})
    name = await _dedupe_name(session, validated.entry.document.name, on_conflict)
    calibration = scoring.calibration
    row = JLensWatchlist(
        id=new_watchlist_id(),
        name=name,
        entry=body,
        entry_sha256=digest,
        definition_id=validated.definition.id,
        definition_version=validated.definition.version,
        window_aggregation=validated.window_aggregation,
        lens_slug=scoring.lens.slug,
        lens_sha256=scoring.lens.shipped_lens_sha256,
        lens_local_sha256=scoring.lens.lens_sha256,
        layers=sorted(scoring.layers),
        n_concepts=len(scoring.concepts),
        n_controls=len(scoring.control_set.token_ids) if scoring.control_set is not None else 0,
        calibration_scope=calibration.scope,
        judge_warnings=list(calibration.independence_warnings),
        armed=False,
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    logger.info("jlens_watchlist_imported", watchlist_id=row.id, definition_id=row.definition_id,
                n_concepts=row.n_concepts, layers=len(row.layers))
    return row


async def get_row(session: Any, watchlist_id: str) -> Any:
    from miserver.db.models.jlens_watchlist import JLensWatchlist

    row = await session.get(JLensWatchlist, watchlist_id)
    if row is None:
        raise WatchlistNotFoundError("No watchlist has this id.", details={"watchlist_id": watchlist_id})
    return row
