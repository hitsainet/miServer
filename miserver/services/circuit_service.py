"""
Circuit service (Feature 13): import, per-SAE compatibility, activation with
the evidence gate, slice-fallback, and lossless export.

Division of labour:
  * THIS service owns the circuit artifact — validation, storage, the
    per-referenced-SAE compatibility matrix, the rung gate, and the choice
    between full multi-SAE serving and the per-layer cluster-slice fallback.
  * Feature 12 (``SAEService.set_circuit_steering``) owns the actual serving
    math once a circuit is deemed fully serveable.
  * Feature 8 (``ClusterService.import_definition``) owns the slice path — a
    per-layer slice IS an ordinary ``cluster-definition/v1``, so the fallback
    reuses that code unchanged rather than forking it.
"""

import math
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from pydantic import ValidationError as PydanticValidationError

from miserver.api.schemas.circuit import (
    MAX_CIRCUIT_IMPORT_BYTES,
    CircuitDefinitionV1,
    CircuitMember,
)
from miserver.api.schemas.cluster import MAX_NAME as CLUSTER_MAX_NAME
from miserver.core.circuit_evidence import (
    EvidenceRung,
    circuit_rung,
    is_validated,
    rung_language,
    rung_next_step,
)
from miserver.core.error_reference import contract_errors
from miserver.core.errors import (
    CircuitNotFoundError,
    SAESetIncompleteError,
    UnvalidatedCircuitError,
    ValidationError,
)
from miserver.db.models.circuit import Circuit
from miserver.db.repositories.circuit_repository import CircuitRepository
from miserver.services import layer_meaning

from miserver.ml.circuit_steering import CircuitSteeringEngine
from miserver.services.sae_service import AttachedSAEState

logger = structlog.get_logger()

def _note_claim_fault() -> None:
    """Count an unrepaired claim/steering divergence (F19 R2-16).

    Imported lazily and guarded: a metrics helper must never be able to break
    the serving path it is reporting on. A lost count is preferable to a
    request that fails because the counter was unavailable.
    """
    try:
        from miserver.api.routes.system.health import metrics_counter

        metrics_counter.increment_circuit_claim_faults()
    except Exception:  # pragma: no cover - counting must not fail the caller
        pass



MAX_NAME_DEDUPE_ATTEMPTS = 50

#: Per-referenced-SAE compatibility verdicts (mirrors the cluster matrix).
VERDICT_BIND = "bind"
VERDICT_WARN = "warn"
VERDICT_BLOCK = "block"
VERDICT_UNBOUND = "unbound"

#: The row's record of which layers its IMPORT bound (verdict `bind` or `warn`), in `provenance`. Activation
#: rewrites `per_sae_warnings` with that activation's verdicts, so the import's own verdicts are gone after the
#: first serve; this keeps them. Not served: no summary or answer carries `provenance`.
BOUND_AT_IMPORT = "bound_layers_at_import"

#: Which SAE each bound layer's IMPORT compared: `[{layer, sae_id, weights_sha256}]` (the hash `None` when that SAE
#: had none recorded), in `provenance` beside BOUND_AT_IMPORT. "Bound at import" means THAT SAE (operator decision
#: LATE-BIND-SWAP, 2026-11-28, suite `0xcc/decisions_2026-11-28.md`): a layer now steered through another SAE is
#: judged as a late bind. Not served: no summary or answer carries `provenance`.
SAES_AT_IMPORT = "bound_saes_at_import"


def bound_layers_at_import(circuit: Any) -> set[int]:
    """The layers the circuit's import bound to an attached SAE (verdict `bind` or `warn`).

    Read from `provenance[BOUND_AT_IMPORT]`. A row imported before that record existed falls back to its stored
    `per_sae_warnings`: the import's verdicts until its first activation rewrote them, so a layer some earlier
    activation bound reads bound (today's warn kept), never the other way round.
    """
    provenance = getattr(circuit, "provenance", None)
    recorded = provenance.get(BOUND_AT_IMPORT) if isinstance(provenance, dict) else None
    if isinstance(recorded, list):
        return {int(x) for x in recorded if isinstance(x, int) and not isinstance(x, bool)}
    return {
        int(v["layer"])
        for v in (getattr(circuit, "per_sae_warnings", None) or [])
        if isinstance(v, dict)
        and v.get("verdict") in (VERDICT_BIND, VERDICT_WARN)
        and isinstance(v.get("layer"), int)
    }


def saes_at_import(circuit: Any) -> dict[int, dict[str, Any]]:
    """`{layer: {"sae_id", "weights_sha256"}}`: the SAE each bound layer's import compared.

    Read from `provenance[SAES_AT_IMPORT]`. A row imported before that record existed (trains before S-3) falls back
    to its stored `per_sae_warnings`, whose `bind`/`warn` verdicts name the SAE the import bound until the row's
    first activation rewrote them (afterwards, the SAE of its latest activation), with no hash. A layer with no
    readable identity is absent here and keeps its warn, as before this record existed.
    """
    from miserver.services.sae_weights_identity import known_sha256

    provenance = getattr(circuit, "provenance", None)
    recorded = provenance.get(SAES_AT_IMPORT) if isinstance(provenance, dict) else None
    rows = recorded if isinstance(recorded, list) else [
        {"layer": v.get("layer"), "sae_id": v.get("sae_id"), "weights_sha256": None}
        for v in (getattr(circuit, "per_sae_warnings", None) or [])
        if isinstance(v, dict) and v.get("verdict") in (VERDICT_BIND, VERDICT_WARN)
    ]
    found: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        layer, sae_id = row.get("layer"), row.get("sae_id")
        if isinstance(layer, bool) or not isinstance(layer, int) or not isinstance(sae_id, str) or not sae_id:
            continue
        found[layer] = {"sae_id": sae_id, "weights_sha256": known_sha256(row.get("weights_sha256"))}
    return found


def _saes_at_import_record(circuit: Any) -> list[dict[str, Any]]:
    """The stored form of `saes_at_import(circuit)`, sorted by layer."""
    return [{"layer": layer, **sae} for layer, sae in sorted(saes_at_import(circuit).items())]


def late_bind_weight_mismatches(
    circuit: Any, definition: CircuitDefinitionV1, entries: Any
) -> list[dict[str, Any]]:
    """The layers a serve would steer through an SAE with other weights, on a circuit imported unbound there.

    The late-bind rule (operator decision LATE-BIND-CIRCUITS, 2026-11-28, suite `0xcc/decisions_2026-11-28.md`),
    as train S-1 applied it to clusters: a layer the import did NOT bind (nothing, or nothing compatible, was
    attached there) compared no weights, so when the definition's `weights_sha256` for that layer and the SAE
    about to be steered there are both known and differ (`sae_weights_identity.weights_differ`, the one rule),
    the serve is refused. A layer bound at import keeps its `warn` verdict and serves (E11-6): it is not
    re-judged. `entries` are the attached entries the serve will steer (`.layer`, `.sae`, `.sae_id`), one per
    layer; each caller raises its own path's refusal.

    "Bound at import" is the exact SAE the import compared (LATE-BIND-SWAP, 2026-11-28): a bound layer now steered
    through ANOTHER SAE (another id, or the same id with a known hash other than the recorded one) compared nothing
    with it, so it is judged as a late bind, against the definition's hash, and its entry names the import's SAE
    (`import_sae_id`, `import_weights_sha256`). The same SAE keeps its warn (E11-6).
    """
    from miserver.services.sae_weights_identity import is_same_sae, weights_differ

    bound = bound_layers_at_import(circuit)
    compared = saes_at_import(circuit)
    found: list[dict[str, Any]] = []
    for entry in entries:
        layer = int(entry.layer)
        swapped_from = None
        if layer in bound:
            import_sae = compared.get(layer)
            if import_sae is None or is_same_sae(import_sae, entry.sae_id, entry.sae):
                continue
            swapped_from = import_sae
        ref = definition.sae_for_layer(layer)
        differ = weights_differ(ref.weights_sha256 if ref else None, entry.sae)
        if differ is None:
            continue
        want, have = differ
        mismatch: dict[str, Any] = {
            "layer": layer,
            "attached_sae_id": entry.sae_id,
            "declared_weights_sha256": want,
            "attached_weights_sha256": have,
        }
        if swapped_from is not None:
            mismatch["import_sae_id"] = swapped_from["sae_id"]
            mismatch["import_weights_sha256"] = swapped_from["weights_sha256"]
        found.append(mismatch)
    return sorted(found, key=lambda f: f["layer"])


def late_bind_refusal_text(circuit: Any, mismatches: list[dict[str, Any]]) -> str:
    """The one message every path's refusal carries."""

    def since_import(m: dict[str, Any]) -> str:
        if "import_sae_id" not in m:
            return "no SAE bound at import"
        return f"bound at import to SAE '{m['import_sae_id']}', since replaced"

    parts = "; ".join(
        f"L{m['layer']} ({since_import(m)}): built on SAE weights sha256 {m['declared_weights_sha256'][:12]}…, the "
        f"attached SAE '{m['attached_sae_id']}' has {m['attached_weights_sha256'][:12]}…"
        for m in mismatches
    )
    return (
        f"Circuit '{getattr(circuit, 'name', None) or getattr(circuit, 'id', '?')}' did not compare its weights "
        f"with the SAE now attached at these layers, which is a different SAE of the same shape ({parts}): "
        "steering would be meaningless. Attach the SAE it was built on."
    )


class CircuitService:
    """Import, activate and export ``mistudio.circuit-definition/v1`` documents."""

    def __init__(
        self,
        repository: CircuitRepository,
        sae_service: Any = None,
        cluster_service: Any = None,
    ) -> None:
        self.repository = repository
        self._sae_service = sae_service
        self._cluster_service = cluster_service

    # ── Import ─────────────────────────────────────────────────────────────

    async def import_definition(
        self,
        payload: dict[str, Any],
        *,
        raw_bytes: int | None = None,
        on_conflict: str = "rename",
    ) -> Circuit:
        """Validate and store a circuit definition.

        The RAW document is stored verbatim (``circuit_meta``) so re-export is
        lossless — pydantic's parsed form would drop additive producer fields.

        Raises:
            ValidationError: payload too large, unknown kind, bad schema.
        """
        if raw_bytes is not None and raw_bytes > MAX_CIRCUIT_IMPORT_BYTES:
            raise ValidationError(
                f"Circuit definition exceeds the {MAX_CIRCUIT_IMPORT_BYTES} byte cap",
                details={"bytes": raw_bytes, "max_bytes": MAX_CIRCUIT_IMPORT_BYTES},
            )

        kind = (payload or {}).get("kind")
        if kind != "mistudio.circuit-definition":
            raise ValidationError(
                f"Unknown kind {kind!r} — expected 'mistudio.circuit-definition'",
                details={"kind": kind, "code": "UNKNOWN_KIND"},
            )

        # ENH-018 049 (FR-049.11 to .15): version, newer fields, scope, unit, sign and range are read or refused on
        # the RAW document before the v1 mirror (FTID IC-3); a v2 document is read through its v1 projection.
        from miserver.core.document_versions import CIRCUIT_KIND, check_document, v1_view

        check_document(payload, expect_kind=CIRCUIT_KIND)
        definition = CircuitDefinitionV1.model_validate(v1_view(payload))

        compared: dict[int, dict[str, Any]] = {}
        verdicts = self.assess_compatibility(definition, identities=compared)
        serveable = bool(verdicts) and all(
            v["verdict"] in (VERDICT_BIND, VERDICT_WARN) for v in verdicts
        )

        edge_rungs = [e.rung for e in definition.edges]
        rung = int(circuit_rung(edge_rungs))
        name = await self._dedupe_name(definition.name, on_conflict)

        circuit = await self.repository.create(
            id=f"circ_{uuid.uuid4().hex[:12]}",
            name=name,
            description=definition.narrative,
            circuit_meta=payload,  # RAW document — lossless re-export
            rung=rung,
            edge_count=len(definition.edges),
            layers=definition.layers(),
            per_sae_warnings=verdicts,
            serveable=serveable,
            # The row's intensity starts at the document's authored (or calibrated) value.
            # It defaulted to 1.0 while serving read the document's budget, so a miWorkbench
            # circuit calibrated to sweet spot 0.85 / cliff 1.0 SERVED at 0.85 and was
            # LISTED at 1.0 — its own cliff (found 2026-10-17, crc_45f22d113063).
            **self._authored_intensity(definition),
            provenance={
                "imported_at": datetime.now(timezone.utc).isoformat(),
                "origin": "file",
                # The late-bind rule reads this: a layer not in it was bound later, at activation.
                BOUND_AT_IMPORT: sorted(
                    int(v["layer"]) for v in verdicts if v["verdict"] in (VERDICT_BIND, VERDICT_WARN)
                ),
                # LATE-BIND-SWAP: and which SAE each of those layers compared (the late-bind rule judges any other).
                SAES_AT_IMPORT: [{"layer": layer, **compared[layer]} for layer in sorted(compared)],
            },
        )
        logger.info(
            "circuit_imported",
            circuit_id=circuit.id,
            name=name,
            rung=rung,
            layers=circuit.layers,
            serveable=serveable,
        )
        return circuit

    @staticmethod
    def _authored_intensity(definition: CircuitDefinitionV1) -> dict[str, float]:
        """`{"intensity": budget.intensity}` when the document declares one, else `{}` (column default)."""
        budget = getattr(definition, "budget", None)
        value = getattr(budget, "intensity", None) if budget is not None else None
        return {"intensity": float(value)} if value is not None else {}

    def assess_compatibility(
        self, definition: CircuitDefinitionV1, *, identities: dict[int, dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Per-REFERENCED-SAE compatibility verdicts.

        Evaluated independently for every layer the circuit references (unlike
        the cluster matrix, which has a single SAE to judge). A circuit is
        fully serveable only when EVERY referenced layer binds; anything else
        degrades to the per-layer slice fallback rather than serving a member
        through a mismatched basis.

        Verdicts: ``bind`` (attached + compatible), ``warn`` (attached,
        non-fatal difference), ``block`` (attached but feature-space mismatch —
        indices would be meaningless), ``unbound`` (nothing attached there).

        ``identities``, when given, is filled with ``{layer: {"sae_id", "weights_sha256"}}`` for every layer that
        binds (``bind``/``warn``): the SAE this judgement compared, read from the same registry entry as its
        verdict (the import's record, ``SAES_AT_IMPORT``).
        """
        from miserver.services.sae_service import AttachedSAEState
        from miserver.services.sae_weights_identity import sae_identity, weights_mismatch

        state = AttachedSAEState()
        verdicts: list[dict[str, Any]] = []
        for layer in definition.layers():
            ref = definition.sae_for_layer(layer)
            entry = state.by_layer(layer)
            if entry is None:
                verdicts.append(
                    {
                        "layer": layer,
                        "sae_id": ref.mistudio_sae_id if ref else None,
                        "verdict": VERDICT_UNBOUND,
                        "reason": (
                            f"No unique SAE attached at L{layer} — this layer cannot "
                            "serve until one is attached"
                        ),
                    }
                )
                continue

            declared = ref.n_features if ref else None
            if declared is not None and int(declared) != int(entry.sae.d_sae):
                verdicts.append(
                    {
                        "layer": layer,
                        "sae_id": entry.sae_id,
                        "verdict": VERDICT_BLOCK,
                        "reason": (
                            f"Feature-space mismatch at L{layer}: definition declares "
                            f"n_features={declared}, attached SAE has {entry.sae.d_sae} "
                            "— member indices would be meaningless"
                        ),
                    }
                )
                continue

            entry_verdict: dict[str, Any] = {
                "layer": layer,
                "sae_id": entry.sae_id,
                "verdict": VERDICT_BIND,
            }
            reasons: list[str] = []
            if ref and ref.mistudio_sae_id and ref.mistudio_sae_id != entry.sae_id:
                reasons.append(
                    f"L{layer} was authored against SAE '{ref.mistudio_sae_id}' but "
                    f"'{entry.sae_id}' is attached — a different feature basis"
                )
            # ENH-011 X-2 (#12): the weights themselves, when both hashes are known. A warning in its first
            # release (E11-6): the layer still binds and the circuit stays serveable.
            mismatch = weights_mismatch(ref.weights_sha256 if ref else None, entry.sae)
            if mismatch:
                reasons.append(f"L{layer}: {mismatch}")
            if reasons:
                entry_verdict["verdict"] = VERDICT_WARN
                entry_verdict["reason"] = "; ".join(reasons)
            verdicts.append(entry_verdict)
            if identities is not None:
                identities[layer] = sae_identity(entry.sae_id, entry.sae)
        return verdicts

    # ── Read ───────────────────────────────────────────────────────────────

    async def get(self, circuit_id: str) -> Circuit:
        circuit = await self.repository.get(circuit_id)
        if circuit is None:
            raise CircuitNotFoundError(
                f"Circuit '{circuit_id}' not found", details={"circuit_id": circuit_id}
            )
        return circuit

    async def list_circuits(
        self,
        *,
        min_rung: int | None = None,
        serveable: bool | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = await self.repository.get_all(
            min_rung=min_rung, serveable=serveable, limit=limit, offset=offset
        )
        return [self.summarize(r) for r in rows]

    async def get_active(self) -> dict[str, Any] | None:
        row = await self.repository.get_active()
        return self.summarize(row) if row else None

    async def list_active(self) -> list[dict[str, Any]]:
        """EVERY serving circuit (F19 R3-07).

        `get_active()` returns the most recently updated row, so with two
        circuits serving the second was invisible to every operator surface
        that reads it — including `GET /circuits/active`, whose whole job is to
        answer "what is steering".
        """
        return [self.summarize(row) for row in await self.repository.list_active()]

    def summarize(self, circuit: Circuit) -> dict[str, Any]:
        """List/detail row. Rung language is ALWAYS server-rendered from the
        ladder so no client can re-phrase an evidence claim."""
        return {
            "id": circuit.id,
            "name": circuit.name,
            "description": circuit.description,
            "rung": circuit.rung,
            "rung_language": rung_language(circuit.rung),
            "rung_next_step": rung_next_step(circuit.rung),
            "validated": is_validated(circuit.rung),
            "edge_count": circuit.edge_count,
            "layers": circuit.layers,
            "serveable": circuit.serveable,
            "is_active": circuit.is_active,
            "serving_mode": circuit.serving_mode,
            # The λ being served (the operator's dial, held to `dial_range`); the document's own
            # value is `authored_intensity` — they differ after `PUT /api/circuits/active/intensity`.
            "intensity": circuit.intensity,
            "authored_intensity": self.authored_intensity(circuit),
            "dial_range": self.dial_range(circuit),
            "max_servable_intensity": self.max_servable_intensity(circuit),
            "per_sae_warnings": circuit.per_sae_warnings or [],
            "created_at": circuit.created_at,
            "updated_at": circuit.updated_at,
        }

    @staticmethod
    def max_servable_intensity(circuit: Circuit) -> float | None:
        """The largest λ at which every member stays within the steering range (ENH-018 049, information only)."""
        from miserver.core.document_versions import effective_strengths
        from miserver.core.steering_range import max_intensity

        try:
            return max_intensity(effective_strengths(getattr(circuit, "circuit_meta", None) or {}))
        except Exception:  # noqa: BLE001 - an unreadable stored document has no answer here, not a 500
            return None

    @staticmethod
    def authored_intensity(circuit: Circuit) -> float | None:
        """The document's `budget.intensity` (what the author/calibration chose), or None."""
        budget = ((getattr(circuit, "circuit_meta", None) or {}).get("budget") or {})
        value = budget.get("intensity") if isinstance(budget, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None

    @staticmethod
    def dial_range(circuit: Circuit) -> list[float] | None:
        """`[min, max]` exactly as a per-request dial resolves `"min"`/`"max"` on this circuit.

        Asked of THE resolver (`InferenceService._resolve_circuit_intensity`) rather than
        re-derived, so a client never reasons about the envelope itself: the OWUI filter read
        `budget.intensity_range` from this row — which never carried `budget` — and, once its
        probe could read the row at all, would have told users "min is OFF" on a circuit whose
        authored floor is 0.5. `None` when the resolver cannot answer.
        """
        from miserver.services.inference_service import InferenceService

        try:
            lo = InferenceService._resolve_circuit_intensity("min", circuit)
            hi = InferenceService._resolve_circuit_intensity("max", circuit)
        except Exception:  # noqa: BLE001 - a summary row must not fail on a malformed document
            return None
        if lo is None or hi is None:
            return None
        return [float(lo), float(hi)]

    # ── Activation ─────────────────────────────────────────────────────────

    async def activate(
        self,
        circuit_id: str,
        *,
        acknowledge_unvalidated: bool = False,
        allow_layer_overlap: bool = False
    ) -> dict[str, Any]:
        """Serve a circuit.

        Gate order matters:
          1. **Evidence gate** — a circuit below rung 2 is not causally
             validated; activating it requires an explicit acknowledgement so
             nobody steers production traffic on a merely-associated circuit
             by accident.
          2. **SAE-set gate** — all referenced SAEs bound ⇒ full multi-SAE
             serving via Feature 12; otherwise degrade to the per-layer cluster
             slice (never a mismatched-basis serve).
        """
        circuit = await self.get(circuit_id)

        if not is_validated(circuit.rung) and not acknowledge_unvalidated:
            raise UnvalidatedCircuitError(
                f"Circuit '{circuit.name}' is {rung_language(circuit.rung)} "
                f"(rung {circuit.rung}), not causally validated. Re-send with "
                f"acknowledge_unvalidated=true to steer with it anyway.",
                details={
                    "circuit_id": circuit.id,
                    "rung": circuit.rung,
                    "rung_language": rung_language(circuit.rung),
                    "next_step": rung_next_step(circuit.rung),
                },
            )

        # The layers still mean what they meant (ENH-011 X-1, Q1): a circuit recorded before layer
        # resolution took the text decoder first is refused where an index now hooks another module.
        layer_meaning.refuse_if_changed(
            "circuit", circuit, layer_meaning.resident_model(), circuit.layers or []
        )

        definition = self._parse_stored(circuit)
        verdicts = self.assess_compatibility(definition)
        bound_layers = [
            v["layer"] for v in verdicts if v["verdict"] in (VERDICT_BIND, VERDICT_WARN)
        ]
        all_bound = bool(verdicts) and len(bound_layers) == len(verdicts)

        # Co-tenancy guard (F12 R2/R3 finding): circuit serving CLEARS each
        # target layer's SAE before applying, so an active cluster/profile
        # steering one of those layers would be silently wiped while its row
        # still reported "active". Release it explicitly — but only for the
        # layers we ACTUALLY serve (a slice fallback touches one layer, not
        # every bindable one), and only AFTER the serve succeeds, so a failed
        # activation never leaves the user with nothing steering.
        served_layers = bound_layers if all_bound else bound_layers[:1]

        # The late-bind rule (LATE-BIND-CIRCUITS, 2026-11-28): a layer this circuit's import did not bind is bound
        # HERE, and its import compared no weights. A known difference on a layer about to be steered (each
        # member's own SAE, full or slice) is refused before any claim, serve or co-tenant release.
        state = AttachedSAEState()
        mismatches = late_bind_weight_mismatches(
            circuit, definition, [e for e in (state.by_layer(layer) for layer in served_layers) if e is not None]
        )
        if mismatches:
            logger.warning("circuit_late_bind_refused_other_weights", circuit_id=circuit.id,
                           layers=[m["layer"] for m in mismatches])
            raise ValidationError(
                late_bind_refusal_text(circuit, mismatches),
                details={"circuit_id": circuit.id, "late_bind_weights_mismatch": mismatches},
            )

        if not all_bound:
            # F19 R3-08: a SLICE serve cannot run concurrently, and pretending
            # otherwise is mutually destructive.
            #
            # A slice materialises a CLUSTER PROFILE, and profiles are still
            # strictly single-active (`ProfileRepository.set_active` calls
            # `deactivate_all`). So activating a second slice-fallback circuit
            # silently deactivates the first's profile: two circuit rows read
            # active, both hold live claims, and only ONE is steering. That is
            # the row-disagrees-with-runtime divergence F19 exists to remove —
            # and R2-01's fix, which stopped `circuits` from deactivating each
            # other, is what made it reachable.
            #
            # Refuse rather than compose: making profiles concurrent is a
            # separate change with its own contention model, and the operator
            # can serve the slice alone. Recorded as follow-on work rather than
            # silently half-supported.
            other_active = [
                c
                for c in await self.repository.list_active()
                if c.id != circuit.id
            ]
            if other_active:
                names = ", ".join(f"'{c.name}'" for c in other_active)
                logger.warning(
                    "circuit_slice_refused_concurrent",
                    circuit_id=circuit.id,
                    others=[c.id for c in other_active],
                )
                raise ValidationError(
                    f"'{circuit.name}' can only serve a per-layer SLICE (its "
                    "SAE set is incomplete), and a slice is steered by a "
                    "cluster profile — of which only one can be active. "
                    f"Deactivate {names} first, or attach the missing SAEs so "
                    "this circuit can serve in full alongside them.",
                    details={
                        "circuit_id": circuit.id,
                        "blocking_circuits": [
                            {"id": c.id, "name": c.name} for c in other_active
                        ],
                        "reason": "slice_fallback_is_single_active",
                    },
                )


        # ── Feature 19: the CLAIM GATE ────────────────────────────────────
        # After the serving derivation (so the claim set is the real one) and
        # BEFORE the serve (so a refusal is atomic — nothing applied, incumbent
        # untouched).
        composed_layers = await self._claim_layers(
            circuit, served_layers, definition, allow_layer_overlap
        )

        if all_bound:
            result = await self._serve_full(circuit, definition)
        else:
            result = await self._serve_slices(circuit, definition, bound_layers, verdicts)

        co_tenant_warnings = await self._release_co_tenants(
            served_layers, circuit_id=circuit.id
        )

        # F19: SURFACE the composition. `_claim_layers` computed this and
        # nothing reported it, so an operator who passed
        # `allow_layer_overlap=true` got a normal-looking success with no
        # record of what they had accepted — and the warning that those layers
        # now carry a SUMMED effect existed only in the server log.
        # Mirrors how `acknowledged_unvalidated` is echoed.
        if composed_layers:
            result["composed_layers"] = composed_layers
            result["allowed_layer_overlap"] = True
            co_tenant_warnings = co_tenant_warnings + [
                # F19 R2-17: the caveat travels WITH the number.
                #
                # This stated the close-out finding bare. `measured_hazard`
                # carries "one model, one fixture — indicative, not
                # exhaustive" everywhere else, and BR-011 §6.2 makes that
                # binding precisely so an operator is not handed a
                # single-fixture result as a general law. R1-15 fixed the same
                # over-generalisation in the co-tenant warning; this string was
                # missed.
                f"Layers {composed_layers} now carry the SUMMED effect of more "
                "than one circuit. In close-out testing (one model, one "
                "fixture — indicative, not exhaustive) two steered layers at "
                "individually-harmless strength destroyed generation. The "
                "circuit-rung header is omitted while any layer is composed, "
                "because no single circuit's evidence describes the response."
            ]

        # Feature 15: arm edge sensing AFTER the serve and after co-tenant
        # release — arming earlier would arm against SAEs that a co-tenant
        # release is about to detach. Best-effort: an observation surface must
        # never fail an activation.
        sensing_warnings = self._arm_edge_sensing(
            circuit, definition, served_layers
        )

        # Refresh `serveable` too: it was a snapshot of attachment state at
        # IMPORT time, so a circuit that became fully bindable since then kept
        # reporting "not serveable" while actively serving — and was filtered
        # out of ?serveable=true queries.
        # 2026-10-18: the row's `intensity` is the λ the circuit is SERVING. A management dial wrote
        # the column and a later re-activation served the authored budget again, so the row (and
        # the steering report, which reads it) named a λ that was no longer applied. A full serve
        # applies the authored λ (`serving_intensity`), so record exactly that.
        served_intensity: dict[str, Any] = {}
        if all_bound:
            lam = CircuitSteeringEngine.serving_intensity(definition, circuit)
            if isinstance(lam, (int, float)) and math.isfinite(lam):
                served_intensity = {"intensity": float(lam)}
        try:
            await self.repository.update(
                circuit.id,
                per_sae_warnings=verdicts,
                serveable=all_bound,
                **served_intensity,
                provenance={
                    **(circuit.provenance or {}),
                    # This write replaces `per_sae_warnings`, the only import record a row from before
                    # BOUND_AT_IMPORT had; keep the import's view as it stood before this serve.
                    BOUND_AT_IMPORT: sorted(bound_layers_at_import(circuit)),
                    # The same for the SAE each bound layer compared (LATE-BIND-SWAP): a row from before
                    # SAES_AT_IMPORT reads it from those verdicts, so record that reading now.
                    SAES_AT_IMPORT: _saes_at_import_record(circuit),
                    # Remember which cluster profile backs a slice serve so
                    # deactivate() can tear down the thing actually steering.
                    "slice_profile_id": result.get("slice_profile_id"),
                },
            )
            await self.repository.set_active(
                circuit.id, serving_mode=result["serving_mode"]
            )
        except Exception:
            # The steering is already applied; if we cannot record it, undo it
            # rather than leave the model steering with no active row to stop it.
            # For a slice serve the steering belongs to a CLUSTER profile, so
            # clearing circuit steering alone would not undo it.
            try:
                slice_profile_id = result.get("slice_profile_id")
                if slice_profile_id and self._cluster_service is not None:
                    await self._cluster_service.deactivate(slice_profile_id)
                if self._sae_service is not None:
                    # F19: the ROLLBACK path is the one most easily missed, and
                    # a global clear here undoes co-tenants that had nothing to
                    # do with the failed activation. Scope it to this circuit;
                    # fall back only when it owned nothing.
                    rolled_back = self._sae_service._sae_state.release_owner(
                        f"circuit:{circuit.id}"
                    )
                    if not rolled_back:
                        self._sae_service.clear_circuit_steering()
            except Exception:
                # R3-11: this leaves the model steering with no active row —
                # the path R1 named "most easily missed" — and it counted
                # nothing. The `# pragma: no cover` is gone too: a failure path
                # nobody measures is a failure path nobody has run.
                _note_claim_fault()
                logger.error(
                    "circuit_activate_rollback_clear_failed",
                    circuit_id=circuit.id,
                    exc_info=True,
                )
            raise
        refreshed = await self.repository.get(circuit.id)
        result["warnings"] = (
            co_tenant_warnings + sensing_warnings + list(result.get("warnings") or [])
        )
        # Feature 16: activation is an authoritative steering write.
        # 044 R2-1: the answer's `applied_epoch` is the epoch this write took effect under (after the
        # bump), as the intensity route reports it; `_serve_full`'s figure was read before this bump,
        # so it was one behind the live epoch at once, and a slice serve reported none.
        result["applied_epoch"] = AttachedSAEState().bump_steering_epoch('circuit_activate')
        return {
            **self.summarize(refreshed),
            **result,
            "acknowledged_unvalidated": bool(
                not is_validated(circuit.rung) and acknowledge_unvalidated
            ),
        }

    def _parse_stored(self, circuit: Circuit) -> CircuitDefinitionV1:
        """Re-validate a stored document, surfacing corruption structurally.

        ``circuit_meta`` is the RAW payload, validated at IMPORT time. If the
        contract tightened since, or the row was hand-edited/partially written,
        a bare ``model_validate`` would raise a pydantic error that is not a
        ``MiServerError`` — landing as an opaque 500 with no circuit id and no
        recovery path. Convert it to a structured, actionable failure.
        """
        try:
            from miserver.core.document_versions import v1_view

            return CircuitDefinitionV1.model_validate(v1_view(circuit.circuit_meta or {}))
        except PydanticValidationError as e:
            raise ValidationError(
                f"Circuit '{circuit.name}' has a stored definition that no longer "
                f"validates against the v1 contract ({e.error_count()} error(s)) — "
                "re-import it from miWorkbench",
                details={
                    "circuit_id": circuit.id,
                    "errors": contract_errors(e, 5),
                },
            ) from e

    async def _release_co_tenants(
        self, target_layers: list[int], circuit_id: str | None = None
    ) -> list[str]:
        """Deactivate an active cluster/profile that steers a target layer.

        F19 R1-15: this said "circuit serving takes EXCLUSIVE ownership of the
        layers it applies to (it clears each SAE before writing)", and neither
        half is true any more. Circuits no longer clear before writing — they
        contribute through the owner map — and a layer may be legitimately
        SHARED between circuits by explicit composition.

        What remains true, and is the actual reason for this method: the claim
        registry arbitrates circuit-vs-CIRCUIT contention only. A CLUSTER
        steering one of these layers is outside that arbitration entirely, so
        it would be summed into the residual stream with nothing having
        adjudicated it and no record that both are contributing. Deactivating
        it is the honest option; silently composing with it is not.

        Best-effort: a lookup failure must not block activation.
        """
        if self._cluster_service is None or not target_layers:
            return []
        try:
            active = await self._cluster_service.get_active_cluster()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("circuit_co_tenant_lookup_failed", error=str(e))
            return []
        if active is None:
            return []

        active_layer = getattr(active, "layer", None)
        # Deactivate when the cluster steers one of our target layers, or when
        # its layer is unknown (we cannot prove it is safe to leave running).
        if active_layer is not None and int(active_layer) not in target_layers:
            return []

        # F19 R3-09: NEVER tear down a cluster that is another live circuit's
        # slice profile.
        #
        # `_release_co_tenants` had no notion of who owns the active cluster,
        # so activating circuit B could silently deactivate the profile that IS
        # circuit A's steering — while A's row still read active with
        # `serving_mode='slice_fallback'` and its claims still live. That
        # violates the invariant this feature is built on: releasing A must
        # never disturb B.
        try:
            owners = [
                c
                for c in await self.repository.list_active()
                if c.id != circuit_id
                and (c.provenance or {}).get("slice_profile_id") == active.id
            ]
        except Exception:  # pragma: no cover - the guard must not fail the serve
            owners = []
        if owners:
            names = ", ".join(f"'{c.name}'" for c in owners)
            logger.warning(
                "circuit_co_tenant_is_another_circuits_slice",
                profile_id=active.id,
                owner_circuits=[c.id for c in owners],
            )
            return [
                f"Cluster '{getattr(active, 'name', active.id)}' on this layer "
                f"is the live steering of circuit {names} — it was NOT "
                "deactivated. Both will contribute to this layer; deactivate "
                f"{names} if that is not intended."
            ]

        try:
            await self._cluster_service.deactivate(active.id)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "circuit_co_tenant_deactivate_failed", profile_id=active.id, error=str(e)
            )
            return [
                f"Cluster '{getattr(active, 'name', active.id)}' also steers this "
                "layer and could not be deactivated — its steering may be overwritten"
            ]
        logger.info("circuit_co_tenant_deactivated", profile_id=active.id)
        return [
            f"Deactivated cluster '{getattr(active, 'name', active.id)}' — a "
            "cluster steering the same layer would be summed into the circuit "
            "with nothing adjudicating the combination"
        ]

    async def _claim_layers(
        self,
        circuit: Circuit,
        served_layers: list[int],
        definition: Any,
        allow_layer_overlap: bool,
    ) -> list[int]:
        """Claim `served_layers` for this circuit, or refuse. Returns the
        layers this activation COMPOSES onto (empty in the normal case).

        Ordering here is the whole gate, and it is deliberate:

        1. COLLISION first and UNCONDITIONALLY. Two circuits naming the same
           (layer, feature_idx) have no honest composition — one strength
           silently wins and the served value belongs to neither author. Put
           this after the override branch and `allow_layer_overlap=true`
           becomes a route to reach it.
        2. Then CONTENTION, which the override may pass.
        3. Then the claim INSERT, whose `IntegrityError` is the real race
           arbiter (see `CircuitClaimRegistry.claim`).

        The flag-off path REFUSES LOUDLY naming configuration. It must never
        fall back to the silent single-active disarm this feature replaces —
        that silent fallback IS the bug this feature exists to remove.
        """
        from miserver.core.config import settings
        from miserver.core.errors import CircuitLayerContentionError
        from miserver.services.circuit_claim_registry import CircuitClaimRegistry

        session = getattr(self.repository, "session", None)
        if session is None:
            # F19 R1-09: this is a SERVE-WITHOUT-CLAIMING path, and it used to
            # take it silently.
            #
            # Production code branching on the shape of a test double is how a
            # safety gate becomes a no-op: any repository not exposing
            # `.session` (a caching wrapper, a DI regression, a future repo
            # refactor) disables contention AND collision checking entirely,
            # restoring the pre-F19 silent-clobber behaviour with a perfectly
            # healthy-looking response.
            #
            # It still degrades rather than refusing — a persistence detail
            # must not make the server unable to serve — but it can no longer
            # do so quietly.
            _note_claim_fault()
            logger.error(
                "circuit_claim_gate_BYPASSED",
                circuit_id=circuit.id,
                layers=sorted(served_layers),
                detail=(
                    "the repository exposes no session, so this activation "
                    "was NOT checked for layer contention or same-key "
                    "collisions and took no claims — concurrent circuits may "
                    "now silently clobber each other"
                ),
            )
            return []

        registry = CircuitClaimRegistry(session)
        wanted = {int(layer) for layer in served_layers}

        # Per-layer feature indices, so a COLLISION is detectable before the
        # apply rather than raising out of `_rebuild_layer`.
        keys: dict[int, set[int]] = {}
        for member in CircuitSteeringEngine.serving_members(definition):
            # `serving_members` yields the FLAT serving shape (m.feature_idx),
            # not the nested definition shape (m.feature.feature_idx). Reading
            # the nested one here silently collected NO keys, so every
            # collision was misreported as ordinary contention — and therefore
            # as OVERRIDABLE, which is the one thing a collision must never be.
            # Caught by a gate test asserting `overridable is False`.
            idx = getattr(member, "feature_idx", None)
            if idx is not None and int(member.layer) in wanted:
                keys.setdefault(int(member.layer), set()).add(int(idx))

        verdict = await registry.assess(circuit.id, wanted, steering_keys=keys)

        # 0. ENH-016 048 (FR-048.11): a J-Lens intervention profile's layer is
        # never composed onto, whatever `allow_layer_overlap` or the concurrency
        # flag say, so it refuses BEFORE the override branch can be reached.
        if verdict.has_jlens_holder:
            from miserver.core.errors import JLensLayerContentionError

            holders = [
                {"kind": "jlens_profile", "id": pid, "name": name, "layers": list(held)}
                for pid, name, held in verdict.jlens_incumbents
            ]
            logger.warning(
                "circuit_activation_refused_jlens_holder",
                circuit_id=circuit.id,
                holders=[h["id"] for h in holders],
            )
            raise JLensLayerContentionError(
                contended_layers=sorted({layer for h in holders for layer in h["layers"]}),
                incumbents=holders,
                requested={"kind": "circuit", "id": circuit.id, "name": circuit.name},
            )

        # 1. COLLISION — never overridable, checked before any override branch.
        if verdict.has_collision:
            incumbent_id = verdict.colliding_keys[0][2]
            name, _layers = verdict.incumbents.get(incumbent_id, (None, ()))
            logger.warning(
                "circuit_activation_refused_collision",
                circuit_id=circuit.id,
                incumbent_id=incumbent_id,
                colliding_keys=[list(k) for k in verdict.colliding_keys],
            )
            raise CircuitLayerContentionError(
                contended_layers=verdict.contended_layers,
                incumbent_id=incumbent_id,
                incumbent_name=name,
                requested_id=circuit.id,
                requested_name=circuit.name,
                colliding_keys=verdict.colliding_keys,
            )

        # 2. CONTENTION — overridable, and gated by the config flag.
        if verdict.has_contention:
            incumbent_id = next(iter(verdict.incumbents), None)
            name, _l = verdict.incumbents.get(incumbent_id, (None, ()))
            # R2-12: the verdict already knows about every incumbent; carry
            # them all so the operator is not sent to deactivate one, retry,
            # and be refused by a second they were never told about.
            all_incumbents = [
                {"id": cid, "name": n} for cid, (n, _layers) in verdict.incumbents.items()
            ]
            if not settings.CIRCUIT_ALLOW_CONCURRENT:
                logger.warning(
                    "circuit_activation_refused_flag_off",
                    circuit_id=circuit.id,
                    contended_layers=list(verdict.contended_layers),
                )
                raise CircuitLayerContentionError(
                    contended_layers=verdict.contended_layers,
                    incumbent_id=incumbent_id,
                    incumbent_name=name,
                    requested_id=circuit.id,
                    requested_name=circuit.name,
                    all_incumbents=all_incumbents,
                    detail=(
                        "concurrent circuit serving is disabled by "
                        "configuration (CIRCUIT_ALLOW_CONCURRENT=false), so "
                        "this cannot be overridden until it is enabled"
                    ),
                    overridable=False,
                )
            if not allow_layer_overlap:
                raise CircuitLayerContentionError(
                    contended_layers=verdict.contended_layers,
                    incumbent_id=incumbent_id,
                    incumbent_name=name,
                    requested_id=circuit.id,
                    requested_name=circuit.name,
                    all_incumbents=all_incumbents,
                )

        # 3. Claim. Composition marks BOTH sides — the rung header is
        # suppressed for any circuit on a composed layer, which cannot be
        # determined from the requester's rows alone.
        composed = sorted(verdict.contended_layers) if verdict.has_contention else []

        # F19 R1-18: the self-release and the claim must be ATOMIC.
        #
        # `release()` flushes, and it is OUTSIDE `claim()`'s savepoint. So a
        # re-activating circuit that then LOST a race had already dropped its
        # own claims: the savepoint unwound only the INSERT, leaving it holding
        # NOTHING while still `is_active=True` and still steering. Its layers
        # became claimable by anyone, and the next activation on them would
        # compose silently with no override ever requested.
        #
        # Snapshot what it held so the release can be undone if the claim
        # fails. `mark_composed` state is re-derived by the claim itself, so
        # only the layer set needs restoring.
        held_before = [
            c for c in await registry.live_claims() if c.circuit_id == circuit.id
        ]
        await registry.release(circuit.id)  # idempotent re-activation
        try:
            await registry.claim(
                circuit.id, wanted, composed=bool(composed), steering_keys=keys
            )
        except Exception:
            # Put back exactly what this circuit held, so a lost race leaves it
            # where it started rather than stripped of its own layers.
            if held_before:
                # F19 R2-06/07: restore PER LAYER, preserving each layer's own
                # `composed` flag.
                #
                # Two defects in the first version, both introduced by R1-18's
                # own fix:
                #
                # R2-06 — `composed=any(...)` marked EVERY restored layer
                #   composed if even one was. Composed rows are EXCLUDED from
                #   the exclusive index, so an exclusive layer restored that way
                #   would sit outside its own protection: a third circuit could
                #   claim it unopposed, and its rung header would be suppressed
                #   forever on a layer nothing ever composed onto. That is
                #   R1-19's exact defect class, recreated.
                #
                # R2-07 — `claim()` is all-or-nothing inside its savepoint, so
                #   if the race winner took just ONE of the held layers in the
                #   interim, the whole restore raised and the circuit was left
                #   holding NOTHING — precisely the state R1-18 exists to
                #   prevent. Restoring per layer means one lost layer costs one
                #   layer.
                restored: list[int] = []
                lost: list[int] = []
                for prior in held_before:
                    try:
                        await registry.claim(
                            circuit.id,
                            {prior.layer},
                            composed=prior.composed,
                            steering_keys={prior.layer: set(prior.steering_keys)},
                        )
                        restored.append(prior.layer)
                    except Exception:
                        lost.append(prior.layer)
                if lost:
                    _note_claim_fault()
                    logger.error(
                        "circuit_claim_partially_restored",
                        circuit_id=circuit.id,
                        restored=sorted(restored),
                        lost=sorted(lost),
                        detail=(
                            "these layers were taken while this circuit was "
                            "re-claiming; it is active and steering them with "
                            "no claim, so another circuit can take them too"
                        ),
                    )
                if not restored:
                    # NOT a second fault count. R3 flagged this branch as an
                    # uncounted worst case, and it is not: total loss means
                    # `lost` is non-empty, so `if lost:` above has already
                    # counted it. Verified by tracing the branches rather than
                    # by reading the reviewer's reasoning — adding a count here
                    # would DOUBLE-count every total loss and inflate the very
                    # rate an operator is meant to alert on.
                    #
                    # Kept as a distinct log line because the two states differ
                    # in severity and the operator's next step differs with it.
                    logger.error(
                        "circuit_claim_restore_failed",
                        circuit_id=circuit.id,
                        layers=sorted(c.layer for c in held_before),
                        detail=(
                            "this circuit is active and steering but now holds "
                            "no claims — its layers can be taken by anyone"
                        ),
                    )
            raise
        if composed:
            await registry.mark_composed(circuit.id, set(composed))
            # LOUD: every override is logged naming both circuits and layers.
            logger.warning(
                "circuit_layer_overlap_ACCEPTED",
                circuit_id=circuit.id,
                circuit_name=circuit.name,
                composed_layers=composed,
                incumbents=[
                    {"id": cid, "name": n}
                    for cid, (n, _l) in verdict.incumbents.items()
                ],
                detail=(
                    "these layers now carry the SUMMED effect of more than "
                    "one circuit; the circuit-rung header is suppressed while "
                    "any layer is composed"
                ),
            )
        return composed


    async def _serve_full(
        self, circuit: Circuit, definition: CircuitDefinitionV1
    ) -> dict[str, Any]:
        """All referenced SAEs bound — delegate to Feature 12 serving."""
        # F18: ONE derivation. The MEMBERS and the INTENSITY come from the
        # plan, so this path and the dial cannot resolve either differently
        # (F14-R1-01 was exactly that divergence).
        #
        # R1-07: an earlier version of this comment also claimed the response's
        # `bound_layers` could no longer drift from the apply. It does not:
        # that field still reports `definition.layers()`, deliberately. The
        # FTASKS is explicit that any response-shape delta is a defect, not a
        # feature, and `bound_layers` is a CONTRACT field describing the
        # document's declared layers — not the claim set.
        #
        # The claim-set identity is real and is what the DIAL relies on for its
        # snapshot (F14-R2-01); it simply is not what this response field
        # reports. The comment asserted a guarantee the code below did not make,
        # which would have convinced the next reader that a drift was
        # impossible here.
        # R1-14: `AttachedSAEState()` directly, not `self._sae_service._sae_state`.
        # It is the same singleton — both inference call sites use it — and
        # reaching through another service's private attribute was the only
        # cross-service private access of its kind here.
        plan = CircuitSteeringEngine(AttachedSAEState()).plan_for(
            definition, circuit
        )
        members = plan.members
        edges = [e.model_dump(mode="json") for e in definition.edges]
        # R2-01: a plan whose intensity could not be derived carries
        # `UNSET_INTENSITY` (NaN), and NaN propagates SILENTLY through every
        # multiplication in the apply — poisoning every steering value rather
        # than failing. Reachable here whenever `circuit.intensity` is None and
        # the document declares no budget.
        #
        # R1-12 replaced a visible 0.0 with an invisible NaN and did not make
        # the one consumer check. Refuse instead: an activation that cannot
        # determine how hard to steer must not steer.
        if not plan.has_intensity:
            raise ValidationError(
                "Circuit has no serving intensity: the definition declares no "
                "budget and the circuit row carries none",
                details={"circuit_id": circuit.id},
            )
        intensity = plan.intensity
        # R3 finding 2: `activate` bumps for the whole logical action, so this
        # write must NOT bump as well — one activation advanced the epoch by 2,
        # and any request whose snapshot landed BETWEEN the two saw a spurious
        # mismatch, skipped its restore and stranded its transient λ in global
        # state permanently. Identical to the defect R1 fixed for
        # `set_intensity` and did not apply here.
        # F19: serve as an OWNER. Without this, a second circuit activating
        # clears the first's steering off every shared SAE — the co-tenant
        # silently stops while its row still reads active.
        outcome = self._sae_service.set_circuit_steering(
            members,
            intensity,
            edges=edges,
            authoritative=False,
            owner_id=f"circuit:{circuit.id}",
        )
        return {
            "serving_mode": "full",
            "bound_layers": definition.layers(),
            "applied_per_layer": outcome.applied_per_layer,
            # R3 finding 7: carry the epoch OUR write produced rather than
            # discarding it — without this the activate path has nothing to
            # compare and cannot report supersession at all.
            "applied_epoch": outcome.applied_epoch,
            "hazards": outcome.hazards,
            "warnings": outcome.clamp_warnings,
        }

    async def _serve_slices(
        self,
        circuit: Circuit,
        definition: CircuitDefinitionV1,
        bound_layers: list[int],
        verdicts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Incomplete SAE set — serve the per-layer cluster slice instead.

        A slice is an ordinary ``cluster-definition/v1``, so it goes through the
        UNCHANGED Feature 8 import path. The partial-rendering marker rides in
        display-only fields, so a slice can never be mistaken for the circuit.
        """
        if not bound_layers:
            offenders = [
                {
                    "layer": v["layer"],
                    "sae_id": v.get("sae_id"),
                    "reason": v.get("verdict"),
                }
                for v in verdicts
            ]
            raise SAESetIncompleteError(offenders)

        # Serve the first bound layer's slice (single-active semantics: one
        # cluster profile steers at a time).
        layer = bound_layers[0]
        slice_doc = self.to_layer_slice(
            definition,
            layer,
            circuit_rung_value=circuit.rung,
            fallback_intensity=circuit.intensity,
        )
        # ClusterService.import_definition takes a VALIDATED model (the raw
        # payload rides alongside for lossless storage) — passing the bare dict
        # crashed on `.name`. Validating here also means a malformed projection
        # surfaces as a structured error instead of an AttributeError.
        from miserver.api.schemas.cluster import ClusterDefinitionV1

        try:
            slice_model = ClusterDefinitionV1.model_validate(slice_doc)
        except PydanticValidationError as e:
            raise ValidationError(
                f"Circuit '{circuit.name}' could not be projected to an L{layer} "
                f"cluster slice: {e.error_count()} contract error(s)",
                details={"layer": layer, "errors": contract_errors(e, 5)},
            ) from e
        item = await self._cluster_service.import_definition(
            slice_model,
            raw_payload=slice_doc,
            activate=True,
            on_conflict="rename",
        )

        # ClusterService REPORTS its outcome, it does not raise: an incompatible
        # slice comes back as `imported_unbound` (activation explicitly skipped)
        # or `error`. Treating that as a successful serve would mark the circuit
        # active while the model runs completely unsteered — exactly the failure
        # the cluster path itself fixed in its own review. Fail closed.
        status = getattr(item, "status", None)
        profile_id = getattr(item, "profile_id", None)
        item_warnings = list(getattr(item, "warnings", []) or [])
        # A successful IMPORT is not a successful ACTIVATION: ClusterService
        # keeps status='imported' when activation itself raised, recording the
        # failure only as a warning. Checking the status alone would let the
        # circuit claim to serve while the model runs unsteered.
        activation_failed = any(
            "activation failed" in w.lower() or "activation requested but skipped" in w.lower()
            for w in item_warnings
        )
        if status != "imported" or not profile_id or activation_failed:
            raise SAESetIncompleteError(
                [
                    {
                        "layer": layer,
                        "sae_id": None,
                        "reason": (
                            "slice_activation_failed"
                            if activation_failed
                            else f"slice_import_{status or 'failed'}"
                        ),
                        "detail": getattr(item, "error", None) or "; ".join(item_warnings),
                    }
                ]
            )
        return {
            "serving_mode": "slice_fallback",
            "bound_layers": bound_layers,
            "slice_layer": layer,
            "slice_profile_id": profile_id,
            "warnings": [
                f"Only L{sorted(bound_layers)} of {definition.layers()} bound — serving "
                f"the L{layer} slice, a PARTIAL rendering of this circuit, not the "
                "whole circuit"
            ],
        }

    def to_layer_slice(
        self,
        definition: CircuitDefinitionV1,
        layer: int,
        *,
        circuit_rung_value: int | None = None,
        fallback_intensity: float | None = None,
    ) -> dict[str, Any]:
        """Project ONE layer of a circuit as a valid ``cluster-definition/v1``.

        Mirrors miWorkbench's ``to_layer_slice``: the partial-rendering marker
        travels ONLY in display fields (name suffix + ``provenance.source_note``)
        so the result is schema-identical to an ordinary cluster definition and
        the Feature 8 importer consumes it unchanged.
        """
        ref = definition.sae_for_layer(layer)
        members: list[dict[str, Any]] = []
        seen_idx: set[int] = set()
        for m in definition.members:
            if m.layer != layer:
                continue
            # A cluster_ref contributes its frozen expansion AND (if present)
            # its own feature — taking only one would silently drop the other.
            sources = list(m.expanded_members or [])
            if m.feature is not None:
                sources.append(m.feature)
            for feat in sources:
                # Dedupe: the same feature may appear standalone and inside a
                # referenced cluster; a cluster definition is keyed by index, so
                # a duplicate would last-write-win downstream.
                if feat.feature_idx in seen_idx:
                    continue
                seen_idx.add(feat.feature_idx)
                members.append(feat.model_dump(mode="json"))
        if not members:
            raise ValidationError(
                f"Circuit has no serveable members on L{layer}",
                details={"layer": layer},
            )

        # Always carry the circuit's GLOBAL intensity onto the slice, even when
        # the document declares no per-layer budget entry — dropping it would
        # silently serve the slice at the cluster default (λ=1.0) instead of the
        # authored λ.
        budget = None
        if definition.budget is not None:
            per_layer = definition.budget.layers.get(str(layer))
            budget = per_layer.model_dump(mode="json") if per_layer else {}
            budget["intensity"] = definition.budget.intensity
            budget["intensity_range"] = definition.budget.intensity_range
        elif fallback_intensity is not None:
            # No budget block at all: _serve_full would use circuit.intensity,
            # so the slice must too — otherwise the two modes silently disagree
            # on λ (the slice would take the cluster default of 1.0).
            budget = {"intensity": float(fallback_intensity)}

        rung_value = (
            circuit_rung_value
            if circuit_rung_value is not None
            else int(circuit_rung([e.rung for e in definition.edges]))
        )
        note = (
            f"projection_of='{definition.name}' circuit; parent_rung={rung_value}; "
            "partial_rendering=true — a slice is NOT the circuit"
        )[:500]

        # The cluster contract caps names at MAX_NAME (120) while a circuit name
        # may be 200 — truncate the base so the projection always validates
        # (a long name must not make the fallback impossible), leaving room for
        # the marker suffix and any " (2)" dedupe suffix.
        suffix = f" [L{layer} slice]"
        headroom = CLUSTER_MAX_NAME - len(suffix) - 6
        base = definition.name if len(definition.name) <= headroom else (
            definition.name[: max(headroom, 1)]
        )

        return {
            "kind": "mistudio.cluster-definition",
            "schema_version": "1",
            "name": f"{base}{suffix}",
            "narrative": definition.narrative,
            "model": definition.model.model_dump(mode="json"),
            "sae": ref.model_dump(mode="json") if ref else {"layer": layer},
            "members": members,
            "budget": budget,
            "provenance": {
                **definition.provenance.model_dump(mode="json"),
                "source_note": note,
            },
        }

    # F18: `_serving_members` was DELETED here. Its rules now live in
    # `CircuitSteeringEngine.serving_members` — the ONE derivation — and every
    # call site consumes a `ServingPlan` rather than re-deriving. No shim: a
    # forwarding stub would leave two names for one thing and invite the next
    # caller to pick the wrong one, which is how four derivations happened.

    async def deactivate(self, circuit_id: str) -> dict[str, Any]:
        """Stop serving a circuit and clear whatever is ACTUALLY steering.

        In ``slice_fallback`` mode the live steering belongs to the cluster
        profile the slice created, not to circuit steering — clearing only the
        latter would report success while the slice kept running.
        """
        circuit = await self.get(circuit_id)
        cleared = False
        #: R1-16: a failed clear must reach the CALLER, not only the logs.
        warnings: list[str] = []

        if circuit.serving_mode == "slice_fallback":
            slice_profile_id = (circuit.provenance or {}).get("slice_profile_id")
            if slice_profile_id and self._cluster_service is not None:
                try:
                    await self._cluster_service.deactivate(slice_profile_id)
                    cleared = True
                except Exception as e:
                    logger.warning(
                        "circuit_slice_profile_deactivate_failed",
                        profile_id=slice_profile_id,
                        error=str(e),
                    )
        if self._sae_service is not None:
            try:
                # R3 finding 3: `deactivate` bumps for the whole logical
                # action; bumping here too advanced the epoch by 2 for one
                # deactivation, stranding any restore snapshotted between them.
                # F19: release only THIS circuit's keys. The global clear
                # this replaces tore out every co-tenant's steering — a
                # circuit the operator never touched silently stopping while
                # its row still reads active, with nothing reporting it.
                #
                # `release_owner` returns the keys it dropped; an empty result
                # means this circuit owned nothing (a pre-F19 activation, or a
                # slice serve), so the legacy clear is the correct fallback.
                released = self._sae_service._sae_state.release_owner(
                    f"circuit:{circuit.id}"
                )
                if not released:
                    self._sae_service.clear_circuit_steering(authoritative=False)
                cleared = True
            except Exception as e:
                # F19 R1-16: `cleared_steering` is the operator's ONLY signal
                # that the model stopped, and it was not derived from the
                # outcome. A slice-branch success above sets `cleared = True`,
                # so a failure HERE left the stale True in place and the
                # response said `cleared_steering: true` while
                # `circuit_clear_steering_failed` sat in the logs and the model
                # kept steering.
                #
                # Force it false and say so in the warnings, so the claim
                # matches reality rather than the last branch that happened to
                # succeed. (The `# pragma: no cover` that excluded this path
                # from coverage is also gone — a failure path nobody measures
                # is a failure path nobody has run.)
                cleared = False
                warnings.append(
                    "Steering could NOT be cleared for this circuit — the "
                    f"model may still be steering: {e}"
                )
                logger.error(
                    "circuit_clear_steering_failed",
                    circuit_id=circuit.id,
                    error=str(e),
                    error_type=type(e).__name__,
                    exc_info=True,
                )

        self._disarm_edge_sensing()

        # F19 R1-03: RELEASE THE LAYER CLAIMS. Deactivation released the
        # steering owner and left the DB claim rows live forever.
        #
        # The consequence was unrecoverable by the operator: after
        # activate(cA) → deactivate(cA), cA's claim on L10 still reads live, so
        # activating cB on L10 is refused with cA named as the incumbent. The
        # obvious remedy — deactivate cA — is a NO-OP, because cA is already
        # inactive. L10 becomes permanently unclaimable, and the only signal is
        # a refusal naming a circuit that is plainly not running.
        #
        # The registry's own docstring names this exact failure and assigns
        # recovery to `reconcile()`, which now runs at startup (R1-01) — but a
        # restart is not an acceptable remedy for an ordinary deactivation.
        try:
            from miserver.services.circuit_claim_registry import CircuitClaimRegistry

            session = getattr(self.repository, "session", None)
            if session is not None:
                released_layers = await CircuitClaimRegistry(session).release(
                    circuit.id
                )
                if released_layers:
                    logger.info(
                        "circuit_layer_claims_released",
                        circuit_id=circuit.id,
                        layers=released_layers,
                    )
        except Exception as e:
            # Loud: an unreleased claim locks those layers against every future
            # activation, so this must never pass unnoticed.
            _note_claim_fault()
            logger.error(
                "circuit_layer_claim_release_failed",
                circuit_id=circuit.id,
                error=str(e),
                error_type=type(e).__name__,
                detail=(
                    "this circuit's layers remain claimed and will refuse "
                    "future activations until a restart reconciles them"
                ),
                exc_info=True,
            )

        await self.repository.deactivate(circuit.id)
        refreshed = await self.repository.get(circuit.id)
        # Feature 16: deactivation is authoritative
        AttachedSAEState().bump_steering_epoch('circuit_deactivate')
        result = {**self.summarize(refreshed), "cleared_steering": cleared}
        if warnings:
            result["warnings"] = warnings
        return result

    @staticmethod
    def _edge_sensing_layer_saes(layers: list[int]) -> dict:
        """layer -> LoadedSAE for the served layers, resolved once.

        ``by_layer`` returns None for an ambiguous layer (zero or more than
        one SAE attached), so an edge on that layer is reported unsensable
        rather than watched against a guessed basis.
        """
        from miserver.services.sae_service import AttachedSAEState

        state = AttachedSAEState()
        out: dict = {}
        for layer in layers:
            entry = state.by_layer(layer)
            if entry is not None:
                out[layer] = entry.sae
        return out

    def _arm_edge_sensing(
        self, circuit, definition, served_layers: list[int]
    ) -> list[str]:
        """Arm edge sensing when the operator has enabled it for this circuit."""
        if not getattr(circuit, "sensing_enabled", False):
            return []
        try:
            from miserver.api.dependencies import get_circuit_sensing_service

            layer_saes = self._edge_sensing_layer_saes(served_layers)
            if not layer_saes:
                return []
            unsensable = get_circuit_sensing_service().arm_for_circuit(
                circuit, definition, layer_saes
            )
            if unsensable:
                logger.info(
                    "circuit_edge_sensing_partial",
                    circuit_id=circuit.id,
                    unsensable=len(unsensable),
                )
        except Exception as e:
            # F19 R1-17: RETURN the failure, do not only log it.
            #
            # "Sensing is armed and nothing is co-firing" and "arming threw"
            # were indistinguishable to an operator: they enable sensing,
            # activate, get a clean success with no warning, and observe zero
            # edge events forever. `_release_co_tenants` in this same file
            # already returns a user-visible warning on its failure — the
            # pattern existed and was not applied here.
            logger.warning(
                "circuit_edge_sensing_arm_failed",
                circuit_id=getattr(circuit, "id", None),
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            return [
                "Edge sensing could not be armed for this circuit — it is "
                f"serving, but no edge events will be recorded: {e}"
            ]
        return []

    def _disarm_edge_sensing(self) -> None:
        try:
            import miserver.api.dependencies as deps

            service = deps._circuit_sensing_service
            if service is None or not service.is_armed:
                return
            from miserver.services.sae_service import AttachedSAEState

            state = AttachedSAEState()
            layer_saes = {e.layer: e.sae for e in state.entries()}
            service.disarm(layer_saes)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("circuit_edge_sensing_disarm_failed", error=str(e))

    async def set_intensity(
        self,
        circuit_id: str,
        intensity: float,
        *,
        acknowledge_unvalidated: bool = False,
    ) -> dict[str, Any]:
        """Set the global λ for a circuit, re-applying if it is serving.

        The stored document is parsed BEFORE the DB write: a corrupt document
        must not leave the persisted intensity changed while the model keeps
        steering at the old λ (a silent DB/GPU divergence).
        """
        circuit = await self.get(circuit_id)
        serving_full = circuit.is_active and circuit.serving_mode == "full"

        # 2026-10-18 (GPU, 019 serve leg): this path applied the operator's λ RAW. On a circuit
        # calibrated to [0.4, 1.0], PUT 1.5 was stored and served at 1.5 — past the cliff, output
        # visibly degraded — while the per-request dial clamps the same value to 1.0. One envelope
        # for both dials: THE resolver the /v1 dial and `dial_range` use (0 = off stays allowed).
        from miserver.services.inference_service import InferenceService

        # ENH-018 049 (FR-049.11, the cluster rule): a dial outside the authored range is REFUSED before anything
        # is stored. It used to be stored clamped with a warning, so the operator's number never took effect.
        requested = float(intensity)
        resolved = InferenceService._resolve_circuit_intensity(requested, circuit)
        if resolved is not None and float(resolved) != requested:
            rng = self.dial_range(circuit)
            span = f"[{rng[0]:g}, {rng[1]:g}]" if rng else "its range"
            raise ValidationError(
                f"Intensity {requested:g} is outside this circuit's dial range {span}; nothing was changed. "
                "Choose a value inside the range (0 turns steering off).",
                details={"circuit_id": circuit.id, "intensity": requested, "range": rng},
            )
        intensity = requested
        clamp_warning: str | None = None

        # ENH-018 049 (FR-049.11): a dial at which a member would leave the steering range is refused before the
        # DB write (it was stored and then clamped per member at serve, turning the direction).
        from miserver.core.document_versions import member_strengths
        from miserver.core.steering_range import check_dial
        from miserver.core.steering_sign import directional

        # 049-C review F6: a document whose members cannot be read is refused here, before the DB write. It used to
        # fall back to no members, so an inactive circuit (never parsed below) stored a dial nothing had checked.
        try:
            authored = [(f, lay, directional(st, sg)) for f, lay, st, sg in member_strengths(circuit.circuit_meta or {})]
        except ValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised as the structured refusal
            raise ValidationError(
                f"Circuit '{circuit.name}' has a stored definition whose members cannot be read; nothing was "
                "changed. Re-import it from miWorkbench.",
                details={"circuit_id": circuit.id, "reason": type(exc).__name__},
            ) from exc
        check_dial(authored, intensity, where="circuit set intensity")

        # The evidence gate must hold by CONSTRUCTION, not merely because
        # activation checked it once: re-applying steering here is a fresh arm
        # of the circuit (e.g. after a restart left a stale active row), so an
        # unvalidated circuit must not reach the model without an ack.
        if serving_full and not is_validated(circuit.rung) and not acknowledge_unvalidated:
            raise UnvalidatedCircuitError(
                f"Circuit '{circuit.name}' is {rung_language(circuit.rung)} "
                f"(rung {circuit.rung}), not causally validated. Re-send with "
                f"acknowledge_unvalidated=true to re-apply its steering.",
                details={
                    "circuit_id": circuit.id,
                    "rung": circuit.rung,
                    "rung_language": rung_language(circuit.rung),
                    "next_step": rung_next_step(circuit.rung),
                },
            )

        definition = self._parse_stored(circuit) if serving_full else None

        # Re-applying is a fresh arm (above), so the late-bind rule holds here as at activation: refused before
        # the DB write, so a refused dial changes neither the row nor the steering.
        if definition is not None:
            state = AttachedSAEState()
            mismatches = late_bind_weight_mismatches(
                circuit, definition,
                [e for e in (state.by_layer(layer) for layer in definition.layers()) if e is not None],
            )
            if mismatches:
                logger.warning("circuit_late_bind_refused_other_weights", circuit_id=circuit.id,
                               layers=[m["layer"] for m in mismatches], path="set_intensity")
                raise ValidationError(
                    late_bind_refusal_text(circuit, mismatches),
                    details={"circuit_id": circuit.id, "late_bind_weights_mismatch": mismatches},
                )

        await self.repository.update(circuit.id, intensity=float(intensity))
        refreshed = await self.repository.get(circuit.id)

        reapplied = False
        #: F18 R3-07: distinct from `reapplied`. A FAILED apply also leaves
        #: `reapplied` False, and the `if not reapplied` bump below then treats
        #: it as the authoritative write — advancing the steering epoch for an
        #: action that did not land. Every in-flight request whose snapshot
        #: straddles that bump sees a mismatch, SKIPS ITS RESTORE, and strands
        #: its transient per-request λ in global state permanently. A failed
        #: operator dial should change nothing; instead it silently made other
        #: requests' overrides permanent.
        #:
        #: So the bump is owned by the branches that legitimately have nothing
        #: else to bump (slice-fallback, no-op) — not by "anything that didn't
        #: set reapplied".
        apply_failed = False
        #: F18 R3-08. Bound on exactly two paths — a successful apply (from the
        #: outcome) and the authoritative bump — and read unconditionally at
        #: `still_current` below. The FAILED-apply path reached that read with
        #: it unbound: `UnboundLocalError`, raised out of a method whose entire
        #: contract on this path is "report the divergence rather than letting
        #: an exception imply nothing landed" — AFTER the DB write committed.
        #:
        #: It was latent before R3-07 only because the unconditional
        #: `if not reapplied` bump happened to bind it as a side effect. Fixing
        #: the epoch bug exposed it, which is the argument for fixing the
        #: pre-existing defect rather than only the regression.
        #:
        #: Seeded from the LIVE epoch: nothing of ours landed, so "is the live
        #: epoch still what our action produced" is truthfully answered by
        #: whatever is live right now.
        applied_epoch = AttachedSAEState().steering_epoch
        warnings: list[str] = [clamp_warning] if clamp_warning else []
        if serving_full and definition is not None:
            # R2: the DB write above already committed the new intensity, so a
            # raise here leaves persisted λ diverging from live steering — the
            # very divergence the parse-before-write ordering exists to prevent.
            # Report it rather than letting the exception imply nothing landed.
            try:
                _outcome = self._sae_service.set_circuit_steering(
                    CircuitSteeringEngine.serving_members(definition),
                    float(intensity),
                    edges=[e.model_dump(mode="json") for e in definition.edges],
                )
                reapplied = True
                # R2 finding 12: take the epoch OUR write produced from the
                # OUTCOME. Re-reading `steering_epoch` afterwards names
                # whoever wrote LAST, so a second operator landing in that gap
                # made `still_current` compare equal and report success for a
                # value already superseded. A stub outcome without the field
                # degrades to a live read (the weaker pre-R2 behaviour).
                _epoch = getattr(_outcome, "applied_epoch", None)
                # Must be an int: a stub/mock outcome yields a truthy sentinel
                # that would never equal the real counter, silently reporting
                # every clean write as superseded. Fall back to a live read
                # (the weaker pre-R2 behaviour) rather than trusting it.
                applied_epoch = (
                    _epoch if isinstance(_epoch, int) and not isinstance(_epoch, bool)
                    else AttachedSAEState().steering_epoch
                )
            except Exception as exc:
                apply_failed = True
                logger.warning(
                    "circuit_set_intensity_apply_failed",
                    circuit_id=circuit.id, error=str(exc),
                    error_type=type(exc).__name__, exc_info=True,
                )
                warnings.append(
                    f"The intensity was recorded but could not be applied to "
                    f"the model: {exc}. Persisted and live steering now differ."
                )
        elif refreshed.is_active and refreshed.serving_mode == "slice_fallback":
            # The slice is served by a cluster profile that owns its own λ, so
            # this dial did NOT reach the model. Say so rather than reporting a
            # new intensity the steering never received.
            warnings.append(
                "This circuit is serving a per-layer slice; the slice's cluster "
                "profile keeps its own intensity, so this dial was recorded but "
                "not applied. Adjust the slice cluster's intensity instead."
            )
        # Feature 16: an intensity change is authoritative. R1: when the
        # steering call above ran it ALREADY bumped, so bumping again made one
        # operator action advance the epoch by 2 and any snapshot taken between
        # the two saw a spurious mismatch. Bump here only when nothing else
        # did (the slice-fallback and no-op branches), and either way capture
        # the epoch OUR action produced so the check below tests whether
        # something landed AFTER us rather than reporting our own bump.
        if not reapplied and not apply_failed:
            # Nothing above bumped (slice-fallback / no-op), so this action is
            # the authoritative write and owns the bump. R3-07: a FAILED apply
            # is excluded — it landed nothing, so bumping would strand every
            # in-flight request's transient λ (see `apply_failed` above).
            applied_epoch = AttachedSAEState().bump_steering_epoch(
                "circuit_set_intensity"
            )
        # `reapplied: true` used to be unconditional whenever the steering call
        # was made — an affirmative claim that survived an in-flight request
        # restoring the pre-request snapshot over it moments later. It now
        # means what a caller reads it to mean: the value is live.
        # R2: the epoch GUARD is what makes this truthful, not a ledger.
        #
        # R1 added a "revert ledger" so this could detect a restore having
        # overwritten us. That mechanism was structurally incapable of working:
        # the restore only recorded when saved == current (i.e. when NOTHING
        # bumped), while applied_epoch here is always post-bump — so the two
        # conditions were mutually exclusive by construction, and the ledger
        # also fired FALSE POSITIVES on ordinary idle traffic.
        #
        # It was also unnecessary. Once the guard works, an in-flight restore
        # CANNOT revert us: our bump advances the epoch, the restore sees the
        # mismatch, and it skips. The only way this write stops being live is
        # another AUTHORITATIVE write landing after ours — which is exactly
        # what the epoch comparison below detects.
        still_current = AttachedSAEState().steering_epoch == applied_epoch
        if reapplied and not still_current:
            warnings.append(
                "The intensity was applied but immediately superseded by "
                "another authoritative steering change; it is not live."
            )
        return {
            **self.summarize(refreshed),
            "reapplied": reapplied and still_current,
            "superseded": bool(reapplied and not still_current),
            "warnings": warnings,
        }

    async def delete(self, circuit_id: str) -> dict[str, Any]:
        circuit = await self.get(circuit_id)
        if circuit.is_active:
            await self.deactivate(circuit.id)
        await self.repository.delete(circuit.id)
        return {"circuit_id": circuit_id, "deleted": True}

    # ── Export ─────────────────────────────────────────────────────────────

    async def export_definition(self, circuit_id: str) -> dict[str, Any]:
        """Re-export the circuit LOSSLESSLY (the raw stored document)."""
        circuit = await self.get(circuit_id)
        # ENH-018 049 (FR-049.11): a stored document outside the range (imported before the rule) is refused at
        # export, so it cannot travel on.
        from miserver.core.document_versions import check_range

        check_range(circuit.circuit_meta or {}, where="export")
        return circuit.circuit_meta

    # ── Helpers ────────────────────────────────────────────────────────────

    async def _dedupe_name(self, name: str, on_conflict: str) -> str:
        existing = await self.repository.get_by_name(name)
        if existing is None:
            return name
        if on_conflict == "fail":
            raise ValidationError(
                f"A circuit named '{name}' already exists", details={"name": name}
            )
        for n in range(2, MAX_NAME_DEDUPE_ATTEMPTS + 2):
            candidate = f"{name} ({n})"
            if await self.repository.get_by_name(candidate) is None:
                return candidate
        raise ValidationError(
            f"Could not find a free name for '{name}' after "
            f"{MAX_NAME_DEDUPE_ATTEMPTS} attempts",
            details={"name": name},
        )
