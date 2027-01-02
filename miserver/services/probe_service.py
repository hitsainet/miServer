"""Importing and storing probe definitions (Feature 24, FR-24.1).

The RAW document is stored verbatim in `Probe.definition` so a re-export is lossless: pydantic's
parsed form would drop additive fields a newer miWorkbench emits, and a document that loses fields on
a round trip is not the document that was published.

The typed columns beside it are a PROJECTION for queries and the arm-time identity check. When they
could disagree, the definition wins — nothing here writes a projected column without writing the
definition in the same call.

⚠ `on_conflict` is **`rename|fail`**, matching circuits and clusters. The FPRD said
`rename|replace|refuse`, which matched nothing in this repository. `refuse` is `fail` renamed, and
`replace` was rejected on merit: overwriting a definition in place while that probe is ARMED would
change the detector underneath a running monitor, while every event before and after kept the same
`probe_id` — so the event history would describe two different detectors as one. Re-importing a
rebuilt definition goes disarm → delete → import.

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

from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from pydantic import ValidationError as PydanticValidationError

from miserver.api.schemas.probe import KIND, ProbeDefinitionV1
from miserver.api.schemas.probe_v2 import INPUT_KINDS, KIND_V2, ProbeDefinitionV2
from miserver.core.config import settings
from miserver.core.error_reference import contract_errors
from miserver.core.errors import ValidationError
from miserver.core.probe_labels import behaviour_of, behaviour_version_of
from miserver.db.models.probe import Probe
from miserver.db.repositories.probe_repository import ProbeRepository

logger = logging.getLogger(__name__)

MAX_NAME_DEDUPE_ATTEMPTS = 50
VALID_ORIGINS = ("file", "hub", "mcp")


class ProbeService:
    """Import, list and delete probes. Arming lives in `ProbeRuntimeService` (phase 4)."""

    def __init__(self, repository: ProbeRepository) -> None:
        self.repository = repository
        #: The last v2 import's size facts (`ceiling`, `free_bytes`), read by the import route's answer.
        self.last_import_facts: dict[str, Any] | None = None

    async def import_definition(self, payload: dict[str, Any], **kwargs: Any) -> Probe:
        """`_import_definition` plus its lifecycle record (038 FR-38.20): `import` on success, the
        refusal's CODE otherwise. Never any text of the payload."""
        from miserver import telemetry

        self.last_import_facts = None  # a v1 import after a v2 one must not answer the v2's facts
        try:
            probe = await self._import_definition(payload, **kwargs)
        except Exception as exc:
            telemetry.lifecycle_refused(None, "import", exc)
            raise
        telemetry.emit_lifecycle(probe, "import")
        await self._refresh_members()
        return probe

    async def _refresh_members(self) -> None:
        """039: the per-key member map (`set` blocks read it with no database read per request)
        follows every import and delete. Never raises."""
        session = getattr(self.repository, "session", None)
        if session is None:
            return
        from miserver.services import probe_selection

        await probe_selection.refresh_member_counts(session)

    async def _check_catalogue_limit(self) -> None:
        """039 FR-39.15: `PROBE_MAX_IMPORTED` refuses at limit + 1, before anything is written."""
        from miserver.core.config import settings
        from miserver.core.errors import CatalogueLimitError

        import inspect

        count = getattr(self.repository, "count", None)
        if count is None or not inspect.iscoroutinefunction(count):
            return  # a stand-in repository with no count (unit tests of other gates)
        limit = int(settings.PROBE_MAX_IMPORTED)
        if await count() >= limit:
            raise CatalogueLimitError(
                f"{limit} probes are imported, the most this deployment allows; delete one first",
                details={"limit": "PROBE_MAX_IMPORTED", "value": limit, "source": "global"},
            )

    async def _import_definition(
        self,
        payload: dict[str, Any],
        *,
        raw_bytes: int | None = None,
        on_conflict: str = "rename",
        origin: str = "file",
    ) -> Probe:
        """Validate and store a probe definition.

        Gates run in a deliberate order: size before parsing (a hostile payload should not be
        walked at all), kind before schema (so a circuit definition posted here gets
        `UNKNOWN_KIND` rather than forty confusing field errors), then the full contract: miServer's
        mirror of it, then the vendored schema itself (DEBT-044-a), which is stricter.
        """
        if raw_bytes is not None and raw_bytes > settings.PROBE_MAX_IMPORT_BYTES:
            raise ValidationError(
                f"Probe definition exceeds the {settings.PROBE_MAX_IMPORT_BYTES} byte cap",
                details={
                    "bytes": raw_bytes,
                    "max_bytes": settings.PROBE_MAX_IMPORT_BYTES,
                    "code": "PAYLOAD_TOO_LARGE",
                },
            )

        if origin not in VALID_ORIGINS:
            raise ValidationError(
                f"Unknown origin {origin!r} — expected one of {', '.join(VALID_ORIGINS)}",
                details={"origin": origin},
            )

        kind = (payload or {}).get("kind")
        if kind == KIND_V2:
            # 055 FR-055.3: one reader per kind; v1 below is unchanged.
            return await self._import_v2(payload, raw_bytes=raw_bytes, on_conflict=on_conflict, origin=origin)
        if kind != KIND:
            # Checked before the schema so posting a circuit definition here says what is wrong
            # rather than producing a wall of field errors about a document of another shape.
            raise ValidationError(
                f"Unknown kind {kind!r} — expected {KIND!r} or {KIND_V2!r}",
                details={"kind": kind, "code": "UNKNOWN_KIND", "expected": [KIND, KIND_V2]},
            )

        try:
            definition = ProbeDefinitionV1.model_validate(payload)
        except PydanticValidationError as exc:
            raise ValidationError(
                "Probe definition does not conform to mistudio.probe-definition/v1",
                # `contract_errors` (12.5a F4 + R1): plain JSON (a `ValueError` validator's
                # `ctx.error` as text, not an object that renders as a 500) and no `input` (a
                # model-level validator's `input` is the WHOLE document, test-vector text included).
                details={"errors": contract_errors(exc, 20)},
            ) from exc

        # DEBT-044-a (operator 2026-11-28): the vendored contract itself. The mirror above is looser (it let
        # evaluations without `dataset`, extra provenance keys and a single test vector through); it runs first so
        # a document both refuse keeps the mirror's detailed refusal, and this refuses what only the contract does.
        from miserver.ml.probe_architectures import capabilities
        from miserver.services.probe_definition_schema import schema_errors

        off_schema = schema_errors(payload)
        if off_schema:
            raise ValidationError(
                "Probe definition does not conform to mistudio.probe-definition/v1",
                details={"errors": off_schema, "schema": "docs/schemas/probe-definition-v1.json"},
            )

        # 038 FR-38.7: both identity digests, computed ONCE here from the raw document (parsed
        # values, so the stored JSONB form cannot change them) and never per request. `None` for a
        # definition carrying a number JCS cannot write.
        from miserver.services.probe_digest import IDENTITY_ALGORITHM, digests_of

        detector_digest, decision_digest = digests_of(payload)
        # R-039 (D38.28/D38.29): a carried `identity` is VERIFIED before anything is written — the
        # producer's digests are stored only when miServer reproduces them from the same document.
        identity = definition.identity
        if identity is not None:
            self._verify_identity(identity.model_dump(), detector_digest, decision_digest)

        await self._check_catalogue_limit()
        name = await self._dedupe_name(definition.name, on_conflict)

        probe = await self.repository.create(
            id=f"pr_{uuid.uuid4().hex[:12]}",
            name=name,
            definition=payload,  # RAW document — lossless re-export
            hf_id=definition.model.hf_id,
            revision=definition.model.revision,
            d_model=definition.model.d_model,
            n_layers=definition.model.n_layers,
            template_sha256=definition.model.chat_template_sha256,
            layer=definition.read.layer,
            rule=definition.aggregation.rule,
            streamable=definition.aggregation.streamable,
            scope=definition.scope,
            basis=definition.basis,
            sae_ref=payload.get("sae"),
            threshold=definition.decision.threshold,
            target_fpr=definition.decision.target_fpr,
            rung=definition.evidence.rung,
            definition_acknowledgement=(
                definition.evidence.acknowledgement.model_dump()
                if definition.evidence.acknowledgement is not None
                else None
            ),
            provenance={**(payload.get("provenance") or {}), "origin": origin},
            # Feature 36 (D18, D23): a projection of `definition.behaviour.key`, read from the RAW
            # document — the hand mirror may not know the field yet (it is `extra="allow"`, so it
            # is kept either way), and the definition is the source of truth.
            behaviour_key=behaviour_of(payload)["key"] if behaviour_of(payload) else None,
            # 039 S1: and its version (NULL = uncatalogued, a version of its own for the selector).
            behaviour_version=behaviour_version_of(payload),
            detector_digest=detector_digest,
            detector_digest_source=(
                "producer" if identity is not None
                else "computed" if detector_digest else "unknown"
            ),
            identity_algorithm=IDENTITY_ALGORITHM if detector_digest else None,
            producer_detector_digest=identity.detector_digest if identity is not None else None,
            decision_digest=decision_digest,
            # miWorkbench's revision of the bar, when it stated one; never miServer's threshold_revision.
            decision_revision=identity.decision_revision if identity is not None else None,
            # 055 (migration 051): a v1 row is a linear head with inline weights, ready at import.
            definition_kind=KIND,
            architecture_type="linear",
            capabilities=capabilities("linear").as_dict(),
            parameter_count=(len(definition.head.weights) + 1
                             + len(definition.head.attention_query or ())),
            head_sha256=None,
            head_bytes=None,
            head_state="ready",
            armed=False,
        )
        logger.info(
            "probe_imported id=%s name=%s model=%s layer=%s rule=%s rung=%s origin=%s",
            probe.id,
            probe.name,
            probe.hf_id,
            probe.layer,
            probe.rule,
            probe.rung,
            origin,
        )
        return probe

    async def _import_v2(
        self,
        payload: dict[str, Any],
        *,
        raw_bytes: int | None = None,
        on_conflict: str = "rename",
        origin: str = "file",
    ) -> Probe:
        """Validate and store a `mistudio.probe-definition/v2` document (055 FR-055.2/.3, FTDD §6.7 steps 4-7).

        Order: the input kind (a kind this server does not read is refused `reason: "input_kind"` before forty field
        errors about blocks that kind does not have), the mirror (capabilities re-derived inside it; a reserved or
        unknown architecture and a capability claim this server does not derive raise their own coded refusals),
        then the vendored v2 schema. The head is a REFERENCE: the row is written with `head_state = "awaiting_weights"`
        until the weights file arrives (`PUT /api/probes/{id}/weights`, FTASKS 3.3), unless the store already holds
        that digest (`_head_state_for`).
        """
        from miserver.ml.probe_architectures import capabilities
        from miserver.services.probe_definition_schema import schema_errors, schema_file
        from miserver.services.probe_digest import IDENTITY_ALGORITHM, digests_of

        input_kind = ((payload.get("input") or {}) if isinstance(payload.get("input"), dict) else {}).get("kind")
        if input_kind is not None and input_kind not in INPUT_KINDS:
            raise ValidationError(
                f"Input kind {input_kind!r} is not one this server reads ({', '.join(INPUT_KINDS)})",
                details={"reason": "input_kind", "input_kind": input_kind, "served": list(INPUT_KINDS),
                         "code": "VALIDATION_ERROR"},
            )
        try:
            definition = ProbeDefinitionV2.model_validate(payload)
        except PydanticValidationError as exc:
            raise ValidationError(
                f"Probe definition does not conform to {KIND_V2}",
                details={"errors": contract_errors(exc, 20), "schema": schema_file(KIND_V2)},
            ) from exc
        off_schema = schema_errors(payload, kind=KIND_V2)
        if off_schema:
            raise ValidationError(
                f"Probe definition does not conform to {KIND_V2}",
                details={"errors": off_schema, "schema": schema_file(KIND_V2)},
            )

        arch_type = definition.architecture_type
        params = definition.architecture.params if definition.architecture is not None else None
        weights = definition.head.weights_file
        # FTASKS 3.2/3.2a (FR-055.5, D-055-SIZE): the declared tensors against the layout the block implies, the
        # declared bytes against its window, and declared + definition bytes against the ceiling. All before a row.
        self.last_import_facts = await self._check_declared_head(payload, definition, raw_bytes)

        detector_digest, decision_digest = digests_of(payload)
        identity = definition.identity
        if identity is not None:
            self._verify_identity(identity.model_dump(), detector_digest, decision_digest)

        await self._check_catalogue_limit()
        name = await self._dedupe_name(definition.name, on_conflict)
        probe = await self.repository.create(
            id=f"pr_{uuid.uuid4().hex[:12]}",
            name=name,
            definition=payload,
            hf_id=definition.model.hf_id,
            revision=definition.model.revision,
            d_model=definition.model.d_model,
            n_layers=definition.model.n_layers,
            template_sha256=definition.model.chat_template_sha256,
            layer=definition.read.layer,
            rule=definition.aggregation.rule,
            streamable=definition.aggregation.streamable,
            scope=definition.scope,
            basis=definition.basis,
            sae_ref=payload.get("sae"),
            threshold=definition.decision.threshold,
            target_fpr=definition.decision.target_fpr,
            rung=definition.evidence.rung,
            definition_acknowledgement=(
                definition.evidence.acknowledgement.model_dump()
                if definition.evidence.acknowledgement is not None
                else None
            ),
            provenance={**(payload.get("provenance") or {}), "origin": origin},
            behaviour_key=behaviour_of(payload)["key"] if behaviour_of(payload) else None,
            behaviour_version=behaviour_version_of(payload),
            detector_digest=detector_digest,
            detector_digest_source=(
                "producer" if identity is not None
                else "computed" if detector_digest else "unknown"
            ),
            identity_algorithm=IDENTITY_ALGORITHM if detector_digest else None,
            producer_detector_digest=identity.detector_digest if identity is not None else None,
            decision_digest=decision_digest,
            decision_revision=identity.decision_revision if identity is not None else None,
            definition_kind=KIND_V2,
            architecture_type=arch_type,
            capabilities=capabilities(arch_type, params.model_dump() if params is not None else None).as_dict(),
            parameter_count=params.parameter_count if params is not None else None,
            head_sha256=weights.sha256,
            head_bytes=weights.bytes,
            head_state=self._head_state_for(weights.sha256),
            # 056 (amendment 2026-12-28): a steerable barrier's steer-parity sidecar, awaited like the head.
            **self._steer_parity_columns(definition),
            armed=False,
        )
        # FTID 7.2: the stored projection is the document's own block.
        assert probe.architecture_type == arch_type
        logger.info(
            "probe_imported id=%s name=%s kind=v2 architecture=%s head_state=%s model=%s layer=%s origin=%s",
            probe.id, probe.name, arch_type, probe.head_state, probe.hf_id, probe.layer, origin,
        )
        return probe

    @staticmethod
    def _steer_parity_columns(definition: Any) -> dict[str, Any]:
        """`steer_parity_sha256/bytes/state` for a definition naming `steering.parity_file`; NULLs otherwise. `ready`
        when the store already holds that digest (another probe uploaded the same file), else `awaiting_sidecar`."""
        from miserver.services.probe_head_store import get_probe_head_store

        ref = definition.steering.parity_file if getattr(definition, "steering", None) is not None else None
        if ref is None:
            return {"steer_parity_sha256": None, "steer_parity_bytes": None, "steer_parity_state": None}
        return {"steer_parity_sha256": ref.sha256, "steer_parity_bytes": ref.bytes,
                "steer_parity_state": "ready" if get_probe_head_store().has(ref.sha256) else "awaiting_sidecar"}

    def _head_state_for(self, sha256: str) -> str:
        """`ready` when the head store already holds `sha256` (another probe uploaded the same file), else
        `awaiting_weights` (FTDD §6.7 step 7)."""
        from miserver.services.probe_head_store import get_probe_head_store

        return "ready" if get_probe_head_store().has(sha256) else "awaiting_weights"

    async def _check_declared_head(self, payload: dict[str, Any], definition: Any,
                                   raw_bytes: int | None) -> dict[str, Any]:
        """The v2 size gates (FR-055.5; FTID §3.6). Returns the answer's facts: `ceiling`, `free_bytes`.

        1. the declared tensor list equals `probe_weights_layout.expected(architecture, d_model)`
           (`PROBE_HEAD_TENSOR_MISMATCH`, reason names|shape|dtype);
        2. the declared byte count lies in the layout's window (`PROBE_HEAD_SIZE_MISMATCH`, `declared_size`);
        3. declared + definition bytes ≤ the resolved ceiling (`PROBE_HEAD_TOO_LARGE`); skipped when none resolves
           (the answer then carries `ceiling: null`; the upload refuses `PROBE_HEAD_CEILING_UNKNOWN` until one does).

        056 (amendment 2026-12-28): a steer-parity sidecar (`steering.parity_file`) is held to its own window
        (`PROBE_HEAD_SIZE_MISMATCH`, `file: steer_parity`) and counted in 3's total, as miWorkbench 070 counts it in
        the built total (D069-14).
        """
        import json
        import shutil

        from miserver.core.errors import (
            ProbeHeadSizeMismatchError,
            ProbeHeadTensorMismatchError,
            ProbeHeadTooLargeError,
        )
        from miserver.ml.probe_weights_layout import compare_declared, declared_window, expected
        from miserver.services import probe_head_ceiling

        weights = definition.head.weights_file
        arch = payload.get("architecture") if isinstance(payload.get("architecture"), dict) else None
        try:
            layout = expected(arch, definition.model.d_model)
        except ValueError as exc:
            raise ProbeHeadTensorMismatchError(
                f"No weights layout for this architecture block: {exc}",
                details={"reason": "names", "fix": "Export the probe with a served architecture."},
            ) from None
        mismatch = compare_declared(layout, [t.model_dump() for t in weights.tensors])
        if mismatch is not None:
            raise ProbeHeadTensorMismatchError(
                f"head.weights_file.tensors is not the layout this architecture implies ({mismatch['reason']})",
                details={**mismatch, "fix": "Re-export the probe: the tensor list follows from the architecture block."},
            )
        lo, hi = declared_window(layout)
        if not lo <= weights.bytes <= hi:
            raise ProbeHeadSizeMismatchError(
                f"head.weights_file.bytes {weights.bytes} is outside {lo}..{hi}, the sizes this layout allows",
                details={"reason": "declared_size", "declared": weights.bytes, "lo": lo, "hi": hi,
                         "data_bytes": layout.data_bytes, "header_bound": layout.header_bound,
                         "fix": "Re-export the probe: the declared size must be the weights file's real size."},
            )
        parity_bytes = self._check_declared_steer_parity(definition)
        definition_bytes = raw_bytes if raw_bytes is not None else len(
            json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        session = getattr(self.repository, "session", None)
        ceiling = await probe_head_ceiling.resolve(payload.get("model"), session)
        if ceiling is not None and weights.bytes + parity_bytes + definition_bytes > ceiling.bytes:
            sidecar = f" + steer-parity file {parity_bytes}" if parity_bytes else ""
            raise ProbeHeadTooLargeError(
                f"the probe needs {weights.bytes + parity_bytes + definition_bytes} bytes (weights {weights.bytes}"
                f"{sidecar} + definition {definition_bytes}); the ceiling is {ceiling.bytes} ({ceiling.source})",
                details={"declared": weights.bytes, "definition_bytes": definition_bytes, "ceiling": ceiling.bytes,
                         "ceiling_source": ceiling.source, "setting": "PROBE_HEAD_MAX_BYTES",
                         **({"steer_parity_bytes": parity_bytes} if parity_bytes else {}),
                         "fix": "Export a smaller head, or ask the operator to set PROBE_HEAD_MAX_BYTES."},
            )
        free: int | None
        try:
            from miserver.services.checkpoint_store import _existing_ancestor
            from pathlib import Path

            free = shutil.disk_usage(_existing_ancestor(Path(settings.PROBE_HEADS_ROOT))).free
        except OSError:
            free = None
        return {"ceiling": ceiling.as_dict() if ceiling is not None else None,
                "free_bytes": free, "repo_id": definition.model.hf_id}

    @staticmethod
    def _check_declared_steer_parity(definition: Any) -> int:
        """The declared steer-parity sidecar's bytes (0 when none is named) after holding them to its layout's window
        (056, amendment 2026-12-28): `PROBE_HEAD_SIZE_MISMATCH` (`declared_size`, `file: steer_parity`)."""
        from miserver.core.errors import ProbeHeadSizeMismatchError, ProbeHeadTensorMismatchError
        from miserver.ml.probe_weights_layout import declared_window, steer_parity_layout

        ref = definition.steering.parity_file if getattr(definition, "steering", None) is not None else None
        if ref is None:
            return 0
        try:
            layout = steer_parity_layout([t.model_dump() for t in ref.tensors], definition.model.d_model)
        except ValueError as exc:
            raise ProbeHeadTensorMismatchError(
                f"steering.parity_file.tensors is not a steer-parity layout: {exc}",
                details={"reason": "names", "file": "steer_parity",
                         "fix": "Re-export the probe: the steer-parity file holds case.{i}.h_prev|h_t|h_new."},
            ) from None
        lo, hi = declared_window(layout)
        if not lo <= ref.bytes <= hi:
            raise ProbeHeadSizeMismatchError(
                f"steering.parity_file.bytes {ref.bytes} is outside {lo}..{hi}, the sizes its cases allow",
                details={"reason": "declared_size", "file": "steer_parity", "declared": ref.bytes, "lo": lo,
                         "hi": hi, "data_bytes": layout.data_bytes, "header_bound": layout.header_bound,
                         "fix": "Re-export the probe: the declared size must be the steer-parity file's real size."},
            )
        return int(ref.bytes)

    @staticmethod
    def _verify_identity(carried: dict[str, Any], detector: Optional[str],
                         decision: Optional[str]) -> None:
        """Raise the 409 for a carried identity miServer cannot reproduce (import and hub import)."""
        from miserver.core.errors import (
            ProbeIdentityAlgorithmUnknownError,
            ProbeIdentityMismatchError,
        )
        from miserver.services.probe_digest import identity_refusal

        refusal = identity_refusal(carried, detector, decision)
        if refusal is None:
            return
        details = {k: v for k, v in refusal.items() if k != "refused"}
        if refusal["refused"] == "identity_algorithm_unknown":
            raise ProbeIdentityAlgorithmUnknownError(
                f"identity.algorithm {refusal['algorithm']!r} is not one this server can verify "
                f"({', '.join(refusal['supported'])})",
                details=details,
            )
        raise ProbeIdentityMismatchError(
            f"identity.{refusal['field']} is not this document's own: carried "
            f"{refusal['carried']}, recomputed {refusal['recomputed']}",
            details=details,
        )

    async def delete(self, probe_id: str) -> bool:
        """Delete a probe and its events. Returns False when it did not exist.

        ⚠ Refuses while armed. Deleting an armed probe would leave a hook installed against a row
        that no longer exists, and the next request would score into nothing.
        """
        probe = await self.repository.get(probe_id)
        if probe is None:
            return False
        from miserver import telemetry

        if probe.armed:
            refusal = ValidationError(
                f"Probe '{probe.name}' is armed; disarm it before deleting",
                details={"probe_id": probe_id, "armed": True},
            )
            telemetry.lifecycle_refused(probe, "delete", refusal)
            raise refusal
        # 056 FR-056.33: armed to steer (live, or standing for a later load) → `BARRIER_STEER_ARMED`.
        from miserver.services import barrier_steer_arming

        try:
            await barrier_steer_arming.refuse_if_armed(getattr(self.repository, "session", None), probe_id,
                                                       "delete it")
        except Exception as refusal:
            telemetry.lifecycle_refused(probe, "delete", refusal)
            raise
        head_sha256 = getattr(probe, "head_sha256", None)
        parity_sha256 = getattr(probe, "steer_parity_sha256", None)
        await self.repository.delete(probe)
        logger.info("probe_deleted id=%s", probe_id)
        # 055 FTASKS 3.5: the weights file goes with the last ready probe that names it; 056 (amendment 2026-12-28):
        # so does the steer-parity sidecar.
        for sha in (head_sha256, parity_sha256):
            if sha:
                from miserver.services.probe_head_store import get_probe_head_store

                await get_probe_head_store().release(sha, getattr(self.repository, "session", None))
        telemetry.emit_lifecycle(probe, "delete")
        await self._refresh_members()
        return True

    async def _dedupe_name(self, name: str, on_conflict: str) -> str:
        if on_conflict not in ("rename", "fail"):
            raise ValidationError(
                f"Unknown on_conflict {on_conflict!r} — expected 'rename' or 'fail'",
                details={"on_conflict": on_conflict},
            )
        existing = await self.repository.get_by_name(name)
        if existing is None:
            return name
        if on_conflict == "fail":
            # 040 CF-9: a machine-readable code, so the P2 cutover's re-import check (and any
            # agent) can tell "already here" from every other 422 without parsing the message.
            raise ValidationError(
                f"A probe named '{name}' already exists",
                details={"name": name, "code": "NAME_CONFLICT"},
            )
        for n in range(2, MAX_NAME_DEDUPE_ATTEMPTS + 2):
            candidate = f"{name} ({n})"
            if await self.repository.get_by_name(candidate) is None:
                return candidate
        raise ValidationError(
            f"Could not find a free name for '{name}' after {MAX_NAME_DEDUPE_ATTEMPTS} attempts",
            details={"name": name},
        )
