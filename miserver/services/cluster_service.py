"""
Cluster import service (Feature 8).

Materializes `mistudio.cluster-definition/v1` documents as cluster-typed
steering profiles: validation and compatibility assessment at import,
lambda-scaled activation with a hard bounds gate, lossless re-export from
the stored definition. Bundle imports are per-item isolated.
"""

import uuid
from typing import Any

import structlog

from miserver.api.schemas.cluster import (
    ClusterDefinitionV1,
    ClusterImportItem,
    ClusterImportResult,
    ClusterSummary,
    ClusterBundleV1,
)
from miserver.core.errors import MiServerError, ProfileNotFoundError, ValidationError
from miserver.core.document_versions import CLUSTER_KIND, check_document, check_range, v1_view
from miserver.core.steering_range import check_dial, max_intensity
from miserver.core.steering_sign import directional
from miserver.db.models.profile import Profile
from miserver.db.repositories.profile_repository import ProfileRepository
from miserver.services.profile_service import BOUND_SAE, ProfileService
from miserver.services.sae_service import AttachedSAEState, SAEService
from miserver.services.sae_weights_identity import sae_identity, weights_mismatch

logger = structlog.get_logger()

MAX_NAME_DEDUPE_ATTEMPTS = 50


#: The text every import warning about an UNBOUND row carries ("No SAE attached — imported unbound; …", the layer and
#: feature-space mismatches that left the row unbound, "Activation requested but skipped: imported unbound …").
UNBOUND_WARNING = "imported unbound"


def still_true_warnings(warnings: Any, *, bound: bool) -> list[str]:
    """The stored import warnings that still describe the row: once it is bound, none about being unbound."""
    items = [str(w) for w in (warnings or [])]
    return [w for w in items if UNBOUND_WARNING not in w] if bound else items


def parse_cluster_document(payload: dict[str, Any]) -> ClusterDefinitionV1:
    """Read a cluster definition of any served version, or refuse it (ENH-018 049 FR-049.11 to .15).

    The checks run on the RAW payload before the v1 mirror (FTID IC-3): version table, newer fields on v1,
    scope and unit, the v2 contract, the sign rule, the range. A v2 document is then read through its v1
    projection; the RAW document is what the caller stores.
    """
    check_document(payload, expect_kind=CLUSTER_KIND)
    return ClusterDefinitionV1.model_validate(v1_view(payload))


class ClusterService:
    """Import / list / activate / export cluster definitions as profiles."""

    def __init__(
        self,
        profile_service: ProfileService,
        repository: ProfileRepository,
        sae_service: SAEService,
    ) -> None:
        self.profile_service = profile_service
        self.repository = repository
        self.sae_service = sae_service

    # ── Import ───────────────────────────────────────────────────────────

    async def import_definition(
        self,
        definition: ClusterDefinitionV1,
        *,
        raw_payload: dict[str, Any] | None = None,
        on_conflict: str = "rename",
        hub_ref: dict[str, Any] | None = None,
        activate: bool = False,
    ) -> ClusterImportItem:
        """
        Import one definition as a cluster-typed profile.

        Compatibility is assessed against the attached SAE (warn-level at
        import; activation is the hard gate). Never raises for a merely
        incompatible definition — outcomes are reported per item.
        """
        # ENH-018 049: every import path (route, bundle item, Hub, circuit slice) passes the version, scope,
        # unit, sign and range checks here, on the raw document, before anything is stored.
        # Without the raw document, read what the caller SET: the mirror's default `intensity_range` [0, 2]
        # would hide an absent range, which 057's rule reads as 1.0.
        raw_doc = (dict(raw_payload) if raw_payload else
                   {**definition.model_dump(mode="json", exclude_unset=True),
                    "kind": definition.kind, "schema_version": definition.schema_version})
        check_document(raw_doc, expect_kind=CLUSTER_KIND)
        compared: dict[str, Any] = {}
        sae_id, warnings = self._assess_compatibility(definition, bound=compared)

        try:
            name = await self._dedupe_name(definition.name, on_conflict)
        except ValidationError as e:
            return ClusterImportItem(
                name=definition.name, status="error", error=str(e), warnings=warnings
            )

        # Steering stored at lambda=1 basis, by the one sign rule (core/steering_sign.py, FR-049.12): a
        # negative strength is already directional; a non-negative one takes its direction from sign.
        steering = {
            str(m.feature_idx): directional(m.strength, m.sign)
            for m in definition.members
        }
        # Store the RAW document when available: pydantic's extra="ignore"
        # would silently strip additive optional fields a newer producer may
        # emit, breaking the lossless re-export contract (review find).
        meta = dict(raw_payload) if raw_payload else definition.model_dump(mode="json")
        # Review S3R-2: `bound_sae` is miServer's own record of what a bind compared; a document cannot supply it.
        meta.pop(BOUND_SAE, None)
        meta["warnings"] = warnings
        if hub_ref:
            meta["hub_ref"] = hub_ref
        if sae_id and compared:
            # LATE-BIND-SWAP (2026-11-28): the SAE this import compared. A serve through any other is a late bind.
            meta[BOUND_SAE] = compared

        profile = await self.repository.create(
            profile_id=f"prof_{uuid.uuid4().hex[:12]}",
            name=name,
            description=definition.narrative,
            model_id=definition.model.hf_id or definition.model.mistudio_model_id,
            sae_id=sae_id,
            layer=definition.sae.layer,
            steering=steering,
            source_kind="cluster",
            cluster_meta=meta,
            intensity=definition.budget.intensity if definition.budget else 1.0,
        )

        # NOTE: the 'blocked' status in ClusterImportItem exists for contract
        # parity with miWorkbench's import matrix; miServer maps feature-space
        # mismatches to 'imported_unbound' (the hard block happens at
        # activation), so 'blocked' is never produced here by design.
        status = "imported" if sae_id else "imported_unbound"
        logger.info(
            "cluster_imported",
            profile_id=profile.id,
            name=name,
            status=status,
            members=len(definition.members),
            warnings=len(warnings),
        )

        if activate and sae_id:
            try:
                await self.activate(profile.id)
            except Exception as e:  # activation failure must not undo the import
                warnings.append(f"Imported but activation failed: {e}")
                status = "imported"
                # Persist the warning — the in-place mutation above happened
                # AFTER the row was flushed, so without this the Clusters page
                # would show a clean row (review find).
                await self.repository.update(
                    profile.id, cluster_meta={**meta, "warnings": warnings}
                )
        elif activate and not sae_id:
            # 009 R3: activate=true on an UNBOUND import was silently
            # dropped — the caller (an agent running the cross-product
            # flow) believed the cluster was live while traffic ran
            # unsteered. Say so explicitly.
            warnings.append(
                "Activation requested but skipped: imported unbound "
                "(no compatible SAE attached) — activate after attaching "
                "a matching SAE"
            )
            await self.repository.update(
                profile.id, cluster_meta={**meta, "warnings": warnings}
            )

        return ClusterImportItem(
            name=name, status=status, profile_id=profile.id, warnings=warnings,
            max_servable_intensity=max_intensity(steering.values()),
        )

    async def import_bundle(
        self, bundle: ClusterBundleV1, *,
        raw_payload: dict[str, Any] | None = None,
        on_conflict: str = "rename",
    ) -> ClusterImportResult:
        """Import every definition in a bundle; one bad item never poisons the rest."""
        results: list[ClusterImportItem] = []
        raw_items = (raw_payload or {}).get("definitions") if raw_payload else None
        for i, definition in enumerate(bundle.definitions):
            raw_item = raw_items[i] if raw_items and i < len(raw_items) else None
            try:
                if raw_item is not None:
                    definition = parse_cluster_document(raw_item)
                results.append(
                    await self.import_definition(
                        definition, raw_payload=raw_item, on_conflict=on_conflict
                    )
                )
            except Exception as e:
                logger.exception("cluster_bundle_item_failed", name=definition.name)
                results.append(
                    ClusterImportItem(name=definition.name, status="error", error=str(e))
                )
        return ClusterImportResult(
            results=results,
            imported=sum(r.status in ("imported", "imported_unbound") for r in results),
            blocked=sum(r.status == "blocked" for r in results),
            errors=sum(r.status == "error" for r in results),
        )

    # ── Listing / activation / intensity / export ────────────────────────

    async def get_active_cluster(self) -> Profile | None:
        """The active profile row iff it is a cluster (repo lookup — no
        summary construction; used by the global intensity endpoint)."""
        active = await self.repository.get_active()
        return active if active is not None and active.source_kind == "cluster" else None

    async def list_clusters(self) -> list[ClusterSummary]:
        rows = [p for p in await self.repository.get_all() if p.source_kind == "cluster"]
        return [self._summarize(p) for p in rows]

    async def activate(self, profile_id: str) -> dict[str, Any]:
        """
        Activate a cluster profile.

        The hard compatibility gate (declared n_features vs attached d_sae,
        member-index bounds) lives in ProfileService._validate_activation —
        the single choke point EVERY activation path shares, including the
        generic /api/profiles route (review find: the gate used to be
        bypassable there). Unbound rows that activate successfully are bound
        to the attached SAE afterwards (never before — a failed gate must not
        leave a wrong binding).
        """
        profile = await self._get_cluster(profile_id)

        result = await self.profile_service.activate_profile(profile_id)

        # Late binding AFTER success (provenance keeps the original ref), to the entry the activation steered
        # and the gate compared (its width, bounds and weights): `profile_target`, the profile's own entry. It
        # bound the FIRST attached SAE (`get_attachment_status`), which with two SAEs attached is another layer's
        # (train S-1, 2026-11-28).
        if profile.sae_id is None:
            try:
                target = self.sae_service.profile_target(profile)
            except MiServerError:  # the activation above resolved it; nothing to bind if it now cannot
                target = None
            if target is not None and target.sae_id:
                # The gate compared THIS SAE's weights (`_validate_activation`), so it is the one the bind
                # records (LATE-BIND-SWAP): a later serve through another SAE is judged again.
                fresh = await self.repository.get(profile_id)
                meta = dict((fresh.cluster_meta if fresh is not None else profile.cluster_meta) or {})
                meta[BOUND_SAE] = sae_identity(target.sae_id, target.sae)
                # The import's warnings about the row being UNBOUND are no longer true (live 3.3 run, 2026-11-30:
                # `miserver_list_clusters` showed "imported unbound" beside `bound: true`). The rest are kept.
                if "warnings" in meta:
                    meta["warnings"] = still_true_warnings(meta.get("warnings"), bound=True)
                await self.repository.update(
                    profile_id, sae_id=target.sae_id, layer=target.layer, cluster_meta=meta
                )
        return result

    async def deactivate(self, profile_id: str) -> dict[str, Any]:
        await self._get_cluster(profile_id)
        return await self.profile_service.deactivate_profile(profile_id)

    async def delete(self, profile_id: str) -> dict[str, Any]:
        """Delete a cluster profile (deactivates + clears live steering and
        disarms sensing first when it is the active one; sensing events
        cascade via FK)."""
        await self._get_cluster(profile_id)
        return await self.profile_service.delete_profile(profile_id)

    async def set_intensity(
        self, profile_id: str, intensity: float, *, reapply: bool = True
    ) -> dict[str, Any]:
        """
        Persist the lambda dial; re-apply steering when the cluster is active.

        The requested lambda is validated against the definition's declared
        intensity_range (config fallback bounds when absent) — the authored
        safe envelope is enforced, not decorative (review find). A failed
        re-apply rolls the persisted lambda back so DB state never diverges
        from what is actually applied (review find).
        """
        profile = await self._get_cluster(profile_id)

        lo, hi = self._intensity_bounds(profile)
        if not lo <= float(intensity) <= hi:
            raise ValidationError(
                f"Intensity {intensity:g} is outside this cluster's declared "
                f"range [{lo:g}, {hi:g}]",
                details={"profile_id": profile_id, "intensity": intensity,
                         "range": [lo, hi]},
            )

        # ENH-018 049 (FR-049.11): a dial above the largest servable intensity is refused before it is stored
        # (it used to be stored and then clamped at apply).
        check_dial([(int(k), profile.layer, float(v)) for k, v in (profile.steering or {}).items()],
                   float(intensity))

        previous = profile.intensity
        await self.repository.update(profile_id, intensity=float(intensity))
        reapplied = False
        if reapply and profile.is_active:
            try:
                await self.activate(profile_id)
                reapplied = True
            except Exception:
                # Roll back: live steering still runs at the old lambda. The
                # rollback itself is guarded so a failing session cannot mask
                # the original error (round-2 find).
                try:
                    await self.repository.update(profile_id, intensity=previous)
                except Exception:
                    logger.exception(
                        "intensity_rollback_failed",
                        profile_id=profile_id,
                        previous=previous,
                    )
                raise
        return {"profile_id": profile_id, "intensity": float(intensity),
                "reapplied": reapplied}

    def _intensity_bounds(self, profile: Profile) -> tuple[float, float]:
        """Authored intensity_range when present; config fallback otherwise.
        The dial may always be turned OFF (0) regardless of the range floor.
        Parsing goes through the shared declared_intensity_range so the
        management API, /v1 dial, and import warnings can never disagree
        about the same document (010 R2 find) — and garbage content degrades
        to the fallback instead of 500ing set_intensity/summaries."""
        from miserver.core.config import settings
        from miserver.core.steering_range import declared_intensity_range

        rng = declared_intensity_range(profile.cluster_meta)
        if rng is None:
            lo, hi = settings.CLUSTER_INTENSITY_MIN, settings.CLUSTER_INTENSITY_MAX
        else:
            lo, hi = rng
        return min(0.0, lo), max(hi, 0.0)

    async def export_definition(self, profile_id: str) -> dict[str, Any]:
        """
        Re-emit the lossless original definition from cluster_meta.

        Returns the RAW stored dict (minus miServer-local keys) — running it back
        through the pydantic mirror would strip unknown additive fields from
        newer producers (round-2 find: extra="ignore" made the "lossless"
        export lossy at the boundary).
        """
        profile = await self._get_cluster(profile_id)
        meta = dict(profile.cluster_meta or {})
        meta.pop("warnings", None)
        # miServer-local runtime overrides (UI-set min_k etc.) are NOT part of
        # the portable document — stripping keeps re-export lossless.
        meta.pop("sensing_overrides", None)
        meta.pop("hub_ref", None)
        meta.pop(BOUND_SAE, None)
        # ENH-018 049 (FR-049.11): a stored document outside the range (imported before the rule) is refused at
        # export too, so it cannot travel on.
        check_range(meta, where="export")
        return meta

    # ── Internals ────────────────────────────────────────────────────────

    async def _get_cluster(self, profile_id: str) -> Profile:
        profile = await self.repository.get(profile_id)
        if profile is None:
            raise ProfileNotFoundError(
                f"Cluster profile '{profile_id}' not found",
                details={"profile_id": profile_id},
            )
        if profile.source_kind != "cluster":
            raise ValidationError(
                f"Profile '{profile_id}' is not an imported cluster",
                details={"profile_id": profile_id, "source_kind": profile.source_kind},
            )
        return profile

    def _assess_compatibility(
        self, definition: ClusterDefinitionV1, *, bound: dict[str, Any] | None = None
    ) -> tuple[str | None, list[str]]:
        """
        bind (attached SAE, compatible) / warn-bind (model or layer differ) /
        unbound (no SAE attached, or declared feature space differs — the
        activation gate is the hard backstop either way).
        """
        warnings: list[str] = []
        state = AttachedSAEState()
        ref = definition.sae

        # Feature 12/13: resolve by the DECLARED LAYER when the definition
        # names one. The singular `attached_sae` is the FIRST registry entry —
        # once a multi-SAE circuit is attached that is an arbitrary SAE, and
        # binding a cluster to it would be the silent wrong-basis serve the
        # circuit path fails closed on. Only fall back to the singular view
        # when the definition declares no layer.
        entry = None
        if ref.layer is not None:
            entry = state.by_layer(int(ref.layer))
            if entry is None and state.count > 1:
                # Several SAEs attached but none uniquely serves the declared
                # layer — refuse to guess (hard block, not a warning).
                warnings.append(
                    f"Layer mismatch: definition targets L{ref.layer} but no unique "
                    f"SAE is attached there ({state.count} SAEs attached) — imported "
                    "unbound; attach an SAE on that layer to bind"
                )
                return None, warnings

        sae = entry.sae if entry is not None else state.attached_sae
        sae_id = entry.sae_id if entry is not None else state.attached_sae_id
        attached_layer = entry.layer if entry is not None else state.attached_layer

        if sae is None:
            warnings.append("No SAE attached — imported unbound; bind by activating "
                            "once a compatible SAE is attached")
            return None, warnings

        if ref.n_features is not None and int(ref.n_features) != sae.d_sae:
            warnings.append(
                f"Feature-space mismatch: definition declares n_features="
                f"{ref.n_features}, attached SAE has {sae.d_sae} — imported "
                "unbound; activation will be blocked against this SAE"
            )
            return None, warnings

        if ref.layer is not None and attached_layer is not None \
                and int(ref.layer) != int(attached_layer):
            warnings.append(
                f"Layer mismatch: definition targets L{ref.layer}, attached SAE "
                f"is on L{attached_layer}"
            )
        # ENH-011 X-2 (#12): the weights themselves, when both hashes are known. A warning in its first
        # release (E11-6): the cluster still binds.
        mismatch = weights_mismatch(ref.weights_sha256, sae)
        if mismatch:
            warnings.append(f"SAE weights mismatch: {mismatch}")
        if bound is not None:
            # `bound`, when given, receives the SAE this judgement compared (the import's record, BOUND_SAE).
            bound.update(sae_identity(sae_id, sae))
        return sae_id, warnings

    async def _dedupe_name(self, name: str, on_conflict: str) -> str:
        if not await self.repository.name_exists(name):
            return name
        if on_conflict == "fail":
            raise ValidationError(
                f"A profile named '{name}' already exists",
                details={"name": name},
            )
        for n in range(2, MAX_NAME_DEDUPE_ATTEMPTS + 2):
            candidate = f"{name} ({n})"
            if not await self.repository.name_exists(candidate):
                return candidate
        raise ValidationError(
            f"Could not find a free name for '{name}' after "
            f"{MAX_NAME_DEDUPE_ATTEMPTS} attempts",
            details={"name": name},
        )

    def _summarize(self, profile: Profile) -> ClusterSummary:
        meta = profile.cluster_meta or {}
        budget = meta.get("budget") or {}
        return ClusterSummary(
            id=profile.id,
            name=profile.name,
            description=profile.description,
            model_id=profile.model_id,
            sae_id=profile.sae_id,
            layer=profile.layer,
            is_active=profile.is_active,
            intensity=profile.intensity,
            sensing_enabled=profile.sensing_enabled,
            members=[
                (int(mem.get("feature_idx", -1)),
                 mem.get("label"),
                 float(mem.get("strength", 0.0)))
                for mem in (profile.cluster_meta or {}).get("members", [])
            ][:20],
            member_count=len(meta.get("members", []) or profile.steering or {}),
            display_token=meta.get("display_token"),
            bound=profile.sae_id is not None,
            # A row bound by another path (the generic profile activation, or before the bind cleaned its
            # warnings) never shows "imported unbound" beside `bound: true`.
            warnings=still_true_warnings(meta.get("warnings"), bound=profile.sae_id is not None),
            hub_ref=meta.get("hub_ref"),
            # EFFECTIVE bounds (authored range when valid, config fallback
            # otherwise, dial-off floor applied) — the UI renders exactly what
            # the server will enforce, so the two can never disagree
            # (round-2 find: three different fallback envelopes existed).
            intensity_range=list(self._intensity_bounds(profile)),
            budget_b=budget.get("B") if isinstance(budget.get("B"), (int, float)) else None,
            formula_id=budget.get("formula_id"),
            max_servable_intensity=max_intensity((profile.steering or {}).values()),
            created_at=profile.created_at,
            updated_at=profile.updated_at,
        )
