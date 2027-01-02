"""
Profile service for managing steering configuration profiles.

This service handles creating, loading, saving, and applying steering profiles
that persist configuration across sessions.
"""

import uuid
from typing import Any, Optional

import structlog

from miserver.core.errors import (
    MiServerError,
    ProfileAlreadyExistsError,
    ProfileNotFoundError,
    SAENotAttachedError,
    ValidationError,
)
from miserver.core.steering_range import check_document_range, check_effective, max_intensity
from miserver.db.models.profile import Profile
from miserver.db.repositories.profile_repository import ProfileRepository
from miserver.services import layer_meaning
from miserver.services.sae_service import AttachedSAEState, SAEService

logger = structlog.get_logger()

#: miServer-local key in a cluster row's `cluster_meta` (stripped at export, like `warnings` and `hub_ref`): the SAE
#: its bind compared, `{"sae_id", "weights_sha256"}` (`sae_weights_identity.sae_identity`), written by the import that
#: bound it or by the late bind at its first activation. "Bound" means THAT SAE (operator decision LATE-BIND-SWAP,
#: 2026-11-28, suite `0xcc/decisions_2026-11-28.md`).
BOUND_SAE = "bound_sae"


def cluster_late_bind_mismatch(profile: Any, target: Any) -> Optional[dict[str, Any]]:
    """Would serving `profile` (a cluster) through `target` steer an SAE its bind did not compare, with other weights?

    `None`, or the refusal's facts: `declared_weights_sha256`, `attached_weights_sha256`, `attached_sae_id`, and, for a
    bound cluster now served through another SAE, `import_sae_id` / `import_weights_sha256` (what its bind compared).

    * Unbound (`sae_id` None): this serve binds it, and nothing compared the weights yet (S-1).
    * Bound, and `target` is the recorded SAE (`BOUND_SAE`; `is_same_sae`): not re-judged, its bind warned (E11-6).
    * Bound, and `target` is another SAE (another id after a re-point, or the same id with a known hash other than
      the recorded one): judged as a late bind (LATE-BIND-SWAP).
    * Bound with no record (a row from before train S-3): as before, not re-judged; its `sae_id` already makes the
      serve refuse any SAE with another id (`profile_targeting.select_profile_entry`).

    The judgement is `weights_differ` (the definition's hash against `target`'s, both known and different).
    """
    from miserver.services.sae_weights_identity import is_same_sae, weights_differ

    swapped_from: Optional[dict[str, Any]] = None
    if getattr(profile, "sae_id", None) is not None:
        recorded = (getattr(profile, "cluster_meta", None) or {}).get(BOUND_SAE)
        if not isinstance(recorded, dict) or is_same_sae(recorded, getattr(target, "sae_id", None), target.sae):
            return None
        swapped_from = recorded
    declared = ((getattr(profile, "cluster_meta", None) or {}).get("sae") or {}).get("weights_sha256")
    differ = weights_differ(declared, target.sae)
    if differ is None:
        return None
    want, have = differ
    facts: dict[str, Any] = {
        "declared_weights_sha256": want,
        "attached_weights_sha256": have,
        "attached_sae_id": getattr(target, "sae_id", None),
    }
    if swapped_from is not None:
        facts["import_sae_id"] = swapped_from.get("sae_id")
        facts["import_weights_sha256"] = swapped_from.get("weights_sha256")
    return facts


def cluster_late_bind_text(name: Any, facts: dict[str, Any], *, refused: str) -> str:
    """The one message both cluster paths carry; `refused` names what is blocked on this path."""
    want, have = facts["declared_weights_sha256"], facts["attached_weights_sha256"]
    if "import_sae_id" in facts and facts["import_sae_id"] is None:  # bound by an edit (review S3R-1)
        how = ("The cluster was bound to this SAE by an edit, not by an import or activation that compared them, so "
               "its weights were never compared with the one it would steer now")
    elif "import_sae_id" in facts:
        how = (f"The cluster was bound to SAE '{facts['import_sae_id']}' and that SAE has been replaced, so its "
               "weights were never compared with the one it would steer now")
    else:
        how = "The cluster was imported unbound and would bind to it now"
    return (
        f"Cluster '{name}' was built on SAE weights sha256 {want[:12]}…; the attached SAE's weights are "
        f"{have[:12]}…: a different SAE of the same shape. {how} — {refused}. Attach the SAE it was built on."
    )


def _text_or_none(value: Optional[str]) -> Optional[str]:
    """`None` for a value that is blank after stripping (ENH-014 PW1 DEF-4 and BC-7), else the value unchanged."""
    if value is None or not value.strip():
        return None
    return value


class ProfileService:
    """
    Service for managing steering configuration profiles.

    Coordinates between the profile repository and SAE service to manage
    persistent steering configurations.
    """

    def __init__(
        self,
        repository: ProfileRepository,
        sae_service: SAEService,
    ) -> None:
        """
        Initialize the profile service.

        Args:
            repository: Profile database repository.
            sae_service: SAE service for applying steering.
        """
        self.repository = repository
        self.sae_service = sae_service

        logger.debug("ProfileService initialized")

    # =========================================================================
    # Listing Methods
    # =========================================================================

    async def list_profiles(self) -> list[Profile]:
        """
        Get all profiles from the database.

        Returns:
            List of all profiles ordered by name.
        """
        return await self.repository.get_all()

    async def get_profile(self, profile_id: str) -> Profile:
        """
        Get a single profile by ID.

        Args:
            profile_id: The profile's database ID.

        Returns:
            The Profile if found.

        Raises:
            ProfileNotFoundError: If profile doesn't exist.
        """
        profile = await self.repository.get(profile_id)
        if not profile:
            raise ProfileNotFoundError(
                f"Profile with ID '{profile_id}' not found",
                details={"profile_id": profile_id},
            )
        return profile

    async def get_active_profile(self) -> Optional[Profile]:
        """
        Get the currently active profile.

        Returns:
            The active Profile or None if no profile is active.
        """
        return await self.repository.get_active()

    # =========================================================================
    # Create Methods
    # =========================================================================

    async def create_profile(
        self,
        name: str,
        description: Optional[str] = None,
        steering: Optional[dict[int, float]] = None,
        model_id: Optional[str] = None,
        sae_id: Optional[str] = None,
        layer: Optional[int] = None,
    ) -> Profile:
        """
        Create a new profile.

        Args:
            name: Unique display name for the profile.
            description: Optional description of the profile's purpose.
            steering: Dict mapping feature indices to steering values.
            model_id: Optional model identifier the profile was designed for.
            sae_id: Optional SAE ID the steering is for.
            layer: Optional layer the SAE targets.

        Returns:
            The created Profile instance.

        Raises:
            ProfileAlreadyExistsError: If a profile with this name already exists.
        """
        # ENH-018 049 (FR-049.11): the range is checked at create (and so at import), never clamped later.
        if steering:
            check_document_range([(int(k), layer, float(v)) for k, v in steering.items()], None,
                                 where="profile create")
        # Check for duplicate name
        if await self.repository.name_exists(name):
            raise ProfileAlreadyExistsError(
                f"Profile with name '{name}' already exists",
                details={"name": name},
            )

        # Generate unique ID
        profile_id = f"prof_{uuid.uuid4().hex[:12]}"

        # Convert steering keys to strings for JSONB storage
        steering_dict: dict[str, Any] = {}
        if steering:
            steering_dict = {str(k): v for k, v in steering.items()}

        profile = await self.repository.create(
            profile_id=profile_id,
            name=name,
            # ENH-014 PW1 DEF-4: a blank description is no description (create and import both come here).
            description=_text_or_none(description),
            model_id=model_id,
            sae_id=sae_id,
            layer=layer,
            steering=steering_dict,
        )

        logger.info(
            "profile_created",
            profile_id=profile_id,
            name=name,
            feature_count=len(steering_dict),
        )

        return profile

    async def save_current_steering(
        self,
        name: str,
        description: Optional[str] = None,
    ) -> Profile:
        """
        Save current SAE steering configuration as a new profile.

        Args:
            name: Name for the new profile.
            description: Optional description.

        Returns:
            The created Profile instance.

        Raises:
            ProfileAlreadyExistsError: If a profile with this name exists.
            SAENotAttachedError: If no SAE is attached.
        """
        # Get current attachment status
        attachment = self.sae_service.get_attachment_status()
        if not attachment.is_attached:
            raise SAENotAttachedError(
                "Cannot save steering: no SAE is attached",
            )

        # Get current steering values
        steering = self.sae_service.get_steering_values()

        # Create profile with current state
        return await self.create_profile(
            name=name,
            description=description,
            steering=steering,
            # ENH-014 PW1 DEF-7: the model it was saved on, as its Hugging Face repository id (PW1-D15).
            model_id=await self._loaded_model_repo_id(),
            sae_id=attachment.sae_id,
            layer=attachment.layer,
        )

    async def _loaded_model_repo_id(self) -> Optional[str]:
        """The loaded model's Hugging Face repository id (the form exports and cluster definitions carry), or None
        when nothing is loaded or the model has none (a local model)."""
        from miserver.db.models.model import Model
        from miserver.ml.model_loader import LoadedModelState

        loaded = LoadedModelState().loaded_model_id
        if loaded is None:
            return None
        row = await self.repository.session.get(Model, loaded)
        return row.repo_id if row is not None and row.repo_id else None

    # =========================================================================
    # Update Methods
    # =========================================================================

    async def update_profile(self, profile_id: str, *args: Any, **kwargs: Any) -> Any:
        """`_update_profile` (below), then the barrier scope cache is re-read (056 D28): `barrier_ids` may change."""
        result = await self._update_profile(profile_id, *args, **kwargs)
        await self._refresh_barrier_scope()
        return result

    async def _refresh_barrier_scope(self) -> None:
        """056 D28 (FR-056.40b): the cache `barrier_steer_arming.in_scope` reads follows the ACTIVE profile's
        `barrier_ids`. Every write that can change which profile is active, or its list, re-reads it HERE, in the
        service, so every caller (the profile and cluster routes, unload teardown) refreshes it, not only the routes.
        Fail-closed: `refresh_scope` leaves nothing in scope when the read fails."""
        from miserver.services import barrier_steer_arming

        await barrier_steer_arming.refresh_scope(self.repository.session)

    async def _update_profile(
        self,
        profile_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        steering: Optional[dict[int, float]] = None,
        model_id: Optional[str] = None,
        sae_id: Optional[str] = None,
        layer: Optional[int] = None,
        barrier_ids: Optional[list[str]] = None,
    ) -> Profile:
        """
        Update an existing profile.

        Args:
            profile_id: The profile's ID.
            name: New name (optional).
            description: New description (optional).
            steering: New steering values (optional, replaces existing).
            model_id: New model identifier (optional).
            sae_id: New SAE ID (optional).
            layer: New layer (optional).

        Returns:
            The updated Profile instance.

        Raises:
            ProfileNotFoundError: If profile doesn't exist.
            ProfileAlreadyExistsError: If new name conflicts with existing.
        """
        # Verify profile exists
        profile = await self.get_profile(profile_id)

        # Cluster rows carry lambda=1-basis steering + a lossless stored
        # definition; free-form steering edits here would silently double-
        # scale on activation and diverge from the exported artifact
        # (review find). Clusters change via re-import or the Clusters page.
        if steering is not None and profile.source_kind == "cluster":
            raise ValidationError(
                f"Profile '{profile.name}' is an imported cluster — its "
                "steering cannot be edited directly. Re-import an updated "
                "definition or adjust the intensity dial instead.",
                details={"profile_id": profile_id, "source_kind": "cluster"},
            )
        if steering:
            # ENH-018 049 (FR-049.11): the range is checked at update too.
            check_document_range([(int(k), layer if layer is not None else profile.layer, float(v))
                                  for k, v in steering.items()], None, where="profile update")

        # Check name uniqueness if changing name
        if name and name != profile.name:
            if await self.repository.name_exists(name, exclude_id=profile_id):
                raise ProfileAlreadyExistsError(
                    f"Profile with name '{name}' already exists",
                    details={"name": name},
                )

        # Build update kwargs
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = name
        if description is not None:
            # ENH-014 PW1 DEF-4: a blank description CLEARS it (stored NULL); `None` leaves it unchanged.
            updates["description"] = _text_or_none(description)
        if steering is not None:
            # Convert keys to strings for JSONB
            updates["steering"] = {str(k): v for k, v in steering.items()}
        if model_id is not None:
            # ENH-014 PW1 (FR-3, BC-7): an empty model id clears it, the "None" of the edit form.
            updates["model_id"] = _text_or_none(model_id)
        if barrier_ids is not None:
            # 056 D28 (FR-056.40b): the barrier probes in scope while this profile is active.
            updates["barrier_ids"] = list(barrier_ids)
        if sae_id is not None:
            updates["sae_id"] = sae_id
            meta = dict(profile.cluster_meta or {})
            if (profile.source_kind == "cluster" and sae_id != profile.sae_id
                    and not isinstance(meta.get(BOUND_SAE), dict)):
                # Review S3R-1 (train S-3, 2026-11-28): this edit binds the cluster (or re-points a row from before
                # the record) without comparing any weights. Without a record the row read as bound at import and
                # no serve ever compared them; record the SAE it was bound to before (None when it was unbound), so
                # a serve through the new one is judged as a late bind (`cluster_late_bind_mismatch`).
                meta[BOUND_SAE] = {"sae_id": profile.sae_id, "weights_sha256": None}
                updates["cluster_meta"] = meta
        if layer is not None:
            updates["layer"] = layer

        if not updates:
            return profile

        updated = await self.repository.update(profile_id, **updates)
        if not updated:
            raise ProfileNotFoundError(
                f"Profile with ID '{profile_id}' not found",
                details={"profile_id": profile_id},
            )

        logger.info(
            "profile_updated",
            profile_id=profile_id,
            updates=list(updates.keys()),
        )

        return updated

    # =========================================================================
    # Activation Methods
    # =========================================================================

    def _soft_target(self, profile: Any) -> Any:
        """The profile's own attached entry, or None when it cannot be resolved (never raises).

        For the paths that only CLEAR or OBSERVE (an empty-steering activation, deactivation,
        sensing): they act on the profile's entry when it is attached and on nothing otherwise —
        never on whichever SAE happens to be first (028 FU-1).
        """
        try:
            return self.sae_service.profile_target(profile)
        except MiServerError:
            return None

    def _validate_activation(self, profile: Profile, target: Any = None) -> None:
        """
        Hard activation gate, shared by every activation path.

        Cluster rows (Feature 8): the definition's declared n_features must
        match the TARGET SAE's feature space. All rows: every steering
        index must be within [0, d_sae). Runs BEFORE any live-steering
        mutation so a refused activation leaves the current steering intact.

        `target` is the profile's own attached entry (028 FU-1); this gate used to read
        `attached_sae`, the FIRST entry, so with two SAEs attached it checked one basis and
        the activation wrote into another.
        """
        sae = getattr(target, "sae", None)
        if sae is None:
            return  # caller raises SAENotAttachedError with the house message

        # The layer still means what it meant (ENH-011 X-1, Q1): a cluster or profile recorded
        # before layer resolution took the text decoder first is refused where its layer now hooks
        # another module. The layer is the profile's own, else the attachment it would steer.
        layer = profile.layer if profile.layer is not None else getattr(target, "layer", None)
        if layer is not None:
            layer_meaning.refuse_if_changed(
                "profile", profile, layer_meaning.resident_model(), [layer]
            )

        if profile.source_kind == "cluster":
            declared = ((profile.cluster_meta or {}).get("sae") or {}).get("n_features")
            if declared is not None and int(declared) != sae.d_sae:
                raise ValidationError(
                    f"Cluster '{profile.name}' was authored for an SAE with "
                    f"{declared} features; the attached SAE has {sae.d_sae}. "
                    "Member indices would be meaningless — activation blocked.",
                    details={"profile_id": profile.id,
                             "declared_n_features": declared,
                             "attached_d_sae": sae.d_sae},
                )
            # Unbound (this activation binds it), or bound to an SAE that has since been replaced.
            self._refuse_late_bind_to_other_weights(profile, target)

        bad = [int(k) for k in (profile.steering or {})
               if not 0 <= int(k) < sae.d_sae]
        if bad:
            raise ValidationError(
                f"Profile '{profile.name}' references feature indices out of "
                f"range [0, {sae.d_sae}) for the attached SAE: "
                f"{sorted(bad)[:8]} — activation blocked.",
                details={"profile_id": profile.id,
                         "bad_indices": sorted(bad)[:20],
                         "attached_d_sae": sae.d_sae},
            )

    @staticmethod
    def _refuse_late_bind_to_other_weights(profile: Profile, target: Any) -> None:
        """A cluster imported unbound binds to `target` after this activation (`ClusterService.activate`). Its
        import compared no weights (nothing was attached), so the comparison happens here, and a known difference
        refuses the bind with this gate's own refusal (operator decision 2026-11-28; ENH-011 X-2 follow-up). A
        cluster bound at import is not re-judged: its import compared the hashes and warned (E11-6). Unless the SAE
        it would steer is not the one its bind compared (LATE-BIND-SWAP): `cluster_late_bind_mismatch`."""
        facts = cluster_late_bind_mismatch(profile, target)
        if facts is None:
            return
        raise ValidationError(
            cluster_late_bind_text(profile.name, facts, refused="activation blocked"),
            details={"profile_id": profile.id, **facts},
        )

    async def _release_active_circuit(self) -> list[str]:
        """Deactivate an active circuit row before a profile takes the layers.

        The circuit path releases co-tenant clusters when it activates; this is
        the symmetric half. Best-effort by design — a bookkeeping failure must
        not block the user's activation — but the row is reconciled so nothing
        reports "serving" while a profile has taken over its layers.
        """
        warnings: list[str] = []
        try:
            from miserver.db.repositories.circuit_repository import CircuitRepository

            from miserver.services.circuit_claim_registry import CircuitClaimRegistry

            repo = CircuitRepository(self.repository.session)
            # F19 R1-05: EVERY active circuit, not one. This read
            # `get_active()` (singular), which under concurrency either raised
            # `MultipleResultsFound` into the broad handler below — logged as
            # one line, activation proceeding — or released an ARBITRARY one of
            # them. Either way the profile applied steering on top of a still
            # active, still claimed circuit's layers: the silent co-tenant
            # clobbering F19 exists to eliminate, reintroduced from the
            # profile side.
            actives = await repo.list_active()
            if not actives:
                return []

            registry = CircuitClaimRegistry(self.repository.session)
            for active in actives:
                await repo.deactivate(active.id)
                # Release the claims too, or the layers stay locked against
                # every future activation (R1-03, same defect, this path).
                try:
                    await registry.release(active.id)
                except Exception as claim_error:
                    logger.error(
                        "circuit_claim_release_failed_on_profile_activation",
                        circuit_id=active.id,
                        error=str(claim_error),
                        exc_info=True,
                    )
                logger.info("circuit_released_for_profile_activation",
                            circuit_id=active.id)
                warnings.append(
                    f"Deactivated circuit '{active.name}' — a profile takes "
                    "over the layers it was steering"
                )
        except Exception as e:
            logger.warning(
                "circuit_release_failed",
                error=str(e),
                error_type=type(e).__name__,
                detail=(
                    "a circuit may still be active and claiming layers this "
                    "profile is about to steer"
                ),
                exc_info=True,
            )
        return warnings

    async def activate_profile(
        self,
        profile_id: str,
        apply_steering: bool = True,
    ) -> dict[str, Any]:
        """Activate a profile (see `_activate_profile_unlocked`), under the J-Lens coexistence lock.

        ENH-016 048 (FR-048.11, FTID §3.3): the profile's target layer is checked against the
        installed J-Lens profiles BEFORE anything is released or steered, so a refused activation releases
        nothing; the lock covers through `set_active`, so a J-Lens activation cannot interleave
        between this check and the write. Clusters reach this path too (`cluster_service.activate`).
        """
        from miserver.services import jlens_profile_service as _jl
        from miserver.services.jlens_runtime import JLensRuntime

        async with _jl.COEXISTENCE_LOCK:
            if apply_steering:
                profile = await self.get_profile(profile_id)
                target = self._soft_target(profile)
                if target is not None:
                    # Under the lock the runtime is exact: a J-Lens activation installs before it
                    # releases the lock, and a deactivation drops the profile at once.
                    JLensRuntime().refuse_if_held(
                        int(target.layer), {"kind": "profile", "id": profile.id, "name": profile.name})
            result = await self._activate_profile_unlocked(profile_id, apply_steering)
        await self._refresh_barrier_scope()
        return result

    async def _activate_profile_unlocked(
        self,
        profile_id: str,
        apply_steering: bool = True,
    ) -> dict[str, Any]:
        """
        Activate a profile, optionally applying its steering values.

        Args:
            profile_id: The profile's ID.
            apply_steering: Whether to apply steering to the current SAE.

        Returns:
            Dict with activation status and applied feature count.

        Raises:
            ProfileNotFoundError: If profile doesn't exist.
            SAENotAttachedError: If apply_steering is True but no SAE attached.
        """
        profile = await self.get_profile(profile_id)

        applied_steering = False
        feature_count = 0
        circuit_warnings: list[str] = []

        # Single-active invariant across manual / cluster / CIRCUIT (Feature 13).
        # A circuit releases an active cluster when it activates; without the
        # symmetric release, activating a profile here would clear/overwrite the
        # layer while the circuit row kept reporting is_active + serving_mode —
        # an "active" circuit that steers nothing, which is exactly the class of
        # lie the circuit path fails closed on.
        if apply_steering:
            circuit_warnings = await self._release_active_circuit()

        # Apply steering if requested
        if apply_steering:
            attachment = self.sae_service.get_attachment_status()
            # 028 FU-1: THE PROFILE'S OWN SAE. A profile with values refuses when its SAE is
            # not attached (or the choice is ambiguous) — before anything is touched; one with
            # none clears its own entry if attached, and nothing otherwise.
            target = (self.sae_service.profile_target(profile) if profile.steering
                      else self._soft_target(profile))
            # Validate EVERYTHING before touching live steering: this is the
            # single choke point every activation path goes through (Profiles
            # route, Clusters route, MCP). Runs even for empty-steering rows —
            # a poisoned cluster_meta must not activate+late-bind unchecked
            # (round-2 find).
            self._validate_activation(profile, target)
            if profile.steering:
                # Profile has steering values — require SAE to be attached
                if target is None:
                    raise SAENotAttachedError(
                        "Cannot apply steering: no SAE is attached",
                    )
                # Convert string keys back to int and apply. Steering values are
                # stored at lambda=1 basis (Feature 8): scale by the profile's
                # intensity dial. ENH-018 049 (FR-049.11): a value outside the
                # steering range REFUSES the activation before anything is applied
                # (it used to be clamped, which turned a multi-feature direction).
                lam = profile.intensity if profile.intensity is not None else 1.0
                limit = max_intensity(float(v) for v in profile.steering.values())
                steering = {
                    int(k): check_effective(float(v) * lam, feature_idx=int(k), layer=profile.layer,
                                            intensity=lam, max_intensity=limit,
                                            where="profile activation")
                    for k, v in profile.steering.items()
                }
                self.sae_service.steer_entry(target, steering)
                applied_steering = True
                feature_count = len(steering)
            elif target is not None:
                # Profile has no steering values — clear any existing steering so
                # the profile's (empty) steering state is correctly reflected.
                self.sae_service.steer_entry(target, None)
                applied_steering = True
                feature_count = 0

        # Warn when the caller explicitly requested steering but nothing was applied
        # (profile has no features AND no SAE is attached).  This is not an error —
        # the profile's empty-steering state is correct — but silence here surprises
        # operators who forget to attach an SAE first.
        if apply_steering and not applied_steering and not attachment.is_attached:
            logger.info(
                "profile_activation_apply_steering_no_op",
                profile_id=profile_id,
                reason="no_sae_attached_and_profile_has_no_steering_values",
            )

        # Set profile as active
        await self.repository.set_active(profile_id)

        # Sensing lifecycle (Feature 11): arm when the newly active cluster
        # has sensing enabled and an SAE is attached; anything else disarms
        # (activating profile B must never keep sensing profile A).
        sensing_armed = self._sync_sensing_arm_state(profile)

        logger.info(
            "profile_activated",
            profile_id=profile_id,
            applied_steering=applied_steering,
            feature_count=feature_count,
        )

        # Feature 16: the Feature 10 path has the identical window
        AttachedSAEState().bump_steering_epoch('profile_activate')
        return {
            "profile_id": profile_id,
            "applied_steering": applied_steering,
            "feature_count": feature_count,
            # 011 R2: an arm refusal (bad thresholds, mismatched SAE) was a
            # log-only event — callers now see whether sensing engaged.
            "sensing_armed": sensing_armed,
            # 013 R3: if activating this profile took the layers from an active
            # circuit, say so — the circuit row was reconciled, not silently
            # left claiming to serve.
            "warnings": circuit_warnings,
        }

    async def deactivate_profile(self, profile_id: str, clear_steering: bool = True) -> dict[str, Any]:
        """`_deactivate_profile` (below), then the barrier scope cache is re-read (056 D28)."""
        result = await self._deactivate_profile(profile_id, clear_steering)
        await self._refresh_barrier_scope()
        return result

    async def _deactivate_profile(
        self,
        profile_id: str,
        clear_steering: bool = True,
    ) -> dict[str, Any]:
        """
        Deactivate a profile, optionally clearing steering values.

        Args:
            profile_id: The profile's ID.
            clear_steering: Whether to clear current SAE steering.

        Returns:
            Dict with deactivation status.

        Raises:
            ProfileNotFoundError: If profile doesn't exist.
        """
        profile = await self.get_profile(profile_id)

        # Captured BEFORE repository.deactivate mutates this identity-mapped
        # row (011 R1: reading profile.is_active afterwards is always False,
        # which made the disarm condition dead code).
        was_active = bool(profile.is_active)
        cleared_steering = False

        # Clear steering if requested — but ONLY when the row being
        # deactivated is the one whose steering is live. Deactivating an
        # inactive profile must never wipe the active profile's steering
        # (review find: POST /deactivate on any id used to clear globally).
        if clear_steering and was_active:
            # 028 FU-1: clear the profile's OWN entry — clearing the first SAE wiped another
            # SAE's steering and left this profile's values live.
            target = self._soft_target(profile)
            if target is not None:
                target.sae.clear_steering()
                AttachedSAEState().bump_steering_epoch("profile_deactivate_clear")
                cleared_steering = True

        # Deactivate profile
        await self.repository.deactivate(profile_id)

        # Sensing lifecycle (Feature 11): deactivating the sensed profile
        # disarms — regardless of the clear_steering flag; deactivating
        # another row leaves the armed state alone.
        if was_active:
            self._sync_sensing_arm_state(None)

        logger.info(
            "profile_deactivated",
            profile_id=profile_id,
            cleared_steering=cleared_steering,
        )

        # Feature 16: the Feature 10 path has the identical window
        AttachedSAEState().bump_steering_epoch('profile_deactivate')
        return {
            "profile_id": profile_id,
            "cleared_steering": cleared_steering,
        }

    # =========================================================================
    # Delete Methods
    # =========================================================================

    async def delete_profile(self, profile_id: str) -> dict[str, Any]:
        """`_delete_profile` (below), then the barrier scope cache is re-read (056 D28)."""
        result = await self._delete_profile(profile_id)
        await self._refresh_barrier_scope()
        return result

    async def _delete_profile(self, profile_id: str) -> dict[str, Any]:
        """
        Delete a profile.

        Args:
            profile_id: The profile's ID.

        Returns:
            Dict with deletion status.

        Raises:
            ProfileNotFoundError: If profile doesn't exist.
        """
        profile = await self.get_profile(profile_id)
        was_active = profile.is_active

        # Deactivate first if active
        if was_active:
            # Deleting the active profile must also clear its LIVE steering —
            # otherwise the model keeps steering with orphaned values that no
            # profile owns and no UI can see or dial off.
            # 028 FU-1: the profile's OWN entry, not the first SAE.
            target = self._soft_target(profile)
            if target is not None:
                target.sae.clear_steering()
                AttachedSAEState().bump_steering_epoch("profile_delete_clear")
            await self.repository.deactivate(profile_id)
            # Sensing lifecycle (011 R1): deleting the armed cluster must
            # disarm — otherwise the runtime keeps sensing into a dead FK
            # (an IntegrityError per request, silently swallowed).
            self._sync_sensing_arm_state(None)

        # Delete profile
        deleted = await self.repository.delete(profile_id)
        if not deleted:
            raise ProfileNotFoundError(
                f"Profile with ID '{profile_id}' not found",
                details={"profile_id": profile_id},
            )

        logger.info(
            "profile_deleted",
            profile_id=profile_id,
            was_active=was_active,
        )

        return {
            "profile_id": profile_id,
            "was_active": was_active,
        }

    def _sync_sensing_arm_state(self, active_profile) -> bool:
        """
        Arm/disarm co-activation sensing to match the active profile
        (Feature 11). Never raises — sensing is an observation feature and
        must not break activation. Returns True when sensing armed.
        """
        try:
            import miserver.api.dependencies as deps
            from miserver.services.sae_service import AttachedSAEState

            service = deps.get_sensing_service()
            # 028 FU-1: arm on the profile's OWN SAE, never the first entry; when it is not
            # attached nothing is armed. Disarm reaches EVERY entry, since sensing may have been
            # armed on any of them.
            target = self._soft_target(active_profile) if active_profile is not None else None
            should_arm = (
                active_profile is not None
                and getattr(active_profile, "source_kind", None) == "cluster"
                and bool(getattr(active_profile, "sensing_enabled", False))
                and target is not None
            )
            if should_arm:
                service.arm_for_profile(active_profile, target.sae)
                return True
            entries = AttachedSAEState().entries()
            for entry in entries:
                service.disarm(entry.sae)
            if not entries:
                service.disarm(None)
        except Exception:
            logger.warning("sensing_arm_sync_failed", exc_info=True)
        return False
