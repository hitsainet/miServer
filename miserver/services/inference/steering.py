"""InferenceService: request steering, circuit steering, inline steering and profile/intensity resolution (moved from inference_service.py, A29)."""

from __future__ import annotations

import importlib

import contextlib
import math
from typing import (
    Any,
    Iterator,
    Optional,
)
from miserver.api.schemas.openai import (
    ChatCompletionRequest,
)
from miserver.core.errors import (
    MiServerError,
)


class _Origin:
    """Stands in for `miserver.services.inference_service` until first use, then is replaced by it.

    The moved methods read that module's globals as `_svc.<name>` at call time, so a patch on the
    service module (its `torch`, `logger`, helpers) reaches them exactly as before the split. The
    import is lazy because the service module imports this one.
    """

    def __getattr__(self, name: str) -> Any:
        global _svc
        _svc = importlib.import_module("miserver.services.inference_service")
        return getattr(_svc, name)


_svc: Any = _Origin()


class SteeringMixin:
    """InferenceService: request steering, circuit steering, inline steering and profile/intensity resolution (moved from inference_service.py, A29)."""

    @contextlib.contextmanager
    def _unsteered(self) -> Iterator[None]:
        """Every attached SAE inert for forward passes run IN THIS THREAD while the context is open.

        ⚠ EVERY ENTRY, NOT THE FIRST. Embeddings used `_get_attached_sae().suppressed()`, which is the
        FIRST attached SAE only, while a multi-layer circuit attaches one per layer — so "embeddings
        are never steered" was false whenever a circuit was serving (found 2026-10-04 reviewing the
        scoring path, which needs the same guarantee).

        ⚠ ENTER IT IN THE THREAD THAT RUNS THE FORWARD. Suppression is per-thread
        (`LoadedSAE._suppressed`), so it reaches exactly the pass it wraps and never a concurrent
        generation in another thread — entered around an `await asyncio.to_thread(...)` it would
        suppress nothing in the worker.
        """
        try:
            from miserver.services.sae_service import AttachedSAEState

            entries = AttachedSAEState().entries()
        except Exception:  # noqa: BLE001 - no SAE service means nothing to suppress
            entries = []
        from miserver.ml import jlens_write_hooker

        with contextlib.ExitStack() as stack:
            for entry in entries:
                stack.enter_context(entry.sae.suppressed())
            # 048 FR-048.7 (task 3.5, M4): J-Lens write hooks are identity here too, so scoring, embeddings and
            # `run_model_work` read the unsteered residual while a profile is active.
            stack.enter_context(jlens_write_hooker.suppressed())
            # 056 FR-056.20 (task 5.4, M17): steering barriers are identity here too (scoring, embeddings,
            # `run_model_work`), so those read the model the barrier was trained on, never a steered residual.
            from miserver.ml import barrier_steer_hooker

            stack.enter_context(barrier_steer_hooker.suppressed())
            yield

    @staticmethod
    def _intensity_range_of(profile: Any) -> Optional[tuple[float, float]]:
        """The profile's declared intensity_range via the SHARED parser
        (miserver.core.steering_range.declared_intensity_range) so the /v1 dial,
        management API, and import warnings interpret the document
        identically (010 R2 find)."""
        from miserver.core.steering_range import declared_intensity_range

        if profile is None:
            return None
        return declared_intensity_range(getattr(profile, "cluster_meta", None))

    @classmethod
    def _plan_effective_intensity(
        cls,
        *,
        raw: "float | str | None",
        profile: Any,
        explicit: bool,
        steering_enabled: bool,
        has_live_values: bool,
    ) -> Optional[float]:
        """
        Pure decision core shared by _apply_request_steering and the echo
        header: resolves the raw dial value, caps it, and returns the
        effective lambda this request will run under — or None when apply
        will leave steering untouched (no-op). Symbolic resolution and the
        ceiling cap live IN here (010 R3: duplicating them at the two
        consumers was exactly how echo/apply drift survived R2). Keyword-
        only: three bool-ish params invite silent transposition otherwise.

        0.0 means "steering will be disabled for this request".
        """
        lam = cls._resolve_intensity(raw, profile)
        # Cap a numeric dial at the authored ceiling; cluster rows WITHOUT a
        # declared range cap at the config envelope the management API
        # enforces (010 R3: /v1 must never exceed what an authenticated
        # set_intensity would accept). Manual profiles keep the schema's
        # [0, 2] as their documented envelope.
        if lam is not None and profile is not None:
            rng = cls._intensity_range_of(profile)
            if rng is not None:
                hi: Optional[float] = rng[1]
            elif getattr(profile, "source_kind", None) == "cluster":
                from miserver.core.config import settings

                hi = settings.CLUSTER_INTENSITY_MAX
            else:
                hi = None
            if hi is not None and lam > hi:
                lam = hi

        if profile is None and lam is None:
            return None
        if lam == 0.0:
            # Request-level "off" applies to whatever is running.
            return 0.0 if steering_enabled else None
        if profile is not None and profile.steering:
            if not explicit and not steering_enabled:
                return None  # dial-only never enables disabled steering
            effective = (lam if lam is not None
                         else profile.intensity if profile.intensity is not None
                         else 1.0)
            if effective == 0.0:
                # Stored intensity 0 with no dial: uniform disable semantics —
                # NOT an all-zero-enabled batch (010 R3: zero tensors still
                # fire apply_steering per token and report steering as on).
                return 0.0 if steering_enabled else None
            return effective
        if explicit and profile is not None:
            return None  # named profile with no steering — nothing to override
        if lam is None:
            return None
        if not has_live_values or not steering_enabled:
            return None  # nothing to scale; never enable unconfigured steering
        return lam

    @classmethod
    def _resolve_intensity(
        cls, raw: Optional[Any], profile: Any
    ) -> Optional[float]:
        """
        Resolve the request's steering_intensity to a numeric lambda.

        Numeric values pass through. Symbolic values resolve against the
        profile's declared budget.intensity_range (cluster rows), falling back
        to the configured envelope: "off" -> 0.0, "min" -> low, "max" -> high.
        None means "field absent - leave steering untouched".
        """
        if raw is None:
            return None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        from miserver.core.config import settings

        rng = cls._intensity_range_of(profile)
        lo, hi = (rng if rng is not None
                  else (settings.CLUSTER_INTENSITY_MIN, settings.CLUSTER_INTENSITY_MAX))
        return {"off": 0.0, "min": lo, "max": hi}[raw]

    async def ensure_profile_exists(self, profile_name: str) -> None:
        """
        Raise ProfileNotFoundError when the named profile doesn't exist.

        Used by the streaming route BEFORE committing a 200: apply-time
        validation runs inside the response generator, after headers are
        sent, so a bad profile name would otherwise abort the stream instead
        of returning the documented 404 (010 R2 find). Mirrors the existing
        pre-stream QueueFullError check.
        """
        from miserver.core.errors import ProfileNotFoundError
        from miserver.db.base import async_session_factory
        from miserver.db.repositories.profile_repository import ProfileRepository

        async with async_session_factory() as session:
            repo = ProfileRepository(session)
            if await repo.get_by_name(profile_name) is None:
                raise ProfileNotFoundError(
                    f"Profile '{profile_name}' not found",
                    details={"profile": profile_name},
                )

    async def resolve_request_intensity(
        self,
        request: ChatCompletionRequest,
        *,
        ensure_named_profile: bool = False,
    ) -> Optional[float]:
        """
        Effective lambda for a request (for the X-miLLM-Steering-Intensity
        echo header). Best-effort by design: the header must never lie
        loudly nor fail a request over an observability nicety, so this
        returns None (no header) when nothing can apply — no SAE attached,
        a named profile that doesn't exist (apply will 404) — or when the
        DB read for a symbolic value fails. A concurrent profile switch
        between this pre-queue resolution and apply-time inside the
        semaphore can still skew a symbolic echo; that residual window is
        documented in the API reference.

        ensure_named_profile=True raises ProfileNotFoundError instead of
        suppressing when the request names a missing profile — the
        streaming route uses this so the 404 fires BEFORE the 200 commits,
        without a second profile read.
        """
        raw = getattr(request, "steering_intensity", None)
        if raw is None:
            return None
        try:
            from miserver.services.sae_service import AttachedSAEState

            # Feature 14: mirror apply's ordering — a dial-only request over an
            # ACTIVE CIRCUIT resolves against the circuit's envelope, not the
            # profile's. Resolving it here (rather than only at apply) is what
            # keeps the echo header from drifting away from what actually runs,
            # which is exactly the class of bug Feature 10 R3 fixed by making
            # ONE decision core serve both.
            if not getattr(request, "profile", None):
                circuit_lam = await self._resolve_active_circuit_intensity(raw)
                if circuit_lam is not None:
                    return circuit_lam
                # Several circuits serving: the dial changes nothing (see apply), so no echo.
                if await self._several_circuits_serving():
                    return None

            sae = AttachedSAEState().attached_sae
            if sae is None:
                return None  # apply will no-op; an echoed lambda would lie

            from miserver.db.base import async_session_factory
            from miserver.db.repositories.profile_repository import ProfileRepository

            profile_name = getattr(request, "profile", None)
            async with async_session_factory() as session:
                repo = ProfileRepository(session)
                profile = (await repo.get_by_name(profile_name)
                           if profile_name else await repo.get_active())
            if profile_name and profile is None:
                if ensure_named_profile:
                    from miserver.core.errors import ProfileNotFoundError

                    raise ProfileNotFoundError(
                        f"Profile '{profile_name}' not found",
                        details={"profile": profile_name},
                    )
                return None  # apply will raise ProfileNotFound; don't echo first

            # Same decision core as apply (resolution + cap + no-op rules
            # all inside): None means apply will no-op — emit no header.
            return self._plan_effective_intensity(
                raw=raw,
                profile=profile,
                explicit=bool(profile_name),
                steering_enabled=sae.is_steering_enabled,
                has_live_values=bool(sae.get_steering_values()),
            )
        except MiServerError:
            raise  # ensure_named_profile contract — not an echo failure
        except Exception as exc:
            # No exc_info: this fires per dialed request on an
            # unauthenticated endpoint — a DB outage must not become a
            # traceback-per-request log flood (010 R3).
            _svc.logger.warning(
                "intensity_echo_resolution_failed",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return None

    async def _several_circuits_serving(self) -> bool:
        """True when more than one circuit serves in FULL mode — the state in which
        `_active_full_circuit` answers None by design (F19 R3-06) and a per-request dial must
        therefore change NOTHING rather than fall through to the single-SAE profile path.

        ⚠ Found on hardware 2026-10-16 (two disjoint circuits on Qwen2.5-7B): that fall-through
        dialled whichever SAE `attached_sae` returned, under the CLUSTER envelope, and echoed it —
        `"off"` came back `X-miLLM-Steering-Intensity: 0` on a response both circuits steered at
        1.0, and `"max"` echoed 1.5. The R3-06 log line already said the dial was "suppressed";
        nothing suppressed it. Best-effort: an unreadable table reads False (the old behaviour).
        """
        try:
            from miserver.db.base import async_session_factory
            from miserver.db.repositories.circuit_repository import CircuitRepository

            async with async_session_factory() as session:
                actives = await CircuitRepository(session).list_active()
            return sum(1 for c in actives if getattr(c, "serving_mode", None) == "full") > 1
        except Exception as exc:  # noqa: BLE001 - observability must never fail a request
            _svc.logger.warning("several_circuits_check_failed", error=str(exc))
            return False

    async def _active_full_circuit(self) -> Optional[Any]:
        """The active circuit when it is serving in FULL multi-SAE mode.

        A slice-fallback circuit is steered by a cluster profile, so the
        ordinary profile path owns it — returning it here would double-apply.
        Best-effort: a DB hiccup must not fail a chat request.
        """
        try:
            from miserver.db.base import async_session_factory
            from miserver.db.repositories.circuit_repository import CircuitRepository

            async with async_session_factory() as session:
                actives = await CircuitRepository(session).list_active()

            # F19 R3-06: with SEVERAL circuits serving, no single one describes
            # the response.
            #
            # This read `get_active()`, which returns the most recently updated
            # row — so the dial, the intensity resolution and the rung header
            # all described ONE of two serving circuits while the response
            # carried both circuits' summed steering. An operator dialling
            # "the active circuit" changed a different circuit than the one the
            # header named.
            #
            # Same rule as composition, for the same reason: return None rather
            # than name one arbitrarily. A per-circuit dial is future work
            # (recorded in the FTASKS); until then, refusing to guess is the
            # only honest answer.
            full = [
                c for c in actives
                if getattr(c, "serving_mode", None) == "full"
            ]
            if not full:
                return None
            if len(full) > 1:
                _svc.logger.info(
                    "circuit_dial_ambiguous_several_serving",
                    circuit_ids=[getattr(c, "id", None) for c in full],
                    detail=(
                        "several circuits are serving, so no single circuit's "
                        "dial or evidence describes the response — the "
                        "per-request dial and the rung header are both "
                        "suppressed"
                    ),
                )
                return None
            return full[0]
        except Exception as e:
            # F18 R3-14: returning None here is indistinguishable from "no
            # circuit is active", which is the NORMAL case and is logged
            # nowhere. So during a Postgres blip every dialled request silently
            # degrades to unsteered AND drops the rung header, and an operator
            # watching the logs cannot tell "nothing is active" from "we could
            # not find out". `error=str(e)` alone loses the type and the
            # traceback that would say which it was.
            _svc.logger.warning(
                "active_circuit_lookup_failed",
                error=str(e),
                error_type=type(e).__name__,
                detail=(
                    "could not determine whether a circuit is active — this "
                    "request served UNSTEERED and dropped its rung header; "
                    "this is NOT the same as no circuit being active"
                ),
                exc_info=True,
            )
            return None

    @staticmethod
    def _circuit_definition(circuit: Any) -> Optional[Any]:
        """Parse a circuit row's stored ``circuit-definition/v1`` document."""
        from miserver.api.schemas.circuit import CircuitDefinitionV1
        from miserver.core.document_versions import v1_view

        try:
            return CircuitDefinitionV1.model_validate(v1_view(circuit.circuit_meta or {}))
        except Exception:
            # F18 R3-13: this returned None with NO LOG ANYWHERE. A corrupt
            # `circuit_meta` therefore made both the dial and the rung echo
            # degrade to "nothing is steering" with zero operator-visible
            # signal — no warning, no counter, no header. The circuit still
            # reads ACTIVE in the management API and steers nothing, forever,
            # and the only way to discover it is to notice the model stopped
            # behaving differently.
            #
            # Going quietly dark is the failure mode this codebase treats as
            # worse than raising. Say it, once per call, with the reason.
            _svc.logger.warning(
                "circuit_definition_unparseable",
                circuit_id=getattr(circuit, "id", None),
                detail=(
                    "the stored circuit document no longer validates against "
                    "the v1 contract — this circuit reads active but cannot "
                    "steer; re-import it from miWorkbench"
                ),
                exc_info=True,
            )
            return None

    async def _steering_circuit(self) -> Optional[Any]:
        """The active circuit IF it is genuinely steering right now.

        The single predicate behind all three surfaces — the apply, the λ echo,
        and the rung echo. R1 fixed the λ echo's copy of these rules and left
        the rung echo's, so a response could still advertise
        ``X-miLLM-Circuit-Rung: 2`` while nothing was steering. Any surface that
        answers "what is steering" must ask THIS, never re-derive it.

        Memoised in a CONTEXTVAR, not on ``self``. R2 cached this on the
        service "which is request-scoped" — it is not: ``get_inference_service``
        is ``@lru_cache``'d and its own docstring reads "Singleton inference
        service", so the memo was written once per PROCESS and never
        invalidated. That advertised a deactivated circuit's rung header
        forever after the first request, and in the negative case permanently
        suppressed the rung disclosure while steering was live — resurrecting
        the exact overclaim R2 was written to kill. A contextvar cannot outlive
        the request that set it.
        """
        cached = _svc._STEERING_CIRCUIT_MEMO.get()
        if cached is not _svc._MEMO_UNSET:
            return cached
        result = await self._steering_circuit_uncached()
        _svc._STEERING_CIRCUIT_MEMO.set(result)
        return result

    async def _steering_circuit_uncached(self) -> Optional[Any]:
        circuit = await self._active_full_circuit()
        if circuit is None:
            return None
        definition = self._circuit_definition(circuit)
        if definition is None:
            return None
        # F18: one derivation. `is_serveable` asks exactly the question this
        # predicate asked by hand — are there members, and is at least one of
        # their layers attached — from the SAME plan the apply drives. An
        # echoed rung header on a circuit that is not steering would attach an
        # evidence claim to an intervention that never happened.
        from miserver.ml.circuit_steering import CircuitSteeringEngine
        from miserver.services.sae_service import AttachedSAEState

        plan = CircuitSteeringEngine(AttachedSAEState()).plan_for(definition, circuit)
        if not plan.is_serveable:
            return None
        return circuit

    async def _resolve_active_circuit_intensity(
        self, raw: "float | str | None"
    ) -> Optional[float]:
        """Echo-side twin of the apply-side circuit resolution (same core)."""
        circuit = await self._steering_circuit()
        if circuit is None:
            return None
        return self._resolve_circuit_intensity(raw, circuit)

    async def _any_layer_composed(self) -> bool:
        """True if ANY live claim is composed (F19).

        Fails OPEN — deliberately, and this is a real trade-off rather than an
        oversight. An unreadable claim table reports NOT composed, so the rung
        header still describes a single circuit.

        F19 R1-07: this docstring previously claimed the opposite ("fails
        CLOSED"), as did a comment in `active_circuit_rung`, while the code
        below returned False. Two of the three statements were wrong, and a
        reader auditing this for honesty would have read the prose. Whichever
        behaviour is chosen, they must agree — a docstring that lies about a
        safety property is worse than either choice.

        The reasoning for fail-open: composition requires an explicit operator
        override and is rare; an unreachable claims table is comparatively
        common (a Postgres blip) and already degrades the rest of this path.
        Suppressing on every DB error would silently delete the rung disclosure
        for every request during a blip — losing an honesty signal far more
        often than it prevents a wrong one, and losing it in the direction that
        tells the operator LESS.

        The residual risk is stated, not hidden: during a blip WITH a live
        composition, a response carries a rung header describing one circuit
        when two contributed. The warning logged on that path says so
        explicitly, and the claim gate is what keeps composition rare.
        """
        try:
            from miserver.db.base import async_session_factory
            from miserver.services.circuit_claim_registry import CircuitClaimRegistry

            async with async_session_factory() as session:
                claims = await CircuitClaimRegistry(session).live_claims()
            return any(c.composed for c in claims)
        except Exception as e:
            # NOT fail-closed, deliberately, and this is a real trade-off.
            #
            # Composition requires an explicit operator override and is rare;
            # an unreachable claims table is comparatively common (a Postgres
            # blip) and already degrades the rest of this path. Suppressing on
            # every DB error would silently delete the rung disclosure for
            # every request during a blip — losing an honesty signal far more
            # often than it prevents a wrong one, and losing it in the
            # direction that tells the operator LESS.
            #
            # So: report not-composed, and say loudly that the answer is
            # unverified. The claim gate is what keeps composition rare; this
            # is a read of it, not the gate itself.
            _svc.logger.warning(
                "circuit_claims_unreadable_assuming_uncomposed",
                error=str(e),
                error_type=type(e).__name__,
                detail=(
                    "could not determine whether any layer is composed — "
                    "assuming not, so the rung header still describes a single "
                    "circuit; if a composition IS live this header understates "
                    "what produced the response"
                ),
            )
            return False

    async def active_circuit_rung(self) -> Optional[tuple[int, str]]:
        """`(rung, rung_language)` of the active full-serving circuit, or None.

        Feeds the ``X-miLLM-Circuit-Rung`` echo so a dial client can show what
        it is steering with. The phrase is rendered from the evidence ladder —
        never composed here — so the header can never overclaim.
        """
        circuit = await self._steering_circuit()
        if circuit is None:
            return None

        # F19: SUPPRESS the header when any served layer is COMPOSED. The rung
        # describes ONE circuit's evidence; when two circuits sum on a layer,
        # no single rung describes what the user actually received, and
        # emitting either one would overclaim. Same rule that already omits the
        # header for slice-fallback.
        #
        # An unreadable claims table reports NOT composed (see
        # `_any_layer_composed` — fail-OPEN, with the trade-off argued there).
        # The residual risk is a rung header describing one circuit during a DB
        # blip that hides a live composition; that path logs the ambiguity.
        if await self._any_layer_composed():
            _svc.logger.info(
                "circuit_rung_header_suppressed_composed",
                circuit_id=getattr(circuit, "id", None),
                detail=(
                    "a served layer carries more than one circuit, so no "
                    "single circuit's evidence describes the response"
                ),
            )
            return None

        from miserver.core.circuit_evidence import rung_language

        # R3: an unguarded int() on a NULL/garbage rung column raised, and the
        # route swallows it with a bare except — silently disabling the rung
        # disclosure with nothing in the logs. Degrade DOWNWARD to MINED
        # instead, matching _coerce, and say so loudly.
        try:
            rung = int(circuit.rung)
        except (TypeError, ValueError):
            _svc.logger.warning(
                "circuit_rung_uncoercible_degraded_to_mined",
                circuit_id=getattr(circuit, "id", None),
                raw_rung=repr(getattr(circuit, "rung", None)),
            )
            rung = 0
        return rung, rung_language(rung)

    async def _apply_request_circuit_steering(
        self,
        intensity_raw: "float | str | None",
        request_id: Optional[str] = None,
    ) -> Optional[dict]:
        """Per-request dial over an ACTIVE CIRCUIT (Feature 14).

        A circuit spans layers, so one global λ scales EVERY member together —
        each through its own layer's SAE. This is why the circuit dial cannot
        reuse the single-SAE path above: that one saves and restores exactly
        one SAE, which would leave the other layers permanently dialled.

        Returns the per-layer saved state for ``_restore_request_profile``, or
        None when there is no active circuit to dial (the caller then falls
        through to the profile/live-values path unchanged).

        Only ``serving_mode="full"`` is dialled here. A slice-fallback circuit
        is steered by a cluster PROFILE, which the ordinary profile path
        already handles correctly — dialling it here would double-apply.
        """
        from miserver.services.sae_service import AttachedSAEState

        circuit = await self._active_full_circuit()
        if circuit is None:
            return None

        lam = self._resolve_circuit_intensity(intensity_raw, circuit)
        if lam is None:
            return None

        # R2: derive the participating layers from the DEFINITION, the same
        # source the apply below uses. Keying the snapshot on circuit.layers
        # (the DB column) while applying to the definition's member layers let
        # any layer present in one and not the other be dialled but never
        # restored — a per-request override leaking permanently into global
        # state. The two must not be allowed to drift.
        definition = self._circuit_definition(circuit)
        if definition is None:
            return None
        # F18: ONE derivation. The snapshot below is keyed on
        # `plan.claimed_layers`, which is DEFINED as the layers of
        # `plan.members` — the same list the apply drives. F14-R2-01 was the
        # gap between the DB column and those member layers; making them the
        # same object closes it structurally rather than by agreement.
        from miserver.ml.circuit_steering import CircuitSteeringEngine
        from miserver.services.sae_service import SAEService

        state = AttachedSAEState()
        plan = CircuitSteeringEngine(state).plan_for(definition, circuit, intensity=lam)
        members = plan.members
        if not members:
            _svc.logger.info("circuit_dial_noop_no_serving_members",
                        circuit_id=circuit.id)
            return None
        # R2-06: `member_layers` was DELETED here — R1-08 replaced its only
        # consumer with `plan.claimed_entries` and left the assignment behind.
        # The claim set now travels with the plan, filtered into the entries.

        # R1-08: use the plan's OWN attachment snapshot rather than re-reading
        # the registry. `plan_for` already read it; a second read is both pure
        # overhead on the hot path and a drift window — a detach landing
        # between them meant the snapshot the plan reports and the entries this
        # request saves and restores disagree. A narrower version of exactly
        # the drift F18 exists to close.
        # R1-08: the entries the PLAN read, not a second registry read. A
        # detach between the two reads meant the snapshot the plan reports and
        # the entries this request saves and restores disagree — a narrower
        # version of exactly the drift F18 exists to close.
        entries = list(plan.claimed_entries)
        if not entries:
            _svc.logger.info("circuit_dial_noop_no_attached_layers",
                        circuit_id=circuit.id)
            return None

        # The late-bind rule (LATE-BIND-CIRCUITS, 2026-11-28; `CircuitService.activate` holds it at activation): a
        # layer the circuit's import did not bind, now steered through an SAE with other weights, is refused before
        # anything is saved or steered, with this path's refusal for a profile on the wrong SAE (as
        # `_apply_request_steering` refuses a cluster). A layer bound at import is not re-judged (E11-6).
        from miserver.services.circuit_service import late_bind_refusal_text, late_bind_weight_mismatches

        mismatches = late_bind_weight_mismatches(circuit, definition, entries)
        if mismatches:
            from miserver.core.errors import InvalidFeatureIndexError

            _svc.logger.warning("circuit_late_bind_refused_other_weights", circuit_id=circuit.id,
                           layers=[m["layer"] for m in mismatches], path="request_dial")
            raise InvalidFeatureIndexError(
                late_bind_refusal_text(circuit, mismatches),
                details={"circuit_id": circuit.id, "late_bind_weights_mismatch": mismatches},
            )

        # Feature 16 R1: capture the epoch HERE, with the snapshot it belongs
        # to — not at the return. Reading it after the apply absorbed any
        # operator write that landed during the apply window, so the restore
        # compared equal and reverted them: the exact defect F16 exists to fix
        # (TID §3.2 forbids the late read by name).
        saved_epoch = state.steering_epoch

        # Save EVERY participating layer before touching any of them, so the
        # restore is complete even if a later layer fails.
        saved_layers: list[dict] = [
            {
                "sae_id": e.sae_id,
                "layer": e.layer,
                "values": e.sae.get_steering_values(),
                "enabled": e.sae.is_steering_enabled,
            }
            for e in entries
        ]

        if lam == 0.0:
            # Clear as well as disable: set_circuit_steering (the λ>0 path)
            # clears each target SAE first, so disabling alone would leave the
            # previous values resident behind a false flag — visible to
            # get_steering_values and re-armed by any later enable.
            for e in entries:
                e.sae.clear_steering()
                e.sae.enable_steering(False)
            _svc.logger.info("circuit_dial_disabled", circuit_id=circuit.id,
                        layers=[e.layer for e in entries])
            self._note_steering_record("disabled", intensity=0.0)
            return {"circuit": True, "epoch": saved_epoch,
                    "request_id": request_id,
                    "layers": saved_layers}

        # Re-derive from the AUTHORED basis rather than rescaling the live
        # values. Dividing live values by a stored λ cannot recover the basis:
        # (a) activation CLAMPS each member at ±200, and the overflow is gone —
        #     authored 150 at λ=2 stores clamp(300)=200, so 200/2×1 = 100, not
        #     the correct 150; and
        # (b) _serve_full applies `definition.budget.intensity`, which is a
        #     DIFFERENT field from `circuit.intensity` (the DB dial column), so
        #     the divisor was wrong for any circuit whose document declares a
        #     non-1.0 budget intensity.
        # Re-serving from the stored definition is the same path set_intensity
        # uses, so the dial and the management API agree by construction.
        #
        # `definition` and `members` were parsed above to derive the snapshot
        # layers. R3: this block used to re-parse and re-flatten them, leaving
        # two unreachable failure branches whose log events could never fire —
        # so an operator grepping for `circuit_dial_definition_unparseable` to
        # debug a silent no-op would wrongly conclude the document parsed.
        # R1-09: construct OUTSIDE the try. `for_registry` inside it meant a
        # construction fault would surface as `circuit_dial_apply_failed` with
        # an AttributeError string — an apply failure that never reached the
        # apply. That is precisely how R1-05's missing-attribute bug would have
        # presented, and how the two NameErrors during implementation did.
        dial_service = SAEService.for_registry()
        try:
            outcome = dial_service.set_circuit_steering(
                members,
                lam,
                edges=[e.model_dump(mode="json") for e in definition.edges],
                # A per-request apply is NOT authoritative: bumping here would
                # make this request supersede its own restore.
                authoritative=False,
            )
        except Exception as e:
            # The dial must never fail a chat request: restore what we saved
            # and fall through unsteered-by-this-dial.
            # F18 R3-01: retract the rung echo. The header was computed at
            # request entry, before this apply ran, so without this the
            # response advertises `X-miLLM-Circuit-Rung: 2; language="causally
            # validated (edge)"` for an intervention that provably did not
            # happen — an evidence claim about nothing, on the one surface a
            # dial client actually reads. `_steering_circuit`'s docstring names
            # this hazard; R1 closed it for the LOOKUP path and left the
            # apply-failure path open.
            _svc.note_circuit_apply_failed()
            # R3-05: `error=str(e)` alone cannot distinguish a real
            # misconfiguration (SAESetIncompleteError — a member's SAE is gone)
            # from a transient GPU hiccup, so an operator sees one undifferentiated
            # WARN either way. Name the type and keep the traceback.
            _svc.logger.warning(
                "circuit_dial_apply_failed",
                circuit_id=circuit.id,
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            self._restore_request_profile(
                {"circuit": True, "epoch": saved_epoch,
                 "request_id": request_id, "layers": saved_layers}
            )
            # ENH-018 049 (FR-049.11): a dial past the steering range is the REQUEST's fault and is refused (400),
            # not served quietly without the dial: the client asked for this intensity.
            from miserver.core.steering_range import SteeringStrengthOutOfRange

            if isinstance(e, SteeringStrengthOutOfRange):
                raise
            return None

        # R3: the dial discarded set_circuit_steering's result entirely, so a
        # dialled λ=2 could compound cross-layer hazards and clamp every member
        # while PUT /api/circuits/active/intensity — the same operation through
        # the management API — reports both. Two paths to one intervention, one
        # of them silent. The dial cannot put warnings in an OpenAI-shaped
        # response body, but it must not swallow them.
        hazards = list(getattr(outcome, "hazards", None) or [])
        clamps = list(getattr(outcome, "clamp_warnings", None) or [])
        _svc.logger.info(
            "circuit_dial_applied",
            circuit_id=circuit.id,
            intensity=lam,
            layers=[e.layer for e in entries],
            hazard_count=len(hazards),
            clamp_count=len(clamps),
        )
        if hazards or clamps:
            _svc.logger.warning(
                "circuit_dial_hazards",
                circuit_id=circuit.id,
                intensity=lam,
                hazards=[str(h) for h in hazards],
                clamp_warnings=[str(c) for c in clamps],
            )
        # Feature 28: the reader names the circuit's λ from this when the request dialled it.
        self._note_steering_record("circuit", intensity=lam)
        return {"circuit": True, "epoch": saved_epoch,
                "request_id": request_id,
                "layers": saved_layers}

    @classmethod
    def _resolve_circuit_intensity(
        cls, raw: "float | str | None", circuit: Any
    ) -> Optional[float]:
        """Resolve a dial value against the CIRCUIT's intensity envelope.

        Symbolic values resolve against the circuit's authored range when the
        stored document declares one, else the configured circuit envelope.
        A numeric dial is capped at the same ceiling so /v1 can never exceed
        what an authenticated ``PUT /api/circuits/active/intensity`` accepts.
        """
        from miserver.core.config import settings

        if raw is None:
            return None

        lo = float(settings.CIRCUIT_INTENSITY_MIN)
        hi = float(settings.CIRCUIT_INTENSITY_MAX)
        # R3: the configured envelope is operator-set and unvalidated. Inverted
        # bounds would invert the dial itself ("max" → the floor), so normalise
        # here the way sae_service already does for its own envelope.
        if lo > hi:
            lo, hi = hi, lo
        budget = ((circuit.circuit_meta or {}).get("budget") or {})
        declared = budget.get("intensity_range")
        if isinstance(declared, list) and len(declared) == 2:
            try:
                d_lo, d_hi = float(declared[0]), float(declared[1])
                if d_lo > d_hi:
                    d_lo, d_hi = d_hi, d_lo
                # Intersect with the config envelope — an authored range must
                # not smuggle overdrive past the dial's own bounds.
                lo, hi = max(lo, d_lo), min(hi, d_hi)
                if lo > hi:
                    lo, hi = float(settings.CIRCUIT_INTENSITY_MIN), float(
                        settings.CIRCUIT_INTENSITY_MAX
                    )
            except (TypeError, ValueError):
                pass

        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            lam = float(raw)
            # R3: NaN and +inf both survive max(lo, min(hi, x)) and resolve to
            # the CEILING — a garbage dial silently producing the most
            # aggressive intervention available. Reject rather than fail open.
            if not math.isfinite(lam):
                return None
            # Dialling to 0 (off) is ALWAYS allowed, even below an authored floor.
            if lam == 0.0:
                return 0.0
            # Clamp to BOTH ends of the intersected envelope. R2: this capped
            # at `hi` but ignored `lo`, so a numeric dial could sit below an
            # authored floor that "min" itself refuses to go below — the
            # symbolic and numeric paths disagreeing about the same envelope.
            return max(lo, min(hi, lam))
        return {"off": 0.0, "min": lo, "max": hi}.get(raw)

    async def _apply_request_steering(
        self,
        profile_name: Optional[str],
        intensity_raw: "float | str | None" = None,
        request_id: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Apply per-request steering override: a named profile, an intensity
        dial (Feature 10), or both.

        Must be called INSIDE the request-queue semaphore so that only one
        request can mutate the global steering state at a time.  Saves the
        current steering state and returns it so _restore_request_profile can
        undo the override after generation completes.

        Semantics (010_FTDD):
        - profile_name set → that profile's λ=1-basis values are the base.
        - profile_name None + dial set → the ACTIVE profile is the base; with
          no active profile, the live steering values are treated as a λ=1
          base (never enabling steering that wasn't already enabled).
        - A request λ OVERRIDES the stored intensity (absolute dial, not a
          multiplier); λ absent (None) falls back to the stored intensity.
        - Effective λ == 0 disables steering for this request only.

        Returns None when there is nothing to override (no SAE attached, or
        nothing to scale) — no restore is needed and generation proceeds under
        the current global steering.

        Raises a MiServerError subclass when the requested profile genuinely cannot
        be applied (profile not found, out-of-range feature index). Out-of-range
        VALUES no longer reject — they clamp to the steering range at apply time
        (Feature 8 / PADR v1.1: cluster strengths scaled by the intensity dial
        may legitimately exceed the range).  Raising rather than silently falling through is
        deliberate: the client explicitly asked for this profile's causal
        influence, so serving a response under the *wrong* steering would be a
        silent correctness failure.  The error propagates to the API layer and
        becomes a 4xx response.
        """
        from miserver.services.sae_service import AttachedSAEState
        from miserver.db.base import async_session_factory
        from miserver.db.repositories.profile_repository import ProfileRepository
        from miserver.core.errors import (
            InvalidFeatureIndexError,
            ProfileNotFoundError,
        )

        # Feature 14: an ACTIVE CIRCUIT is the base for a dial-only request —
        # its members span layers, so scaling them needs the multi-SAE path
        # (this function's single-SAE base would only ever reach layer[0]).
        # A named profile still wins: the client asked for that profile
        # explicitly.
        if not profile_name and intensity_raw is not None:
            circuit_saved = await self._apply_request_circuit_steering(
                intensity_raw, request_id=request_id
            )
            if circuit_saved is not None:
                return circuit_saved
            # Several circuits serving: no single circuit's dial describes the response, and the
            # single-SAE path below would dial ONE of their SAEs under the cluster envelope. The
            # request runs under the circuits' own steering, unchanged, and says so by carrying
            # no intensity echo (`resolve_request_intensity` applies the same rule).
            if await self._several_circuits_serving():
                _svc.logger.info(
                    "request_dial_ignored_several_circuits",
                    detail="several circuits are serving; the per-request dial changes nothing",
                )
                return None

        entries = AttachedSAEState().entries()
        if not entries:
            # No SAE attached — a profile cannot steer anything.  This is not an
            # error (the base model still answers); log and proceed unsteered.
            _svc.logger.info(
                "request_profile_no_sae_attached",
                profile=profile_name,
            )
            return None

        async with async_session_factory() as session:
            repo = ProfileRepository(session)
            if profile_name:
                profile = await repo.get_by_name(profile_name)
                if not profile:
                    raise ProfileNotFoundError(
                        f"Profile '{profile_name}' not found",
                        details={"profile": profile_name},
                    )
            else:
                # Dial-only request: the base is the active profile (the
                # running cluster), or the live steering values if none.
                profile = await repo.get_active()

        explicit = bool(profile_name)

        # 028 FU-1: THE PROFILE'S OWN SAE, by its recorded sae_id/layer — this path steered the
        # FIRST attached entry, so with two SAEs a profile authored on one was written into the
        # other's basis. Not attached, or ambiguous, refuses (a 4xx): the client asked for this
        # profile's influence, and serving it on the wrong SAE is a silent correctness failure.
        # With no profile at all (a dial over live values) the base stays the first entry.
        from miserver.services.profile_targeting import select_profile_entry

        target = select_profile_entry(profile, entries) if profile is not None else entries[0]
        sae = target.sae
        if explicit:
            # ENH-016 048 (FR-048.12): a named profile on a layer a J-Lens profile holds is refused.
            from miserver.services.jlens_runtime import JLensRuntime

            JLensRuntime().refuse_if_held(
                target.layer, {"kind": "profile", "id": getattr(profile, "id", None),
                               "name": getattr(profile, "name", profile_name)})

        from miserver.core.steering_range import check_effective, max_intensity

        # Cluster gate parity (round-2 find): the per-request path must apply
        # the same declared-feature-space check as every other activation
        # path — index bounds alone can pass by coincidence on a mismatched
        # SAE, silently applying meaningless steering. Runs before ANY other
        # decision (pre-010 ordering) so that even an empty-membership
        # cluster authored for a different SAE refuses instead of falling
        # through to a live-values base.
        if profile is not None and getattr(profile, "source_kind", None) == "cluster":
            declared = ((profile.cluster_meta or {}).get("sae") or {}).get("n_features")
            if declared is not None and int(declared) != sae.d_sae:
                raise InvalidFeatureIndexError(
                    f"Profile '{profile.name}' is a cluster authored for an SAE "
                    f"with {declared} features; the attached SAE has "
                    f"{sae.d_sae} — steering would be meaningless.",
                    details={"profile": profile.name,
                             "declared_n_features": declared,
                             "d_sae": sae.d_sae},
                )
            # The late-bind weights rule (operator decision 2026-11-28; `ProfileService._validate_activation`) holds
            # here too: an UNBOUND cluster named by a request steers the one attached SAE, and its import compared no
            # weights (nothing was attached). A known difference is refused, as the width above is. Found by the S-1
            # review (2026-11-28): only the activation routes compared the weights, so `profile: <name>` steered a
            # cluster built on weights A through an SAE of the same shape with weights B.
            # LATE-BIND-SWAP (2026-11-28): and a cluster BOUND to an SAE that has since been replaced (the same id
            # with other weights, or a re-pointed id) is judged the same way: `cluster_late_bind_mismatch`, the one
            # rule both cluster paths share.
            from miserver.services.profile_service import cluster_late_bind_mismatch, cluster_late_bind_text

            facts = cluster_late_bind_mismatch(profile, target)
            if facts is not None:
                raise InvalidFeatureIndexError(
                    cluster_late_bind_text(profile.name, facts, refused="steering would be meaningless"),
                    details={"profile": profile.name, **facts},
                )

        # ONE decision core for "what will this request run under" — shared
        # with the echo header so the two can never drift (R2/R3 finds):
        # symbolic resolution and the ceiling cap happen inside the planner.
        # All no-op decisions live there too; the raises (gate above, index
        # validation below) stay here.
        effective = self._plan_effective_intensity(
            raw=intensity_raw,
            profile=profile,
            explicit=explicit,
            steering_enabled=sae.is_steering_enabled,
            has_live_values=bool(sae.get_steering_values()),
        )
        if effective is None:
            _svc.logger.info(
                "steering_intensity_noop",
                profile=profile.name if profile else None,
                explicit=explicit,
                intensity=intensity_raw,
                steering_enabled=sae.is_steering_enabled,
            )
            return None
        if (isinstance(intensity_raw, (int, float))
                and 0.0 < effective < float(intensity_raw)):
            # Numeric dial was capped at the authored/config ceiling —
            # observable for operators correlating dial requests (EC-10.2).
            _svc.logger.info(
                "request_intensity_capped_at_authored_max",
                requested=float(intensity_raw),
                applied=effective,
                profile=profile.name if profile else None,
            )

        if effective == 0.0:
            # Effective λ 0 disables steering for this request only —
            # uniformly, whatever the base would have been. NOTE: this
            # deliberately skips per-feature index validation (nothing is
            # applied), so a profile that would 400 at λ=0.01 succeeds at
            # λ=0 — pinned by test, documented in the API reference.
            saved: dict = {
                "values": sae.get_steering_values(),
                "enabled": True,
                "epoch": AttachedSAEState().steering_epoch,
                "request_id": request_id,
                # 028 FU-1: restore THIS entry, not whichever is first at restore time.
                "sae_id": target.sae_id,
                "layer": target.layer,
            }
            sae.enable_steering(False)
            self._note_steering_record("disabled", intensity=0.0)
            _svc.logger.info(
                "request_steering_disabled",
                profile=profile.name if profile else None,
                base="profile" if (profile is not None and profile.steering)
                     else "live",
                intensity=0.0,
            )
            return saved

        if profile is not None and profile.steering:
            # The request dial is ABSOLUTE: it overrides the stored intensity
            # rather than multiplying it (010 pitfall 1); the planner already
            # folded the stored-λ fallback into `effective`.
            #
            # Parse and validate the profile's steering before mutating any
            # state, so a bad value fails cleanly without leaving partial
            # steering applied. Values are stored at lambda=1 basis (Feature
            # 8): scale by λ. ENH-018 049 (FR-049.11): a value outside the
            # steering range is REFUSED, never clamped (a clamp turned a
            # multi-feature direction). Out-of-range indices also reject:
            # they are meaningless for the attached SAE.
            steering: dict[int, float] = {}
            for k, v in profile.steering.items():
                idx = int(k)
                if not 0 <= idx < sae.d_sae:
                    raise InvalidFeatureIndexError(
                        f"Profile '{profile.name}' references feature {idx}, "
                        f"out of range [0, {sae.d_sae}) for the attached SAE.",
                        details={"profile": profile.name, "feature_idx": idx,
                                 "d_sae": sae.d_sae},
                    )
                steering[idx] = check_effective(
                    float(v) * effective, feature_idx=idx, layer=target.layer, intensity=effective,
                    max_intensity=max_intensity(float(x) for x in profile.steering.values()),
                    where="request dial")
        else:
            # Dial over live steering: the planner guaranteed live values
            # exist and steering is enabled (it returns None otherwise —
            # never enabling unconfigured steering, never falling through
            # for a named-but-empty profile).
            live = sae.get_steering_values()
            live_limit = max_intensity(float(x) for x in live.values())
            steering = {int(i): check_effective(float(v) * effective, feature_idx=int(i),
                                                layer=target.layer, intensity=effective,
                                                max_intensity=live_limit, where="request dial")
                        for i, v in live.items()}

        # Save the state we are about to overwrite
        saved = {
            "values": sae.get_steering_values(),
            "enabled": sae.is_steering_enabled,
            "epoch": AttachedSAEState().steering_epoch,
            "request_id": request_id,
            # 028 FU-1: restore THIS entry, not whichever is first at restore time.
            "sae_id": target.sae_id,
            "layer": target.layer,
        }

        # set_steering_batch MERGES into the live dict (sae_wrapper) — clear
        # first so the request runs under EXACTLY its base, not the union of
        # the base and whatever live steering existed (010 R3: a named
        # profile was silently superimposed on operator-set values; restore
        # already clears, apply didn't).
        sae.clear_steering()
        sae.set_steering_batch(steering)
        sae.enable_steering(True)

        # Feature 28: what this request applied, for LABELLING the report (never its source).
        # Since 028 FU-1 the entry is the profile's own (`target`), which the report names.
        first = target
        if profile is not None and profile.steering:
            from miserver.core.steering_state import count_clamped as _count_clamped

            self._note_steering_record(
                "profile",
                sae_id=first.sae_id if first is not None else None,
                layer=first.layer if first is not None else None,
                applied=dict(steering),
                clamped=_count_clamped(
                    (int(k), float(v) * effective) for k, v in profile.steering.items()
                ),
                profile_name=profile.name,
                profile_source="request" if explicit else "active",
                profile_sae_id=getattr(profile, "sae_id", None),
                intensity=effective,
            )
        else:
            self._note_steering_record("dial", intensity=effective)

        _svc.logger.info(
            "request_steering_applied",
            profile=profile.name if profile else None,
            intensity=effective,
            features=len(steering),
        )
        return saved

    def _note_steering_record(self, kind: str, **fields: Any) -> None:
        """Record what this request applied, keeping the epoch read at admission."""
        from miserver.services.steering_report import RequestSteeringRecord

        current = _svc._REQUEST_STEERING.get()
        epoch = getattr(current, "epoch_at_admission", None)
        if epoch is None:
            epoch = self._current_steering_epoch()
        _svc._REQUEST_STEERING.set(RequestSteeringRecord(kind=kind, epoch_at_admission=epoch, **fields))

    @staticmethod
    def _current_steering_epoch() -> Optional[int]:
        try:
            from miserver.services.sae_service import AttachedSAEState

            return AttachedSAEState().steering_epoch
        except Exception:  # noqa: BLE001 - no SAE service: no epoch to compare
            return None

    async def _dispatch_request_steering(
        self, request: Any, request_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """THE one place a generation site decides which per-request apply runs (FTID §3.3).

        Must be called INSIDE `_admit()`. Records `epoch_at_admission` first, so `changed`
        (FR-28.3.6) compares against the state the request was admitted under.
        """
        from miserver.services.steering_report import RequestSteeringRecord

        _svc._REQUEST_STEERING.set(RequestSteeringRecord(
            kind="none", epoch_at_admission=self._current_steering_epoch()
        ))
        # 048 (FTDD §6.6, IC-048-4, task 3.7): the J-Lens write ledger starts empty for every request, here in the
        # slot; the prefill defines the prompt length the `prompt|generated` scopes count from.
        from miserver.services.jlens_write_ledger import LEDGER as _JLENS_LEDGER

        _JLENS_LEDGER.reset()
        # 056 FR-056.34 (task 5.1, M38, M42): THE one open of the barrier ledger per request, BEFORE the
        # explicit-unsteered branch (an explicitly unsteered request is still guarded, PD-056-8). `in_scope` is read
        # ONCE here (D28: the active profile's `barrier_ids`, the comparison window; task 5.6), with the armed set.
        self._open_barrier_scope(request, request_id)
        steering = getattr(request, "steering", None)
        if steering is not None:
            if not steering.features:
                # PD-048-7 (M5): an explicitly unsteered request is unsteered by J-Lens too, and reports `none`.
                _JLENS_LEDGER.suppress()
                return self._apply_explicit_unsteered(request_id)
            return self._apply_inline_steering(steering, request_id)
        profile = getattr(request, "profile", None)
        intensity = getattr(request, "steering_intensity", None)
        if profile or intensity is not None:
            return await self._apply_request_steering(profile, intensity, request_id=request_id)
        return None

    @staticmethod
    def _open_barrier_scope(request: Any, request_id: Optional[str] = None) -> None:
        """Open the request's barrier ledger scope (056 FTID §3.6) and decide its text capture (D38, FR-056.55).

        `scoped_probe_ids(request)` is consulted exactly once per generation site, and the ledger opens with ONLY the
        armed barriers it names (D28 is per barrier, 056 review r2, R2-1: one named barrier used to bring every armed
        barrier into the request). The capture decision reads the settings once, here at admission, for those same
        barriers. Raises nothing it does not have to: a failure to read the scope opens the ledger out of scope
        (nothing steered) and is logged.
        """
        from miserver.services import barrier_steer_arming, barrier_steer_capture
        from miserver.services.barrier_steer_ledger import LEDGER as _BARRIER_LEDGER
        from miserver.services.barrier_steer_runtime import RUNTIME as _BARRIER_RUNTIME

        armed = tuple(_BARRIER_RUNTIME.armed_snapshot())
        acting: tuple[Any, ...] = ()
        if armed:
            try:
                named = barrier_steer_arming.scoped_probe_ids(request)
                acting = tuple(a for a in armed if a.probe_id in named)
            except Exception as exc:  # noqa: BLE001 - an unreadable scope steers nothing, loudly
                _svc.logger.warning("barrier_steer_scope_unreadable", error=type(exc).__name__)
                acting = ()
        _BARRIER_LEDGER.open(in_scope=bool(acting), armed=acting, n_prompt=None)
        barrier_steer_capture.begin(request, acting, request_id)

    @staticmethod
    def _select_inline_entry(steering: Any, entries: list[Any]) -> Any:
        """The ONE attached entry an inline set steers (FR-28.1.3, FR-28.1.4).

        Selected from the REGISTRY, never `attached_sae` (the first entry — the recorded profile
        defect). Ambiguity refuses, as `AttachedSAEState.by_layer` returns nothing rather than
        pick a basis.
        """
        from miserver.core.errors import InvalidParameterError, SAENotAttachedError

        sae_id = steering.sae_id
        if sae_id is not None:
            matches = [e for e in entries if e.sae_id == sae_id]
            if not matches:
                raise SAENotAttachedError(
                    f"steering.sae_id '{sae_id}' is not attached"
                    + (f"; attached: {sorted({e.sae_id for e in entries})}" if entries
                       else "; no SAE is attached"),
                    details={"param": "steering.sae_id", "sae_id": sae_id},
                )
        else:
            matches = list(entries)
            if not matches:
                raise SAENotAttachedError(
                    "inline steering needs an attached SAE, and none is attached",
                    details={"param": "steering"},
                )
        if len(matches) > 1:
            pairs = [(e.sae_id, e.layer) for e in matches]
            what = (f"'{sae_id}' is attached at {len(matches)} layers" if sae_id is not None
                    else f"{len(matches)} SAEs are attached")
            raise InvalidParameterError(
                f"inline steering is ambiguous: {what} — "
                + ", ".join(f"({sid}, layer {lay})" for sid, lay in pairs)
                + (". Name one with steering.sae_id." if sae_id is None
                   else ". One sae_id must name exactly one attached entry."),
                details={"param": "steering.sae_id",
                         "attached": [{"sae_id": sid, "layer": lay} for sid, lay in pairs]},
            )
        return matches[0]

    def _validate_inline_steering(self, steering: Any) -> Any:
        """Every in-slot check, mutating nothing: selection and index range (FR-28.1.6).

        Also the streaming route's dry run (FTASKS 6.4), so a bad `sae_id` or index answers a
        proper 400 before the 200 is committed. Returns the selected entry.
        """
        from miserver.core.errors import InvalidFeatureIndexError
        from miserver.services.sae_service import AttachedSAEState

        entry = self._select_inline_entry(steering, AttachedSAEState().entries())
        # ENH-016 048 (PD-048-2, FR-048.12): a layer a J-Lens profile holds is refused before
        # generation (the streaming dry run included), from the in-memory runtime: no DB read.
        from miserver.services.jlens_runtime import JLensRuntime

        JLensRuntime().refuse_if_held(
            entry.layer, {"kind": "inline", "id": entry.sae_id, "name": None})
        d_sae = entry.sae.d_sae
        for feature in steering.features:
            if not 0 <= feature.index < d_sae:
                raise InvalidFeatureIndexError(
                    f"steering.features index {feature.index} is out of range [0, {d_sae}) for "
                    f"SAE '{entry.sae_id}' at layer {entry.layer}",
                    details={"param": "steering.features", "feature_idx": feature.index,
                             "d_sae": d_sae, "sae_id": entry.sae_id},
                )
        return entry

    def check_inline_steering(self, request: Any) -> None:
        """The streaming route's pre-commit dry run of the in-slot checks (FTDD §5.1). State can
        still change before admission; the in-slot check is authoritative."""
        steering = getattr(request, "steering", None)
        if steering is not None and steering.features:
            self._validate_inline_steering(steering)

    @staticmethod
    def _save_entries(entries: list[Any]) -> list[dict[str, Any]]:
        """Every entry's values AND enabled flag — the per-layer shape the restore serves."""
        return [
            {
                "sae_id": e.sae_id,
                "layer": e.layer,
                "values": e.sae.get_steering_values(),
                "enabled": e.sae.is_steering_enabled,
            }
            for e in entries
        ]

    def _apply_inline_steering(
        self, steering: Any, request_id: Optional[str] = None
    ) -> dict[str, Any]:
        """Steer THIS request with exactly `steering` (FR-28.1.2 – FR-28.1.7, FR-28.1.10).

        Validates before mutating; refuses any strength outside the range (`check_effective`, FR-049.11); saves every
        attached entry; then the target carries only these features and every OTHER entry is
        disabled with `enable_steering(False)` — disabled, not suppressed, so their sensing and
        monitoring keep recording (T-79, T-80). Never bumps the steering epoch: an inline apply is
        not an authoritative writer, and bumping would make the request supersede its own restore.
        """
        from miserver.core.steering_state import applied_set, count_clamped
        from miserver.services.sae_service import AttachedSAEState

        state = AttachedSAEState()
        target = self._validate_inline_steering(steering)
        pairs = [(f.index, f.strength) for f in steering.features]
        applied = applied_set(pairs)  # refuses an out-of-range strength before anything moves (FR-049.11)
        clamped = count_clamped(pairs)
        entries = state.entries()
        saved = {
            "kind": "inline",
            "epoch": state.steering_epoch,
            "request_id": request_id,
            "layers": self._save_entries(entries),
        }
        try:
            # set_steering_batch MERGES, so clear first: the request runs under EXACTLY this set.
            target.sae.clear_steering()
            target.sae.set_steering_batch(applied)
            target.sae.enable_steering(True)
            for entry in entries:
                if entry is not target:
                    entry.sae.enable_steering(False)  # T-79: unsteered for this request
        except BaseException:
            # A mutation raising part-way restores the saved shape before re-raising.
            self._restore_request_profile(saved)
            raise
        self._note_steering_record(
            "inline", sae_id=target.sae_id, layer=target.layer, applied=dict(applied),
            clamped=clamped,
        )
        _svc.logger.info(
            "request_inline_steering_applied",
            request_id=request_id,
            sae_id=target.sae_id,
            layer=target.layer,
            features=len(applied),
            clamped=clamped,
        )
        return saved

    def _apply_explicit_unsteered(
        self, request_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """`steering: {"features": []}`: steering off on EVERY attached entry for this request
        (FR-28.2.2), whatever profile, circuit or manual steering is live. Disabled, not
        suppressed (T-80). None when nothing is attached — there is nothing to turn off."""
        from miserver.services.sae_service import AttachedSAEState

        state = AttachedSAEState()
        entries = state.entries()
        self._note_steering_record("unsteered")
        if not entries:
            return None
        saved = {
            "kind": "unsteered",
            "epoch": state.steering_epoch,
            "request_id": request_id,
            "layers": self._save_entries(entries),
        }
        try:
            for entry in entries:
                entry.sae.enable_steering(False)
        except BaseException:
            self._restore_request_profile(saved)
            raise
        _svc.logger.info("request_unsteered_applied", request_id=request_id, entries=len(entries))
        return saved

    def _finish_request_steering(self, saved: Optional[dict[str, Any]]) -> Any:
        """Capture what the hooks ran under, THEN restore (FTDD §6.3).

        The only finish at a non-streaming generation site, so a site cannot restore without
        capturing — after the restore the evidence is gone.
        """
        from miserver.services.steering_report import SteeringSnapshot

        snapshot = SteeringSnapshot.capture()
        self._restore_request_profile(saved)
        return snapshot

    async def _describe_steering(
        self,
        snapshot: Any,
        *,
        record: Any = _svc._MEMO_UNSET,
        epoch_at_admission: Optional[int] = None,
        engine: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        """Label `snapshot` and PUBLISH it as this request's report. Never raises."""
        from miserver.services.steering_report import SteeringReport, SteeringStateReader

        if record is _svc._MEMO_UNSET:
            record = _svc._REQUEST_STEERING.get()
        try:
            report = await SteeringStateReader(self).describe(
                snapshot, record, epoch_at_admission=epoch_at_admission, engine=engine,
                request_id=request_id,
            )
        except Exception as exc:  # noqa: BLE001 - describe already never raises; belt and braces
            _svc.logger.warning("steering_report_unknown", request_id=request_id,
                           reason="read_failed", error=str(exc))
            report = SteeringReport.unknown("read_failed")
        _svc._STEERING_REPORT.set(report)
        # 056 FR-056.36: the request's `miserver_barrier` object, from the same snapshot as the report.
        from miserver.services import barrier_steer_results

        barrier_steer_results.publish_body(getattr(snapshot, "barrier", None))
        return report

    async def _report_unrecorded_path(
        self, entry_epoch: Optional[int], *, engine: str, request_id: Optional[str]
    ) -> Any:
        """The report for a path that applies no per-request steering (CBM, llama.cpp; FTDD
        §2.3): an exit snapshot of global state, described with NO request record, `changed`
        from the epoch read at entry — these paths read global state that can move mid-request."""
        from miserver.services.steering_report import SteeringSnapshot

        return await self._describe_steering(
            SteeringSnapshot.capture(), record=None, epoch_at_admission=entry_epoch,
            engine=engine, request_id=request_id,
        )

    async def _report_steering_for_results(
        self, context: Any, *, request_id: Optional[str] = None, snapshot: Any = None,
        engine: Optional[str] = None, entry_epoch: Optional[int] = None,
    ) -> None:
        """Publish the request's steering report BEFORE its results are built (2026-12-19, demo gap G-E).

        `_probe_finish` builds every result (probe, behaviour, J-Lens watch) and stamps `steering_ref` from the
        published report; the generation sites used to describe steering only AFTER it, so every result of an
        unsteered request read `kind: "unknown"` while `X-miLLM-Steering` said `none`. Called just before each
        `_probe_finish`, while the request's steering is still applied; the later describe republishes the same
        state for the header. Nothing armed (no context) → nothing to stamp, nothing done. Never raises.
        """
        if context is None:
            return
        try:
            if engine is not None:  # CBM / llama.cpp: no per-request record (FTDD §2.3)
                await self._report_unrecorded_path(entry_epoch, engine=engine, request_id=request_id)
                return
            from miserver.services.steering_report import SteeringSnapshot

            await self._describe_steering(snapshot if snapshot is not None else SteeringSnapshot.capture(),
                                          request_id=request_id)
        except Exception as exc:  # noqa: BLE001 - results then read `unknown`, never a failed request
            _svc.logger.warning("steering_report_for_results_failed", request_id=request_id,
                                error=type(exc).__name__)

    @staticmethod
    def _publish_scoring_steering_report() -> None:
        """Scoring is ALWAYS unsteered (X-09): every attached SAE is suppressed for its forward,
        and the schema refuses every steering field. The report is the constant `none`."""
        from miserver.services import barrier_steer_results
        from miserver.services.steering_report import NONE_REPORT

        _svc._STEERING_REPORT.set(NONE_REPORT)
        barrier_steer_results.publish_body(None)

    def _steering_stream_chunk(
        self, report: Any, completion_id: str, created: int, model_name: str
    ) -> str:
        """The terminal `millm_steering` chunk (FR-28.3.9): `choices: []`, the exact header
        value, after the probe and activations chunks and before `[DONE]`. Always emitted.

        It also carries `millm_model` (032 FR-32.6.8): the `X-miLLM-Model` value a non-streaming
        response sends as a header. A stream commits its headers before the slot is taken, so a
        header could not be truthful; this chunk is written inside the slot."""
        import json as _json

        served = _svc.current_served_model() or _svc.ServedModel(name=model_name)
        payload = {
            "id": completion_id, "object": "chat.completion.chunk", "created": created,
            "model": model_name, "choices": [], "millm_steering": report.header,
            "millm_model": _svc.served_model_header_value(served),
        }
        # 056 FR-056.36 (task 7.2): the `miserver_barrier` object when a steering barrier ran; absent otherwise, so
        # an unarmed stream is byte-identical.
        from miserver.services import barrier_steer_results

        barrier = barrier_steer_results.current_body()
        if barrier is not None:
            payload["miserver_barrier"] = barrier
        return "data: " + _json.dumps(payload) + "\n\n"

    def _restore_request_profile(self, saved: Optional[dict]) -> None:
        """
        Restore SAE steering to the state it was in before this request's
        profile override.  Always called in a finally block.

        If saved is None (_apply_request_steering found nothing to override)
        this is a no-op.
        """
        if saved is None:
            return
        try:
            from miserver.services.sae_service import AttachedSAEState

            state = AttachedSAEState()

            # Feature 16: an authoritative writer (an operator activating,
            # deactivating or re-dialling; an attach or detach) may have landed
            # between our save and now. Restoring the pre-request snapshot would
            # silently undo them — and set_intensity would already have told
            # them it succeeded. The later authoritative writer wins.
            #
            # The guard sits ABOVE both branches so a saved shape added later
            # inherits it by default rather than by someone remembering. A
            # snapshot with no "epoch" key (older state) proceeds as before.
            #
            # R3 finding 1: the apply-failure rollback used to rely on that
            # same absence, which conflated "deliberate exemption" with "old
            # state" — and the exemption was WRONG. `set_circuit_steering` can
            # raise arbitrarily late, so an operator write landing during a
            # failing apply was silently reverted by a rollback that always
            # proceeded. R2 deleted the revert ledger arguing "once the guard
            # works, an in-flight restore CANNOT revert an operator"; this path
            # was the counterexample. The rollback now carries its epoch like
            # every other caller and is exempt from nothing.
            saved_epoch = saved.get("epoch")
            current_epoch = state.steering_epoch
            if saved_epoch is not None and saved_epoch != current_epoch:
                _svc.logger.info(
                    "request_restore_skipped_superseded",
                    saved_epoch=saved_epoch,
                    current_epoch=current_epoch,
                    path=saved.get("kind") or ("circuit" if saved.get("circuit") else "profile"),
                    # FR-16.3: without this a skip cannot be correlated to the
                    # request that caused it in a concurrent log stream.
                    request_id=saved.get("request_id"),
                    # R1: name the layers left holding this request's transient
                    # values, since skipping means they are NOT restored.
                    layers_left_dialled=[
                        lay.get("layer") for lay in (saved.get("layers") or [])
                    ] or None,
                )
                return

            # Feature 14: a circuit dial saved EVERY participating layer.
            # Restoring only the first would leave the other layers dialled
            # for every subsequent request — a per-request override leaking
            # into global state. Feature 28: inline and unsteered applies save the
            # same per-layer shape, so the branch is on `layers`, not on `circuit` —
            # keyed on `circuit` it sent them to the single-SAE branch below, which
            # restores only the FIRST entry and leaves every other one disabled.
            if saved.get("layers") is not None:
                for entry_state in saved.get("layers", []):
                    # Each layer restores INDEPENDENTLY: without this, one
                    # failing layer aborted the loop and left the remaining
                    # layers permanently dialled — a per-request override
                    # leaking into global state, the exact thing restore exists
                    # to prevent.
                    try:
                        entry = state.get(entry_state["sae_id"], entry_state["layer"])
                        if entry is None or entry.sae is None:
                            # Detached mid-request; nothing to restore there.
                            continue
                        entry.sae.clear_steering()
                        if entry_state["values"]:
                            entry.sae.set_steering_batch(entry_state["values"])
                        entry.sae.enable_steering(entry_state["enabled"])
                    except Exception as layer_error:
                        _svc.logger.warning(
                            "request_circuit_layer_restore_failed",
                            layer=entry_state.get("layer"),
                            error=str(layer_error),
                        )
                _svc.logger.debug(
                    "request_circuit_steering_restored",
                    layers=[s["layer"] for s in saved.get("layers", [])],
                )
                return

            if "sae_id" in saved:
                # 028 FU-1: the entry the apply steered. Detached mid-request: nothing to restore.
                entry = state.get(saved["sae_id"], saved["layer"])
                sae = entry.sae if entry is not None else None
            else:
                sae = state.attached_sae
            if sae is None:
                return

            sae.clear_steering()
            if saved["values"]:
                sae.set_steering_batch(saved["values"])
            sae.enable_steering(saved["enabled"])

            _svc.logger.debug("request_profile_steering_restored")
        except Exception as e:
            _svc.logger.warning("request_profile_restore_failed", error=str(e))


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "SteeringMixin",
]
