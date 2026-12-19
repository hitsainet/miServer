"""InferenceService: the attached SAE, request activation capture, sensing, circuit sensing and monitoring notification (moved from inference_service.py and inference/probes.py, A29)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
from typing import (
    Any,
    Optional,
)
from miserver.services.prompt_encoding import (
    encode_prompt,
    encode_rendered_chat,
)


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


class SensingMixin:
    """InferenceService: the attached SAE, request activation capture, sensing, circuit sensing and monitoring notification (moved from inference_service.py and inference/probes.py, A29)."""

    def _is_sae_attached(self) -> bool:
        """Check if an SAE is currently attached (steering active)."""
        try:
            from miserver.services.sae_service import AttachedSAEState
            return AttachedSAEState().is_attached
        except Exception:
            return False

    @staticmethod
    def _armed_sensing_sae() -> Any:
        """The attached SAE sensing is armed on (any entry, not the first), or None.

        ⚠ NOT `attached_sae`. That is the FIRST entry, and 028 FU-1 arms a cluster on its own SAE;
        every serving read of sensing used the first, so a cluster on a second SAE was armed and
        never sensed while status said armed (044 debt, 2026-11-25)."""
        import miserver.api.dependencies as deps
        from miserver.services.sae_service import AttachedSAEState
        from miserver.services.sensing_service import armed_sensing_sae

        service = deps._sensing_service
        profile_id = service.armed_profile_id if service is not None else None
        return armed_sensing_sae(AttachedSAEState().entries(), profile_id)

    def _get_attached_sae(self) -> Any:
        """Return the currently attached LoadedSAE, or None."""
        try:
            from miserver.services.sae_service import AttachedSAEState
            return AttachedSAEState().attached_sae
        except Exception:
            return None

    def count_prompt_tokens(self, request: Any, *, chat: bool) -> int:
        """The request's prompt length, tokenized as the path that will serve it does — for the
        pre-generation activation cap (FR-27.2f). A chat is a template render, encoded under the
        one rule every chat path uses (`prompt_encoding.encode_rendered_chat`: never a duplicate
        BOS), generating or scoring; text honours the request's `add_special_tokens`."""
        if chat:
            text, _plan = self._chat_prompt(request)
            return len(encode_rendered_chat(self._tokenizer, text)["input_ids"])
        prompt = request.prompt
        text = prompt[0] if isinstance(prompt, list) else prompt
        special = bool(getattr(request, "add_special_tokens", True))
        return len(encode_prompt(
            self._tokenizer, text, rendered_chat=False, add_special_tokens=special
        )["input_ids"])

    def _activations_begin(self, request: Any, n_prompt: int, read_point: Optional[str] = None):
        """Open this request's activation capture, if it asked for one. Never raises.

        Validation that should REFUSE a request (no matching SAE, shape, caps) runs in the route,
        before the slot (`request_activations.validate_request`); this seam only observes. The
        owner token goes into this task's context, which `asyncio.to_thread` copies into the
        worker that runs the forward — the SAE hook feeds the capture only from that context.
        """
        spec = getattr(request, "return_sae_activations", None)
        if spec is None:
            return None
        try:
            from miserver.core.config import settings as _settings
            from miserver.services.request_activations import (
                CAPTURE_OWNER,
                RequestActivationCapture,
                select_sae,
            )
            from miserver.services.sae_service import AttachedSAEState

            entry = select_sae(spec, AttachedSAEState().entries())
            capture = RequestActivationCapture(
                spec=spec, n_prompt=int(n_prompt), sae=entry.sae, sae_id=entry.sae_id,
                layer=entry.layer, read_point=read_point or spec.read_point,
                encode_chunk=int(_settings.SAE_ACTIVATIONS_ENCODE_CHUNK),
            )
            entry.sae.begin_request_capture(capture)
            CAPTURE_OWNER.set(capture.owner)
            return capture
        except Exception as exc:  # noqa: BLE001 - an observer never fails a request
            _svc.logger.warning("sae_activations_begin_failed", error=str(exc))
            return None

    def _activations_close(self, capture) -> None:
        """Close `capture` if it is still open on its SAE. Idempotent; never raises."""
        if capture is None:
            return
        try:
            from miserver.services.request_activations import CAPTURE_OWNER

            if capture.sae.request_capture is capture:
                capture.sae.end_request_capture()
            if CAPTURE_OWNER.get() == capture.owner:
                CAPTURE_OWNER.set(None)
        except Exception as exc:  # noqa: BLE001
            _svc.logger.warning("sae_activations_close_failed", error=str(exc))

    def _activations_finish(self, capture, full_ids) -> Optional[Any]:
        """Close the capture and build the response's `millm` object. Never raises."""
        if capture is None:
            return None
        self._activations_close(capture)
        try:
            from miserver.api.schemas.miserver_extension import MillmExtension

            block = capture.build(full_ids)
            _svc.logger.debug(
                "sae_activations", sae=capture.sae_id, positions=len(block["positions"]),
                entries=sum(len(p["features"]) for p in block["positions"]),
            )
            return MillmExtension(sae_activations=block)
        except Exception as exc:  # noqa: BLE001
            _svc.logger.warning("sae_activations_finish_failed", error=str(exc))
            return None

    def _close_request_captures(self, reason: str) -> int:
        """Close any open per-request activation capture on every attached SAE. Never raises.

        Returns how many were open. Used by the hung-generation guard: a thread that outlives its
        request must not feed the next request's capture (FTID §12).
        """
        closed = 0
        try:
            from miserver.services.sae_service import AttachedSAEState

            for entry in AttachedSAEState().entries():
                end = getattr(entry.sae, "end_request_capture", None)
                if callable(end) and end() is not None:
                    closed += 1
        except Exception as exc:  # noqa: BLE001 - a guard must not raise
            _svc.logger.warning("request_capture_close_failed", error=str(exc))
        if closed:
            _svc.logger.warning("request_captures_closed", reason=reason, count=closed)
        return closed

    def _is_monitoring_enabled(self) -> bool:
        """Check if SAE feature monitoring is currently enabled."""
        try:
            from miserver.services.sae_service import AttachedSAEState
            sae_state = AttachedSAEState()
            sae = sae_state.attached_sae
            return sae is not None and sae.is_monitoring_enabled
        except Exception:
            return False

    def _sensing_begin(self, request_id: str):
        """Open a sensing request boundary (serial paths only). Returns
        (sae, profile_id) for the armed SAE, or None when the request will
        not be sensed.

        The profile_id is SNAPSHOTTED here (011 R1): a re-arm to a different
        cluster while this request generates must not let the flush persist
        these hits under the new profile.

        Speculative decoding is excluded: verification passes advance the
        offset by the whole candidate block and rejected tokens re-run, so
        absolute positions diverge from real token indices — such requests
        go unsensed rather than mis-attributed (documented v1 limitation).
        """
        try:
            sae = self._armed_sensing_sae()
            if sae is None:
                return None
            if self._speculative_model_id:
                _svc.logger.info(
                    "sensing_skipped",
                    reason="speculative_decoding_active",
                    request_id=request_id,
                )
                return None
            sae.begin_sensing_request(request_id)
            # Snapshot profile AND config at begin (011 R1 + enh R1): a
            # mid-request re-arm must not lend the flush the NEW cluster's
            # context window size or member count.
            config = sae._sensing
            profile_id = config.profile_id if config else None
            return _svc.SensingRequestContext(sae=sae, profile_id=profile_id,
                                         config=config)
        except Exception:
            _svc.logger.warning("sensing_begin_failed", exc_info=False)
        return None

    def _circuit_sensing_layer_saes(self) -> dict:
        """layer -> LoadedSAE for the layers a circuit could be armed on.

        Resolved ONCE per call. ``by_layer`` returns None when a layer is
        ambiguous (zero or more than one SAE attached) so a caller can never
        silently pick the wrong basis; re-resolving per edge inside a loop is
        the TOCTOU wrong-basis risk set_circuit_steering warns about.
        """
        from miserver.services.sae_service import AttachedSAEState

        state = AttachedSAEState()
        out: dict = {}
        for entry in state.entries():
            resolved = state.by_layer(entry.layer)
            if resolved is not None:
                out[entry.layer] = resolved.sae
        return out

    def _circuit_sensing_begin(self, request_id: str):
        """Open an edge-sensing boundary across the circuit's SAEs.

        Returns the layer->SAE map used, or None when not sensing. Excludes
        speculative decoding for the same reason Feature 11 does: verification
        passes advance the offset by a whole candidate block and rejected
        tokens re-run, so the absolute positions the ring matches on diverge.
        """
        try:
            import miserver.api.dependencies as deps

            service = deps._circuit_sensing_service
            if service is None or not service.is_armed:
                return None
            # R1-06: every skip must reach the operator. These paths returned
            # None silently (one of them merely logged), so a deployment with
            # `speculative_model` set senses NOTHING, FOREVER, while status
            # reports `armed: true, paused_reason: null, events_recorded: 0` —
            # indistinguishable from quiet traffic. That is the "armed but
            # silently dark" mode F15 R1-01 existed to kill, surviving on the
            # skip path because the skip lives here and the status lives there.
            if self._speculative_model_id:
                _svc.logger.info(
                    "circuit_sensing_skipped",
                    reason="speculative_decoding_active",
                    request_id=request_id,
                )
                service.note_paused("speculative_decoding")
                return None
            layer_saes = self._circuit_sensing_layer_saes()
            if not layer_saes:
                _svc.logger.info(
                    "circuit_sensing_skipped",
                    reason="no_layer_saes",
                    request_id=request_id,
                )
                service.note_paused("no_attached_saes")
                return None
            if not service.begin_request(request_id, layer_saes):
                # begin_request records its own, more specific reason
                # (concurrent_request / layer_unavailable) — do not overwrite it.
                return None
            # Observing normally: clear any stale reason from a PREVIOUS
            # request, or the operator keeps seeing why sensing was paused
            # after it has resumed.
            #
            # R2-02: this cleared unconditionally, which wiped the reason
            # `begin_request` had just set for THIS request. `begin_request`
            # returns True when SOME layers began, so a partially dark circuit
            # succeeded here and its `layer_unavailable` reason was erased —
            # R1-06's fix (say why sensing is degraded) deleted by R1-02's
            # (say which layers are dark). Verified: reason went to None while
            # layer 13 was dark.
            service.clear_stale_pause()
            return layer_saes
        except Exception:
            _svc.logger.warning("circuit_sensing_begin_failed", exc_info=False)
        return None

    async def _notify_circuit_sensing(self, layer_saes, full_ids) -> None:
        """Drain and persist the request's observed edges, then CLOSE the
        boundary. Never raises.

        F17 task 4.2: closing lives here because this is the one place every
        generation path already reaches in a `finally`. Before this, the only
        `close_request()` in the codebase was inside the hung-thread handler —
        so the two normal completion paths drained their edges and left the
        context (and its rings) alive past the end of the request. Verified by
        grep: three `_circuit_sensing_begin` call sites, one `close_request`.

        The close is in a `finally` because this method has two early returns
        (no service, nothing sensed) and the quiet path — a request that
        observed nothing — is the common one. Closing only when edges were
        found would leak the context on exactly the requests that look fine.
        """
        if not layer_saes:
            return
        service = None
        try:
            import miserver.api.dependencies as deps

            service = deps._circuit_sensing_service
            if service is None:
                return
            request_id, edges, truncated = service.collect_edges(layer_saes)
            if not request_id or not edges:
                return
            await service.record(
                request_id,
                edges,
                truncated,
                full_ids,
                self._tokenizer if self.is_model_loaded() else None,
            )
        except Exception:
            _svc.logger.exception("circuit_sensing_flush_failed")
        finally:
            if service is not None:
                try:
                    service.close_request()
                except Exception:
                    _svc.logger.exception("circuit_sensing_close_failed")

    def _sensing_mark_history(self, sensing_ctx, prompt_ids) -> None:
        """Set the history-dedup boundary for this request (goal item 2):
        positions inside the longest common prefix with the previous sensed
        request were already reported when they first occurred. Called right
        after tokenization; never raises."""
        if sensing_ctx is None or prompt_ids is None:
            return
        try:
            import miserver.api.dependencies as deps

            service = deps._sensing_service
            if service is None:
                return
            ids = prompt_ids[0] if prompt_ids.dim() == 2 else prompt_ids
            boundary = service.history_boundary([int(i) for i in ids.tolist()])
            if boundary > 0:
                sensing_ctx.sae.set_sensing_report_from(boundary)
        except Exception:
            _svc.logger.warning("sensing_history_boundary_failed", exc_info=False)

    async def _notify_sensing(self, sensing_ctx, full_ids) -> None:
        """Collect + record this request's sensing hits (post-generation,
        off the hot path). Sibling of _notify_monitoring; never raises.

        sensing_ctx is the (sae, profile_id) pair from _sensing_begin — the
        profile id was snapshotted at begin time so a mid-request re-arm
        cannot mis-attribute the flush (011 R1)."""
        if sensing_ctx is None:
            return
        sensing_sae = sensing_ctx.sae
        profile_id = sensing_ctx.profile_id
        config_snapshot = sensing_ctx.config
        try:
            import miserver.api.dependencies as deps

            request_id, hits, truncated = sensing_sae.collect_sensing_hits()
            service = deps._sensing_service
            if service is None:
                return
            service.note_request_overhead(sensing_sae._sensing_overhead_ms)
            if not request_id:
                # Empty id = the boundary was destroyed mid-request (a
                # same-profile re-arm reset the buffer). The dropped hits
                # were never reported — writing this sequence into history
                # would suppress them FOREVER (enh R2 #2).
                return
            # History advances on EVERY sensed request — the next request's
            # dedup boundary needs this sequence even when nothing fired.
            # Capped requests stop history at the last REPORTED position
            # (capped-away moments were never reported and must re-read
            # next turn); the profile guard skips post-disarm races.
            reported_through = None
            if truncated:
                reported_through = (hits[-1].pos_end + 1) if hits else 0
            service.note_request_ids(full_ids, profile_id=profile_id,
                                     reported_through=reported_through)
            if not hits:
                return
            ambient = self._ambient_counts(sensing_sae, hits)
            await service.record(
                request_id,
                hits,
                truncated,
                full_ids,
                self._tokenizer if self.is_model_loaded() else None,
                ambient_counts=ambient,
                profile_id=profile_id,
                config_snapshot=config_snapshot,
            )
        except Exception:
            _svc.logger.exception("sensing_flush_failed")

    @staticmethod
    def _ambient_counts(sae, hits) -> Optional[dict[int, int]]:
        """Best-effort alone-vs-within signal (FTID pitfall 4): full-SAE
        fired count, ONLY when un-compacted monitoring co-ran and only for
        spans that include the last captured position (monitoring keeps the
        last pass only). Anything else stays None — never estimated."""
        try:
            if (not sae.is_monitoring_enabled
                    or sae._monitored_features is not None):
                return None
            acts = sae.get_feature_activations_for_item(0)
            if acts is None:
                return None
            last_abs = sae._sensing_token_offset - 1
            counts: dict[int, int] = {}
            for i, hit in enumerate(hits):
                if hit.pos_end == last_abs:
                    counts[i] = int((acts[-1] > 0).sum().item())
            return counts or None
        except Exception:
            return None

    def _notify_monitoring(self, request_id: Optional[str] = None) -> None:
        """
        Forward captured activations to the monitoring service.

        Reads per-batch-item activations from the attached SAE and routes them
        to the MonitoringService.

        Serial path (batch_size == 1): the single item's activations are tagged
        with the request_id for accurate per-request attribution.

        CBM path (batch_size > 1): each batch item is emitted as a separate
        event tagged "<request_id>:batch_<idx>" since the mapping from batch
        position to request ID is not available from inside the hook.
        Set CBM_FORCE_SERIAL_MONITORING=true to avoid this and get accurate
        per-request data at the cost of disabling batching for monitored requests.
        """
        try:
            from miserver.services.sae_service import AttachedSAEState
            import miserver.api.dependencies as deps

            sae_state = AttachedSAEState()
            sae = sae_state.attached_sae
            if sae is None or not sae.is_monitoring_enabled:
                return

            batch_size = sae.get_last_batch_size()
            if batch_size == 0:
                _svc.logger.warning(
                    "monitoring_no_activations",
                    sae_id=sae_state.attached_sae_id,
                    monitoring_enabled=sae.is_monitoring_enabled,
                )
                return

            monitoring_service = deps._monitoring_service
            if monitoring_service is None:
                # MonitoringService is a singleton initialized by get_monitoring_service()
                # when the monitoring API is first used.  If it hasn't been initialized
                # yet, the SAE activations were captured but there is no recipient to
                # forward them to — just skip rather than trying to construct a
                # MonitoringService here (which would create a DB session inside a
                # synchronous post-generation path and use a broken SAEService with
                # no cache_dir).  Activations will be forwarded once monitoring is
                # configured via the /api/monitoring endpoint.
                return

            if batch_size == 1:
                # Serial path: single request — accurate attribution
                activations = sae.get_feature_activations_for_item(0)
                if activations is not None:
                    monitoring_service.on_activation(activations, request_id=request_id)
            else:
                # CBM batch: emit each item with a position-tagged request_id.
                # Batch position ≠ request_id; set CBM_FORCE_SERIAL_MONITORING=true
                # for accurate per-request attribution.
                _svc.logger.debug(
                    "monitoring_cbm_batch_attribution_approximate",
                    batch_size=batch_size,
                    request_id=request_id,
                )
                for item_idx in range(batch_size):
                    activations = sae.get_feature_activations_for_item(item_idx)
                    if activations is not None:
                        item_request_id = (
                            f"{request_id}:batch_{item_idx}"
                            if request_id
                            else f"batch_{item_idx}"
                        )
                        monitoring_service.on_activation(
                            activations, request_id=item_request_id
                        )
        except Exception as e:
            # Never let monitoring errors affect inference
            _svc.logger.warning("monitoring_notification_failed", error=str(e))


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "SensingMixin",
]
