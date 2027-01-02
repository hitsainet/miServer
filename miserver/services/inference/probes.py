"""InferenceService: probe and rule hooks of a request (moved from inference_service.py, A29; sensing, circuit sensing and monitoring moved on to inference/sensing.py)."""

from __future__ import annotations

import importlib

import asyncio
import dataclasses
import time
from typing import (
    Any,
    Optional,
)
from miserver.services.tool_calls import (
    prefill_token_count,
    template_messages,
)
from miserver.services.batch.state import BATCH_ROW  # noqa: E402  (light: enums + a ContextVar)
from miserver import telemetry as _telemetry  # noqa: E402  (038 S2: spans; off means a direct call)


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


class ProbeSensingMixin:
    """InferenceService: probe and rule hooks of a request (moved from inference_service.py, A29; sensing, circuit sensing and monitoring moved on to inference/sensing.py)."""

    def _probe_begin(self, request_id: str, *, execution=None):
        """Open the probe request boundary. Returns the context, or None when nothing is armed.

        `execution` (038 FR-38.6): how THIS path serves the request, stated by the call site —
        every production site passes it (`test_probe_paths_discovered.py` reads it back per path).
        """
        # 038 FR-38.15 (12.5a F2): the inference span states the engine and mode on EVERY path,
        # armed or not — before the `has_armed` return. Never raises.
        _telemetry.note_execution(execution)
        # 048 FR-048.14: the results-only path (nothing armed, no context) names the request by this id.
        _svc._PROBE_REQUEST_ID.set(request_id)
        try:
            from miserver.services.probe_runtime import ProbeRuntimeState

            state = ProbeRuntimeState()
            # 047: a context opens for ANY armed reader — a probe or a J-Lens watchlist.
            if not state.has_readers():
                return None
            context = state.begin_request(request_id)
            if context is not None and execution is not None:
                context.execution = execution
            return self._attach_probe_meta(context)
        except Exception as exc:
            _svc.logger.warning("probe_begin_failed", error=str(exc))
            return None

    @staticmethod
    def _attach_probe_meta(context):
        """Carry the route's session (Feature 36) onto the probe context. Never raises.

        The route resolved it before generation (`_PROBE_META`); the record path reads it off the
        context, so a path that opens a context records the turn and a path that does not, cannot.
        """
        if context is None:
            return None
        try:
            # ⚠ THE ONE TRACE CAPTURE LINE (038 FR-38.14). Every probe context, attached or
            # detached, passes through here, so one line covers them all.
            from miserver.telemetry import capture_trace

            context.trace = capture_trace()
        except Exception as exc:  # an observer never breaks generation
            _svc.logger.warning("probe_trace_capture_failed", error=type(exc).__name__)
            context.trace = None
        try:
            from miserver.api.probe_request_meta import get_probe_meta

            meta = get_probe_meta()
            context.session = meta.session if meta is not None else None
            # ⚠ A JUDGE'S OWN CALL IS NOT USER TRAFFIC (D14, FR-36.13): every armed probe records
            # `not_scored: judge_traffic` — never silently nothing, so the verdict header still
            # lists each probe — and there is no session, no turn and no text. Marked HERE, before
            # a detached path marks its own reason, so the judge reason is the one that wins.
            if meta is not None and meta.origin == "judge":
                context.session = None
                context.mark_not_scored("judge_traffic")
        except Exception as exc:  # an observer never breaks generation
            _svc.logger.warning("probe_meta_attach_failed", error=str(exc))
            context.session = None
        return context

    def _probe_begin_detached(self, request_id: str, reason: str, *, execution=None):
        """A probe context for a path that never scores, marked with `reason`. Never raises.

        ⚠ DETACHED: built over the armed probes and NEVER registered with `ProbeRuntimeState`
        (FR-27.8h). The runtime holds one request context, and `begin_request` refuses a second
        ("already open"), which `_probe_begin` turns into `None` — so with `PROBE_FORCE_SERIAL`
        off, the second of two concurrent continuous-batching requests recorded nothing at all,
        and `_probe_record`'s `end_request()` could close the OTHER request's context. A path that
        cannot score has no use for the shared slot: the hook has nothing to observe for it, and
        the event only has to say why.

        Returns None when nothing is armed, so an unarmed server is unchanged.

        047 FR-047.13: an armed J-Lens watchlist is a reader too. The detached context carries a
        DETACHED watch context over the armed watchlists, so each one answers this request with the
        path's reason (skipped), never with silence.
        """
        _telemetry.note_execution(execution)  # 038 FR-38.15 (12.5a F2), armed or not
        _svc._PROBE_REQUEST_ID.set(request_id)  # 048 FR-048.14: the results-only path's request id
        try:
            from miserver.services.jlens_watch_runtime import JLensWatchState
            from miserver.services.probe_runtime import ProbeRequestContext, ProbeRuntimeState

            state = ProbeRuntimeState()
            if not state.has_readers():
                return None
            context = ProbeRequestContext(request_id, state.armed())
            context.watch = JLensWatchState().open_context(request_id, context)
            if execution is not None:
                context.execution = execution
            self._attach_probe_meta(context)
            context.mark_not_scored(reason)
            return context
        except Exception as exc:
            _svc.logger.warning("probe_begin_detached_failed", error=str(exc))
            return None

    def _probe_note_prompt_length(self, context, n_prompt_tokens: int) -> None:
        """Tell the open probe context where the prompt ends. Safe when nothing is armed.

        ⚠ EXPLICIT RATHER THAN INFERRED. The context could take the first forward pass's length
        as the prompt length, which is right for an ordinary generation and silently wrong under
        chunked prefill or speculative decoding. The failure mode is a `prompt`-scoped probe
        scoring the model's own output as though it were the user's words — the precise confusion
        the role mask exists to prevent — so the boundary is stated by whoever tokenized the
        prompt, and a context never told reports `prompt_boundary_unknown` instead of guessing.
        """
        if context is None:
            return
        try:
            context.set_prompt_length(int(n_prompt_tokens))
        except Exception as exc:  # a probe must never break generation
            _svc.logger.warning("probe_prompt_length_failed", error=str(exc))

    def _probe_note_template_prefix(self, context, served_ids) -> None:
        """Tell the open probe context P, the served ids' template-prefix length (G38).

        Only when an armed probe skips the prefix: a prefix that is already cached costs a
        common-prefix walk, but a request that does not begin with it (its own system prompt)
        re-renders it once. A failure leaves P unstated, so a skipping probe's `all`/`prompt`/`last_user`
        windows report `template_prefix_unknown` — never a guessed P. Safe when nothing is armed.
        """
        if context is None:
            return
        if not any(getattr(p, "skip_template_prefix", False) for p in getattr(context, "probes", ())):
            return
        try:
            from miserver.services.probe_turns import template_prefix_length

            ids = served_ids[0] if hasattr(served_ids, "dim") and served_ids.dim() == 2 else served_ids
            ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            context.set_template_prefix(template_prefix_length(self._tokenizer, ids))
        except Exception as exc:  # a probe must never break generation
            _svc.logger.warning("probe_template_prefix_failed", error=str(exc))
            context.set_template_prefix(None)

    def _probe_note_special_positions(self, context, served_ids) -> None:
        """Tell the open probe context which served prompt positions are special tokens (BOS and every other id in
        the tokenizer's `all_special_ids`), so an armed J-Lens watchlist leaves them out of its windows as
        miWorkbench calibrated them (2026-12-18). Only when a watchlist is armed. Safe when nothing is armed.
        """
        if context is None or not getattr(getattr(context, "watch", None), "armed", None):
            return
        try:
            ids = served_ids[0] if hasattr(served_ids, "dim") and served_ids.dim() == 2 else served_ids
            ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            special = set(getattr(self._tokenizer, "all_special_ids", None) or ())
            context.set_special_positions(_svc.torch.tensor([int(t) in special for t in ids], dtype=_svc.torch.bool))
        except Exception as exc:  # a watchlist must never break generation
            _svc.logger.warning("watch_special_positions_failed", error=str(exc))
            context.set_special_positions(None)

    def _probe_note_last_user_span(
        self, context, messages, served_ids, template_kwargs, *, tool_plan=None
    ) -> None:
        """Tell the open probe context where the newest user message sits (`last_user`).

        Computed by rendering the same prefixes miWorkbench calibrated the window over
        (`probe_turns.last_user_token_span`); every failure is a stated reason on that window's
        verdict, never a guessed span. Safe when nothing is armed.
        """
        if context is None:
            return
        # Only when an armed probe or watchlist reads it: three template renders and tokenizations
        # per request are not free on a long conversation (review round 1, M3).
        _watch = getattr(context, "watch", None)
        if not any("last_user" in (p.windows or ()) for p in getattr(context, "probes", ())) and not any(
            "last_user" in (w.windows or ()) for w in getattr(_watch, "armed", ())
        ):
            return
        try:
            from miserver.services.probe_turns import last_user_token_span

            ids = served_ids[0] if hasattr(served_ids, "dim") and served_ids.dim() == 2 else served_ids
            ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            # Function calling: the span is placed in the RENDER the request was served with —
            # its tools and its tool-call history included — and a forced call's opening
            # (`prefill`), which follows the render, is not part of it.
            kwargs = dict(template_kwargs or {})
            if tool_plan is not None:
                kwargs["tools"] = tool_plan.template_tools
                n_prefill = prefill_token_count(self._tokenizer, tool_plan)
                if n_prefill:
                    ids = ids[:-n_prefill]
            span, reason = last_user_token_span(
                self._tokenizer,
                template_messages(messages),
                ids,
                kwargs,
                # A live chat is ALWAYS rendered with the generation prompt
                # (`_format_chat_messages`), whatever its last role.
                generation_prompt=True,
            )
            context.set_last_user_span(span, reason)
        except Exception as exc:  # a probe must never break generation
            _svc.logger.warning("probe_last_user_span_failed", error=str(exc))
            context.set_last_user_span(None, "last_user_span_unresolved")

    def _probe_mark_not_scored(self, reason: str) -> None:
        """Record why the request in flight cannot be scored. Safe when nothing is armed."""
        try:
            from miserver.services.probe_runtime import ProbeRuntimeState

            context = ProbeRuntimeState().current_request()
            if context is not None:
                context.mark_not_scored(reason)
        except Exception as exc:
            _svc.logger.warning("probe_mark_not_scored_failed", error=str(exc))

    def _probe_mark_speculative(self) -> None:
        """The open probe context decodes speculatively: say so, and score nothing. Never raises."""
        try:
            from miserver.services.probe_runtime import ProbeRuntimeState

            context = ProbeRuntimeState().current_request()
            if context is None:
                return
            context.execution = dataclasses.replace(context.execution, mode="speculative")
            context.mark_not_scored("speculative_decoding")
        except Exception as exc:  # an observer never breaks generation
            _svc.logger.warning("probe_mark_speculative_failed", error=type(exc).__name__)

    @staticmethod
    def _probe_mark_interrupted(context, verdicts, reason: str) -> None:
        """A stream that ends before `_probe_finish` ran is INTERRUPTED (038 FR-38.9, D38.33).

        Called in each streaming `finally`, before the record. Its results are then `partial`
        (scored over what was observed) or `unavailable`, never `final`; the client's bytes are
        unchanged, because an interrupted result is never sent to it (D38.11).
        """
        if context is not None and verdicts is None and getattr(context, "interrupted", None) is None:
            context.interrupted = reason

    async def _rules_finish(self, context, request=None, *, reply_text=None) -> None:
        """039 S2 (FR-39.23): the attached rule signals, awaited IMMEDIATELY BEFORE every
        `_probe_finish` (ten sites; `test_rules_on_every_path.py` holds each one).

        Leaves `context.rule_items` for the builder; never raises and never touches a probe
        verdict. A not-scored context (judge traffic, continuous batching, llama.cpp, a batched
        request) reports each attached signal with its reason and runs nothing; operator code is
        never run inline (D41). See `miserver/rules/serving.py`.
        """
        if context is None:
            return
        try:
            from miserver.rules import serving

            await serving.rules_finish(
                context,
                messages=getattr(request, "messages", None),
                prompt=getattr(request, "prompt", None),
                reply_text=reply_text,
            )
        except Exception as exc:  # an observer never fails the request
            _svc.logger.warning("rules_finish_failed", error=type(exc).__name__)

    def _probe_finish(self, context, served_ids=None):
        """Compute the verdicts and publish them for this request's response.

        `served_ids` are the request's served ids at finish, prompt AND generated (2026-12-18): the special-token
        positions are re-noted over them, so a watchlist's windows also leave out a special token the model
        generated mid-response (e.g. `<think>`). None keeps the prompt-only positions noted at tokenization.

        Called explicitly before the response is written — NOT from a `finally`, because by the
        time a `finally` runs on the streaming path the terminal chunk has already been yielded
        and there is nothing left to attach a verdict to.
        """
        if context is None:
            return []
        if served_ids is not None:
            self._probe_note_special_positions(context, served_ids)
        # ⚠ 038 FR-38.15: ONE `millm.probe.evaluate` child of the inference span around the
        # finish; its span id is every result's `span_id` (the results are built inside it).
        with _telemetry.child_span("millm.probe.evaluate") as span:
            if span is not None and getattr(context, "trace", None) is not None:
                context.trace = _telemetry.TraceRef(span.trace_id, span.span_id,
                                                    sampled=span.sampled)
            try:
                started = time.perf_counter()
                verdicts = context.finish()
                _svc.set_probe_verdicts(verdicts)
            except Exception as exc:
                _svc.logger.warning("probe_finish_failed", error=str(exc))
                return []
            results = self._probe_publish_results(
                context, verdicts, evaluation_ms=(time.perf_counter() - started) * 1000.0
            )
            if span is not None:
                outcomes = [getattr(r, "outcome", None) for r in results or ()]
                span.end_attrs = {
                    f"millm.probe.results.{name}": outcomes.count(name)
                    for name in ("completed", "skipped", "failed", "interrupted")
                }
            # 047 FR-047.23 (IC-047-11): the request's watch hits on the INFERENCE span, only when a
            # watchlist was armed for it (an unarmed span is unchanged).
            if getattr(context, "watch", None) is not None:
                _telemetry.note_watch_hits(sum(
                    1 for r in results or ()
                    if getattr(r, "kind", None) == "jlens" and getattr(r, "role", None) == "watch"
                    and (getattr(r, "n_fired", 0) or 0) >= 1))
        return verdicts

    @staticmethod
    def _probe_publish_results(context, verdicts, *, evaluation_ms=None):
        """Build the FINALIZED `mi.probe.result/v1` objects once and publish them (038 FR-38.3).

        The header, the terminal chunk, the body field and the Batch line all read these; the
        record path reads `context.results`, so the stored row is the same object. ⚠ Never raises
        in production; under `MISERVER_STRICT_RESULTS=1` (the old name was retired at P7) a builder defect is
        raised, not hidden.
        """
        from miserver.services.probe_result import (
            build_probe_results,
            set_probe_results,
            strict_results,
        )
        from miserver.services.probe_result_order import order_results

        from miserver.services import behaviour_verdict

        try:
            results = build_probe_results(verdicts, context, evaluation_ms=evaluation_ms)
        except Exception as exc:
            if strict_results():
                raise
            _svc.logger.warning("probe_result_build_failed", error=type(exc).__name__)
            context.results = None
            return None
        # ⚠ ENH-006 G19 (G19-1 revises D9): ONE `kind: "behaviour"` verdict per (behaviour, window)
        # for each attached definition, BESIDE the member results (none attached → nothing added, so
        # the response is byte-identical). Every generation path publishes here, so this one line
        # reaches the header, the terminal chunk, the body field, the Batch line and the stored row.
        results = results + behaviour_verdict.build_results(verdicts, context)
        # ⚠ 047 FR-047.22: ONE `kind: "jlens"` result per armed watchlist and window, built from the
        # request's watch context (its one host crossing per watchlist). Nothing armed → nothing added.
        # Inside the publish, so the body field, the chunk, the Batch line and the stored row all read it.
        try:
            from miserver.services import jlens_watch_runtime
            from miserver.services.probe_result import shared_fields

            if getattr(context, "watch", None) is not None:
                shared = shared_fields(context)
                if results:  # one moment for every result of the request
                    shared["event_time"] = shared["completed_at"] = results[0].event_time
                results = results + jlens_watch_runtime.build_results(context, shared)
        except Exception as exc:
            if strict_results():
                raise
            _svc.logger.warning("jlens_result_build_failed", error=type(exc).__name__)
        # ⚠ 048 FR-048.14: ONE `role: "intervention"` result per J-Lens profile whose hook changed this request
        # (the write ledger: what RAN, never what is active), joined BEFORE the one sort so it rides the same
        # `probe:results` message. Never stored as a row (PD-048-8). Nothing ran → nothing added.
        try:
            from miserver.services import jlens_results
            from miserver.services.probe_result import shared_fields

            ran = jlens_results.ran_now()
            if ran:
                shared = shared_fields(context)
                if results:
                    shared["event_time"] = shared["completed_at"] = results[0].event_time
                results = results + jlens_results.intervention(
                    shared, ran, served_model=getattr(context, "served_model", None))
        except Exception as exc:
            if strict_results():
                raise
            _svc.logger.warning("jlens_intervention_result_build_failed", error=type(exc).__name__)
        # ⚠ 056 FR-056.37 (task 7.3): ONE `kind: "barrier"` result per steering barrier whose hook ran in this request
        # (the barrier ledger: what RAN), joined BEFORE the one sort so it rides the same `probe:results` message.
        # Never stored as a row. Nothing ran → nothing added.
        try:
            from miserver.services import barrier_steer_results
            from miserver.services.probe_result import shared_fields

            if barrier_steer_results.ran(barrier_steer_results.snapshot_now()):
                shared = shared_fields(context)
                if results:
                    shared["event_time"] = shared["completed_at"] = results[0].event_time
                results = results + barrier_steer_results.build(
                    shared, served_model=getattr(context, "served_model", None))
        except Exception as exc:
            if strict_results():
                raise
            _svc.logger.warning("barrier_result_build_failed", error=type(exc).__name__)
        # ⚠ 039 (FR-39.10, TD39-30): THE one sort, and each behaviour's `set` block, BEFORE the
        # list is published — every surface (header, chunk, body, Batch line, stored row) reads
        # this ordered list and none sorts again (control: sort by name alone → contiguity red).
        from miserver.services.probe_behaviours import attachments_of

        # 039 S2: each behaviour's `set` block names the rule sets attached to it (registry read).
        results = order_results(results, getattr(context, "probes", None) or (),
                                attachments_for=attachments_of)
        context.results = results
        set_probe_results(results)
        return results

    async def _probe_stream_chunk(self, verdicts, completion_id, created, model_name,
                                  results=None):
        """Yield the terminal probe chunk, between the final chunk and `[DONE]` (FR-24.7).

        Shaped like OpenAI's usage chunk: `choices: []` plus one extension field. Spike 0.2
        measured both clients tolerating it — the OpenAI SDK consumes it cleanly and exposes the
        extension through `model_extra`, and Open WebUI guards empty choices explicitly at
        `utils/middleware.py:4966` — so it is emitted unconditionally and the proposed opt-in
        request header was dropped (it was never served).

        Yields nothing when nothing is armed, so an unarmed server's stream is byte-identical to
        what it was before this feature existed.
        """
        # 047 FR-047.19: a watch-only request has no verdict and still carries its `jlens` results.
        if not verdicts and not results:
            return
        try:
            import json as _probe_json

            from miserver.services.probe_result import surface_entry

            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                # 038 FR-38.3: the finalized contract objects plus the legacy keys, one builder.
                # Only if the builder failed (logged) does the chunk fall back to the old shape,
                # because a monitor's silence would be worse than its old keys.
                "millm_probe_verdicts": (
                    [surface_entry(r) for r in results] if results
                    else [_svc._verdict_payload(v) for v in verdicts]
                ),
            }
            yield f"data: {_probe_json.dumps(payload)}\n\n"
        except Exception as exc:
            # A monitor must not truncate a stream. The header and the event still carry it.
            _svc.logger.warning("probe_stream_chunk_failed", error=str(exc))

    async def _probe_record(
        self, context, verdicts=None, full_ids=None, *, detached: bool = False,
        reply_text: Optional[str] = None, n_choices: int = 1,
    ) -> None:
        """Persist one event per armed probe, and emit them. Never raises.

        `full_ids` is the request's token ids, used to build each verdict's decoded context
        window. Every caller passes it; see `probe_context` for why it was missing.

        `detached=True` for a context from `_probe_begin_detached`: it was never registered, so
        the runtime's slot is not this request's to close — `end_request()` would close whatever
        context ANOTHER request has open (FR-27.8h).

        `reply_text` (Feature 36) is the first choice's VISIBLE reply — never the reasoning. Every
        call site passes it (`test_probe_paths_discovered.py` holds that by AST), because the turn
        writer hashes it into the key the conversation's next request is matched by, and records
        it when transcripts are on. `verdicts is None` means `_probe_finish` never ran — the
        request failed mid-generation — so the turn's transcript is marked incomplete.
        """
        if context is None:
            return
        incomplete = verdicts is None
        try:
            from miserver.services.probe_runtime import ProbeRuntimeState

            if not detached:
                ProbeRuntimeState().end_request()
            results = getattr(context, "results", None) if verdicts is not None else None
            if verdicts is None:
                # ⚠ `_probe_finish` NEVER RAN: the request did not finish (038 FR-38.9, U8). This
                # used to call `finish()` and record the outcome as if it were final — an event
                # indistinguishable from a completed request's. What was observed is still
                # combined, and every result says it was interrupted (`partial` / `unavailable`).
                # A streaming `finally` states why; anything else reaching here raised.
                verdicts = context.finish(
                    interrupted=getattr(context, "interrupted", None) or "generation_error"
                )
                results = None
            # ⚠ 039 S2: count the PROBE results only. Rule results ride the same list, so the
            # total no longer equals the verdicts', and comparing totals rebuilt every result —
            # re-minting each `result_id`, so the stored rows no longer matched what the client
            # received (caught by the serving surfaces test).
            n_probe = sum(1 for r in results or () if getattr(r, "kind", "probe") == "probe")
            if results is None or n_probe != len(verdicts):
                results = self._probe_publish_results(context, verdicts)

            # ⚠ THE SERVICE MUST NOT DEPEND ON A ROUTE HAVING RUN FIRST. This read used to be
            # `service = getattr(deps, "_probe_event_service", None)` followed by
            # `if service is None: return` — and that global was populated by exactly ONE thing in
            # the product, the `ProbeEventServiceDep` on `GET /api/probes/status`. So after every
            # restart, a probe could be armed and serving verdicts in the response header while
            # every event was dropped, with no log line and no counter, until something happened
            # to poll status. A deploy restarts the pod, and a caller using the OpenAI API with no
            # admin UI open never polls it at all — so the events were lost indefinitely.
            # Found on hardware 2026-09-30: verdicts in the header, `events_recorded: 0`, and the
            # identical request recorded once `/status` had been called in between.
            #
            # ⚠ AND THE SERVICE IS THIS RECORD'S OWN, OVER THIS RECORD'S SESSION. It used to be
            # the process singleton with its repositories REBOUND here (and by the status
            # dependency on every poll). `record()` re-reads them after every await, so a second
            # record or a status poll rebinding in between moved this record's remaining writes
            # onto ANOTHER request's session. Proven on PostgreSQL 2026-11-21
            # (`tests/schema/test_probe_record_isolation.py`): the other request's event was LOST
            # and this one's committed event was reported `not_persisted`. What must be shared —
            # the socket throttle, the dropped-event counter, the last overhead — is
            # `shared_state()`, the constructor's default; a fresh state per request would be the
            # same as having no throttle.
            from miserver.db.base import async_session_factory
            from miserver.services.probe_event_service import ProbeEventService
            # ⚠ THE OVERHEAD IS PASSED. `note_request_overhead` existed, was unit-tested by
            # direct call, and had NO production caller — so `GET /api/probes/status` reported
            # `last_request_overhead_ms: null` on every request ever served, the
            # above-threshold warning could never fire, and SC-4 was unmeasurable from the
            # product. Found on hardware, by trying to measure it.
            #
            # ⚠ AND SO IS `contexts`, WHICH HAD THE SAME DEFECT AS THE ARGUMENT BESIDE IT.
            # `record()` has always accepted it, the column, the detail route, the modal and
            # `PROBE_EVENT_CONTEXT_TOKENS` all existed — and nothing passed it, so
            # `context_text` was NULL on every event ever recorded and the UI's prompt window
            # opened empty. Reported 2026-09-28. The comment above records the identical
            # omission being fixed for `overhead_ms` in the same review round.
            from miserver.core.config import settings as _settings
            from miserver.services.probe_context import contexts_for

            contexts = contexts_for(
                verdicts,
                full_ids,
                _settings.PROBE_EVENT_CONTEXT_TOKENS,
                self._tokenizer if self.is_model_loaded() else None,
                # The window boundary, so each context shows only the tokens its window read.
                prompt_length=getattr(context, "prompt_length", None),
                last_user_span=getattr(context, "last_user_span", None),
            )
            async with async_session_factory() as session:
                service = ProbeEventService.for_session(session)
                await service.record(
                    context.request_id,
                    verdicts,
                    overhead_ms=context.overhead_ms,
                    # The denominator. Without it the service has a total and no rate, and the
                    # budget goes back to judging long answers.
                    n_passes=context.n_passes,
                    contexts=contexts or None,
                    # Feature 26 (T-70): a batch row's events are marked, capped apart from live
                    # traffic, deduplicated per (probe, line, window), and never emitted live.
                    batch_row=BATCH_ROW.get(),
                    # Feature 36: the session the route resolved, and this turn's reply.
                    session=getattr(context, "session", None),
                    reply_text=reply_text,
                    reply_incomplete=incomplete,
                    n_choices=n_choices,
                    # 038: the finalized results, so the stored row IS the object the client
                    # received (T-S1-03). `None` only if the builder failed (logged).
                    results=results,
                )
            # 048 FR-048.14: `requests_served` / `last_served_at` per profile that changed this request.
            from miserver.services import jlens_results

            await jlens_results.note_served(results)
            # ⚠ 039 S3 (D41): operator code is scored AFTER the response, once its pending
            # results are stored — a tracked task this record (and so the request) never awaits.
            # It revises those rows in place and emits `probe:rule_results` for live traffic.
            from miserver.rules import code_followup

            code_followup.spawn(getattr(context, "rule_code_job", None), results or (),
                                live=BATCH_ROW.get() is None)
            # ENH-006 G19 (AC 7): a verdict whose match waits on operator code is revised in place
            # (same `result_id`) once the runner decides it — after the record, never awaited.
            code_followup.spawn_verdicts(getattr(context, "verdict_code_job", None),
                                         getattr(context, "verdict_pending", None),
                                         live=BATCH_ROW.get() is None)
        except Exception as exc:
            _svc.logger.warning("probe_record_failed", error=str(exc))

    def _spawn_probe_record(self, *args, **kwargs) -> "asyncio.Task":
        """`_probe_record` as a tracked task. The record survives the request task's cancellation:
        a client that disconnects mid-stream cancels the generator, and an `await` of the write
        in its `finally` was cancelled with it (FTDD §2.4 U8)."""
        task = asyncio.get_running_loop().create_task(self._probe_record(*args, **kwargs))
        _svc.InferenceService._probe_record_tasks.add(task)
        task.add_done_callback(_svc._probe_record_done)
        return task

    async def _record_probe_shielded(self, *args, **kwargs) -> None:
        """Spawn the record and wait for it, SHIELDED.

        ⚠ EVERY RECORD SITE CALLS THIS, never `_probe_record` directly (the paths guard holds it by
        AST). Waiting keeps today's order — the event exists when the request returns — and the
        shield means a cancellation stops only the wait: the write itself runs to completion.
        """
        context = args[0] if args else kwargs.get("context")
        # ⚠ 056 D38 (FR-056.58, task 7.7): THE finish path of every generation site (stream and non-stream): the
        # operator-enabled text capture is written here, once, after the response is complete, from the ledger's
        # violated positions and the text the site already holds. Nothing decided at admission → nothing done.
        from miserver.services import barrier_steer_capture

        if barrier_steer_capture.pending():
            await asyncio.shield(self._spawn_tracked(barrier_steer_capture.finish(
                request_id=self._probe_request_id(), reply_text=kwargs.get("reply_text"),
                n_rows=kwargs.get("n_choices"))))
        if context is None:
            # ⚠ 048 FR-048.14 (FTDD §6.8): THE RESULTS-ONLY PATH. Nothing armed, so no probe context and no
            # `record()`; a J-Lens profile that changed this request still sends its intervention result on one
            # `probe:results` message. Built HERE, before any await, so the next request's ledger reset cannot
            # race it (control M31: gate this on "something armed" → the nothing-armed test goes red).
            from miserver.services import jlens_results

            interventions = jlens_results.build_without_context(self._probe_request_id())
            if interventions:
                await asyncio.shield(self._spawn_tracked(jlens_results.publish_without_context(
                    interventions, live=BATCH_ROW.get() is None)))
            # 056 FR-056.37: and a steering barrier that ran sends its result the same way (built before any await).
            from miserver.services import barrier_steer_results

            barriers = barrier_steer_results.build_without_context(self._probe_request_id())
            if barriers:
                await asyncio.shield(self._spawn_tracked(barrier_steer_results.publish_without_context(
                    barriers, live=BATCH_ROW.get() is None)))
        await asyncio.shield(self._spawn_probe_record(*args, **kwargs))

    @staticmethod
    def _probe_request_id() -> Optional[str]:
        """The id `_probe_begin` was given for this request (048's results-only path)."""
        return _svc._PROBE_REQUEST_ID.get()

    def _spawn_tracked(self, coro: Any) -> "asyncio.Task":
        """A tracked after-request task (drained on shutdown like a probe record)."""
        task = asyncio.get_running_loop().create_task(coro)
        _svc.InferenceService._probe_record_tasks.add(task)
        task.add_done_callback(_svc._probe_record_done)
        return task

    @classmethod
    async def drain_probe_records(cls, timeout: float = 10.0) -> int:
        """Wait (up to `timeout` seconds) for records still in flight. Returns how many remain."""
        pending = {t for t in cls._probe_record_tasks if not t.done()}
        if not pending:
            return 0
        _done, still = await asyncio.wait(pending, timeout=timeout)
        if still:
            _svc.logger.warning("probe_record_drain_timeout", remaining=len(still))
        return len(still)


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ProbeSensingMixin",
]
