"""Armed J-Lens watchlists and the per-request context that scores them (ENH-016 047; FTDD §6.5, FTID §3.5).

## What lives here

* `ArmedWatchlist`: everything one armed watchlist needs to score a request, resolved once at arm (the lens
  matrices by reference to 046's placed layers, the gathered unembedding rows, windows, thresholds).
* `JLensWatchState`: the process-wide registry of armed watchlists. Arming subscribes each watched layer with
  `layer_readers.LayerReaders` (kind `jlens_watch`), sharing the one prepended, read-only hook a probe on the same
  layer already uses (FR-047.10).
* `JLensWatchContext`: one request, as the armed watchlists see it. It rides the probe request slot
  (`ProbeRequestContext.watch`, IC-047-5): `ProbeRuntimeState.begin_request` opens it when a watchlist is armed.

## Observe only (D1, FR-047.11)

Nothing here writes to a tensor the model reads. `observe` reads the hidden states the hook hands it and keeps the
lens logits it computes from them; the hook returns `None`.

## One host crossing per watchlist per request (FR-047.12)

`observe` calls the kernel's `layer_logits` once per watched layer per forward pass, on the activations' own device,
and keeps the `[T, n_rows]` result as a tensor. Nothing crosses to the host until `finish`, which concatenates each
layer's parts once, scores the positions (`position_scores`), aggregates every window (`window_score`, positions
chosen on the host), stacks the window scores and brings them across in ONE `_to_host` call per watchlist. `_to_host`
is the counting seam the one-crossing test reads.

## Scoring is the kernel's

The live path calls `jlens_watch_kernel.layer_logits`, `position_scores` and `window_score`: the same three functions
the CPU golden cases run (M5: a copy of the kernel here would let serving and the golden test disagree).
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from miserver.ml.probe_hooker import is_single_row
from miserver.services import jlens_watch_kernel as kernel

logger = logging.getLogger(__name__)

#: The windows an arm without a choice reports (PD-047-1: the probe default, `probe_arming.BASE_DEFAULT_WINDOWS`).
DEFAULT_WINDOWS: tuple[str, ...] = ("all", "prompt", "response")
#: The failed code a watchlist's finish defect carries (`probe_reasons.REASON_TABLE`).
FINISH_FAILED = "jlens_scoring_failed"
#: Disarm reasons a request still in flight reports as its skipped reason (IC-047-2).
SKIP_ON_DISARM = frozenset({"jlens_override_revoked", "jlens_lens_unmounted"})


def _to_host(tensor: torch.Tensor) -> torch.Tensor:
    """THE one device-to-host crossing of a watchlist's request (FR-047.12). Called once per watchlist in
    `JLensWatchContext.finish`, never per pass; tests count the calls through this seam."""
    return tensor if tensor.device.type == "cpu" else tensor.cpu()


@dataclass(frozen=True)
class ArmedWatchlist:
    """One armed watchlist, resolved once at arm (FTID §3.5). Read by the request context and the result builder;
    never re-read from the row at request time."""

    watchlist_id: str
    name: str
    lens_id: str
    #: The lens's SHIPPED digest (the block's `lens_sha256`, R1): the identity a result names.
    lens_sha256: str
    layers: tuple[int, ...]
    #: `{layer: J_L}` by reference to 046's placed tensors, each on its layer's device.
    lens_by_layer: dict[int, torch.Tensor]
    #: `[n_concepts + n_controls, d_model]` float32: the first piece of each concept then each control token.
    W_rows: torch.Tensor
    n_concepts: int
    uses_controls: bool = True
    #: The norm module for a definition that applies one; `None` for `/1` (R8).
    final_norm: Any = None
    definition_id: str = "jlens.concept_minus_mean_control_logit/1"
    window_aggregation: str = "mean"
    windows: tuple[str, ...] = DEFAULT_WINDOWS
    #: Per concept, in concept order.
    thresholds: tuple[float, ...] = ()
    concept_indexes: tuple[int, ...] = ()
    #: The window the thresholds were cut under (`calibration.scope`); another window is provisional (PD-047-6).
    calibration_scope: Optional[str] = None
    #: One `ProbeCost` per watched layer, measured at arm (FR-047.14); projected beside the probes.
    cost_lines: tuple[Any, ...] = ()
    #: Anything the result builder carries that arming resolved (gate fields, warnings); filled by P3/P4.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class WindowOutcome:
    """One armed watchlist over one window of one request, before it becomes a `jlens` result."""

    watchlist_id: str
    window: str
    #: Per concept; `None` where the score was not finite. `None` as a whole when the window was not scored.
    scores: Optional[list[Optional[float]]] = None
    #: Per concept: `score >= threshold`, as a probe's `fires`; `None` where the score or the threshold is absent.
    fires: Optional[list[Optional[bool]]] = None
    n_scored_tokens: int = 0
    #: Why the window was not scored (a `REASON_TABLE` code), or `None`.
    reason: Optional[str] = None


class JLensWatchContext:
    """One request, as every armed watchlist sees it."""

    def __init__(self, request_id: str, armed: list[ArmedWatchlist], parent: Any = None) -> None:
        self.request_id = request_id
        self.armed = list(armed)
        #: The probe request context this rides (`ProbeRequestContext`): its not-scored reason, its prompt boundary
        #: and its window masks are the request's, shared by both kinds of reader.
        self.parent = parent
        self._layers = {w.watchlist_id: frozenset(w.layers) for w in self.armed}
        #: watchlist id -> layer -> one `[T, n_rows]` lens-logit tensor per forward pass, on the activations' device.
        self._z: dict[str, dict[int, list[torch.Tensor]]] = {
            w.watchlist_id: {int(layer): [] for layer in w.layers} for w in self.armed
        }
        #: (watchlist id, device) -> W_rows on that device, resolved on the first pass there and reused.
        self._rows: dict[tuple[str, str], torch.Tensor] = {}
        #: (watchlist id, layer, device) -> J_L on that device (a no-op lookup when 046 placed it there).
        self._lens: dict[tuple[str, int, str], torch.Tensor] = {}
        self._not_scored_reason: Optional[str] = None
        self.outcomes: Optional[dict[str, list[WindowOutcome]]] = None

    # --- the request's own state --------------------------------------------------------------------------------

    @property
    def not_scored_reason(self) -> Optional[str]:
        parent_reason = getattr(self.parent, "not_scored_reason", None)
        return parent_reason if parent_reason is not None else self._not_scored_reason

    def mark_not_scored(self, reason: str) -> None:
        """The first reason wins, as on the probe context; marked on the parent so both readers say the same."""
        if self.parent is not None and hasattr(self.parent, "mark_not_scored"):
            self.parent.mark_not_scored(reason)
        elif self._not_scored_reason is None:
            self._not_scored_reason = reason

    # --- per pass -------------------------------------------------------------------------------------------------

    def _rows_on(self, armed: ArmedWatchlist, device: torch.device) -> torch.Tensor:
        key = (armed.watchlist_id, str(device))
        rows = self._rows.get(key)
        if rows is None:
            rows = armed.W_rows.to(device)
            self._rows[key] = rows
        return rows

    def _lens_on(self, armed: ArmedWatchlist, layer: int, device: torch.device) -> torch.Tensor:
        key = (armed.watchlist_id, layer, str(device))
        lens = self._lens.get(key)
        if lens is None:
            lens = armed.lens_by_layer[layer].to(device)
            self._lens[key] = lens
        return lens

    def observe(self, layer: int, hidden: torch.Tensor, mask: Any = None) -> None:
        """One forward pass at `layer`: the lens logits of every armed watchlist that watches it, kept ON DEVICE.

        ⚠ No `.cpu()`, `.item()` or `.tolist()` here: the crossing is `finish`'s, once per watchlist (M20).
        """
        if self.not_scored_reason is not None:
            return
        if not is_single_row(hidden):
            self.mark_not_scored("batched_request")
            return
        h = hidden[0].detach()
        for armed in self.armed:
            if layer not in self._layers[armed.watchlist_id]:
                continue
            W_rows = self._rows_on(armed, h.device)
            J = self._lens_on(armed, layer, h.device)
            self._z[armed.watchlist_id][layer].append(
                kernel.layer_logits(J, h, armed.final_norm, W_rows)
            )

    # --- at finish ------------------------------------------------------------------------------------------------

    def finish(self) -> dict[str, list[WindowOutcome]]:
        """Every armed watchlist's window outcomes for this request: scored, or with the reason it was not.

        Every armed watchlist answers for every window it reports, scored or not (as every armed probe gives a
        verdict): silence and a negative are indistinguishable to a reader.
        """
        outcomes: dict[str, list[WindowOutcome]] = {}
        for armed in self.armed:
            try:
                outcomes[armed.watchlist_id] = self._finish_one(armed)
            except Exception as exc:  # one watchlist's defect never takes the request or another watchlist
                logger.warning("jlens_watch_finish_failed watchlist_id=%s error=%s", armed.watchlist_id,
                               type(exc).__name__)
                # FAILED with its own code (P4 5.1): `jlens_scoring_failed`, as each scorer kind has its own "raised"
                # code (`encoder_failed`, `rule_error`). `non_finite_score` would claim a NaN nobody observed.
                outcomes[armed.watchlist_id] = [
                    WindowOutcome(armed.watchlist_id, w, reason=FINISH_FAILED) for w in armed.windows
                ]
        self.outcomes = outcomes
        return outcomes

    def _finish_one(self, armed: ArmedWatchlist) -> list[WindowOutcome]:
        wid = armed.watchlist_id
        skipped = self.not_scored_reason
        if skipped is not None:
            return [WindowOutcome(wid, w, reason=skipped) for w in armed.windows]
        parts = self._z[wid]
        if any(not parts[int(layer)] for layer in armed.layers):
            return [WindowOutcome(wid, w, reason="no_scored_tokens") for w in armed.windows]
        z_by_layer = [p[0] if len(p) == 1 else torch.cat(p) for p in (parts[int(x)] for x in armed.layers)]
        n_total = int(z_by_layer[0].shape[0])
        if any(int(z.shape[0]) != n_total for z in z_by_layer):
            # A layer missed a pass the others saw (its read failed): no position is comparable across layers.
            logger.warning("jlens_watch_layer_positions_differ watchlist_id=%s", wid)
            return [WindowOutcome(wid, w, reason="no_scored_tokens") for w in armed.windows]
        # Every layer's logits onto one device for the mean over layers (a multi-card model spreads them).
        device = z_by_layer[0].device
        z_by_layer = [z if z.device == device else z.to(device) for z in z_by_layer]
        scores = kernel.position_scores(z_by_layer, armed.n_concepts, uses_controls=armed.uses_controls)

        results: list[WindowOutcome] = []
        scored: list[tuple[WindowOutcome, torch.Tensor]] = []
        for window in armed.windows:
            outcome = WindowOutcome(wid, window)
            results.append(outcome)
            mask = self.parent.window_mask(window, n_total) if self.parent is not None else (
                torch.ones(n_total, dtype=torch.bool) if window == "all" else None
            )
            if mask is None:
                outcome.reason = (self.parent.window_unresolved_reason(window) if self.parent is not None
                                  else "prompt_boundary_unknown")
                continue
            mask = content_positions(mask, getattr(self.parent, "special_positions", None))
            outcome.n_scored_tokens = int(mask.sum())  # a host mask: no crossing
            value = kernel.window_score(scores, mask, armed.window_aggregation)
            if value is None:
                outcome.reason = "no_scored_tokens"
                continue
            scored.append((outcome, value))
        if scored:
            # ⚠ THE ONE CROSSING for this watchlist and request (FR-047.12).
            host = _to_host(torch.stack([value for _, value in scored])).tolist()
            for (outcome, _), row in zip(scored, host):
                outcome.scores = [float(v) if math.isfinite(v) else None for v in row]
                outcome.fires = [
                    None if (s is None or i >= len(armed.thresholds)) else s >= armed.thresholds[i]
                    for i, s in enumerate(outcome.scores)
                ]
        return results


def content_positions(mask: torch.Tensor, special: Optional[torch.Tensor]) -> torch.Tensor:
    """``mask`` without the special-token positions (BOS and every ``all_special_ids`` id; 2026-12-18).

    ⚠ miWorkbench calibrates a watchlist's thresholds on content positions only; a BOS position reads about -58 on a
    concept whose threshold is -5.46, so averaging it in moved every short prompt's score. A window left with no
    content position answers ``no_scored_tokens`` (``window_score`` returns None for an empty mask). ``special`` is
    the served ids' host bool row (prompt, and generated ids once `_probe_finish` re-notes it); positions past it are
    kept. None: nobody said, every position is kept.
    """
    if special is None:
        return mask
    k = min(int(special.numel()), int(mask.numel()))
    out = mask.clone()
    out[:k] &= ~special[:k]
    return out


class JLensWatchState:
    """Process-wide registry of armed watchlists. Singleton (the `ProbeRuntimeState` lock pattern)."""

    _instance: Optional["JLensWatchState"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "JLensWatchState":
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._armed = {}
                instance._stopped = {}
                #: watchlist id -> stale reason, set by 046's `on_stale` callback while armed (FR-047.25).
                instance._stale = {}
                cls._instance = instance
        return cls._instance

    def has_armed(self) -> bool:
        return bool(self._armed)

    def armed(self) -> list[ArmedWatchlist]:
        return list(self._armed.values())

    def get(self, watchlist_id: str) -> Optional[ArmedWatchlist]:
        return self._armed.get(watchlist_id)

    def stopped_reason(self, watchlist_id: str) -> Optional[str]:
        """Why a watchlist that is no longer armed was disarmed (the last reason), or `None`."""
        if watchlist_id in self._armed:
            return None
        return self._stopped.get(watchlist_id)

    def layers(self) -> set[int]:
        return {int(layer) for w in self._armed.values() for layer in w.layers}

    def mark_stale(self, lens_id: str, reason: str) -> list[str]:
        """046's stale transition for `lens_id` (`on_stale`): every watchlist armed on it reads stale with `reason`
        until it is disarmed. Returns their ids. The results read 046's rule themselves; this is the watchlist's own
        record of it, which status and the watchlist detail report (FR-047.25)."""
        ids = [w.watchlist_id for w in self._armed.values() if w.lens_id == lens_id]
        for wid in ids:
            self._stale.setdefault(wid, reason)
        return ids

    def stale_of(self, watchlist_id: str) -> Optional[str]:
        """The stale reason recorded for an armed watchlist, or `None`."""
        return self._stale.get(watchlist_id) if watchlist_id in self._armed else None

    def arm(self, armed: ArmedWatchlist, model: Any) -> None:
        """Register a watchlist and subscribe each watched layer to the shared read hook.

        Subscribed first, registered last: a failed install unsubscribes what it subscribed and registers nothing.
        Re-arming the same id replaces it (its old layers are unsubscribed first).
        """
        from miserver.services.layer_readers import JLENS_WATCH, LayerReaders

        readers = LayerReaders()
        if armed.watchlist_id in self._armed:
            self.disarm(armed.watchlist_id)
        self._stopped.pop(armed.watchlist_id, None)
        self._stale.pop(armed.watchlist_id, None)
        done: list[int] = []
        try:
            for layer in armed.layers:
                readers.subscribe(model, int(layer), JLENS_WATCH, armed.watchlist_id)
                done.append(int(layer))
        except Exception:
            for layer in done:
                readers.unsubscribe(layer, JLENS_WATCH, armed.watchlist_id)
            raise
        self._armed[armed.watchlist_id] = armed
        logger.info("jlens_watchlist_armed watchlist_id=%s layers=%s", armed.watchlist_id, list(armed.layers))

    def disarm(self, watchlist_id: str, reason: str = "disarmed") -> bool:
        from miserver.services.layer_readers import JLENS_WATCH, LayerReaders

        armed = self._armed.pop(watchlist_id, None)
        if armed is None:
            return False
        self._stopped[watchlist_id] = reason
        self._stale.pop(watchlist_id, None)
        readers = LayerReaders()
        for layer in armed.layers:
            readers.unsubscribe(int(layer), JLENS_WATCH, watchlist_id)
        logger.info("jlens_watchlist_disarmed watchlist_id=%s reason=%s", watchlist_id, reason)
        return True

    def disarm_all(self, reason: str) -> list[str]:
        """Remove every armed watchlist and its subscriptions. Returns the ids that were armed."""
        from miserver.services.layer_readers import JLENS_WATCH, LayerReaders

        readers = LayerReaders()
        ids = list(self._armed)
        for wid in ids:
            armed = self._armed.pop(wid, None)
            self._stopped[wid] = reason
            self._stale.pop(wid, None)
            for layer in (armed.layers if armed is not None else ()):
                readers.unsubscribe(int(layer), JLENS_WATCH, wid)
        if ids:
            logger.info("jlens_watchlists_disarmed count=%s reason=%s", len(ids), reason)
        return ids

    def disarm_where(self, *, reason: str, lens_id: Optional[str] = None,
                     lens_sha256: Optional[str] = None) -> list[str]:
        """Disarm every watchlist on a lens (by id or by shipped digest); returns their ids."""
        ids = [w.watchlist_id for w in self._armed.values()
               if (lens_id is not None and w.lens_id == lens_id)
               or (lens_sha256 is not None and w.lens_sha256 == lens_sha256)]
        for wid in ids:
            self.disarm(wid, reason)
        return ids

    def open_context(self, request_id: str, parent: Any = None) -> Optional[JLensWatchContext]:
        """The request's watch context over the armed set, or `None` when no watchlist is armed."""
        if not self._armed:
            return None
        return JLensWatchContext(request_id, self.armed(), parent)

    @classmethod
    def reset_for_tests(cls) -> None:
        with cls._lock:
            if cls._instance is not None:
                cls._instance.disarm_all("reset_for_tests")
            cls._instance = None


# --- the result builder (P4, FR-047.15 to FR-047.22; FTDD §6.5) ---------------------------------------------------

#: The shared fields (`probe_result.shared_fields`) a `jlens` result carries.
_SHARED = ("event_time", "completed_at", "origin", "producer", "request_id", "trace_id", "span_id", "batch_id",
           "batch_line", "engine", "execution_mode", "steering_ref")


class JLensResultRuleViolation(AssertionError):
    """A `jlens` result breaks a conditional rule of FTDD §6.6 (raised only under MISERVER_STRICT_RESULTS)."""


def _violations(r: Any) -> list[str]:
    bad = []
    if r.outcome == "completed":
        if not (r.scored and r.status == "final" and r.reason is None):
            bad.append("completed needs scored, status final and no reason")
        if len(r.concepts) != r.n_concepts:
            bad.append("completed carries every concept")
    else:
        if r.scored or r.concepts or r.fires is not None or r.n_fired or not r.reason:
            bad.append(f"{r.outcome} needs scored false, no concepts, fires null and a reason")
    if r.outcome == "interrupted" and r.status not in ("partial", "unavailable"):
        bad.append("interrupted needs status partial/unavailable")
    if r.role == "watch" and (r.watchlist_id is None or r.primitive is not None):
        bad.append("role watch needs a watchlist_id and no primitive")
    if r.provisional != bool(r.provisional_reasons):
        bad.append("provisional is exactly 'has a provisional reason'")
    if r.stale != (r.stale_reason is not None):
        bad.append("stale is exactly 'has a stale reason'")
    return bad


def _enforce(result: Any) -> None:
    from miserver.services.probe_result import strict_results

    bad = _violations(result)
    if not bad:
        return
    if strict_results():
        raise JLensResultRuleViolation(f"{result.watchlist_id}/{result.window}: {'; '.join(bad)}")
    logger.error("jlens_result_rule_violated watchlist_id=%s rules=%s", result.watchlist_id, bad)


def _codes(values: Any) -> list[str]:
    """Judge-independence warnings as codes (D49); anything that is not a code is dropped and logged, never sent."""
    import re

    from miserver.api.schemas.probe_result import CODE_PATTERN

    out, pattern = [], re.compile(CODE_PATTERN)
    for value in values or ():
        if isinstance(value, str) and pattern.match(value):
            out.append(value)
        else:
            logger.warning("jlens_judge_warning_not_a_code dropped=1")
    return out


def _lens_state(armed: ArmedWatchlist) -> tuple[Optional[Any], bool, Optional[str]]:
    """`(mounted lens or None, stale, stale_reason)`, read at finish (046's rule, no transition)."""
    from miserver.services import jlens_mount, jlens_stale

    mounted = jlens_mount.get(armed.lens_id)
    if mounted is None:
        return None, False, None
    try:
        stale, reason = jlens_stale.state_of(mounted)
    except Exception as exc:  # noqa: BLE001 - an unreadable fact reads as stale, never as fresh
        logger.warning("jlens_stale_read_failed lens_id=%s error=%s", armed.lens_id, type(exc).__name__)
        stale, reason = True, "weights_committed"
    return mounted, bool(stale), reason if stale else None


def build_results(context: Any, shared: dict[str, Any], *, interrupted: Optional[str] = None) -> list[Any]:
    """One `jlens` result per armed watchlist and window of this request (FR-047.20, FR-047.22). Reads no database.

    `context` is the probe request context; its `.watch` is this module's `JLensWatchContext` (None: nothing armed,
    nothing returned, so an unarmed response is unchanged). The scores come from `watch.finish()` (THE one crossing per
    watchlist); a request that did not finish reports every window `interrupted` and scores nothing.
    """
    from miserver.api.schemas.probe_result import ConceptScore, JLensResult
    from miserver.services.probe_result import _MODEL, _or_unknown, uuid7

    watch = getattr(context, "watch", None)
    if watch is None or not getattr(watch, "armed", None):
        return []
    interrupted = interrupted or getattr(context, "interrupted", None)
    outcomes = None
    if interrupted is None:
        outcomes = watch.outcomes if watch.outcomes is not None else watch.finish()
    state = JLensWatchState()
    served_model = _or_unknown(getattr(context, "served_model", None), _MODEL)
    common = {k: shared[k] for k in _SHARED if k in shared}
    results: list[Any] = []
    for armed in watch.armed:
        extra = armed.extra or {}
        mounted, stale, stale_reason = _lens_state(armed)
        uncalibrated = set(extra.get("uncalibrated_windows")
                           or [w for w in armed.windows if w != armed.calibration_scope])
        # Skipped for the whole request when the watchlist lost its footing mid-request (IC-047-2).
        stop = state.stopped_reason(armed.watchlist_id)
        skip = stop if stop in SKIP_ON_DISARM else ("jlens_lens_unmounted" if mounted is None else None)
        by_window = {o.window: o for o in (outcomes or {}).get(armed.watchlist_id, ())}
        for window in armed.windows:
            reasons = (["jlens_lens_stale"] if stale else []) + (["window_uncalibrated"] if window in uncalibrated
                                                                  else [])
            outcome = by_window.get(window)
            concepts: list[Any] = []
            fires: Optional[bool] = None
            n_scored = 0
            status = "final"
            if interrupted is not None:
                kind, reason, status = "interrupted", interrupted, "unavailable"
            elif skip is not None:
                kind, reason = "skipped", skip
            elif outcome is None:
                kind, reason = "failed", FINISH_FAILED
            elif outcome.reason is not None:
                from miserver.services.probe_reasons import OUTCOME_OF

                kind, reason = OUTCOME_OF.get(outcome.reason, "failed"), outcome.reason
                if kind == "interrupted":
                    status = "unavailable"
            else:
                kind, reason = "completed", None
                n_scored = outcome.n_scored_tokens
                for i, score in enumerate(outcome.scores or ()):
                    threshold = armed.thresholds[i] if i < len(armed.thresholds) else None
                    if threshold is None or not math.isfinite(threshold):
                        continue
                    index = armed.concept_indexes[i] if i < len(armed.concept_indexes) else i
                    concepts.append(ConceptScore(concept_index=index, score=score, threshold=threshold,
                                                 fires=(outcome.fires or [None] * (i + 1))[i]))
                fires = any(c.fires for c in concepts) if concepts else None
            result = JLensResult(
                **common,
                result_id=str(uuid7()),
                role="watch",
                watchlist_id=armed.watchlist_id,
                lens_id=armed.lens_id,
                lens_sha256=armed.lens_sha256,
                lens_gate=extra.get("lens_gate") or "ungated",
                ungated_override=bool(extra.get("ungated_override")),
                override_approval_id=extra.get("override_approval_id"),
                identity_check=extra.get("identity_check") or "not_checked",
                stale=stale,
                stale_reason=stale_reason,
                provisional=bool(reasons),
                provisional_reasons=reasons,
                definition_id=armed.definition_id,
                layers=[int(x) for x in armed.layers],
                concepts=concepts,
                n_concepts=int(armed.n_concepts),
                n_fired=sum(1 for c in concepts if c.fires),
                fires=fires,
                judge_warnings=_codes(extra.get("judge_warnings")),
                served_model=served_model,
                scored=kind == "completed",
                n_scored_tokens=n_scored if kind == "completed" else 0,
                window=window,
                outcome=kind,
                reason=reason,
                status=status,
            )
            result._legacy_name = armed.name
            _enforce(result)
            results.append(result)
    # ⚠ 047 FR-047.23/24: THE COUNTING POINT for `jlens` results, as `build_probe_results` is for
    # probes: each minted result counted once, before any sampling, persistence or export can lose it.
    # Identifier dimensions are admitted only for the watchlists this build evaluated (armed now).
    from miserver import telemetry

    telemetry.observe(results, admitted_ids={a.watchlist_id for a in watch.armed})
    return results
