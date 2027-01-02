"""Armed probes, and the per-request context that scores them (FR-24.5, FR-24.6, FR-24.10).

## One scoring path, not two

The live path collects per-token scores and calls `combine()` at the end — the same function the
parity engine calls. `OnlineRule` exists and is proven equal to `combine` on every streamable rule,
but it is **not** what serves a request. Using the online form live and the batch form for parity
would be two implementations of one definition, and parity would be verifying the wrong one.

The cost is holding the per-token scores for the request: a 4k context across the 8-probe limit is
about 128 KB, as float32 **tensors**. That is not a trade worth making for a drift risk.

## One hook per layer, and ONE host crossing per probe per REQUEST

The budget is `PROBE_MAX_OVERHEAD_MS_PER_PASS` (0.25 ms) — **per forward pass, not per request**,
because that is the unit the cost is incurred in. Measured 2026-09-30 on Llama-3.1-8B with one
probe, varying only `max_tokens`: 4 generated tokens cost 0.837 ms, 30 cost 3.425, 120 cost
11.223, while 2820 PROMPT tokens with 8 generated cost 1.94. Prefill scores the whole prompt in
one call and decode scores one token per call, so a prompt token is ~300x cheaper than a
generated one and the total is essentially the pass count times a constant. Judging the TOTAL
therefore means warning on long answers; the old 5 ms per-request threshold fired above roughly
50 generated tokens on any model.

The way the budget is met is that a forward pass costs the probe no host-side work proportional
to the tokens in it. The row crosses to the host
once, in `finish()`, where `_row` explains why it crosses at all rather than staying on the card.

Scores, attention logits and the scope mask are accumulated as **tensors on the activations' own
device**, one small tensor per pass, and `torch.cat` runs once per probe in `finish()`. What used
to happen instead — measured on the 3090 at 4096 tokens, per probe, with `nvidia-smi` idle:

    scores.tolist()                     0.051 ms   (D2H, then 4096 Python floats)
    [True] * 4096                       0.006 ms
    torch.tensor(py_scores)  in finish  0.133 ms
    torch.tensor(py_mask)    in finish  0.192 ms
    sorted(4096, key=...)    in finish  0.431 ms   <- the top-5 positions
                                        -------
                                        0.813 ms   per probe, x2 probes = 1.6 ms

against a 5 ms budget for the whole request, for bookkeeping around 0.42 ms of arithmetic. The
`sorted()` is the one that surprises: it is a Python sort over every scored position to keep five
of them, and it cost more than the matvec it was sorting.

A `.item()` or `.tolist()` per probe per token is what caused an earlier sensing regression here;
there is now no `.tolist()` on the pass path at all.

## The head follows the activations, and is resolved ONCE per request

`ProbeHead.to_device` builds a new head every call, so calling it inside `token_scores` re-uploaded
`weight`, `mean` and `std` to the card **on every forward pass** — 0.035 ms per probe per pass,
which over a 192-token completion with two probes is 13 ms of pure re-upload, more than twice the
whole budget. The context resolves the device head once and keeps it.

## The request slot

`current_request()` is a single slot, not a map. Serial execution guarantees it is safe:
`MAX_CONCURRENT_REQUESTS` is 1 and `PROBE_FORCE_SERIAL` keeps continuous batching off while
anything is armed. A second concurrent `begin` raises rather than overwriting, because silently
replacing the slot would attribute one request's activations to another's verdict.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch

from miserver.ml.probe_architectures import ProbeHeadLike
from miserver.ml.probe_head import combine
from miserver.ml.probe_hooker import is_single_row
from miserver.services.probe_scope import (
    TEMPLATE_PREFIX_WINDOWS,
    scored_mask,
    window_is_calibrated,
    window_weights_trained,
)
from miserver.services.probe_scope import window as scope_window
from miserver.services.resident_identity import ServedWeights

logger = logging.getLogger(__name__)

#: How many of the highest-scoring positions an event records.
TOP_POSITIONS = 5

#: Verdicts produced while a LoRA adapter is applied are provisional (addendum D-14). A probe was
#: fitted on the base's residual stream; with an adapter applied it reads the adapted residual —
#: still reported, still firing, but not the distribution its bar was cut on. One switch, so the
#: operator's answer to 033 OQ-3 flips one value.
ADAPTER_MAKES_PROBES_PROVISIONAL = True


@dataclass(frozen=True)
class ServedContext:
    """What serves this request, read once when its probe context opens (D-14, 043 FR-043.2)."""

    name: Optional[str]
    adapter_applied: bool
    #: 043 FR-043.1: whether the resident weights are the base the probes were fitted on.
    weights: ServedWeights


def _served_context() -> ServedContext:
    """The served name, whether an adapter is applied, and the weights fact, read once per context.

    Read when the context is built — inside the request's admission slot — because an adapter
    changes only under a serving pause that holds that same slot, and so do a commit (the barrier's
    quiesce drains the slot) and a load (the chokepoints replace the base under it). So none of the
    three answers can move while the request runs.
    """
    from miserver.services.adapter_service import applied_adapter_name
    from miserver.services.resident_identity import served_name, served_weights

    return ServedContext(
        name=served_name(),
        adapter_applied=applied_adapter_name() is not None,
        weights=served_weights(),
    )


#: The last weights fact a context saw, for the transition log only (ID43-4). Compared under no
#: lock: a lost race writes the line twice, which is harmless.
_LAST_WEIGHTS: Optional[ServedWeights] = None


def _note_weights_transition(weights: ServedWeights) -> None:
    """One `served_weights_differ` / `served_weights_base` line when the fact changes (FTDD §11).

    The served name is logged only at debug: it can come from a foreign manifest.
    """
    global _LAST_WEIGHTS
    if weights == _LAST_WEIGHTS:
        return
    _LAST_WEIGHTS = weights
    logger.info(
        "served_weights_differ origin=%s commits_since_load=%s"
        if weights.differs_from_base
        else "served_weights_base origin=%s commits_since_load=%s",
        weights.origin,
        weights.commits_since_load,
    )
    logger.debug("served_weights_name name=%r", weights.name)


def _row(parts: list[torch.Tensor]) -> torch.Tensor:
    """The per-pass tensors as one row, ON THE HOST.

    A prefill-only request has exactly one part, and `torch.cat` on a single tensor COPIES it,
    so the common case skips the cat.

    ⚠ **AND THE ROW COMES BACK TO THE HOST HERE, ONCE PER PROBE PER REQUEST**, which is the only
    device-to-host transfer left on the probe path: 16 kB of scores and 4 kB of mask at 4k tokens,
    against the 33.6 MB per forward pass this module used to copy.

    It is not an oversight that it is not left on the card. `combine()` is the function the parity
    gate calls, and the parity gate scores its test vectors on the **host**. A reduction over 4k
    float32 values does not associate the same way on both, so leaving the row on the card makes
    serving and parity the same CODE over different arithmetic — a weaker form of the two
    implementations this module's docstring exists to prevent. Measured: the `mean` over a
    4160-token row differed by **4.8e-07** between the two, deterministic and reproducible across
    rounds. That is four orders inside the 1e-3 parity tolerance and it is still a number nobody
    asked for, bought back for about 0.05 ms per probe per request.
    """
    row = parts[0] if len(parts) == 1 else torch.cat(parts)
    return row if row.device.type == "cpu" else row.cpu()


@dataclass(frozen=True)
class ExecutionFacts:
    """How a request was served, stated by the path that opened its probe context (FR-38.6).

    `engine`: `transformers`, `llamacpp` or `cbm`. `mode`: `serial`, `batched`,
    `continuous_batching` or `speculative`. Every `_probe_begin*` call site passes its own; the
    paths guard (`test_probe_paths_discovered.py`) drives each one and reads the mode back.
    """

    engine: str = "transformers"
    mode: str = "serial"


#: How `POST /api/probes/score` (and a Batch `probe` row) runs: one transformers forward per
#: input, serially. Its results and its `millm.probe_score` span both state it (12.5a F2).
STATELESS_EXECUTION = ExecutionFacts("transformers", "serial")


@dataclass(frozen=True)
class DecisionFacts:
    """Which decision judged a result (FR-38.7): the digest of the definition's `decision` block,
    miWorkbench's revision of it when stated, and the calibration it was cut from."""

    decision_digest: Optional[str] = None
    decision_revision: Optional[int] = None
    calibration_id: Optional[str] = None
    target_fpr: Optional[float] = None


@dataclass(frozen=True)
class ProbeDescriptor:
    """Everything a result says about its detector, resolved ONCE at arm time (D38.18).

    ⚠ NO SURFACE READS THE PROBE ROW AT REQUEST TIME. The builder reads this object, so a result
    describes the detector and the bar that were ARMED — the same rule `threshold_revision`
    already follows. A re-cut replaces `decision` through `dataclasses.replace` on the live
    `ArmedProbe` (`probe_recalibration`), so `threshold_revision` and `decision_digest` move
    together, or not at all.
    """

    behaviour_key: Optional[str] = None
    behaviour_version: Optional[int] = None
    detector_digest: Optional[str] = None
    detector_digest_source: str = "unknown"
    identity_algorithm: Optional[str] = None
    definition_schema: str = "mistudio.probe-definition/v1"
    hook: str = "unknown"
    basis: str = "unknown"
    target: str = "unknown"
    score_semantics: str = "raw_margin"
    template_sha256: Optional[str] = None
    model_revision: Optional[str] = None
    precision: Optional[str] = None
    parity_status: str = "unknown"
    decision: DecisionFacts = field(default_factory=DecisionFacts)


@dataclass(frozen=True)
class ArmedProbe:
    """Everything needed to score one probe, resolved once at arm time."""

    probe_id: str
    name: str
    #: 055: any registered head (`probe_architectures.ProbeHeadLike`): a `ProbeHead` or an `MlpProbeHead`.
    head: ProbeHeadLike
    rule: str
    scope: str
    layer: int
    rung: int
    rung_language: str
    threshold: Optional[float] = None
    rule_params: dict[str, Any] = field(default_factory=dict)
    #: For a k-sparse probe: maps (tokens, d_model) -> (tokens, k). `None` for a dense probe.
    encoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    #: WHICH WINDOWS THIS PROBE REPORTS — chosen at arm time, empty meaning "just my own scope".
    #:
    #: ⚠ THIS IS NOT THE PROBE'S SCOPE AND MUST NEVER BE CONFUSED WITH IT. `scope` is the probe's
    #: IDENTITY: what it was trained on, what its threshold was cut under, and the only thing
    #: parity can verify. `windows` is a reporting choice: the same weights read over a different
    #: slice of the same request, for an operator who wants the user's half and the model's half
    #: separately rather than averaged together.
    #:
    #: Scoring a second window costs no forward pass and no matvec — `observe` already stores
    #: every position's score UNMASKED, and the window is applied in `combine`.
    windows: tuple[str, ...] = ()
    #: `{window: threshold}` where the producer calibrated that window's own negatives. A window
    #: present here has a bar cut from the distribution it is judged against — the difference
    #: between a rate and a ranking. That retires ONE reason to be provisional; `response` stays
    #: provisional anyway, because its weights never saw a reply (`window_weights_trained`).
    window_thresholds: dict[str, float] = field(default_factory=dict)
    #: A threshold per ABSOLUTE token-length band, contiguous from 0 with an open-ended last
    #: band. Empty when the producer did not calibrate per length, which is every document
    #: written before 2026-10-02 — the runtime then uses the single threshold, exactly as before.
    length_bands: list[dict[str, Any]] = field(default_factory=list)
    #: `{window: bands}` — a window's OWN length bands (`decision.windows[w].length_bands`,
    #: 2026-10-04), cut from that window's negatives. They refine that window's own bar and take
    #: precedence over `length_bands`, which describe the probe's own scope.
    window_length_bands: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: WHICH CUT OF THE BAR THIS ARMED PROBE IS JUDGING AGAINST.
    #:
    #: ⚠ READ FROM HERE, NEVER FROM THE ROW, ON EVERY VERDICT. A bar can now be re-cut while the
    #: probe is armed, and the write order is row-then-registry: between the two, the row says
    #: revision N+1 while this object is still judging at N. A verdict stamped from the row would
    #: carry the number that is WRONG in exactly the case this field exists to expose. It is also
    #: what makes a failed registry refresh visible rather than silent.
    threshold_revision: int = 1
    #: What this probe costs per pass on its layer's device, measured at arm (Feature 37, gate 5).
    #: `None` for a probe armed without a measurement (tests, parity contexts). Never trusted across
    #: a model reload: an unload disarms every probe.
    cost: Optional[Any] = None
    #: What every result of this probe says about its detector and decision (038, D38.18).
    #: After `cost` so existing positional and keyword constructions keep working; `None` for a
    #: probe built without one (tests, capacity measurement), whose results then read `unknown`.
    descriptor: Optional[ProbeDescriptor] = None
    #: G38 (2026-11-08): `aggregation.skip_template_prefix`. True leaves positions `[0, P)` — the
    #: chat template's fixed prefix, P from `probe_turns.template_prefix_length` — out of the
    #: `all`, `prompt` and `last_user` windows, exactly as miWorkbench trained and calibrated it. False
    #: (every document written before G38) is served exactly as before. Last, for the same reason as
    #: `descriptor`.
    skip_template_prefix: bool = False


def threshold_for_length(
    bands: Sequence[dict[str, Any]], n_tokens: int, fallback: float | None
) -> float | None:
    """The bar a verdict over `n_tokens` scored tokens is judged against.

    ⚠ THE ONE PLACE THIS LOOKUP LIVES, so arming, scoring and parity cannot disagree about
    which band a length falls in. miWorkbench has the same function over the same table; a second
    interpretation of the boundaries would be a silent cross-repo disagreement about what a
    verdict means.

    Falls back to the probe's single threshold when there is no table — which is both the
    pre-2026-10-02 behaviour and the correct answer for a producer that did not calibrate per
    length.
    """
    for band in bands or ():
        lo = int(band.get("min_tokens") or 0)
        hi = band.get("max_tokens")
        if n_tokens >= lo and (hi is None or n_tokens <= int(hi)):
            value = band.get("threshold")
            return float(value) if value is not None else fallback
    return fallback


@dataclass
class Verdict:
    """What one probe concluded about one request."""

    probe_id: str
    name: str
    rung: int
    rung_language: str
    scored: bool
    score: Optional[float] = None
    threshold: Optional[float] = None
    #: ⚠ `None` means the probe has SAID NOTHING — either it was not scored, or no threshold was
    #: placed so it ranks without deciding. It is not `False`.
    fires: Optional[bool] = None
    not_scored_reason: Optional[str] = None
    n_scored_tokens: int = 0
    top_positions: list[int] = field(default_factory=list)
    #: WHICH WINDOW THIS VERDICT READ. Without it nothing downstream can tell two verdicts from
    #: one probe apart — not the header, which keys on `name`; not the event row, which shows the
    #: probe's name; not `contexts_for`, which keyed by `probe_id` alone and would have given both
    #: verdicts the same context text.
    window: str = "all"
    #: Either the bar was cut for another window (this one has none of its own), or the weights
    #: were never fitted on the tokens this window reads (`window_weights_trained`). The number is
    #: still reported and still fires, by operator decision — but every surface it reaches must
    #: say so, or a reader takes an untrained window's alert for a measured one.
    provisional: bool = False
    #: WHICH CUT OF THE BAR JUDGED THIS. Two verdicts under different bars are distinguishable by
    #: `threshold` alone only while the two cuts land on different numbers — and a reader who sees
    #: `provisional` vanish between two events cannot otherwise tell whether a window gained its
    #: own bar or never needed one. The revision answers both, and it is the key into the probe's
    #: `threshold_history`.
    threshold_revision: int = 1
    #: THE MODEL THAT PRODUCED THE RESIDUAL THIS VERDICT READ: the served name (the adapter's own
    #: name while one is applied, D-14). Additive; `None` = not recorded. With an adapter applied
    #: the verdict is also `provisional`, and this field is the reason a reader can see.
    served_model: Optional[str] = None


class ProbeRequestContext:
    """One request, as every armed probe sees it."""

    def __init__(
        self,
        request_id: str,
        probes: list[ArmedProbe],
        *,
        collect_flip_risk: bool = False,
    ) -> None:
        self.request_id = request_id
        self.probes = probes
        #: ⚠ **OFF FOR EVERY SERVED REQUEST, ON FOR PARITY ONLY.** `flip_risk` re-derives the
        #: pre-activations, which roughly doubles a k-sparse probe's encode cost — affordable
        #: sixteen times before arming, not on the hot path with a 5 ms budget. It is a
        #: constructor argument rather than a setting so that nothing can turn it on globally.
        self.collect_flip_risk = collect_flip_risk
        #: Milliseconds this request has spent doing PROBE work — the scoring in `observe` plus
        #: the rules in `finish`. Reported by `GET /api/probes/status` and compared against
        #: `PROBE_MAX_OVERHEAD_MS` (FR-24.14, SC-4).
        #:
        #: ⚠ It was declared here and written by NOTHING, so `last_request_overhead_ms` was
        #: `null` for every request ever served, the above-threshold warning could never fire,
        #: and SC-4 was unmeasurable from the product itself. Found on the node, by measuring.
        self._overhead_resolved_ms = 0.0
        #: (start event, end event, host ms) per CUDA pass, resolved when `overhead_ms` is read.
        self._pending_timing: list[tuple[Any, Any, float]] = []
        #: (n_tokens, device) -> the all-true window, reused across passes (never written to).
        self._all_windows: dict[tuple[int, str], torch.Tensor] = {}
        #: How many forward passes did probe work. THE DENOMINATOR OF THE BUDGET: the cost is
        #: per-call dispatch, so a 120-token completion pays it 121 times (one prefill, 120
        #: decode steps) while a 2820-token prompt pays it once. Reported per pass by
        #: `GET /api/probes/status` and compared against `PROBE_MAX_OVERHEAD_MS_PER_PASS`.
        self.n_passes = 0
        #: The layer whose observation counts a forward pass: the lowest one any probe reads.
        self._pass_layer: Optional[int] = min((p.layer for p in probes), default=None)
        self._not_scored_reason: Optional[str] = None
        #: probe_id -> one (n_tokens,) float32 score tensor PER FORWARD PASS, in arrival order.
        #: Tensors, not floats: see the module docstring. `finish()` cats them once.
        self._scores: dict[str, list[torch.Tensor]] = {p.probe_id: [] for p in probes}
        #: probe_id -> the same, for per-token attention logits, for the `attention` rule only.
        self._logits: dict[str, list[torch.Tensor]] = {p.probe_id: [] for p in probes}
        #: probe_id -> per-token "this position's gate is not reproducible", parity only.
        #: A Python list and not a tensor, deliberately: it is collected only when
        #: `collect_flip_risk` is set, which is never on a served request, so it is not on the
        #: path the 5 ms budget covers.
        self._flip_risk: dict[str, list[bool]] = {p.probe_id: [] for p in probes}
        #: probe_id -> one (n_tokens,) bool scope window per pass.
        self._mask: dict[str, list[torch.Tensor]] = {p.probe_id: [] for p in probes}
        #: probe_id -> that probe's head, already on the activations' device. Resolved on the
        #: first pass and reused, because `to_device` copies every weight when it is called.
        self._heads: dict[str, ProbeHeadLike] = {}
        #: layer -> positions that layer has seen. ⚠ PER LAYER, NOT PER REQUEST (2027-01-01): the hook
        #: fires once per hooked layer, so one shared counter put every layer above the lowest one
        #: whole pass ahead, and a probe there scored the template prefix it must skip.
        self._positions: dict[int, int] = {}
        #: Where the prompt ends, so `prompt`/`response` scopes can be honoured.
        #:
        #: ⚠ SET EXPLICITLY BY THE CALLER, NOT INFERRED FROM THE FIRST PASS. Taking the prefill
        #: length would be right for an ordinary generation and silently wrong under chunked
        #: prefill or speculative decoding — and the failure is a probe scoring the model's own
        #: output under the name of the user's prompt, which is the exact confusion the role
        #: mask exists to prevent. `None` means nobody said, and a non-`all` probe then reports
        #: `prompt_boundary_unknown` rather than guessing.
        self._n_prompt_tokens: Optional[int] = None
        #: Where the newest user message sits, `(start, end)` in served positions, and why not
        #: when it cannot be resolved (`probe_turns.last_user_token_span`). `None` with no reason
        #: means nobody said — the `last_user` window then reports that rather than guessing.
        self._last_user_span: Optional[tuple[int, int]] = None
        self._last_user_reason: Optional[str] = None
        #: G38: P, the request's template-prefix length in served positions, stated by whoever
        #: tokenized the input (`set_template_prefix`). `None` = nobody said: a probe that skips the
        #: prefix then reports `template_prefix_unknown` on the windows that contain it rather than
        #: scoring positions it was never calibrated over. Probes that do not skip never read it.
        self._template_prefix: Optional[int] = None
        #: The served ids' special-token positions (host bool; the tokenizer's `all_special_ids`): the prompt's at
        #: tokenization, then prompt + generated at `_probe_finish` (`set_special_positions`). An armed J-Lens watchlist leaves them out of
        #: every window it averages, as miWorkbench calibrates its thresholds; probes do not read it. `None` = nobody
        #: said (no watchlist armed, or the ids could not be read): the windows then keep every position.
        self._special_positions: Optional[torch.Tensor] = None
        #: Which model this request is served by, and whether an adapter is applied (D-14).
        served = _served_context()
        self.served_model, self.adapter_applied = served.name, served.adapter_applied
        #: 043 FR-043.2: whether the resident weights are the base the probes were fitted on.
        self.served_weights: ServedWeights = served.weights
        _note_weights_transition(served.weights)
        #: The request's trace reference, captured ONCE when the context opens
        #: (`InferenceService._attach_probe_meta`, FR-38.14). `None` = no trace.
        self.trace: Any = None
        #: How this request was served (FR-38.6), stated by the path that opened the context.
        self.execution: ExecutionFacts = ExecutionFacts()
        #: Why the request did not finish (`client_disconnected`, `cancelled`, `generation_error`,
        #: `generation_thread_hung`), or `None`. Set by a streaming path's `finally` when
        #: `_probe_finish` never ran (FR-38.9): its results are then `partial` or `unavailable`,
        #: never `final`.
        self.interrupted: Optional[str] = None
        #: The finalized `mi.probe.result/v1` objects, set by `_probe_finish` (one per verdict).
        self.results: Optional[list[Any]] = None
        #: 047 (IC-047-5): the armed watchlists' side of this request (`jlens_watch_runtime.JLensWatchContext`), set
        #: by whoever opens the context; `None` when no watchlist is armed.
        self.watch: Any = None

    def set_last_user_span(
        self, span: Optional[tuple[int, int]], reason: Optional[str] = None
    ) -> None:
        """Record the `last_user` window's span, or why there is none."""
        self._last_user_span = (int(span[0]), int(span[1])) if span else None
        self._last_user_reason = None if span else (reason or "last_user_span_unknown")

    @property
    def last_user_span(self) -> Optional[tuple[int, int]]:
        return self._last_user_span

    def set_template_prefix(self, n_prefix_tokens: Optional[int]) -> None:
        """Record P, the template-prefix length of this request's served ids (G38), or `None`."""
        self._template_prefix = None if n_prefix_tokens is None else max(0, int(n_prefix_tokens))

    def set_special_positions(self, positions: Optional[torch.Tensor]) -> None:
        """Record which served prompt positions hold a special token (host bool), or `None`."""
        self._special_positions = None if positions is None else torch.as_tensor(positions, dtype=torch.bool).cpu()

    @property
    def special_positions(self) -> Optional[torch.Tensor]:
        return self._special_positions

    @property
    def template_prefix(self) -> Optional[int]:
        return self._template_prefix

    def skipped_prefix(self, probe: "ArmedProbe") -> int:
        """The positions THIS probe leaves out of its prefix-holding windows: P when it skips the
        template prefix and P is known, else 0 (an unknown P is refused per window, in `finish`)."""
        if not probe.skip_template_prefix or self._template_prefix is None:
            return 0
        return self._template_prefix

    @property
    def prompt_length(self) -> Optional[int]:
        """The request's prompt length once known, else None — the window boundary."""
        return self._n_prompt_tokens

    def set_prompt_length(self, n_prompt_tokens: int) -> None:
        """Record where the prompt ends. Idempotent; a conflicting second call is refused.

        A second, different value means two callers disagree about the boundary, and scoring
        under either would be a guess. Refusing is the honest outcome — the verdict says why.
        """
        n = int(n_prompt_tokens)
        # ⚠ CODES, NOT TEXT (FR-38.5): the numbers go to the local log. A reason is a contract
        # value read by every surface; the detail is for whoever reads this process's log.
        if n < 0:
            logger.warning("probe_prompt_boundary_invalid id=%s n=%s", self.request_id, n)
            self.mark_not_scored("prompt_boundary_invalid")
            return
        if self._n_prompt_tokens is not None and self._n_prompt_tokens != n:
            logger.warning(
                "probe_prompt_boundary_conflict id=%s first=%s then=%s",
                self.request_id, self._n_prompt_tokens, n,
            )
            self.mark_not_scored("prompt_boundary_conflict")
            return
        self._n_prompt_tokens = n

    @property
    def not_scored_reason(self) -> Optional[str]:
        return self._not_scored_reason

    def mark_not_scored(self, reason: str) -> None:
        """Record why this request cannot be scored.

        ⚠ The FIRST reason wins. A request that hit speculative decoding and then also batched is
        most usefully described by what happened first; overwriting would report the last symptom
        rather than the cause.
        """
        if self._not_scored_reason is None:
            self._not_scored_reason = reason
            logger.debug("probe_request_not_scored id=%s reason=%s", self.request_id, reason)

    def observe(self, layer: int, hidden: torch.Tensor, mask: Optional[list[bool]] = None) -> None:
        """Score one forward pass's hidden states for every probe on `layer`.

        `mask` is per-position over this pass. `None` means every position in the pass is scored,
        which is what `scope="all"` produces.
        """
        if self._not_scored_reason is not None:
            return
        if not is_single_row(hidden):
            self.mark_not_scored("batched_request")
            return

        here = [p for p in self.probes if p.layer == layer]
        if not here:
            return

        # Counted where the work is DONE, after both early returns — a pass that scored nothing
        # must not dilute the per-pass figure, or the budget flatters itself on a probe that is
        # armed for another layer.
        #
        # ⚠ ONCE PER FORWARD PASS, NOT ONCE PER HOOKED LAYER (037 hardware record, 2026-10-21). The
        # hook fires on every layer that carries a probe, so counting here on each call divided the
        # request's cost by (passes × layers): eight probes spread over five layers reported a
        # fifth of their real per-pass cost (0.155 against 0.775 ms on the 3090), and the
        # per-pass warning could not fire. A forward pass visits the lowest hooked layer exactly
        # once, so that layer is the one that counts.
        if layer == self._pass_layer:
            self.n_passes += 1

        # ⚠ TIMED WITH CUDA EVENTS, NEVER A HOST SYNCHRONISE (024 10.4, 2026-10-17).
        #
        # The hook fires DURING the forward pass. Two earlier timers got that wrong in opposite
        # directions: a bare clock charged the model's in-flight kernels to the probe (116 ms
        # reported for 11.2 ms real), and the fix — `torch.cuda.synchronize()` before and after —
        # made the number honest by STALLING THE FORWARD twice per pass: measured on the RTX 3090
        # (LFM2.5-1.2B, L11, 68 tokens) the same arithmetic added 0.204 ms per token with the
        # syncs and 0.002 ms without. The measurement was 99% of the cost it measured.
        #
        # Now: an event recorded on the stream before and after the probe's kernels brackets
        # EXACTLY them in stream order (nothing of the model's lies between), and the host
        # enqueue time is taken without waiting. Both are resolved later, off the hot path, when
        # `overhead_ms` is read (after `finish()`); see `_resolve_pending_timing`.
        events = None
        if hidden.is_cuda:
            stream = torch.cuda.current_stream(hidden.device)
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record(stream)
        started = time.perf_counter()

        # ⚠ **SCORED WHERE THE TENSOR ALREADY IS, AND ONLY THE SCORES COME BACK.**
        #
        # This used to be `hidden[0].detach().to(torch.float32).cpu()` — the whole residual
        # upcast to float32 and copied to the host, then scored there. At 4k tokens and
        # d_model 2048 that is **33.6 MB per forward pass** and the arithmetic then runs
        # single-threaded on the CPU: measured at **25-37 ms for two probes**, against SC-4's
        # 5 ms budget. The comment above it read "THE ONE DEVICE-TO-HOST COPY", which was
        # true and was not the point — one copy of 33.6 MB is the cost.
        #
        # Now the heads follow the tensor's device, the matvec runs there, and what crosses
        # to the host is the (T,) score vector: **16 kB instead of 33.6 MB**, a 2000x
        # reduction, with the arithmetic bit-identical (`ProbeHead.token_scores` explains why
        # the tempting fold and the fp16 matvec were both rejected).
        #
        # `.detach()` still, and no `.cpu()`: a `.cpu()` here would undo the whole thing.
        row = hidden[0].detach()
        n_tokens = row.shape[0]
        position = self._positions.get(layer, 0)
        # ⚠ CAST ONCE PER PASS, SHARED (024 10.4, 2026-10-17). The dense head scores in float32
        # and the SAE slice encodes in its own (float32) dtype, and each cast the bf16 row itself:
        # two identical kernels per pass on a launch-bound decode. The same cast, done once, gives
        # both consumers the values they computed before, bit for bit; their own `.to()` is then
        # a no-op. Parity's `flip_risk` still reads `row`, unchanged.
        row32 = row if row.dtype == torch.float32 else row.to(torch.float32)

        # The scope window for THIS pass, built once and shared by every probe on this layer —
        # it depends on the position and the length, not on the probe. As a tensor on the
        # activations' device, because `combine()` masks against the scores and a CPU mask would
        # drag the scores back off the card.
        #
        # `scope_window` still owns the padding rule (short mask pads CLOSED), so there is one
        # definition of it and not two. When `mask` is None — which is every request the runtime
        # serves today, `scope="all"` — there is no Python list at all.
        #
        # ⚠ PER SCOPE, NOT ONCE PER PASS. This built a single window and shared it across every
        # probe on the layer, which is correct only while they all agree — and scope is a
        # per-probe field. Two probes on one layer with different scopes would both have read
        # the first one's window. Cached by scope within the pass, because probes usually do
        # agree and `scored_mask` should not be rebuilt per probe.
        windows: dict[tuple[str, int], torch.Tensor] = {}

        def window_for(scope: str, skip: int = 0) -> Optional[torch.Tensor]:
            # Keyed by (scope, P skipped): two probes on one layer, one skipping the template
            # prefix and one not, read different windows (G38).
            if (scope, skip) in windows:
                return windows[(scope, skip)]
            # A skipping `all` probe needs a built window only while this pass still overlaps the
            # prefix; once `position >= skip` (every decode pass after the prefill) every position
            # is scored, and the cached all-true tensor serves it — no O(position) list per token.
            if scope == "all" and mask is None and (not skip or position >= skip):
                # Read-only, so one tensor per (length, device) serves every decode pass of the
                # request instead of a fresh fill each time (024 10.4).
                key = (n_tokens, str(row.device))
                built = self._all_windows.get(key)
                if built is None:
                    built = torch.ones(n_tokens, dtype=torch.bool, device=row.device)
                    self._all_windows[key] = built
            else:
                spec = mask
                if spec is not None and skip and scope in TEMPLATE_PREFIX_WINDOWS:
                    spec = [keep and position >= skip for position, keep in enumerate(spec)]
                elif spec is None and scope == "all":
                    # `all` needs no prompt boundary: every position seen so far, less the prefix.
                    spec = scored_mask(
                        scope="all", n_prompt_tokens=position + n_tokens, skip_prefix=skip,
                    )
                if spec is None:
                    if self._n_prompt_tokens is None:
                        return None
                    # `scored_mask` is the DEFINITION of which positions a scope admits, and it
                    # is called here so there is one of them rather than a second arithmetic
                    # copy that can drift. `n_generated` counts only as far as this pass, which
                    # is all that is needed: positions beyond it are not being scored yet.
                    generated = max(0, position + n_tokens - self._n_prompt_tokens)
                    spec = scored_mask(
                        scope=scope,
                        n_prompt_tokens=self._n_prompt_tokens,
                        n_generated=generated,
                        skip_prefix=skip,
                    )
                built = torch.as_tensor(
                    scope_window(spec, position, n_tokens),
                    dtype=torch.bool,
                    device=row.device,
                )
            windows[(scope, skip)] = built
            return built

        for probe in here:
            window = window_for(probe.scope, self.skipped_prefix(probe))
            if window is None:
                self.mark_not_scored("prompt_boundary_unknown")
                return
            try:
                # ⚠ THE ENCODER IS INSIDE THE TRY. It was outside, so a k-sparse probe whose
                # encode raised propagated to the hook — which swallows callback exceptions by
                # design, because a probe must never break generation. The request then had no
                # scores at all, and `finish()` reported `no_scored_tokens`, which means "the
                # probe never looked", not "the probe broke". On hardware that turned a
                # one-line configuration error into sixteen vectors of a misleading reason,
                # with the real traceback only in the worker log.
                basis = probe.encoder(row32) if probe.encoder is not None else row32
            except Exception as exc:  # noqa: BLE001 - reported, never raised at the hook
                # ⚠ THE EXCEPTION TEXT STAYS IN THIS LOG LINE (FR-38.5, D38.32). It used to ride in
                # the reason, cut at 200 characters, into a `String(64)` column: on PostgreSQL the
                # whole insert failed and every event of the request was lost, and the same text
                # reached every client in the verdict header.
                logger.error("probe_encode_failed id=%s error=%s", probe.probe_id, exc)
                self.mark_not_scored("encoder_failed")
                return
            # The head, on the activations' device, resolved ONCE per request rather than on
            # every pass. `to_device` builds a new head and copies `weight`, `mean` and `std`
            # each time it is called, so calling it per pass re-uploaded them per pass.
            head = self._heads.get(probe.probe_id)
            # 055 FTID §3.5: keyed on `head.device`, which every head serves (an MLP has no `.weight`).
            if head is None or head.device != basis.device:
                head = probe.head.to_device(basis.device)
                self._heads[probe.probe_id] = head
            try:
                scores = head.token_scores(basis)
            except ValueError as exc:
                # A width mismatch here means arming let through a probe that cannot read this
                # model. Refusing the request is right; scoring it would be scoring noise.
                logger.error("probe_score_failed id=%s error=%s", probe.probe_id, exc)
                self.mark_not_scored("head_mismatch")
                return
            # ⚠ APPEND THE TENSOR. `.tolist()` here was 4096 Python floats per probe per pass,
            # which `finish()` then rebuilt into the tensor it needed anyway.
            self._scores[probe.probe_id].append(scores)
            if self.collect_flip_risk:
                # ⚠ A probe whose encoder cannot say (a dense probe, a relu basis, an injected
                # test double) records False, meaning "nothing here is unreproducible" — NEVER
                # True. Defaulting to True would set positions aside on no evidence, which is
                # exactly how a gate stops gating.
                risk = getattr(probe.encoder, "flip_risk", None)
                self._flip_risk[probe.probe_id].extend(
                    risk(row).tolist() if risk is not None else [False] * n_tokens
                )
            if probe.rule == "attention":
                self._logits[probe.probe_id].append(head.attention_logits(basis))
            self._mask[probe.probe_id].append(window)

        self._positions[layer] = position + n_tokens

        # The host clock alone would time only the ENQUEUE (the work above is asynchronous); the
        # end event closes the GPU side. Nothing here waits.
        host_ms = (time.perf_counter() - started) * 1000.0
        if events is None:
            self._overhead_resolved_ms += host_ms   # CPU: the clock saw the whole cost
        else:
            events[1].record(stream)
            self._pending_timing.append((events[0], events[1], host_ms))

    @property
    def overhead_ms(self) -> float:
        """Milliseconds of PROBE work this request: per CUDA pass the larger of (a) the GPU time
        between the pass's two events — exactly the probe's kernels, in stream order — and (b) the
        host time spent issuing them; plus `finish()`'s rule time. A launch-bound decode pays
        (b), a GPU-bound pass pays (a); summing them would double-count work that overlaps.

        Reading it resolves the pending events, which waits for them: read it only once the
        request's forwards are done (`_probe_record` reads it after `finish()`)."""
        self._resolve_pending_timing()
        return self._overhead_resolved_ms

    @overhead_ms.setter
    def overhead_ms(self, value: float) -> None:
        self._resolve_pending_timing()
        self._overhead_resolved_ms = float(value)

    def _resolve_pending_timing(self) -> None:
        pending, self._pending_timing = self._pending_timing, []
        for start, end, host_ms in pending:
            end.synchronize()
            self._overhead_resolved_ms += max(host_ms, float(start.elapsed_time(end)))

    def token_scores_for(self, probe_id: str) -> list[float]:
        """The scores at the positions that were actually SCORED, in order.

        Masked-out positions are omitted rather than zeroed, because that is the shape miWorkbench
        records in a test vector — `forward_scores` returns the kept scores, not the full row —
        and parity compares against exactly that.

        This is the ONLY place per-token scores become Python floats, and it is called by the
        parity gate at arm time, never by a served request.
        """
        score_parts = self._scores.get(probe_id) or []
        mask_parts = self._mask.get(probe_id) or []
        if not score_parts or not mask_parts:
            return []
        return _row(score_parts)[_row(mask_parts)].tolist()

    def flip_risk_for(self, probe_id: str) -> list[bool]:
        """Per SCORED position, whether a step gate could have resolved the other way.

        Aligned with `token_scores_for` — the same positions, in the same order — so the parity
        engine can pair them without re-deriving the scope mask. Empty when the collector was
        off, which callers must read as "unknown", not as "nothing at risk".

        ⚠ `_mask` holds ONE TENSOR PER FORWARD PASS, not one bool per token — so the scope has to
        be flattened through `_row` before it can be zipped against a per-token list. Zipping the
        parts directly pairs the first token's risk with a whole pass's window, which is a
        length-of-passes answer that a multi-element tensor then raises on.
        """
        risk = self._flip_risk.get(probe_id) or []
        mask_parts = self._mask.get(probe_id) or []
        if not risk or not mask_parts:
            return []
        return [value for value, keep in zip(risk, _row(mask_parts).tolist()) if keep]

    def finish(self, interrupted: Optional[str] = None) -> list[Verdict]:
        """Combine each probe's scores into a verdict.

        Every armed probe produces a verdict, scored or not. A probe that is silent about a request
        is indistinguishable from one that is broken.

        `interrupted` (FR-38.9): the request did not finish. What was observed is still combined —
        a probe whose window resolves over observed passes becomes a `partial` result, any other
        an `unavailable` one (the builder decides; this records why). `finish()` with no argument
        is unchanged.
        """
        if interrupted is not None:
            self.interrupted = interrupted
        started = time.perf_counter()
        verdicts: list[Verdict] = []
        for probe in self.probes:
            # ⚠ ONE VERDICT PER (PROBE, WINDOW). The default is the probe's own scope, so a probe
            # armed without a window choice behaves exactly as before. Each extra window re-reads
            # scores that are ALREADY COMPUTED and already on the host — `observe` stores them
            # unmasked — so the cost is one mask and one `combine`, not another pass.
            for window in (probe.windows or (probe.scope,)):
                verdicts.append(self._verdict_for(probe, window))
        self.overhead_ms += (time.perf_counter() - started) * 1000.0
        return verdicts

    def _verdict_for(self, probe: ArmedProbe, window: str) -> Verdict:
        """One probe's verdict over one window."""
        # ⚠ A WINDOW'S OWN THRESHOLD RETIRES ONE OF ITS TWO PROVISIONAL REASONS. "Judged against a
        # bar cut for a different distribution" stops being true once miWorkbench has cut a bar from
        # THIS window's negatives. "The weights never saw these tokens" does not — see below.
        own = probe.window_thresholds.get(window)
        threshold = own if own is not None else probe.threshold
        base = dict(
            probe_id=probe.probe_id,
            name=probe.name,
            rung=probe.rung,
            rung_language=probe.rung_language,
            threshold=threshold,
            window=window,
            # Recorded per verdict rather than derived by a reader, because the reader is a
            # header, a socket payload, a DB row and a React component — four chances to forget.
            # ⚠ TWO REASONS, EITHER SUFFICIENT: the bar was cut for another window, or the weights
            # never saw the tokens this window reads. A window's own bar retires the first only.
            provisional=(
                (own is None and not window_is_calibrated(probe.scope, window))
                or not window_weights_trained(probe.scope, window)
                # A THIRD REASON (D-14): the probe reads an adapted residual it was never fitted on.
                or (ADAPTER_MAKES_PROBES_PROVISIONAL and self.adapter_applied)
                # ⚠ A FOURTH REASON (043 G1, FR-043.2): the resident weights are not the base this
                # probe was fitted on — a commit since load, a saved or a loaded checkpoint. Only a
                # plain reload of the base clears it (D43-2). No switch (D43-3).
                or self.served_weights.differs_from_base
            ),
            served_model=self.served_model,
            # From the ARMED probe, for the same reason and one more: the row can be a revision
            # ahead of this object while a re-cut is mid-flight.
            threshold_revision=probe.threshold_revision,
        )
        if self._not_scored_reason is not None:
            return Verdict(scored=False, not_scored_reason=self._not_scored_reason, **base)
        if (probe.skip_template_prefix and window in TEMPLATE_PREFIX_WINDOWS
                and self._template_prefix is None):
            # G38: this probe was trained and calibrated WITHOUT the template prefix, and nobody
            # stated where it ends on this request. Scoring the prefix in would read a floor the
            # bar was never cut over; this window says so instead (the others still score).
            return Verdict(scored=False, not_scored_reason="template_prefix_unknown", **base)

        score_parts = self._scores[probe.probe_id]
        mask_parts = self._mask[probe.probe_id]
        if not score_parts:
            # The probe never looked. Not an error and not a zero.
            return Verdict(scored=False, not_scored_reason="no_scored_tokens", **base)

        # One `cat` and one host crossing per probe per request, over one tensor per pass.
        score_row = _row(score_parts)
        mask_row = self._mask_for_window(probe, window, mask_parts, int(score_row.numel()))
        if mask_row is None and window == "last_user":
            return Verdict(
                scored=False,
                not_scored_reason=self._last_user_reason or "last_user_span_unknown",
                **base,
            )
        if mask_row is None:
            # ⚠ THIS WINDOW ONLY. The boundary-unknown path used to abort the WHOLE request via
            # `mark_not_scored`, so one probe's unresolvable window silenced every other probe's
            # verdict too. A window that cannot be resolved is one missing verdict, not a blind
            # request.
            return Verdict(scored=False, not_scored_reason="prompt_boundary_unknown", **base)
        #: Ascending positions that are in scope. Also the `no_scored_tokens` test and the
        #: `n_scored_tokens` count, so it replaces three separate walks over the mask.
        scored_index = mask_row.nonzero(as_tuple=True)[0]
        if scored_index.numel() == 0:
            # A mask that selects nothing is not a score of 0 — the probe never looked. A
            # `response` window on a request that generated nothing lands here, correctly.
            return Verdict(scored=False, not_scored_reason="no_scored_tokens", **base)

        # ⚠ REFINE THE BAR NOW THAT THE TOKEN COUNT IS KNOWN. The window/probe threshold chosen
        # above is the right fallback and the right value for every not-scored return, but a
        # probe's score drifts with how many tokens were scored, so one constant bar is
        # miscalibrated at every length but the one it was cut at. `n_scored_tokens` is the
        # count the producer calibrated against — the same `scored_index.numel()` recorded on
        # the verdict, not the raw sequence length.
        #
        # ⚠ ONLY OVER THE WINDOW THE BANDS WERE CUT FOR. miWorkbench cuts `length_bands` from the
        # negatives aggregated under the probe's own scope — the same pass as the global bar — so
        # they are quantiles of THAT window's distribution. Applied to every window they replaced
        # each window's own bar with one cut for different tokens: on 2026-10-03 an L16 response
        # verdict was judged at 12.35 against its own 24.20, and an L11 prompt verdict was
        # silenced at 37.75 against its own 14.69. Every other window keeps the bar chosen above.
        #
        # ⚠ AND ONLY FOR AN `all` PROBE WHEN THE WINDOW HAS ITS OWN BAR (review round 1). miWorkbench
        # exports its internal `user` scope as contract `prompt`, while the `prompt` WINDOW's bar
        # is cut under `input`; on such a probe the bands are `user` quantiles and must not replace
        # an `input` bar. Only under `all` is the window's own bar cut from the same pass as the
        # bands. (Non-`all` probes are refused at arm time today; this keeps the rule true anyway.)
        own_bands = probe.window_length_bands.get(window) if own is not None else None
        if own_bands:
            # ⚠ A WINDOW'S OWN BANDS FIRST (2026-10-04): cut from this window's negatives and
            # lengths, they are the only bands that describe what this window reads.
            threshold = threshold_for_length(own_bands, int(scored_index.numel()), threshold)
        elif window_is_calibrated(probe.scope, window) and (own is None or probe.scope == "all"):
            threshold = threshold_for_length(
                probe.length_bands, int(scored_index.numel()), threshold
            )

        score_tensor = score_row.unsqueeze(0)
        mask_tensor = mask_row.unsqueeze(0)
        logit_parts = self._logits[probe.probe_id]
        logit_tensor = _row(logit_parts).unsqueeze(0) if logit_parts else None
        params = {
            k: v for k, v in (probe.rule_params or {}).items() if k in ("tau", "window")
        }
        value = float(
            combine(
                probe.rule,
                score_tensor,
                mask=mask_tensor,
                attention_logits=logit_tensor,
                **params,
            ).item()
        )

            # ⚠ `stable=True` IS LOAD-BEARING, not tidiness. This replaced
            # `sorted(scored_positions, key=scores.__getitem__, reverse=True)`, and Python's sort
            # keeps equal elements in their original (ascending-position) order. `topk`, and an
            # unstable sort, break ties arbitrarily — so on a row with repeated scores the
            # reported positions would drift between runs on the same input, which is the kind of
            # difference nobody notices and nobody can reproduce. Measured at 0.431 ms per probe
            # as a Python sort at 4k tokens, against 0.42 ms for the matvec it was sorting.
        order = torch.sort(score_row[scored_index], descending=True, stable=True).indices
        top = scored_index[order[:TOP_POSITIONS]].tolist()
        return Verdict(
            scored=True,
            score=value,
            # ⚠ `None`, not `False`, when no threshold was placed: the probe ranks but
            # does not decide, and reporting `False` would be a verdict it never gave.
            #
            # A provisional window fires on this same threshold by operator decision
            # (2026-09-30). `base` carries `provisional=True` so the alert cannot be read as a
            # calibrated one.
            #
            # ⚠ `>=`, NOT `>`. The producer cuts the bar AT a negative's score and counts that
            # negative as admitted — its `realised_fpr` is computed with `>=`. With `>` this
            # runtime admits one negative fewer than the rate the definition states, and an input
            # landing exactly on the bar gets opposite verdicts here and in miWorkbench's offline
            # score. Was `>` until 2026-10-03.
            fires=None if threshold is None else value >= threshold,
            n_scored_tokens=int(scored_index.numel()),
            top_positions=top,
            # ⚠ OVERRIDE `base`'s THRESHOLD WITH THE ONE ACTUALLY USED. `base` was built before
            # the token count was known, so it still carries the window/probe bar. Reporting
            # that while having fired against a length-band bar would make every verdict's own
            # `threshold` field a quiet lie, and it is the field a reader checks the score
            # against. Dict order matters: this must come after `**base`.
            **{**base, "threshold": threshold},
        )

    def _mask_for_window(
        self, probe: ArmedProbe, window: str, mask_parts: list, n_total: int
    ) -> Optional[torch.Tensor]:
        """The per-position mask for one window, or `None` if it cannot be resolved.

        The probe's OWN scope reuses the per-pass windows `observe` recorded, so the existing
        single-window path is byte-for-byte what it was. Any other window is rebuilt from
        `scored_mask`, which is the one definition of a scope's positions — deriving it a second
        way here is how two arithmetic copies drift apart.
        """
        if window == probe.scope:
            return _row(mask_parts)
        return self.window_mask(window, n_total, skip=self.skipped_prefix(probe))

    def window_mask(self, window: str, n_total: int, *, skip: int = 0) -> Optional[torch.Tensor]:
        """The host-side `(n_total,)` bool mask of a named window over this request, or `None` when the window
        cannot be resolved (`window_unresolved_reason` says why).

        ⚠ THE ONE DEFINITION OF A NAMED WINDOW'S POSITIONS for every reader of the request: a probe's windows other
        than its own scope (`_mask_for_window`) and an armed watchlist's windows (047 `JLensWatchContext.finish`). A
        second derivation is how two arithmetic copies drift apart. Built on the HOST, so selecting a window's
        positions never waits on the card.
        """
        if window == "all":
            mask = torch.ones(n_total, dtype=torch.bool)
            mask[: min(skip, n_total)] = False
            return mask
        if window == "last_user":
            # The newest user message's span, as miWorkbench calibrated it. Never derived from the
            # prompt boundary: the prompt is every turn, which is what this window exists to avoid.
            if self._last_user_span is None:
                return None
            start, end = self._last_user_span
            mask = torch.zeros(n_total, dtype=torch.bool)
            # G38: a probe that skips the template prefix reads `[max(start, P), end)` — on a
            # single-turn request the newest user header sits inside the prefix.
            mask[max(0, start, skip): min(end, n_total)] = True
            return mask
        if self._n_prompt_tokens is None:
            return None
        n_prompt = min(self._n_prompt_tokens, n_total)
        spec = scored_mask(
            scope=window,
            n_prompt_tokens=n_prompt,
            n_generated=max(0, n_total - n_prompt),
            skip_prefix=skip,
        )
        return torch.as_tensor(spec, dtype=torch.bool)

    def window_unresolved_reason(self, window: str) -> str:
        """Why `window_mask` answered `None` for `window` (a `REASON_TABLE` code), as the probe verdict says it."""
        if window == "last_user":
            return self._last_user_reason or "last_user_span_unknown"
        return "prompt_boundary_unknown"


class ProbeRuntimeState:
    """Process-wide armed-probe registry and the request slot. Singleton.

    047 (FR-047.10): the per-layer hooks are owned by `layer_readers.LayerReaders`, shared with armed J-Lens
    watchlists; this registry subscribes its probes there. `has_armed()` still means "a probe is armed";
    `has_readers()` means "anything reads a layer", which is what opens a request context, forces serial routing and
    refuses a capacity measurement.
    """

    _instance: Optional["ProbeRuntimeState"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "ProbeRuntimeState":
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._armed = {}
                instance._request = None
                #: The budget the armed set was last admitted against (`commit` sets it), or None.
                #: The per-pass overhead warning reads it (D83): the budget is now a share of the
                #: model's own time, so the absolute 0.25 ms would warn on normal use.
                instance.admitted_budget = None
                cls._instance = instance
        return cls._instance

    # --- registry ---------------------------------------------------------------------

    def has_armed(self) -> bool:
        """A PROBE is armed. Not "anything reads a layer": that is `has_readers()`."""
        return bool(self._armed)

    def has_readers(self) -> bool:
        """A probe OR a J-Lens watchlist is armed (047 FR-047.13): what opens a request context, keeps continuous
        batching off and refuses a capacity measurement."""
        from miserver.services.jlens_watch_runtime import JLensWatchState

        return bool(self._armed) or JLensWatchState().has_armed()

    def armed(self) -> list[ArmedProbe]:
        return list(self._armed.values())

    def probes_at(self, layer: int) -> list[ArmedProbe]:
        return [p for p in self._armed.values() if p.layer == layer]

    def layers(self) -> set[int]:
        return {p.layer for p in self._armed.values()}

    def arm(self, probe: ArmedProbe, model: Any) -> None:
        """Register a probe and make sure its layer has a hook.

        One hook per layer, shared — with every other probe AND every armed watchlist on it (047, `LayerReaders`).
        Arming a second reader on a layer that already has one installs nothing new — which is what keeps the
        device-to-host budget at one copy per pass however many readers are armed.
        """
        from miserver.services.layer_readers import PROBE, LayerReaders

        # Subscribed FIRST: a failed install leaves no registry entry claiming a probe that reads nothing.
        LayerReaders().subscribe(model, probe.layer, PROBE, probe.probe_id)
        self._armed[probe.probe_id] = probe

    def projected_cost(self, extra: Any = None) -> dict[str, float]:
        """The armed set's projected cost per pass (Feature 37, TC-37.2), with `extra` in it.

        ⚠ 047 FR-047.14: THE ARMED SET IS EVERY READER. Each armed J-Lens watchlist's cost lines (one `ProbeCost`
        per watched layer) are projected beside the probes, so each `(layer, device)` fixed part is charged once
        across probes and watchlists, and a probe is refused when a watchlist already uses the budget. A candidate
        watchlist (anything with a `watchlist_id`) replaces the armed one of the same id.

        ⚠ THE REGISTRY IS THE AUTHORITY, not the rows: a row can claim `armed` after a restart while
        nothing is hooked. `extra` replaces an armed entry with its own id, so re-arming a probe is
        not counted twice. A probe armed without a measurement contributes nothing — and says so in
        status, where its `cost` is `null`.

        039 (FTID I-6): `extra` is a LIST of candidates — a whole behaviour's set is projected at
        once, each `(layer, device)` fixed part charged once across set and registry alike. A
        single `ArmedProbe` is still accepted.
        """
        from miserver.services.probe_cost import ProbeCost, project

        from miserver.services.jlens_watch_runtime import JLensWatchState

        probes = {p.probe_id: p for p in self._armed.values()}
        watchlists = {w.watchlist_id: w for w in JLensWatchState().armed()}
        candidates = [extra] if isinstance(extra, ArmedProbe) else list(extra or ())
        for candidate in candidates:
            if getattr(candidate, "watchlist_id", None) is not None:
                watchlists[candidate.watchlist_id] = candidate
            else:
                probes[candidate.probe_id] = candidate
        costs = [p.cost for p in probes.values() if isinstance(getattr(p, "cost", None), ProbeCost)]
        costs += [line for w in watchlists.values() for line in (w.cost_lines or ())
                  if isinstance(line, ProbeCost)]
        return project(costs)

    def get(self, probe_id: str) -> Optional[ArmedProbe]:
        """The live runtime shape for one probe, or `None` when it is not armed in this process.

        `None` is a real answer, not an error: a row can say `armed` while this registry is empty
        because the process restarted since, which is the state `probe_event_service.status()`
        exists to REPORT rather than reconcile.
        """
        return self._armed.get(probe_id)

    def refresh(self, probe: ArmedProbe) -> bool:
        """Replace an ARMED probe's runtime shape in place. Refuses to insert one that is not.

        ⚠ WHY THIS IS NOT `arm()`. `arm` installs a hook when the layer is absent, and the caller
        here — a threshold re-cut — has no model handle to install one with. On an already-armed
        probe that branch is never taken, so `arm(rebuilt, None)` *happens* to work; a call that
        works only because a branch is not taken is one that breaks when the branch changes.
        `refresh` also cannot create the half-armed state `arm` would: a registry entry with no
        hook, reporting a bar while scoring nothing, which is worse than a refusal.

        ⚠ AND WHY THE CALLER MUST PASS A `dataclasses.replace` OF THE LIVE OBJECT, NOT A REBUILD
        FROM THE ROW. `encoder` is built at arm time and `windows` come from the arm REQUEST —
        neither is recoverable from the row, which is why `status()` reads windows out of this
        registry. A rebuild would turn a k-sparse probe into a dense one and silently reset the
        operator's window choice to the default.

        Returns False when the probe is not armed here, so the caller can say
        `registry_updated: false` rather than implying a live change it did not make.
        """
        if probe.probe_id not in self._armed:
            return False
        self._armed[probe.probe_id] = probe
        logger.info(
            "probe_runtime_refreshed probe_id=%s threshold=%s revision=%s",
            probe.probe_id, probe.threshold, probe.threshold_revision,
        )
        return True

    def disarm(self, probe_id: str) -> bool:
        """Remove one probe, and its layer's hook if it was the layer's last reader."""
        from miserver.services.layer_readers import PROBE, LayerReaders

        probe = self._armed.pop(probe_id, None)
        if probe is None:
            return False
        LayerReaders().unsubscribe(probe.layer, PROBE, probe_id)
        return True

    def disarm_all(self, reason: str) -> list[str]:
        """Remove every probe and every probe subscription (a hook goes with its layer's last reader). Returns the
        ids that were armed. An UNLOAD removes every handle of every kind through `LayerReaders.clear`."""
        from miserver.services.layer_readers import PROBE, LayerReaders

        readers = LayerReaders()
        ids = list(self._armed)
        for probe_id in ids:
            probe = self._armed.pop(probe_id, None)
            if probe is not None:
                readers.unsubscribe(probe.layer, PROBE, probe_id)
        if ids:
            logger.info("probes_disarmed count=%s reason=%s", len(ids), reason)
        return ids

    # --- the request slot -------------------------------------------------------------

    def begin_request(self, request_id: str) -> Optional[ProbeRequestContext]:
        """Open the per-request context. `None` when no reader is armed.

        047 (IC-047-5): the context opens when a probe OR a watchlist is armed, and carries the watchlists' request
        context as `.watch` (None when no watchlist is armed). A watch-only request has `probes == []`.
        """
        from miserver.services.jlens_watch_runtime import JLensWatchState

        watch_state = JLensWatchState()
        if not self._armed and not watch_state.has_armed():
            return None
        if self._request is not None:
            raise RuntimeError(
                f"a probe request context is already open for {self._request.request_id!r}; "
                f"serial execution is supposed to guarantee this cannot happen, and silently "
                f"replacing it would attribute one request's activations to another's verdict"
            )
        context = ProbeRequestContext(request_id, self.armed())
        context.watch = watch_state.open_context(request_id, context)
        self._request = context
        return self._request

    def current_request(self) -> Optional[ProbeRequestContext]:
        return self._request

    def end_request(self) -> Optional[ProbeRequestContext]:
        context, self._request = self._request, None
        return context

    def _on_activations(self, layer: int, hidden: torch.Tensor) -> None:
        context = self._request
        if context is not None:
            context.observe(layer, hidden, getattr(context, "mask", None))

    # --- tests ------------------------------------------------------------------------

    @classmethod
    def reset_for_tests(cls) -> None:
        with cls._lock:
            if cls._instance is not None:
                cls._instance.disarm_all("reset_for_tests")
                cls._instance._request = None
            cls._instance = None
        # 047: the readers and the watch registry are this registry's siblings; a test that resets probes must not
        # inherit another test's watchlist or hook.
        from miserver.services.jlens_watch_runtime import JLensWatchState
        from miserver.services.layer_readers import LayerReaders

        JLensWatchState.reset_for_tests()
        LayerReaders.reset_for_tests()
