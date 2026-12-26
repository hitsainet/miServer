"""Arming a J-Lens watchlist (ENH-016 047, FR-047.5 to FR-047.9, FR-047.14; FTDD §6.4, FTID §3.4).

`arm` runs the gates in FTDD §6.4's order and hooks nothing until every one has passed:

1. **pin**: the resident model, read before the first gate (as probe arming, `probe_arming.current_pin`);
2. **budget (advisory)**: the watchlist's stored cost lines, when their fingerprint is the resident model's,
   projected with every armed reader (`ProbeRuntimeState.projected_cost`); over → `WATCHLIST_OVER_BUDGET`;
3. **identity**: the lens holding the block's SHIPPED digest is mounted (`JLENS_NOT_MOUNTED`); its
   `workbench_lens_sha256`, when recorded, equals the block's LOCAL digest (R1, `JLENS_IDENTITY_MISMATCH`); the mount's
   identity check is `match` or `not_checked`; the lens is not stale (`JLENS_LENS_STALE`); the engine has hooks
   (`JLENS_ENGINE_UNSUPPORTED`); every concept and control id is in the served vocabulary and decodes to its token
   string (`WATCHLIST_UNSCORABLE`, naming the `concept_index` or `control_index`);
4. **gate or override** (FR-047.6, PD-047-5): an open lens arms; a blocking one arms only under a standing `watch`
   override for its SHA-256, which an operator's `acknowledge_ungated` + `reason` records here and an agent's approved
   request records under its own approval id; otherwise `JLENS_UNGATED` / `JLENS_NO_GO` naming the override;
5. **parity** (FR-047.8): each test vector re-scored on the resident model from its `prompt_token_ids`, through the
   serving function (`JLensWatchContext.observe` and `finish`), over its own `window` under the carried aggregation,
   gated on `expected[].aggregated` within `test_vectors.tolerance` (absolute); `per_position` reported, never gated;
6. **cost**: `JLensWatchContext.observe` timed through `probe_cost._timer` per watched layer on that layer's card,
   alone and twice (own = t2 − t1, fixed = t1 − own), one `ProbeCost` line per layer, stored on the row;
7. **commit** under probe arming's lock: the pin again (`MODEL_CHANGED`), the shared budget with this watchlist's
   measured lines (`WATCHLIST_OVER_BUDGET`), then 046's lazy placement of exactly the watched layers
   (`jlens_mount.place_layers`, room-checked per card), the layer subscriptions, the row. A failure after placement
   releases what this arm placed.

Every refusal names its gate in `details.gate`.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

import torch

from miserver.api.schemas.jlens_handoff import WATCH_WINDOW_NAMES, WatchlistEntry
from miserver.core import next_tools
from miserver.core.config import settings
from miserver.core.errors import (
    JLensEngineUnsupportedError,
    JLensFinalNormUnresolvedError,
    JLensIdentityMismatchError,
    JLensInUseError,
    JLensLensStaleError,
    JLensNoGoError,
    JLensNotMountedError,
    JLensUngatedError,
    ModelNotResidentError,
    ProbeModelChangedError,
    ValidationError,
    WatchlistOverBudgetError,
    WatchlistParityFailedError,
    WatchlistUnscorableError,
)
from miserver.services import jlens_watch_kernel as kernel
from miserver.services import jlens_watch_registry as registry
from miserver.services import parity_rule
from miserver.services.jlens_watch_runtime import (
    DEFAULT_WINDOWS,
    ArmedWatchlist,
    JLensWatchContext,
    JLensWatchState,
)

logger = logging.getLogger(__name__)

#: The identity-check results that admit an arm (D50).
ADMITTED_IDENTITY_CHECKS = frozenset({"match", "not_checked"})
#: Windows a test vector's bare token ids can be scored under: every position of the vector is prompt.
PARITY_WINDOWS = frozenset({"all", "prompt"})


# --- who is arming ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmActor:
    """Who asked. `approval_id` is set only while an agent's APPROVED request runs (`executing_actor()`)."""

    kind: str = "operator"  # "operator" or "agent"
    approval_id: Optional[str] = None
    requested_by: str = "operator"


# --- small helpers ---------------------------------------------------------------------------------------------


def resolve_windows(requested: Optional[Sequence[str]]) -> tuple[str, ...]:
    """PD-047-1: none → the probe default (`all`, `prompt`, `response`); else the named windows, in order, once each.
    An unknown name refuses naming the known ones (FR-047.9)."""
    if requested is None:
        return DEFAULT_WINDOWS
    seen: list[str] = []
    for name in requested:
        if name not in WATCH_WINDOW_NAMES:
            raise ValidationError(f"Unknown window {name!r}; known: {', '.join(WATCH_WINDOW_NAMES)}.",
                                  details={"gate": "windows", "window": name, "known": list(WATCH_WINDOW_NAMES)})
        if name not in seen:
            seen.append(name)
    if not seen:
        raise ValidationError("Name at least one window, or leave `windows` out for the default.",
                              details={"gate": "windows", "known": list(WATCH_WINDOW_NAMES)})
    return tuple(seen)


def _half_over(projected: dict[str, float], budget: dict[str, float]) -> list[str]:
    """Which half of the budget a projection is over (strict `>`, as `probe_arming.over_budget`)."""
    halves = []
    if projected["decode"] > budget["decode_ms_per_pass"] * budget["headroom"]:
        halves.append("decode")
    if projected["prefill"] > budget["prefill_ms_per_1k"] * budget["headroom"]:
        halves.append("prefill")
    return halves


def _over_budget_error(watchlist_id: str, projected: dict[str, float], budget: dict[str, float], halves: list[str],
                       *, stage: str) -> WatchlistOverBudgetError:
    return WatchlistOverBudgetError(
        f"Arming this watchlist would take the armed probes and watchlists past the per-pass budget "
        f"({' and '.join(halves)}): projected {projected['decode']:.3f} ms per decode pass and "
        f"{projected['prefill']:.3f} ms per 1,000 prompt tokens. Disarm a probe or a watchlist, or raise the budget.",
        details={"gate": "budget", "reason": "jlens_over_budget", "half": halves[0] if len(halves) == 1 else halves,
                 "projected": projected, "budget": budget, "stage": stage, "watchlist_id": watchlist_id},
    )


def _fingerprint_matches(stored: Any, loaded: Any) -> bool:
    if not isinstance(stored, dict):
        return False
    return (stored.get("repo_id") == getattr(loaded, "hf_id", None)
            and stored.get("quantization") == getattr(loaded, "quantization", None)
            and stored.get("dtype") == getattr(loaded, "dtype", None))


def stored_cost_lines(row: Any, loaded: Any) -> Optional[tuple[Any, ...]]:
    """The row's `last_cost` lines when they were measured on the resident model, else None."""
    from miserver.services.probe_cost import cost_from_dict

    last = row.last_cost if isinstance(getattr(row, "last_cost", None), dict) else None
    if last is None or not _fingerprint_matches(last.get("fingerprint"), loaded):
        return None
    lines = [cost_from_dict(x) for x in (last.get("lines") or [])]
    if not lines or any(x is None for x in lines):
        return None
    return tuple(lines)


@dataclass(frozen=True)
class _Candidate:
    """What `ProbeRuntimeState.projected_cost(extra=...)` reads of a watchlist: its id and its cost lines."""

    watchlist_id: str
    cost_lines: tuple[Any, ...]


def _final_norm(model: Any) -> Any:
    inner = getattr(model, "model", None)
    norm = getattr(inner, "norm", None) if inner is not None else None
    return norm if norm is not None else getattr(model, "norm", None)


def _decodes_to(tokenizer: Any, ids: Sequence[int], token: Optional[str]) -> bool:
    """The ids decode to the entry's token string. A decoder that drops a leading space (a word-level or
    sentencepiece decoder of a single piece) still matches on the stripped text; nothing else is lenient."""
    if token is None:
        return True  # the entry carries no string to check against (the handoff makes it optional)
    try:
        text = tokenizer.decode(list(ids))
    except Exception:  # noqa: BLE001 - an id the tokenizer cannot decode does not decode to the token
        return False
    return text == token or text.strip() == token.strip()


# --- the plan the gates build ----------------------------------------------------------------------------------


@dataclass
class WatchPlan:
    row: Any
    entry: WatchlistEntry
    definition: Any
    lens_row: Any
    mounted: Any
    loaded: Any
    model: Any
    windows: tuple[str, ...]
    gate_state: str
    override: Any = None
    identity_check: Optional[str] = None
    W_rows: Optional[torch.Tensor] = None
    final_norm: Any = None
    parity: Optional[dict[str, Any]] = None
    cost_lines: tuple[Any, ...] = ()

    @property
    def scoring(self) -> Any:
        return self.entry.scoring

    def armed(self, lens_by_layer: dict[int, torch.Tensor], *, windows: Optional[Sequence[str]] = None,
              watchlist_id: Optional[str] = None) -> ArmedWatchlist:
        scoring = self.scoring
        from miserver.services import jlens_gate

        override_approval = getattr(self.override, "approval_id", None)
        chosen = tuple(windows if windows is not None else self.windows)
        return ArmedWatchlist(
            watchlist_id=watchlist_id or self.row.id, name=self.row.name, lens_id=self.lens_row.id,
            lens_sha256=self.row.lens_sha256, layers=tuple(sorted(int(x) for x in scoring.layers)),
            lens_by_layer=lens_by_layer, W_rows=self.W_rows,
            n_concepts=len(scoring.concepts), uses_controls=self.definition.uses_controls,
            final_norm=self.final_norm, definition_id=self.definition.id,
            window_aggregation=self.row.window_aggregation,
            windows=chosen,
            thresholds=tuple(float(c.threshold) for c in scoring.concepts),
            concept_indexes=tuple(int(c.concept_index) for c in scoring.concepts),
            calibration_scope=self.row.calibration_scope, cost_lines=tuple(self.cost_lines),
            extra={
                "lens_gate": self.gate_state, "lens_gate_note": jlens_gate.note(self.gate_state),
                "ungated_override": self.override is not None,
                "override_approval_id": override_approval,
                "identity_check": self.identity_check,
                "judge_warnings": list(self.row.judge_warnings or []),
                "lens_local_sha256": self.row.lens_local_sha256,
                # PD-047-6: a window other than the one the thresholds were cut under is provisional
                # (`window_uncalibrated`); the result builder (P4) reads this.
                "uncalibrated_windows": [w for w in chosen if w != self.row.calibration_scope],
            },
        )


# --- gate 3: identity --------------------------------------------------------------------------------------------


async def identity_gate(session: Any, row: Any, loaded: Any) -> tuple[Any, Any, Optional[str]]:
    """`(lens_row, mounted, identity_check)` or the identity refusal (FR-047.5 (2), R1)."""
    from sqlalchemy import select

    from miserver.db.models.jlens_lens import JLensLens
    from miserver.services import jlens_mount, jlens_stale

    # R1: the lens row is found by the block's SHIPPED digest, the one miServer's rows carry (M52).
    lens_row = (await session.execute(
        select(JLensLens).where(JLensLens.lens_sha256 == row.lens_sha256))).scalars().first()
    mounted = jlens_mount.get(lens_row.id) if lens_row is not None else None
    if lens_row is None or mounted is None:
        raise JLensNotMountedError(
            "The lens this watchlist names is not mounted; import and mount it first.",
            details={"gate": "identity", "lens_sha256": row.lens_sha256, "lens_slug": row.lens_slug,
                     "lens_id": getattr(lens_row, "id", None), "imported": lens_row is not None},
        )
    if lens_row.workbench_lens_sha256 and lens_row.workbench_lens_sha256 != row.lens_local_sha256:
        raise JLensIdentityMismatchError(
            "The mounted lens's miWorkbench digest is not the one the watchlist was calibrated through.",
            details={"gate": "identity", "lens_id": lens_row.id, "changed": ["lens_local_sha256"],
                     "watchlist": row.lens_local_sha256, "lens": lens_row.workbench_lens_sha256},
        )
    identity_check = ((mounted.fact or {}).get("identity_check") or {}).get("result")
    if identity_check not in ADMITTED_IDENTITY_CHECKS:
        raise JLensIdentityMismatchError(
            "The lens's identity check against the served weights is not a match.",
            details={"gate": "identity", "lens_id": lens_row.id, "identity_check": identity_check},
        )
    stale, reason = jlens_stale.state_of(mounted)
    if stale:
        raise JLensLensStaleError(
            "The lens is stale for the served weights; re-fit or re-mount it before arming.",
            details={"gate": "identity", "lens_id": lens_row.id, "stale_reason": reason},
        )
    if not getattr(loaded, "supports_hooks", True):
        raise JLensEngineUnsupportedError(
            "The resident engine exposes no module tree to read a watchlist through.",
            details={"gate": "identity", "engine": getattr(loaded, "engine", None)},
        )
    unfitted = sorted(set(int(x) for x in row.layers) - set(int(x) for x in mounted.fitted))
    if unfitted:
        raise WatchlistUnscorableError(
            "The watchlist reads layers the mounted lens has not fitted.",
            details={"gate": "identity", "invalid": ["layers (not fitted by the lens)"], "layers": unfitted,
                     "fitted": sorted(mounted.fitted), "lens_id": lens_row.id},
        )
    return lens_row, mounted, identity_check


def token_gate(entry: WatchlistEntry, tokenizer: Any, n_vocab: int, uses_controls: bool) -> None:
    """Every concept and control id is in the served vocabulary and decodes to its token string (FR-047.5 (2))."""
    scoring = entry.scoring
    for concept in scoring.concepts:
        bad = [t for t in concept.token_ids if not 0 <= int(t) < n_vocab]
        if bad or not _decodes_to(tokenizer, concept.token_ids, concept.token):
            raise WatchlistUnscorableError(
                "A concept's token ids are not its token on the served tokenizer.",
                details={"gate": "identity", "concept_index": concept.concept_index,
                         "out_of_vocabulary": bad, "n_vocab": n_vocab},
            )
    if uses_controls and scoring.control_set is not None:
        tokens = list(scoring.control_set.tokens or [])
        for i, ids in enumerate(scoring.control_set.token_ids):
            bad = [t for t in ids if not 0 <= int(t) < n_vocab]
            token = tokens[i] if i < len(tokens) else None
            if bad or not _decodes_to(tokenizer, ids, token):
                raise WatchlistUnscorableError(
                    "A control's token ids are not its token on the served tokenizer.",
                    details={"gate": "identity", "control_index": i, "out_of_vocabulary": bad, "n_vocab": n_vocab},
                )


# --- gate 4: the lens gate or the override -------------------------------------------------------------------


async def gate_or_override(session: Any, lens_row: Any, row: Any, *, acknowledge_ungated: bool,
                           reason: Optional[str], actor: ArmActor) -> tuple[str, Any]:
    """`(gate_state, override or None)` (FR-047.6, PD-047-5). An open lens needs no override; a blocking one runs
    under the standing `watch` override, recorded here by an operator's acknowledgement or an agent's approval."""
    from miserver.services import approval_service, jlens_gate

    state = jlens_gate.state(lens_row)
    if not jlens_gate.is_blocking(state):
        return state, None
    standing = await jlens_gate.standing_override(session, lens_row.lens_sha256, "watch")
    if standing is not None:
        return state, standing
    if actor.approval_id:
        # An agent's approved request (the route's predicate gated the call): its approval names the override.
        override = await jlens_gate.record_override(
            session, lens_row, "watch", reason=reason or f"approved agent arm of watchlist {row.id}",
            approval_id=actor.approval_id, requested_by=actor.requested_by)
        return state, override
    if actor.kind == "operator" and acknowledge_ungated and reason and reason.strip():
        decision = await approval_service.record_operator_decision(
            session, action="jlens_ungated_use", executor_key=f"{__name__}.arm",
            payload={"lens_id": lens_row.id, "body": {"use_class": "watch", "reason": reason}},
            summary={"Lens": f"{lens_row.slug} ({lens_row.id})", "Use it allows": "watch",
                     "Watchlist": f"{row.name} ({row.id})"},
            reason=reason, commit=False)
        override = await jlens_gate.record_override(session, lens_row, "watch", reason=reason,
                                                    approval_id=decision.id, requested_by="operator")
        return state, override
    error = JLensNoGoError if state == "no_go" else JLensUngatedError
    raise error(
        ("miWorkbench recorded NO-GO for this lens" if state == "no_go" else
         "miWorkbench has recorded no gate that opens this lens")
        + "; a watchlist arms on it only under a standing watch override. Arm again with "
          "`acknowledge_ungated: true` and a `reason`, or grant the override on the lens.",
        details={"gate": "lens_gate", "lens_id": lens_row.id, "lens_gate": state,
                 "next": {"override": f"POST /api/jlens/lenses/{lens_row.id}/override",
                          "body": {"use_class": "watch", "reason": "..."},
                          "or_arm_with": {"acknowledge_ungated": True, "reason": "..."}}},
    )


# --- gate 5: parity ----------------------------------------------------------------------------------------------


class _VectorWindows:
    """The request side a test vector's private context reads: every position is prompt (bare token ids)."""

    not_scored_reason: Optional[str] = None

    def mark_not_scored(self, reason: str) -> None:
        if self.not_scored_reason is None:
            self.not_scored_reason = reason

    def window_mask(self, window: str, n: int) -> Optional[torch.Tensor]:
        return torch.ones(n, dtype=torch.bool) if window in PARITY_WINDOWS else None

    def window_unresolved_reason(self, window: str) -> str:
        return "prompt_boundary_unknown"


def _input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:  # noqa: BLE001
        return torch.device("cpu")


def run_parity(plan: WatchPlan) -> dict[str, Any]:
    """FR-047.8: each vector re-scored through the serving function, gated on `aggregated` (absolute tolerance).

    Runs in the caller's executor (one admission slot). Hooks are private to this call: prepended, read-only
    (`ProbeHooker`), feeding a PRIVATE `JLensWatchContext`, removed in `finally`.
    """
    from miserver.ml.probe_hooker import ProbeHooker

    scoring = plan.scoring
    tv = scoring.test_vectors
    # ENH-018 049 (FR-049.21): `miserver.parity-rule/1`, kind `watchlist` (no floor).
    tolerance = parity_rule.gate_tolerance("watchlist", float(tv.tolerance))
    lens = {int(x): plan.mounted.host[int(x)] for x in scoring.layers}
    by_index = {int(c.concept_index): i for i, c in enumerate(scoring.concepts)}
    thresholds_by_index = {int(c.concept_index): float(c.threshold) for c in scoring.concepts}
    vectors: list[dict[str, Any]] = []
    worst: Optional[dict[str, Any]] = None
    hooker = ProbeHooker()
    model = plan.model
    for vector in tv.vectors:
        window = vector.window or "all"
        entry: dict[str, Any] = {"prompt_index": vector.prompt_index, "window": window}
        if window not in PARITY_WINDOWS:
            entry["reason"] = "not_comparable_window"
            vectors.append(entry)
            continue
        armed = plan.armed(lens, windows=(window,), watchlist_id=f"{plan.row.id}#parity")
        ctx = JLensWatchContext(f"parity-{plan.row.id}-{vector.prompt_index}", [armed], _VectorWindows())
        handles = []
        try:
            for layer in armed.layers:
                handles.append(hooker.install(model, int(layer),
                                              lambda hidden, _layer=int(layer): ctx.observe(_layer, hidden)))
            ids = torch.tensor([list(vector.prompt_token_ids)], dtype=torch.long, device=_input_device(model))
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            for handle in handles:
                hooker.remove(handle)
        # Per position, from the same lens logits the window score is made of (reported, never gated).
        parts = ctx._z[armed.watchlist_id]
        z_by_layer = [torch.cat(parts[int(x)]) for x in armed.layers] if all(parts[int(x)] for x in armed.layers) \
            else None
        per_position = (kernel.position_scores([z.to(z_by_layer[0].device) for z in z_by_layer], armed.n_concepts,
                                               uses_controls=armed.uses_controls).cpu()
                        if z_by_layer else None)
        (outcome,) = ctx.finish()[armed.watchlist_id]
        if outcome.scores is None:
            entry["reason"] = outcome.reason or "no_scored_tokens"
            vectors.append(entry)
            continue
        concepts = []
        for expected in vector.expected:
            i = by_index[int(expected.concept_index)]
            got = outcome.scores[i]
            diff = abs(got - float(expected.aggregated)) if got is not None else math.inf
            pp_diff = None
            if per_position is not None and expected.per_position:
                mine = per_position[:, i].tolist()
                if len(mine) == len(expected.per_position):
                    pp_diff = max(abs(a - float(b)) for a, b in zip(mine, expected.per_position))
                else:
                    pp_diff = math.inf
            item = {"concept_index": int(expected.concept_index), "expected": float(expected.aggregated),
                    "got": got, "diff": diff if math.isfinite(diff) else None,
                    "within": parity_rule.passes(diff, tolerance),
                    "per_position_max_diff": pp_diff if pp_diff is None or math.isfinite(pp_diff) else None,
                    "per_position_within": None if pp_diff is None else pp_diff <= tolerance}
            concepts.append(item)
            if worst is None or diff > worst["_diff"]:
                worst = {"prompt_index": vector.prompt_index, "concept_index": int(expected.concept_index),
                         "diff": item["diff"], "_diff": diff}
        entry["concepts"] = concepts
        vectors.append(entry)
    compared = [v for v in vectors if "concepts" in v]
    failed = [c for v in compared for c in v["concepts"] if not c["within"]]
    per_position_diverged = [
        {"prompt_index": v["prompt_index"], "concept_index": c["concept_index"],
         "per_position_max_diff": c["per_position_max_diff"]}
        for v in compared for c in v["concepts"] if c["per_position_within"] is False
    ]
    served_dtype = str(getattr(plan.loaded, "dtype", None)) if getattr(plan.loaded, "dtype", None) else None
    report = {
        "passed": bool(compared) and not failed,
        "tolerance": tolerance,
        "parity_rule": parity_rule.RULE_ID,
        "verdicts_within_tolerance": sum(
            1 for v in tv.vectors for e in v.expected
            if parity_rule.within_of_bar(float(e.aggregated), thresholds_by_index[int(e.concept_index)], tolerance)),
        "tolerance_rule": tv.tolerance_rule,
        "tolerance_measured_difference": tv.tolerance_measured_difference,
        "served_dtype": tv.served_dtype,
        "resident_dtype": served_dtype,
        "dtype_differs": bool(tv.served_dtype and served_dtype and tv.served_dtype != served_dtype),
        "window_aggregation": plan.row.window_aggregation,
        "vectors": vectors,
        "n_compared": len(compared),
        "worst": None if worst is None else {k: v for k, v in worst.items() if k != "_diff"},
        "per_position_diverged": per_position_diverged,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    return report


# --- step 6: cost -------------------------------------------------------------------------------------------------


def _observe_fn(armed: Sequence[ArmedWatchlist], layer: int, hidden: torch.Tensor) -> Callable[[], None]:
    """One timed call of THE serving function, `JLensWatchContext.observe`, on synthetic hidden states."""
    ctx = JLensWatchContext("watch-cost", list(armed))

    def run() -> None:
        ctx.observe(layer, hidden)
        for parts in ctx._z.values():  # keep the context from growing across samples
            parts[layer].clear()

    return run


def measure_cost(armed: ArmedWatchlist, model: Any, *, d_model: int, k: int,
                 dtype: torch.dtype = torch.float32) -> tuple[Any, ...]:
    """One `ProbeCost` per watched layer, on the layer's own card (FR-047.14; FTID §3.4)."""
    from miserver.ml.layer_resolution import layer_device
    from miserver.services import probe_cost

    twin = dataclasses.replace(armed, watchlist_id=f"{armed.watchlist_id}#cost-twin")
    lines = []
    with torch.no_grad():
        for layer in armed.layers:
            dev = layer_device(model, int(layer))
            dev = torch.device(dev) if not isinstance(dev, torch.device) else dev
            figures: dict[str, tuple[float, float]] = {}
            for name, n_tokens in (("decode", 1), ("prefill", probe_cost.PREFILL_TOKENS)):
                hidden = torch.randn(1, n_tokens, int(d_model), dtype=dtype, device=dev)
                one = probe_cost._timer(_observe_fn([armed], int(layer), hidden), int(k), dev)
                two = probe_cost._timer(_observe_fn([armed, twin], int(layer), hidden), int(k), dev)
                own = max(two - one, 0.0)
                figures[name] = (own, max(one - own, 0.0))
            scale = 1000.0 / probe_cost.PREFILL_TOKENS
            lines.append(probe_cost.ProbeCost(
                decode_ms=figures["decode"][0], prefill_ms_per_1k=figures["prefill"][0] * scale,
                layer_fixed_ms=figures["decode"][1], layer_fixed_prefill_ms_per_1k=figures["prefill"][1] * scale,
                layer=int(layer), device=probe_cost.device_label(dev), k=int(k),
                measured_at=datetime.now(timezone.utc).isoformat(),
            ))
    return tuple(lines)


# --- arm -----------------------------------------------------------------------------------------------------------


Executor = Callable[[Callable[[], Any]], Awaitable[Any]]


async def _limits(session: Any) -> Any:
    from miserver.services.probe_limits import effective_for_model, resident_model_id

    return await effective_for_model(session, resident_model_id())


async def arm(session: Any, watchlist_id: str, *, windows: Optional[Sequence[str]] = None,
              acknowledge_ungated: bool = False, reason: Optional[str] = None,
              actor: ArmActor = ArmActor(), executor: Executor) -> dict[str, Any]:
    """Arm one watchlist (FR-047.5). Returns the facts the arm answer carries."""
    from miserver.ml.model_loader import LoadedModelState
    from miserver.services import jlens_mount, probe_cost
    from miserver.services.probe_arming import _arm_lock, cost_fingerprint, current_pin
    from miserver.services.probe_runtime import ProbeRuntimeState

    row = await registry.get_row(session, watchlist_id)
    chosen = resolve_windows(windows)

    # ── 1. the pin, before the first gate ─────────────────────────────────────────────────────────
    pin = current_pin()
    loaded = LoadedModelState().current
    model = getattr(loaded, "model", None)
    if pin is None or loaded is None or model is None:
        raise ModelNotResidentError("No model is resident; load one before arming a watchlist.",
                                    details={"gate": "identity", "watchlist_id": row.id})
    entry = WatchlistEntry.model_validate(row.entry)
    definition = registry.lookup(row.definition_id)
    state = ProbeRuntimeState()
    limits = await _limits(session)
    budget = limits.budget()

    # ── 2. budget, advisory: the stored lines when they were measured on this model ──────────────────
    stored = stored_cost_lines(row, loaded)
    if stored is not None:
        projected = state.projected_cost(extra=[_Candidate(row.id, stored)])
        halves = _half_over(projected, budget)
        if halves:
            raise _over_budget_error(row.id, projected, budget, halves, stage="advisory")

    # ── 3. identity ──────────────────────────────────────────────────────────────────────────────────────
    lens_row, mounted, identity_check = await identity_gate(session, row, loaded)
    out_emb = model.get_output_embeddings()
    W_U = out_emb.weight.detach()
    token_gate(entry, loaded.tokenizer, int(W_U.shape[0]), definition.uses_controls)

    # ── 4. the lens gate or the override ───────────────────────────────────────────────────────────────
    gate_state, override = await gate_or_override(session, lens_row, row, acknowledge_ungated=acknowledge_ungated,
                                                  reason=reason, actor=actor)

    scoring = entry.scoring
    controls = scoring.control_set.token_ids if (definition.uses_controls and scoring.control_set) else []
    W_rows = kernel.unembedding_rows(W_U, [c.token_ids for c in scoring.concepts], controls)
    # ENH-018 049 (FR-049.18, F-16): no unembedding bias. The definition states `unembedding_bias: "excluded"`
    # and miWorkbench's score has none, so a model with an `lm_head.bias` scores by the contract formula.
    final_norm = None
    if definition.final_norm:
        final_norm = _final_norm(model)
        if final_norm is None:
            raise JLensFinalNormUnresolvedError("The resident model's final norm could not be found.",
                                                details={"gate": "identity", "definition_id": definition.id})
    plan = WatchPlan(row=row, entry=entry, definition=definition, lens_row=lens_row, mounted=mounted, loaded=loaded,
                     model=model, windows=chosen, gate_state=gate_state, override=override,
                     identity_check=identity_check, W_rows=W_rows, final_norm=final_norm)

    # ── 5. parity, in one admission slot ────────────────────────────────────────────────────────────────
    report = await executor(lambda: run_parity(plan))
    row.parity = report
    await session.commit()
    if not report["passed"]:
        worst = report.get("worst")
        raise WatchlistParityFailedError(
            "The served model does not reproduce this watchlist's test vectors within their tolerance "
            f"({report['tolerance']:g}, absolute on the window score)"
            + (f"; worst: concept {worst['concept_index']} of vector {worst['prompt_index']}" if worst else
               "; no vector could be compared") + ".",
            details={"gate": "parity", "worst": worst, "report": report},
        )
    plan.parity = report

    # ── 6. cost, measured through the serving function on each layer's card ─────────────────────────────
    try:
        d_model = int(W_U.shape[1])
        dtype = next(model.parameters()).dtype
        probe_lens = {int(x): mounted.host[int(x)] for x in scoring.layers}
        lines = await executor(lambda: measure_cost(plan.armed(probe_lens), model, d_model=d_model,
                                                    k=int(settings.PROBE_COST_SAMPLES), dtype=dtype))
    except Exception as exc:  # noqa: BLE001 - never armed unmeasured
        raise WatchlistOverBudgetError(
            f"This watchlist's cost could not be measured on its layers' cards, so it is not armed: {exc}",
            details={"gate": "budget", "reason": "measurement_failed", "error": str(exc)[:300]},
            next_tool=next_tools.MEASURE_PROBE_CAPACITY,
        ) from exc
    plan.cost_lines = tuple(lines)
    row.last_cost = {"lines": [x.as_dict() for x in lines],
                     "fingerprint": {**cost_fingerprint(loaded, lines[0].device),
                                     "devices": sorted({x.device for x in lines})}}
    await session.commit()

    # ── 7. commit: pin, budget, placement, subscriptions, the row ─────────────────────────────────────
    owner = jlens_mount.Owner("watch", row.id)
    async with _arm_lock():
        now = current_pin()
        if now != pin:
            raise ProbeModelChangedError(
                "The resident model changed while the watchlist's gates ran; nothing was armed. Arm it again.",
                details={"gate": "pin", "watchlist_id": row.id,
                         "before": [str(x) for x in pin], "after": [str(x) for x in now] if now else None},
            )
        projected = state.projected_cost(extra=[_Candidate(row.id, plan.cost_lines)])
        halves = _half_over(projected, budget)
        if halves:
            raise _over_budget_error(row.id, projected, budget, halves, stage="commit")
        placed_before = set(mounted.placed)
        placed = jlens_mount.place_layers(lens_row.id, scoring.layers, owner)
        placed_now = sorted(set(placed) - placed_before)
        armed = plan.armed(placed)
        try:
            JLensWatchState().arm(armed, model)
            row.armed = True
            row.armed_at = datetime.now(timezone.utc)
            row.armed_by = actor.requested_by[:64]
            row.armed_windows = list(chosen)
            row.arm_reason = (reason or None) and reason[:1000]
            row.override_approval_id = getattr(override, "approval_id", None)
            row.disarmed_reason = None
            await session.commit()
        except BaseException:
            JLensWatchState().disarm(row.id, "arm_failed")
            jlens_mount.release_layers(lens_row.id, owner)
            raise
        state.admitted_budget = budget
    logger.info("jlens_watchlist_arm_committed watchlist_id=%s layers=%s placed_now=%s", row.id,
                list(armed.layers), placed_now)
    return {
        "row": row, "armed": armed, "lens_row": lens_row, "placed_now": placed_now,
        "projection": {"projected": projected, "budget": budget}, "parity": report,
        "cost_lines": [x.as_dict() for x in plan.cost_lines],
    }


async def disarm(session: Any, watchlist_id: str, reason: str = "operator") -> Any:
    """Disarm and release the layers nothing else needs (FR-047.7)."""
    from miserver.services import jlens_mount

    row = await registry.get_row(session, watchlist_id)
    armed = JLensWatchState().get(row.id)
    JLensWatchState().disarm(row.id, reason)
    if armed is not None:
        jlens_mount.release_layers(armed.lens_id, jlens_mount.Owner("watch", row.id))
    if row.armed or armed is not None:
        row.armed = False
        row.disarmed_reason = reason
        await session.commit()
    return row


async def delete(session: Any, watchlist_id: str) -> int:
    """Delete a watchlist and its events; `JLENS_IN_USE` while armed. Returns the events removed."""
    from sqlalchemy import delete as sql_delete
    from sqlalchemy import func, select

    from miserver.db.models.jlens_watchlist import JLensWatchEvent

    row = await registry.get_row(session, watchlist_id)
    if row.armed or JLensWatchState().get(row.id) is not None:
        raise JLensInUseError("The watchlist is armed; disarm it before deleting it.",
                              details={"watchlist_id": row.id, "uses": ["armed"]})
    n = (await session.execute(select(func.count()).select_from(JLensWatchEvent)
                               .where(JLensWatchEvent.watchlist_id == row.id))).scalar_one()
    await session.execute(sql_delete(JLensWatchEvent).where(JLensWatchEvent.watchlist_id == row.id))
    await session.delete(row)
    await session.commit()
    return int(n)


# --- the route's approval predicate (FTID §3.8) --------------------------------------------------------------


async def lens_blocking_without_watch_override(values: dict[str, Any], session: Any) -> bool:
    """True (an agent's arm waits) when the watchlist's lens is NO-GO or ungated and no standing `watch` override
    exists for its SHA-256. An unknown watchlist or a lens not imported is NOT gated here: the route answers its own
    404 / `JLENS_NOT_MOUNTED`. Raising gates the call (fail closed, `approval_gate.adecide`)."""
    from sqlalchemy import select

    from miserver.db.models.jlens_lens import JLensLens
    from miserver.db.models.jlens_watchlist import JLensWatchlist
    from miserver.services import jlens_gate

    row = await session.get(JLensWatchlist, values.get("watchlist_id"))
    if row is None:
        return False
    lens_row = (await session.execute(
        select(JLensLens).where(JLensLens.lens_sha256 == row.lens_sha256))).scalars().first()
    if lens_row is None:
        return False
    if not jlens_gate.is_blocking(jlens_gate.state(lens_row)):
        return False
    return await jlens_gate.standing_override(session, lens_row.lens_sha256, "watch") is None


# --- lifecycle: nothing outlives what it reads (P6, FR-047.25, FR-047.26; FTDD §6.8) ---------------------------------

#: Disarm reasons (`jlens_watchlists.disarmed_reason`, String(64)).
UNLOAD_REASON = "model_unloaded"
HANG_REASON = "generation_thread_hung"
RESTART_REASON = "restart"
REVOKED_REASON = "jlens_override_revoked"
UNMOUNTED_REASON = "jlens_lens_unmounted"


async def mark_armed_rows_disarmed(session_factory: Any, reason: str, ids: Optional[Sequence[str]] = None
                                   ) -> list[str]:
    """Clear `armed` on the watchlist rows (all armed rows, or only `ids`) with `reason`; return the ids. Never
    raises: the in-memory disarm already happened, and a failed write is logged (the startup reset clears it)."""
    from sqlalchemy import select
    from sqlalchemy import update as sa_update

    from miserver.db.models.jlens_watchlist import JLensWatchlist

    if ids is not None and not ids:
        return []
    try:
        async with session_factory() as session:
            q = select(JLensWatchlist.id).where(JLensWatchlist.armed.is_(True))
            if ids is not None:
                q = q.where(JLensWatchlist.id.in_(list(ids)))
            marked = list((await session.execute(q)).scalars().all())
            if marked:
                await session.execute(sa_update(JLensWatchlist).where(JLensWatchlist.id.in_(marked))
                                      .values(armed=False, disarmed_reason=reason))
                await session.commit()
            return marked
    except Exception as exc:  # noqa: BLE001
        logger.error("jlens_watch_rows_disarm_failed reason=%s error=%s", reason, type(exc).__name__)
        return []


def _stop(ids_armed: Sequence[ArmedWatchlist], reason: str) -> list[str]:
    """Disarm these armed watchlists in memory with `reason`, release the lens layers each held, and schedule the
    row write. Returns the ids stopped."""
    from miserver.db.base import async_session_factory
    from miserver.services import jlens_mount

    state = JLensWatchState()
    stopped = []
    for armed in ids_armed:
        if state.disarm(armed.watchlist_id, reason):
            stopped.append(armed.watchlist_id)
        jlens_mount.release_layers(armed.lens_id, jlens_mount.Owner("watch", armed.watchlist_id))
    if stopped:
        jlens_mount._schedule(mark_armed_rows_disarmed(async_session_factory, reason, stopped))
    return stopped


def on_stale(lens_id: str, lens_sha256: str, stale_reason: str) -> None:
    """046 `register_on_stale`: the watchlists on the lens keep scoring and read stale (FR-047.25; no disarm)."""
    ids = JLensWatchState().mark_stale(lens_id, stale_reason)
    if ids:
        logger.info("jlens_watchlists_stale lens_id=%s reason=%s watchlists=%s", lens_id, stale_reason, ids)


def on_revoked(lens_id: str, use_class: str, override: Any) -> list[str]:
    """046 `register_on_revoked`: a revoked `watch` override disarms at once every watchlist that armed on it (an
    open lens's watchlists never needed it and stay armed). Returns the ids stopped (IC-046-13)."""
    if use_class != "watch":
        return []
    on_it = [w for w in JLensWatchState().armed()
             if w.lens_id == lens_id and (w.extra or {}).get("ungated_override")]
    return _stop(on_it, REVOKED_REASON)


def on_unmount(lens_id: str, lens_sha256: str, reason: str) -> None:
    """046 `register_on_unmount` (operator unmount, a changed lens file): every watchlist on the lens is disarmed at
    once; a request in flight records `jlens_lens_unmounted` (FR-047.26)."""
    on_it = [w for w in JLensWatchState().armed() if w.lens_id == lens_id]
    ids = _stop(on_it, UNMOUNTED_REASON)
    if ids:
        logger.info("jlens_watchlists_disarmed_by_unmount lens_id=%s reason=%s watchlists=%s", lens_id, reason, ids)


def register_runtime_hooks() -> None:
    """Register 047's three 046 callbacks (IC-047-9). Called once from `main.py`'s lifespan; idempotent."""
    from miserver.services import jlens_gate, jlens_mount, jlens_stale

    jlens_stale.register_on_stale(on_stale)
    jlens_gate.register_on_revoked(on_revoked)
    jlens_mount.register_on_unmount(on_unmount)
