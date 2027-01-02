"""Arming barrier probes to steer (056 FTDD §6.7–6.9, FTID §7; FR-056.1–.10, .28–.33, .40–.43).

Everything that decides WHETHER a barrier steers lives here; the hook and its math live in
`ml/barrier_steer_hooker.py` and `services/barrier_steer_runtime.py` (the ML half), which this module drives through
four seams (`_runtime`, `_build_head`, `_composition`, `_layer_module`) so it is testable without a model.

- `check(session, probe_id, alpha)`: FR-056.5's gates IN ORDER, the same for the operator's call, an agent's filing
  (the describer runs it, so a refusal files nothing) and the executor's replay. Gate 1a (D28) refuses every arm
  while `SCOPE_ENFORCED` is false; it is true because `in_scope` reads the active profile's `barrier_ids`.
- `arm(...)`: under `hold_admission()` and the J-Lens `COEXISTENCE_LOCK`, re-runs `check`, builds the head on its
  layer's device, measures the cost, installs or rebuilds the layer's composition, writes the row; any failure after
  the install puts the previous composition back and leaves no row (FR-056.8).
- `disarm(...)`: the operator's / an approved agent's; `teardown_for_unload`, `on_base_replaced`, the breaker and the
  setting turned off reach the same `_disarm_live`.
- `in_scope(request)` (FR-056.40/.40a/.40b): false while the comparison window is in force; otherwise true only for
  barriers the ACTIVE profile's `barrier_ids` names (`scoped_probe_ids`). The active profile's list is cached on every
  write that can change it (`refresh_scope`); an empty cache is fail-closed (nothing in scope).
- `restore_standing(model_id)` (FR-056.31): after a load completes, each `standing` row of the same identity and head
  SHA-256 re-runs parity and is re-armed without a new approval; otherwise it is disarmed with its reason. Never
  raises. A breaker-disarmed row is `disarmed`, never `standing`, so it is never restored (M23a).

Events (FTDD §4; TD-056-2, 2026-12-28): every event is a row in `barrier_steer_events` (migration 052), written when
it happens, so a pod restart keeps the record; `EVENTS` is this process's cache and a structured log line goes with
each. Not `probe_events`: that table needs a scored result and is the verdict list, where a steering event would read
as a verdict. No text is ever in an event. `status()` reads the newest rows as `recent_events`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import structlog

from miserver.core.config import settings
from miserver.core.errors import (
    BarrierSteerAcceptanceMissingError,
    BarrierSteerAcceptanceStaleError,
    BarrierSteerAlphaOutOfRangeError,
    BarrierSteerArmedError,
    BarrierSteerCompositionMismatchError,
    BarrierSteerDisabledError,
    BarrierSteerLimitError,
    BarrierSteerNotSteerableError,
    BarrierSteerParityRequiredError,
    BarrierSteerScopeUndefinedError,
    EngineUnsupportedError,
    ProbeNotFoundError,
)
from miserver.core import next_tools
from miserver.services import resident_identity

logger = structlog.get_logger()

#: D28 (operator 2026-12-27; FR-056.5 gate 1a, FR-056.40b): profile scope is enforced — `in_scope` reads the active
#: profile's `barrier_ids`. Set in the same change as that read. False refuses every arm (`BARRIER_STEER_SCOPE_UNDEFINED`).
SCOPE_ENFORCED: bool = True

#: The steerable architecture (055's derived capability; only `barrier_mlp`).
STEERABLE_TYPE = "barrier_mlp"
#: The largest row count the cost is measured at (FR-056.41 "n"; a planner default, see the 056 controls).
COST_ROWS_N = 8
#: The throughput sentence every arm card carries (FR-056.6, FR-056.22).
THROUGHPUT_WORDS = ("while armed, every served request is decoded one at a time: no continuous batching, no "
                    "speculative decoding")

# A refusal's `next` (`error.next` and `details.next`) is its error class's `next_tool` (FR-056.46, 11.1), a
# `miserver.core.next_tools` constant; a site overrides it with a `next_tool=` keyword only where the fix differs.


# ── in-memory state ──────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class ArmEntry:
    """One live arm: what the layer's composition is built from."""

    probe_id: str
    name: str
    layer: int
    alpha: float
    kappa: float
    delta: float
    merge_rule: str
    k: int
    head: Any
    armed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ActiveScope:
    profile_id: str
    name: str
    barrier_ids: frozenset[str]


#: probe_id -> the live arm. The runtime holds the hooks; this holds per-barrier α (the composition holds only the
#: composed α).
_ARMED: dict[str, ArmEntry] = {}
#: The active profile's barrier list, refreshed by `refresh_scope` (None: no active profile → nothing in scope).
_ACTIVE_SCOPE: ActiveScope | None = None
#: This process's steering events, newest last (no text): a cache; the durable record is `barrier_steer_events`.
EVENTS: deque[dict[str, Any]] = deque(maxlen=500)
#: Counts of finished requests not yet in `barrier_steer_arms.counters` (probe id -> totals); `status` adds them.
_UNSAVED: dict[str, dict[str, int]] = {}
#: What `_UNSAVED` is counted on top of (probe id -> the row's id and its totals), once this process has saved any.
#: The two change in one step with no await between. A reader's row may have been read before or after a save's commit,
#: so adding `_UNSAVED` to it counted a save twice, or not at all, for a moment.
_SAVED: dict[str, tuple[int, dict[str, int]]] = {}
#: Background tasks this module scheduled (restore, breaker disarm, base-replaced row writes).
_PENDING: set[asyncio.Task[Any]] = set()


def reset_for_tests() -> None:
    global _ACTIVE_SCOPE
    _ARMED.clear()
    _UNSAVED.clear()
    _SAVED.clear()
    EVENTS.clear()
    _ACTIVE_SCOPE = None


def armed_entries() -> tuple[ArmEntry, ...]:
    return tuple(_ARMED.values())


def is_armed_to_steer(probe_id: str) -> bool:
    return probe_id in _ARMED


def _event(probe_id: str, layer: int | None, action: str, *, reason: str | None = None,
           alpha: float | None = None, **extra: Any) -> dict[str, Any]:
    """Cache and log one event; the caller persists it (`_persist_event` with its session, or `_store_events` on the
    loop for a site with none)."""
    item = {"kind": "barrier_steer", "probe_id": probe_id, "layer": layer, "action": action, "reason": reason,
            "alpha": alpha, "at": datetime.now(UTC).isoformat(), **extra}
    EVENTS.append(item)
    logger.info(f"barrier_steer_{action}", probe_id=probe_id, layer=layer, reason=reason, alpha=alpha, **extra)
    return item


_EVENT_KEYS = ("kind", "probe_id", "layer", "action", "reason", "alpha", "at")


def _event_row(item: dict[str, Any]) -> Any:
    from miserver.db.models.barrier_steer_event import BarrierSteerEvent

    details = {k: v for k, v in item.items() if k not in _EVENT_KEYS}
    return BarrierSteerEvent(action=item["action"], probe_ids=[p for p in str(item["probe_id"]).split(",") if p],
                             layer=item["layer"], reason=item["reason"], alpha=item["alpha"], details=details or None)


async def _persist_event(session: Any, *items: dict[str, Any]) -> None:
    """Write `items` in `session` and commit (TD-056-2). Never raises: an event that cannot be written is logged."""
    try:
        session.add_all([_event_row(i) for i in items])
        await session.commit()
    except Exception:  # noqa: BLE001 - the action already happened; its record failing must not undo it
        logger.error("barrier_steer_event_write_failed", actions=[i["action"] for i in items], exc_info=True)
        try:
            await session.rollback()
        except Exception:  # noqa: BLE001
            pass


async def _store_events(*items: dict[str, Any]) -> None:
    """For a site with no session (the breaker callback): its own session from the application's factory."""
    from miserver.db import base

    try:
        async with base.async_session_factory() as session:
            await _persist_event(session, *items)
    except Exception:  # noqa: BLE001
        logger.error("barrier_steer_event_write_failed", actions=[i["action"] for i in items], exc_info=True)


#: The durable event record keeps the newest this many rows (the retention pass trims the rest; counts only).
EVENTS_KEEP = 10_000


async def prune_barrier_steer_events(db: Any, *, keep: int = EVENTS_KEEP) -> int:
    """Delete all but the newest `keep` events (TD-056-2). The caller commits. Returns rows removed."""
    from sqlalchemy import delete, select

    from miserver.db.models.barrier_steer_event import BarrierSteerEvent as E

    cutoff = (await db.execute(select(E.id).order_by(E.id.desc()).offset(int(keep)).limit(1))).scalar()
    if cutoff is None:
        return 0
    result = await db.execute(delete(E).where(E.id <= cutoff))
    return int(result.rowcount or 0)


async def list_events(session: Any, limit: int = 50) -> list[dict[str, Any]]:
    """The newest `limit` (≤ 200) events from the durable record, newest first."""
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_event import BarrierSteerEvent as E

    q = select(E).order_by(E.created_at.desc(), E.id.desc()).limit(max(1, min(int(limit), 200)))
    out = []
    for r in (await session.execute(q)).scalars().all():
        at = r.created_at.replace(tzinfo=UTC) if r.created_at and r.created_at.tzinfo is None else r.created_at
        out.append({"id": r.id, "at": at.isoformat() if at else None, "action": r.action,
                    "probe_ids": list(r.probe_ids or []), "layer": r.layer, "reason": r.reason, "alpha": r.alpha,
                    "details": dict(r.details or {})})
    return out


def _schedule(coro: Awaitable[Any]) -> asyncio.Task[Any] | None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)  # type: ignore[arg-type]
        return None
    task = loop.create_task(coro)  # type: ignore[arg-type]
    _PENDING.add(task)
    task.add_done_callback(_PENDING.discard)
    return task


async def settle() -> None:
    """Await the background work this module scheduled (tests)."""
    while _PENDING:
        await asyncio.gather(*list(_PENDING), return_exceptions=True)


# ── seams to the ML half (monkeypatched in tests) ────────────────────────────────────────────────────────────────


def _runtime() -> Any:
    from miserver.services.barrier_steer_runtime import RUNTIME

    return RUNTIME


def _composition(layer: int, entries: list[ArmEntry]) -> Any:
    """The layer's composition from its live arms: one κ, δ and merge rule (gate 9 holds them equal), the composed α
    the SMALLEST armed (M21: never the largest), each head's own α (the armed snapshot, and the narrowing to the
    barriers a request's profile names), and the QP sweeps, fail mode and breaker count read from the settings now
    (056 review r2, R2-2: fail mode and breaker count were never passed, so every layer refused and tripped at 3 whatever
    the settings said; `rebuild_compositions` re-reads them when either is written)."""
    from miserver.ml.barrier_steer_hooker import Composition

    first = entries[0]
    return Composition(
        layer=layer, heads=tuple((e.probe_id, e.head) for e in entries), kappa=first.kappa, delta=first.delta,
        merge_rule=first.merge_rule, alpha=composed_alpha(entries), qp_iters=int(settings.BARRIER_STEER_QP_ITERS),
        fail_mode=str(settings.BARRIER_STEER_FAIL_MODE),
        breaker_failures=int(settings.BARRIER_STEER_BREAKER_FAILURES),
        alphas=tuple(float(e.alpha) for e in entries))


def composed_alpha(entries: list[ArmEntry] | tuple[ArmEntry, ...]) -> float:
    return min(float(e.alpha) for e in entries)


def _layer_module(model: Any, layer: int) -> Any:
    from miserver.ml.layer_resolution import get_layer

    return get_layer(model, layer)


def _layer_device(model: Any, layer: int) -> Any:
    from miserver.ml.layer_resolution import layer_device

    return layer_device(model, layer)


async def _build_head(probe: Any, device: Any) -> Any:
    """055's builder (`head_from_definition`, dispatching on `architecture.type`) from the store's verified tensors,
    once, on the layer's device."""
    from miserver.services.probe_arming import armed_probe_from_row, verified_head_tensors

    head = armed_probe_from_row(probe, windows=[], tensors=await verified_head_tensors(probe)).head
    to_device = getattr(head, "to_device", None)
    return to_device(device) if callable(to_device) else head


def _inference() -> Any:
    from miserver.api.dependencies import get_inference_service

    return get_inference_service()


def _coexistence_lock() -> asyncio.Lock:
    from miserver.services.jlens_profile_service import COEXISTENCE_LOCK

    return COEXISTENCE_LOCK


async def _loaded(session: Any) -> tuple[Any, Any, Any]:
    from miserver.services.probe_arm_bridge import loaded_identity

    return await loaded_identity(session)


def _current_loaded() -> Any:
    from miserver.ml.model_loader import LoadedModelState

    return LoadedModelState().current


def _bump_epoch(reason: str) -> None:
    try:
        from miserver.services.sae_service import AttachedSAEState

        AttachedSAEState().bump_steering_epoch(reason)
    except Exception:  # noqa: BLE001 - the epoch is informative only
        logger.warning("barrier_steer_epoch_bump_failed", reason=reason)


# ── cost (FR-056.41) ─────────────────────────────────────────────────────────────────────────────────────────────


def _hook_compute_dtype() -> Any:
    import torch

    return torch.float64


#: The dtype the hook computes in (`ml.barrier_steer_hooker.Composition.compute_dtype`'s default).
HOOK_COMPUTE_DTYPE = _hook_compute_dtype()


def measure_steer(heads: list[Any], device: Any, *, d_model: int, rows: int, dtype: Any = None) -> float:
    """ms per generated position for the layer's barrier evaluation and gradient (the hook's dominant cost) on synthetic
    float32 states cast to the model dtype, on `device`: `probe_cost`'s timer (warm-up, then median). A planner default:
    the hook body's update arithmetic is O(K²·d) beside the heads' O(Σ widths·d) and is not timed separately."""
    import torch

    from miserver.services import probe_cost

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    hidden = torch.randn(int(rows), int(d_model), dtype=torch.float32, device=dev)
    if dtype is not None:
        hidden = hidden.to(dtype)
    # TD-056-3: time the path the hook runs, float64 heads on float64 states (`Composition.compute_dtype`). The
    # copies are the ones the hook reuses (`BarrierProbeHead.to` memoises per device and dtype), so they are
    # allocated here at arm, after `_check_memory` passed, never mid-request.
    hidden = hidden.to(HOOK_COMPUTE_DTYPE)
    compute = [head.to(dtype=HOOK_COMPUTE_DTYPE) if hasattr(head, "to") else head for head in heads]

    def run() -> None:
        with torch.inference_mode():
            for head in compute:
                head.value_and_grad(hidden)

    return float(probe_cost._timer(run, 1, dev))


def _torch_dtype(name: Any) -> Any:
    import torch

    value = getattr(torch, str(name), None) if name else None
    return value if isinstance(value, torch.dtype) else None


def _measure_cost(heads: list[Any], device: Any, d_model: int, dtype: Any) -> dict[str, Any]:
    from miserver.services.probe_cost import device_label

    label = device_label(device)
    return {
        "device": str(device), "device_uuid": label.split(":", 1)[1] if label.startswith("cuda:") else label,
        "ms_b1": measure_steer(heads, device, d_model=d_model, rows=1, dtype=dtype),
        "ms_bn": measure_steer(heads, device, d_model=d_model, rows=COST_ROWS_N, dtype=dtype),
        "rows_n": COST_ROWS_N,
    }


def float64_bytes(head: Any) -> int:
    """Bytes of the float64 copy the hook computes with (`Composition.compute_dtype`): every Linear and LayerNorm
    number plus the standardisation's mean and std. 0 when the head is already float64 (no second copy). The hook
    memoises one such copy per armed head on the layer's device, for as long as the head is armed (review MEDIUM-2)."""
    import torch

    if getattr(head, "dtype", None) == torch.float64:
        return 0
    n = int(head.parameter_count) + int(head.mean.numel()) + int(head.std.numel())
    return 8 * n


def _free_bytes(device: Any) -> int | None:
    """Free bytes on a CUDA device (`mem_get_info`); None for a CPU device (no card budget to check)."""
    import torch

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return None
    return int(torch.cuda.mem_get_info(dev)[0])


def _check_memory(head: Any, device: Any) -> int:
    """Refuse `BARRIER_STEER_LIMIT` (reason `memory`) when the head's float64 copy does not fit the layer's card now,
    so the copy can never be the allocation that fails mid-request. Returns the bytes needed (recorded in the cost)."""
    need = float64_bytes(head)
    free = _free_bytes(device)
    if free is not None and need > free:
        raise _fix(BarrierSteerLimitError,
                   f"The barrier's float64 working copy needs {need} bytes on {device}; {free} are free.",
                   "Free memory on the layer's card (disarm a steering barrier, unload an adapter), then arm.",
                   reason="memory", f64_bytes=need, free_bytes=free, device=str(device))
    return need


# ── the definition's facts ───────────────────────────────────────────────────────────────────────────────────────


def _params(probe: Any) -> dict[str, Any]:
    return ((probe.definition or {}).get("architecture") or {}).get("params") or {}


def _steering(probe: Any) -> dict[str, Any]:
    return (probe.definition or {}).get("steering") or {}


def _merge_rule(probe: Any) -> str:
    return str(_steering(probe).get("merge_rule") or _params(probe).get("merge_rule_default") or "lse")


def _alpha_range(probe: Any) -> tuple[float, float] | None:
    rng = _steering(probe).get("alpha_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        return float(rng[0]), float(rng[1])
    return None


def _definition_head_sha(probe: Any) -> str | None:
    head = (probe.definition or {}).get("head") or {}
    return (head.get("weights_file") or {}).get("sha256")


def _identity_facts(identity: Any) -> dict[str, Any]:
    """The identity facts as stored on the row and compared at restore: every scalar field of `LoadedIdentity`."""
    import dataclasses

    raw = dataclasses.asdict(identity) if dataclasses.is_dataclass(identity) else dict(vars(identity))
    template = raw.pop("chat_template", None)
    out = {k: v for k, v in sorted(raw.items()) if v is None or isinstance(v, (str, int, float, bool))}
    out["chat_template_sha256"] = (hashlib.sha256(template.encode("utf-8")).hexdigest()
                                   if isinstance(template, str) else None)
    return out


_CLASS_HINT: Any = object()


def _fix(error_cls: type, message: str, fix: str, *, next_tool: Any = _CLASS_HINT, **details: Any) -> Exception:
    """The refusal with `details.fix` and `details.next`. `next` is the class's `next_tool` unless the site names its
    own (a `next_tools` constant, or None for "no tool fixes this"); `error.next` and `details.next` always agree."""
    exc = error_cls(message, details={**details, "fix": fix})
    if next_tool is not _CLASS_HINT:
        exc.next_tool = next_tool
    exc.details["next"] = exc.next_tool
    return exc


# ── the gates (FR-056.5) ─────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class ArmPlan:
    probe: Any
    alpha: float
    layer: int
    kappa: float
    delta: float
    merge_rule: str
    k: int
    identity: Any
    model: Any
    incumbents: list[ArmEntry]
    alpha_composed: float
    layer_constraints: int


async def _probe(session: Any, probe_id: str) -> Any:
    from miserver.db.models.probe import Probe

    probe = await session.get(Probe, probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}", details={"probe_id": probe_id})
    return probe


async def check(session: Any, probe_id: str, alpha: float | None) -> ArmPlan:
    """FR-056.5's gates in order; the first that fails raises its typed refusal with `details.fix` and `details.next`.
    Reads only; changes nothing."""
    # 1. the release setting
    if not settings.BARRIER_STEERING_ENABLED:
        raise _fix(BarrierSteerDisabledError, "Barrier steering is off in this installation (BARRIER_STEERING_ENABLED).",
                   "The operator turns BARRIER_STEERING_ENABLED on in miServer's Settings page (an agent requests it "
                   "through an approval).")
    # 1a. D28: profile scope shipped
    if not SCOPE_ENFORCED:
        raise _fix(BarrierSteerScopeUndefinedError, "Barrier steering waits for profile scope.",
                   "steering waits for profile scope (FR-056.40b)")
    probe = await _probe(session, probe_id)
    await refresh_scope(session)  # the facts' scope sentence reads the active profile as it is now
    steering = _steering(probe)
    # 2. α in (0, 1] and inside the definition's range
    if alpha is None:
        alpha = steering.get("alpha_recommended")
    rng = _alpha_range(probe)
    if alpha is not None:
        a = float(alpha)
        lo, hi = rng if rng is not None else (None, None)
        if not math.isfinite(a) or a <= 0.0 or a > 1.0 or (lo is not None and a < lo) or (hi is not None and a > hi):
            raise _fix(BarrierSteerAlphaOutOfRangeError,
                       f"alpha {a} is outside (0, 1] or the definition's range [{lo}, {hi}].",
                       "Choose an alpha inside the definition's alpha_range and (0, 1].", alpha=a, lo=lo, hi=hi)
    # 3. a transformers engine
    current = _current_loaded()
    if current is not None and not getattr(current, "supports_hooks", False):
        raise EngineUnsupportedError(
            f"The served model runs on {getattr(current, 'engine', 'another engine')!r}, which has no hook path; "
            "barrier steering needs a transformers model.",
            details={"engine": getattr(current, "engine", None), "fix": "Load a transformers model.",
                     "next": next_tools.LOAD_MODEL}, next_tool=next_tools.LOAD_MODEL)
    # 4. a model loaded and the probe's identity gate
    from miserver.services.probe_arming import identity_refusal

    identity, model, _tokenizer = await _loaded(session)
    refusal = identity_refusal(probe, identity)
    if refusal is not None:
        raise refusal
    # 5. steerable
    capabilities = getattr(probe, "capabilities", None) or {}
    if getattr(probe, "architecture_type", None) != STEERABLE_TYPE or not capabilities.get("steerable"):
        raise _fix(BarrierSteerNotSteerableError,
                   f"Probe {probe.id} ({getattr(probe, 'architecture_type', None)}) is not a steerable barrier.",
                   "Only a barrier_mlp probe with a C¹ activation can be armed to steer; arm it as a monitor instead.",
                   architecture=getattr(probe, "architecture_type", None))
    # 6. the acceptance is present
    if not steering or not steering.get("acceptance"):
        raise _fix(BarrierSteerAcceptanceMissingError,
                   f"Probe {probe.id}'s definition carries no steering acceptance.",
                   "Run miWorkbench's steering acceptance (start_barrier_acceptance) and import the definition "
                   "it exports.")
    if alpha is None:
        raise _fix(BarrierSteerAlphaOutOfRangeError, "No alpha given and the definition recommends none.",
                   "Give an alpha inside the definition's alpha_range.", alpha=None,
                   lo=rng[0] if rng else None, hi=rng[1] if rng else None)
    # 7. the acceptance names this head (070's acceptance travels inside the definition whose head it measured; its
    #    model is the definition's, checked at gate 4)
    named = _definition_head_sha(probe)
    stored = getattr(probe, "head_sha256", None)
    if not named or not stored or named != stored:
        raise _fix(BarrierSteerAcceptanceStaleError,
                   f"Probe {probe.id}'s acceptance does not name the head this server holds.",
                   "Re-run miWorkbench's steering acceptance (start_barrier_acceptance) for this head and "
                   "re-import.", differs="head_sha256", acceptance_head=named, head=stored)
    # 8. parity passed at the current base epoch: the scoring parity, and (amendment 2026-12-28) the steer parity of
    #    the sidecar the definition names; `part` says which failed
    _check_parity(probe, steering)
    params = _params(probe)
    layer, kappa, delta = int(probe.layer), float(params.get("kappa") or 0.0), float(params.get("delta") or 0.0)
    merge, k = _merge_rule(probe), int(params.get("k") or 1)
    # 9. the layer's barriers compose
    incumbents = [e for e in _ARMED.values() if e.layer == layer and e.probe_id != probe.id]
    clash = [e for e in incumbents if (e.kappa, e.delta, e.merge_rule) != (kappa, delta, merge)]
    if clash:
        raise _fix(BarrierSteerCompositionMismatchError,
                   f"Layer {layer}'s steering barriers use another kappa, delta or merge rule.",
                   "Arm barriers with equal kappa, delta and merge rule on one layer, or disarm the incumbents.",
                   layer=layer, requested={"kappa": kappa, "delta": delta, "merge_rule": merge},
                   incumbents=[{"probe_id": e.probe_id, "kappa": e.kappa, "delta": e.delta,
                                "merge_rule": e.merge_rule} for e in incumbents])
    # 10. the limits
    armed = len([pid for pid in _ARMED if pid != probe.id]) + 1
    constraints = sum(e.k for e in incumbents) + k
    if armed > settings.BARRIER_STEER_MAX_ARMED or constraints > settings.BARRIER_STEER_MAX_CONSTRAINTS:
        raise _fix(BarrierSteerLimitError, "Arming this barrier would pass a steering limit.",
                   "Disarm a steering barrier, or the operator raises the limit.", armed=armed, max_armed=settings.BARRIER_STEER_MAX_ARMED, layer_constraints=constraints,
                   max_constraints=settings.BARRIER_STEER_MAX_CONSTRAINTS)
    return ArmPlan(probe=probe, alpha=float(alpha), layer=layer, kappa=kappa, delta=delta, merge_rule=merge, k=k,
                   identity=identity, model=model, incumbents=incumbents,
                   alpha_composed=min([float(alpha), *(e.alpha for e in incumbents)]), layer_constraints=constraints)


def _check_parity(probe: Any, steering: dict[str, Any]) -> None:
    """Gate 8 (FR-056.5; amended 2026-12-28). Refuses `BARRIER_STEER_PARITY_REQUIRED` with `details.part`:

    - `steer_parity_file`: the definition names a steer-parity sidecar whose bytes have not arrived (next: upload it,
      `PUT /api/probes/{id}/weights?file=steer_parity`, MCP `miserver_upload_probe_weights`);
    - `scoring`: no passing scoring parity at the current base epoch (next: `miserver_probe_parity`);
    - `steer_parity`: the record has no steer parity for the named sidecar (`reason: not_run`; next: the parity
      check), or its cases did not reproduce (`reason: failed`, with the case count and the largest error; next:
      re-export the definition from miWorkbench, whose rule then differs from this server's)."""
    parity = getattr(probe, "parity", None) or {}
    epoch = resident_identity.base_epoch()
    ref = (steering or {}).get("parity_file") if isinstance(steering, dict) else None
    if isinstance(ref, dict) and getattr(probe, "steer_parity_state", None) != "ready":
        raise _fix(BarrierSteerParityRequiredError,
                   f"Probe {probe.id}'s steer-parity file ({ref.get('path')}) has not been uploaded, so its steering "
                   "cannot be checked.",
                   f"Upload the steer-parity file to PUT /api/probes/{probe.id}/weights?file=steer_parity (miWorkbench "
                   "sends it after the weights file), then run the probe's parity check.",
                   next_tool=next_tools.UPLOAD_PROBE_WEIGHTS, part="steer_parity_file",
                   steer_parity_state=getattr(probe, "steer_parity_state", None) or "awaiting_sidecar",
                   route=f"PUT /api/probes/{probe.id}/weights?file=steer_parity", bytes=ref.get("bytes"))
    if not parity.get("passed") or parity.get("base_epoch") != epoch:
        raise _fix(BarrierSteerParityRequiredError,
                   f"Probe {probe.id} has no passing parity at the current weights (base epoch {epoch}).",
                   "Run the probe's parity check on the served model, then arm.", part="scoring",
                   passed=bool(parity.get("passed")), parity_epoch=parity.get("base_epoch"), base_epoch=epoch)
    if isinstance(ref, dict):
        steer = parity.get("steer_parity") or {}
        if steer.get("sha256") != ref.get("sha256"):
            raise _fix(BarrierSteerParityRequiredError,
                       f"Probe {probe.id}'s last parity check did not run its steering cases.",
                       "Run the probe's parity check again: it now runs the steer-parity cases too.",
                       part="steer_parity", reason="not_run", base_epoch=epoch)
        if not steer.get("passed"):
            raise _fix(BarrierSteerParityRequiredError,
                       f"Probe {probe.id}'s steering cases did not reproduce on this server "
                       f"({len(steer.get('mismatched') or [])} of {steer.get('cases')} outside tolerance; largest "
                       f"error {steer.get('max_abs_err')}"
                       + (f"; {steer.get('reason')}" if steer.get("reason") else "") + ").",
                       "This server's steer rule does not give miWorkbench's h_new for this head: re-export the "
                       "definition from miWorkbench (its rule and this server's must agree) and import it again.",
                       next_tool=None, part="steer_parity", reason="failed", cases=steer.get("cases"),
                       mismatched=steer.get("mismatched"), max_abs_err=steer.get("max_abs_err"),
                       steer_reason=steer.get("reason"))


# ── facts (the describer's content, FR-056.6, IC-056-8) ──────────────────────────────────────────────────────────


def scope_words(probe_id: str) -> str:
    scope = _ACTIVE_SCOPE
    window = comparison_window()
    words = (f"requests served while the active profile {scope.name!r} names this barrier; no client opt-out"
             if scope is not None and probe_id in scope.barrier_ids else
             "no request now: the active profile does not name this barrier (add it to a profile's barrier_ids and "
             "activate that profile); no client opt-out")
    if window is not None:
        words += f"; a comparison window ({window['label'] or 'unlabelled'}) is in force until {window['until']}: " \
                 "nothing is steered until then"
    return words


async def facts(session: Any, plan: ArmPlan) -> dict[str, Any]:
    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    probe = plan.probe
    steering = _steering(probe)
    acceptance = steering.get("acceptance") or {}
    params = _params(probe)
    row = await _row(session, probe.id)
    derived = (probe.definition or {}).get("derived_from") or (probe.definition or {}).get("provenance", {}) or {}
    parity = getattr(probe, "parity", None) or {}
    out: dict[str, Any] = {
        "probe": {"id": probe.id, "name": probe.name},
        "architecture": {"type": probe.architecture_type, "k": plan.k,
                         "activation": (params.get("per_barrier") or {}).get("activation")},
        "layer": plan.layer,
        "kappa": plan.kappa,
        "delta": plan.delta,
        "merge_rule": plan.merge_rule,
        "alpha": plan.alpha,
        "alpha_range": list(_alpha_range(probe) or ()),
        "alpha_recommended": steering.get("alpha_recommended"),
        "acceptance": {"id": acceptance.get("id"), "completed_at": acceptance.get("completed_at"),
                       "limits": acceptance.get("limits"), "per_alpha": acceptance.get("per_alpha")},
        "parity": {"passed": bool(parity.get("passed")), "base_epoch": parity.get("base_epoch"),
                   "checked_at": parity.get("checked_at"),
                   # amendment 2026-12-28: the sidecar's cases through the served rule (null: no sidecar named)
                   "steer_parity": _steer_fact(parity.get("steer_parity"))},
        "model": _identity_facts(plan.identity),
        "lineage": derived or None,
        "incumbents": [{"probe_id": e.probe_id, "name": e.name, "alpha": e.alpha} for e in plan.incumbents],
        "alpha_composed": plan.alpha_composed,
        "cost": (row.cost if isinstance(row, BarrierSteerArm) and row.cost else
                 "measured on the layer's card when the arm runs (ms per generated position at 1 and "
                 f"{COST_ROWS_N} rows)"),
        "scope": scope_words(probe.id),
        "throughput": THROUGHPUT_WORDS,
        "failure": (f"fail mode {settings.BARRIER_STEER_FAIL_MODE}; the breaker trips after "
                    f"{settings.BARRIER_STEER_BREAKER_FAILURES} consecutive failing requests and "
                    + ("disarms the layer" if settings.BARRIER_STEER_BREAKER_DISARMS else "alerts without disarming")
                    + "; a breaker disarm needs a fresh arm"),
    }
    return out


def _steer_fact(steer: Any) -> dict[str, Any] | None:
    if not isinstance(steer, dict):
        return None
    return {"passed": bool(steer.get("passed")), "cases": steer.get("cases"), "max_abs_err": steer.get("max_abs_err"),
            "device": steer.get("device")}


def confirm_token(probe_id: str, alpha: float, fact_map: dict[str, Any]) -> str:
    """D35: the token the operator's confirm dialog sends back. It binds the confirm to the facts the operator read:
    a changed fact (another barrier armed, parity re-run) makes the old token refuse."""
    body = json.dumps({"probe_id": probe_id, "alpha": float(alpha), "facts": fact_map}, sort_keys=True, default=str)
    return hashlib.sha256(("barrier-steer-confirm:" + body).encode()).hexdigest()[:32]


async def preview(session: Any, probe_id: str, alpha: float | None) -> dict[str, Any]:
    """`GET /{probe_id}/steer/preview` (FR-056.7): gates 1–10 and the describer, read-only. A refusal is returned,
    never raised, so the dialog can show it and disable Confirm."""
    from miserver.core.errors import MiServerError

    try:
        plan = await check(session, probe_id, alpha)
    except ProbeNotFoundError:
        raise
    except MiServerError as exc:
        return {"probe_id": probe_id, "alpha": alpha, "refusal": {"code": exc.code, "message": exc.message,
                                                                   "details": exc.details or {}},
                "facts": None, "confirm_token": None}
    fact_map = await facts(session, plan)
    return {"probe_id": probe_id, "alpha": plan.alpha, "refusal": None, "facts": fact_map,
            "confirm_token": confirm_token(probe_id, plan.alpha, fact_map)}


# ── rows ─────────────────────────────────────────────────────────────────────────────────────────────────────────


async def _row(session: Any, probe_id: str) -> Any:
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    return (await session.execute(select(BarrierSteerArm).where(BarrierSteerArm.probe_id == probe_id))).scalars().first()


# ── arm (FR-056.4, .8, .9) ───────────────────────────────────────────────────────────────────────────────────────


async def arm(session: Any, probe_id: str, alpha: float | None, *, by: str, approval_id: str | None = None,
              decided_by: str | None = None) -> dict[str, Any]:
    """Arm under `hold_admission()` → `COEXISTENCE_LOCK`, re-running every gate inside. Returns the arm's status."""
    async with _inference().hold_admission():
        async with _coexistence_lock():
            plan = await check(session, probe_id, alpha)
            previous = _ARMED.get(plan.probe.id)
            if previous is not None and previous.alpha == plan.alpha:
                return {**_arm_status(previous), "changed": False}
            entry = await _install_locked(session, plan, by=by, approval_id=approval_id, decided_by=decided_by,
                                          restored=False)
    return {**_arm_status(entry), "changed": True}


def _arm_status(entry: ArmEntry) -> dict[str, Any]:
    return {"probe_id": entry.probe_id, "state": "armed", "layer": entry.layer, "alpha": entry.alpha,
            "merge_rule": entry.merge_rule, "alpha_composed": composed_alpha(
                [e for e in _ARMED.values() if e.layer == entry.layer] or [entry])}


async def _install_locked(session: Any, plan: ArmPlan, *, by: str, approval_id: str | None,
                          decided_by: str | None, restored: bool) -> ArmEntry:
    """Build, measure, install/rebuild, write the row; unwind everything on any failure after the install
    (FR-056.8, M32). The caller holds the admission slot and the coexistence lock."""
    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    probe, layer = plan.probe, plan.layer
    device = _layer_device(plan.model, layer)
    head = await _build_head(probe, device)
    f64_bytes = _check_memory(head, device)  # review MEDIUM-2: before anything is installed
    entries_before = [e for e in _ARMED.values() if e.layer == layer]
    previous = _ARMED.get(probe.id)
    cost = _measure_cost([*(e.head for e in entries_before if e.probe_id != probe.id), head], device,
                         int(getattr(probe, "d_model", 0) or getattr(head, "d_model", 1)),
                         _torch_dtype(getattr(plan.identity, "dtype", None)))
    cost["f64_bytes"] = f64_bytes
    entry = ArmEntry(probe_id=probe.id, name=probe.name, layer=layer, alpha=plan.alpha, kappa=plan.kappa,
                     delta=plan.delta, merge_rule=plan.merge_rule, k=plan.k, head=head)
    runtime = _runtime()
    entries_after = [e for e in entries_before if e.probe_id != probe.id] + [entry]
    had = runtime.composition(layer) is not None
    installed = False
    try:
        if had:
            runtime.rebuild(layer, _composition(layer, entries_after))
        else:
            runtime.install(layer, _composition(layer, entries_after), _layer_module(plan.model, layer))
        installed = True
        _ARMED[probe.id] = entry
        now = datetime.now(UTC)
        row = await _row(session, probe.id)
        values = dict(state="armed", alpha=plan.alpha, layer=layer, merge_rule=plan.merge_rule, kappa=plan.kappa,
                      delta=plan.delta, head_sha256=getattr(probe, "head_sha256", None),
                      model_identity=_identity_facts(plan.identity), base_epoch=resident_identity.base_epoch(),
                      armed_by=by, decided_by=decided_by, approval_id=approval_id, disarmed_at=None,
                      disarm_reason=None, cost=cost)
        if restored:
            values["restored_at"] = now
        else:
            values.update(armed_at=now, restored_at=None)
        if row is None:
            session.add(BarrierSteerArm(probe_id=probe.id, **values))
        else:
            for name, value in values.items():
                setattr(row, name, value)
        await session.commit()
    except BaseException:
        # THE UNWIND: the previous composition back, this arm forgotten, no row.
        if previous is not None:
            _ARMED[probe.id] = previous
        else:
            _ARMED.pop(probe.id, None)
        if installed or had:
            try:
                if entries_before:
                    runtime.rebuild(layer, _composition(layer, entries_before))
                else:
                    runtime.remove(layer)
            except Exception:  # noqa: BLE001 - the original failure is what the caller sees
                logger.error("barrier_steer_unwind_failed", probe_id=probe.id, layer=layer, exc_info=True)
        try:
            await session.rollback()
        except Exception:  # noqa: BLE001
            pass
        raise
    if restored:
        item = _event(probe.id, layer, "restored", alpha=plan.alpha)
    elif previous is not None:
        item = _event(probe.id, layer, "armed", alpha=plan.alpha, old_alpha=previous.alpha, by=by)
    else:
        item = _event(probe.id, layer, "armed", alpha=plan.alpha, by=by)
    await _persist_event(session, item)
    _bump_epoch("barrier_steer_arm")
    return entry


# ── disarm (FR-056.28 and every lifecycle path) ─────────────────────────────────────────────────────────────────


def _disarm_live(probe_ids: list[str]) -> list[ArmEntry]:
    """Remove `probe_ids` from the live state and rebuild (or remove) each layer they were on. Synchronous: the
    base-replaced callback runs it with no event loop guaranteed. Returns what was removed."""
    removed = [_ARMED.pop(pid) for pid in list(probe_ids) if pid in _ARMED]
    if not removed:
        return removed
    runtime = _runtime()
    for layer in sorted({e.layer for e in removed}):
        left = [e for e in _ARMED.values() if e.layer == layer]
        if left:
            runtime.rebuild(layer, _composition(layer, left))
        else:
            runtime.remove(layer)
    return removed


async def _mark_disarmed(session: Any, probe_ids: list[str], reason: str, *, states: tuple[str, ...] = ("armed",)
                         ) -> list[str]:
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    rows = list((await session.execute(select(BarrierSteerArm).where(
        BarrierSteerArm.probe_id.in_(probe_ids), BarrierSteerArm.state.in_(states)))).scalars().all())
    now = datetime.now(UTC)
    for row in rows:
        row.state, row.disarm_reason, row.disarmed_at = "disarmed", reason, now
    await session.commit()
    return [row.probe_id for row in rows]


async def disarm(session: Any, probe_id: str, reason: str) -> dict[str, Any]:
    """Disarm one barrier (the operator's, `operator`; an approved agent's, `agent_approved`). An unarmed probe answers
    `changed: false`. The caller holds the admission slot when traffic may be running."""
    removed = _disarm_live([probe_id])
    marked = await _mark_disarmed(session, [probe_id], reason, states=("armed", "standing"))
    changed = bool(removed or marked)
    if changed:
        await _persist_event(session, _event(probe_id, removed[0].layer if removed else None, "disarmed",
                                             reason=reason))
        _bump_epoch("barrier_steer_disarm")
    row = await _row(session, probe_id)
    return {"probe_id": probe_id, "changed": changed, "state": row.state if row is not None else "disarmed",
            "reason": (row.disarm_reason if row is not None else None) if changed else None}


async def disarm_all(session: Any, reason: str) -> list[str]:
    """Every steering barrier: live hooks first, then every `armed` row (and `standing` ones: a later load must not
    restore what the operator turned off)."""
    removed = _disarm_live(list(_ARMED))
    if removed:
        try:
            _runtime().remove_all(reason)
        except Exception:  # noqa: BLE001 - per-layer removal above already ran
            logger.warning("barrier_steer_remove_all_failed", reason=reason)
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    ids = list((await session.execute(select(BarrierSteerArm.probe_id).where(
        BarrierSteerArm.state.in_(("armed", "standing"))))).scalars().all())
    marked = await _mark_disarmed(session, ids, reason, states=("armed", "standing")) if ids else []
    items = [_event(pid, None, "disarmed", reason=reason) for pid in sorted({*(e.probe_id for e in removed), *marked})]
    if items:
        await _persist_event(session, *items)
    if removed or marked:
        _bump_epoch(f"barrier_steer_{reason}")
    return sorted({*(e.probe_id for e in removed), *marked})


async def on_setting_changed(key: str, value: Any, session: Any) -> None:
    """FR-056.2: off disarms every steering barrier (`feature_disabled`); on arms nothing. `session` is the setting
    write's own (runtime_settings.save_changes)."""
    if key != "BARRIER_STEERING_ENABLED" or bool(value):
        return
    await disarm_all(session, "feature_disabled")


#: Settings read into every composition at install (never per hook call); a write rebuilds each armed layer.
COMPOSITION_SETTINGS: tuple[str, ...] = ("BARRIER_STEER_FAIL_MODE", "BARRIER_STEER_BREAKER_FAILURES")


async def rebuild_compositions() -> list[int]:
    """056 review r2 (R2-2): `BARRIER_STEER_FAIL_MODE` and `BARRIER_STEER_BREAKER_FAILURES` take effect at the next
    request, as their settings say: every armed layer's composition is rebuilt from its live arms under
    `hold_admission()` and the coexistence lock (between requests), which also restarts its breaker count. Returns the
    layers rebuilt."""
    if not _ARMED:
        return []
    rebuilt: list[int] = []
    async with _inference().hold_admission():
        async with _coexistence_lock():
            runtime = _runtime()
            for layer in sorted({e.layer for e in _ARMED.values()}):
                if runtime.composition(layer) is None:
                    continue
                runtime.rebuild(layer, _composition(layer, [e for e in _ARMED.values() if e.layer == layer]))
                rebuilt.append(layer)
    if rebuilt:
        logger.info("barrier_steer_compositions_rebuilt", layers=rebuilt,
                    fail_mode=settings.BARRIER_STEER_FAIL_MODE,
                    breaker_failures=settings.BARRIER_STEER_BREAKER_FAILURES)
    return rebuilt


async def teardown_for_unload(session: Any) -> list[str]:
    """Unload step −2 (FR-056.29): every steering barrier disarmed `model_unloaded`, hooks removed before the
    weights move."""
    return await disarm_all(session, "model_unloaded")


def on_base_replaced(reason: str) -> None:
    """Registered with `resident_identity` (FR-056.32): inside every base replacement, before the weights move, every
    steering barrier's hook goes; the rows follow on the event loop. Never raises (a raising callback aborts the
    replacement)."""
    try:
        removed = _disarm_live(list(_ARMED))
        if not removed:
            return
        items = [_event(entry.probe_id, entry.layer, "disarmed", reason="base_replaced", replacement=reason)
                 for entry in removed]
        _bump_epoch("barrier_steer_base_replaced")
        _schedule(_persist_disarmed([e.probe_id for e in removed], "base_replaced", items))
    except Exception:  # noqa: BLE001
        logger.error("barrier_steer_base_replaced_failed", replacement=reason, exc_info=True)


async def _persist_disarmed(probe_ids: list[str], reason: str, items: tuple[dict[str, Any], ...] | list[Any] = ()
                            ) -> None:
    from miserver.db import base

    try:
        async with base.async_session_factory() as session:
            await _mark_disarmed(session, probe_ids, reason)
            if items:
                await _persist_event(session, *items)
    except Exception:  # noqa: BLE001 - startup's reset turns a left `armed` row standing; never silent
        logger.error("barrier_steer_row_write_failed", reason=reason, probe_ids=probe_ids, exc_info=True)


resident_identity.register_on_base_replaced(on_base_replaced)


# ── breaker (FR-056.25/.26; FTASKS 6.6) ──────────────────────────────────────────────────────────────────────────


def on_breaker(layer: int, probe_ids: Any) -> None:
    """The runtime's breaker callback (`set_breaker_callback`): a layer tripped. With `BARRIER_STEER_BREAKER_DISARMS`
    false (shipped, O5) it raises the alert event and disarms nothing; true, the layer's barriers are disarmed
    `breaker` by a task that waits for the admission slot (so after the tripping request released it)."""
    ids = [str(p) for p in (probe_ids or ())]
    trip = _event(",".join(ids), int(layer), "breaker_tripped", disarms=bool(settings.BARRIER_STEER_BREAKER_DISARMS))
    _schedule(_store_events(trip))
    try:  # FR-056.38: the breaker-trip counter, one per barrier on the tripped layer
        from miserver.telemetry import counters

        for pid in ids:
            entry = _ARMED.get(pid)
            counters.STORE.count_breaker_trip(pid, int(layer), entry.merge_rule if entry else "lse")
    except Exception:  # noqa: BLE001 - telemetry never breaks the breaker
        logger.error("barrier_steer_breaker_count_failed", exc_info=True)
    if settings.BARRIER_STEER_BREAKER_DISARMS:
        _schedule(_breaker_disarm(ids))


async def _breaker_disarm(probe_ids: list[str]) -> None:
    from miserver.db import base

    try:
        async with _inference().hold_admission(), base.async_session_factory() as session:
            for pid in probe_ids:
                await disarm(session, pid, "breaker")
    except Exception:  # noqa: BLE001
        logger.error("barrier_steer_breaker_disarm_failed", probe_ids=probe_ids, exc_info=True)


def wire_breaker() -> bool:
    """Register `on_breaker` with the runtime (FTASKS 6.6). True when wired."""
    try:
        runtime = _runtime()
    except ImportError:
        return False
    runtime.set_breaker_callback(on_breaker)
    return True


try:
    wire_breaker()
except Exception:  # noqa: BLE001 - the runtime module is built beside this one; a missing one is logged
    logger.warning("barrier_steer_breaker_not_wired")


# ── lifetime counters (FPRD 056 §5: "lifetime totals, updated at finish") ────────────────────────────────────────

COUNTER_KEYS = ("requests", "evaluated", "violated", "steered", "failures")
_FLUSHING = False


def count_request(snapshot: Any) -> None:
    """Add one finished request to each barrier that ran or failed in it, then save. Called after the slot is
    released, beside the breaker (`inference_service._barrier_after_request`). Counts only, never text. The barriers
    of one layer share that layer's counts, as the header does. Totals run over the row's life, across re-arms."""
    for m in getattr(snapshot, "members", ()) or ():
        if not (m.evaluated or m.failed):
            continue
        one = {"requests": 1, "evaluated": m.evaluated, "violated": m.violated, "steered": m.steered,
               "failures": int(m.failed)}
        for pid in m.probe_ids:
            total = _UNSAVED.setdefault(str(pid), dict.fromkeys(COUNTER_KEYS, 0))
            for key, n in one.items():
                total[key] += int(n)
    if _UNSAVED and not _FLUSHING:
        _schedule(_save_counters())


async def _save_counters() -> None:
    """Move `_UNSAVED` into the rows. One writer at a time, so a burst of requests shares a commit and no total is
    lost; what a failed write held stays in memory for the next request's save."""
    global _FLUSHING
    from miserver.db import base

    if _FLUSHING:
        return
    _FLUSHING = True
    try:
        while _UNSAVED:
            batch = {pid: dict(counts) for pid, counts in _UNSAVED.items()}
            totals: dict[str, tuple[int, dict[str, int]]] = {}
            async with base.async_session_factory() as session:
                for pid, counts in batch.items():
                    row = await _row(session, pid)
                    if row is not None:  # a deleted probe has no row: its counts go with it
                        _SAVED[pid] = (row.id, _add_counts(row.counters, None))
                        row.counters = _add_counts(row.counters, counts)
                        totals[pid] = (row.id, row.counters)
                await session.commit()
                _SAVED.update(totals)  # with `_UNSAVED` below: no await between them
                for pid, counts in batch.items():
                    left = {k: n - counts[k] for k, n in _UNSAVED.get(pid, counts).items()}
                    if any(left.values()):
                        _UNSAVED[pid] = left
                    else:
                        _UNSAVED.pop(pid, None)
    except Exception:  # noqa: BLE001 - counting never breaks serving; the counts are kept for the next save
        logger.error("barrier_steer_counters_write_failed", exc_info=True)
    finally:
        _FLUSHING = False


def _add_counts(stored: dict[str, Any] | None, more: dict[str, int] | None) -> dict[str, int]:
    return {k: int((stored or {}).get(k, 0) or 0) + int((more or {}).get(k, 0)) for k in COUNTER_KEYS}


def counters_of(probe_id: str, row: Any) -> dict[str, int]:
    """A barrier's lifetime totals: the saved ones, plus what is not saved yet. Zeros before its first request."""
    saved = row.counters if row is not None else None
    if row is not None and probe_id in _SAVED and _SAVED[probe_id][0] == row.id:
        saved = _SAVED[probe_id][1]
    return _add_counts(saved, _UNSAVED.get(probe_id))


# ── restart and restore (FR-056.30, FR-056.31) ───────────────────────────────────────────────────────────────────


#: Seam: `(session, probe, identity, model, tokenizer) -> passed`. The default runs 055's parity engine inside one
#: admission slot, unsteered, and stamps the stored verdict with the current base epoch.
ParityRunner = Callable[[Any, Any, Any, Any, Any], Awaitable[bool]]


async def run_parity(session: Any, probe: Any, identity: Any, model: Any, tokenizer: Any) -> bool:
    from miserver.core.config import settings as _settings
    from miserver.services.probe_arm_bridge import build_parity_forward, build_probe_encoder
    from miserver.services.probe_arming import armed_probe_from_row, verified_head_tensors
    from miserver.services.probe_parity import ProbeParityEngine, model_summary

    armed = armed_probe_from_row(probe, encoder=await build_probe_encoder(probe), windows=[],
                                 tensors=await verified_head_tensors(probe))
    tolerance = max(float((probe.definition.get("test_vectors") or {}).get("tolerance", 0.0) or 0.0),
                    _settings.PROBE_PARITY_TOLERANCE)
    from miserver.services import barrier_steer_parity

    forward = build_parity_forward(model, probe.layer)
    executor = _inference().run_model_work
    epoch, report = await executor(barrier_steer_parity.at_epoch(lambda: ProbeParityEngine(forward).run(
        armed, probe.definition, tolerance=tolerance, tokenizer=tokenizer, loaded_dtype=identity.dtype,
        loaded_quantization=identity.quantization,
        model=model_summary(identity, weights=resident_identity.served_weights()))))
    # amendment 2026-12-28: the same record every parity writer stores (base epoch, and the steer parity).
    probe.parity = await barrier_steer_parity.stamp(probe, report.as_details(), model=model, executor=executor,
                                                    epoch=epoch)
    await session.commit()
    return bool(report.passed) and barrier_steer_parity.steer_passed(probe, probe.parity)


_parity_runner: ParityRunner = run_parity


async def restore_standing(model_id: Any = None, *, parity: ParityRunner | None = None) -> list[dict[str, Any]]:
    """Each `standing` row: same identity and head SHA-256 → parity → re-armed (`restored_at`, event `restored`),
    else `disarmed` (`identity_changed` / `restore_parity_failed`). "Any load decides every standing row" (FTDD §6.7).
    Never raises."""
    from sqlalchemy import select

    from miserver.db import base
    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    outcomes: list[dict[str, Any]] = []
    runner = parity or _parity_runner
    try:
        async with base.async_session_factory() as session:
            await refresh_scope(session)
            rows = list((await session.execute(select(BarrierSteerArm).where(
                BarrierSteerArm.state == "standing"))).scalars().all())
            if not rows:
                return outcomes
            identity, model, tokenizer = await _loaded(session)
            facts_now = _identity_facts(identity)
            for row in rows:
                outcome = await _restore_one(session, row, identity, model, tokenizer, facts_now, runner)
                outcomes.append(outcome)
    except Exception:  # noqa: BLE001 - never raises
        logger.error("barrier_steer_restore_failed", model_id=model_id, exc_info=True)
    return outcomes


async def _restore_one(session: Any, row: Any, identity: Any, model: Any, tokenizer: Any,
                       facts_now: dict[str, Any], runner: ParityRunner) -> dict[str, Any]:
    from miserver.db.models.probe import Probe

    probe_id = row.probe_id
    try:
        probe = await session.get(Probe, probe_id)
        if probe is None:
            reason = "probe_missing"
        elif row.model_identity != facts_now or row.head_sha256 != getattr(probe, "head_sha256", None):
            reason = "identity_changed"
        elif not await runner(session, probe, identity, model, tokenizer):
            reason = "restore_parity_failed"
        else:
            reason = None
        if reason is None:
            async with _inference().hold_admission(), _coexistence_lock():
                plan = await check(session, probe_id, row.alpha)
                await _install_locked(session, plan, by=row.armed_by, approval_id=row.approval_id,
                                      decided_by=row.decided_by, restored=True)
            return {"probe_id": probe_id, "outcome": "restored"}
    except Exception as exc:  # noqa: BLE001 - a gate that no longer holds disarms with its code
        code = str(getattr(exc, "code", "") or "")
        reason = ("restore_parity_failed" if code in ("BARRIER_STEER_PARITY_REQUIRED", "PROBE_PARITY_FAILED") else
                  "identity_changed" if code in ("PROBE_MODEL_MISMATCH", "PROBE_DTYPE_MISMATCH",
                                                 "LAYER_MEANING_CHANGED", "BARRIER_STEER_ACCEPTANCE_STALE") else
                  "restore_refused")
        logger.warning("barrier_steer_restore_refused", probe_id=probe_id, error=type(exc).__name__)
        try:
            await session.rollback()
        except Exception:  # noqa: BLE001
            pass
    await _mark_disarmed(session, [probe_id], reason, states=("standing",))
    await _persist_event(session, _event(probe_id, row.layer, "restore_refused", reason=reason))
    return {"probe_id": probe_id, "outcome": "disarmed", "reason": reason}


def schedule_restore(model_id: Any) -> None:
    """What `ModelService._update_load_complete` calls (FR-056.31): the restore runs as a task on the event loop and
    takes the admission slot itself once the load has released it. Never raises."""
    try:
        _schedule(restore_standing(model_id))
    except Exception:  # noqa: BLE001
        logger.error("barrier_steer_restore_not_scheduled", model_id=model_id, exc_info=True)


#: `main.STALE_STATE_RESETS` entry (IC-056-14): a restart empties the runtime, so every `armed` row is `standing`.
STALE_RESET = (
    "reset_barrier_steer_standing",
    "UPDATE barrier_steer_arms SET state = 'standing' WHERE state = 'armed'",
    "barrier_steer_arms",
)


# ── scope (FR-056.40, .40a, .40b) ────────────────────────────────────────────────────────────────────────────────


async def refresh_scope(session: Any) -> ActiveScope | None:
    """Re-read the active profile's `barrier_ids` into the cache `in_scope` reads. Called by every write that can
    change it (profile activate, deactivate, update, delete), at arm and at restore. Fail-closed on error."""
    global _ACTIVE_SCOPE
    from sqlalchemy import select

    from miserver.db.models.profile import Profile

    try:
        row = (await session.execute(select(Profile).where(Profile.is_active.is_(True)))).scalars().first()
    except Exception:  # noqa: BLE001
        logger.error("barrier_steer_scope_read_failed", exc_info=True)
        _ACTIVE_SCOPE = None
        return None
    _ACTIVE_SCOPE = (None if row is None else ActiveScope(
        profile_id=row.id, name=row.name, barrier_ids=frozenset(str(x) for x in (row.barrier_ids or ()))))
    return _ACTIVE_SCOPE


async def refresh_scope_now() -> ActiveScope | None:
    """`refresh_scope` in its own session: what the profile routes call after a write commits."""
    from miserver.db import base

    async with base.async_session_factory() as session:
        return await refresh_scope(session)


def set_active_scope(scope: ActiveScope | None) -> None:
    global _ACTIVE_SCOPE
    _ACTIVE_SCOPE = scope


def active_scope() -> ActiveScope | None:
    return _ACTIVE_SCOPE


def comparison_window(now: datetime | None = None) -> dict[str, Any] | None:
    """FR-056.40a: `{until, label}` while `BARRIER_STEER_COMPARISON_UNTIL` is in the future, else None (it lapses on its
    own)."""
    until = settings.BARRIER_STEER_COMPARISON_UNTIL
    if until is None:
        return None
    now = now or datetime.now(UTC)
    if until.tzinfo is None:
        until = until.replace(tzinfo=UTC)
    if now >= until:
        return None
    return {"until": until.isoformat(), "label": settings.BARRIER_STEER_COMPARISON_LABEL}


def comparison_label(now: datetime | None = None) -> str | None:
    """The `comparison=<label>` the ledger and header carry while the window is in force."""
    window = comparison_window(now)
    if window is None:
        return None
    return window["label"] or "comparison"


def scoped_probe_ids(request: Any = None, now: datetime | None = None) -> frozenset[str]:
    """THE scope rule (FR-056.40), read once per request at admission (`SteeringMixin._open_barrier_scope`, which opens
    the ledger with only these barriers): none in a comparison window; otherwise the armed barriers the ACTIVE
    profile names. The request's own fields never widen or narrow it (no client opt-out, O3; a body `profile`
    does not change barrier scope, D28)."""
    if comparison_window(now) is not None:
        return frozenset()
    scope = _ACTIVE_SCOPE
    if scope is None:
        return frozenset()
    return frozenset(pid for pid in _ARMED if pid in scope.barrier_ids)


def in_scope(request: Any = None, probe_id: str | None = None, now: datetime | None = None) -> bool:
    """`scoped_probe_ids` as a yes/no. With `probe_id`: whether that barrier acts on this request; without: whether any
    armed barrier does."""
    scoped = scoped_probe_ids(request, now)
    if probe_id is not None:
        return probe_id in scoped
    return bool(scoped)


# ── status (FR-056.42, FR-056.43) ────────────────────────────────────────────────────────────────────────────────


async def status(session: Any) -> dict[str, Any]:
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    rows = {r.probe_id: r for r in (await session.execute(select(BarrierSteerArm))).scalars().all()}
    try:
        runtime = _runtime()
        observed = runtime.observed_ms_per_position()
    except Exception:  # noqa: BLE001 - the runtime module may be absent; status still answers
        observed = None
    layers: list[dict[str, Any]] = []
    for layer in sorted({e.layer for e in _ARMED.values()}):
        entries = [e for e in _ARMED.values() if e.layer == layer]
        first = entries[0]
        layers.append({
            "layer": layer, "merge_rule": first.merge_rule, "kappa": first.kappa, "delta": first.delta,
            "alpha_composed": composed_alpha(entries), "constraints": sum(e.k for e in entries),
            "barriers": [_barrier_view(e, rows.get(e.probe_id)) for e in entries],
        })
    standing = [_row_view(r) for r in rows.values() if r.state == "standing"]
    disarmed = sorted((r for r in rows.values() if r.state == "disarmed" and r.disarmed_at is not None),
                      key=lambda r: r.disarmed_at, reverse=True)[:20]
    scope = _ACTIVE_SCOPE
    return {
        "enabled": bool(settings.BARRIER_STEERING_ENABLED),
        "fail_mode": settings.BARRIER_STEER_FAIL_MODE,
        "limits": {"max_armed": settings.BARRIER_STEER_MAX_ARMED,
                   "max_constraints": settings.BARRIER_STEER_MAX_CONSTRAINTS,
                   "breaker_failures": settings.BARRIER_STEER_BREAKER_FAILURES,
                   "breaker_disarms": bool(settings.BARRIER_STEER_BREAKER_DISARMS),
                   "qp_iters": settings.BARRIER_STEER_QP_ITERS},
        "scope": {"profile_id": scope.profile_id if scope else None, "profile": scope.name if scope else None,
                  "barrier_ids": sorted(scope.barrier_ids) if scope else [],
                  "comparison": comparison_window()},
        "observed_ms_per_position": observed,
        "layers": layers,
        "standing": standing,
        "recent_disarms": [_row_view(r) for r in disarmed],
        "recent_events": await list_events(session, 50),
    }


def summary() -> dict[str, Any]:
    """`miserver_status.barrier_steering` (FR-056.43): no database read."""
    return {"enabled": bool(settings.BARRIER_STEERING_ENABLED), "armed": len(_ARMED),
            "layers": sorted({e.layer for e in _ARMED.values()})}


def _iso(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, datetime) else None


def _barrier_view(entry: ArmEntry, row: Any) -> dict[str, Any]:
    cost = (row.cost or {}) if row is not None else {}
    return {"probe_id": entry.probe_id, "name": entry.name, "alpha": entry.alpha, "state": "armed",
            "armed_at": _iso(row.armed_at) if row is not None else _iso(entry.armed_at),
            "restored_at": _iso(row.restored_at) if row is not None else None,
            "by": row.armed_by if row is not None else None,
            "cost_ms_b1": cost.get("ms_b1"), "cost_ms_bn": cost.get("ms_bn"),
            "cost_device": cost.get("device_uuid"), "cost_f64_bytes": cost.get("f64_bytes"),
            "counters": counters_of(entry.probe_id, row)}


def _row_view(row: Any) -> dict[str, Any]:
    return {"probe_id": row.probe_id, "layer": row.layer, "alpha": row.alpha, "state": row.state,
            "armed_at": _iso(row.armed_at), "disarmed_at": _iso(row.disarmed_at), "reason": row.disarm_reason,
            "by": row.armed_by}


# ── delete / replace refusal (FR-056.33) ─────────────────────────────────────────────────────────────────────────


async def refuse_if_armed(session: Any, probe_id: str, what: str) -> None:
    """`BARRIER_STEER_ARMED` while the probe is armed to steer (live, or a `standing` row a load would restore)."""
    row = await _row(session, probe_id) if session is not None else None
    if probe_id in _ARMED or (row is not None and row.state in ("armed", "standing")):
        raise _fix(BarrierSteerArmedError, f"Probe {probe_id} is armed to steer; disarm it before you {what}.",
                   "Disarm the steering barrier first.", probe_id=probe_id)

