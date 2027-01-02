"""Steer parity: miWorkbench's sidecar cases, run through the steer rule as this server serves it (056, amendment
2026-12-28; miWorkbench 070 D070-14).

A steerable barrier's definition names a sidecar, `steering.parity_file` (`<stem>.steer-parity.safetensors`): n
cases `case.{i}.h_prev|h_t|h_new`, each float32 `[d_model]`, where `h_new` is what miWorkbench's reference
(`backend/src/ml/barrier_steer.py` `steer_step`) wrote for `(h_prev, h_t)` at the definition's α
(`steering.alpha_recommended`), κ and δ (`architecture.params`) and merge rule (`steering.merge_rule`). The bytes
arrive through `PUT /api/probes/{id}/weights?file=steer_parity` (or the Hub import) into the head store.

`check()` runs every case through `barrier_steer_hooker.steer_rows` (THE hook's arithmetic: the same function the
hook calls) on a `Composition` built by `barrier_steer_arming._composition` (the arm's own constructor: one head, the
definition's α, κ, δ and merge rule, the served `BARRIER_STEER_QP_ITERS`) from the stored, re-verified head, on the
probe's layer's device (the CPU when the card has no room for the float64 copy, said in `device_note`). The float32
result is compared with the sidecar's `h_new` at the tolerance the barrier-steer goldens use
(`tests/unit/ml/test_barrier_steer_cases.py`: rel 1e-5, abs 1e-6, element-wise). Every case must agree.

The outcome goes into the probe's parity record as `steer_parity` (`stamp`), beside the scoring report and the base
epoch it was taken at; arming to steer (FR-056.5 gate 8) requires it passed for the sidecar the definition names.
It never raises: a monitor arm or a parity check is never refused because the steering check could not run; the
record says why (`reason`).
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, TypeVar

import structlog

from miserver.services import resident_identity

logger = structlog.get_logger()

#: The barrier-steer goldens' tolerance (`test_barrier_steer_cases.close`): |a − b| ≤ ATOL + RTOL·|b|, element-wise.
RTOL = 1e-5
ATOL = 1e-6
STEER_RULE = "mi.barrier-steer/1"
#: The refusal codes a record's `reason` can carry (null when the cases were compared).
REASONS = ("awaiting_sidecar", "sidecar_unverified", "steer_failed")

Executor = Callable[[Callable[[], Any]], Awaitable[Any]]


def parity_file_of(definition: Any) -> dict[str, Any] | None:
    """`steering.parity_file` of a stored definition, or None (no steering block, or no sidecar named)."""
    steering = (definition or {}).get("steering") if isinstance(definition, dict) else None
    ref = (steering or {}).get("parity_file") if isinstance(steering, dict) else None
    return ref if isinstance(ref, dict) and ref.get("sha256") else None


def _base(probe: Any, ref: dict[str, Any]) -> dict[str, Any]:
    from miserver.services import barrier_steer_arming as arming

    params = arming._params(probe)
    steering = arming._steering(probe)
    return {
        "passed": False, "reason": None, "error": None, "rule": STEER_RULE, "sha256": str(ref["sha256"]),
        "cases": 0, "steered": 0, "mismatched": [], "max_abs_err": None, "worst_case": None,
        "rtol": RTOL, "atol": ATOL,
        "alpha": float(steering.get("alpha_recommended") or 0.0), "kappa": float(params.get("kappa") or 0.0),
        "delta": float(params.get("delta") or 0.0), "merge_rule": arming._merge_rule(probe),
        "qp_iters": None, "device": None, "device_note": None,
    }


def compare(comp: Any, sidecar: dict[str, Any], n: int) -> dict[str, Any]:
    """The n cases through `steer_rows` on `comp`, against the sidecar's `h_new`. Host reads are fine here: this is a
    check, not the hook."""
    import torch

    from miserver.ml.barrier_steer_hooker import steer_rows

    dev = comp.device

    def stack(part: str) -> Any:
        return torch.stack([sidecar[f"case.{i}.{part}"].to(torch.float32) for i in range(n)]).to(dev)

    h_prev, h_t, want = stack("h_prev"), stack("h_t"), stack("h_new")
    with torch.inference_mode():
        step, out, _out_c, _hc = steer_rows(comp, h_t, h_prev.to(comp.compute_dtype))
        got = out.to(torch.float64)
        ref = want.to(torch.float64)
        err = (got - ref).abs()
        within = (err <= ATOL + RTOL * ref.abs()) & torch.isfinite(got) & torch.isfinite(ref)
        ok = within.all(dim=-1)
        per_case = torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf"))).amax(dim=-1)
    mismatched = [i for i in range(n) if not bool(ok[i])]
    worst = int(torch.argmax(per_case)) if n else None
    max_err = float(per_case.max()) if n else None
    return {"passed": n > 0 and not mismatched, "cases": n, "steered": int(step.steered.sum()),
            "mismatched": mismatched, "max_abs_err": max_err if max_err is None or max_err != float("inf") else None,
            "worst_case": worst, "qp_iters": int(comp.qp_iters), "device": str(dev)}


async def check(probe: Any, *, model: Any, executor: Executor) -> dict[str, Any] | None:
    """The probe's steer parity, or None when its definition names no sidecar. Never raises."""
    ref = parity_file_of(getattr(probe, "definition", None))
    if ref is None:
        return None
    record = _base(probe, ref)
    if getattr(probe, "steer_parity_state", None) != "ready":
        return {**record, "reason": "awaiting_sidecar"}
    n = len(ref.get("tensors") or ()) // 3
    try:
        from miserver.core.errors import MiServerError
        from miserver.services.probe_head_store import get_probe_head_store

        try:
            sidecar = await get_probe_head_store().load_verified(str(ref["sha256"]), label="steer-parity file")
        except MiServerError as exc:
            return {**record, "reason": "sidecar_unverified", "error": exc.code}
        outcome = await executor(await _runner(probe, model, sidecar, n))
    except Exception as exc:  # noqa: BLE001 - a steering check that cannot run is a failed record, never a raise
        logger.warning("barrier_steer_parity_failed", probe_id=getattr(probe, "id", None), error=type(exc).__name__)
        return {**record, "reason": "steer_failed", "error": type(exc).__name__}
    return {**record, **outcome}


async def _runner(probe: Any, model: Any, sidecar: dict[str, Any], n: int) -> Callable[[], dict[str, Any]]:
    """Read the verified head (async, on the CPU) and return the synchronous compare the executor runs on the
    layer's device."""
    import torch

    from miserver.services import barrier_steer_arming as arming

    head = await arming._build_head(probe, torch.device("cpu"))
    layer = int(probe.layer)
    params, steering = arming._params(probe), arming._steering(probe)
    try:
        device = arming._layer_device(model, layer)
    except Exception:  # noqa: BLE001 - no layer to read: the CPU
        device = torch.device("cpu")

    def run() -> dict[str, Any]:
        dev, note = device, None
        free = arming._free_bytes(dev)
        # The head's float32 copy on the card plus the float64 copy the composition computes with.
        need = arming.float64_bytes(head) * 3 // 2
        if free is not None and need > free:
            dev, note = torch.device("cpu"), f"the layer's card had {free} bytes free, {need} needed; run on the CPU"
        entry = arming.ArmEntry(
            probe_id=probe.id, name=probe.name, layer=layer, alpha=float(steering.get("alpha_recommended")),
            kappa=float(params.get("kappa") or 0.0), delta=float(params.get("delta") or 0.0),
            merge_rule=arming._merge_rule(probe), k=int(params.get("k") or 1), head=head.to_device(dev))
        comp = arming._composition(layer, [entry])
        return {**compare(comp, sidecar, n), "device_note": note}

    return run


_T = TypeVar("_T")


def at_epoch(fn: Callable[[], _T]) -> Callable[[], tuple[int, _T]]:
    """`fn` with the base epoch read IN ITS SLOT, before it runs: `(epoch, fn())`. Each parity writer runs its scoring
    forward through this and hands the epoch to `stamp` (056 review r2, R2-3: the epoch used to be read after the
    slot was released, so a base replaced in between stamped the OLD weights' verdict with the NEW epoch, and gate 8
    accepted it)."""
    def run() -> tuple[int, _T]:
        epoch = resident_identity.base_epoch()
        return epoch, fn()

    return run


async def stamp(probe: Any, details: dict[str, Any], *, model: Any, executor: Executor, epoch: int) -> dict[str, Any]:
    """The parity record as stored on `probes.parity`: the scoring report's details, the base epoch its forward ran at
    (`epoch`, read in the forward's slot by `at_epoch`; FR-056.5 gate 8), and `steer_parity` when the definition names
    a sidecar. Every writer of the record calls this (the parity route, the monitor arm, the steering restore), so none
    drops a key another reads. A base replaced after the forward leaves `epoch` behind the current one: gate 8 refuses
    and asks for the check again (never the reverse)."""
    record = {**details, "base_epoch": int(epoch)}
    steer = await check(probe, model=model, executor=executor)
    if steer is not None:
        record["steer_parity"] = steer
    return record


def steer_passed(probe: Any, record: dict[str, Any] | None) -> bool:
    """True when the definition names no sidecar, or the record's `steer_parity` passed for the one it names."""
    ref = parity_file_of(getattr(probe, "definition", None))
    if ref is None:
        return True
    steer = (record or {}).get("steer_parity") or {}
    return bool(steer.get("passed")) and steer.get("sha256") == ref.get("sha256")
