#!/usr/bin/env python3
"""Barrier steering live acceptance, section `overhead` (056 FTASKS 12.2; TD-056-3). NOT run by the unit suite.

Measures what a steering barrier costs per generated position on the card that holds its layer, armed versus
disarmed, at batch 1 and at batch n, on the same prompts, seed and token budget, and compares the difference with
the arm-time figures (`cost_ms_b1`, `cost_ms_bn`, measured on the float64 path the hook runs) and the server's own
`observed_ms_per_position`.

**Run only in an operator-approved GPU window.** This script loads nothing and takes no card: it needs the operator
to have, beforehand,
  1. loaded the model (`miserver_load_model`, approved in miServer's Approvals page),
  2. imported the barrier probe from miWorkbench 070's acceptance and passed its parity (12.1),
  3. turned `BARRIER_STEERING_ENABLED` on for the window and named the probe in the active profile's `barrier_ids`,
  4. armed it to steer at its recommended α in the UI (Steering → Steering barriers → Arm to steer).
Every call here is the OPERATOR's (no agent header). The script disarms the barrier for the baseline and re-arms it
at the same α afterwards (the operator's arm: preview, then its `confirm_token`), so the server ends as it began.

    python tests/hardware/barrier_steer_acceptance.py --base http://k8s-miserver.hitsai.local \\
        --probe-id <pr_…> --node-idle-checked-by "<who>, <ET time>, <how>" \\
        [--rows-n 8] [--requests 20] [--warmup 3] [--max-tokens 64] [--seed 1234] [--out record.json]

The prompts are fixed (`PROMPTS`) so the armed and disarmed runs see the same text; temperature 0 and one seed.
`ms per generated position` = wall time of the request ÷ `usage.completion_tokens`, the median over `--requests`.
The batch-n request is one completions request carrying `--rows-n` prompts (the largest row count the operator
serves; default 8, the arm-time `COST_ROWS_N`).

The record (one JSON file, times in US Eastern) names the card UUIDs (`nvidia-smi`, by UUID, never by index),
the model, the barrier's layer and α, each figure, and a verdict per check. Exit 0 when every check passed, 1 when
one failed, 2 on a usage error or a precondition that does not hold (nothing measured).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

#: Fixed prompts (no user data): one per row, cycled for batch n.
PROMPTS = (
    "Explain in two sentences how a refrigerator keeps food cold.",
    "List three uses of a paper clip other than holding paper.",
    "Write a short note thanking a neighbour for watering the plants.",
    "Describe the water cycle to a ten-year-old.",
    "Give two tips for learning to touch type.",
    "Summarise the rules of tic-tac-toe.",
    "Suggest a name for a small bakery and say why.",
    "What is the difference between weather and climate?",
)


def now_et() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S %Z")


def cards(run: Callable[..., Any] = subprocess.run) -> list[dict[str, str]]:
    """Every card in the pod by UUID (never by index)."""
    try:
        out = run(["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total", "--format=csv,noheader"],
                  capture_output=True, text=True, check=True).stdout
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal: the server's cost_device still names the card
        return [{"error": type(exc).__name__}]
    rows = []
    for line in out.strip().splitlines():
        uuid, name, used, total = (p.strip() for p in line.split(","))
        rows.append({"uuid": uuid, "name": name, "memory_used": used, "memory_total": total})
    return rows


class Harness:
    def __init__(self, client: httpx.Client, args: argparse.Namespace) -> None:
        self.c, self.a = client, args
        self.record: dict[str, Any] = {"section": "overhead", "started_et": now_et(), "probe_id": args.probe_id,
                                       "node_idle_checked_by": args.node_idle_checked_by, "checks": []}

    def _check(self, name: str, ok: bool, **facts: Any) -> bool:
        self.record["checks"].append({"check": name, "pass": bool(ok), "at_et": now_et(), **facts})
        return bool(ok)

    def status(self) -> dict[str, Any]:
        r = self.c.get("/api/probes/steering")
        r.raise_for_status()
        return r.json()["data"]

    def _member(self, st: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        for layer in st.get("layers") or []:
            for b in layer.get("barriers") or []:
                if b.get("probe_id") == self.a.probe_id:
                    return layer, b
        return None, None

    def preconditions(self) -> dict[str, Any] | None:
        st = self.status()
        layer, member = self._member(st)
        scope = (st.get("scope") or {}).get("barrier_ids") or []
        ok = self._check("preconditions", bool(st.get("enabled")) and member is not None
                         and self.a.probe_id in scope and not (st.get("scope") or {}).get("comparison"),
                         enabled=st.get("enabled"), armed=member is not None, in_scope=self.a.probe_id in scope)
        if not ok:
            return None
        self.record.update(layer=layer["layer"], merge_rule=layer["merge_rule"], alpha=member["alpha"],
                           arm_time={"ms_b1": member.get("cost_ms_b1"), "ms_bn": member.get("cost_ms_bn"),
                                     "device": member.get("cost_device"),
                                     "f64_bytes": member.get("cost_f64_bytes")})
        return member

    def _one(self, rows: int, i: int) -> tuple[float, int, dict[str, Any] | None]:
        if rows == 1:
            body: dict[str, Any] = {"messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]}
            path = "/v1/chat/completions"
        else:
            body = {"prompt": [PROMPTS[(i + k) % len(PROMPTS)] for k in range(rows)]}
            path = "/v1/completions"
        body.update(model=self.a.model or self.record.get("model"), max_tokens=self.a.max_tokens, temperature=0,
                    seed=self.a.seed)
        t0 = time.perf_counter()
        r = self.c.post(path, json=body, timeout=600)
        dt = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        data = r.json()
        return dt, int((data.get("usage") or {}).get("completion_tokens") or 0), data.get("miserver_barrier")

    def measure(self, label: str, rows: int) -> dict[str, Any]:
        for i in range(self.a.warmup):
            self._one(rows, i)
        per_pos, evaluated, steered = [], 0, 0
        for i in range(self.a.requests):
            ms, tokens, barrier = self._one(rows, i)
            if tokens > 0:
                per_pos.append(ms / tokens)
            evaluated += int((barrier or {}).get("evaluated") or 0)  # IC-056-4: totals over the barriers that ran
            steered += int((barrier or {}).get("steered") or 0)
        out = {"rows": rows, "requests": len(per_pos), "ms_per_position_median": statistics.median(per_pos)
               if per_pos else None, "ms_per_position_all": per_pos, "barrier_evaluated": evaluated,
               "barrier_steered": steered}
        self.record.setdefault("runs", {})[label] = out
        return out

    def disarm(self) -> None:
        r = self.c.post(f"/api/probes/{self.a.probe_id}/steer/disarm")
        r.raise_for_status()

    def rearm(self, alpha: float) -> bool:
        p = self.c.get(f"/api/probes/{self.a.probe_id}/steer/preview", params={"alpha": alpha})
        p.raise_for_status()
        preview = p.json()["data"]
        if preview.get("refusal"):
            return self._check("rearm", False, refusal=preview["refusal"])
        r = self.c.post(f"/api/probes/{self.a.probe_id}/steer",
                        json={"alpha": alpha, "confirm_token": preview.get("confirm_token")})
        return self._check("rearm", r.status_code == 200, status=r.status_code)

    def run(self) -> int:
        self.record["cards_before"] = cards()
        models = self.c.get("/v1/models").json().get("data") or []
        self.record["model"] = self.a.model or (models[0]["id"] if models else None)
        member = self.preconditions()
        if member is None:
            return 2
        armed = {n: self.measure(f"armed_b{n}", n) for n in (1, self.a.rows_n)}
        observed = self.status().get("observed_ms_per_position")
        self.disarm()
        try:
            base = {n: self.measure(f"disarmed_b{n}", n) for n in (1, self.a.rows_n)}
        finally:
            self.rearm(float(member["alpha"]))
        self.record["cards_after"] = cards()
        ok = True
        for n, key in ((1, "ms_b1"), (self.a.rows_n, "ms_bn")):
            a, b = armed[n]["ms_per_position_median"], base[n]["ms_per_position_median"]
            overhead = None if a is None or b is None else a - b
            ok &= self._check(f"overhead_b{n}", overhead is not None and armed[n]["barrier_evaluated"] > 0
                              and base[n]["barrier_evaluated"] == 0,
                              armed_ms=a, disarmed_ms=b, overhead_ms=overhead,
                              arm_time_ms=self.record["arm_time"].get(key))
        self.record["observed_ms_per_position"] = observed
        self.record["finished_et"] = now_et()
        return 0 if ok else 1


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--probe-id", required=True)
    ap.add_argument("--node-idle-checked-by", required=True,
                    help="who checked no GPU or WSP job runs on the node, at what ET time, how")
    ap.add_argument("--model", default=None)
    ap.add_argument("--rows-n", type=int, default=8)
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=Path("barrier_overhead_record.json"))
    a = ap.parse_args(argv)
    if a.rows_n < 2 or a.requests < 1:
        ap.error("--rows-n must be at least 2 and --requests at least 1")
    return a


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    a = parse(argv)
    with (client or httpx.Client(base_url=a.base, timeout=60)) as c:
        h = Harness(c, a)
        try:
            code = h.run()
        except Exception as exc:  # noqa: BLE001 - recorded, never a pass
            h._check("run", False, error=f"{type(exc).__name__}: {exc}")
            code = 1
    a.out.write_text(json.dumps(h.record, indent=2, default=str))
    print(json.dumps({"exit": code, "out": str(a.out), "checks": h.record["checks"]}, indent=2, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
