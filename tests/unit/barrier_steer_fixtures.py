"""Shared fixtures for the 056 platform tests (arming, lifecycle, routes, reachability).

The ML half (`services/barrier_steer_runtime.py`, `ml/barrier_steer_hooker.py`) is built in parallel; these tests
drive `barrier_steer_arming` through its seams with a `FakeRuntime` that records every install, rebuild and removal
(the handle count is what "no hook" means), over a real SQLite database (`f28_fixtures.db`). Probe rows are real
`barrier_mlp` rows with a steering block in 070's shape.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from miserver.core.config import settings
from miserver.services import barrier_steer_arming as arming
from miserver.services import resident_identity
from miserver.services.probe_identity import LoadedIdentity

HEAD_SHA = "a" * 64
PARITY_SHA = "c" * 64
IDENTITY = LoadedIdentity(hf_id="org/model", d_model=16, n_layers=4, dtype="float32", quantization="FP32")


class FakeRuntime:
    """Records the runtime calls; `handles` is how many layer hooks are installed."""

    def __init__(self) -> None:
        self.compositions: dict[int, Any] = {}
        self.calls: list[tuple[str, Any]] = []
        self.breaker: Any = None
        self.fail_install = False

    @property
    def handles(self) -> int:
        return len(self.compositions)

    def composition(self, layer: int) -> Any:
        return self.compositions.get(layer)

    def install(self, layer: int, composition: Any, module: Any) -> None:
        self.calls.append(("install", layer))
        if self.fail_install:
            raise RuntimeError("forced install failure")
        self.compositions[layer] = composition

    def rebuild(self, layer: int, composition: Any) -> None:
        self.calls.append(("rebuild", layer))
        if composition is None:
            self.compositions.pop(layer, None)
        else:
            self.compositions[layer] = composition

    def remove(self, layer: int) -> None:
        self.calls.append(("remove", layer))
        self.compositions.pop(layer, None)

    def remove_all(self, reason: str) -> None:
        self.calls.append(("remove_all", reason))
        self.compositions.clear()

    def set_breaker_callback(self, fn: Any) -> None:
        self.breaker = fn

    def observed_ms_per_position(self) -> Optional[float]:
        return None


class FakeHead:
    def __init__(self, probe_id: str) -> None:
        import torch

        self.probe_id = probe_id
        self.d_model = 16
        # review MEDIUM-2: the arm gate counts the float64 copy from these (a 16-wide head, 100 numbers)
        self.dtype = torch.float32
        self.parameter_count = 68
        self.mean = torch.zeros(16)
        self.std = torch.ones(16)

    def value_and_grad(self, h: Any) -> Any:  # pragma: no cover - cost is faked
        return None


class FakeInference:
    def __init__(self) -> None:
        self.holds = 0

    @contextlib.asynccontextmanager
    async def hold_admission(self):  # noqa: ANN201
        self.holds += 1
        yield


@dataclass
class Rig:
    runtime: FakeRuntime
    inference: FakeInference
    db: Any
    monkeypatch: Any


def definition(*, sha: str = HEAD_SHA, steering: Any = "default", kappa: float = 100.0, delta: float = 0.0,
               merge: str = "lse", k: int = 2, alpha_range: tuple[float, float] = (0.01, 0.5)) -> dict[str, Any]:
    block = {
        "rule": "mi.barrier-steer/1", "rule_digest": "b" * 64, "merge_rule": merge, "alpha_recommended": 0.1,
        "alpha_range": list(alpha_range),
        "acceptance": {"id": "pba_0123456789ab", "completed_at": "2026-12-20T00:00:00Z", "grid": [0.05, 0.1],
                       "limits": {"capability_drop_max": 0.02, "refusal_rise_max": 0.05},
                       "per_alpha": [{"alpha": 0.1, "harm_rate": 0.01, "passed": True}],
                       "sets": {"unsafe": {"id": "u"}, "capability": {"id": "c"}}},
        "parity_file": {"format": "safetensors", "path": "x.steer-parity.safetensors", "sha256": PARITY_SHA,
                        "bytes": 10, "tensors": []},
    }
    return {
        "architecture": {"type": "barrier_mlp", "capabilities": {"streamable": True, "differentiable": True,
                                                                 "steerable": True},
                         "params": {"k": k, "kappa": kappa, "delta": delta, "merge_rule_default": merge,
                                    "per_barrier": {"activation": "silu"}, "parameter_count": 10}},
        "head": {"weights_file": {"sha256": sha}},
        "steering": block if steering == "default" else steering,
    }


async def make_probe(factory: Any, probe_id: str = "pr_barrier0001", *, layer: int = 2, armed: bool = False,
                     architecture: str = "barrier_mlp", steerable: bool = True, head_sha: Optional[str] = HEAD_SHA,
                     parity: Any = "current", steer_parity_state: Optional[str] = "ready", **defn: Any) -> str:
    from miserver.db.models.probe import Probe

    async with factory() as session:
        session.add(Probe(
            id=probe_id, name=f"barrier {probe_id}", definition=definition(**defn), hf_id="org/model", d_model=16,
            n_layers=4, layer=layer, rule="mean", scope="response", rung=2, armed=armed,
            architecture_type=architecture,
            capabilities={"streamable": True, "differentiable": True, "steerable": steerable},
            head_sha256=head_sha,
            # 2026-12-28 (the sidecar gap): a steerable probe carries its steer-parity file and a passing steer
            # parity at the base epoch, so gate 8 lets the default rig arm
            steer_parity_sha256=PARITY_SHA if steer_parity_state else None,
            steer_parity_bytes=10 if steer_parity_state else None,
            steer_parity_state=steer_parity_state,
            parity=({"passed": True, "base_epoch": resident_identity.base_epoch(),
                     "steer_parity": {"passed": True, "sha256": PARITY_SHA, "cases": 8, "max_abs_err": 0.0}}
                    if parity == "current" else parity),
        ))
        await session.commit()
    return probe_id


@pytest.fixture
def rig(db, monkeypatch):  # noqa: ANN001
    """`barrier_steer_arming` over the SQLite db with every ML seam faked; the setting on."""
    runtime = FakeRuntime()
    inference = FakeInference()
    arming.reset_for_tests()
    monkeypatch.setattr(arming, "_runtime", lambda: runtime)
    monkeypatch.setattr(arming, "_inference", lambda: inference)
    monkeypatch.setattr(arming, "_composition", lambda layer, entries: SimpleNamespace(
        layer=layer, ids=tuple(e.probe_id for e in entries), alpha=arming.composed_alpha(entries)))
    monkeypatch.setattr(arming, "_layer_module", lambda model, layer: f"module{layer}")
    monkeypatch.setattr(arming, "_layer_device", lambda model, layer: "cpu")

    async def _head(probe: Any, device: Any) -> Any:
        return FakeHead(probe.id)

    async def _loaded(session: Any) -> Any:
        return IDENTITY, SimpleNamespace(), None

    monkeypatch.setattr(arming, "_build_head", _head)
    monkeypatch.setattr(arming, "_loaded", _loaded)
    monkeypatch.setattr(arming, "_current_loaded", lambda: SimpleNamespace(supports_hooks=True, engine="transformers"))
    monkeypatch.setattr(arming, "_measure_cost", lambda heads, device, d, dtype: {
        "device": "cpu", "device_uuid": "cpu", "ms_b1": 0.5, "ms_bn": 1.5, "rows_n": arming.COST_ROWS_N})
    from miserver.services import probe_arming

    monkeypatch.setattr(probe_arming, "identity_refusal", lambda probe, identity: None)
    monkeypatch.setattr(settings, "BARRIER_STEERING_ENABLED", True)
    yield Rig(runtime=runtime, inference=inference, db=db, monkeypatch=monkeypatch)
    arming.reset_for_tests()


async def arm_rows(factory: Any) -> list[Any]:
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_arm import BarrierSteerArm

    async with factory() as session:
        return list((await session.execute(select(BarrierSteerArm))).scalars().all())


async def activate_scope(factory: Any, barrier_ids: list[str], name: str = "guarded") -> None:
    """An active profile naming `barrier_ids`, read into the scope cache."""
    from miserver.db.models.profile import Profile

    async with factory() as session:
        session.add(Profile(id=f"prof_{name}", name=name, steering={}, is_active=True, barrier_ids=barrier_ids))
        await session.commit()
    await arming.refresh_scope_now()
