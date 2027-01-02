"""A real linear probe armed on the small transformers model of `agent_api.Rig`, with a row its events can refer to."""

from __future__ import annotations

import asyncio
from typing import Any

import torch

from miserver.ml.probe_head import ProbeHead
from miserver.services.layer_readers import LayerReaders
from miserver.services.probe_runtime import ArmedProbe, ProbeRuntimeState

PROBE_ID = "pr_0123456789ab"


def arm(service: Any, factory: Any, windows: tuple[str, ...]) -> None:
    """Arms it on layer 1. `factory` is the `app_db` fixture."""
    from miserver.db.models.probe import Probe

    size = service._model.config.hidden_size

    async def row() -> None:
        async with factory() as db:
            db.add(Probe(id=PROBE_ID, name="parity", definition={}, hf_id="tiny", d_model=size, n_layers=2, layer=1,
                         rule="mean", scope="all", rung=2))
            await db.commit()

    asyncio.run(row())
    weight = torch.linspace(-1, 1, size)
    ProbeRuntimeState().arm(ArmedProbe(
        probe_id=PROBE_ID, name="parity", head=ProbeHead(weight=weight, bias=0.0, layer=1), rule="mean", scope="all",
        layer=1, rung=2, rung_language="detects on unseen tasks", threshold=0.0, windows=windows), service._model)


def disarm() -> None:
    ProbeRuntimeState.reset_for_tests()
    LayerReaders.reset_for_tests()
