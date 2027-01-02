"""What is armed on the server works for an agent's request as for a chat request (057 FR-057.26, D3).

The same conversation is sent both ways, to the same small real model, with live steering, a probe and sensing on. The
probe parity of a served model is 057 task 10.3.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from sqlalchemy import select

import miserver.api.dependencies as deps
from miserver.api.provenance import report_fields
from miserver.db.models.probe import ProbeEvent
from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.ml.model_loader import ENGINE_LLAMACPP, LoadedModelState
from miserver.ml.probe_head import ProbeHead
from miserver.services.agent_requests import (
    AgentChatRequest,
    AgentContext,
    Report,
    agent_events,
    prepare,
)
from miserver.services.inference_service import InferenceService
from miserver.services.probe_runtime import ArmedProbe, ProbeRuntimeState
from miserver.services.probe_service import ProbeService
from miserver.services.sensing_service import SensingService
from tests.support.agent_api import ENGINES, Rig, says
from tests.unit.f28_fixtures import SAE_A, build, chat, clean_state, db, no_cuda  # noqa: F401 - fixtures
from tests.unit.score_fixtures import tiny_definition
from tests.unit.services.agent_requests.test_prepare import Window, gguf
from tests.unit.services.test_sensing_on_a_second_sae import _cluster, _Recorded


@pytest.fixture
async def armed(clean_state, db, monkeypatch):  # noqa: F811
    """(the service, what sensing recorded, the events of the probe)."""
    ProbeRuntimeState.reset_for_tests()
    served = build([(SAE_A, 0, 11)])
    sae = served.sae(SAE_A, 0)
    sae.set_steering_batch({3: 2.5})
    sae.enable_steering(True)
    sensing, recorded = SensingService(), _Recorded()
    sensing.record = recorded
    monkeypatch.setattr(deps, "_sensing_service", sensing)
    sensing.arm_for_profile(_cluster("prof_a", SAE_A, 0), sae)
    async with db() as session:
        row = await ProbeService(ProbeRepository(session)).import_definition(
            tiny_definition("probe-s", layer=0, threshold=0.0))
    ProbeRuntimeState().arm(ArmedProbe(
        probe_id=row.id, name=row.name, head=ProbeHead(weight=torch.ones(16), bias=0.0, layer=0),
        rule="mean", scope="all", layer=0, rung=2, rung_language="detects on unseen tasks",
        threshold=0.0, windows=("all",),
    ), served.model)

    async def events() -> list[ProbeEvent]:
        await InferenceService.drain_probe_records(5.0)
        async with db() as session:
            return list((await session.execute(select(ProbeEvent))).scalars().all())

    yield SimpleNamespace(service=served.svc, sensed=recorded.calls, events=events)
    for handle in served.handles:
        handle.remove()
    ProbeRuntimeState.reset_for_tests()


async def both_ways(service: Any, limit: int = 6) -> tuple[dict[str, str], dict[str, str]]:
    """What chat's headers state, and what the agent's last event states."""
    request = chat(stream=True, max_tokens=limit)
    with no_cuda():
        async for _ in service.stream_chat_completion(request):
            pass
        as_chat = report_fields(request, service)
        agent = AgentChatRequest.build(AgentContext(endpoint="messages"), model="tiny", messages=request.messages,
                                       temperature=0.0, stream=True)
        *_, last = [e async for e in agent_events(await prepare(agent, limit, service), service)]
    assert isinstance(last, Report), last
    return as_chat, last.fields


async def test_steering_an_armed_probe_and_sensing_work_as_for_chat(armed):
    as_chat, as_agent = await both_ways(armed.service)
    assert as_agent == as_chat
    assert as_agent["steering"].startswith("manual;") and "probe-s" in as_agent["probe_verdicts"]
    first, second = await armed.events()
    assert first.score is not None and (first.score, first.verdict, first.status) == (
        second.score, second.verdict, second.status)
    assert len(armed.sensed) == 2 and armed.sensed[0]["hits"] and len(armed.sensed[1]["hits"]) == len(armed.sensed[0]["hits"])


async def test_a_request_opens_its_own_steering_state_as_chat_does(armed, monkeypatch):
    """Without it, barrier steering would act on an agent's request in the scope of the request before it."""
    opened: list[str] = []
    scope = InferenceService._open_barrier_scope
    monkeypatch.setattr(InferenceService, "_open_barrier_scope", staticmethod(
        lambda request, request_id=None: (opened.append(type(request).__name__), scope(request, request_id))[1]))
    await both_ways(armed.service)
    assert opened == ["ChatCompletionRequest", "AgentChatRequest"]


async def test_on_gguf_an_armed_probe_is_reported_as_unsupported_as_for_chat(armed):
    service = gguf(Window(script=["one"]))
    agent = AgentChatRequest.build(AgentContext(endpoint="messages"), model="tiny", messages=chat().messages, stream=True)
    *_, last = [e async for e in agent_events(await prepare(agent, 20, service), service)]
    assert isinstance(last, Report) and LoadedModelState().current.engine == ENGINE_LLAMACPP
    assert "probe-s" in last.fields["probe_verdicts"] and "engine_unsupported" in last.fields["probe_verdicts"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path, limit", [("/v1/messages", "max_tokens"), ("/v1/responses", "max_output_tokens")])
def test_a_whole_answer_has_chats_headers(monkeypatch, app_db, clean_state, engine, path, limit):  # noqa: F811
    """FR-057.27."""
    rig = Rig(monkeypatch, engine, *says(engine, "one") * 2)
    ask = [{"role": "user", "content": "Hi"}]
    as_chat = rig.client.post("/v1/chat/completions", json={"model": "tiny", "messages": ask, "max_tokens": 50})
    answer = rig.client.post(path, json={"model": "tiny", "input" if "responses" in path else "messages": ask, limit: 50})
    assert as_chat.status_code == answer.status_code == 200, answer.text
    ours = [{k: v for k, v in r.headers.items() if k.startswith("x-millm-")} for r in (as_chat, answer)]
    assert ours[1] == ours[0]
