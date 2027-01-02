"""Several prompts in one request while a barrier (or a J-Lens profile) writes, through the LIVE app (2026-12-30).

Found in the live 056 acceptance: `/v1/completions` with a list of prompts answered 503 `multi_position`, because one
ledger scope serves the request and the second prompt read as positions past the first. Each prompt must be steered
exactly as it is alone, and the one header must account for all of them. The same request must also reach the lifetime
counters (FPRD 056 §5), which nothing wrote until this date.
"""

from __future__ import annotations

import pytest

from miserver.ml.jlens_write_hooker import JLensWriteHooker
from miserver.services import barrier_steer_arming as arming
from miserver.services.jlens_primitives import PrimitiveSpec
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from miserver.services.jlens_write_ledger import LEDGER as JLENS_LEDGER
from tests.support import capture_pre038_goldens as cap
from tests.unit.api.test_barrier_steer_served_coexistence import LAYER, PID, D, _arm, _clean

SHORT, LONG = "w1 w2", "w5 w6 w7 w8 w9"


@pytest.fixture(autouse=True)
def clean(barrier_counts_in_memory):
    _clean()
    yield
    _clean()


def _complete(h, prompt) -> tuple[list[str], str, dict]:
    h._fresh_socket_throttle()
    r = h.client.post("/v1/completions", json={"model": "tiny", "prompt": prompt, "max_tokens": 4, "temperature": 0.0})
    assert r.status_code == 200, r.text
    body = r.json()
    return [c["text"] for c in body["choices"]], r.headers["X-miLLM-Steering"], body


@pytest.mark.parametrize("prompts", [[SHORT, LONG], [LONG, SHORT]])
async def test_each_prompt_is_steered_as_it_is_alone_and_the_request_counts_both(prompts):
    async with cap.Harness() as h:
        _arm(h.model)
        alone = [_complete(h, p) for p in prompts]
        arming._UNSAVED.clear()
        texts, header, body = _complete(h, prompts)
    assert texts == [t for (one, _, _) in alone for t in one]
    assert "failed" not in header
    for key in ("evaluated", "violated", "steered"):
        assert body["miserver_barrier"][key] == sum(b["miserver_barrier"][key] for _, _, b in alone) > 0, key
    assert arming._UNSAVED == {PID: {"requests": 1, "failures": 0,
                                     **{k: body["miserver_barrier"][k] for k in ("evaluated", "violated", "steered")}}}


async def test_a_jlens_profile_scoped_to_generated_positions_counts_each_prompt_from_its_own_end():
    import torch

    from miserver.services.barrier_steer_runtime import RUNTIME

    seen: list[tuple[int, int]] = []
    async with cap.Harness() as h:
        assert not RUNTIME.any_armed()
        runtime = JLensRuntime()
        runtime.install(InstalledProfile(profile_id="jp", name="jp", layers=(LAYER,), primitive="additive",
                                         scope="block_output"))
        JLensWriteHooker().install(h.model, LAYER, "jp", PrimitiveSpec("additive", u=torch.ones(D) / D**0.5,
                                                                       strength=2.0),
                                   positions="generated", ledger=JLENS_LEDGER, runtime=runtime, scope="block_output")
        real = JLENS_LEDGER.record

        def record(profile_id, layer, n):
            seen.append((layer, n))
            return real(profile_id, layer, n)

        JLENS_LEDGER.record = record  # type: ignore[method-assign]
        try:
            alone = []
            for p in (SHORT, LONG):
                seen.clear()
                alone.append((_complete(h, p)[0], list(seen)))
            seen.clear()
            texts, _, _ = _complete(h, [SHORT, LONG])
        finally:
            del JLENS_LEDGER.record
    assert texts == alone[0][0] + alone[1][0]
    assert seen == alone[0][1] + alone[1][1]


async def test_a_streamed_reply_starts_its_own_generation(monkeypatch):
    """The streaming caller runs `generate()` elsewhere: it starts the ledgers too."""
    from miserver.services import inference_service

    calls: list[int] = []
    monkeypatch.setattr(inference_service, "_next_generation", lambda: calls.append(1))
    async with cap.Harness() as h:
        h.stream_chat(dict(cap.BODY), {})
    assert calls == [1]
