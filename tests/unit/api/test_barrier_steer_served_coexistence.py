"""056 FR-056.19 and FR-056.20 through the LIVE app, with the REAL barrier hook installed in the live runtime.

* Coexistence: one chat request with a barrier armed at the layer another writer holds (a J-Lens block-output profile, a
  J-Lens write-scope profile, SAE steering, inline steering). Each writer reports itself, the barrier reports itself, and
  nothing is refused. (An adapter's hooks are covered at the hook level in `test_barrier_steer_order.py`: it reports
  through the served-weights fact, not the steering header.)
* Scoring: `POST /api/probes/score` with a violated barrier armed, and a request scope open, returns the scores of an
  unarmed run.

Controls: `0xcc/reviews/056_implementation_controls_2026-12-28.md` §Gap closure 2026-12-30.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.ml.jlens_write_hooker import JLensWriteHooker
from miserver.ml.layer_resolution import get_layer
from miserver.services import barrier_steer_arming as arming
from miserver.services.barrier_steer_ledger import LEDGER
from miserver.services.barrier_steer_runtime import RUNTIME
from miserver.services.jlens_primitives import PrimitiveSpec
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from miserver.services.jlens_write_ledger import LEDGER as JLENS_LEDGER
from miserver.services.probe_runtime import ProbeRuntimeState
from miserver.services.probe_service import ProbeService
from tests.support import capture_pre038_goldens as cap
from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer
from tests.unit.f28_fixtures import attach
from tests.unit.ml.barrier_steer_fixtures import composition, head
from tests.unit.score_fixtures import tiny_definition, tiny_identity

pytestmark = pytest.mark.usefixtures("barrier_counts_in_memory")

PID = "pr_barrier_co"
LAYER = 0
D = 16  # the tiny Llama's width


def _clean() -> None:
    RUNTIME.remove_all("test")
    LEDGER.close()
    JLensRuntime().reset()
    arming.reset_for_tests()


@pytest.fixture(autouse=True)
def clean():
    _clean()
    yield
    _clean()


def _arm(model) -> None:
    """A barrier violated at every position, really installed at LAYER and named by the active profile."""
    barrier = head(-50.0, d=D)
    RUNTIME.install(LAYER, composition((PID, barrier, 0.5), layer=LAYER), get_layer(model, LAYER))
    arming._ARMED[PID] = arming.ArmEntry(probe_id=PID, name=PID, layer=LAYER, alpha=0.5, kappa=barrier.kappa,
                                         delta=barrier.delta, merge_rule="lse", k=1, head=barrier)
    arming._ACTIVE_SCOPE = arming.ActiveScope(profile_id="pf", name="pf", barrier_ids=frozenset({PID}))


def _jlens(model, scope: str) -> None:
    runtime = JLensRuntime()
    runtime.install(InstalledProfile(profile_id="jp_co", name="co", layers=(LAYER,), primitive="additive", scope=scope))
    u = torch.nn.functional.normalize(torch.randn(D, generator=torch.Generator().manual_seed(0)), dim=0)
    JLensWriteHooker().install(model, LAYER, "jp_co", PrimitiveSpec("additive", u=u, strength=2.0), positions="all",
                               ledger=JLENS_LEDGER, runtime=runtime, scope=scope)


@pytest.mark.parametrize("writer,member", [
    ("jlens_block", 'jlens;id="jp_co"'), ("jlens_write", 'jlens;id="jp_co"'),
    ("sae", 'manual;sae="sae_co"'), ("inline", 'inline;sae="sae_co"'),
])
async def test_the_other_writer_and_the_barrier_each_report_themselves(writer, member):
    async with cap.Harness() as h:
        _arm(h.model)
        body = dict(cap.BODY)
        if writer.startswith("jlens"):
            _jlens(h.model, "write" if writer == "jlens_write" else "block_output")
        else:
            sae = attach(h.model, [("sae_co", LAYER, 5)]).sae("sae_co", LAYER)
            if writer == "sae":
                sae.set_steering_batch({3: 2.5})
                sae.enable_steering(True)
            else:
                body["steering"] = {"sae_id": "sae_co", "features": [{"index": 3, "strength": 2.5}]}
        r = h.post_chat(body, {})
        order = RUNTIME.installed_order(LAYER)
        assert order[-1] == RUNTIME.handle_id(LAYER), "the barrier did not run last"
    assert r.status_code == 200, r.text
    members = [m.strip() for m in r.headers["X-miLLM-Steering"].split(", ")]
    assert [m for m in members if m.startswith(member)], members
    (barrier,) = [m for m in members if m.startswith("barrier;")]
    assert barrier.startswith(f'barrier;probe="{PID}";layer={LAYER};alpha=0.5;') and "failed" not in barrier, barrier
    steered = int(barrier.split(";steered=")[1].split(";")[0])
    assert steered == r.json()["miserver_barrier"]["steered"] >= 2, barrier


async def test_scoring_with_a_violated_barrier_armed_equals_the_unarmed_scores(test_session, monkeypatch):
    """FR-056.20 AC. The probe reads layer 1, downstream of the barrier's layer 0, and a request scope is open during the
    forward, so only the suppression `_unsteered()` enters keeps the barrier out of the score."""
    from miserver.api.dependencies import get_db, get_inference_service, get_probe_repository
    from miserver.main import create_app

    ProbeRuntimeState.reset_for_tests()
    model, tokenizer = word_model(), word_tokenizer()
    monkeypatch.setattr("miserver.services.probe_arm_bridge.loaded_identity",
                        AsyncMock(return_value=(tiny_identity(), model, tokenizer)))
    inference = make_service(model, tokenizer)
    repo = ProbeRepository(test_session)

    async def db():
        yield test_session

    app = create_app()
    app.dependency_overrides[get_db] = db
    app.dependency_overrides[get_inference_service] = lambda: inference
    app.dependency_overrides[get_probe_repository] = lambda: repo
    await ProbeService(repo).import_definition(tiny_definition(layer=1))
    ids = [2, 6, 7, 8]
    client = TestClient(app)

    def score():
        r = client.post("/api/probes/score", json={"inputs": [{"token_ids": ids}], "windows": ["all"]})
        assert r.status_code == 200, r.text
        return r.json()["data"]["results"][0]["verdicts"][0]["score"]

    def last_logits():
        with torch.inference_mode():
            return model(torch.tensor([ids])).logits.clone()

    try:
        with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
            unarmed, plain = score(), last_logits()
            _arm(model)
            # Admission closes any scope left behind, so one is opened as each forward starts: the closed scope then
            # hides nothing, and the suppression alone must keep the barrier out.
            opened = []

            def reopen(_module, _args):
                LEDGER.open(in_scope=True, armed=RUNTIME.armed_snapshot(), n_prompt=len(ids))
                opened.append(1)

            hook = model.register_forward_pre_hook(reopen)
            assert score() == unarmed
            assert opened, "no scoring forward ran on the model"
            assert not torch.equal(last_logits(), plain), "the armed barrier steers nothing: this proves nothing"
            assert LEDGER.snapshot().members[0].steered == 1
            hook.remove()
    finally:
        ProbeRuntimeState.reset_for_tests()
        clear_loaded()
