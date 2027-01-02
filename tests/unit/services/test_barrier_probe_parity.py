"""055 FTASKS 5.6, the barrier half (2026-12-28; it waited on miWorkbench 070's cases, now vendored).

A `barrier_mlp` probe built from `docs/schemas/barrier-probe-cases.json` through the production dispatch
(`probe_architectures.HEADS`), armed by the real `ProbeArmingService.arm`:

* its parity passes and it arms as a monitor (the head is the registry's `BarrierProbeHead`);
* one weight moved by 10 × the GATE tolerance (`max(document, serving floor)`; the digest recomputed, so the store
  would accept the file) fails parity and nothing is armed;
* on the PRODUCTION parity forward (`probe_arm_bridge.build_parity_forward`, a tiny real Llama), every barrier score
  of the parity pass is computed inside `torch.inference_mode()` (a spy records the mode at each call).

And the barrier halves of 5.2 and 6.3 (2026-12-28): one served chat request with a barrier armed as a monitor scores it
once per forward pass, `(T, d)` float32, its result `barrier_margin` equal to the spy's outputs combined by `max`; and
arming it adds only the shared read hook, generating bit-identical logits to unarmed (a monitor never writes, FR-055.21).
"""

from __future__ import annotations

import pytest
import torch

from miserver.core.config import settings
from miserver.core.errors import ProbeParityFailedError
from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.services.probe_arm_bridge import build_parity_forward
from miserver.services.probe_runtime import ProbeRuntimeState
from tests.unit.f25_fixtures import CHAT_TEMPLATE, word_model
from tests.unit.probe_v2_fixtures import barrier_case_tensors, barrier_document, barrier_widened
from tests.unit.services.test_probe_arming import TinyModel, forward_at, loaded, run_inline
from miserver.ml.probe_head import combine
from miserver.services import probe_arming
from miserver.services.probe_arming import armed_probe_from_row
from miserver.services.probe_runtime import ArmedProbe
from miserver.services.probe_service import ProbeService
from tests.unit.services.test_probe_nonlinear_runtime import (  # noqa: F401 - fixtures
    D_TINY,
    _import_ready,
    _serve,
    clean,
    ctx,
    source,
    tiny_model_block,
)

pytestmark = pytest.mark.asyncio

CASE = "k2-gelu-layernorm"  # two barriers, LayerNorm: the composed (lse) path and the norm tensors both exercised


async def test_a_barrier_probe_arms_as_a_monitor_and_its_parity_passes(ctx, source, monkeypatch):  # noqa: F811
    repo, service, arming = ctx
    calls = []
    real = BarrierProbeHead.token_scores
    monkeypatch.setattr(BarrierProbeHead, "token_scores",
                        lambda self, a: (calls.append(tuple(a.shape)), real(self, a))[1])
    probe = await _import_ready(service, repo, barrier_document(source, case_name=CASE))
    armed = await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert isinstance(armed.head, BarrierProbeHead) and armed.head.k == 2
    assert (await repo.get(probe.id)).parity["passed"] is True
    assert calls, "parity never scored the barrier head"
    assert ProbeRuntimeState().armed()[0].probe_id == probe.id


async def test_a_perturbed_barrier_weight_fails_parity_and_is_not_armed(ctx, source):  # noqa: F811
    repo, service, arming = ctx
    doc = barrier_document(source, case_name=CASE)
    tol = max(doc["test_vectors"]["tolerance"], settings.PROBE_PARITY_SCORE_TOLERANCE,
              settings.PROBE_PARITY_MATCHED_DTYPE_FLOOR)
    tensors = barrier_case_tensors(CASE)
    # Every barrier's output bias moved by 10 × tol moves the composed B, so each token score, by exactly that.
    for name in [n for n in tensors if n.endswith("layers.2.bias")]:
        tensors[name] = tensors[name] + 10 * tol
    from safetensors.torch import save

    data = save(tensors)
    doc["head"]["weights_file"].update(sha256=source.put(data), bytes=len(data))
    probe = await _import_ready(service, repo, doc)
    with pytest.raises(ProbeParityFailedError):
        await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert ProbeRuntimeState().armed() == []
    assert (await repo.get(probe.id)).armed is False


async def test_barrier_parity_scores_inside_inference_mode_on_the_production_forward(ctx, source, monkeypatch):  # noqa: F811
    repo, service, arming = ctx
    model = word_model()
    # The layer-1 activations the production parity forward feeds for the vectors' token ids, copied out of
    # inference mode, so the document's vectors are this model's own (parity passes by construction).
    seen: list[torch.Tensor] = []

    class Capture:
        def observe(self, layer, hidden):
            seen.append(torch.tensor(hidden.detach().float().tolist()))

    build_parity_forward(model, 1)(torch.tensor([[1, 2, 3]]), Capture())
    (acts,) = seen
    assert tuple(acts.shape) == (1, 3, D_TINY)
    doc = barrier_document(source, case_name=CASE, layer=1, tensors=barrier_widened(CASE, D_TINY),
                           base_model=tiny_model_block(), activations=acts)
    probe = await _import_ready(service, repo, doc)
    modes: list[bool] = []
    real = BarrierProbeHead.token_scores
    monkeypatch.setattr(BarrierProbeHead, "token_scores",
                        lambda self, a: (modes.append(torch.is_inference_mode_enabled()), real(self, a))[1])
    identity = loaded(hf_id="tiny/llama", d_model=D_TINY, n_layers=2, chat_template=CHAT_TEMPLATE, revision="0" * 40)
    armed = await arming.arm(probe, executor=run_inline, model=model, loaded=identity,
                             forward=build_parity_forward(model, 1))
    assert isinstance(armed.head, BarrierProbeHead)
    assert (await repo.get(probe.id)).parity["passed"] is True
    assert modes, "parity never scored the barrier head"
    assert all(modes), f"a barrier score ran outside torch.inference_mode(): {modes}"


# ── 5.2 / 6.3, barrier halves ────────────────────────────────────────────────────────────────────────────────────


async def test_a_barrier_monitor_scores_once_per_pass_on_a_served_request(test_session, source, monkeypatch):
    """5.2 barrier half: import → `armed_probe_from_row` (the production dispatch) → one served chat request on a tiny
    real Llama. A spy on `BarrierProbeHead.token_scores`: one call per pass, each `(T, d)` float32; the verdict's score
    is the spy's outputs combined by `max`, and its semantics `barrier_margin`."""
    from miserver.db.repositories.probe_repository import ProbeRepository

    repo = ProbeRepository(test_session)
    doc = barrier_document(source, case_name=CASE, layer=1, tensors=barrier_widened(CASE, D_TINY),
                           base_model=tiny_model_block())
    probe = await _import_ready(ProbeService(repo), repo, doc)
    model = word_model()
    armed = armed_probe_from_row(probe)
    assert isinstance(armed.head, BarrierProbeHead) and armed.descriptor.score_semantics == "barrier_margin"
    ProbeRuntimeState().arm(armed, model)
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    outputs: list[torch.Tensor] = []
    real = BarrierProbeHead.token_scores

    def spy(self, acts):
        calls.append((tuple(acts.shape), acts.dtype))
        out = real(self, acts)
        outputs.append(out.detach().clone())
        return out

    monkeypatch.setattr(BarrierProbeHead, "token_scores", spy)
    records: list = []
    await _serve(model, records)
    assert len(records) == 1
    context, verdicts = records[0]
    assert len(calls) == context.n_passes >= 2, (len(calls), context.n_passes)
    assert all(len(s) == 2 and s[1] == D_TINY and dt == torch.float32 for s, dt in calls), calls
    (verdict,) = [v for v in verdicts if v.probe_id == probe.id and getattr(v, "window", "all") in (None, "all")][:1]
    assert verdict.scored is True, verdict.not_scored_reason
    every = torch.cat([o.reshape(-1) for o in outputs])
    assert verdict.score == pytest.approx(float(combine("max", every.unsqueeze(0))[0]), abs=1e-6)


async def test_a_barrier_monitor_arm_installs_no_write_hook(source):  # noqa: F811
    """6.3 barrier half (FR-055.21, M14): arming a steerable barrier AS A MONITOR adds only the shared read hook on
    its own layer, and greedy generation gives bit-identical logits armed and disarmed."""
    model = word_model()
    ids = torch.tensor([[0, 6, 7, 8]])

    def generate():
        with torch.inference_mode():
            return model.generate(ids, max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=1,
                                  output_logits=True, return_dict_in_generate=True)

    plain = generate()
    doc = barrier_document(source, case_name=CASE, layer=1, tensors=barrier_widened(CASE, D_TINY),
                           base_model=tiny_model_block())
    head = probe_arming.head_from_definition(doc)
    assert isinstance(head, BarrierProbeHead) and head.steerable
    barrier = ArmedProbe(probe_id="pr_barrier", name="barrier", head=head, rule="max", scope="all", layer=1, rung=2,
                         rung_language="x", threshold=0.0, windows=("all",))
    modules = list(model.modules())
    before = [len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules]
    ProbeRuntimeState().arm(barrier, model)
    after = [len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules]
    layer_index = modules.index(model.model.layers[1])
    assert sum(after) - sum(before) == 1 and after[layer_index] - before[layer_index] == 1, \
        "a barrier monitor installed more than the shared read hook on its own layer"
    state = ProbeRuntimeState()
    context = state.begin_request("req-barrier-nowrite")
    try:
        context.set_prompt_length(int(ids.shape[1]))
        armed = generate()
        verdicts = context.finish()
    finally:
        state.end_request()
    assert any(v.scored for v in verdicts), "the barrier never read: the comparison proves nothing"
    assert torch.equal(plain.sequences, armed.sequences)
    # FR-055.21 AC: the logits, bit for bit. Equal token ids alone would hide a write too small to flip a token.
    assert len(plain.logits) == len(armed.logits) == 5
    assert all(torch.equal(a, b) for a, b in zip(plain.logits, armed.logits, strict=True))
