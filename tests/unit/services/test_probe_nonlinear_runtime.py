"""055 FTASKS 5.1–5.6, 6.1, 6.3 (MLP): a v2 MLP probe through import → arm → served request, on the live registry.

Every head here is built by the production dispatch (`armed_probe_from_row` → `head_from_definition` →
`probe_architectures.HEADS`) from a v2 document whose tensors live in a dict-backed `HeadSource` (`FakeSource`; the
head store is another task's). Nothing constructs an `MlpProbeHead` directly except the fixture builder, which only
computes the test vectors.

Mutation controls (FTDD §10), each run as a negative control at the build:
* M1  delete `"mlp"` from `HEADS`                    → the route-to-request and arm tests red
* M12 memo key back to `head.weight.device`          → `test_linear_and_mlp_same_layer_one_hook` red
* M14 the arm path registers a no-op forward hook     → `test_mlp_monitor_arm_installs_no_write_hook` red
* M16 remove the `attention`-rule refusal            → `test_nonlinear_attention_rule_refused` red
"""

from __future__ import annotations

import copy
import hashlib
import sys
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
import torch

from miserver.api.schemas.openai import ChatCompletionRequest, ChatMessage
from miserver.core.errors import ProbeArchitectureUnsupportedError, ProbeBudgetError, ProbeParityFailedError
from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.ml.mlp_probe_head import MlpProbeHead
from miserver.ml.probe_head import ProbeHead, combine
from miserver.services import probe_arming, probe_cost
from miserver.services.probe_arming import ProbeArmingService, armed_probe_from_row
from miserver.services.probe_cost import ProbeCost
from miserver.services.probe_runtime import ArmedProbe, ProbeRequestContext, ProbeRuntimeState
from miserver.services.probe_service import ProbeService
from tests.unit.f25_fixtures import CHAT_TEMPLATE, clear_loaded, make_service, word_model, word_tokenizer
from tests.unit.probe_v2_fixtures import FakeSource, case_tensors, mlp_document
from tests.unit.services.test_probe_arming import TinyModel, definition, forward_at, loaded, run_inline

pytestmark = pytest.mark.asyncio

D_TINY = 16  # the tiny real Llama's width (`f25_fixtures.word_model`)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    ProbeRuntimeState.reset_for_tests()

    @asynccontextmanager
    async def no_db():
        raise RuntimeError("no database here")
        yield  # pragma: no cover

    monkeypatch.setattr("miserver.db.base.async_session_factory", no_db)
    yield
    ProbeRuntimeState.reset_for_tests()
    clear_loaded()


@pytest.fixture
def source(monkeypatch):
    fake = FakeSource()
    monkeypatch.setattr(probe_arming, "head_source", fake)
    return fake


@pytest.fixture
async def ctx(test_session):
    repo = ProbeRepository(test_session)
    return repo, ProbeService(repo), ProbeArmingService(repo, ProbeRuntimeState())


async def _import_ready(service, repo, doc):
    """Import, then mark the weights stored (the upload is another task's; its digest is the document's)."""
    probe = await service.import_definition(doc)
    await repo.mark_head_ready(probe.id, doc["head"]["weights_file"]["sha256"])
    return await repo.get(probe.id)


def widened(case_name: str, d: int) -> dict[str, torch.Tensor]:
    """A case's head widened to `d` channels: the new input columns are zero and their statistics (0, 1), so the
    scores on the first 8 channels are the case's own."""
    t = case_tensors(case_name)
    extra = d - t["mean"].shape[0]
    t["mean"] = torch.cat([t["mean"], torch.zeros(extra)])
    t["std"] = torch.cat([t["std"], torch.ones(extra)])
    w = t["layers.0.weight"]
    t["layers.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra)], dim=1)
    return t


def tiny_model_block() -> dict:
    return {"hf_id": "tiny/llama", "revision": "0" * 40, "d_model": D_TINY, "n_layers": 2,
            "architecture": "LlamaForCausalLM", "chat_template_sha256": hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()}


def _chat() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="tiny", messages=[ChatMessage(role="user", content="w1 w2 w3")],
                                 max_tokens=4, temperature=0.0)


async def _serve(model, records):
    svc = make_service(model, word_tokenizer())
    real = svc._probe_record

    async def record(context, verdicts=None, full_ids=None, **kwargs):
        if context is not None:
            verdicts = verdicts if verdicts is not None else context.finish()
            records.append((context, list(verdicts)))
        return await real(context, verdicts, full_ids=full_ids, **kwargs)

    svc._probe_record = record
    with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
        out = await svc.create_chat_completion(_chat())
    return out


# ── 5.1: the live registry ───────────────────────────────────────────────────────────────────────────────────────


async def test_the_dispatch_builds_each_type_from_the_live_registry(source):
    from miserver.ml.probe_architectures import HEADS

    assert set(HEADS) == {"linear", "mlp", "barrier_mlp"}  # 056: barrier_mlp (miWorkbench 070); its dispatch is in test_barrier_probe_head.py
    v1 = definition()
    assert isinstance(probe_arming.head_from_definition(v1), ProbeHead)
    assert source.calls == [], "a v1 head has its weights inline: the store must not be read"
    doc = mlp_document(source)
    head = probe_arming.head_from_definition(doc)
    assert isinstance(head, MlpProbeHead)
    assert source.calls == [doc["head"]["weights_file"]["sha256"]], "one verified load, by the declared digest"
    assert head.layer == 11 and head.activation == "relu"


async def test_a_v2_linear_scores_torch_equal_to_its_v1_twin(source):
    from safetensors.torch import save

    v1 = definition()
    h = v1["head"]
    tensors = {"mean": torch.tensor(h["norm_mean"]), "std": torch.tensor(h["norm_std"]),
               "layers.0.weight": torch.tensor([h["weights"]]), "layers.0.bias": torch.tensor([h["bias"]])}
    sha = source.put(save(tensors))
    v2 = copy.deepcopy(v1)
    v2["kind"] = "mistudio.probe-definition/v2"
    v2["architecture"] = {"type": "linear"}
    v2["head"] = {"weights_file": {"sha256": sha}}
    acts = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1))
    one = probe_arming.head_from_definition(v1).token_scores(acts)
    two = probe_arming.head_from_definition(v2).token_scores(acts)
    assert torch.equal(one, two)


# ── 5.2: import → arm (every gate, parity included) → one served request ─────────────────────────────────────────


async def test_mlp_probe_arms_through_every_gate_and_parity_passes(ctx, source, monkeypatch):
    """5.2 / 5.6: the v2 MLP is armed by the real `ProbeArmingService.arm` (limit, identity, rung, parity, cost); its
    runtime head is the registry's `MlpProbeHead`, scored by parity on the arm forward."""
    repo, service, arming = ctx
    calls = []
    real = MlpProbeHead.token_scores
    monkeypatch.setattr(MlpProbeHead, "token_scores",
                        lambda self, a: (calls.append(tuple(a.shape)), real(self, a))[1])
    probe = await _import_ready(service, repo, mlp_document(source))
    armed = await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert isinstance(armed.head, MlpProbeHead)
    assert (await repo.get(probe.id)).parity["passed"] is True
    assert calls, "parity never scored the MLP head"
    assert ProbeRuntimeState().armed()[0].probe_id == probe.id


async def test_a_perturbed_mlp_weight_fails_parity_and_is_not_armed(ctx, source):
    """5.6: one weight moved by 10 × the gate tolerance (the digest recomputed, so the store would accept it):
    parity fails and nothing is armed."""
    repo, service, arming = ctx
    doc = mlp_document(source)
    from miserver.core.config import settings

    # The GATE tolerance: max(the document's, the serving floor) (`parity_rule.gate_tolerance`), whichever floor.
    tol = max(doc["test_vectors"]["tolerance"], settings.PROBE_PARITY_SCORE_TOLERANCE,
              settings.PROBE_PARITY_MATCHED_DTYPE_FLOOR)
    tensors = case_tensors("relu-none-mean")
    tensors["layers.2.bias"] = tensors["layers.2.bias"] + 10 * tol
    from safetensors.torch import save

    data = save(tensors)
    doc["head"]["weights_file"].update(sha256=source.put(data), bytes=len(data))
    probe = await _import_ready(service, repo, doc)
    with pytest.raises(ProbeParityFailedError):
        await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert ProbeRuntimeState().armed() == []
    assert (await repo.get(probe.id)).armed is False


async def test_mlp_probe_route_arm_scores_once_per_pass(test_session, source, monkeypatch):
    """M1: import → `armed_probe_from_row` (the production dispatch) → one served chat request on a tiny real Llama.
    A spy on `MlpProbeHead.token_scores`: one call per forward pass, each `(T, d)` float32, and the verdict's score
    is the spy's outputs combined by the probe's rule."""
    repo = ProbeRepository(test_session)
    doc = mlp_document(source, layer=1, tensors=widened("relu-none-mean", D_TINY), base_model=tiny_model_block())
    probe = await _import_ready(ProbeService(repo), repo, doc)
    model = word_model()
    ProbeRuntimeState().arm(armed_probe_from_row(probe), model)

    calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    outputs: list[torch.Tensor] = []
    real = MlpProbeHead.token_scores

    def spy(self, acts):
        calls.append((tuple(acts.shape), acts.dtype))
        out = real(self, acts)
        outputs.append(out.detach().clone())
        return out

    monkeypatch.setattr(MlpProbeHead, "token_scores", spy)
    records: list = []
    await _serve(model, records)

    assert len(records) == 1
    context, verdicts = records[0]
    assert len(calls) == context.n_passes >= 2, (len(calls), context.n_passes)
    # `observe` scores the request's single row, `(T, d)` (FTID §8.2 wrote `(1, T, d)`; the row is the batch's one).
    assert all(len(s) == 2 and s[1] == D_TINY and dt == torch.float32 for s, dt in calls), calls
    assert calls[0][0][0] > 1 and all(s[0] == 1 for s, _ in calls[1:]), "a prefill, then one token per decode pass"
    (verdict,) = [v for v in verdicts if v.probe_id == probe.id and getattr(v, "window", "all") in (None, "all")][:1]
    assert verdict.scored is True, verdict.not_scored_reason
    every = torch.cat([o.reshape(-1) for o in outputs])
    expected = float(combine(doc["aggregation"]["rule"], every.unsqueeze(0))[0])
    assert verdict.score == pytest.approx(expected, abs=1e-6)


# ── 5.3: one hook, one memo per probe, keyed on `head.device` ────────────────────────────────────────────────────


async def test_linear_and_mlp_same_layer_one_hook(source, monkeypatch):
    """M12: a linear and an MLP probe on one layer share ONE reader callback per pass; both are scored; each head is
    moved (`to_device`) once per request."""
    from miserver.services.layer_readers import LayerReaders

    model = word_model()
    linear = ArmedProbe(probe_id="pr_lin", name="lin", head=ProbeHead(weight=torch.ones(D_TINY), mean=torch.zeros(D_TINY),
                                                                       std=torch.ones(D_TINY), layer=1),
                        rule="mean", scope="all", layer=1, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    doc = mlp_document(source, layer=1, tensors=widened("relu-none-mean", D_TINY), base_model=tiny_model_block())
    mlp = ArmedProbe(probe_id="pr_mlp", name="mlp", head=probe_arming.head_from_definition(doc), rule="mean",
                     scope="all", layer=1, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    layer_module = model.model.layers[1]
    before = len(layer_module._forward_hooks)
    ProbeRuntimeState().arm(linear, model)
    ProbeRuntimeState().arm(mlp, model)
    assert len(layer_module._forward_hooks) - before == 1, "two probes on one layer must share one hook"

    moves: dict[str, int] = {"lin": 0, "mlp": 0}
    real_p, real_m = ProbeHead.to_device, MlpProbeHead.to_device

    # Counted only when `observe` asks (the memo's miss); a head's own `token_scores` re-checks its device and
    # returns itself, which is not a move.
    def count_p(self, device):
        if self is linear.head and sys._getframe(1).f_code.co_name == "observe":
            moves["lin"] += 1
        return real_p(self, device)

    def count_m(self, device):
        if self is mlp.head and sys._getframe(1).f_code.co_name == "observe":
            moves["mlp"] += 1
        return real_m(self, device)

    monkeypatch.setattr(ProbeHead, "to_device", count_p)
    monkeypatch.setattr(MlpProbeHead, "to_device", count_m)
    observed = {"n": 0}
    real_obs = ProbeRequestContext.observe

    def counting(self, layer, hidden, *a, **k):
        observed["n"] += 1
        return real_obs(self, layer, hidden, *a, **k)

    monkeypatch.setattr(ProbeRequestContext, "observe", counting)
    records: list = []
    await _serve(model, records)
    context, verdicts = records[0]
    assert observed["n"] == context.n_passes, "one reader callback per pass for the shared layer"
    scored = {v.probe_id for v in verdicts if v.scored}
    assert scored == {"pr_lin", "pr_mlp"}, [(v.probe_id, v.not_scored_reason) for v in verdicts]
    # Every pass scored BOTH: a head that raised on a later pass (the hook swallows it) would score fewer tokens.
    counts = {v.probe_id: v.n_scored_tokens for v in verdicts if v.scored}
    assert counts["pr_mlp"] == counts["pr_lin"] > context.n_passes, counts
    assert moves == {"lin": 1, "mlp": 1}, moves


# ── 5.4: 1 + n devices ───────────────────────────────────────────────────────────────────────────────────────────


async def test_each_head_moves_to_its_own_layers_device(source, monkeypatch):
    """FR-055.16 AC: two layers whose activations carry two different devices; each head's `to_device` receives its
    own layer's device and never the other's. (CPU and `meta` are the two distinguishable devices CI has; the dev
    node repeats this on a real split when it has more than one card: recorded as untested at larger scale.)"""
    doc = mlp_document(source, layer=0, tensors=widened("relu-none-mean", D_TINY), base_model=tiny_model_block())
    a = ArmedProbe(probe_id="pr_a", name="a", head=probe_arming.head_from_definition(doc), rule="mean", scope="all",
                   layer=0, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    doc_b = mlp_document(source, name="b", layer=1, tensors=widened("gelu-none-mean", D_TINY),
                         case_name="gelu-none-mean", base_model=tiny_model_block())
    b = ArmedProbe(probe_id="pr_b", name="b", head=probe_arming.head_from_definition(doc_b), rule="mean",
                   scope="all", layer=1, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    got: dict[str, list[str]] = {"a": [], "b": []}
    real = MlpProbeHead.to_device

    def spy(self, device):
        if sys._getframe(1).f_code.co_name != "observe":  # the head's own re-check inside `token_scores`
            return real(self, device)
        got["a" if self is a.head else "b" if self is b.head else "?"].append(str(device))
        return real(self, device)

    monkeypatch.setattr(MlpProbeHead, "to_device", spy)
    context = ProbeRequestContext("req-devices", [a, b])
    context.observe(0, torch.zeros(1, 3, D_TINY, device="cpu"))
    try:
        context.observe(1, torch.zeros(1, 3, D_TINY, device="meta"))
    except Exception:  # noqa: BLE001 - only the move is asserted; meta tensors cannot be read back
        pass
    assert got["a"] == ["cpu"]
    assert got["b"] == ["meta"]


# ── 5.5: rules and basis (PD-055-10) ─────────────────────────────────────────────────────────────────────────────


async def test_nonlinear_attention_rule_refused(test_session, source):
    """M16."""
    doc = mlp_document(source)
    doc["aggregation"]["rule"] = "attention"
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        await ProbeService(ProbeRepository(test_session)).import_definition(doc)
    assert exc.value.details["reason"] == "rule" and exc.value.details["rule"] == "attention"
    assert "attention" not in exc.value.details["allowed"]


async def test_nonlinear_sae_basis_refused(test_session, source):
    doc = mlp_document(source)
    doc["basis"] = "sae_features"
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        await ProbeService(ProbeRepository(test_session)).import_definition(doc)
    assert exc.value.details["reason"] == "basis" and exc.value.details["basis"] == "sae_features"


# ── 6.1: cost is measured through the head's own `observe` ───────────────────────────────────────────────────────


def _closure_probe_ids(fn) -> list[str]:
    for cell in fn.__closure__ or ():
        value = cell.cell_contents
        if isinstance(value, ProbeRequestContext):
            return [p.probe_id for p in value.probes]
    return []


async def test_an_mlp_costs_more_than_a_linear_and_the_timer_ran_its_observe(source, monkeypatch):
    """FR-055.19: `_timer` stubbed (calls recorded; a figure ∝ the head's parameter count): an MLP's measured cost
    exceeds a linear's on the same layer, and the timer received the MLP probe's own `observe` closure 2 × 2 times
    (two shapes × one and two probes), each closure scoring the head when run."""
    timed: list[list[str]] = []

    def timer(fn, k, device):
        ids = _closure_probe_ids(fn)
        timed.append(ids)
        fn()  # the closure runs the serving `observe`; a closure that cannot score raises here
        return 0.001 * len(ids) * (1000 if any(i.startswith("pr_mlp") for i in ids) else 9)

    monkeypatch.setattr(probe_cost, "_timer", timer)
    doc = mlp_document(source)
    mlp = ArmedProbe(probe_id="pr_mlp", name="mlp", head=probe_arming.head_from_definition(doc), rule="mean",
                     scope="all", layer=11, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    lin = ArmedProbe(probe_id="pr_lin", name="lin", head=probe_arming.head_from_definition(definition()),
                     rule="mean", scope="all", layer=11, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    cost_mlp = probe_cost.measure(mlp, device="cpu", d_model=8, k=1)
    mlp_calls = list(timed)
    timed.clear()
    cost_lin = probe_cost.measure(lin, device="cpu", d_model=8, k=1)
    assert cost_mlp.decode_ms > cost_lin.decode_ms
    assert len(mlp_calls) == 4
    assert all(ids[0] == "pr_mlp" for ids in mlp_calls)
    assert sorted(len(ids) for ids in mlp_calls) == [1, 1, 2, 2]


async def test_the_budget_gate_refuses_an_mlp_naming_its_measured_cost(ctx, source, monkeypatch):
    repo, service, arming = ctx
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "PROBE_MAX_OVERHEAD_MS_PER_PASS", 0.5)
    monkeypatch.setattr(settings, "PROBE_BUDGET_HEADROOM", 1.0)

    def measure(armed, *, device, d_model, k, dtype=torch.float32, first_on_layer=True):
        assert isinstance(armed.head, MlpProbeHead)
        return ProbeCost(decode_ms=0.75, prefill_ms_per_1k=0.0, layer_fixed_ms=0.0,
                         layer_fixed_prefill_ms_per_1k=0.0, layer=armed.layer, device=str(device), k=k,
                         measured_at="t")

    monkeypatch.setattr(probe_cost, "measure", measure)
    probe = await _import_ready(service, repo, mlp_document(source))
    with pytest.raises(ProbeBudgetError) as exc:
        await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert probe.id in str(exc.value.details) or probe.name in str(exc.value.details)
    assert "0.75" in str(exc.value.details)
    assert ProbeRuntimeState().armed() == []


# ── 6.3: a monitor never writes ──────────────────────────────────────────────────────────────────────────────────


async def test_mlp_monitor_arm_installs_no_write_hook(source):
    """M14: arming an MLP grows the layer's forward hooks by at most one (the shared read hook), and greedy
    generation gives bit-identical logits armed and disarmed."""
    model = word_model()
    ids = torch.tensor([[0, 6, 7, 8]])

    def generate():
        with torch.inference_mode():
            return model.generate(ids, max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=1,
                                  output_logits=True, return_dict_in_generate=True)

    plain = generate()
    doc = mlp_document(source, layer=1, tensors=widened("silu-layernorm-mean", D_TINY),
                       case_name="silu-layernorm-mean", base_model=tiny_model_block())
    mlp = ArmedProbe(probe_id="pr_mlp", name="mlp", head=probe_arming.head_from_definition(doc), rule="mean",
                     scope="all", layer=1, rung=2, rung_language="x", threshold=1.0, windows=("all",))
    modules = list(model.modules())
    before = [len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules]
    ProbeRuntimeState().arm(mlp, model)
    after = [len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules]
    assert sum(after) - sum(before) <= 1, "an MLP monitor installed more than the shared read hook"
    assert sum(after) - sum(before) == 1 and after[modules.index(model.model.layers[1])] - before[
        modules.index(model.model.layers[1])] == 1, "the read hook is on the probe's own layer"
    state = ProbeRuntimeState()
    context = state.begin_request("req-nowrite")
    try:
        context.set_prompt_length(int(ids.shape[1]))
        armed = generate()
        verdicts = context.finish()
    finally:
        state.end_request()
    assert any(v.scored for v in verdicts), "the probe never read: the comparison proves nothing"
    assert torch.equal(plain.sequences, armed.sequences)
    # FR-055.21 AC: the logits, bit for bit. Equal token ids alone would hide a write too small to flip a token.
    assert len(plain.logits) == len(armed.logits) == 5
    assert all(torch.equal(a, b) for a, b in zip(plain.logits, armed.logits, strict=True))


# ── integration seams: one verified read per arm, consumed by the dispatch ──────────────────────────────────────────


async def test_an_mlp_arm_reads_and_hashes_its_weights_file_exactly_once(ctx, source):
    """`check` verifies the file (gate 3.6) and the head dispatch builds from THOSE tensors: one store read per arm,
    by the row's digest, though `check` builds two runtime probes (operator windows and parity)."""
    repo, service, arming = ctx
    doc = mlp_document(source)
    probe = await _import_ready(service, repo, doc)
    source.calls.clear()
    await arming.arm(probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert source.calls == [doc["head"]["weights_file"]["sha256"]]


async def test_armed_probe_from_row_builds_from_the_verified_tensors_not_the_store(ctx, source):
    """`tensors=` (from `verified_head_tensors`) is what the head is built from; the store is not read again."""
    repo, service, _ = ctx
    doc = mlp_document(source)
    probe = await _import_ready(service, repo, doc)
    tensors = await probe_arming.verified_head_tensors(probe)
    source.calls.clear()
    armed = armed_probe_from_row(probe, windows=[], tensors=tensors)
    assert source.calls == []
    assert isinstance(armed.head, MlpProbeHead)
