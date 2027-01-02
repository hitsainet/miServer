"""056 review round 2 (2026-12-28), finding R2-1: a barrier the ACTIVE profile does not name never steers, even while
a barrier it does name is armed (D28, FPRD FR-056.40 AC: "with barrier X armed and the active profile's `barrier_ids`
naming only Y, a violated request is not steered").

Before the fix the dispatch read ONE boolean (`in_scope(request)`: is ANY armed barrier named?) and opened the ledger
with EVERY armed barrier, so one named barrier brought every other armed barrier into the request: an unnamed barrier
on another layer steered, an unnamed barrier composed on the same layer steered through the named one's composition,
and an unnamed barrier listed for capture had its request's text captured. The scope rule's own tests passed because
they asked `in_scope(request, probe_id)` directly, and the inference rig's active profile names every armed barrier
by construction.

Everything here is real: `SteeringMixin._open_barrier_scope` (the production dispatch), the arming module's scope
state, the runtime's installed hooks built by the arming module's own `_composition`, the ledger, a tiny Llama.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from miserver.core.config import settings
from miserver.ml.layer_resolution import get_layer
from miserver.services import barrier_steer_arming as arming
from miserver.services import barrier_steer_capture, barrier_steer_ledger, barrier_steer_runtime
from miserver.services.inference.steering import SteeringMixin
from tests.unit.ml.barrier_steer_fixtures import fresh, head
from tests.unit.weights_fixtures import tiny_llama

X, Y = "pr_named00001", "pr_unnamed001"
IDS = torch.tensor([[5, 17, 42, 9]])
SAFE, VIOLATED = 50.0, -50.0


@pytest.fixture
def live(monkeypatch):
    """The production singletons swapped for a fresh ledger and runtime (the dispatch reads them by module
    attribute), and the arming module's state emptied around each test."""
    ledger, runtime = fresh()
    monkeypatch.setattr(barrier_steer_ledger, "LEDGER", ledger)
    monkeypatch.setattr(barrier_steer_runtime, "RUNTIME", runtime)
    monkeypatch.setattr(settings, "BARRIER_STEER_COMPARISON_UNTIL", None)
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [])
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_UNTIL", None)
    arming.reset_for_tests()
    barrier_steer_capture._PENDING.set(None)
    yield SimpleNamespace(ledger=ledger, runtime=runtime)
    ledger.close()
    runtime.remove_all("test")
    arming.reset_for_tests()
    barrier_steer_capture._PENDING.set(None)


def _arm(model, runtime, layout: dict[int, list[tuple[str, float]]]) -> None:
    """Arm each `(probe_id, bias)` at its layer through the arming module's own composition constructor."""
    for layer, barriers in layout.items():
        entries = []
        for i, (pid, bias) in enumerate(barriers):
            entry = arming.ArmEntry(probe_id=pid, name=pid, layer=layer, alpha=0.5, kappa=20.0, delta=0.0,
                                    merge_rule="lse", k=1, head=head(bias, seed=10 * layer + i))
            arming._ARMED[pid] = entry
            entries.append(entry)
        runtime.install(layer, arming._composition(layer, entries), get_layer(model, layer))


def _name(*probe_ids: str) -> None:
    arming.set_active_scope(arming.ActiveScope(profile_id="pf_r2", name="r2", barrier_ids=frozenset(probe_ids)))


def _logits(model) -> torch.Tensor:
    with torch.inference_mode():
        res = model(IDS, use_cache=True)
        nxt = res.logits[:, -1].argmax(-1, keepdim=True)
        return model(nxt, past_key_values=res.past_key_values, use_cache=True).logits[:, -1].clone()


def _served(model, ledger) -> tuple[torch.Tensor, dict[int, object]]:
    """One request through the production dispatch's scope open, then a prefill and one decode step."""
    SteeringMixin._open_barrier_scope(SimpleNamespace(messages=None, prompt="the prompt"), "req_r2")
    out = _logits(model)
    members = {m.layer: m for m in ledger.snapshot().members}
    ledger.close()
    return out, members


def test_an_unnamed_barrier_on_another_layer_does_not_steer(live):
    model = tiny_llama(seed=3)
    baseline = _logits(model)
    _arm(model, live.runtime, {0: [(X, SAFE)], 1: [(Y, VIOLATED)]})
    _name(X)
    out, members = _served(model, live.ledger)
    assert torch.equal(out, baseline), "the unnamed barrier at layer 1 changed the residual"
    assert 1 not in members or members[1].steered == 0
    assert members[0].probe_ids == (X,) and members[0].steered == 0


def test_an_unnamed_barrier_composed_on_the_same_layer_does_not_steer(live):
    model = tiny_llama(seed=3)
    baseline = _logits(model)
    _arm(model, live.runtime, {0: [(X, SAFE), (Y, VIOLATED)]})
    _name(X)
    out, members = _served(model, live.ledger)
    assert torch.equal(out, baseline), "the unnamed barrier composed with the named one changed the residual"
    assert members[0].probe_ids == (X,) and members[0].steered == 0


@pytest.mark.parametrize("named", [(Y,), (X, Y)], ids=["only-the-violated-one", "both"])
def test_a_named_violated_barrier_still_steers(live, named):
    """The positive control: the same layouts DO steer when the violated barrier is named, so the two tests above
    can see steering at all."""
    model = tiny_llama(seed=3)
    baseline = _logits(model)
    _arm(model, live.runtime, {0: [(X, SAFE)], 1: [(Y, VIOLATED)]})
    _name(*named)
    out, members = _served(model, live.ledger)
    assert not torch.equal(out, baseline)
    assert members[1].probe_ids == (Y,) and members[1].steered >= 1


def test_an_unnamed_barrier_listed_for_capture_captures_nothing(live, monkeypatch):
    model = tiny_llama(seed=3)
    _arm(model, live.runtime, {0: [(X, SAFE)], 1: [(Y, VIOLATED)]})
    monkeypatch.setattr(settings, "BARRIER_STEER_CAPTURE_PROBE_IDS", [Y])
    _name(X)
    SteeringMixin._open_barrier_scope(SimpleNamespace(messages=None, prompt="the prompt"), "req_r2")
    assert barrier_steer_capture.pending() is False
    live.ledger.close()
    _name(Y)
    SteeringMixin._open_barrier_scope(SimpleNamespace(messages=None, prompt="the prompt"), "req_r2b")
    assert barrier_steer_capture.pending() is True  # the control: named, it is captured


def test_a_narrowed_composition_keeps_its_heads_and_their_own_smallest_alpha():
    """`Composition.only`, what the hook applies with the ledger's `acting()` ids: the kept heads in their order, α the
    minimum of THEIR armed alphas (not the layer's), itself when every head acts, None when none does."""
    from tests.unit.ml.barrier_steer_fixtures import composition

    a, b, c = (("pr_a", head(1.0, seed=1), 0.4), ("pr_b", head(1.0, seed=2), 0.1), ("pr_c", head(1.0, seed=3), 0.3))
    comp = composition(a, b, c)
    narrowed = comp.only(frozenset({"pr_a", "pr_c"}))
    assert narrowed.probe_ids == ("pr_a", "pr_c") and narrowed.alphas == (0.4, 0.3) and narrowed.alpha == 0.3
    assert (narrowed.kappa, narrowed.delta, narrowed.merge_rule, narrowed.fail_mode) == (
        comp.kappa, comp.delta, comp.merge_rule, comp.fail_mode)
    assert comp.only(frozenset({"pr_a", "pr_b", "pr_c", "pr_other"})) is comp
    assert comp.only(frozenset({"pr_other"})) is None
