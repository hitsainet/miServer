"""048 tasks 3.4 and 3.10: the J-Lens write hook on a real tiny Llama (FTDD §6.5, FTID §3.6, §12).

Out of place (M3), every batch row, positions `all|prompt|generated` across a prefill and decode steps, the layer's
device, identity when inert, suppressed or failed, and a hook exception logged once per request with the request
left untouched by that profile.

The ledger is a fake of the activation lane's `JLensRequestLedger` (the `RequestLedger` protocol); the runtime is the
real `JLensRuntime`.
"""

from __future__ import annotations

import logging

import pytest
import torch

from miserver.ml import jlens_write_hooker as hk
from miserver.ml.jlens_write_hooker import JLensWriteHooker, select_positions
from miserver.ml.layer_resolution import get_layer
from miserver.services.jlens_primitives import PrimitiveSpec
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from tests.unit.weights_fixtures import tiny_llama

D = 64
LAYER = 1


class FakeLedger:
    def __init__(self, n_prompt: int | None = None, suppressed: bool = False):
        self.n_prompt = n_prompt
        self._suppressed = suppressed
        self.offsets: dict[int, int] = {}
        self.records: list[tuple[str, int, int]] = []
        self.failures: list[tuple[str, int, str]] = []

    def suppressed(self) -> bool:
        return self._suppressed

    def offset(self, layer: int) -> int:
        return self.offsets.get(layer, 0)

    def advance(self, layer: int, n: int) -> None:
        self.offsets[layer] = self.offsets.get(layer, 0) + n

    def record(self, profile_id: str, layer: int, positions_changed: int) -> None:
        self.records.append((profile_id, layer, positions_changed))

    def fail(self, profile_id: str, layer: int, error: str) -> bool:
        first = not self.failed(profile_id)
        self.failures.append((profile_id, layer, error))
        return first

    def failed(self, profile_id: str) -> bool:
        return any(f[0] == profile_id for f in self.failures)


@pytest.fixture(autouse=True)
def runtime():
    rt = JLensRuntime()
    rt.reset()
    yield rt
    rt.reset()


@pytest.fixture
def model():
    return tiny_llama(seed=1)


def _u(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(D, generator=g), dim=0)


def _install(model, runtime, *, positions="all", ledger=None, spec=None, pid="jp_test"):
    runtime.install(InstalledProfile(profile_id=pid, name="t", layers=(LAYER,), primitive="additive",
                                     positions=positions))
    ledger = ledger or FakeLedger()
    spec = spec or PrimitiveSpec("additive", u=_u(), strength=4.0)
    handle = JLensWriteHooker().install(model, LAYER, pid, spec, positions=positions, ledger=ledger, runtime=runtime)
    return handle, ledger


def _capture(model, *, prepend: bool):
    """A hook on LAYER that keeps (the tensor object itself, a clone of it at hook time)."""
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def fn(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        seen.append((h, h.detach().clone()))

    return get_layer(model, LAYER).register_forward_hook(fn, prepend=prepend), seen


IDS = torch.tensor([[3, 7, 9, 11, 2]])


@torch.no_grad()
def _logits(model, ids=IDS):
    return model(ids).logits


class TestOutputInvariance:
    def test_no_profile_active_is_bitwise_equal(self, model, runtime):
        assert torch.equal(_logits(model), _logits(model))  # deterministic baseline
        before = _logits(model)
        h, _ = _install(model, runtime)
        assert not torch.equal(_logits(model), before)  # the hook acts...
        JLensWriteHooker().remove("jp_test", runtime)
        assert torch.equal(_logits(model), before)  # ...and removal restores bitwise

    def test_inert_profile_is_bitwise_identity(self, model, runtime):
        before = _logits(model)
        _, ledger = _install(model, runtime)
        runtime.disable("jp_test")
        assert torch.equal(_logits(model), before)
        assert ledger.records == []

    def test_thread_suppression_is_bitwise_identity(self, model, runtime):
        before = _logits(model)
        _, ledger = _install(model, runtime)
        with hk.suppressed():
            assert torch.equal(_logits(model), before)
        assert ledger.records == []
        assert not torch.equal(_logits(model), before)  # the context closes

    def test_suppression_is_per_thread(self, model, runtime):
        import threading

        before = _logits(model)
        _install(model, runtime)
        out = {}
        with hk.suppressed():
            t = threading.Thread(target=lambda: out.setdefault("l", _logits(model)))
            t.start()
            t.join()
        assert not torch.equal(out["l"], before)

    def test_ledger_suppressed_is_identity(self, model, runtime):
        before = _logits(model)
        _install(model, runtime, ledger=FakeLedger(suppressed=True))
        assert torch.equal(_logits(model), before)


class TestOutOfPlace:
    def test_read_reference_is_untouched_by_the_write(self, model, runtime):
        """M3: a prepended read hook's tensor is bitwise what it captured, after the write hook ran."""
        _install(model, runtime)
        h_read, seen = _capture(model, prepend=True)
        h_after, after = _capture(model, prepend=False)  # registered after the write hook: sees its result
        _logits(model)
        h_read.remove()
        h_after.remove()
        ref, ref_clone = seen[0]
        assert torch.equal(ref, ref_clone)
        written = after[0][1]
        delta = (written - ref_clone)[0]
        expected = (4.0 * _u()).expand_as(delta)
        assert torch.allclose(delta, expected, atol=1e-5)

    def test_tuple_tail_is_passed_through(self, model, runtime):
        """The write keeps the layer's other outputs (cache entries) untouched."""
        _install(model, runtime)
        with torch.no_grad():
            out = model(IDS, use_cache=True)
        assert out.past_key_values is not None


class TestBatchRows:
    def test_every_row_of_a_batch_is_written(self, model, runtime):
        _install(model, runtime)
        h_read, seen = _capture(model, prepend=True)
        h_after, after = _capture(model, prepend=False)
        _logits(model, torch.tensor([[3, 7, 9], [4, 4, 12]]))
        h_read.remove()
        h_after.remove()
        delta = after[0][1] - seen[0][1]
        for row in range(2):
            assert torch.allclose(delta[row], (4.0 * _u()).expand_as(delta[row]), atol=1e-5)


class TestPositions:
    @pytest.mark.parametrize(
        "scope,offset,length,n_prompt,expected",
        [
            ("all", 0, 5, None, (0, 5)),
            ("all", 7, 1, 5, (0, 1)),
            ("prompt", 0, 5, 5, (0, 5)),
            ("prompt", 5, 1, 5, (0, 0)),
            ("generated", 0, 5, 5, (5, 5)),
            ("generated", 5, 1, 5, (0, 1)),
            ("prompt", 0, 6, 4, (0, 4)),       # a pass straddling the boundary
            ("generated", 0, 6, 4, (4, 6)),
            ("prompt", 2, 3, 4, (0, 2)),
            ("generated", 2, 3, 4, (2, 3)),
        ],
    )
    def test_select_positions(self, scope, offset, length, n_prompt, expected):
        s = select_positions(scope, offset, length, n_prompt)
        assert (s.start, s.stop) == expected

    def test_scoped_without_prompt_length_refuses(self):
        with pytest.raises(ValueError):
            select_positions("prompt", 0, 3, None)

    @pytest.mark.parametrize("scope,expected", [
        ("all", [5, 1, 1]), ("prompt", [5]), ("generated", [1, 1]),
    ])
    def test_prefill_then_decode_counts_per_layer(self, model, runtime, scope, expected):
        _, ledger = _install(model, runtime, positions=scope, ledger=FakeLedger(n_prompt=5))
        h_read, seen = _capture(model, prepend=True)
        h_after, after = _capture(model, prepend=False)
        with torch.no_grad():
            out = model(IDS, use_cache=True)
            past = out.past_key_values
            for tok in (4, 6):
                out = model(torch.tensor([[tok]]), past_key_values=past, use_cache=True)
                past = out.past_key_values
        h_read.remove()
        h_after.remove()
        assert [r[2] for r in ledger.records] == expected
        assert all(r[:2] == ("jp_test", LAYER) for r in ledger.records)
        assert ledger.offsets[LAYER] == 7
        changed = [bool((a[1] != s[1]).any()) for s, a in zip(seen, after, strict=True)]
        want = {"all": [True, True, True], "prompt": [True, False, False], "generated": [False, True, True]}
        assert changed == want[scope]


class TestGenerationSwap:
    """ENH-016 B2: during `generate`, positions `all` writes the prompt AND every generated token, and what it writes
    is the pseudoinverse exchange of what it read (not the unit-projection formula)."""

    def test_all_positions_get_the_pinv_swap_during_generate(self, model, runtime):
        a = _u(1)
        b = torch.nn.functional.normalize(a + 0.8 * _u(2), dim=0)
        assert 0.3 < float(a @ b) < 0.99
        spec = PrimitiveSpec("coordinate_swap", a=a, b=b)
        _, ledger = _install(model, runtime, positions="all", ledger=FakeLedger(n_prompt=5), spec=spec)
        h_read, seen = _capture(model, prepend=True)
        h_after, after = _capture(model, prepend=False)
        with torch.no_grad():
            model.generate(IDS, attention_mask=torch.ones_like(IDS), max_new_tokens=3, min_new_tokens=3,
                           do_sample=False, pad_token_id=0)
        h_read.remove()
        h_after.remove()
        assert [r[2] for r in ledger.records] == [5, 1, 1]  # prompt prefill, then each decoded token
        V = torch.stack([a, b], dim=1).double()
        Vp = torch.linalg.pinv(V)
        for (_, before), (_, written) in zip(seen, after, strict=True):
            x = before.reshape(-1, D).double()
            c = x @ Vp.T
            want = x + (c.flip(-1) - c) @ V.T
            assert torch.allclose(written.reshape(-1, D).double(), want, atol=1e-3)
            ca, cb = x @ a.double(), x @ b.double()
            unit = x + (cb - ca)[:, None] * a.double() + (ca - cb)[:, None] * b.double()
            assert not torch.allclose(written.reshape(-1, D).double(), unit, atol=1e-3)


class TestDevices:
    def test_directions_are_placed_on_the_layer_device_once_at_install(self, model, runtime, monkeypatch):
        calls = []
        real = hk.layer_device

        def spy(m, layer):
            calls.append((m, layer))
            return real(m, layer)

        moves = []
        real_on = hk._on_device

        def on_spy(spec, device):
            moves.append(device)
            return real_on(spec, device)

        monkeypatch.setattr(hk, "layer_device", spy)
        monkeypatch.setattr(hk, "_on_device", on_spy)
        _install(model, runtime)
        _logits(model)
        _logits(model)
        assert calls == [(model, LAYER)]
        assert moves == [torch.device("cpu")]

    def test_a_16bit_layer_gets_its_own_dtype_back(self, runtime):
        m = tiny_llama(seed=1, dtype=torch.bfloat16)
        _install(m, runtime)
        h_after, after = _capture(m, prepend=False)
        _logits(m)
        h_after.remove()
        assert after[0][1].dtype == torch.bfloat16


class TestRemoval:
    def test_handles_are_recorded_and_all_removed(self, model, runtime):
        handle, _ = _install(model, runtime)
        assert runtime.get("jp_test").handles == {LAYER: handle}
        layer = get_layer(model, LAYER)
        assert handle.id in layer._forward_hooks
        assert JLensWriteHooker().remove("jp_test", runtime) == 1
        assert runtime.get("jp_test").handles == {}
        assert handle.id not in layer._forward_hooks

    def test_registered_after_read_hooks_not_prepended(self, model, runtime):
        h_read, _ = _capture(model, prepend=True)
        handle, _ = _install(model, runtime)
        keys = list(get_layer(model, LAYER)._forward_hooks)
        assert keys[-1] == handle.id and keys[0] == h_read.id


class TestHookFailure:
    """Task 3.10: logged once per request, the request continues untouched by that profile."""

    def test_an_exception_is_logged_once_and_the_profile_stops_writing(self, model, runtime, caplog):
        before = _logits(model)
        bad = PrimitiveSpec("additive", u=torch.ones(D + 1), strength=1.0)  # wrong width: apply raises
        _, ledger = _install(model, runtime, spec=bad)
        with caplog.at_level(logging.ERROR, logger=hk.__name__), torch.no_grad():
            out = model(IDS, use_cache=True)
            out2 = model(torch.tensor([[4]]), past_key_values=out.past_key_values, use_cache=True)
        assert torch.equal(out.logits, before)
        assert ledger.records == []
        assert ledger.failures == [("jp_test", LAYER, "RuntimeError")]
        msgs = [r.getMessage() for r in caplog.records if "jlens_hook_failed" in r.getMessage()]
        assert msgs == [f"jlens_hook_failed profile_id=jp_test layer={LAYER} error=RuntimeError"]
        assert ledger.offsets[LAYER] == 6  # positions still counted
        assert out2.logits.shape[1] == 1

    def test_a_profile_failed_earlier_in_the_request_does_not_write_again(self, model, runtime):
        before = _logits(model)
        ledger = FakeLedger()
        ledger.failures.append(("jp_test", LAYER, "RuntimeError"))
        _install(model, runtime, ledger=ledger)
        assert torch.equal(_logits(model), before)
        assert ledger.records == []

    def test_an_unknown_primitive_is_a_failure_not_a_steer(self, model, runtime):
        before = _logits(model)
        _, ledger = _install(model, runtime, spec=PrimitiveSpec("scale", u=_u(), strength=1.0))
        assert torch.equal(_logits(model), before)
        assert [f[2] for f in ledger.failures] == ["JLensPrimitiveUnsupportedError"]
