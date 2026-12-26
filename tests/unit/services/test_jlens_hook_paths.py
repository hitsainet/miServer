"""048 tasks 3.5 and 3.9: the J-Lens write hook on InferenceService's paths (FTDD §6.5, §6.6; IC-048-11).

3.5: `_unsteered()` enters the J-Lens suppression, so scoring (`_unsteered_next_token_logits`), embeddings
(`create_embeddings`) and `run_model_work` read the unsteered model bitwise while a profile is active (M4).
3.9: any active profile routes serial with `reason="jlens_intervention_active"` (M26); a `prompt`/`generated`-scoped
profile drops the speculative draft.

The profile is installed through the real `JLensWriteHooker` on a real tiny Llama, registered in the real
`JLensRuntime`; the ledger is a fake of the activation lane's (see `tests/unit/ml/test_jlens_write_hooker.py`).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from miserver.api.schemas.openai import EmbeddingRequest
from miserver.ml.generation_config import GenerationConfig
from miserver.ml.jlens_write_hooker import JLensWriteHooker
from miserver.services.jlens_primitives import PrimitiveSpec
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer
from tests.unit.ml.test_jlens_write_hooker import FakeLedger

PID = "jp_paths"


@pytest.fixture(autouse=True)
def clean():
    JLensRuntime().reset()
    yield
    JLensRuntime().reset()
    clear_loaded()


@pytest.fixture
def setup():
    model, tok = word_model(), word_tokenizer()
    svc = make_service(model, tok)
    return svc, model, tok


def _activate(model, positions="all"):
    JLensRuntime().install(InstalledProfile(profile_id=PID, name="p", layers=(0,), primitive="additive",
                                            positions=positions))
    u = torch.nn.functional.normalize(torch.ones(model.config.hidden_size), dim=0)
    ledger = FakeLedger(n_prompt=3)
    JLensWriteHooker().install(model, 0, PID, PrimitiveSpec("additive", u=u, strength=6.0),
                               positions=positions, ledger=ledger, runtime=JLensRuntime())
    return ledger


IDS = {"input_ids": torch.tensor([[0, 7, 9, 12]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)}


class TestSuppression:
    def test_scoring_logits_are_bitwise_the_unsteered_model(self, setup):
        svc, model, _ = setup
        before = svc._unsteered_next_token_logits(dict(IDS))
        ledger = _activate(model)
        assert not torch.equal(svc._next_token_logits(dict(IDS)), before)  # the profile does steer
        assert torch.equal(svc._unsteered_next_token_logits(dict(IDS)), before)
        assert len(ledger.records) == 1  # only the steered call wrote

    async def test_run_model_work_is_unsteered(self, setup):
        svc, model, _ = setup

        def fwd():
            with torch.no_grad():
                return model(**IDS).logits

        before = fwd()
        _activate(model)
        assert not torch.equal(fwd(), before)
        assert torch.equal(await svc.run_model_work(fwd), before)

    async def test_embeddings_are_unsteered(self, setup):
        svc, model, _ = setup
        req = EmbeddingRequest(model="tiny", input="w1 w2 w3")
        before = (await svc.create_embeddings(req)).data[0].embedding
        ledger = _activate(model)
        after = (await svc.create_embeddings(req)).data[0].embedding
        assert after == before
        assert ledger.records == []


class _CBM:
    is_running = True

    def sampling_params_match(self, *_a):
        return True


class TestSerialRouting:
    def test_any_active_profile_routes_serial_with_its_reason(self, setup):
        svc, model, _ = setup
        svc._cbm_backend = _CBM()
        assert svc._use_cbm_for_request() is True
        _activate(model)
        with patch("miserver.services.inference_service.logger") as log:
            assert svc._use_cbm_for_request() is False
        reasons = [c.kwargs.get("reason") for c in log.info.call_args_list
                   if c.args and c.args[0] == "cbm_routing_fallback_to_serial"]
        assert reasons == ["jlens_intervention_active"]

    def test_an_inert_profile_does_not_hold_routing(self, setup):
        svc, model, _ = setup
        svc._cbm_backend = _CBM()
        _activate(model)
        JLensRuntime().disable(PID)
        assert svc._use_cbm_for_request() is True


class TestSpeculative:
    def _kwargs(self, svc):
        svc._speculative_model_id = "draft"
        svc._draft_model = MagicMock()
        svc._speculative_num_tokens = 3
        inputs = MagicMock()
        inputs.items.return_value = list(IDS.items())
        inputs.__getitem__ = lambda _s, k: IDS[k]
        with patch.object(svc, "_get_input_device", return_value="cpu"):
            return svc._build_generate_kwargs(GenerationConfig(), inputs)

    @pytest.mark.parametrize("positions", ["prompt", "generated"])
    def test_a_scoped_profile_drops_the_draft(self, setup, positions):
        svc, model, _ = setup
        _activate(model, positions)
        kw = self._kwargs(svc)
        assert "assistant_model" not in kw and "num_assistant_tokens" not in kw

    def test_an_all_positions_profile_keeps_the_draft(self, setup):
        svc, model, _ = setup
        _activate(model, "all")
        kw = self._kwargs(svc)
        assert kw.get("num_assistant_tokens") == 3

    def test_no_profile_keeps_the_draft(self, setup):
        svc, _model, _ = setup
        assert self._kwargs(svc).get("num_assistant_tokens") == 3
