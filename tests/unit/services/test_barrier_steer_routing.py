"""056 FTASKS 5.3 (FR-056.22; NCs M19, M20): while a barrier is armed to steer, a continuous-batching-eligible request
routes serial (log reason `barrier_steering_armed`) and a request with a draft model decodes without it (log
`speculative_disabled_for_barrier_steering`); once disarmed, both come back.

The barrier is installed through the REAL process runtime (`barrier_steer_runtime.RUNTIME`, the object the clauses
read) on a real tiny model's layer 0 with a real `BarrierProbeHead`; no flag is patched.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from miserver.ml.generation_config import GenerationConfig
from miserver.ml.layer_resolution import get_layer
from miserver.services.barrier_steer_runtime import RUNTIME
from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer
from tests.unit.ml.barrier_steer_fixtures import composition, head

IDS = {"input_ids": torch.tensor([[0, 7, 9, 12]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)}


class _CBM:
    is_running = True

    def sampling_params_match(self, *_a):
        return True


@pytest.fixture
def setup():
    RUNTIME.remove_all("test")
    model, tok = word_model(), word_tokenizer()
    svc = make_service(model, tok)
    yield svc, model
    RUNTIME.remove_all("test")
    clear_loaded()


def _arm(model) -> None:
    d = model.config.hidden_size
    RUNTIME.install(0, composition(("pr_route", head(-5.0, d=d), 0.1)), get_layer(model, 0))
    assert RUNTIME.any_armed()


def _reasons(log, event: str) -> list:
    return [c.kwargs.get("reason") for c in log.info.call_args_list if c.args and c.args[0] == event]


def test_an_armed_barrier_routes_serial_with_its_reason_and_disarmed_it_does_not(setup):
    svc, model = setup
    svc._cbm_backend = _CBM()
    assert svc._use_cbm_for_request() is True
    _arm(model)
    with patch("miserver.services.inference_service.logger") as log:
        assert svc._use_cbm_for_request() is False
    assert _reasons(log, "cbm_routing_fallback_to_serial") == ["barrier_steering_armed"]
    RUNTIME.remove(0)
    assert svc._use_cbm_for_request() is True


def _kwargs(svc):
    svc._speculative_model_id = "draft"
    svc._draft_model = MagicMock()
    svc._speculative_num_tokens = 3
    inputs = MagicMock()
    inputs.items.return_value = list(IDS.items())
    inputs.__getitem__ = lambda _s, k: IDS[k]
    with patch.object(svc, "_get_input_device", return_value="cpu"):
        return svc._build_generate_kwargs(GenerationConfig(), inputs)


def test_an_armed_barrier_drops_the_draft_with_its_log_and_disarmed_it_keeps_it(setup):
    svc, model = setup
    assert _kwargs(svc).get("num_assistant_tokens") == 3
    _arm(model)
    with patch("miserver.services.inference_service.logger") as log:
        kw = _kwargs(svc)
    assert "assistant_model" not in kw and "num_assistant_tokens" not in kw
    assert [c.args[0] for c in log.info.call_args_list if c.args].count("speculative_disabled_for_barrier_steering") == 1
    RUNTIME.remove(0)
    assert _kwargs(svc).get("num_assistant_tokens") == 3
