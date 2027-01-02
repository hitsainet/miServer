"""The steering status names its unit, each feature's norms and the range (ENH-018 049 FR-049.15, FR-049.11)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from miserver.api.routes.management.saes import _status


def test_status_lists_decoder_and_push_norms_per_steered_feature():
    w_dec = torch.zeros(8, 4)
    w_dec[2] = torch.tensor([3.0, 4.0, 0.0, 0.0])    # ‖d_2‖ = 5
    w_dec[5] = torch.tensor([0.0, 0.0, 1.0, 0.0])    # ‖d_5‖ = 1
    service = MagicMock()
    service.steering_target.return_value = SimpleNamespace(sae=SimpleNamespace(W_dec=w_dec), sae_id="s", layer=3)
    status = _status(service, True, {2: -10.0, 5: 4.0}, None, None)
    assert status.strength_unit == "raw_decoder_absolute"
    assert status.norms[2].decoder_norm == pytest.approx(5.0) and status.norms[2].push_norm == pytest.approx(50.0)
    assert status.norms[5].decoder_norm == pytest.approx(1.0) and status.norms[5].push_norm == pytest.approx(4.0)
    assert status.range is not None and status.range.value == 300.0
    assert status.range.source == {"kind": "to_be_measured", "ref": "relative-strength-study"}
