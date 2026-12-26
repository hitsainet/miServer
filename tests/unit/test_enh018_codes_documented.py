"""ENH-018 049 FTASKS 12.3, 12.6 (FR-049.28): every refusal code 049 added has a row on the manual's error-code page,
with its HTTP status and a next step.

The codes are read from the error classes themselves (`.code`, `.status_code`), so a renamed code or a changed status
goes red here. `test_documented_refusal_codes_are_sent.py` checks the other direction (a documented code is sent).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from miserver.core.document_versions import (
    DocumentFieldRefused,
    DocumentVersionUnsupported,
    SteeringScopeNotSupported,
    SteeringUnitUnsupported,
)
from miserver.core.errors import JLensRecipeUnsupportedError, SensingThresholdMissing
from miserver.core.steering_range import SteeringStrengthOutOfRange
from miserver.core.steering_sign import SteeringSignConflict
from miserver.ml.sae_encode import SaeEncodeUnsupported

PAGE = Path(__file__).resolve().parents[2] / "manual" / "docs" / "reference" / "error-codes.md"

ENH018_ERRORS = (
    SaeEncodeUnsupported,
    SteeringStrengthOutOfRange,
    SteeringSignConflict,
    SteeringScopeNotSupported,
    SteeringUnitUnsupported,
    DocumentVersionUnsupported,
    DocumentFieldRefused,
    SensingThresholdMissing,
    JLensRecipeUnsupportedError,
)


def _rows() -> dict[str, tuple[str, str]]:
    rows = {}
    for m in re.finditer(r"^\|\s*`([A-Z][A-Z0-9_]+)`\s*\|\s*(\d{3})\S*\s*\|(.*)\|\s*$", PAGE.read_text(), re.M):
        rows[m.group(1)] = (m.group(2), m.group(3))
    return rows


@pytest.mark.parametrize("error", ENH018_ERRORS, ids=lambda e: e.code)
def test_each_049_code_has_a_row_with_its_status_and_next_step(error):
    rows = _rows()
    assert error.code in rows, f"{error.code} has no row on {PAGE.name}"
    status, meaning = rows[error.code]
    assert int(status) == error.status_code
    assert "**Next:**" in meaning, f"{error.code}'s row names no next step"


def test_the_page_no_longer_promises_the_old_clamp():
    text = PAGE.read_text()
    assert "clamped to ±200 at apply time" not in text
    assert "STEERING_STRENGTH_OUT_OF_RANGE" in text


def test_the_sae_page_names_every_encode_refusal_reason():
    """FR-049.28: `sae-management.md` documents each `SAE_ENCODE_UNSUPPORTED` reason the code can send."""
    from miserver.ml.sae_encode import REASONS

    text = (PAGE.parents[1] / "features" / "sae-management.md").read_text()
    missing = [r for r in REASONS if f"`{r}`" not in text]
    assert not missing, f"sae-management.md does not name {missing}"
