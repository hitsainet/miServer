"""One steering range, refused not clamped (ENH-018 049 FR-049.11; miWorkbench 057's rule)."""

from __future__ import annotations

import pytest

from miserver.core.steering_range import (
    STEERING_RANGE,
    SteeringStrengthOutOfRange,
    check_dial,
    check_document_range,
    check_effective,
    document_intensity_hi,
    max_intensity,
)


def test_the_bound_is_300_and_exactly_300_passes():
    assert STEERING_RANGE == 300.0
    check_document_range([(1, 6, 300.0)], None)
    check_document_range([(1, 6, 150.0)], 2.0)
    with pytest.raises(SteeringStrengthOutOfRange):
        check_document_range([(1, 6, 300.01)], None)


def test_the_user_story_250_at_0_1_serves_and_at_0_2_names_1_2():
    check_document_range([(5, 6, 250.0)], 1.0)
    with pytest.raises(SteeringStrengthOutOfRange) as e:
        check_document_range([(5, 6, 250.0)], 2.0)
    assert e.value.details["max_intensity"] == 1.2
    assert e.value.details["feature_idx"] == 5 and e.value.details["layer"] == 6


def test_absent_range_reads_as_1():
    assert document_intensity_hi({}) == 1.0
    assert document_intensity_hi({"budget": {"intensity": 1.0}}) == 1.0
    assert document_intensity_hi({"budget": {"intensity_range": [0.0, 2.0]}}) == 2.0


def test_two_members_keep_their_direction():
    """{300, 100} at λ = 1 serves both unchanged (cosine 1.0); there is no clamp to turn it."""
    values = [check_effective(v, feature_idx=i) for i, v in enumerate((300.0, 100.0))]
    assert values == [300.0, 100.0]
    with pytest.raises(SteeringStrengthOutOfRange):
        check_dial([(0, 6, 300.0), (1, 6, 100.0)], 1.3)


def test_max_intensity():
    assert max_intensity([250.0, -10.0]) == 1.2
    assert max_intensity([-300.0]) == 1.0
    assert max_intensity([]) is None and max_intensity([0.0]) is None


def test_inline_strength_is_refused_at_validation_before_admission():
    """FTID T14: the request model refuses, so no generation slot is taken for a request that cannot run."""
    from pydantic import ValidationError

    from miserver.api.schemas.openai import InlineSteeringFeature

    assert InlineSteeringFeature(index=1, strength=300.0).strength == 300.0
    with pytest.raises(ValidationError, match="STEERING_STRENGTH_OUT_OF_RANGE"):
        InlineSteeringFeature(index=1, strength=-300.5)


def test_manual_steering_bounds_come_from_the_constant():
    from pydantic import ValidationError

    from miserver.api.schemas.sae import SteeringBatchRequest, SteeringRequest

    assert SteeringRequest(feature_idx=1, value=300.0).value == 300.0
    with pytest.raises(ValidationError):
        SteeringRequest(feature_idx=1, value=300.5)
    with pytest.raises(ValidationError, match="STEERING_STRENGTH_OUT_OF_RANGE"):
        SteeringBatchRequest(steering={1: 301.0})


async def test_profile_create_refuses_outside_the_range():
    from unittest.mock import AsyncMock, MagicMock

    from miserver.services.profile_service import ProfileService

    repo = MagicMock()
    repo.name_exists = AsyncMock(return_value=False)
    repo.create = AsyncMock()
    service = ProfileService(repo, MagicMock())
    with pytest.raises(SteeringStrengthOutOfRange):
        await service.create_profile(name="p", steering={3: 300.01})
    repo.create.assert_not_called()
