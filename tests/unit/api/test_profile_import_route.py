"""`POST /api/profiles/import` refusals answer with their codes instead of raising.

A local `from miserver.api.schemas.common import ApiResponse` inside `import_profile` made the name
local to the whole function, so the cluster-document branch above it raised `UnboundLocalError`
(ruff F823) and answered 500 instead of `IS_CLUSTER_DOCUMENT`. Nothing tested either branch.

Since DEBT-055-b (2026-12-28) the route counts its body before parsing it and hands the document to
`import_profile_document`, which these tests call.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from miserver.api.routes.management.profiles import import_profile_document as import_profile
from miserver.core.errors import MiServerError


async def test_a_cluster_document_is_redirected_not_raised():
    service = AsyncMock()
    response = await import_profile(service, {"kind": "mistudio.cluster-definition/v1", "name": "humor"})

    assert response.success is False
    assert response.error is not None and response.error.code == "IS_CLUSTER_DOCUMENT"
    assert "/api/clusters/import" in response.error.message
    service.create_profile.assert_not_called()


async def test_invalid_steering_keys_are_refused_with_their_names():
    service = AsyncMock()
    response = await import_profile(service, {"name": "p", "steering": {"12": 1.0, "abc": 2.0}})

    assert response.success is False
    assert response.error is not None and response.error.code == "VALIDATION_ERROR"
    assert response.error.details == {"invalid_keys": ["abc"]}
    service.create_profile.assert_not_called()


async def test_a_profile_document_is_created():
    class _Created(Exception):
        pass

    service = AsyncMock()
    service.create_profile.side_effect = _Created  # stop at the call; its payload is the point

    with pytest.raises(_Created):
        await import_profile(service, {"version": "1.0", "name": "p", "steering": {"12": 1.5},
                                       "created_at": "2026-01-01T00:00:00", "updated_at": None})

    service.create_profile.assert_awaited_once()
    assert service.create_profile.await_args.kwargs["steering"] == {12: 1.5}


@pytest.mark.parametrize("payload,code", [
    # ENH-018 049 (FR-049.13): any other kind is not read as a flat profile.
    ({"kind": "something-else", "name": "p", "steering": {"12": 1.5}}, "DOCUMENT_VERSION_UNSUPPORTED"),
    # Unknown keys and other versions are refused, never ignored (X58).
    ({"name": "p", "steering": {"12": 1.5}, "scope": "generated"}, "VALIDATION_ERROR"),
    ({"version": "2.0", "name": "p", "steering": {"12": 1.5}}, "VALIDATION_ERROR"),
])
async def test_other_documents_are_refused_not_flattened(payload, code):
    service = AsyncMock()
    with pytest.raises(MiServerError) as e:
        await import_profile(service, payload)
    assert e.value.code == code
    service.create_profile.assert_not_called()
