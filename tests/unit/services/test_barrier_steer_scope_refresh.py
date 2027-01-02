"""056 D28 (FR-056.40b): the barrier scope cache follows the ACTIVE profile's `barrier_ids` after every write that can
change it, made through `ProfileService` itself, so every caller refreshes it: the profile routes, the cluster
routes (`ClusterService` delegates to these methods) and unload teardown (`deactivate_profile`). Before 2026-12-28
only the profile routes refreshed it, so a cluster-route activation left the previous profile's barriers in scope.

Negative controls (056 controls record): each `_refresh_barrier_scope()` call removed → its test red.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from miserver.db.models.profile import Profile
from miserver.db.repositories.profile_repository import ProfileRepository
from miserver.services import barrier_steer_arming as arming
from miserver.services.profile_service import ProfileService
from tests.unit.f28_fixtures import db  # noqa: F401


@pytest.fixture
async def svc(db):  # noqa: F811
    arming.reset_for_tests()
    async with db() as session:
        session.add_all([Profile(id="prof_a", name="a", steering={}, is_active=False, barrier_ids=["pr_x"]),
                         Profile(id="prof_b", name="b", steering={}, is_active=False, barrier_ids=["pr_y"])])
        await session.commit()
    async with db() as session:
        yield ProfileService(ProfileRepository(session), MagicMock())
    arming.reset_for_tests()


def _scope():
    s = arming.active_scope()
    return None if s is None else (s.profile_id, sorted(s.barrier_ids))


@pytest.mark.asyncio
async def test_activate_reads_the_new_profiles_barriers(svc):
    await svc.activate_profile("prof_a", apply_steering=False)
    assert _scope() == ("prof_a", ["pr_x"])
    await svc.activate_profile("prof_b", apply_steering=False)
    assert _scope() == ("prof_b", ["pr_y"])


@pytest.mark.asyncio
async def test_deactivate_leaves_nothing_in_scope(svc):
    await svc.activate_profile("prof_a", apply_steering=False)
    await svc.deactivate_profile("prof_a", clear_steering=False)
    assert _scope() is None


@pytest.mark.asyncio
async def test_update_of_the_active_profiles_list_is_read_at_once(svc):
    await svc.activate_profile("prof_a", apply_steering=False)
    await svc.update_profile("prof_a", barrier_ids=["pr_x", "pr_z"])
    assert _scope() == ("prof_a", ["pr_x", "pr_z"])


@pytest.mark.asyncio
async def test_delete_of_the_active_profile_leaves_nothing_in_scope(svc):
    await svc.activate_profile("prof_a", apply_steering=False)
    await svc.delete_profile("prof_a")
    assert _scope() is None
