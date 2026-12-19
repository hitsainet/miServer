"""The write scope through the profile service (2026-12-19): stored at import and by `set_scope`, refused while
active and for a non-linear primitive, and carried by activation into the hooker (payload and count), so the two
write matrices of every layer hold the hooks and the block output holds none. Removing the `scope=` wiring in
`activate` turns `test_activation_installs_on_the_write_matrices` red."""

from __future__ import annotations

import pytest

from miserver.core.errors import JLensProfileActiveError, JLensWriteScopeUnsupportedError
from miserver.ml.jlens_write_points import write_modules
from miserver.ml.layer_resolution import get_layer
from miserver.services import jlens_profile_service as svc
from miserver.services.jlens_runtime import JLensRuntime
from tests.unit.services.test_jlens_profile_activation import Slot, _activate, _row, jroot, world  # noqa: F401

pytestmark = pytest.mark.usefixtures("app_db")


def _ablation(world, layers):
    return world.doc(primitive="projective_ablation", strength=None, layers=layers)


async def test_import_stores_the_default_scope_and_a_named_one(app_db, world):
    async with app_db() as s:
        row = await svc.import_(s, _ablation(world, [1]))
    assert row.scope == "block_output"
    async with app_db() as s:  # the same document again, naming write: the stored profile's scope moves
        again = await svc.import_(s, _ablation(world, [1]), scope="write")
    assert again.id == row.id and (await _row(app_db, row.id)).scope == "write"


async def test_write_scope_is_refused_for_a_non_linear_primitive(app_db, world):
    row = await world.imported(layers=[1])  # additive
    async with app_db() as s:
        with pytest.raises(JLensWriteScopeUnsupportedError):
            await svc.set_scope(s, row.id, "write")
    assert (await _row(app_db, row.id)).scope == "block_output"


async def test_activation_installs_on_the_write_matrices(app_db, world):
    async with app_db() as s:
        row = await svc.import_(s, _ablation(world, [1, 2]), scope="write")
    calls = []

    class Spy:
        def __init__(self):
            from miserver.ml.jlens_write_hooker import JLensWriteHooker

            self.real = JLensWriteHooker()

        def install(self, *a, **k):
            calls.append((a[1], k.get("scope")))
            return self.real.install(*a, **k)

    ans = await _activate(app_db, row.id, hooker=Spy())
    assert ans["scope"] == "write" and calls == [(1, "write"), (2, "write")]
    model = world.loaded.model
    for layer in (1, 2):
        assert len(get_layer(model, layer)._forward_hooks) == 0
        assert [len(m._forward_hooks) for _, m in write_modules(model, layer)] == [1, 1]
    assert JLensRuntime().get(row.id).scope == "write"
    async with app_db() as s:  # active: the scope cannot move under it
        with pytest.raises(JLensProfileActiveError):
            await svc.set_scope(s, row.id, "block_output")
    async with app_db() as s:
        await svc.deactivate(s, row.id, inference=Slot())
    async with app_db() as s:
        assert (await svc.set_scope(s, row.id, "block_output")).scope == "block_output"


async def test_the_default_scope_still_hooks_the_block_output(app_db, world):
    async with app_db() as s:
        row = await svc.import_(s, _ablation(world, [2]))
    ans = await _activate(app_db, row.id)
    assert ans["scope"] == "block_output"
    assert len(get_layer(world.loaded.model, 2)._forward_hooks) == 1
