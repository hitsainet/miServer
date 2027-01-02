"""The singleton method-shadow guard (review of train S-2, 2026-11-28; `tests/support/singleton_guard.py`).

A `monkeypatch.setattr` on a singleton INSTANCE leaves the bound method behind on undo, and that shadow made nine
unit tests red only after an integration file ran in the same process. `tests/conftest.py`'s
`pytest_runtest_teardown` wrapper fails the test that leaves one. These check the detection and that the wrapper is
in the LIVE plugin registry (not that the module imports).

Control (record `0xcc/reviews/train_s2_review_2026-11-28.md`): the instance patch restored in
`test_single_serving_derivation.py` with this guard in place -> that test errors at teardown, by name.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from tests.support import singleton_guard


def test_every_listed_singleton_is_one():
    for module_name, class_name in singleton_guard.SINGLETONS:
        cls = getattr(importlib.import_module(module_name), class_name)
        assert hasattr(cls, "_instance"), f"{module_name}.{class_name} has no `_instance`: the list is stale"


def test_a_bound_method_left_on_the_instance_is_found_and_removed(monkeypatch):
    from miserver.services.sae_service import AttachedSAEState

    state = AttachedSAEState()
    assert "entries" not in singleton_guard.method_shadows()
    # What monkeypatch's undo of `setattr(state, "entries", fn)` leaves behind.
    state.__dict__["entries"] = state.entries
    try:
        assert singleton_guard.method_shadows() == ["AttachedSAEState.entries"]
        singleton_guard.remove_shadows()
        assert singleton_guard.method_shadows() == []
        assert "entries" not in state.__dict__
    finally:
        state.__dict__.pop("entries", None)
    # A data attribute of the instance is not a shadow.
    assert "_entries" in state.__dict__ and singleton_guard.method_shadows() == []


def test_the_teardown_wrapper_is_registered_from_the_tests_conftest(request):
    impls = request.config.pluginmanager.hook.pytest_runtest_teardown.get_hookimpls()
    ours = [i for i in impls
            if Path(getattr(i.plugin, "__file__", "") or "").resolve()
            == Path(__file__).resolve().parents[1] / "conftest.py"]
    assert len(ours) == 1, [getattr(i.plugin, "__file__", i.plugin) for i in impls]
    assert ours[0].wrapper is True


def test_the_registered_wrapper_fails_a_test_that_leaves_a_shadow_and_removes_it(request):
    """Driven through the hook implementation the live registry holds: a shadow left after teardown is an error
    naming the test, and the next test starts without it."""
    from types import SimpleNamespace

    import pytest

    from miserver.services.sae_service import AttachedSAEState

    (impl,) = [i for i in request.config.pluginmanager.hook.pytest_runtest_teardown.get_hookimpls()
               if Path(getattr(i.plugin, "__file__", "") or "").resolve()
               == Path(__file__).resolve().parents[1] / "conftest.py"]
    state = AttachedSAEState()

    clean = impl.function(item=SimpleNamespace(nodeid="clean::test"), nextitem=None)
    next(clean)
    with pytest.raises(StopIteration):
        clean.send("teardown result")

    leaky = impl.function(item=SimpleNamespace(nodeid="leaky::test"), nextitem=None)
    next(leaky)
    state.__dict__["entries"] = state.entries  # left by the test, found after its fixtures were torn down
    try:
        with pytest.raises(AssertionError, match=r"leaky::test left \['AttachedSAEState\.entries'\]"):
            leaky.send(None)
        assert "entries" not in state.__dict__
    finally:
        state.__dict__.pop("entries", None)
