"""Method shadows left on miServer's process-wide singletons (review of train S-2, 2026-11-28).

`monkeypatch.setattr(<the singleton instance>, "<method>", fn)` records the BOUND method as the old value (the name
resolves through the class; `raising` makes no difference), so its undo writes that bound method onto the instance
instead of deleting it (`unittest.mock.patch.object` deletes it, and is safe). The singleton then carries an instance attribute that hides the class's method for the rest of the
process, and every later `patch("...<Class>.<method>")` patches the class under it: nine unit tests went red only
after `tests/integration/test_single_serving_derivation.py` ran in the same process. `tests/conftest.py`
(`pytest_runtest_teardown`) fails any test that leaves one, by name, and removes it.
"""

from __future__ import annotations

import sys

#: (module, class) of every singleton with an `_instance` in `miserver/`.
SINGLETONS = (
    ("miserver.services.sae_service", "AttachedSAEState"),
    ("miserver.services.probe_runtime", "ProbeRuntimeState"),
    ("miserver.ml.model_loader", "LoadedModelState"),
)


def _live() -> list[tuple[str, object]]:
    out = []
    for module_name, class_name in SINGLETONS:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        instance = getattr(cls, "_instance", None) if cls is not None else None
        if instance is not None:
            out.append((class_name, instance))
    return out


def method_shadows() -> list[str]:
    """`<Class>.<name>` for every instance attribute of a live singleton that hides a method of its class."""
    found = []
    for class_name, instance in _live():
        for name in list(getattr(instance, "__dict__", {})):
            owner = next((k for k in type(instance).__mro__ if name in vars(k)), None)
            if owner is not None and not name.startswith("__") and callable(vars(owner)[name]):
                found.append(f"{class_name}.{name}")
    return found


def remove_shadows() -> None:
    for _, instance in _live():
        for name in list(getattr(instance, "__dict__", {})):
            owner = next((k for k in type(instance).__mro__ if name in vars(k)), None)
            if owner is not None and not name.startswith("__") and callable(vars(owner)[name]):
                instance.__dict__.pop(name, None)
