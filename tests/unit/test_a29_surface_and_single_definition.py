"""A29 guards G-3 and G-4 (suite plan `specs/A29-miserver-split/PLAN.md` §7.1).

G-3, surface snapshot. `tests/fixtures/a29_public_surface.json` records, from before the rest of the
split, every name of `inference_service`, `model_loader` and the `InferenceService` class, with each
callable's parameters (name, kind, whether it has a default). A move must keep every recorded name
with the same parameters: a dropped re-export or a changed signature goes red here. New names are
allowed (a new mixin, a new module's import). A deliberate removal (T1) edits the snapshot in the
same commit, so it shows in review.

Regenerate only on purpose: `A29_WRITE_SURFACE=1 pytest tests/unit/test_a29_surface_and_single_definition.py`.

G-4, single definition. State that must exist once is bound once in `miserver/` (by AST over every
source file) and the facade's name is that very object: every context variable of the service, the
`LoadedModelState` singleton class, the in-place-mutated `_TORCH_TOUCHED_INDICES` set, and the
`_probe_record_tasks` class attribute (which stays on `InferenceService` itself). A second
definition would split the state between two objects with no error anywhere.
"""

from __future__ import annotations

import ast
import contextvars
import importlib
import inspect
import json
import os
import types

import pytest

from tests.support.package_root import REPO_ROOT, package_root

SNAPSHOT = REPO_ROOT / "tests" / "fixtures" / "a29_public_surface.json"
MODULES = ("miserver.services.inference_service", "miserver.ml.model_loader")
SERVICE = "miserver.services.inference_service:InferenceService"


def _describe(value: object) -> object:
    if isinstance(value, type):
        return "class"
    if isinstance(value, property):
        return "property"
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    if callable(value) and hasattr(value, "__code__") or isinstance(value, types.MethodType):
        params = inspect.signature(inspect.unwrap(value)).parameters.values()
        return [[p.name, p.kind.name, p.default is not inspect.Parameter.empty] for p in params]
    return type(value).__name__


def _surface() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for name in MODULES:
        module = importlib.import_module(name)
        out[name] = {k: _describe(v) for k, v in vars(module).items()
                     if not k.startswith("__") and not isinstance(v, types.ModuleType)}
    service = importlib.import_module(MODULES[0]).InferenceService
    out[SERVICE] = {k: _describe(inspect.getattr_static(service, k)) for k in dir(service)
                    if not (k.startswith("__") and k.endswith("__"))}
    return out


def test_the_public_surface_keeps_every_recorded_name_and_signature():
    current = _surface()
    if os.environ.get("A29_WRITE_SURFACE") == "1":
        SNAPSHOT.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n")
    recorded = json.loads(SNAPSHOT.read_text())
    assert set(recorded) == set(current)
    assert sum(len(v) for v in recorded.values()) > 500, "the snapshot is nearly empty"
    missing, changed = [], []
    for owner, names in recorded.items():
        for name, shape in names.items():
            if name not in current[owner]:
                missing.append(f"{owner}.{name}")
            elif current[owner][name] != shape:
                changed.append(f"{owner}.{name}: {shape} -> {current[owner][name]}")
    assert not missing, f"names dropped from the surface (a lost re-export?): {missing}"
    assert not changed, f"signatures changed by a move: {changed}"


# ---------------------------------------------------------------------------------------------- G-4

def _bindings(name: str) -> list[str]:
    """Every place in miserver/ that binds `name` at module or class level (not imports)."""
    sites = []
    for path in sorted(package_root().rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scopes = [tree.body] + [n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        for body in scopes:
            for node in body:
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and node.name == name:
                    sites.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
                for t in targets:
                    if isinstance(t, ast.Name) and t.id == name:
                        sites.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    return sites


def _context_variables() -> dict[str, contextvars.ContextVar]:
    """Derived from the live facade, not a hand list: every context variable it exposes."""
    facade = importlib.import_module(MODULES[0])
    return {k: v for k, v in vars(facade).items() if isinstance(v, contextvars.ContextVar)}


def test_the_service_context_variables_are_found():
    names = set(_context_variables())
    assert {"_SLOT_OWNER", "_REQUEST_OUTCOME", "_SERVED_MODEL", "_PROBE_VERDICTS",
            "_STEERING_REPORT", "_REQUEST_STEERING"} <= names
    assert len(names) >= 9


def _defining_module(site: str) -> object:
    rel = site.rsplit(":", 1)[0]
    return importlib.import_module(rel.removesuffix(".py").replace("/", "."))


@pytest.mark.parametrize("name", sorted(_context_variables()))
def test_each_context_variable_is_defined_once_and_the_facade_holds_it(name):
    sites = _bindings(name)
    assert len(sites) == 1, f"{name} bound {len(sites)} times: {sites}"
    facade = importlib.import_module(MODULES[0])
    assert getattr(facade, name) is getattr(_defining_module(sites[0]), name)


@pytest.mark.parametrize("name", ["LoadedModelState", "_TORCH_TOUCHED_INDICES"])
def test_model_loader_state_is_defined_once_and_re_exported_as_itself(name):
    sites = _bindings(name)
    assert len(sites) == 1, f"{name} bound {len(sites)} times: {sites}"
    loader = importlib.import_module(MODULES[1])
    assert getattr(loader, name) is getattr(_defining_module(sites[0]), name)
    facade = importlib.import_module(MODULES[0])
    if name == "LoadedModelState":
        assert facade.LoadedModelState is loader.LoadedModelState


def test_probe_record_tasks_is_defined_once_on_the_service_class_itself():
    sites = _bindings("_probe_record_tasks")
    assert len(sites) == 1, sites
    assert sites[0].startswith("miserver/services/inference_service.py:")
    service = importlib.import_module(MODULES[0]).InferenceService
    assert "_probe_record_tasks" in vars(service)


def test_no_method_is_defined_twice_across_the_service_mro():
    """A mixin method shadowed by another base (or the class) would silently stop running."""
    service = importlib.import_module(MODULES[0]).InferenceService
    seen: dict[str, str] = {}
    dupes = []
    for klass in service.__mro__[:-1]:
        for name, value in vars(klass).items():
            if callable(value) and not name.startswith("__"):
                if name in seen:
                    dupes.append(f"{name}: {seen[name]} and {klass.__name__}")
                seen[name] = klass.__name__
    assert not dupes, dupes
