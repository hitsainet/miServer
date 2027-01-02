"""A29 (2026-12-13): `inference_service.py` and `model_loader.py` were split by a behaviour-preserving
move. Three things must hold, or a patch, an import or a method silently stops meaning what it did:

1. every old import path still resolves, to the very object production calls;
2. every `InferenceService` method that moved is still reached through the class;
3. moved code never reads, as a bare global, a name that a test patches on the ORIGIN module. It
   reads it through the origin (`_svc.<name>` / `_ml.<name>`) at call time, so the patch reaches it.
   The patched set is DERIVED from the tests themselves (every `patch("<origin>.<name>")` string and
   every `patch.object` / `monkeypatch.setattr` on an origin alias), not hand-kept.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from tests.support.package_root import REPO_ROOT

ORIGINS = {
    "miserver.services.inference_service": (
        "_svc",
        ["miserver.services.inference." + m
         for m in ("steering", "probes", "llamacpp", "cbm", "scoring", "embeddings", "memory",
                   "request_state", "types", "chat_format",
                   "batching", "sensing")],
    ),
    "miserver.ml.model_loader": ("_ml", ["miserver.ml." + m for m in (
        "gguf_loader", "transformers_fit", "loaded_model", "checkpoint_inspect", "transformers_loader")]),
}


def _patched_on(origin: str) -> set[str]:
    """Names any test patches on `origin`, by AST over tests/."""
    names: set[str] = set()
    parent, _, leaf = origin.rpartition(".")
    for path in (REPO_ROOT / "tests").rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        aliases = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == parent:
                aliases |= {a.asname or a.name for a in node.names if a.name == leaf}
            elif isinstance(node, ast.Import):
                aliases |= {a.asname for a in node.names if a.name == origin and a.asname}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and node.value.startswith(origin + "."):
                names.add(node.value[len(origin) + 1:].split(".")[0])
            elif (isinstance(node, ast.Call) and len(node.args) >= 2
                  and isinstance(node.args[0], ast.Name) and node.args[0].id in aliases
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                names.add(node.args[1].value)
    return names


def _bound_in(fn: ast.AST) -> set[str]:
    bound = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            bound |= {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs}
            bound |= {x.arg for x in (a.vararg, a.kwarg) if x}
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


def _functions(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from (m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)))


@pytest.mark.parametrize("origin", sorted(ORIGINS))
def test_the_derived_patch_set_is_not_empty(origin):
    """A parser that finds nothing would let the next test pass by checking nothing."""
    assert {"torch", "logger"} <= _patched_on(origin)


@pytest.mark.parametrize("origin", sorted(ORIGINS))
def test_moved_code_reads_every_patched_name_through_its_origin(origin):
    accessor, modules = ORIGINS[origin]
    patched = _patched_on(origin)
    bare, through = [], 0
    for name in modules:
        module = importlib.import_module(name)
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for fn in _functions(tree):
            local = _bound_in(fn)
            for stmt in fn.body:
                for node in ast.walk(stmt):
                    if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                            and node.id in patched and node.id not in local):
                        bare.append(f"{name}.{fn.name}: {node.id}")
                    elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                          and node.value.id == accessor):
                        through += 1
    assert through > 50, f"only {through} reads through {accessor}: the scan found nothing?"
    assert not bare, f"patched on {origin} but read as a bare global (a patch misses it): {bare}"


@pytest.mark.parametrize("origin", sorted(ORIGINS))
def test_the_accessor_is_the_origin_module(origin):
    accessor, modules = ORIGINS[origin]
    real = importlib.import_module(origin)
    for name in modules:
        assert getattr(getattr(importlib.import_module(name), accessor), "__name__") == origin
        assert getattr(getattr(importlib.import_module(name), accessor), "torch") is real.torch


def test_every_model_loader_name_still_resolves_to_the_moved_object():
    from miserver.ml import (checkpoint_inspect, gguf_loader, loaded_model, model_loader,
                             transformers_fit, transformers_loader)

    moved = 0
    for module in (gguf_loader, transformers_fit, loaded_model, checkpoint_inspect,
                   transformers_loader):
        for name, value in vars(module).items():
            if (isinstance(value, type) or callable(value) and hasattr(value, "__code__")) \
                    and value.__module__ == module.__name__ and name != "_Origin":
                if name.startswith("_") and not hasattr(model_loader, name):
                    continue  # A29 T1: a private re-export nothing used was trimmed
                assert getattr(model_loader, name) is value, name
                moved += 1
    assert moved >= 40


def test_every_inference_method_is_reached_through_the_service():
    from miserver.services import inference_service

    service = inference_service.InferenceService
    mixins = [k for k in service.__mro__ if k.__name__.endswith("Mixin")]
    assert len(mixins) == 9
    reached = 0
    for mixin in mixins:
        for name, value in vars(mixin).items():
            if callable(value) and not name.startswith("__"):
                assert getattr(service, name) is getattr(mixin, name), name
                reached += 1
    assert reached > 100


def test_a_patch_on_the_origin_reaches_moved_code(monkeypatch):
    """Behaviour, not source: patch a constant on model_loader, call the moved function through
    model_loader, and the answer moves with it."""
    from miserver.ml import model_loader

    args = dict(path="x.gguf", kv_cache_type="f16", free_vram_mb=20_000, weights_mb=4_000,
                bytes_per_token=100_000.0)
    before = model_loader.predicted_max_context(**args)
    monkeypatch.setattr(model_loader, "_GGUF_RUNTIME_OVERHEAD_MB", 10_000)
    after = model_loader.predicted_max_context(**args)
    assert before is not None and after is not None and after < before
