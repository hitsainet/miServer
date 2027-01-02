"""A29: each facade and each split module declares `__all__`, and it is exactly the surface the
module defines (plus, for the two facades, what they re-export from the split modules), derived by
AST in `tests/support/a29_all.py`. A re-export added or dropped without updating `__all__` goes
red here, so every public name stays a deliberate one; every listed name must resolve."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from tests.support.a29_all import MODULES, public_names


@pytest.mark.parametrize("name", MODULES)
def test_all_is_exactly_the_derived_public_surface(name):
    module = importlib.import_module(name)
    declared = module.__dict__.get("__all__")
    assert declared is not None, f"{name} has no __all__"
    assert sorted(declared) == public_names(name, Path(module.__file__))
    assert len(declared) == len(set(declared)), "duplicate entries"
    for entry in declared:
        assert hasattr(module, entry), f"{name}.__all__ names {entry}, which does not resolve"


def test_the_facades_list_their_main_names():
    from miserver.ml import model_loader
    from miserver.services import inference_service

    assert {"InferenceService", "ScoreSpec", "reset_steering_memo", "ServedModel"} \
        <= set(inference_service.__all__)
    assert {"ModelLoader", "LoadedModelState", "load_gguf_model", "ModelLoadContext"} \
        <= set(model_loader.__all__)
