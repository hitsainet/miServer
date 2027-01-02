"""The source of `InferenceService` after A29 split it into `inference_service.py` plus mixins under
`miserver/services/inference/`.

A guard that parses one file finds nothing in the methods that moved and, if it asserts an absence,
passes by checking nothing. Read the service through these helpers instead:

- `service_files()`: every file that holds part of the service, `inference_service.py` first, then
  the mixins in MRO order, then the package's helper modules;
- `service_source()`: their text joined, for guards that scan the whole module;
- `service_class_node()`: one synthetic `ClassDef` holding every method of the MRO, most derived
  definition winning, for guards that walk the class body;
- `service_tree()`: a `Module` holding every top-level statement of every file, the merged class
  in place of the real one.

Moved code reads the service module's globals as `_svc.<name>`; `global_name(node)` returns the
name for both `name` and `_svc.name`, so a guard matching a called helper by name sees both.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import miserver.services.inference_service as inference_module

ACCESSOR = "_svc"


def service_files() -> list[Path]:
    files = [Path(inference_module.__file__)]
    for klass in inference_module.InferenceService.__mro__[1:-1]:
        path = Path(inspect.getsourcefile(klass))
        if path not in files:
            files.append(path)
    # A29: the module-level helpers (memory, request state, types, chat format) live beside the mixins.
    for path in sorted(Path(inference_module.__file__).parent.joinpath("inference").glob("*.py")):
        if path.name != "__init__.py" and path not in files:
            files.append(path)
    assert len(files) >= 7, f"the service's mixins were not all found: {files}"
    return files


def service_source() -> str:
    return "\n\n".join(path.read_text() for path in service_files())


def service_class_node() -> ast.ClassDef:
    methods: dict[str, ast.AST] = {}
    for klass in reversed(inference_module.InferenceService.__mro__[:-1]):
        tree = ast.parse(Path(inspect.getsourcefile(klass)).read_text())
        node = next(n for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == klass.__name__)
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods[item.name] = item
    merged = ast.ClassDef(name="InferenceService", bases=[], keywords=[],
                          body=list(methods.values()), decorator_list=[], type_params=[])
    assert "create_chat_completion" in methods and "_llamacpp_sync" in methods
    return merged


def service_tree() -> ast.Module:
    body: list[ast.stmt] = []
    for path in service_files():
        body.extend(n for n in ast.parse(path.read_text()).body
                    if not (isinstance(n, ast.ClassDef)
                            and (n.name == "InferenceService" or n.name.endswith("Mixin"))))
    body.append(service_class_node())
    return ast.Module(body=body, type_ignores=[])


def global_name(node: ast.AST) -> str | None:
    """`name` for a bare `name` or for `_svc.name`; None otherwise."""
    if isinstance(node, ast.Name):
        return node.id
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == ACCESSOR):
        return node.attr
    return None
