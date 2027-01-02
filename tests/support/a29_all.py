"""The intended public surface (`__all__`) of the A29 modules, derived by AST.

A module's public names are the non-underscore names it DEFINES (def, class, assignment at module
level) plus, for the two facades, the non-underscore names it re-exports from the A29 split modules.
Imports of anything else (pydantic schemas, torch, typing) are not part of its surface.
"""

from __future__ import annotations

import ast
from pathlib import Path

FACADES = ("miserver.services.inference_service", "miserver.ml.model_loader")
SPLIT_PACKAGES = ("miserver.services.inference.", "miserver.ml.loaded_model", "miserver.ml.checkpoint_inspect",
                  "miserver.ml.transformers_loader", "miserver.ml.gguf_loader", "miserver.ml.transformers_fit")
MODULES = FACADES + tuple("miserver.services.inference." + m for m in (
    "memory", "request_state", "types", "chat_format", "batching", "sensing", "probes", "steering",
    "llamacpp", "cbm", "scoring", "embeddings")) + tuple("miserver.ml." + m for m in (
    "loaded_model", "checkpoint_inspect", "transformers_loader", "gguf_loader", "transformers_fit"))


def public_names(module: str, path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif (module in FACADES and isinstance(node, ast.ImportFrom) and node.module
              and node.module.startswith(SPLIT_PACKAGES)):
            names |= {a.asname or a.name for a in node.names}
    return sorted(n for n in names if not n.startswith("_"))
