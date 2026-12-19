"""ENH-016 046 task 2.2 (FR-046.4, M1): `torch.load` is called in exactly one module, `jlens_store`, and every call
passes `weights_only=True` as a literal. Read from the PARSED TREE of every module under the package (memory
`source-scrape-guards-fail-open`): a call spelled `torch.load(...)`, `load(...)` after `from torch import load`, or
an alias of either is found, and a guard that finds no file fails rather than passing empty.

An existing `torch.load` elsewhere in `miserver/` (a model or SAE loader that reads a trusted local file) is listed in
`ALLOWED` with its module and why; a new one fails until it is read and listed.
"""

from __future__ import annotations

import ast

from tests.support.package_root import package_name, package_root

#: module (dotted, relative to the package) -> why its torch.load is acceptable. Every entry must still have a call.
ALLOWED: dict[str, str] = {}
JLENS_STORE = "services.jlens_store"


def _calls() -> dict[str, list[ast.Call]]:
    root = package_root()
    files = sorted(root.rglob("*.py"))
    assert len(files) > 50, "the walk found almost no files: it would assert nothing"
    found: dict[str, list[ast.Call]] = {}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        load_names = set()
        torch_names = {"torch"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "torch":
                        torch_names.add(a.asname or "torch")
            if isinstance(node, ast.ImportFrom) and node.module == "torch":
                for a in node.names:
                    if a.name == "load":
                        load_names.add(a.asname or "load")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            hit = (isinstance(f, ast.Attribute) and f.attr == "load" and isinstance(f.value, ast.Name)
                   and f.value.id in torch_names) or (isinstance(f, ast.Name) and f.id in load_names)
            if hit:
                module = ".".join(path.relative_to(root).with_suffix("").parts)
                found.setdefault(module, []).append(node)
    return found


def _weights_only_true(call: ast.Call) -> bool:
    return any(k.arg == "weights_only" and isinstance(k.value, ast.Constant) and k.value.value is True
               for k in call.keywords)


def test_jlens_store_is_the_only_new_torch_load_and_it_is_weights_only():
    calls = _calls()
    assert JLENS_STORE in calls, f"no torch.load found in {package_name()}.{JLENS_STORE}: the guard is blind"
    others = sorted(set(calls) - {JLENS_STORE} - set(ALLOWED))
    assert others == [], f"torch.load outside jlens_store: {others}"
    for module in [JLENS_STORE, *ALLOWED]:
        for call in calls.get(module, []):
            assert _weights_only_true(call), f"{module}:{call.lineno} torch.load without weights_only=True"


def test_every_allowed_entry_still_has_a_call():
    calls = _calls()
    assert [m for m in ALLOWED if m not in calls] == []
