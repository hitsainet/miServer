"""Every test that reads the private 0xcc/ chain runs in Docs Tests (operator 2026-12-27).

The test workflows skip a push or pull request that changes ONLY 0xcc/ (`paths-ignore`),
so the tests that read 0xcc/ would see such a change only at the next code push.
`docs-tests.yml` runs them whenever 0xcc/ changes, from `.github/docs-tests.txt`. This
guard derives the readers from the test tree itself: a reader that is not listed turns it
red, and so does a listed file that no longer reads 0xcc/ (or no longer exists).

A file reads 0xcc/ when one of its string literals names 0xcc, or when it imports a helper
module that does (followed through helpers that import helpers). That over-counts a little:
a test that only EXCLUDES 0xcc/ from a `git grep` is listed too, which costs seconds and
never hides a reader.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
#: Where Docs Tests runs pytest; the list's paths are relative to it.
CWD = REPO
#: The test tree the backend suite runs.
SCAN = CWD / "tests/unit"
#: Where helper modules live (tests import them from here).
HELPERS = CWD / "tests"
SKIP_DIRS: tuple[str, ...] = ()
LIST = REPO / ".github" / "docs-tests.txt"
WORKFLOW = REPO / ".github" / "workflows" / "docs-tests.yml"
_LITERAL = re.compile(r"""(["'])[^"'\n]*0xcc[^"'\n]*\1""")


def names_0xcc(text: str) -> bool:
    return bool(_LITERAL.search(text))


def _dotted(path: Path) -> list[str]:
    return list(path.relative_to(CWD).with_suffix("").parts)


def _imports(text: str, module: list[str]) -> bool:
    stem = re.escape(module[-1])
    for i in range(len(module) - 1):  # every dotted suffix of two or more parts, e.g. support.x
        dotted = ".".join(module[i:])
        parent = ".".join(module[i:-1])
        if re.search(rf"(^|\s)(import|from)\s+{re.escape(dotted)}\b", text, re.M):
            return True
        if re.search(rf"from\s+{re.escape(parent)}\s+import\s+\(?[^)\n]*\b{stem}\b", text):
            return True
    return bool(re.search(rf"from\s+\.{stem}\b|from\s+\.\s+import\s+[^\n]*\b{stem}\b", text))


def _files(tree: Path) -> list[Path]:
    out = []
    for path in sorted(tree.rglob("*.py")):
        rel = path.relative_to(CWD).as_posix()
        if not any(rel == d or rel.startswith(d + "/") for d in SKIP_DIRS):
            out.append(path)
    return out


def derived_readers() -> set[str]:
    files = {p: p.read_text("utf-8", errors="replace") for p in _files(SCAN) + _files(HELPERS)}
    helpers = {p for p in files if not p.name.startswith("test_")}
    reading = {p for p in helpers if names_0xcc(files[p])}
    while True:  # helpers that import a reading helper read 0xcc/ too
        more = {
            h
            for h in helpers - reading
            if any(_imports(files[h], _dotted(r)) for r in reading)
        }
        if not more:
            break
        reading |= more
    return {
        p.relative_to(CWD).as_posix()
        for p, text in files.items()
        if p.name.startswith("test_")
        and p.is_relative_to(SCAN)
        and (names_0xcc(text) or any(_imports(text, _dotted(r)) for r in reading))
    }


def listed() -> set[str]:
    lines = LIST.read_text("utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")}


def test_every_test_that_reads_0xcc_is_listed() -> None:
    missing = sorted(derived_readers() - listed())
    assert not missing, f"read 0xcc/ but Docs Tests skips them; add to {LIST.name}: {missing}"


def test_the_list_names_only_tests_that_read_0xcc() -> None:
    stale = sorted(listed() - derived_readers())
    assert not stale, f"{LIST.name} lists files that are gone or no longer read 0xcc/: {stale}"


def test_the_derivation_sees_a_reader() -> None:
    """Self-test: the rules find a reader in each form, so an empty difference means something."""
    assert names_0xcc('TASKS = REPO / "0xcc" / "tasks"')
    assert names_0xcc("RECORD = Path('0xcc/reviews/x.md')")
    assert not names_0xcc("x = 1  # no planning tree here")
    brand = ["tests", "support", "brand_surfaces"]
    assert _imports("from tests.support import brand_surfaces as bs", brand)
    assert _imports("from tests.support.secret_scan import SHAPES", ["tests", "support", "secret_scan"])
    assert not _imports("from tests.support import other", brand)
    assert "tests/unit/deploy/test_docs_tests_list.py" in derived_readers(), "this guard names 0xcc and must find itself"


def test_docs_tests_runs_the_list_whenever_0xcc_changes() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text("utf-8"))
    on = doc.get("on") or doc.get(True)
    for event in ("push", "pull_request"):
        assert on[event]["paths"] == ["0xcc/**"], (event, on[event])
    runs = [s.get("run", "") for job in doc["jobs"].values() for s in job["steps"]]
    (run,) = [r for r in runs if ".github/docs-tests.txt" in r]
    assert "pytest" in run and '"${files[@]}"' in run, run
