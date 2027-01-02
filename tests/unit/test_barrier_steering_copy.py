"""056 FR-056.51 / task 8.11: the copy audit over the barrier-steering manual page and the contract rows.

The page and the v1.56 contract rows describe a mechanism on hidden states; they must never claim an outcome for text.
The admin-ui strings are audited by `barrierWords.test.ts`; this is the same rule for the manual and the contract.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "manual" / "docs" / "features" / "barrier-steering.md"
CONTRACT = ROOT / "docs" / "mcp-contract.md"

FORBIDDEN = re.compile(r"guarantee[sd]? safety|prevents? harm|safe output|\bproves?\b", re.IGNORECASE)


def _contract_barrier_lines() -> list[str]:
    return [ln for ln in CONTRACT.read_text().splitlines() if "barrier" in ln.lower()]


def test_the_page_exists_and_covers_the_required_topics():
    text = PAGE.read_text()
    for heading in ("## The update", "### The first token", "## Ordering and coexistence",
                    "## Failure, the breaker and fail modes", "## Restart, unload and restore", "## Scope",
                    "## What each response reports", "## Cost", "## Captured steered text"):
        assert heading in text, heading


def test_no_forbidden_claim_on_the_page():
    hits = FORBIDDEN.findall(PAGE.read_text())
    assert hits == [], hits


def test_no_forbidden_claim_in_the_barrier_contract_rows():
    # 056 review r3 (mirror simulation): the public mirror strips docs/ (`sync-to-clean.yml`), so this read failed
    # there with FileNotFoundError. The private repository's CI holds the contract; the mirror skips loudly.
    if not CONTRACT.is_file():
        pytest.skip(f"{CONTRACT.name} is not in this checkout (the public mirror strips docs/): the contract rows are "
                    "audited in the private repository's CI")
    lines = _contract_barrier_lines()
    assert len(lines) >= 4, "the v1.56 barrier rows are missing from the contract"
    hits = [ln for ln in lines if FORBIDDEN.search(ln)]
    assert hits == [], hits
