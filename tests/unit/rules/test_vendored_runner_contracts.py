"""The vendored runner contract and vectors are miDataworks' bytes (039 FTASKS 18.1; FR-39.26).

`docs/schemas/midataworks-runner-v1.json` (the isolated runner contract) and
`docs/schemas/runner-cases-v1.json` (the shared runner vectors) are owned by miDataworks 018 and
vendored byte-identically. Re-vendor with `cp`; never edit the copy. The contract's floors are
PROVISIONAL (`limits_floor_status`, suite decision D47): a re-vendor may RAISE one, never lower it,
and `test_runner_settings_floor.py` then refuses a deployment below it.

The byte check runs against `$MIDATAWORKS_REPO` (default: the sibling checkout), is REQUIRED under
`MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`, and skips LOUDLY otherwise.

⚠ IMPORTS NOTHING FROM `miserver` (a pytest-only runner can run it). Control: flip one byte of either
copy → red.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.support.sibling_repos import cross_repo_checks_required, sibling_repo

ROOT = Path(__file__).resolve().parents[3]
FILES = ("midataworks-runner-v1.json", "runner-cases-v1.json")
#: The shas this build vendored (contract: miDataworks main 6c71e7e, 018 S1 live, 2026-10-24; cases:
#: miDataworks train D-5, the escape-form vectors of 018 19.1, operator CS-0.3, 2026-11-29).
PINNED = {
    "midataworks-runner-v1.json":
        "7a9319b63bf3862c0b313035debda3a6f75e57d088a58217fde5aaf5088ea0bf",
    "runner-cases-v1.json":
        "10ea65a96fb6211b6694bd5edc8fcad11cc91c11399b70b54f53bd90ef316e35",
}
REQUIRED = cross_repo_checks_required()


@pytest.mark.parametrize("name", FILES)
def test_the_vendored_copy_is_the_pinned_bytes(name):
    data = (ROOT / "docs" / "schemas" / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == PINNED[name], (
        f"{name} is not the bytes this build vendored; re-vendor from miDataworks and update the "
        "pin in the same commit")


@pytest.mark.parametrize("name", FILES)
def test_the_vendored_copy_is_byte_identical_to_midataworks(name):
    source = sibling_repo("miDataworks", "MIDATAWORKS_REPO") / "docs" / "schemas" / name
    if not source.exists():
        message = f"{source} is not checked out — the miDataworks byte pin did NOT run"
        if REQUIRED:
            pytest.fail(message + " and MISERVER_REQUIRE_CROSS_REPO_CHECKS=1")
        pytest.skip(message)
    assert (ROOT / "docs" / "schemas" / name).read_bytes() == source.read_bytes(), (
        f"{name} differs from miDataworks'; re-copy it, never edit the copy")


def test_the_floor_is_marked_provisional_and_may_only_rise():
    """D47: the file itself says its floors are provisional. miServer reads them, never restates
    them; this pins that the status block is there to read."""
    contract = json.loads((ROOT / "docs" / "schemas" / FILES[0]).read_text(encoding="utf-8"))
    status = contract["limits_floor_status"]
    assert status["provisional"] is True
    assert "never lowered" in status["change_rule"]
