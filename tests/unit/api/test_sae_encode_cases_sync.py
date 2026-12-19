"""miWorkbench 057's SAE encode cases (ENH-018 049, FR-049.7): the vendored copy is miWorkbench's, byte for byte.

miWorkbench publishes `docs/schemas/sae-encode-cases.json` (057 FTDD 4.1): the encode rule, the tolerance, and
golden cases built from tiny trained SAEs. miServer runs every case through its five encode paths
(`tests/unit/ml/test_sae_encode_cases.py`), so the two apps cannot encode one SAE two ways without a red.

**Byte identity.** Skipped loudly when miWorkbench is not checked out (the public mirror), REQUIRED under
`MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`, which the `cross-repo-contract` CI job sets with miWorkbench checked out.
**Digest pin.** `EXPECTED_SHA256` is the digest the suite's contract map records for this file (suite
`0xcc/contracts.md`, read by the person who vendors it: no test reads `0xcc/`, which the mirror strips). Re-vendor
by copying, then update the pin and the map row together; never hand-edit the copy.

This file imports nothing from `miserver` and needs pytest alone (`test_cross_repo_sync_files_need_only_pytest.py`).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tests.support.sibling_repos import REPO_ROOT, cross_repo_checks_required, workbench_repo

NAME = "sae-encode-cases.json"
VENDORED = REPO_ROOT / "docs" / "schemas" / NAME
REQUIRED = cross_repo_checks_required()
#: The cases-file version 049's runner was written against.
READ_VERSION = 1
#: sha256 of the vendored copy, as the suite contract map records it. None until 057 publishes and 049 vendors
#: (FTASKS 2.1): the pin test is red until then, on purpose.
EXPECTED_SHA256: str | None = "5f29f6747b3ef335f6e72dcbef07005cae77e4f7f060cf7fcb290e39ab4411f3"


def test_the_vendored_file_is_pinned():
    assert VENDORED.exists(), f"{NAME} is not vendored at {VENDORED} (049 FTASKS 2.1)"
    assert EXPECTED_SHA256 is not None, "set EXPECTED_SHA256 to the contract map's digest for this file"
    assert hashlib.sha256(VENDORED.read_bytes()).hexdigest() == EXPECTED_SHA256


def test_the_vendored_file_is_byte_identical_to_miworkbenchs():
    source = workbench_repo() / "docs" / "schemas" / NAME
    if not source.exists():
        message = f"{source} is not checked out — the cross-repo byte pin did NOT run"
        if REQUIRED:
            pytest.fail(message + " and MISERVER_REQUIRE_CROSS_REPO_CHECKS=1")
        pytest.skip(message)
    assert VENDORED.exists(), f"{NAME} is not vendored at {VENDORED}"
    assert VENDORED.read_bytes() == source.read_bytes(), f"re-vendor {NAME}: cp {source} {VENDORED}"


def test_the_version_is_the_one_read_here():
    assert VENDORED.exists(), f"{NAME} is not vendored at {VENDORED}"
    assert json.loads(VENDORED.read_text())["version"] == READ_VERSION
