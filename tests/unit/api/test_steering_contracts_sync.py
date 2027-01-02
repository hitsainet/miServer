"""miWorkbench 057's steering documents and cases (ENH-018 049 FTASKS 5.1, 6.1): vendored byte for byte.

miWorkbench publishes `cluster-definition-v2.json`, `circuit-definition-v2.json`, `steering-definition-v1.json` (the
JSON Schemas miServer validates new-version documents against, `miserver/core/document_versions.py`) and
`steering-document-cases.json` (the sign, range, scope, unit, old-reader and sensing cases both apps run).

**Byte identity.** Skipped loudly when miWorkbench is not checked out (the public mirror), REQUIRED under
`MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`. **Digest pin.** Each `EXPECTED_SHA256` is the digest the suite's contract
map records (suite `0xcc/contracts.md`; no test reads `0xcc/`). Re-vendor by copying, then update the pin and the
map row together; never hand-edit a copy.

This file imports nothing from `miserver` and needs pytest alone (`test_cross_repo_sync_files_need_only_pytest.py`).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tests.support.sibling_repos import REPO_ROOT, cross_repo_checks_required, workbench_repo

REQUIRED = cross_repo_checks_required()

#: name -> sha256 of the vendored copy, as the suite contract map records it (miWorkbench main 4bdf39a21).
EXPECTED_SHA256 = {
    "steering-document-cases.json": "107f41a61b1ee302e65daed743a19873952e700465a21236779e1778121d5857",
    "cluster-definition-v2.json": "5481c50a3f8ef6d7e9d5b645bec9fe1a1c2c79daa2f94d2cab9137668a2b3a5e",
    "circuit-definition-v2.json": "49728aade5aa72f9d66fb7dcdb23f4b8d2be1d9e58dfb2b2ce026f35f35c943e",
    "steering-definition-v1.json": "d346a00379dc6cb7bb16b2700c9a761f477f4262b6831b35f2b8a70cd2c5c46a",
}
#: The case-file version the runner (`tests/unit/core/test_steering_document_cases.py`) was written against.
CASES_READ_VERSION = 1


@pytest.mark.parametrize("name", sorted(EXPECTED_SHA256))
def test_the_vendored_file_is_pinned(name):
    path = REPO_ROOT / "docs" / "schemas" / name
    assert path.exists(), f"{name} is not vendored at {path} (049 FTASKS 5.1, 6.1)"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_SHA256[name]


@pytest.mark.parametrize("name", sorted(EXPECTED_SHA256))
def test_the_vendored_file_is_byte_identical_to_miworkbenchs(name):
    source = workbench_repo() / "docs" / "schemas" / name
    if not source.exists():
        message = f"{source} is not checked out — the cross-repo byte pin did NOT run"
        if REQUIRED:
            pytest.fail(message + " and MISERVER_REQUIRE_CROSS_REPO_CHECKS=1")
        pytest.skip(message)
    vendored = REPO_ROOT / "docs" / "schemas" / name
    assert vendored.read_bytes() == source.read_bytes(), f"re-vendor {name}: cp {source} {vendored}"


def test_the_cases_version_is_the_one_read_here():
    cases = json.loads((REPO_ROOT / "docs" / "schemas" / "steering-document-cases.json").read_text())
    assert cases["version"] == CASES_READ_VERSION
