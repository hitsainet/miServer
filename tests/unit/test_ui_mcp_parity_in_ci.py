"""The UI/MCP parity guard is WIRED into CI (ENH-014 PW0 FR-7, FR-21; train PW1-S-b).

A guard nothing runs is a skip with extra steps. Each half runs where its inputs are:
* the frontend job's drift step regenerates the admin UI call index and requires the committed bytes (FR-7), before
  the vitest run that holds the index's own tests;
* the unit shards run `tests/unit/test_ui_mcp_parity.py` (`test_ci_shards.py` holds every unit file in one shard);
* `cross-repo-contract` (miWorkbench checked out, the switch on) runs the MCP half, `test_ui_mcp_parity_relays.py`,
  and installs what miWorkbench's deployed-server reader needs (PW0 OQ-2, measured here: cryptography and pyyaml
  beyond the job's earlier set);
* `adapter-manifest-sync` (miForge checked out, the switch on) runs the hot-update INTERNAL callers,
  `test_ui_mcp_parity_miforge.py` (`test_cross_repo_sync_files_need_only_pytest.py` runs it on pytest alone).

Removing any of these lines turns this file red.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.support import env_flags
from tests.support.parity import guard as g
from tests.unit.test_answers_contract_consumers_need_only_job_deps import _RUNNER, CROSS_REPO_SWITCHES, job_packages

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
SWITCH = env_flags.new_name("REQUIRE_CROSS_REPO_CHECKS")
RELAYS = "tests/unit/test_ui_mcp_parity_relays.py"
MIFORGE = "tests/unit/test_ui_mcp_parity_miforge.py"


def _job(workflow: str, name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"][name]


def _files(job: dict) -> list[str]:
    run = next(s["run"] for s in job["steps"] if "--noconftest" in s.get("run", ""))
    code = "\n".join(line for line in run.splitlines() if not line.lstrip().startswith("#"))
    return re.findall(r"tests/unit/[\w/]+\.py", code)


def test_the_frontend_job_checks_the_index_before_its_tests():
    steps = _job("frontend-ci.yml", "ci")["steps"]
    runs = [(s.get("working-directory"), s.get("run", "")) for s in steps]
    check = next(i for i, (wd, run) in enumerate(runs) if run.strip() == "node scripts/parity/ui-call-index.mjs --check")
    assert runs[check][0] == "admin-ui"
    tests = next(i for i, (_wd, run) in enumerate(runs) if "vitest run" in run)
    assert check < tests


def test_the_contract_job_runs_the_mcp_half_with_the_switch_on():
    job = _job("backend-tests.yml", "cross-repo-contract")
    assert job["env"][SWITCH] == "1" and job["env"]["MIWORKBENCH_REPO"].endswith("/miWorkbench")
    assert RELAYS in _files(job)
    assert {"cryptography", "pyyaml"} <= set(job_packages())


def test_the_miforge_job_runs_the_hot_update_callers_with_the_switch_on():
    job = _job("backend-tests.yml", "adapter-manifest-sync")
    assert job["env"][SWITCH] == "1"
    assert MIFORGE in _files(job)


def _run(packages: list[str], *args: str) -> subprocess.CompletedProcess:
    """`test_answers_contract_consumers_need_only_job_deps`'s blocked-import runner, with miWorkbench's `src` allowed
    (the reader imports the sibling's own package) and a blocked import raised as ModuleNotFoundError, as a package that
    is not installed raises it (a module that tries an optional import catches exactly that)."""
    runner = (_RUNNER.replace('raise ImportError(f"BLOCKED', 'raise ModuleNotFoundError(f"BLOCKED')
              .replace('{"miserver", "tests", "_pytest", "py"}', '{"miserver", "tests", "_pytest", "py", "src"}'))
    assert runner != _RUNNER and "ModuleNotFoundError" in runner and '"src"' in runner, "the runner's shape moved"
    env = {k: v for k, v in os.environ.items() if k not in CROSS_REPO_SWITCHES}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env[SWITCH] = "1"  # the job sets it: here it makes a missing package a failure, not a skip
    return subprocess.run([sys.executable, "-c", runner, ",".join(packages), *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def workbench():
    path = g.sibling("miWorkbench")
    if not (path / "backend" / "tests" / "support" / "live_registry.py").is_file():
        if g.require_cross_repo():
            pytest.fail(f"MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 and miWorkbench is not at {path}")
        pytest.skip(f"UNVERIFIED: miWorkbench is not at {path} (the job's package list is measured with it)")
    return path


def test_the_mcp_half_runs_on_the_contract_jobs_packages_alone(workbench):
    proc = _run(job_packages(), RELAYS)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]


def test_without_pyyaml_the_mcp_half_cannot_run(workbench):
    """The measurement bites: the same run without pyyaml fails (the reader parses the manifest with it)."""
    proc = _run([p for p in job_packages() if p != "pyyaml"], RELAYS, "-x")
    assert proc.returncode != 0 and "BLOCKED: yaml" in proc.stdout + proc.stderr, proc.stdout[-2000:]
