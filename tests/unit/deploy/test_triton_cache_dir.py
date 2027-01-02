"""`TRITON_CACHE_DIR` points the backend's Triton kernel cache at the data volume (debt 2026-12-26).

Without it Triton writes to `~/.triton` in the container's ephemeral layer, so every pod restart
recompiles every kernel. Parsed from `k8s/base/backend.yaml` (what ArgoCD deploys): the variable is
set on the `backend` container, its path lies under a WRITABLE volume mount of that container, and the
init container creates it (owned by the image user) before the backend starts.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[3]


def _pod() -> dict:
    docs = [d for d in yaml.safe_load_all((ROOT / "k8s/base/backend.yaml").read_text()) if d]
    return next(d for d in docs if d["kind"] == "Deployment")["spec"]["template"]["spec"]


def _triton_dir(pod: dict) -> str:
    backend = next(c for c in pod["containers"] if c["name"] == "backend")
    values = [e.get("value") for e in backend.get("env", []) if e["name"] == "TRITON_CACHE_DIR"]
    assert values == [values[0]] and values[0], f"TRITON_CACHE_DIR must be set once on backend: {values}"
    return values[0]


def test_triton_cache_dir_is_on_a_writable_backend_mount():
    pod = _pod()
    path = PurePosixPath(_triton_dir(pod))
    backend = next(c for c in pod["containers"] if c["name"] == "backend")
    writable = [
        m for m in backend["volumeMounts"]
        if not m.get("readOnly") and path.is_relative_to(PurePosixPath(m["mountPath"]))
    ]
    assert writable, f"{path} is not under a writable volume mount of the backend container"
    volume = next(v for v in pod["volumes"] if v["name"] == writable[0]["name"])
    assert "emptyDir" not in volume, "an emptyDir is as ephemeral as the home directory"


def test_init_container_creates_the_triton_cache_dir():
    pod = _pod()
    path = _triton_dir(pod)
    commands = [" ".join(c.get("command", [])) for c in pod.get("initContainers", [])]
    assert any(f" {path} " in f" {cmd} " or f" {path}\n" in cmd for cmd in commands), commands
