"""The REAL rule-runner worker stops on SIGTERM (039 19.7 finding, gpu_window3_2026-10-25).

In the sidecar the worker is PID 1, and the kernel delivers to PID 1 only the signals it HANDLES:
with the default disposition, kubelet's SIGTERM was dropped and every rollout waited the full grace
period for the force-kill (`kill -INT 1` was the only signal that stopped it). A PID namespace
cannot be made here (unprivileged user namespaces are restricted on the hosts and runners), so the
PID-1 fact is asserted directly: the live process CATCHES SIGTERM (`SigCgt` in /proc), and on
SIGTERM it exits 0 within a few seconds — not killed by the signal (`-15`), which is how a
non-PID-1 process with no handler would "pass".

Negative control (controls record § SIGTERM): remove `install_sigterm_handler()` from `serve` → red.

**How it waits (train S-4, 2026-11-29).** It waited 10 s (`proc.wait`, pipes undrained) and then required the exit
within 5 s: a wall-clock threshold, which flaked at load average 4 to 6 ("timed out waiting 10 s for the worker to exit")
though the worker exits in about 0.07 s idle and 0.4 s at load 20+ on 16 cores. The property is not speed: it is that
the worker EXITS on SIGTERM, cleanly, before the kubelet's force-kill. So the test now waits on the process's own exit
(`communicate`, which also drains both pipes, so a chatty shutdown cannot block on a full pipe) up to the pod's
termination grace period, and a worker still alive then is a failure that names it, killed, not a hang. Controls
(record `0xcc/reviews/train_s4_2026-11-29.md`, debt 1): the handler removed (killed by -15) and a handler that does
not stop the worker (never exits within the grace period) each go red.
"""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

import yaml

from tests.support import rule_runner as rr

REPO = Path(__file__).resolve().parents[3]


def _grace_period_s() -> float:
    """The backend pod's `terminationGracePeriodSeconds` (the rule runner is its sidecar), Kubernetes' 30 when unset.

    After it the kubelet force-kills: an exit later than this is the defect this file exists for."""
    for doc in yaml.safe_load_all((REPO / "k8s/base/backend.yaml").read_text()):
        if doc and doc.get("kind") == "Deployment":
            return float(doc["spec"]["template"]["spec"].get("terminationGracePeriodSeconds", 30))
    raise AssertionError("no Deployment in k8s/base/backend.yaml")


GRACE_S = _grace_period_s()


def _caught_signals(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("SigCgt:"):
            return int(line.split()[1], 16)
    raise AssertionError("no SigCgt line")


def test_sigterm_stops_the_real_worker_cleanly_and_quickly():
    bundle = rr.bundle_dir()
    with rr.RunnerProcess(bundle) as runner:
        proc = runner.proc
        assert proc is not None
        # What PID 1 needs: a handler, so the kernel does not drop the signal.
        assert _caught_signals(proc.pid) & (1 << (signal.SIGTERM - 1)), "SIGTERM is not handled"
        sent = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        try:
            # The process's own exit, its pipes drained while waiting; the deadline is the force-kill's.
            _out, err = proc.communicate(timeout=GRACE_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            _out, err = proc.communicate()
            raise AssertionError(
                f"the worker was still running {GRACE_S:.0f} s after SIGTERM (the grace period): the kubelet would "
                f"force-kill it. stderr: {err.decode(errors='replace')[-1500:]}") from None
        took = time.monotonic() - sent
        code = proc.returncode
        runner.proc = None  # exited and reaped; `__exit__` has nothing left to stop
    assert code == 0, f"exit {code}: killed by the signal instead of handling it"
    assert took < GRACE_S, took
    log = err.decode(errors="replace")
    # The seccomp filter was still installed first (D55), and the stop was the handled one.
    assert "rule_runner_seccomp_installed" in log, log[-2000:]
    assert "rule_runner_stopped signal=SIGTERM" in log, log[-2000:]
