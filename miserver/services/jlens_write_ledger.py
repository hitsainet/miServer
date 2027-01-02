"""What the J-Lens write hooks did in THIS request (ENH-016 048, FTDD §6.6, FTID §11, IC-048-4).

The steering report and the intervention result are built from this ledger, never from what is active ("report what
ran", `steering_report.py:1-24`, FR-048.13): a profile whose hook changed no position of the request has no entry and
is not reported.

Invariants kept:
- **One process-wide ledger under a `threading.Lock`**, not a `ContextVar`: the hooks run in worker threads, the one
  admission slot (`core/config.py`, MAX_CONCURRENT_REQUESTS=1) makes a process-wide ledger exact, and serial routing
  while a profile is active (PD-048-T4, task 3.9) keeps continuous batching off it.
- **Reset for every request at admission** (`InferenceService._admit`, with the slot held, on every engine path:
  the llama.cpp paths never reach the dispatch below, and before 2026-12-22 a GGUF answer reported the last
  transformers request's run), on every model load and unload (`LoadedModelState.set` / `.clear`), and again by
  `InferenceService._dispatch_request_steering` (inside the slot), with the prompt
  length the `prompt|generated` scopes count from; `suppress()` on the explicit-unsteered branch makes every hook
  identity for the request (PD-048-7), so it reports `none`.
- It satisfies lane C's `RequestLedger` protocol (`ml/jlens_write_hooker.py`) exactly: `n_prompt`, `suppressed()`,
  `offset`, `advance`, `record`, `fail`, `failed`.
"""

from __future__ import annotations

import threading
from typing import Optional


#: Before the prefill is counted, every position is a prompt position.
_UNBOUNDED = 1 << 62


class JLensRequestLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._n_prompt: Optional[int] = None
        self._first_length: Optional[int] = None
        self._suppressed = False
        self._offsets: dict[int, int] = {}
        self._changed: dict[str, int] = {}
        self._layers: dict[str, set[int]] = {}
        self._failures: dict[str, str] = {}
        self.resets = 0

    # ── per request (dispatch) ────────────────────────────────────────────
    def reset(self, n_prompt: Optional[int] = None) -> None:
        with self._lock:
            self._n_prompt = None if n_prompt is None else int(n_prompt)
            self._first_length = None
            self._suppressed = False
            self._offsets.clear()
            self._changed.clear()
            self._layers.clear()
            self._failures.clear()
            self.resets += 1

    def next_generation(self) -> None:
        """Another `generate()` begins inside the SAME request (a completion's second prompt, `n` > 1): the offsets and
        the prompt length start again; what was changed, failures and the suppression carry on. Before any forward has
        run it changes nothing. Without it the second prompt counted as generated positions (2026-12-30)."""
        with self._lock:
            if self._first_length is None:
                return
            self._n_prompt = None
            self._first_length = None
            self._offsets.clear()

    def suppress(self) -> None:
        with self._lock:
            self._suppressed = True

    # ── the hook's side (RequestLedger protocol) ──────────────────────────
    @property
    def n_prompt(self) -> Optional[int]:
        """The prompt length the `prompt|generated` scopes count from. Set at dispatch when known; otherwise the
        request's first forward (the prefill, which carries the whole prompt) defines it: before any position is
        counted every position seen is a prompt position, after it the first call's length is the prompt."""
        with self._lock:
            if self._n_prompt is not None:
                return self._n_prompt
            if self._first_length is not None:
                return self._first_length
            return _UNBOUNDED

    @n_prompt.setter
    def n_prompt(self, value: Optional[int]) -> None:
        with self._lock:
            self._n_prompt = None if value is None else int(value)

    def suppressed(self) -> bool:
        with self._lock:
            return self._suppressed

    def offset(self, layer: int) -> int:
        with self._lock:
            return self._offsets.get(int(layer), 0)

    def advance(self, layer: int, n: int) -> None:
        with self._lock:
            if self._first_length is None:
                self._first_length = int(n)
            self._offsets[int(layer)] = self._offsets.get(int(layer), 0) + int(n)

    def record(self, profile_id: str, layer: int, positions_changed: int) -> None:
        if positions_changed <= 0:
            return
        with self._lock:
            self._changed[profile_id] = self._changed.get(profile_id, 0) + int(positions_changed)
            self._layers.setdefault(profile_id, set()).add(int(layer))

    def fail(self, profile_id: str, layer: int, error: str) -> bool:
        """Record a hook failure; True the first time this profile fails in this request (the hook logs then).
        A failed profile is dropped from the snapshot: the report never names a profile whose write did not hold."""
        with self._lock:
            first = profile_id not in self._failures
            if first:
                self._failures[profile_id] = f"{error}@layer{int(layer)}"
            self._changed.pop(profile_id, None)
            self._layers.pop(profile_id, None)
            return first

    def failed(self, profile_id: str) -> bool:
        with self._lock:
            return profile_id in self._failures

    # ── readers (report, result) ──────────────────────────────────────────
    def snapshot(self) -> dict[str, int]:
        """{profile_id: positions changed} for every profile whose hook changed at least one position and never
        failed in this request."""
        with self._lock:
            return {p: n for p, n in self._changed.items() if n > 0 and p not in self._failures}

    def layers_changed(self, profile_id: str) -> list[int]:
        with self._lock:
            return sorted(self._layers.get(profile_id, ()))

    def failures(self) -> dict[str, str]:
        with self._lock:
            return dict(self._failures)


#: The one ledger (IC-048-4).
LEDGER = JLensRequestLedger()
