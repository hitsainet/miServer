"""Fixtures for ENH-016 047 (watchlists): the complete entry, the reference document and the scoring cases.

- ``complete_entry()``: a fresh copy of ``tests/fixtures/jlens/watchlist_complete.json``, a handoff watchlist entry
  with three concepts and two controls on layers 0 and 1. Its fields are built INDEPENDENTLY (FTID §8.1): the list
  order is not the ``concept_index`` order, piece ids are not indices, one concept is multi-piece, the controls are not
  adjacent ids, the layers are listed unsorted, and the local and shipped lens digests differ (R1). Its test vectors'
  numbers are placeholders until P3 (task 4.4) regenerates them from the tiny decoder through the kernel.
- ``reference_document()``: a byte copy of miWorkbench's
  ``docs/watchlists/evaluation-awareness.llama-3.1-8b-instruct.L26-29.jspace-watchlist.json`` (miWorkbench
  ``origin/main`` ``27dad5f1a``, last changed in ``5853654b9``), pinned by ``REFERENCE_SHA256``.
- ``scoring_cases()``: the vendored ``docs/schemas/jlens-handoff-cases.json`` (miWorkbench 051; the staged copy and its
  generator were removed once it was vendored).
"""

from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from tests.support.sibling_repos import REPO_ROOT

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "jlens"
REFERENCE_PATH = FIXTURES / "reference_watchlist.json"
REFERENCE_SHA256 = "0e960c820db4c673959118e962a8020a84e2fa8501b262a13d98af3073e63be1"
VENDORED_CASES = REPO_ROOT / "docs" / "schemas" / "jlens-handoff-cases.json"


@lru_cache(maxsize=1)
def _complete() -> dict:
    return json.loads((FIXTURES / "watchlist_complete.json").read_text(encoding="utf-8"))


def complete_entry() -> dict:
    return copy.deepcopy(_complete())


def reference_bytes() -> bytes:
    data = REFERENCE_PATH.read_bytes()
    assert hashlib.sha256(data).hexdigest() == REFERENCE_SHA256, "the reference watchlist fixture changed"
    return data


def reference_document() -> dict:
    return json.loads(reference_bytes())


def cases_path() -> Path:
    return VENDORED_CASES


def scoring_cases_file() -> dict:
    return json.loads(cases_path().read_text(encoding="utf-8"))


# --- live-path fixtures (P2+): an armed watchlist over a tiny real model -----------------------------------------------

#: Concept and control ids of the live fixture. Built independently of their positions (concept ids are not 0..2, the
#: controls are not adjacent to them), so a swapped field changes the numbers.
LIVE_CONCEPT_IDS: tuple[int, ...] = (17, 8, 29)
LIVE_CONTROL_IDS: tuple[int, ...] = (11, 33)


def live_lens(d_model: int, layers, *, seed: int = 7) -> dict:
    """``{layer: J_L}``: identity plus noise, float32, different per layer."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    return {int(x): torch.eye(d_model) + 0.1 * torch.randn(d_model, d_model, generator=gen) for x in layers}


def armed_watchlist(model, *, watchlist_id: str = "jw_0123456789ab", layers=(0, 1), windows=("all", "prompt", "response"),
                    thresholds=(0.0, 0.5, -0.5), aggregation: str = "mean", seed: int = 7, cost_lines=(),
                    extra=None, calibration_scope: str = "all"):
    """An ``ArmedWatchlist`` over a real HF causal LM's own unembedding (``model.lm_head.weight``)."""
    from miserver.services import jlens_watch_kernel as kernel
    from miserver.services.jlens_watch_runtime import ArmedWatchlist

    W_U = model.lm_head.weight.detach()
    d_model = int(W_U.shape[1])
    rows = kernel.unembedding_rows(W_U, [[t] for t in LIVE_CONCEPT_IDS], [[t] for t in LIVE_CONTROL_IDS])
    return ArmedWatchlist(
        watchlist_id=watchlist_id, name=f"watch-{watchlist_id}", lens_id="jl_fixture", lens_sha256="ab" * 32,
        layers=tuple(int(x) for x in layers), lens_by_layer=live_lens(d_model, layers, seed=seed), W_rows=rows,
        n_concepts=len(LIVE_CONCEPT_IDS), uses_controls=True, final_norm=None, window_aggregation=aggregation,
        windows=tuple(windows), thresholds=tuple(float(t) for t in thresholds),
        concept_indexes=tuple(range(len(LIVE_CONCEPT_IDS))), calibration_scope=calibration_scope,
        cost_lines=tuple(cost_lines), extra=dict(extra or {}),
    )


#: What arming resolves for a GO lens with a matching identity (the P3 `extra` block), for result tests.
GO_EXTRA = {"lens_gate": "go", "ungated_override": False, "override_approval_id": None, "identity_check": "match",
            "judge_warnings": []}


def mount_fixture_lens(lens_id: str = "jl_fixture", sha256: str = "ab" * 32, *, stale_reason=None):
    """Put a ``MountedLens`` for ``lens_id`` in 046's mount table, its fact read NOW (so it is not stale unless
    ``stale_reason`` is given). Returns it; ``unmount_fixture_lens`` takes it out."""
    from miserver.services import jlens_mount, jlens_stale

    lens = jlens_mount.MountedLens(lens_id=lens_id, sha256=sha256, slug="fixture", size=0, mtime_ns=0, fitted=[],
                                   host={}, fact=jlens_stale.fact_now(), stale=stale_reason is not None,
                                   stale_reason=stale_reason)
    with jlens_mount._LOCK:
        jlens_mount._MOUNTED[lens_id] = lens
    return lens


def unmount_fixture_lens(lens_id: str = "jl_fixture") -> None:
    from miserver.services import jlens_mount

    with jlens_mount._LOCK:
        jlens_mount._MOUNTED.pop(lens_id, None)


async def insert_watchlist_row(session, watchlist_id: str = "jw_0123456789ab", *, name: str = "watch-fixture",
                               lens_sha256: str = "ab" * 32) -> None:
    """A minimal ``jlens_watchlists`` row, so a watch event's foreign key holds (result and surface tests)."""
    import hashlib

    from miserver.db.models.jlens_watchlist import JLensWatchlist

    session.add(JLensWatchlist(
        id=watchlist_id, name=name, entry={}, entry_sha256=hashlib.sha256(watchlist_id.encode()).hexdigest(),
        definition_id="jlens.concept_minus_mean_control_logit", definition_version=1, window_aggregation="mean",
        lens_slug="fixture", lens_sha256=lens_sha256, lens_local_sha256="cd" * 32, layers=[0, 1], n_concepts=3,
        n_controls=2, calibration_scope="all", judge_warnings=[],
    ))
    await session.commit()
