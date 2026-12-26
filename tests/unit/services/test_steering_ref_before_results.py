"""G-E (2026-12-19 Cisco->Juniper demo): a result's `steering_ref` agrees with `X-miLLM-Steering`.

Every result (probe, behaviour, J-Lens watch) is built inside `_probe_finish` and stamps `steering_ref` from the
request's PUBLISHED steering report. Every generation site described steering only AFTER `_probe_finish`, so an
unsteered request's watch result said `kind: "unknown"` while the header said `none`. Each site now publishes the
report first (`_report_steering_for_results`).

Driven over EVERY discovered generation site (the Feature 28 scenario table), with a probe context forced on so the
results are built: at the moment `_probe_finish` runs, the report must already be published and `steering_ref` must
match the header the request ends with.

MUTATION CONTROL (2026-12-19): the helper's body replaced by `return` -> every `nothing-attached` and
`live-steering` case red (20 failed); the `_cbm_stream_chat_completion` call removed -> its 2 cases red.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from miserver.services.inference_service import get_steering_report, reset_steering_memo
from tests.support.generation_entry_points import SCENARIOS
from tests.unit.f28_fixtures import clean_state, db  # noqa: F401 - fixtures
from tests.unit.services.test_steering_report_every_path import _build, _drive


def _force_a_probe_context(svc, monkeypatch, seen: list):
    ctx = MagicMock(name="probe_context")

    async def _noop_async(*a, **k):
        return None

    async def _no_chunks(*a, **k):
        if False:
            yield ""

    def _finish(context, served_ids=None):
        from miserver.services.probe_result import _steering_ref

        seen.append((get_steering_report(), _steering_ref().kind))
        return []

    monkeypatch.setattr(svc, "_probe_begin", lambda *a, **k: ctx)
    monkeypatch.setattr(svc, "_probe_begin_detached", lambda *a, **k: ctx)
    for name in ("_probe_note_prompt_length", "_probe_note_template_prefix", "_probe_note_special_positions",
                 "_probe_note_last_user_span", "_probe_mark_speculative", "_probe_mark_not_scored"):
        monkeypatch.setattr(svc, name, lambda *a, **k: None)
    monkeypatch.setattr(svc, "_rules_finish", _noop_async)
    monkeypatch.setattr(svc, "_record_probe_shielded", _noop_async)
    monkeypatch.setattr(svc, "_probe_stream_chunk", _no_chunks)
    monkeypatch.setattr(svc, "_probe_finish", _finish)


@pytest.mark.parametrize("steered", [False, True], ids=["nothing-attached", "live-steering"])
@pytest.mark.parametrize("site", sorted(SCENARIOS))
async def test_results_are_stamped_from_the_report_the_header_carries(site, steered, clean_state, db,  # noqa: F811
                                                                      monkeypatch):
    scenario = SCENARIOS[site]
    reset_steering_memo()
    svc, _log, handles = _build(scenario, monkeypatch, steered)
    seen: list = []
    _force_a_probe_context(svc, monkeypatch, seen)
    try:
        await _drive(svc, scenario)
    finally:
        for h in handles:
            h.remove()
    assert len(seen) == 1, f"{site}: the results were built {len(seen)} times"
    at_build, kind = seen[0]
    assert at_build is not None, f"{site}: no steering report was published when the results were built"
    final = get_steering_report()
    assert at_build.header == final.header, site
    if not steered:
        assert kind == "none", f"{site}: an unsteered request's result said {kind!r}; the header said none"
    elif scenario["engine"] == "llamacpp":
        assert kind == "unknown"
    else:
        assert kind == "inline", site  # live values with no profile (`manual`) are reported as `inline`
