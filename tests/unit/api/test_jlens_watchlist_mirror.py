"""ENH-016 047 task 1.2 (FR-047.1): the watchlist ENTRY mirror in `miserver/api/schemas/jlens_handoff.py`.

miWorkbench has not published `docs/schemas/miworkbench-jlens-handoff-v1.json` (047 FTASKS 0.3). Until it does, each
scoring-block model is held to the field list 051 FTDD §4.2 stages (R8-final spellings), written out below; the
vendoring step replaces `STAGED` with the vendored `$defs` (memory `circuit-contract-mirror-drift`) and this note.
"""

from __future__ import annotations

import pytest

from miserver.api.schemas import jlens_handoff as h
from tests.support.jlens_watch_fixtures import complete_entry

#: 051 FTDD §4.2 (staged 2026-12-09, R8-final): model -> (every field, the required ones).
STAGED = {
    h.WatchlistEntry: ({"document", "scoring"}, {"document", "scoring"}),
    h.WatchlistScoring: (
        {"definition_id", "window_aggregation", "lens", "layers", "control_set", "concepts", "calibration",
         "test_vectors"},
        {"definition_id", "lens", "layers", "concepts", "calibration", "test_vectors"},
    ),
    h.WatchlistLensRef: ({"slug", "lens_sha256", "shipped_lens_sha256"}, {"slug", "lens_sha256", "shipped_lens_sha256"}),
    h.WatchlistControlSet: ({"tokens", "token_ids", "source"}, {"token_ids"}),
    h.WatchlistScoringConcept: ({"concept_index", "token", "token_ids", "threshold"},
                                {"concept_index", "token_ids", "threshold"}),
    h.WatchlistCalibration: ({"scope", "window_aggregation", "independence_warnings"}, {"scope"}),
    h.WatchlistTestVectors: (
        {"tolerance", "tolerance_rule", "tolerance_measured_difference", "served_dtype", "vectors"}, {"tolerance"},
    ),
    h.WatchlistTestVector: ({"prompt_index", "prompt_token_ids", "window", "expected"},
                            {"prompt_index", "prompt_token_ids"}),
    h.WatchlistTestVectorExpected: ({"concept_index", "per_position", "aggregated"}, {"concept_index", "aggregated"}),
}


@pytest.mark.parametrize("model", list(STAGED), ids=lambda m: m.__name__)
def test_each_scoring_model_has_exactly_the_staged_fields(model):
    fields, required = STAGED[model]
    assert set(model.model_fields) == fields
    assert {n for n, f in model.model_fields.items() if f.is_required()} == required


def test_the_complete_fixture_round_trips_and_keeps_unknown_fields():
    body = complete_entry()
    body["scoring"]["calibration"]["a_later_field"] = {"kept": True}
    entry = h.WatchlistEntry.model_validate(body)
    assert entry.scoring.calibration.model_dump()["a_later_field"] == {"kept": True}
    assert entry.scoring.lens.lens_sha256 != entry.scoring.lens.shipped_lens_sha256
    assert [c.concept_index for c in entry.scoring.concepts] == [1, 0, 2]
