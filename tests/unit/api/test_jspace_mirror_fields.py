"""ENH-016 046 task 1.2: every hand-written J-space mirror in `miserver/api/schemas/jspace.py` has exactly the
vendored `$defs` fields, with the same required set (memory `circuit-contract-mirror-drift`: a re-vendor once dropped
a field because the mirror was not updated). Reads the vendored copy, which ships to the mirror (`docs/schemas/`).

NC M35 (recorded in 0xcc/reviews/046_controls_2026-12-09.md): drop the kind from `MIRRORED_KINDS` ->
`TestNoConsumerWithoutAMirror` red. NC: drop a field from a mirror -> red here. 047 NC M1 (recorded in
0xcc/reviews/047_controls_2026-12-10.md): drop `mistudio.jspace-watchlist/v1` from `MIRRORED_KINDS` -> red.
"""

from __future__ import annotations

import json

import pytest

from miserver.api.schemas import jspace
from tests.support.sibling_repos import REPO_ROOT

VENDORED = REPO_ROOT / "docs" / "schemas" / "jspace-contracts-v1.json"

#: `$defs` name -> mirror class. Every kind registered in the sync test's MIRRORED_KINDS has a row, plus the
#: sub-models they embed.
MIRRORS = {
    "JLensArtifactDocument": jspace.JLensArtifactDocument,
    "RecipeProvenance": jspace.RecipeProvenance,
    # 047 (task 1.1): the watchlist document and the multi-token concept spec it embeds.
    "WatchlistDocument": jspace.WatchlistDocument,
    "TemplateLensSpec": jspace.TemplateLensSpec,
}


#: Fields the contract requires that the mirror accepts absent: miWorkbench 057-C made the position convention
#: required (FR-057.25), and handoffs exported before it carry none of them. Exactly these, on RecipeProvenance only.
LENIENT_BEFORE_057 = {"RecipeProvenance": {"target_position_scope", "source_position_aggregation",
                                           "skip_first_positions", "skip_last_position", "position_aggregation"}}


@pytest.fixture(scope="module")
def defs() -> dict:
    return json.loads(VENDORED.read_text(encoding="utf-8"))["$defs"]


@pytest.mark.parametrize("defname", sorted(MIRRORS))
def test_the_mirror_has_exactly_the_contract_fields(defs, defname):
    model = MIRRORS[defname]
    assert set(model.model_fields) == set(defs[defname]["properties"]), defname
    required = {name for name, f in model.model_fields.items() if f.is_required()}
    lenient = LENIENT_BEFORE_057.get(defname, set())
    assert not (required & lenient), defname
    assert required | lenient == set(defs[defname].get("required", [])), defname


def test_every_mirrored_kind_has_a_row():
    from tests.unit.api.test_jspace_contracts_schema_sync import KINDS, MIRRORED_KINDS

    by_kind = {v: k for k, v in KINDS.items()}
    assert {by_kind[k] for k in MIRRORED_KINDS} <= set(MIRRORS)


def test_the_kind_const_is_the_contracts():
    assert jspace.JLENS_ARTIFACT_KIND == "mistudio.jlens-artifact/v1"
    doc = jspace.JLensArtifactDocument.model_validate({
        "slug": "s", "d_model": 8, "n_layers": 2, "n_vocab": 32, "layers": [0, 1], "size_bytes": 10,
        "recipe": {"model_id": "m", "corpus": "c", "n_prompts": 1, "seq_len": 4},
    })
    assert doc.kind == "mistudio.jlens-artifact/v1"
    with pytest.raises(ValueError):
        jspace.JLensArtifactDocument.model_validate({**doc.model_dump(), "kind": "mistudio.jlens-artifact/v2"})


def test_the_watchlist_kind_const_is_the_contracts():
    """047 FR-047.1: the reference document validates through the mirror and the kind const is pinned."""
    from tests.support.jlens_watch_fixtures import reference_document

    assert jspace.WATCHLIST_KIND == "mistudio.jspace-watchlist/v1"
    doc = jspace.WatchlistDocument.model_validate(reference_document())
    assert doc.kind == "mistudio.jspace-watchlist/v1" and len(doc.concepts) == 4
    with pytest.raises(ValueError):
        jspace.WatchlistDocument.model_validate({**reference_document(), "kind": "mistudio.jspace-watchlist/v2"})
