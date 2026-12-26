"""Mirrors of miWorkbench's J-space interchange kinds that miServer consumes (ENH-016 046 task 1.3).

The contract is vendored at ``docs/schemas/jspace-contracts-v1.json`` (byte-pinned by
``tests/unit/api/test_jspace_contracts_schema_sync.py``). A kind is mirrored here the moment production code reads it,
and registered in that test's ``MIRRORED_KINDS``; ``tests/unit/api/test_jspace_mirror_fields.py`` holds each mirror's
fields equal to the vendored ``$defs`` (memory ``circuit-contract-mirror-drift``: a re-vendor without the mirror once
dropped a field silently).

046 reads ``mistudio.jlens-artifact/v1``: the artifact block a J-Lens handoff carries (``lens.artifact``). 047 reads
``mistudio.jspace-watchlist/v1``: the document a handoff's watchlist entry carries beside its scoring block
(``miserver/api/schemas/jlens_handoff.py``). The other two kinds are not read by miServer yet.

``extra="allow"``: a newer miWorkbench may add fields; they survive a round trip rather than being stripped.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JLENS_ARTIFACT_KIND = "mistudio.jlens-artifact/v1"
WATCHLIST_KIND = "mistudio.jspace-watchlist/v1"


class RecipeProvenance(BaseModel):
    """How a lens was fitted (``$defs.RecipeProvenance``)."""

    model_config = ConfigDict(extra="allow")

    model_id: str
    corpus: str
    n_prompts: int = Field(ge=0)
    seq_len: int = Field(gt=0)
    dtype: str = "fp16"
    aggregation: str = "mean"
    attention_gradients: str = "full"
    target_layer: str = "penultimate"
    library_versions: dict[str, str] = Field(default_factory=dict)
    per_layer_applicability: list[dict[str, Any]] = Field(default_factory=list)
    # miWorkbench 057-C (FR-057.25, FR-057.26): the position convention and where target_layer came from. The
    # contract requires the five position fields; the mirror keeps them optional so a handoff exported before 057
    # still imports (`test_jspace_mirror_fields.LENIENT_BEFORE_057`).
    target_position_scope: str | None = None
    source_position_aggregation: str | None = None
    skip_first_positions: int | None = Field(default=None, ge=0)
    skip_last_position: bool | None = None
    position_aggregation: str | None = None
    target_layer_source: str | None = None


class JLensArtifactDocument(BaseModel):
    """The artifact a consumer mounts (``$defs.JLensArtifactDocument``): describes a lens directory, carries no
    weights."""

    model_config = ConfigDict(extra="allow")

    kind: Literal["mistudio.jlens-artifact/v1"] = JLENS_ARTIFACT_KIND
    slug: str
    d_model: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    n_vocab: int = Field(gt=0)
    layers: list[int]
    size_bytes: int = Field(gt=0)
    recipe: RecipeProvenance
    validation: dict[str, str] = Field(default_factory=dict)


class TemplateLensSpec(BaseModel):
    """A multi-token concept (``$defs.TemplateLensSpec``). miServer stores it as received and scores none: a watchlist
    is scored from its handoff scoring block's single-token concepts (047 FR-047.3)."""

    model_config = ConfigDict(extra="allow")

    phrase: str
    baseline_set: str | None = None
    direction_available: bool | None = None
    n_contexts: int | None = None
    whitening: str | None = None


class WatchlistDocument(BaseModel):
    """A named concept set for per-token evaluation (``$defs.WatchlistDocument``; ENH-016 047 FR-047.1).

    The document alone is NOT scorable: its ``scoring_definition`` is prose and its concepts carry no token ids. A
    handoff's watchlist entry pairs it with a scoring block (``jlens_handoff.WatchlistScoring``); an import of a bare
    document is refused ``WATCHLIST_UNSCORABLE`` naming every field the block would supply (FR-047.2)."""

    model_config = ConfigDict(extra="allow")

    kind: Literal["mistudio.jspace-watchlist/v1"] = WATCHLIST_KIND
    name: str
    recipe: RecipeProvenance
    scoring_definition: str
    concepts: list[dict[str, Any]] = Field(default_factory=list)
    templates: list[TemplateLensSpec] = Field(default_factory=list)
