"""ENH-016 X1: the identity miServer serves for a loaded miForge artifact is the one miForge serves for it.

miForge 024 (FR-024.4, FR-024.13) publishes a tiny fixture checkpoint and adapter with their identities in canonical
JSON (`docs/schemas/examples/weights-identity/expected-identity.json`) and says siblings read those bytes by
relative path (PD-024-4). Here miServer LOADS the fixture checkpoint through its real load path (`WeightsCheckpointService`
over the real barrier, weight service and `LoadedModelState`, in place over a resident of the fixture's shape), then
`served_identity()` must equal the golden, byte for byte in canonical form, except `quantization`: the golden is the
artifact AT REST (`null`, `unrecorded.quantization = "unquantized"`), and miServer serves the quantization it LOADED at
(miWorkbench's quantization rule of 2026-12-09, `ee4725448`); the two compare as one class, so the comparison reads
`match`. The adapter's identity is built from its real manifest through miServer's own reader
(`adapter_manifest.vendored_validator` + `extract_fields`).

The defect this pins (found by miForge's builder against 620a9907): `weights_sha256` was the manifest FILE's digest
and `base.manifest_sha256` was the parent checkpoint's NAME. Negative control: `ResidentIdentity.weights_sha256`
set from `verified.manifest_sha256` in `_checkpoint_identity` turns `test_a_loaded_miforge_checkpoint_serves_the_golden`
red (recorded in `0xcc/reviews/046_controls_2026-12-09.md`).

Cross-repo: the fixture is miForge's; the test skips loudly when the sibling is absent and fails under
`MISERVER_`/`MISTUDIO_REQUIRE_CROSS_REPO_CHECKS=1` (p9: keep, the suite-wide switch's current name). `MIFORGE_REPO`
overrides the sibling path.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miserver.api.schemas.weights_checkpoints import LoadRequest
from miserver.services import jlens_identity, resident_identity
from miserver.services.adapter_manifest import extract_fields, validate_manifest, vendored_validator
from miserver.services.weights_checkpoint_service import WeightsCheckpointService
from tests.support.sibling_repos import require_or_skip, sibling_repo
from tests.unit.checkpoint_service_fixtures import (  # noqa: F401 - harness is a fixture
    ATTACHMENT_ID,
    TRAINER,
    attach_holder,
    harness,
    install_resident,
    manifest_fields,
    resident_llama,
)
from tests.unit.weights_fixtures import tiny_llama

FIXTURE_REL = Path("docs/schemas/examples/weights-identity")


def _fixture_dir() -> Path:
    root = sibling_repo("miForge", "MIFORGE_REPO") / FIXTURE_REL
    if not (root / "expected-identity.json").is_file():
        require_or_skip(f"miForge's weights-identity fixture is not at {root} (set MIFORGE_REPO)")
    return root


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _at_rest(served: dict, loaded_at: str) -> dict:
    """`served` with the load's quantization put back to miForge's at-rest form; everything else untouched."""
    assert served["quantization"] == loaded_at and "quantization" not in served["unrecorded"]
    return {**served, "quantization": None, "unrecorded": {**served["unrecorded"], "quantization": "unquantized"}}


@pytest.fixture(autouse=True)
def _clear_basis():
    yield
    resident_identity._identity_basis.clear()


@pytest.fixture
def golden():
    return json.loads((_fixture_dir() / "expected-identity.json").read_text("utf-8"))


async def test_a_loaded_miforge_checkpoint_serves_the_golden(harness, golden):
    h = harness
    fixture = _fixture_dir() / "checkpoint"
    manifest = json.loads((fixture / "manifest.json").read_text("utf-8"))
    config = json.loads((fixture / "config.json").read_text("utf-8"))
    # A resident of the fixture's shape, named as the manifest's base, at the dtype its config states.
    model = tiny_llama(tied=config["tie_word_embeddings"], dtype=getattr(torch, config["dtype"]),
                       vocab_size=config["vocab_size"])
    loaded = install_resident(model, name=manifest["base_model"])
    loaded.dtype = config["dtype"]
    target = h.root / manifest["run_id"] / f"step-{manifest['step']:06d}"
    shutil.copytree(fixture, target)

    resident_identity.record_identity_basis(loaded.model_id, {"repo_id": manifest["base_model"], "revision": None,
                                                              "revision_source": "fixture", "quantization": "FP16"})
    result = await WeightsCheckpointService(h.models).load(TRAINER, LoadRequest(name=manifest["name"]))
    assert result.mode == "in_place"

    served = resident_identity.served_identity()
    assert _canonical(_at_rest(served, "FP16")) == _canonical(golden["checkpoint"])
    assert jlens_identity.compare(golden["checkpoint"], served).result == "match"
    # The three digests are distinct, so the assertion above cannot pass by a coincidence of fixtures.
    rid = resident_identity.identity_of(loaded)
    assert rid.manifest_sha256 != manifest["weights_sha256"]
    assert served["weights_sha256"] == manifest["weights_sha256"]


def test_a_miforge_adapter_serves_the_golden(golden, monkeypatch):
    raw = json.loads((_fixture_dir() / "adapter" / "adapter_manifest.json").read_text("utf-8"))
    validate_manifest(raw, vendored_validator())
    fields = extract_fields(raw)
    applied = SimpleNamespace(name=fields.name, weights_sha256=fields.weights_sha256, base_name=fields.base_name,
                              base_manifest_sha256=fields.base_manifest_sha256)
    monkeypatch.setattr(resident_identity, "_applied_adapter", lambda: applied)
    monkeypatch.setattr(resident_identity, "served_weights",
                        lambda loaded=None: resident_identity.ServedWeights("x", "model", 0, False))
    loaded = SimpleNamespace(model_id=99, model_name=fields.base_name, dtype="bfloat16", weights_identity=None)
    resident_identity.record_identity_basis(99, {"repo_id": fields.base_name, "revision": None,
                                                 "revision_source": "fixture", "quantization": "BF16"})
    try:
        served = resident_identity.served_identity(loaded)
    finally:
        resident_identity._identity_basis.pop(99, None)
    assert _canonical(_at_rest(served, "BF16")) == _canonical(golden["adapter"])
    # miForge's adapter records no dtype (a lens tier), so a comparison against it reads not_checked (rule 1); the
    # quantization at rest and the BF16 load are one class all the same.
    assert jlens_identity.quantization_class(golden["adapter"]) == jlens_identity.quantization_class(served) \
        == "unquantized"


async def test_a_save_serves_the_weights_hash_it_wrote(harness):
    """The save path sets the same identity field: after a save the served `weights_sha256` is the safetensors
    digest the save wrote into its manifest, never the manifest's own digest (X1, second constructor)."""
    h = harness
    resident_llama()
    attach_holder(h.weights, h.clock)
    saved = await WeightsCheckpointService(h.models).save(TRAINER, ATTACHMENT_ID, manifest_fields())
    served = resident_identity.served_identity()
    assert saved.weights_sha256 != saved.manifest_sha256
    assert served["origin"] == "checkpoint" and served["weights_sha256"] == saved.weights_sha256
    assert served["base"] is None


async def test_a_load_serves_the_weights_hash_its_manifest_names(harness):
    """X1a without the miForge fixture (review 046 R1-12: the golden above skips wherever miForge's fixture is
    absent, which is CI and the mirror): after a checkpoint load the served `weights_sha256` is the safetensors
    digest the manifest records, never the manifest's own digest."""
    h = harness
    resident_llama()
    attach_holder(h.weights, h.clock)
    saved = await WeightsCheckpointService(h.models).save(TRAINER, ATTACHMENT_ID, manifest_fields())
    h.weights._attachment = None
    result = await WeightsCheckpointService(h.models).load(TRAINER, LoadRequest(name=saved.name))
    assert result.mode == "in_place" and saved.weights_sha256 != saved.manifest_sha256
    served = resident_identity.served_identity()
    assert served["origin"] == "checkpoint" and served["weights_sha256"] == saved.weights_sha256
