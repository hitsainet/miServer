"""ENH-016 046 tasks 3.3 to 3.6: the served identity and the lens identity comparison.

The comparison rules come from the vendored `docs/schemas/model-weights-identity-cases.json` (miWorkbench 050, vendored
byte-identically from miWorkbench `8a2101472`; the byte and commit pin is `tests/unit/test_jlens_vendored_contracts.py`).
The staged fixture copy and its fallback are gone: the walk reads the vendored file or fails.

NCs: M7 (mount without the comparison) and M9 (D46) live in test_jlens_mount.py; M8 (null lens → match), M42
(`instantiated` → `hub`), M46 (field comparison before the not_checked rules), M33 (Hub origin → None) here.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from miserver.services import jlens_identity, resident_identity
from tests.support.sibling_repos import REPO_ROOT

VENDORED = REPO_ROOT / "docs" / "schemas" / "model-weights-identity-cases.json"
CASES = json.loads(VENDORED.read_text(encoding="utf-8"))["cases"]


def test_every_case_is_walked():
    assert len(CASES) == 20  # the producer's file as vendored (miWorkbench 8a2101472)
    assert len({c["name"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_each_identity_case(case):
    check = jlens_identity.compare(case["lens"], case["current"])
    assert check.result == case["expected"]["check"]
    assert sorted(check.changed) == sorted(case["expected"]["changed"])


def test_a_mismatch_names_both_values():
    lens = next(c for c in CASES if c["name"] == "dtype_differs")
    check = jlens_identity.compare(lens["lens"], lens["current"])
    assert check.mismatches == [{"field": "dtype", "expected": "bfloat16", "actual": "float16"}]


# --- served identity (FR-046.8) -------------------------------------------------------------------------------


def _loaded(origin: str = "model", model_id: int = 7, **identity):
    rid = None
    if origin != "model":
        rid = resident_identity.ResidentIdentity(
            name="n", base_model="b", origin=origin, checkpoint_dir=None,
            manifest_sha256=identity.get("manifest"), expected_parent=identity.get("parent"),
            commits_at_identity=0, weights_sha256=identity.get("weights"),
        )
    return SimpleNamespace(model_id=model_id, model_name="Llama", dtype="bfloat16", weights_identity=rid)


@pytest.fixture
def basis():
    resident_identity.record_identity_basis(7, {"repo_id": "meta-llama/Llama-3.1-8B-Instruct", "revision": "a" * 40,
                                                "revision_source": "download_metadata", "quantization": "BF16"})
    yield
    resident_identity._identity_basis.clear()


def test_a_hub_load_answers_a_non_null_identity_with_the_resolved_commit(basis):
    ident = resident_identity.served_identity(_loaded())
    assert ident is not None
    assert ident["origin"] == "hub" and ident["repo_id"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert ident["revision"] == "a" * 40 and ident["weights_sha256"] is None
    assert ident["unrecorded"]["weights_sha256"] == "hub_identified_by_revision"
    assert ident["dtype"] == "bfloat16" and ident["quantization"] == "BF16"


def test_a_checkpoint_load_serves_the_weights_hash_not_the_manifest_digest(basis):
    """ENH-016 X1: the manifest's `weights_sha256`, never the manifest file's digest; `base` null (miForge's rule);
    the repository id is the manifest's `base_model`, never the row's. The three hashes are DIFFERENT on purpose."""
    ident = resident_identity.served_identity(
        _loaded("checkpoint", manifest="c" * 64, parent="org/base:run:step-3", weights="e" * 64))
    assert ident["origin"] == "checkpoint" and ident["weights_sha256"] == "e" * 64
    assert ident["base"] is None and ident["repo_id"] == "b"
    assert ident["revision"] is None and ident["quantization"] == "BF16"  # the load's (miWorkbench ee4725448)
    assert ident["unrecorded"] == {"revision": "revision_unrecorded"}


# --- the quantization rule (miWorkbench ee4725448): miServer serves the quantization it LOADED at ----------------


def _case(name):
    return next(c for c in CASES if c["name"] == name)


@pytest.mark.parametrize("loaded_at, expected", [("FP16", "miforge_checkpoint_loaded_unquantized"),
                                                 ("Q4", "miforge_checkpoint_loaded_quantized")])
def test_a_loaded_checkpoint_serves_its_load_quantization_as_the_cases_say(loaded_at, expected):
    """Case-driven: the lens of the two miForge-checkpoint cases (miForge's golden at rest) against what miServer
    SERVES for that checkpoint loaded at `loaded_at` reads the case's verdict, and the served identity is the case's
    `current` value for value. Control: the checkpoint branch back to `quantization = None` → red."""
    case = _case(expected)
    golden = case["lens"]
    resident_identity.record_identity_basis(7, {"repo_id": golden["repo_id"], "revision": None,
                                                "revision_source": "checkpoint", "quantization": loaded_at})
    try:
        served = resident_identity.served_identity(SimpleNamespace(
            model_id=7, model_name="x", dtype=golden["dtype"],
            weights_identity=resident_identity.ResidentIdentity(
                name="n", base_model=golden["repo_id"], origin="checkpoint", checkpoint_dir=None,
                manifest_sha256="c" * 64, expected_parent=None, commits_at_identity=0,
                weights_sha256=golden["weights_sha256"])))
    finally:
        resident_identity._identity_basis.clear()
    # `loaded_at` (miForge 026) is a time, not identity: the vendored cases carry no such field.
    assert {k: v for k, v in served.items() if k != "loaded_at"} == case["current"]
    check = jlens_identity.compare(golden, served)
    assert (check.result, check.changed) == (case["expected"]["check"], case["expected"]["changed"])


def test_a_load_that_recorded_no_quantization_says_so_and_is_stale_against_rest():
    served = resident_identity.served_identity(_loaded("checkpoint", manifest="c" * 64, weights="e" * 64))
    assert served["quantization"] is None
    assert served["unrecorded"]["quantization"] == "model_row_records_none"
    rest = {**served, "quantization": None, "unrecorded": {"quantization": "unquantized"}}
    assert jlens_identity.compare(rest, served).changed == ["quantization"]


def test_a_checkpoint_identity_without_its_weights_hash_says_so(basis):
    ident = resident_identity.served_identity(_loaded("checkpoint", manifest="c" * 64))
    assert ident["weights_sha256"] is None and ident["unrecorded"]["weights_sha256"] == "weights_unrecorded"


def _applied(base_manifest):
    return SimpleNamespace(name="org/base:run-a:adapter-4", weights_sha256="d" * 64, base_name="org/base",
                           base_manifest_sha256=base_manifest)


@pytest.mark.parametrize("base_manifest", [None, "f" * 64])
def test_an_applied_adapter_reads_adapter_with_its_base(basis, monkeypatch, base_manifest):
    monkeypatch.setattr(resident_identity, "_applied_adapter", lambda: _applied(base_manifest))
    ident = resident_identity.served_identity(_loaded())
    assert ident["origin"] == "adapter" and ident["repo_id"] == "org/base"
    assert ident["weights_sha256"] == "d" * 64
    assert ident["base"] == {"repo_id": "org/base", "revision": None, "manifest_sha256": base_manifest}
    assert ("base.revision" in ident["unrecorded"]) is (base_manifest is None)
    assert ident["quantization"] == "BF16" and "quantization" not in ident["unrecorded"]  # the load's (ee4725448)


def test_the_applied_adapter_is_read_from_the_live_slot(basis):
    """Wiring: the adapter branch reads the process-wide slot `adapter_service.get_adapter_state()`."""
    from miserver.services.adapter_service import get_adapter_state

    state = get_adapter_state()
    before = state._current
    state._current = _applied("f" * 64)
    try:
        ident = resident_identity.served_identity(_loaded())
    finally:
        state._current = before
    assert ident["origin"] == "adapter" and ident["base"]["manifest_sha256"] == "f" * 64


def test_instantiated_weights_read_origin_null_and_compare_not_checked(basis):
    ident = resident_identity.served_identity(_loaded("instantiated"))
    assert ident["origin"] is None and ident["unrecorded"]["origin"] == "instantiated"
    hub_lens = next(c for c in CASES if c["name"] == "hub_equal")["lens"]
    assert jlens_identity.compare(hub_lens, ident).result == "not_checked"


def test_another_loads_basis_is_never_read(basis):
    ident = resident_identity.served_identity(_loaded(model_id=8))
    assert ident["revision"] is None and ident["unrecorded"]["revision"] == "not_resolved"


def test_nothing_resident_is_none(monkeypatch):
    monkeypatch.setattr(resident_identity, "_current_loaded", lambda: None)
    assert resident_identity.served_identity() is None


# --- D46 --------------------------------------------------------------------------------------------------------


def test_a_checkpoint_origin_lens_is_not_base():
    reason = jlens_identity.not_base_reason({"origin": "checkpoint"}, SimpleNamespace(differs_from_base=False))
    assert reason == {"rule": "D46", "reason": "lens_not_fitted_on_base", "origin": "checkpoint"}


def test_served_weights_after_a_commit_are_not_base():
    fact = SimpleNamespace(differs_from_base=True, origin="model", commits_since_load=1)
    assert jlens_identity.not_base_reason(None, fact)["reason"] == "served_weights_not_base"


def test_a_hub_lens_on_the_base_passes():
    assert jlens_identity.not_base_reason({"origin": "hub"}, SimpleNamespace(differs_from_base=False)) is None


async def test_a_completed_load_records_the_basis_once(monkeypatch, tmp_path, app_db):
    """The wiring: `_update_load_complete` records the loaded row's facts (NC: remove the call -> red).

    A completed load also schedules 056's restore of standing steering barriers (FR-056.31), which opens the
    application's own session factory: the test gives it an empty database of its own (`app_db`) and waits for it,
    so the restore runs here against no standing rows rather than on a refused sandbox connection (PR #9 CI)."""
    from unittest.mock import AsyncMock

    from miserver.services import barrier_steer_arming
    from miserver.services.model_service import ModelService

    resident_identity._identity_basis.clear()
    svc = ModelService.__new__(ModelService)
    row = SimpleNamespace(repo_id="org/model", revision="ab" * 20, cache_path=None, quantization="BF16")
    svc.repository = SimpleNamespace(update=AsyncMock(return_value=row))
    svc.emitter = None
    svc._parameter_set_replaced = lambda reason: None
    calls = []
    real = resident_identity.record_identity_basis
    monkeypatch.setattr(resident_identity, "record_identity_basis",
                        lambda mid, basis: (calls.append((mid, basis)), real(mid, basis)))
    await svc._update_load_complete(model_id=11, memory_used_mb=1)
    await barrier_steer_arming.settle()
    assert calls == [(11, {"repo_id": "org/model", "revision": "ab" * 20, "revision_source": "model_row",
                           "quantization": "BF16"})]
    assert resident_identity.identity_basis(SimpleNamespace(model_id=11))["repo_id"] == "org/model"
    resident_identity._identity_basis.clear()


def test_the_weights_status_carries_the_served_identity(basis, monkeypatch):
    """FR-046.8 wiring: `GET /api/weights/status`'s builder sets `served_identity` from `served_identity()`."""
    from miserver.services.weight_attachment import get_weight_service

    service = get_weight_service()
    loaded = _loaded()
    loaded.placement = None
    monkeypatch.setattr(service, "_loaded_state", lambda: SimpleNamespace(current=loaded))
    status = service.status()
    assert status.served_identity is not None
    assert status.served_identity.model_dump() == resident_identity.served_identity(loaded)


# --- review 046 round 1 (0xcc/reviews/046_review_2026-12-09.md) -------------------------------------------------


def test_r1_bf16_fp16_and_fp32_are_one_unquantized_class():
    """ID-fullprec survived: a BF16 load compares equal to an unquantized lens record."""
    for q in ("FP16", "BF16", "FP32"):
        assert jlens_identity.quantization_class({"quantization": q}) == "unquantized", q
    assert jlens_identity.quantization_class({"quantization": "Q4"}) == "Q4"


def test_r1_an_applied_adapter_is_not_the_base(monkeypatch):
    """D46 (ID-adapter-d46 survived): a hub lens on base weights carrying an applied adapter is refused, naming it."""
    from miserver.services import adapter_service

    served = SimpleNamespace(differs_from_base=False)
    monkeypatch.setattr(adapter_service, "applied_adapter_name", lambda: "my-adapter")
    assert jlens_identity.not_base_reason({"origin": "hub"}, served) == {
        "rule": "D46", "reason": "adapter_applied", "origin": "adapter"}
    monkeypatch.setattr(adapter_service, "applied_adapter_name", lambda: None)
    assert jlens_identity.not_base_reason({"origin": "hub"}, served) is None
