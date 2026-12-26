"""ENH-016 048 tasks 2.1, 2.2, 2.5, 2.6 (FR-048.1, FR-048.10; IC-048-6, IC-048-9, IC-048-10): import, every refusal
(code, named field, no row, no file), idempotent re-import, the stored file and its hash, the layer budget, delete.

Real pieces: a 4-layer Llama resident (`jlens_mount_fixtures`), a lens imported through the real store, the real
session; profiles are built from the resident model's own unembedding, so the direction check really runs.

NC (FR-048.1): drop the `dynamic_topk_ablation` branch from the allow-list check -> its refusal test goes red
(0xcc/reviews/048_controls_2026-12-10.md).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import sqlalchemy as sa
import torch

from miserver.core.config import settings
from miserver.core.errors import (
    InvalidParameterError,
    JLensDirectionBasisUnsupportedError,
    JLensDirectionMismatchError,
    JLensLayerBudgetError,
    JLensNotFoundError,
    JLensPrimitiveUnsupportedError,
    JLensProfileNotFoundError,
    JLensSha256MismatchError,
    JLensSwapDirectionsTooSimilarError,
    ValidationError,
)
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services import jlens_mount, jlens_store
from miserver.services import jlens_profile_service as svc
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf

pytestmark = pytest.mark.usefixtures("app_db")
LOCAL = "1" * 64


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()
    mf.clear()


@pytest.fixture
async def world(app_db, jroot):
    loaded = mf.install()
    row = await mf.import_lens(app_db, jroot)
    W = loaded.model.get_output_embeddings().weight.detach()

    def doc(**kw):
        ids = kw.pop("ids", [40])
        layers = kw.pop("layers", [2])
        dirs = kw.pop("directions", None) or [pf.direction("w40", ids, layers, [pf.mean_row_unit(W, ids)])]
        return pf.profile(shipped=row.lens_sha256, local=LOCAL, directions=dirs, layers=layers, **kw)

    return type("W", (), {"row": row, "W": W, "doc": staticmethod(doc), "loaded": loaded})


async def _rows(app_db):
    async with app_db() as s:
        return (await s.execute(sa.select(JLensProfile))).scalars().all()


def _files(jroot) -> list[Path]:
    d = jroot / "profiles"
    return sorted(d.glob("*")) if d.exists() else []


async def _import(app_db, document):
    async with app_db() as s:
        return await svc.import_(s, document)


# --- the happy path -------------------------------------------------------------------------------------------


async def test_import_stores_row_and_file_and_checks_directions(app_db, world, jroot):
    row = await _import(app_db, world.doc())
    assert row.id.startswith("jp_") and len(row.id) == 15
    assert row.primitive == "additive" and row.layers == [2] and row.positions == "all"
    assert row.direction_check == "pass" and row.direction_checked_at is not None
    path = Path(row.document_path)
    assert path.parent == jroot / "profiles" and path.name == f"{row.id}.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.document_sha256
    assert "data_b64" not in str(row.tokens)  # the row holds no vector


async def test_a_reimport_answers_the_existing_profile(app_db, world, jroot):
    doc = world.doc()
    first = await _import(app_db, doc)
    second = await _import(app_db, doc)
    assert second.id == first.id
    assert len(await _rows(app_db)) == 1 and len(_files(jroot)) == 1


async def test_with_no_model_resident_import_stores_not_checked(app_db, world):
    doc = world.doc()
    mf.clear()
    row = await _import(app_db, doc)
    assert row.direction_check == "not_checked" and row.direction_checked_at is None


async def test_a_pullback_profile_on_an_unmounted_lens_stores_not_checked(app_db, world):
    ids = [40]
    d = pf.direction("w40", ids, [2], [pf.mean_row_unit(world.W, ids)], basis="jacobian_pullback")
    row = await _import(app_db, world.doc(directions=[d]))
    assert row.direction_check == "not_checked" and row.direction_basis == "jacobian_pullback"


async def test_a_multi_piece_token_passes(app_db, world):
    ids = [40, 41, 77]
    d = pf.direction("w40w41", ids, [2], [pf.mean_row_unit(world.W, ids)])
    assert (await _import(app_db, world.doc(directions=[d]))).direction_check == "pass"


# --- every refusal: code, named field, no row, no file --------------------------------------------------------


def _refusals(w):
    v = [pf.mean_row_unit(w.W, [40])]
    bent = [pf.unit(v[0] + 0.05 * torch.randn(v[0].shape[0], generator=torch.Generator().manual_seed(1)))]
    bad_sha = w.doc()
    bad_sha["directions"][0]["vectors"][0]["sha256"] = "0" * 64
    swap = w.doc(primitive="coordinate_swap", strength=None, directions=[
        pf.direction("a", [40], [2], v), pf.direction("b", [41], [2], v, role="partner")])
    return {
        "unknown_lens": (lambda d: {**d, "lens": {**d["lens"], "shipped_lens_sha256": "f" * 64}},
                         JLensNotFoundError, "shipped_lens_sha256"),
        "dynamic_topk": (lambda d: {**d, "primitive": "dynamic_topk_ablation"}, JLensPrimitiveUnsupportedError,
                         "primitive"),
        "other_primitive": (lambda d: {**d, "primitive": "rotate"}, JLensPrimitiveUnsupportedError, "primitive"),
        "basis": (lambda d: {**d, "directions": [{**d["directions"][0], "direction_basis": "logit_lens"}]},
                  JLensDirectionBasisUnsupportedError, "direction_basis"),
        "vector_count": (lambda d: {**d, "directions": [pf.direction("w40", [40], [1, 2, 3], v * 2,
                                                                       basis="jacobian_pullback")]},
                         JLensDirectionBasisUnsupportedError, "reason"),
        "positions": (lambda d: {**d, "directions": [pf.direction("a", [40], [2], v, positions="prompt"),
                                                     pf.direction("b", [41], [2], v)]},
                      JLensDirectionBasisUnsupportedError, "positions"),
        "sha256": (lambda d: bad_sha, JLensDirectionMismatchError, "reason"),
        "mismatch": (lambda d: {**d, "directions": [pf.direction("w40", [40], [2], bent)]},
                     JLensDirectionMismatchError, "cosine"),
        "swap_similar": (lambda d: swap, JLensSwapDirectionsTooSimilarError, "cosine"),
        "layer_outside_model": (lambda d: {**d, "layers": [9]}, InvalidParameterError, "layer"),
        "layer_not_fitted": (lambda d: {**d, "layers": [0]}, InvalidParameterError, "fitted"),
        "no_tolerance": (lambda d: {**d, "direction_tolerance": None}, ValidationError, "fields"),
        "other_metric": (lambda d: {**d, "direction_tolerance": {"metric": "l2", "min": 0.9, "dtype": "float32"}},
                         ValidationError, "fields"),
        "other_dtype": (lambda d: {**d, "direction_tolerance": {"metric": "cosine", "min": 0.9, "dtype": "float16"}},
                        ValidationError, "fields"),
        "clamp_without_clamp": (lambda d: {**d, "primitive": "clamp"}, ValidationError, "fields"),
        "clamp_without_value": (lambda d: {**d, "primitive": "clamp", "clamp": {
            "clamp_basis": "authored_value", "values": [{"token": "other", "layer": 2, "value": 1.0}]}},
            ValidationError, "fields"),
        "unvalidated_without_ack": (lambda d: {**d, "evidence": {**d["evidence"], "evidence_rung": 1}},
                                    ValidationError, "fields"),
        "not_separated_without_ack": (lambda d: {**d, "evidence": {**d["evidence"],
                                                                   "separated_from_control": False}},
                                      ValidationError, "fields"),
    }


REFUSALS = ["unknown_lens", "dynamic_topk", "other_primitive", "basis", "vector_count", "positions", "sha256",
            "mismatch", "swap_similar", "layer_outside_model", "layer_not_fitted", "no_tolerance", "other_metric",
            "other_dtype", "clamp_without_clamp", "clamp_without_value", "unvalidated_without_ack",
            "not_separated_without_ack"]


@pytest.mark.parametrize("name", REFUSALS)
async def test_each_refusal_names_its_field_and_writes_nothing(app_db, world, jroot, name):
    change, exc, field = _refusals(world)[name]
    with pytest.raises(exc) as info:
        await _import(app_db, change(world.doc()))
    assert field in info.value.details
    if name == "dynamic_topk":
        assert info.value.details["out_of_scope"] == ["dynamic_topk_ablation"]
        assert "out of scope" in info.value.message
    assert await _rows(app_db) == [] and _files(jroot) == []


async def test_a_local_digest_other_than_the_handoffs_is_refused_naming_both(app_db, world, jroot):
    async with app_db() as s:
        lens = await s.get(type(world.row), world.row.id)
        lens.workbench_lens_sha256 = "3" * 64
        await s.commit()
    with pytest.raises(JLensSha256MismatchError) as info:
        await _import(app_db, world.doc())
    assert (info.value.details["profile_lens_sha256"], info.value.details["workbench_lens_sha256"]) == (LOCAL, "3" * 64)
    assert await _rows(app_db) == [] and _files(jroot) == []


async def test_an_acknowledged_unvalidated_profile_imports(app_db, world):
    doc = world.doc(rung=1, ack={"reason": "exploratory", "at": "2026-12-10T10:00:00-05:00", "by": "operator"})
    row = await _import(app_db, doc)
    assert row.acknowledgement["reason"] == "exploratory"


async def test_a_failed_row_write_removes_the_file(app_db, world, jroot, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("db down")

    async with app_db() as s:
        monkeypatch.setattr(s, "commit", boom)
        with pytest.raises(RuntimeError):
            await svc.import_(s, world.doc())
    assert _files(jroot) == []


# --- the budget and default layers (2.5, FR-048.10) -----------------------------------------------------------


@pytest.mark.parametrize("n, budget", [(32, 8), (26, 6), (2, 1), (4, 1)])
def test_the_budget_derives_from_the_models_own_depth(n, budget):
    assert svc.layer_budget(n) == budget
    assert svc.default_swap_layers(list(range(n)), n) == list(range(n - budget, n))


def test_a_four_layer_lens_on_a_32_layer_model_defaults_to_those_four():
    assert svc.default_swap_layers([20, 25, 28, 31], 32) == [20, 25, 28, 31]


def test_over_budget_is_refused_unless_acknowledged():
    with pytest.raises(JLensLayerBudgetError) as info:
        svc.refuse_over_budget([1, 2, 3], 8, acknowledged=False, profile_id="jp_x")
    assert (info.value.details["requested"], info.value.details["budget"]) == (3, 2)
    facts = svc.refuse_over_budget([1, 2, 3], 8, acknowledged=True, profile_id="jp_x")
    assert facts == {"requested": 3, "budget": 2, "acknowledged": True, "n_layers": 8, "source": "quarter"}
    assert svc.refuse_over_budget([1, 2], 8, acknowledged=False, profile_id="jp_x")["acknowledged"] is False


BAND = {"workspace_start": 10, "motor_start": 26, "layers": [10, 14, 18, 22]}


def test_a_band_sets_the_default_layers_and_the_budget():
    """ENH-016 B2: with a band the default is its fitted layers and the budget their count, not n // 4."""
    assert svc.layer_budget(32, BAND) == 4
    assert svc.default_swap_layers(list(range(32)), 32, BAND) == [10, 14, 18, 22]
    assert svc.default_swap_layers(list(range(32)), 32) == list(range(24, 32))  # no band: the deepest quarter


def test_workspace_band_reads_the_report_beside_the_lens(tmp_path, monkeypatch):
    import json

    from miserver.core.config import settings
    from miserver.services import jlens_store

    monkeypatch.setattr(settings, "JLENS_ROOT", str(tmp_path))
    sha = "ab" * 32
    assert svc.workspace_band(sha, list(range(32))) is None  # no report: no band
    d = jlens_store.lens_dir(sha)
    d.mkdir(parents=True)
    (d / jlens_store.BAND_REPORT_FILENAME).write_text(json.dumps({"boundaries": {"workspace_start": 13,
                                                                                 "motor_start": 29}}))
    band = svc.workspace_band(sha, [4, 12, 13, 20, 28, 29, 31])
    assert band == {"workspace_start": 13, "motor_start": 29, "layers": [13, 20, 28]}
    assert svc.workspace_band(sha, [0, 1, 30]) is None  # no fitted layer inside it
    (d / jlens_store.BAND_REPORT_FILENAME).write_text("{not json")
    assert svc.workspace_band(sha, list(range(32))) is None


def test_over_a_band_budget_is_refused_naming_the_band():
    with pytest.raises(JLensLayerBudgetError) as info:
        svc.refuse_over_budget([10, 14, 18, 22, 25], 32, acknowledged=False, profile_id="jp_x", band=BAND)
    d = info.value.details
    assert (d["budget"], d["source"], d["band"]) == (4, "workspace_band", {"workspace_start": 10, "motor_start": 26})
    assert "workspace band" in str(info.value)


# --- delete (2.6) ---------------------------------------------------------------------------------------------


async def test_delete_removes_row_and_file(app_db, world, jroot):
    row = await _import(app_db, world.doc())
    async with app_db() as s:
        assert await svc.delete(s, row.id) == {"deleted": row.id, "deactivated": False}
    assert await _rows(app_db) == [] and _files(jroot) == []
    async with app_db() as s:
        with pytest.raises(JLensProfileNotFoundError):
            await svc.delete(s, row.id)


async def test_deleting_an_active_profile_deactivates_it_first_and_says_so(app_db, world, jroot):
    from miserver.db.models.circuit_layer_claim import CircuitLayerClaim
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry
    from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime

    row = await _import(app_db, world.doc())
    async with app_db() as s:
        await CircuitClaimRegistry(s).claim_for_jlens(row.id, {2})
        (await s.get(JLensProfile, row.id)).is_active = True
        await s.commit()
    JLensRuntime().install(InstalledProfile(profile_id=row.id, name="x", layers=(2,)))
    try:
        async with app_db() as s:
            assert await svc.delete(s, row.id) == {"deleted": row.id, "deactivated": True}
        assert JLensRuntime().get(row.id) is None and 2 not in JLensRuntime().held_layers()
        async with app_db() as s:
            live = (await s.execute(sa.select(CircuitLayerClaim).where(
                CircuitLayerClaim.released_at.is_(None)))).scalars().all()
        assert live == [] and _files(jroot) == []
    finally:
        JLensRuntime().reset()


async def test_read_document_rechecks_the_stored_files_hash(app_db, world):
    row = await _import(app_db, world.doc())
    assert svc.read_document(row).primitive == "additive"
    path = Path(row.document_path)
    path.write_bytes(path.read_bytes().replace(b'"strength":4.0', b'"strength":5.0'))
    with pytest.raises(JLensDirectionMismatchError) as info:
        svc.read_document(row)
    assert info.value.details["reason"] == "sha256"
