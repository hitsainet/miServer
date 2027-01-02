"""ENH-016 046 P5 (FTASKS 5.3 to 5.5, 5.10; FR-046.14, FR-046.15, FR-046.17): mount in FR-046.14's order, placement,
room per card, owners, the unload step.

Real pieces throughout: a 4-layer Llama built from a seed, a lens imported through the real store, the real readout
math for SEMANTIC and ROUND_TRIP on a case found on that model (`tests/support/jlens_mount_fixtures.py`), the real
session. The work runs through a `run_model_work` stand-in that counts its calls (the real service's only job here
is the admission slot, covered by its own tests).

NCs (recorded in 0xcc/reviews/046_controls_2026-12-09.md): M6 (`not_run` treated as pass), M18 (room check removed),
M19 (every fitted layer placed at mount), M20 (`gpu_uuid` dropped), M21 (a layer freed on its first owner's release),
the FPRD's SEMANTIC-after-fact ordering control, M24 (teardown step removed), M7/M9 (identity, D46 at mount).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from miserver.core.config import settings
from miserver.core.errors import (
    InsufficientMemoryError,
    JLensEngineUnsupportedError,
    JLensIdentityMismatchError,
    JLensNotBaseWeightsError,
    JLensNotMountedError,
    JLensSha256MismatchError,
    JLensValidationFailedError,
    ModelNotResidentError,
)
from miserver.db.models.jlens_lens import JLensLens
from miserver.services import jlens_acceptance, jlens_mount, jlens_readout, jlens_store, resident_identity
from tests.support import jlens_mount_fixtures as mf

pytestmark = pytest.mark.usefixtures("app_db")

FR_ORDER = ("_step_engine", "_step_resident", "_step_file", "_step_recipe", "_step_identity", "_step_base_weights",
            "_step_host_copy", "_step_semantic", "_step_fact", "_step_placement")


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
def world(app_db, jroot, tmp_path, monkeypatch):
    """A resident model, an imported lens and a cases file holding a semantic case found on that model."""

    async def make(*, p=None, case_host=None, cases="default", identity=None, accept="pass"):
        loaded = mf.install()
        p = p if p is not None else mf.payload()
        row = await mf.import_lens(app_db, jroot, p=p, identity=identity)
        case = mf.find_semantic_case(loaded.model, loaded.tokenizer, case_host or mf.host_of(p))
        if accept in ("pass", "fail"):  # ENH-016 Phase 3: an evaluation set FOUND on the mounted lens
            items = mf.find_acceptance_items(loaded.model, loaded.tokenizer, mf.host_of(p), lens_wins=accept == "pass")
            mf.write_eval_set(tmp_path / "eval-sets", items)
        monkeypatch.setattr(jlens_acceptance, "EVAL_SETS_DIR", tmp_path / "eval-sets")
        path = tmp_path / "jlens-readout-cases.json"
        if cases == "default":
            mf.write_cases(path, default=case)
        elif cases == "none":
            mf.write_cases(path)
        monkeypatch.setattr(jlens_readout, "READOUT_CASES", path)
        return SimpleNamespace(loaded=loaded, row=row, case=case, inference=mf.RecordingInference(), payload=p)

    return make


async def _mount(app_db, w, **kw):
    async with app_db() as session:
        return await jlens_mount.mount(session, w.inference, w.row.id, **kw)


async def _row(app_db, lens_id):
    async with app_db() as session:
        return await session.get(JLensLens, lens_id)


# --- the order (FR-046.14) --------------------------------------------------------------------------------------


def test_the_mount_order_is_fr_046_14s():
    assert jlens_mount.MOUNT_ORDER == FR_ORDER


class _Stop(Exception):
    pass


@pytest.mark.parametrize("failing", range(len(FR_ORDER)))
async def test_each_step_fails_in_turn_and_nothing_after_it_runs(app_db, world, monkeypatch, failing):
    w = await world()
    ran: list[str] = []
    for i, name in enumerate(FR_ORDER):
        real = getattr(jlens_mount, name)

        async def step(session, ctx, _real=real, _name=name, _i=i):
            ran.append(_name)
            if _i == failing:
                raise _Stop(_name)
            await _real(session, ctx)

        monkeypatch.setattr(jlens_mount, name, step)
    with pytest.raises(_Stop):
        await _mount(app_db, w, place_all=True)
    assert ran == list(FR_ORDER[:failing + 1])
    assert (jlens_mount.get(w.row.id) is None) is (failing <= FR_ORDER.index("_step_fact"))


# --- ENH-018 049 (FR-049.19): the recipe's aggregation, read from the stored raw config --------------------------


def _set_recipe(row, recipe_line):
    cfg = jlens_store.lens_dir(row.lens_sha256) / "config.yaml"
    lines = [ln for ln in cfg.read_text().splitlines() if not ln.startswith(("recipe:", "aggregation:"))]
    if recipe_line is not None:
        lines.append(recipe_line)
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("line,value", [('recipe: {"aggregation": "mean"}', "mean"),
                                        ('recipe: {"aggregation": "median"}', "median")])
async def test_a_mean_or_median_recipe_mounts_and_is_reported(app_db, world, line, value):
    w = await world()
    _set_recipe(w.row, line)
    await _mount(app_db, w)
    assert (await _row(app_db, w.row.id)).mount_fact["recipe"] == {"aggregation": value,
                                                                   "aggregation_defaulted": False}


async def test_another_aggregation_is_refused_and_nothing_is_mounted(app_db, world):
    from miserver.core.errors import JLensRecipeUnsupportedError

    w = await world()
    _set_recipe(w.row, 'recipe: {"aggregation": "trimmed_mean"}')
    with pytest.raises(JLensRecipeUnsupportedError) as refused:
        await _mount(app_db, w)
    assert refused.value.code == "JLENS_RECIPE_UNSUPPORTED"
    assert refused.value.details["aggregation"] == "trimmed_mean"
    assert jlens_mount.get(w.row.id) is None


async def test_an_absent_aggregation_mounts_marked_defaulted(app_db, world):
    w = await world()
    _set_recipe(w.row, None)
    await _mount(app_db, w)
    assert (await _row(app_db, w.row.id)).mount_fact["recipe"] == {"aggregation": "mean",
                                                                   "aggregation_defaulted": True}


async def test_the_same_check_runs_at_import(app_db, jroot):
    from tests.support import jlens_fixtures as fx

    directory = jroot / "incoming" / "odd"
    fx.write_lens_dir(directory, slug="odd", config_extra={"recipe": {"aggregation": "trimmed_mean"}})
    from miserver.core.errors import JLensRecipeUnsupportedError

    async with app_db() as session:
        with pytest.raises(JLensRecipeUnsupportedError):
            await jlens_store.import_lens(session, local_path=str(directory))
    assert not any((jroot / jlens_store.LENSES).glob("[0-9a-f]*"))  # nothing kept in the store


# --- each refusal on a fixture that fails only it -----------------------------------------------------------------


async def test_a_gguf_engine_is_refused_first(app_db, world):
    w = await world()
    mf.install(engine="llama_cpp")
    with pytest.raises(JLensEngineUnsupportedError):
        await _mount(app_db, w)
    assert w.inference.calls == 0


async def test_nothing_resident_is_model_not_resident(app_db, world):
    w = await world()
    mf.clear()
    with pytest.raises(ModelNotResidentError) as info:
        await _mount(app_db, w)
    assert info.value.status_code == 409


async def test_another_resident_model_is_model_not_resident(app_db, world):
    w = await world()
    mf.install()
    resident_identity.record_identity_basis(mf.MODEL_ID, {"repo_id": "other/model", "revision": None,
                                                          "revision_source": "x", "quantization": "FP32"})
    import miserver.ml.model_loader as ml

    ml.LoadedModelState().current.model_name = "other"
    with pytest.raises(ModelNotResidentError):
        await _mount(app_db, w)


async def test_a_changed_file_is_refused_and_voids_the_verdicts(app_db, world, jroot):
    w = await world()
    path = jroot / "lenses" / w.row.lens_sha256 / "tiny_jacobian_lens.pt"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(JLensSha256MismatchError):
        await _mount(app_db, w)
    row = await _row(app_db, w.row.id)
    assert row.file_changed and row.validation["STRUCTURAL"]["status"] == "no_verdict"


async def test_a_lens_fitted_on_other_weights_is_refused(app_db, world):
    identity = {**resident_identity.served_identity(mf.install()), "revision": "b" * 40}
    w = await world(identity=identity)
    with pytest.raises(JLensIdentityMismatchError) as info:
        await _mount(app_db, w)
    assert [m["field"] for m in info.value.details["mismatches"]] == ["revision"]


async def test_a_lens_of_another_width_is_refused_as_shape(app_db, world, monkeypatch):
    w = await world()
    async with app_db() as session:
        row = await session.get(JLensLens, w.row.id)
        row.d_model = 32
        await session.commit()
    with pytest.raises(JLensIdentityMismatchError) as info:
        await _mount(app_db, w)
    assert info.value.details["reason"] == "shape"


async def test_served_weights_not_the_base_are_refused_d46(app_db, world, monkeypatch):
    w = await world()
    monkeypatch.setattr(resident_identity, "served_weights",
                        lambda loaded=None: resident_identity.ServedWeights("x", "model", 3, True))
    with pytest.raises(JLensNotBaseWeightsError) as info:
        await _mount(app_db, w)
    assert info.value.details["reason"] == "served_weights_not_base"


async def test_no_semantic_case_is_recorded_and_no_longer_refuses_the_mount(app_db, world):
    """ENH-016 Phase 3 wiring: SEMANTIC is informational. `not_run` is recorded, ACCEPTANCE decides, the lens mounts."""
    w = await world(cases="none")
    await _mount(app_db, w)
    row = await _row(app_db, w.row.id)
    assert row.mounted and row.validation["SEMANTIC"]["status"] == "not_run"
    assert row.validation["ACCEPTANCE"]["status"] == "pass"


async def test_a_lens_failing_the_spider_case_alone_still_mounts(app_db, world):
    """A permuted lens with a case found absent under it fails SEMANTIC; with ACCEPTANCE passing it MOUNTS, and the
    spider failure stays on the record, marked informational."""
    p = mf.payload()
    bad = mf.permuted(p)
    loaded = mf.install()
    case = mf.find_semantic_case(loaded.model, loaded.tokenizer, mf.host_of(p), must_fail_with=mf.host_of(bad))
    w = await world(p=bad, case_host=mf.host_of(p))
    mf.write_cases(jlens_readout.READOUT_CASES, default=case)
    await _mount(app_db, w)
    row = await _row(app_db, w.row.id)
    assert row.mounted
    assert row.validation["SEMANTIC"]["status"] == "fail"
    assert row.validation["SEMANTIC"]["detail"]["informational"] is True


async def test_a_lens_passing_pass_at_k_mounts_with_both_numbers_recorded(app_db, world):
    w = await world(accept="pass")
    await _mount(app_db, w)
    acc = (await _row(app_db, w.row.id)).validation["ACCEPTANCE"]
    assert acc["status"] == "pass" and acc["case"] == "eval:multihop"
    d = acc["detail"]
    assert d["jlens_pass_at_10"] == 1.0 and d["logit_pass_at_10"] == 0.0 and d["passed"] is True
    assert d["layers"] == list(mf.FITTED) and d["items"] == 4


async def test_a_lens_failing_pass_at_k_is_refused_naming_acceptance(app_db, world):
    w = await world(accept="fail")
    with pytest.raises(JLensValidationFailedError) as info:
        await _mount(app_db, w)
    assert info.value.details["class"] == "ACCEPTANCE"
    d = info.value.details["detail"]["detail"]
    assert d["jlens_pass_at_10"] == 0.0 and d["logit_pass_at_10"] == 1.0 and d["reason"] == "not_above_logit_lens"
    assert not (await _row(app_db, w.row.id)).mounted and jlens_mount.get(w.row.id) is None


async def test_no_acceptance_rule_reads_not_run_and_refuses(app_db, world):
    """M6 carried over: `not_run` is never a pass."""
    w = await world()
    mf.write_cases(jlens_readout.READOUT_CASES, default=w.case, acceptance=None)
    with pytest.raises(JLensValidationFailedError) as info:
        await _mount(app_db, w)
    assert info.value.details["class"] == "ACCEPTANCE"
    assert info.value.details["detail"]["detail"]["reason"] == "no_acceptance_rule"


async def test_an_altered_eval_set_is_not_run_and_refuses(app_db, world, tmp_path):
    w = await world()
    f = tmp_path / "eval-sets" / "lens-eval-multihop.json"
    f.write_bytes(f.read_bytes().replace(b"w", b"W", 1))
    with pytest.raises(JLensValidationFailedError) as info:
        await _mount(app_db, w)
    assert info.value.details["detail"]["detail"]["reason"] == "eval_set_digest_mismatch"


async def test_round_trip_reads_the_eval_sets_first_prompt_not_the_semantic_case(app_db, world, monkeypatch):
    w = await world()  # a semantic case IS present: ROUND_TRIP must still not read its prompt
    assert w.case["prompt"] != jlens_acceptance.load_set("multihop")[0][0]["prompt"]
    seen = []
    real = jlens_readout.round_trip_readout

    def spy(model, tokenizer, ids, *a, **k):
        seen.append(list(ids))
        return real(model, tokenizer, ids, *a, **k)

    monkeypatch.setattr(jlens_readout, "round_trip_readout", spy)
    await _mount(app_db, w)
    items, _ = jlens_acceptance.load_set("multihop")
    assert seen == [jlens_readout.encode(w.loaded.tokenizer, items[0]["prompt"], True)]
    trip = (await _row(app_db, w.row.id)).validation["ROUND_TRIP"]
    assert trip["status"] == "pass" and trip["case"] == f"eval:multihop:{items[0]['name']}"


async def test_an_empty_readout_fails_round_trip(app_db, world, monkeypatch):
    w = await world()
    monkeypatch.setattr(jlens_readout, "round_trip_readout", lambda *a, **k: [
        {"results": [{"type": "jacobian", "top_tokens": [[], []], "top_probs": [[], []]}]}])
    with pytest.raises(JLensValidationFailedError) as info:
        await _mount(app_db, w)
    assert info.value.details["class"] == "ROUND_TRIP"


# --- a mount that passes ------------------------------------------------------------------------------------------


async def test_a_mount_places_nothing_unless_asked(app_db, world):
    """M19: `place_all: false` leaves the placed count at 0; the checks ran in ONE run_model_work call."""
    w = await world()
    row = await _mount(app_db, w)
    assert jlens_mount.placed_count(row.id) == 0
    assert w.inference.calls == 1
    stored = await _row(app_db, row.id)
    assert stored.mounted and stored.mount_fact["identity"]["repo_id"] == mf.REPO
    assert stored.mount_fact["base_epoch"] == resident_identity.base_epoch()
    assert stored.mount_fact["identity_check"]["result"] == "not_checked"  # an identity-unrecorded lens (D50)
    assert {k: v["status"] for k, v in stored.validation.items()} == dict.fromkeys(
        ("STRUCTURAL", "NAMING", "ENVELOPE", "ACCEPTANCE", "SEMANTIC", "ROUND_TRIP"), "pass")
    assert stored.validation["SEMANTIC"]["case"] == "default"
    assert stored.validation["SEMANTIC"]["model"] == mf.REPO
    mounted = jlens_mount.require(row.id)
    assert mounted.fitted == list(mf.FITTED) and set(mounted.host) == set(mf.FITTED)


async def test_place_all_places_every_fitted_layer(app_db, world):
    w = await world()
    row = await _mount(app_db, w, place_all=True)
    assert jlens_mount.placed_count(row.id) == len(mf.FITTED)
    assert jlens_mount.require(row.id).owners[1] == {jlens_mount.Owner("mount_all", row.id)}


async def test_a_matching_identity_mounts_and_reads_match(app_db, world):
    identity = resident_identity.served_identity(mf.install())
    w = await world(identity=identity)
    await _mount(app_db, w)
    assert (await _row(app_db, w.row.id)).mount_fact["identity_check"]["result"] == "match"


async def test_semantic_reads_the_resident_models_case_not_the_default(app_db, world):
    """R9/R8-final (M43, M45): the default is listed FIRST and differs; the resident model's per-model case runs, a
    model absent from `per_model` runs the default."""
    w = await world()
    wrong = {**w.case, "expected_intermediate": "w255"}
    mf.write_cases(jlens_readout.READOUT_CASES, default=wrong, per_model=[
        {**w.case, "model_repo": mf.REPO}, {**wrong, "model_repo": "other/model"}])
    await _mount(app_db, w)
    assert (await _row(app_db, w.row.id)).validation["SEMANTIC"]["case"] == f"per_model:{mf.REPO}"


def test_per_model_is_a_list_matched_exactly_and_a_mapping_holds_no_case():
    """miWorkbench 051-A (settled 2026-12-09): `semantic.per_model` is a LIST of `{model_repo, ...}`, matched
    exactly (no case-folding, no prefix), falling back to `semantic.default`. A mapping by repo id is not the shape
    and holds no per-model case."""
    from miserver.services import jlens_validation as jv

    mine = {"model_repo": mf.REPO, "prompt": "p", "expected_intermediate": "x", "control_prompt": "c",
            "source": "s"}
    default = {"prompt": "d", "expected_intermediate": "y", "control_prompt": "c", "source": "s"}
    listed = {"semantic": {"default": default, "per_model": [{**mine, "model_repo": "other/m"}, mine]}}
    assert jv.semantic_case_for(listed, mf.REPO) == {**mine, "case": f"per_model:{mf.REPO}"}
    assert jv.semantic_case_for(listed, mf.REPO.upper())["case"] == "default"
    assert jv.semantic_case_for(listed, mf.REPO + "-x")["case"] == "default"
    mapping = {"semantic": {"default": default, "per_model": {mf.REPO: mine}}}
    assert jv.semantic_case_for(mapping, mf.REPO)["case"] == "default"


async def test_a_model_absent_from_per_model_runs_the_default(app_db, world):
    w = await world()
    wrong = {**w.case, "expected_intermediate": "w255"}
    mf.write_cases(jlens_readout.READOUT_CASES, default=w.case, per_model=[{**wrong, "model_repo": "other/model"}])
    await _mount(app_db, w)
    assert (await _row(app_db, w.row.id)).validation["SEMANTIC"]["case"] == "default"


# --- placement, room per card, owners (FR-046.15) -------------------------------------------------------------


def _fake_cards(monkeypatch, room_mb: int):
    """Every layer on a card `cuda:0` whose room is `room_mb`; the copy itself stays on the CPU."""
    from miserver.services import card_room

    monkeypatch.setattr(jlens_mount, "_layer_device", lambda model, layer: torch.device("cuda:0"))
    monkeypatch.setattr(card_room, "card_room_mb", lambda device: room_mb)
    monkeypatch.setattr(card_room, "kv_reserve_mb", lambda *a, **k: (5, 1024))
    monkeypatch.setattr(card_room, "working_reserve_mb", lambda *a, **k: 7)
    monkeypatch.setattr(card_room, "gpu_uuid_of", lambda device: "GPU-fixture-uuid")


async def test_a_short_card_refuses_naming_its_uuid_and_places_nothing(app_db, world, monkeypatch):
    """M18 (room check removed) and M20 (`gpu_uuid` dropped) both turn this red."""
    w = await world()
    await _mount(app_db, w)
    _fake_cards(monkeypatch, room_mb=3)
    with pytest.raises(InsufficientMemoryError) as info:
        jlens_mount.place_layers(w.row.id, [1, 2], jlens_mount.Owner("watch", "jw_a"))
    details = info.value.details
    assert details["gpu_uuid"] == "GPU-fixture-uuid"
    assert info.value.next_tool == "miserver_unmount_jlens_lens"  # 046 12.1
    assert {"projected_mb", "kv_reserve_mb", "working_reserve_mb", "available_mb"} <= set(details)
    assert jlens_mount.placed_count(w.row.id) == 0 and jlens_mount.uses(w.row.id) == []


async def test_owners_share_a_layer_and_it_frees_with_the_last(app_db, world):
    """M21: A places {1, 2}, B places {2, 3}; releasing A keeps the shared layer; releasing B frees all."""
    w = await world()
    await _mount(app_db, w)
    a, b = jlens_mount.Owner("watch", "jw_a"), jlens_mount.Owner("profile", "jp_b")
    jlens_mount.place_layers(w.row.id, [1, 2], a)
    assert jlens_mount.placed_count(w.row.id) == 2
    jlens_mount.place_layers(w.row.id, [2, 3], b)
    assert jlens_mount.placed_count(w.row.id) == 3
    assert jlens_mount.uses(w.row.id) == sorted([a, b])
    jlens_mount.release_layers(w.row.id, a)
    assert jlens_mount.placed_count(w.row.id) == 2 and jlens_mount.uses(w.row.id) == [b]
    jlens_mount.release_layers(w.row.id, b)
    assert jlens_mount.placed_count(w.row.id) == 0 and jlens_mount.uses(w.row.id) == []


async def test_a_failure_mid_placement_releases_what_the_call_placed(app_db, world, monkeypatch):
    w = await world()
    await _mount(app_db, w)
    real = jlens_mount._layer_device
    calls = {"n": 0}

    def flaky(model, layer):
        calls["n"] += 1
        if calls["n"] == 5:  # 3 projections, then the copies: the second copy fails
            raise RuntimeError("copy failed")
        return real(model, layer)

    monkeypatch.setattr(jlens_mount, "_layer_device", flaky)
    with pytest.raises(RuntimeError):
        jlens_mount.place_layers(w.row.id, [1, 2, 3], jlens_mount.Owner("watch", "jw_a"))
    assert jlens_mount.placed_count(w.row.id) == 0 and jlens_mount.uses(w.row.id) == []


async def test_place_all_refused_for_room_undoes_the_mount(app_db, world, monkeypatch):
    w = await world()
    _fake_cards(monkeypatch, room_mb=3)
    with pytest.raises(InsufficientMemoryError):
        await _mount(app_db, w, place_all=True)
    assert jlens_mount.get(w.row.id) is None and not (await _row(app_db, w.row.id)).mounted


# --- review 046 round 1 (0xcc/reviews/046_review_2026-12-09.md) -------------------------------------------------


async def test_r1_a_gguf_engine_of_another_model_is_refused_as_the_engine_first(app_db, world):
    """FR-046.14's first step (MT-engine-step survived): an engine with no module tree is the refusal even when the
    resident model is not the lens's, so the operator learns the engine is the blocker, not the model."""
    w = await world()
    loaded = mf.install(engine="llama_cpp")
    loaded.model_name = "some-gguf-model"
    resident_identity.record_identity_basis(mf.MODEL_ID, {"repo_id": "other/gguf", "revision": None,
                                                          "revision_source": "x", "quantization": "Q4"})
    with pytest.raises(JLensEngineUnsupportedError):
        await _mount(app_db, w)
    assert w.inference.calls == 0


async def test_r1_a_fitted_layer_past_the_served_models_depth_is_refused_as_shape(app_db, world):
    """FR-046.9's layer count (MT-shape-layers survived): a lens whose config claims a deeper model imports, but a
    fitted layer the served model lacks refuses the mount, naming the layers, before any model pass."""
    w = await world()
    async with app_db() as session:
        row = await session.get(JLensLens, w.row.id)
        row.fitted_layers = [*mf.FITTED, mf.N_LAYERS]
        await session.commit()
    with pytest.raises(JLensIdentityMismatchError) as info:
        await _mount(app_db, w)
    assert info.value.details["reason"] == "shape" and info.value.details["model_layers"] == mf.N_LAYERS
    assert w.inference.calls == 0 and jlens_mount.get(w.row.id) is None


async def test_r1_a_placement_rechecks_the_file_and_a_changed_file_unmounts_and_is_recorded(app_db, world, jroot):
    """FR-046.15's re-check at placement (MT-place-recheck and MT-thread-persist survived): a lens file changed after
    the mount refuses the placement, places nothing, unmounts the lens, and the row then records the change (its
    verdicts voided, mounted false), written through the hand-off a worker thread uses."""
    w = await world()
    await _mount(app_db, w)
    path = jroot / "lenses" / w.row.lens_sha256 / "tiny_jacobian_lens.pt"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(JLensNotMountedError) as info:
        jlens_mount.place_layers(w.row.id, [1], jlens_mount.Owner("watch", "jw_a"))
    assert info.value.details["reason"] == "lens_changed"
    assert jlens_mount.get(w.row.id) is None
    await jlens_mount.settle()
    row = await _row(app_db, w.row.id)
    assert row.file_changed and not row.mounted
    assert {v["status"] for v in row.validation.values()} == {"no_verdict"}


async def test_r1_mounting_a_mounted_lens_answers_as_it_stands_and_runs_no_checks(app_db, world):
    """FR-046.14 (MT-already-mounted survived): a second mount of a mounted lens re-runs no check and no model pass,
    keeps the mounted matrices, and still places when asked."""
    w = await world()
    await _mount(app_db, w)
    first = jlens_mount.require(w.row.id)
    calls = w.inference.calls
    await _mount(app_db, w, place_all=True)
    assert w.inference.calls == calls
    assert jlens_mount.require(w.row.id) is first
    assert jlens_mount.placed_count(w.row.id) == len(mf.FITTED)
