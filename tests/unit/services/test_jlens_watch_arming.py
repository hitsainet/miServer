"""ENH-016 047 P3 (FTASKS 4.1 to 4.13): arming a watchlist, gate by gate, on a tiny REAL model.

The world: the 4-layer Llama of `jlens_mount_fixtures` resident, a lens row holding the SHIPPED digest (its LOCAL
digest apart, R1) and its gate record, the lens mounted in memory on every one of its four layers with nothing placed,
and a watchlist entry whose test vectors are computed INDEPENDENTLY of the arming code (the residuals captured by
`jlens_readout.capture`, scored with the kernel's functions), so parity passes by agreement of two paths, not by
construction. The cost timer is the module seam `probe_cost._timer`, fed figures; the timed function is still called.

Every refusal test asserts the gate named, zero hooks installed and zero layers placed.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from sqlalchemy import select

from miserver.core.config import settings
from miserver.core.errors import (
    InsufficientMemoryError,
    JLensEngineUnsupportedError,
    JLensIdentityMismatchError,
    JLensInUseError,
    JLensLensStaleError,
    JLensNoGoError,
    JLensNotMountedError,
    JLensUngatedError,
    ProbeBudgetError,
    ProbeModelChangedError,
    ValidationError,
    WatchlistOverBudgetError,
    WatchlistParityFailedError,
    WatchlistUnscorableError,
)
from miserver.db.models.jlens_lens import JLensOverride
from miserver.db.models.jlens_watchlist import JLensWatchlist
from miserver.services import jlens_mount, jlens_readout, jlens_stale, jlens_watch_arming, jlens_watch_registry
from miserver.services import jlens_watch_kernel as kernel
from miserver.services import probe_cost
from miserver.services.jlens_watch_runtime import DEFAULT_WINDOWS, JLensWatchState
from miserver.services.layer_readers import LayerReaders
from miserver.services.probe_limits import global_limits
from miserver.services.probe_runtime import ProbeRuntimeState
from tests.support import jlens_mount_fixtures as mfx
from tests.support import jlens_watch_fixtures as wfx
from tests.unit.services.test_jlens_gate import LOCAL, SHIPPED, lens_row

LENS_ID = "jl_0000000000a1"
FITTED = (0, 1, 2, 3)
#: Concept and control ids, built apart from their positions (FTID §8.1): not 0..n, controls not adjacent.
CONCEPTS = ((60, 1), (45, 0), (77, 2))  # (token id, concept_index): list order is not concept_index order
CONTROLS = (101, 140)
PROMPTS = ([5, 9, 12, 3, 44, 7], [30, 31, 8, 99])


class FakeTimer:
    """`probe_cost._timer`: calls the timed function (the serving `observe`), returns figures alternating
    alone / twice, so own = two − one and fixed = one − own per layer and half."""

    def __init__(self, one: float = 0.03, two: float = 0.05) -> None:
        self.one, self.two, self.calls = one, two, 0

    def __call__(self, fn, k, device):
        fn()
        self.calls += 1
        return self.one if self.calls % 2 == 1 else self.two


def _host(seed: int = 3) -> dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {x: torch.eye(mfx.D_MODEL) + 0.3 * torch.randn(mfx.D_MODEL, mfx.D_MODEL, generator=g) for x in FITTED}


def expected_scores(model, host, layers, ids, aggregation="mean"):
    """`(per_position [T, n], aggregated [n])` computed apart from arming: captured residuals and the kernel."""
    hidden = jlens_readout.capture(model, ids, sorted(layers))
    W_U = model.get_output_embeddings().weight.detach()
    rows = kernel.unembedding_rows(W_U, [[c] for c, _ in CONCEPTS], [[c] for c in CONTROLS])
    z = [kernel.layer_logits(host[x], hidden[x].float(), None, rows) for x in sorted(layers)]
    scores = kernel.position_scores(z, len(CONCEPTS))
    agg = kernel.window_score(scores, torch.ones(scores.shape[0], dtype=torch.bool), aggregation)
    return scores, agg


def make_entry(model, tokenizer, host, *, layers=(1, 0), aggregation="mean", name="w", scope="all",
               tolerance=1e-4, perturb_aggregated: float = 0.0, perturb_per_position: float = 0.0) -> dict:
    entry = wfx.complete_entry()
    doc, sc = entry["document"], entry["scoring"]
    doc["name"] = name
    sc["window_aggregation"] = aggregation
    sc["calibration"]["window_aggregation"] = aggregation
    sc["calibration"]["scope"] = scope
    sc["lens"] = {"slug": "tiny", "lens_sha256": LOCAL, "shipped_lens_sha256": SHIPPED}
    sc["layers"] = list(layers)
    sc["control_set"]["token_ids"] = [[c] for c in CONTROLS]
    sc["control_set"]["tokens"] = [tokenizer.decode([c]) for c in CONTROLS]
    sc["concepts"] = [{"concept_index": ci, "token": tokenizer.decode([t]), "token_ids": [t], "threshold": 0.1 * ci}
                      for t, ci in CONCEPTS]
    vectors = []
    for p, ids in enumerate(PROMPTS):
        per, agg = expected_scores(model, host, layers, ids, aggregation)
        vectors.append({"prompt_index": p, "prompt_token_ids": ids, "window": "all", "expected": [
            {"concept_index": ci,
             "per_position": [float(v) + perturb_per_position for v in per[:, i].tolist()],
             "aggregated": float(agg[i]) + (perturb_aggregated if (p, ci) == (1, 2) else 0.0)}
            for i, (_, ci) in enumerate(CONCEPTS)]})
    sc["test_vectors"] = {"tolerance": tolerance, "tolerance_rule": "fixture", "tolerance_measured_difference": 1e-6,
                          "served_dtype": "float32", "vectors": vectors}
    return entry


async def run_inline(fn):
    return fn()


@pytest.fixture
async def world(app_db, monkeypatch):
    ProbeRuntimeState.reset_for_tests()
    jlens_mount.reset_for_tests()
    model = mfx.tiny_llama4()
    loaded = mfx.install(model)
    host = _host()
    jlens_mount.add_mounted(jlens_mount.MountedLens(
        lens_id=LENS_ID, sha256=SHIPPED, slug="tiny", size=1, mtime_ns=1, fitted=list(FITTED), host=host,
        fact=jlens_stale.fact_now({"result": "match"})))
    monkeypatch.setattr(jlens_mount, "_file_ok", lambda lens: True)
    # The lens has no file on disk, so the status route's recheck (FR-046.7) must see the same "file ok" the mount
    # does, or it unmounts the lens and the unmount callback disarms the watchlist.
    from miserver.services import jlens_store
    monkeypatch.setattr(jlens_store, "file_unchanged", lambda *a, **kw: (True, None))
    # The callbacks `main.lifespan` registers are process-global and never unregistered. Register them here so
    # every test runs against the production wiring, not against whatever an earlier test's lifespan left behind
    # (CI shard 3, e8c4d917: tests/unit/rules/test_selfcheck.py ran the lifespan first).
    jlens_watch_arming.register_runtime_hooks()
    from miserver.services.jlens_profile_service import wire as wire_jlens_profiles
    wire_jlens_profiles()
    timer = FakeTimer()
    monkeypatch.setattr(probe_cost, "_timer", timer)

    async def add_lens(decision="go", *, local=LOCAL):
        row = lens_row(decision, lens_id=LENS_ID, local=local)
        row.fitted_layers = list(FITTED)
        async with app_db() as session:
            session.add(row)
            await session.commit()
        return row

    async def add_watchlist(**kw):
        async with app_db() as session:
            return await jlens_watch_registry.import_entry(session, make_entry(model, loaded.tokenizer, host, **kw))

    async def arm(watchlist_id, **kw):
        kw.setdefault("executor", run_inline)
        async with app_db() as session:
            return await jlens_watch_arming.arm(session, watchlist_id, **kw)

    async def row(watchlist_id):
        async with app_db() as session:
            return await session.get(JLensWatchlist, watchlist_id)

    yield SimpleNamespace(db=app_db, model=model, loaded=loaded, host=host, timer=timer, add_lens=add_lens,
                          add_watchlist=add_watchlist, arm=arm, row=row)
    ProbeRuntimeState.reset_for_tests()
    jlens_mount.reset_for_tests()
    mfx.clear()


async def test_the_world_runs_with_the_lifespan_callbacks_wired(world):
    """Order-independence guard: the watchlist unmount callback `main.lifespan` registers is present in EVERY test of
    this module, so a test cannot pass in isolation only because no earlier test ran the lifespan."""
    from miserver.services import jlens_profile_service

    assert jlens_watch_arming.on_unmount in jlens_mount._ON_UNMOUNT
    assert jlens_profile_service._on_lens_changed in jlens_mount._ON_LENS_CHANGED


def nothing_hooked_or_placed():
    assert LayerReaders().handles() == {}
    assert JLensWatchState().armed() == []
    assert jlens_mount.placed_count(LENS_ID) == 0


# --- 4.8: one test per gate; the R1 lens binding ----------------------------------------------------------------


class TestEachGateRefusesAlone:
    async def test_the_happy_path_arms_hooks_and_places_the_watched_layers(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        result = await world.arm(wl.id)
        armed = result["armed"]
        assert armed.layers == (0, 1) and sorted(LayerReaders().handles()) == [0, 1]
        assert jlens_mount.placed_count(LENS_ID) == 2 and result["placed_now"] == [0, 1]
        assert JLensWatchState().get(wl.id) is armed
        row = await world.row(wl.id)
        assert row.armed is True and row.parity["passed"] is True and len(row.last_cost["lines"]) == 2
        assert armed.extra["lens_gate"] == "go" and armed.extra["ungated_override"] is False

    async def test_budget_advisory_refuses_from_the_stored_lines(self, world, monkeypatch):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        await world.arm(wl.id)
        async with world.db() as s:
            await jlens_watch_arming.disarm(s, wl.id)
        # The stored lines now cost more than the budget: refused BEFORE identity, parity or measurement.
        monkeypatch.setattr(settings, "PROBE_MAX_OVERHEAD_MS_PER_PASS", 0.001)
        calls = world.timer.calls
        with pytest.raises(WatchlistOverBudgetError) as refused:
            await world.arm(wl.id)
        d = refused.value.details
        assert (d["gate"], d["reason"], d["stage"], d["half"]) == ("budget", "jlens_over_budget", "advisory",
                                                                    "decode")
        assert world.timer.calls == calls  # nothing measured: the advisory gate ran first
        assert refused.value.next_tool == "miserver_disarm_watchlist"  # 047 13.1
        nothing_hooked_or_placed()

    async def test_budget_at_commit_refuses_naming_the_half(self, world, monkeypatch):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        monkeypatch.setattr(settings, "PROBE_MAX_PREFILL_MS_PER_1K", 0.0001)
        with pytest.raises(WatchlistOverBudgetError) as refused:
            await world.arm(wl.id)
        d = refused.value.details
        assert (d["gate"], d["reason"], d["stage"], d["half"]) == ("budget", "jlens_over_budget", "commit",
                                                                    "prefill")
        assert d["projected"]["prefill"] > 0
        assert refused.value.next_tool == "miserver_disarm_watchlist"  # 047 13.1
        nothing_hooked_or_placed()

    async def test_a_failed_measurement_names_the_capacity_measurement(self, world, monkeypatch):
        """047 13.1: a cost that could not be measured is not armed, and its hint is the capacity measurement."""
        await world.add_lens("go")
        wl = await world.add_watchlist()

        def boom(*a, **k):
            raise RuntimeError("measurement fixture failure")

        monkeypatch.setattr(jlens_watch_arming, "measure_cost", boom)
        with pytest.raises(WatchlistOverBudgetError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["reason"] == "measurement_failed"
        assert refused.value.next_tool == "miserver_measure_probe_capacity"
        nothing_hooked_or_placed()

    async def test_identity_not_mounted(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        jlens_mount.reset_for_tests()
        with pytest.raises(JLensNotMountedError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert LayerReaders().handles() == {} and JLensWatchState().armed() == []

    async def test_identity_local_digest_differs(self, world):
        await world.add_lens("go", local="7" * 64)
        wl = await world.add_watchlist()
        with pytest.raises(JLensIdentityMismatchError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert refused.value.details["changed"] == ["lens_local_sha256"]
        nothing_hooked_or_placed()

    async def test_identity_stale_lens(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        jlens_mount.get(LENS_ID).stale, jlens_mount.get(LENS_ID).stale_reason = True, "weights_committed"
        with pytest.raises(JLensLensStaleError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        nothing_hooked_or_placed()

    async def test_identity_engine_without_hooks(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        world.loaded.engine = "llama_cpp"
        with pytest.raises(JLensEngineUnsupportedError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        nothing_hooked_or_placed()

    async def test_identity_a_token_that_does_not_decode_names_its_concept_index(self, world):
        await world.add_lens("go")
        entry = make_entry(world.model, world.loaded.tokenizer, world.host)
        entry["scoring"]["concepts"][1]["token"] = " not-this-token"
        async with world.db() as s:
            wl = await jlens_watch_registry.import_entry(s, entry)
        with pytest.raises(WatchlistUnscorableError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert refused.value.details["concept_index"] == entry["scoring"]["concepts"][1]["concept_index"]
        nothing_hooked_or_placed()

    async def test_lens_gate_ungated_without_override(self, world):
        await world.add_lens(None)
        wl = await world.add_watchlist()
        with pytest.raises(JLensUngatedError) as refused:
            await world.arm(wl.id)
        d = refused.value.details
        assert d["gate"] == "lens_gate" and d["lens_id"] == LENS_ID and "override" in d["next"]
        nothing_hooked_or_placed()

    async def test_parity_refuses(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist(perturb_aggregated=0.5)
        with pytest.raises(WatchlistParityFailedError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "parity"
        nothing_hooked_or_placed()

    async def test_r1_the_lens_is_found_by_the_shipped_digest_not_the_local_one(self, world):
        """M52: the fixture's local and shipped digests differ; matching by the local one finds no lens."""
        assert SHIPPED != LOCAL
        await world.add_lens("go")
        wl = await world.add_watchlist()
        assert (wl.lens_sha256, wl.lens_local_sha256) == (SHIPPED, LOCAL)
        result = await world.arm(wl.id)
        assert result["armed"].lens_id == LENS_ID and result["armed"].lens_sha256 == SHIPPED

    async def test_the_model_changing_before_commit_refuses_model_changed(self, world, monkeypatch):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        pins = iter([("a",), ("b",)])
        monkeypatch.setattr("miserver.services.probe_arming.current_pin", lambda: next(pins))
        with pytest.raises(ProbeModelChangedError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "pin"
        nothing_hooked_or_placed()

    async def test_unknown_window_names_the_known_ones(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        with pytest.raises(ValidationError) as refused:
            await world.arm(wl.id, windows=["median"])
        assert "last_user" in refused.value.details["known"]
        nothing_hooked_or_placed()


# --- 4.9: the gate, the override and their carriage (BR-004 for `watch`) ------------------------------------------


class TestGateAndOverride:
    async def test_no_go_refuses_no_go(self, world):
        await world.add_lens("no_go")
        wl = await world.add_watchlist()
        with pytest.raises(JLensNoGoError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["lens_gate"] == "no_go"
        nothing_hooked_or_placed()

    async def test_go_at_larger_scale_arms_without_an_override(self, world):
        await world.add_lens("go_at_larger_scale")
        wl = await world.add_watchlist()
        armed = (await world.arm(wl.id))["armed"]
        assert armed.extra["lens_gate"] == "go_at_larger_scale" and armed.extra["ungated_override"] is False
        assert armed.extra["lens_gate_note"]
        async with world.db() as s:
            assert (await s.execute(select(JLensOverride))).scalars().all() == []

    async def test_the_operators_acknowledgement_records_the_override_and_it_is_carried(self, world):
        await world.add_lens(None)
        wl = await world.add_watchlist()
        with pytest.raises(JLensUngatedError):  # an acknowledgement without a reason is not one
            await world.arm(wl.id, acknowledge_ungated=True, reason="  ")
        armed = (await world.arm(wl.id, acknowledge_ungated=True, reason="pilot"))["armed"]
        assert armed.extra["lens_gate"] == "ungated" and armed.extra["ungated_override"] is True
        assert armed.extra["override_approval_id"].startswith("apr_")
        row = await world.row(wl.id)
        assert row.override_approval_id == armed.extra["override_approval_id"]

    async def test_a_second_arm_on_the_lens_reuses_the_standing_approval(self, world):
        await world.add_lens("no_go")
        first = await world.add_watchlist(name="a")
        second = await world.add_watchlist(name="b", layers=(2,))
        one = (await world.arm(first.id, acknowledge_ungated=True, reason="pilot"))["armed"]
        two = (await world.arm(second.id))["armed"]  # no acknowledgement needed: the override stands
        assert two.extra["override_approval_id"] == one.extra["override_approval_id"]
        async with world.db() as s:
            assert len((await s.execute(select(JLensOverride))).scalars().all()) == 1

    async def test_an_agents_approved_arm_records_the_override_with_its_approval(self, world):
        await world.add_lens(None)
        wl = await world.add_watchlist()
        actor = jlens_watch_arming.ArmActor(kind="agent", approval_id="apr_0123456789abcdef",
                                            requested_by="agent:bot")
        armed = (await world.arm(wl.id, actor=actor))["armed"]
        assert armed.extra["override_approval_id"] == "apr_0123456789abcdef"
        async with world.db() as s:
            (override,) = (await s.execute(select(JLensOverride))).scalars().all()
        assert (override.approval_id, override.requested_by, override.use_class) == (
            "apr_0123456789abcdef", "agent:bot", "watch")

    async def test_an_agent_without_approval_is_refused_not_overridden(self, world):
        await world.add_lens(None)
        wl = await world.add_watchlist()
        with pytest.raises(JLensUngatedError):
            await world.arm(wl.id, acknowledge_ungated=True, reason="x",
                            actor=jlens_watch_arming.ArmActor(kind="agent", requested_by="agent:bot"))
        nothing_hooked_or_placed()


class TestApprovalPredicate:
    @pytest.mark.parametrize("decision, override, waits", [
        ("go", False, False), ("go_at_larger_scale", False, False), ("no_go", False, True), (None, False, True),
        (None, True, False)])
    async def test_it_waits_only_on_a_blocking_lens_with_no_standing_override(self, world, decision, override,
                                                                               waits):
        lens = await world.add_lens(decision)
        wl = await world.add_watchlist()
        if override:
            async with world.db() as s:
                from miserver.services import jlens_gate

                await jlens_gate.record_override(s, await s.get(type(lens), lens.id), "watch", reason="r",
                                                 approval_id="apr_x", requested_by="operator")
        async with world.db() as s:
            assert await jlens_watch_arming.lens_blocking_without_watch_override(
                {"watchlist_id": wl.id}, s) is waits


# --- 4.10: placement counts ----------------------------------------------------------------------------------------


class TestLazyPlacement:
    async def test_two_then_a_third_then_release_all(self, world):
        await world.add_lens("go")
        a = await world.add_watchlist(name="a", layers=(0, 1))
        b = await world.add_watchlist(name="b", layers=(1, 2))
        assert (await world.arm(a.id))["placed_now"] == [0, 1]
        assert jlens_mount.placed_count(LENS_ID) == 2
        assert (await world.arm(b.id))["placed_now"] == [2]
        assert jlens_mount.placed_count(LENS_ID) == 3
        async with world.db() as s:
            await jlens_watch_arming.disarm(s, a.id)
        assert jlens_mount.placed_count(LENS_ID) == 2  # layer 1 still held by b
        async with world.db() as s:
            await jlens_watch_arming.disarm(s, b.id)
        assert jlens_mount.placed_count(LENS_ID) == 0 and LayerReaders().handles() == {}
        assert (await world.row(a.id)).armed is False and (await world.row(a.id)).disarmed_reason == "operator"

    async def test_a_room_refusal_places_nothing_for_that_arm(self, world, monkeypatch):
        from miserver.services import card_room

        await world.add_lens("go")
        a = await world.add_watchlist(name="a", layers=(0,))
        b = await world.add_watchlist(name="b", layers=(1, 2))
        await world.arm(a.id)
        monkeypatch.setattr(jlens_mount, "_layer_device", lambda model, layer: torch.device("cuda", 0))

        def no_room(model, device, mb, what, **kw):
            raise InsufficientMemoryError("no room", details={"gpu_uuid": "GPU-fixture"})

        monkeypatch.setattr(card_room, "refuse_without_room", no_room)
        with pytest.raises(InsufficientMemoryError):
            await world.arm(b.id)
        assert sorted(jlens_mount.get(LENS_ID).placed) == [0]
        assert JLensWatchState().get(b.id) is None and sorted(LayerReaders().handles()) == [0]
        assert (await world.row(b.id)).armed is False


# --- 4.11: parity at the vectors' own tolerance --------------------------------------------------------------------


class TestParity:
    async def test_perturbed_aggregated_is_refused_naming_the_worst(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist(perturb_aggregated=0.01, tolerance=1e-3)
        with pytest.raises(WatchlistParityFailedError) as refused:
            await world.arm(wl.id)
        worst = refused.value.details["worst"]
        assert (worst["prompt_index"], worst["concept_index"]) == (1, 2)
        assert worst["diff"] == pytest.approx(0.01, abs=1e-4)
        assert (await world.row(wl.id)).parity["passed"] is False  # the report is kept

    async def test_within_tolerance_arms_and_stores_the_report(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist(perturb_aggregated=0.0005, tolerance=1e-3)
        await world.arm(wl.id)
        report = (await world.row(wl.id)).parity
        assert report["passed"] and report["n_compared"] == 2 and report["per_position_diverged"] == []
        assert (report["tolerance_rule"], report["served_dtype"]) == ("fixture", "float32")
        assert report["tolerance_measured_difference"] == pytest.approx(1e-6)
        concept = report["vectors"][0]["concepts"][0]
        assert concept["per_position_max_diff"] is not None and concept["per_position_max_diff"] < 1e-4

    async def test_only_per_position_perturbed_arms_and_reports_the_divergence(self, world):
        """M14: a per-position gate would refuse this one."""
        await world.add_lens("go")
        wl = await world.add_watchlist(perturb_per_position=0.5, tolerance=1e-3)
        await world.arm(wl.id)
        report = (await world.row(wl.id)).parity
        assert report["passed"] is True
        assert len(report["per_position_diverged"]) == len(PROMPTS) * len(CONCEPTS)
        assert all(d["per_position_max_diff"] == pytest.approx(0.5, abs=1e-4) for d in report["per_position_diverged"])

    async def test_a_model_with_an_unembedding_bias_scores_by_the_contract_formula(self, world):
        """ENH-018 049 (FR-049.18, F-16, M14): the definition states `unembedding_bias: "excluded"`. On a model whose
        output layer carries a non-zero bias (different per token, so it does not cancel against the controls' mean)
        the armed score equals the bias-free formula: parity passes at a tight tolerance and the armed watchlist
        scores like `expected_scores`. Re-adding the bias rows fails the parity here."""
        from miserver.services import jlens_watch_registry as registry

        assert registry.DEFINITIONS[registry.REFERENCE_DEFINITION_ID].unembedding_bias == "excluded"
        out = world.model.get_output_embeddings()
        n_vocab = out.weight.shape[0]
        out.bias = torch.nn.Parameter(torch.linspace(-3.0, 5.0, n_vocab))
        await world.add_lens("go")
        wl = await world.add_watchlist(tolerance=1e-4)
        armed = (await world.arm(wl.id))["armed"]
        report = (await world.row(wl.id)).parity
        assert report["passed"] is True
        assert not hasattr(armed, "b_rows")

    async def test_the_watchlist_arm_calls_the_parity_rule(self, world, monkeypatch):
        """ENH-018 049 (FR-049.21): the arm takes its tolerance (kind `watchlist`, no floor) and each concept's
        verdict from `parity_rule`; inlining either comparison fails the counts. The report names the rule and
        counts the verdicts within tolerance of each concept's bar (FR-049.22)."""
        from miserver.services import parity_rule

        calls: dict[str, list] = {"passes": [], "gate": []}
        real_passes, real_gate = parity_rule.passes, parity_rule.gate_tolerance
        monkeypatch.setattr(parity_rule, "passes",
                            lambda w, t: calls["passes"].append((w, t)) or real_passes(w, t))
        monkeypatch.setattr(parity_rule, "gate_tolerance",
                            lambda kind, doc, **kw: calls["gate"].append((kind, doc, kw)) or real_gate(kind, doc, **kw))
        await world.add_lens("go")
        wl = await world.add_watchlist(tolerance=1e-3)
        await world.arm(wl.id)
        report = (await world.row(wl.id)).parity
        assert calls["gate"] == [("watchlist", 1e-3, {})]
        assert len(calls["passes"]) == report["n_compared"] * len(CONCEPTS)
        assert all(t == 1e-3 for _w, t in calls["passes"])
        assert report["parity_rule"] == "miserver.parity-rule/1"
        assert isinstance(report["verdicts_within_tolerance"], int)

    async def test_verdicts_within_tolerance_is_an_exact_count(self, world):
        """049-C review F3: bars set so exactly two expected scores lie within the tolerance of their concept's bar
        (one on it, one half a tolerance off); every other bar is out of reach. The report counts exactly 2."""
        from miserver.services import jlens_watch_registry

        tol = 1e-4
        await world.add_lens("go")
        entry = make_entry(world.model, world.loaded.tokenizer, world.host, tolerance=tol)
        sc = entry["scoring"]
        agg = {(v["prompt_index"], e["concept_index"]): e["aggregated"]
               for v in sc["test_vectors"]["vectors"] for e in v["expected"]}
        bars = {1: agg[(0, 1)], 2: agg[(1, 2)] + tol / 2, 0: 1e9}
        for concept in sc["concepts"]:
            concept["threshold"] = bars[concept["concept_index"]]
        # The other prompt's scores are far from those bars, so the count is exact by construction.
        assert abs(agg[(1, 1)] - bars[1]) > tol and abs(agg[(0, 2)] - bars[2]) > tol
        async with world.db() as session:
            wl = await jlens_watch_registry.import_entry(session, entry)
        await world.arm(wl.id)
        assert (await world.row(wl.id)).parity["verdicts_within_tolerance"] == 2

    async def test_max_aggregation_is_compared_as_max(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist(aggregation="max")
        armed = (await world.arm(wl.id))["armed"]
        assert armed.window_aggregation == "max"


# --- 4.12: windows -------------------------------------------------------------------------------------------------


class TestWindows:
    async def test_default_windows(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        armed = (await world.arm(wl.id))["armed"]
        assert armed.windows == DEFAULT_WINDOWS == ("all", "prompt", "response")
        assert (await world.row(wl.id)).armed_windows == ["all", "prompt", "response"]

    async def test_last_user_alone(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        armed = (await world.arm(wl.id, windows=["last_user"]))["armed"]
        assert armed.windows == ("last_user",)

    async def test_windows_other_than_the_calibration_scope_are_provisional(self, world):
        """M15: with scope `all`, `prompt` and `response` are uncalibrated and `all` is not."""
        await world.add_lens("go")
        wl = await world.add_watchlist(scope="all")
        armed = (await world.arm(wl.id))["armed"]
        assert armed.extra["uncalibrated_windows"] == ["prompt", "response"]


# --- disarm and delete ---------------------------------------------------------------------------------------------


class TestDelete:
    async def test_delete_is_refused_while_armed_then_allowed(self, world):
        await world.add_lens("go")
        wl = await world.add_watchlist()
        await world.arm(wl.id)
        async with world.db() as s:
            with pytest.raises(JLensInUseError):
                await jlens_watch_arming.delete(s, wl.id)
        async with world.db() as s:
            await jlens_watch_arming.disarm(s, wl.id)
        async with world.db() as s:
            assert await jlens_watch_arming.delete(s, wl.id) == 0
        assert await world.row(wl.id) is None


# --- 4.13: the shared budget sees every reader ---------------------------------------------------------------------


async def test_a_probe_that_fits_alone_is_refused_after_a_watchlist_uses_the_budget(world, test_session, monkeypatch):
    """FR-047.14: decode budget 0.25 × 0.9 = 0.225. The watchlist costs 2 × (0.09 own + 0.01 fixed) = 0.20; the
    probe 0.01 own + 0.02 fixed = 0.03, which fits alone, and is refused beside the watchlist. Both status routes show
    the projection the refusal was admitted against."""
    from miserver.api.dependencies import get_inference_service
    from tests.support.jlens_mount_fixtures import RecordingInference
    from tests.unit.batch_fixtures import app_with_db, client_for
    from tests.unit.services.test_probe_arming import TinyModel, definition, forward_at, loaded
    from miserver.services.probe_arming import ProbeArmingService
    from miserver.services.probe_cost import ProbeCost
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.services.probe_service import ProbeService

    monkeypatch.setattr(settings, "PROBE_MAX_OVERHEAD_MS_PER_PASS", 0.25)
    monkeypatch.setattr(settings, "PROBE_MAX_PREFILL_MS_PER_1K", 0.5)
    monkeypatch.setattr(settings, "PROBE_BUDGET_HEADROOM", 0.9)
    world.timer.one, world.timer.two = 0.10, 0.19  # own 0.09, fixed 0.01 per layer and half
    await world.add_lens("go")
    wl = await world.add_watchlist()
    await world.arm(wl.id)
    watch_only = ProbeRuntimeState().projected_cost()
    assert watch_only["decode"] == pytest.approx(0.20)

    monkeypatch.setattr(probe_cost, "measure", lambda armed, **kw: ProbeCost(
        decode_ms=0.01, prefill_ms_per_1k=0.01, layer_fixed_ms=0.02, layer_fixed_prefill_ms_per_1k=0.02,
        layer=armed.layer, device="cpu", k=1, measured_at="t"))
    assert probe_cost.project([probe_cost.measure(SimpleNamespace(layer=11))])["decode"] <= 0.225  # fits alone
    repo = ProbeRepository(test_session)
    probe = await ProbeService(repo).import_definition(definition())
    with pytest.raises(ProbeBudgetError) as refused:
        await ProbeArmingService(repo, ProbeRuntimeState()).arm(
            probe, executor=run_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
    assert refused.value.details["projected"]["decode"] == pytest.approx(0.23)
    assert ProbeRuntimeState().get(probe.id) is None

    app = app_with_db(world.db, {get_inference_service: lambda: RecordingInference()})
    async with client_for(app) as c:
        probes = (await c.get("/api/probes/status")).json()["data"]
        jlens = (await c.get("/api/jlens/status")).json()["data"]
    for projected in (probes["projected"], jlens["admission"]["projected"]):
        assert projected["decode"] == pytest.approx(watch_only["decode"])
        assert projected["prefill"] == pytest.approx(watch_only["prefill"])
    assert jlens["admission"]["budget"] == {"decode_ms_per_pass": 0.25, "prefill_ms_per_1k": 0.5, "headroom": 0.9}
    assert global_limits().budget() == jlens["admission"]["budget"]


def test_the_entry_fixture_is_built_independently():
    """FTID §8.1: concept ids are not their indices nor their list positions; controls are not adjacent."""
    ids = [t for t, _ in CONCEPTS]
    assert [ci for _, ci in CONCEPTS] != sorted(ci for _, ci in CONCEPTS)
    assert all(t != ci for t, ci in CONCEPTS) and abs(CONTROLS[0] - CONTROLS[1]) > 1
    assert not set(ids) & set(CONTROLS)
    assert copy.deepcopy(CONCEPTS) == CONCEPTS


# --- P8 independent review (2026-12-10): lines no test caught (record 047_review_2026-12-10.md) -------------------


class TestReviewSurvivors:
    """Each test pins a line whose mutation survived the builder's suite (R047-2 .. R047-6)."""

    async def test_an_identity_check_that_is_not_a_match_refuses(self, world):
        # R047-2 (X9): `identity_check not in ADMITTED_IDENTITY_CHECKS` -> `if False:` survived.
        await world.add_lens("go")
        wl = await world.add_watchlist()
        jlens_mount.get(LENS_ID).fact = jlens_stale.fact_now({"result": "mismatch"})
        with pytest.raises(JLensIdentityMismatchError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert refused.value.details["identity_check"] == "mismatch"
        nothing_hooked_or_placed()

    async def test_a_layer_the_mounted_lens_has_not_fitted_refuses(self, world):
        # R047-3 (X10): `if unfitted:` -> `if False:` survived.
        await world.add_lens("go")
        wl = await world.add_watchlist(layers=(1, 0))
        jlens_mount.get(LENS_ID).fitted = [0]
        with pytest.raises(WatchlistUnscorableError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert refused.value.details["layers"] == [1]
        nothing_hooked_or_placed()

    async def test_a_control_that_does_not_decode_names_its_control_index(self, world):
        # R047-4 (X15): the control-set decode check -> `if False:` survived (only concepts were tested).
        await world.add_lens("go")
        entry = make_entry(world.model, world.loaded.tokenizer, world.host)
        entry["scoring"]["control_set"]["tokens"][1] = " not-this-token"
        async with world.db() as s:
            wl = await jlens_watch_registry.import_entry(s, entry)
        with pytest.raises(WatchlistUnscorableError) as refused:
            await world.arm(wl.id)
        assert refused.value.details["gate"] == "identity"
        assert refused.value.details["control_index"] == 1
        nothing_hooked_or_placed()

    async def test_a_failure_after_placement_releases_the_layers_it_placed(self, world, monkeypatch):
        # R047-5 (X12): the commit's rollback without `release_layers` survived: a failed arm kept its layers.
        await world.add_lens("go")
        wl = await world.add_watchlist(layers=(0, 1))

        def boom(self, armed, model):
            raise RuntimeError("hook install failed")

        monkeypatch.setattr(JLensWatchState, "arm", boom)
        with pytest.raises(RuntimeError):
            await world.arm(wl.id)
        nothing_hooked_or_placed()
        assert (await world.row(wl.id)).armed is False

    async def test_delete_takes_the_watchlists_events_and_counts_them(self, world):
        # R047-6 (X3): deleting the events -> removed survived (SQLite runs no FK cascade; the count was untested).
        from miserver.db.models.jlens_watchlist import JLensWatchEvent
        from datetime import datetime, timezone

        wl = await world.add_watchlist()
        other = await world.add_watchlist(name="other")
        async with world.db() as s:
            for i, wid in enumerate((wl.id, wl.id, other.id)):
                s.add(JLensWatchEvent(watchlist_id=wid, result={"kind": "jlens"}, result_id=f"r-{i}",
                                      event_time=datetime.now(timezone.utc), window="all", outcome="completed"))
            await s.commit()
        async with world.db() as s:
            assert await jlens_watch_arming.delete(s, wl.id) == 2
        async with world.db() as s:
            left = (await s.execute(select(JLensWatchEvent.watchlist_id))).scalars().all()
        assert left == [other.id]
