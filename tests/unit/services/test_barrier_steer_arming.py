"""056 FTASKS 3.1–3.8, 5.6/5.6a/5.7 (FR-056.4–.10, .40–.41): the arming service.

Gates walked in FR-056.5's order, each refusal leaving no row and no hook; arm, re-arm at another α (one row, two
events), the same α idempotent; the unwind on a forced install failure; disarm; independence from the monitor arm; the
cost recorded with its device; the scope rule (D28) and the comparison window.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from miserver.core.config import settings
from miserver.services import barrier_steer_arming as arming
from miserver.services import resident_identity
from tests.unit.barrier_steer_fixtures import activate_scope, arm_rows, definition, make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID = "pr_barrier0001"
#: The module's own layer-device seam, before the rig fixture replaces it (4.9b uses the real one).
_REAL_LAYER_DEVICE = arming._layer_device
_REAL_MEASURE_COST = arming._measure_cost
_REAL_COMPOSITION = arming._composition


async def _arm(rig, probe_id=PID, alpha=0.1, by="operator"):  # noqa: ANN001, ANN202
    async with rig.db() as session:
        return await arming.arm(session, probe_id, alpha, by=by, decided_by="operator")


async def _check(rig, probe_id=PID, alpha=0.1):  # noqa: ANN001, ANN202
    async with rig.db() as session:
        return await arming.check(session, probe_id, alpha)


# ── the gate walk (FR-056.5; NCs M26–M30, M29a) ─────────────────────────────────────────────────────────────────


async def _incumbent(rig, **defn):  # noqa: ANN001, ANN003, ANN202
    await make_probe(rig.db, "pr_incumbent01", **defn)
    await _arm(rig, "pr_incumbent01")


WALK = [
    ("disabled", "BARRIER_STEER_DISABLED"),
    ("scope_undefined", "BARRIER_STEER_SCOPE_UNDEFINED"),
    ("alpha_outside_range", "BARRIER_STEER_ALPHA_OUT_OF_RANGE"),
    ("alpha_above_one", "BARRIER_STEER_ALPHA_OUT_OF_RANGE"),
    ("engine", "ENGINE_UNSUPPORTED"),
    ("identity", "MODEL_MISMATCH"),
    ("not_steerable", "BARRIER_STEER_NOT_STEERABLE"),
    ("not_steerable_flag", "BARRIER_STEER_NOT_STEERABLE"),
    ("acceptance_missing", "BARRIER_STEER_ACCEPTANCE_MISSING"),
    ("acceptance_absent_from_block", "BARRIER_STEER_ACCEPTANCE_MISSING"),
    ("acceptance_stale", "BARRIER_STEER_ACCEPTANCE_STALE"),
    ("parity_missing", "BARRIER_STEER_PARITY_REQUIRED"),
    ("parity_old_epoch", "BARRIER_STEER_PARITY_REQUIRED"),
    ("steer_parity_file", "BARRIER_STEER_PARITY_REQUIRED"),
    ("steer_parity_not_run", "BARRIER_STEER_PARITY_REQUIRED"),
    ("steer_parity_failed", "BARRIER_STEER_PARITY_REQUIRED"),
    ("composition", "BARRIER_STEER_COMPOSITION_MISMATCH"),
    ("limit_armed", "BARRIER_STEER_LIMIT"),
    ("limit_constraints", "BARRIER_STEER_LIMIT"),
]


#: 056 11.1 (FR-056.46): the tool each refusal names, as `exc.next_tool` (the envelope's `error.next`) AND
#: `details.next`. `identity` is probe arming's own refusal (not this feature's hint).
WALK_NEXT = {
    "disabled": "miserver_set_environment",
    "scope_undefined": None,
    "alpha_outside_range": "miserver_arm_barrier_steering",
    "alpha_above_one": "miserver_arm_barrier_steering",
    "engine": "miserver_load_model",
    "not_steerable": "miserver_arm_probe",
    "not_steerable_flag": "miserver_arm_probe",
    "acceptance_missing": "start_barrier_acceptance",
    "acceptance_absent_from_block": "start_barrier_acceptance",
    "acceptance_stale": "start_barrier_acceptance",
    "parity_missing": "miserver_probe_parity",
    "parity_old_epoch": "miserver_probe_parity",
    "steer_parity_file": "miserver_upload_probe_weights",
    "steer_parity_not_run": "miserver_probe_parity",
    "steer_parity_failed": None,
    "composition": "miserver_barrier_steering_status",
    "limit_armed": "miserver_disarm_barrier_steering",
    "limit_constraints": "miserver_disarm_barrier_steering",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "code"), WALK, ids=[c for c, _ in WALK])
async def test_each_gate_refuses_with_its_code_and_leaves_nothing(rig, monkeypatch, case, code):  # noqa: F811
    from types import SimpleNamespace

    alpha = 0.1
    probe_kwargs: dict = {}
    if case == "disabled":
        monkeypatch.setattr(settings, "BARRIER_STEERING_ENABLED", False)
    elif case == "scope_undefined":
        monkeypatch.setattr(arming, "SCOPE_ENFORCED", False)
    elif case == "alpha_outside_range":
        alpha = 0.9  # inside (0, 1], outside [0.01, 0.5]
    elif case == "alpha_above_one":
        alpha = 1.5
        probe_kwargs["alpha_range"] = (0.01, 2.0)  # PD-056-T10: (0, 1] holds even inside a definition's range
    elif case == "engine":
        monkeypatch.setattr(arming, "_current_loaded", lambda: SimpleNamespace(supports_hooks=False, engine="llama.cpp"))
    elif case == "identity":
        from miserver.core.errors import MiServerError
        from miserver.services import probe_arming

        class _Mismatch(MiServerError):
            code = "MODEL_MISMATCH"

        monkeypatch.setattr(probe_arming, "identity_refusal", lambda probe, identity: _Mismatch("another model"))
    elif case == "not_steerable":
        probe_kwargs.update(architecture="mlp", steerable=False)
    elif case == "not_steerable_flag":  # a barrier_mlp whose definition does not declare `steerable`
        probe_kwargs.update(steerable=False)
    elif case == "acceptance_missing":
        probe_kwargs["steering"] = None
    elif case == "acceptance_absent_from_block":  # a steering block with no acceptance record
        block = definition()["steering"]
        block.pop("acceptance")
        probe_kwargs["steering"] = block
    elif case == "acceptance_stale":
        probe_kwargs["sha"] = "f" * 64
    elif case == "parity_missing":
        probe_kwargs["parity"] = None
    elif case == "parity_old_epoch":
        probe_kwargs["parity"] = {"passed": True, "base_epoch": resident_identity.base_epoch() - 1}
    elif case in STEER_PARITY_PARTS:
        probe_kwargs.update(_steer_row(case))
    elif case == "composition":
        await _incumbent(rig, kappa=50.0)
    elif case == "limit_armed":
        await _incumbent(rig, layer=1)
        monkeypatch.setattr(settings, "BARRIER_STEER_MAX_ARMED", 1)
    elif case == "limit_constraints":
        await _incumbent(rig)
        monkeypatch.setattr(settings, "BARRIER_STEER_MAX_CONSTRAINTS", 3)
    await make_probe(rig.db, PID, **probe_kwargs)
    handles_before, rows_before = rig.runtime.handles, len(await arm_rows(rig.db))
    with pytest.raises(Exception) as caught:
        await _arm(rig, alpha=alpha)
    assert getattr(caught.value, "code", None) == code, caught.value
    details = caught.value.details or {}
    if code.startswith("BARRIER_STEER"):
        assert details.get("fix") and "next" in details
    if case in WALK_NEXT:
        want = WALK_NEXT[case]
        assert (caught.value.next_tool, details.get("next")) == (want, want), (case, caught.value.next_tool, details)
    assert rig.runtime.handles == handles_before
    assert len(await arm_rows(rig.db)) == rows_before
    assert not arming.is_armed_to_steer(PID)


#: Gate 8's steering half (amendment 2026-12-28): the probe row, then the refusal's `part`, `reason` and `next`.
STEER_PARITY_PARTS = {
    "steer_parity_file": ({"steer_parity_state": "awaiting_sidecar"},
                          {"part": "steer_parity_file", "next": "miserver_upload_probe_weights",
                           "route": f"PUT /api/probes/{PID}/weights?file=steer_parity", "bytes": 10,
                           "steer_parity_state": "awaiting_sidecar"}),
    "steer_parity_not_run": ({"parity": {"passed": True, "base_epoch": "EPOCH"}},
                             {"part": "steer_parity", "reason": "not_run", "next": "miserver_probe_parity"}),
    "steer_parity_failed": ({"parity": {"passed": True, "base_epoch": "EPOCH",
                                        "steer_parity": {"passed": False, "sha256": "c" * 64, "cases": 8,
                                                         "mismatched": [3], "max_abs_err": 0.25}}},
                            {"part": "steer_parity", "reason": "failed", "next": None, "cases": 8,
                             "mismatched": [3], "max_abs_err": 0.25}),
    "steer_parity_other_sidecar": ({"parity": {"passed": True, "base_epoch": "EPOCH",
                                               "steer_parity": {"passed": True, "sha256": "d" * 64, "cases": 8}}},
                                   {"part": "steer_parity", "reason": "not_run", "next": "miserver_probe_parity"}),
}


def _steer_row(case: str) -> dict:
    """The case's probe row, its parity record stamped at the CURRENT base epoch (read when the test runs)."""
    row = dict(STEER_PARITY_PARTS[case][0])
    if isinstance(row.get("parity"), dict):
        row["parity"] = {**row["parity"], "base_epoch": resident_identity.base_epoch()}
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(STEER_PARITY_PARTS))
async def test_gate_8_says_which_part_failed_and_the_next_step(rig, case):  # noqa: F811
    """Amendment 2026-12-28: a steerable barrier arms only with its sidecar stored AND its cases reproduced by the
    served rule, for the sidecar the definition names. Each refusal names its part and the next step."""
    want = STEER_PARITY_PARTS[case][1]
    await make_probe(rig.db, PID, **_steer_row(case))
    with pytest.raises(Exception) as caught:
        await _check(rig)
    assert caught.value.code == "BARRIER_STEER_PARITY_REQUIRED"
    details = caught.value.details or {}
    assert {k: details.get(k) for k in want} == want
    assert details.get("fix")
    # The preview (the UI's dialog, MCP's describe) answers the same refusal, never raises.
    async with rig.db() as session:
        preview = await arming.preview(session, PID, 0.1)
    assert (preview.get("refusal") or {}).get("code") == "BARRIER_STEER_PARITY_REQUIRED", preview


@pytest.mark.asyncio
async def test_scoring_parity_is_checked_before_the_steering_cases(rig):  # noqa: F811
    """Gate 8's order: the sidecar's bytes, then the scoring parity, then the steering cases."""
    await make_probe(rig.db, PID, parity={"passed": False, "base_epoch": resident_identity.base_epoch(),
                                          "steer_parity": {"passed": False, "sha256": "c" * 64}})
    with pytest.raises(Exception) as caught:
        await _check(rig)
    assert (caught.value.details or {}).get("part") == "scoring"
    await make_probe(rig.db, "pr_barrier0002", steer_parity_state="awaiting_sidecar", parity=None)
    with pytest.raises(Exception) as caught:
        await _check(rig, "pr_barrier0002")
    assert (caught.value.details or {}).get("part") == "steer_parity_file"


@pytest.mark.asyncio
async def test_a_barrier_naming_no_sidecar_needs_only_scoring_parity(rig):  # noqa: F811
    """A steering block without `parity_file` (a pre-070-14 export the v2 mirror would refuse today, kept for the
    rows already stored) arms on its scoring parity alone: the steering half has nothing to check."""
    block = definition()["steering"]
    block.pop("parity_file")
    await make_probe(rig.db, PID, steering=block, steer_parity_state=None,
                     parity={"passed": True, "base_epoch": resident_identity.base_epoch()})
    plan = await _check(rig)
    assert plan.probe.id == PID


@pytest.mark.asyncio
async def test_the_gates_run_in_fr_056_5_order(rig, monkeypatch):  # noqa: F811
    """Two gates failing at once: the earlier one answers (disabled before everything; stale before parity)."""
    await make_probe(rig.db, PID, sha="f" * 64, parity=None)
    with pytest.raises(Exception) as caught:
        await _check(rig)
    assert caught.value.code == "BARRIER_STEER_ACCEPTANCE_STALE"
    monkeypatch.setattr(settings, "BARRIER_STEERING_ENABLED", False)
    with pytest.raises(Exception) as caught:
        await _check(rig)
    assert caught.value.code == "BARRIER_STEER_DISABLED"


@pytest.mark.asyncio
async def test_a_passing_probe_arms_one_row_one_hook(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    outcome = await _arm(rig)
    assert outcome["changed"] is True and outcome["state"] == "armed" and outcome["alpha"] == 0.1
    assert rig.runtime.handles == 1 and rig.runtime.calls == [("install", 2)]
    assert rig.inference.holds == 1  # under hold_admission (FR-056.8)
    (row,) = await arm_rows(rig.db)
    assert (row.state, row.alpha, row.layer, row.merge_rule, row.armed_by, row.decided_by) == (
        "armed", 0.1, 2, "lse", "operator", "operator")
    assert row.head_sha256 == "a" * 64 and row.base_epoch == resident_identity.base_epoch()
    assert row.model_identity["hf_id"] == "org/model"
    # FTASKS 3.8 (FR-056.41): both figures and the device label on the row
    assert row.cost["ms_b1"] > 0 and row.cost["ms_bn"] > 0 and row.cost["device_uuid"] == "cpu"


@pytest.mark.asyncio
async def test_default_alpha_is_the_recommended_one(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    async with rig.db() as session:
        outcome = await arming.arm(session, PID, None, by="operator")
    assert outcome["alpha"] == 0.1


@pytest.mark.asyncio
async def test_alpha_change_is_a_rearm_and_same_alpha_is_idempotent(rig):  # noqa: F811
    """FTASKS 3.5 (FR-056.9): 0.1 then 0.05 → one row α 0.05, two events; a third arm at 0.05 changes nothing."""
    await make_probe(rig.db, PID)
    await _arm(rig, alpha=0.1)
    await _arm(rig, alpha=0.05)
    third = await _arm(rig, alpha=0.05)
    assert third["changed"] is False
    (row,) = await arm_rows(rig.db)
    assert row.alpha == 0.05
    armed = [e for e in arming.EVENTS if e["action"] == "armed" and e["probe_id"] == PID]
    assert len(armed) == 2 and armed[1]["old_alpha"] == 0.1
    assert rig.runtime.calls == [("install", 2), ("rebuild", 2)]


@pytest.mark.asyncio
async def test_composed_alpha_is_the_smallest(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await make_probe(rig.db, "pr_second00001")
    await _arm(rig, alpha=0.2)
    await _arm(rig, "pr_second00001", alpha=0.05)
    assert rig.runtime.composition(2).alpha == 0.05
    assert rig.runtime.composition(2).ids == (PID, "pr_second00001")
    # The plan the confirm dialog renders composes the same way (NC M34).
    assert (await _check(rig, PID, 0.3)).alpha_composed == 0.05


@pytest.mark.asyncio
async def test_a_forced_install_failure_leaves_no_row_no_handle_and_the_previous_composition(rig):  # noqa: F811
    """FTASKS 3.4 (FR-056.8, NC M32)."""
    await make_probe(rig.db, "pr_incumbent01")
    await _arm(rig, "pr_incumbent01", alpha=0.2)
    before = rig.runtime.composition(2)
    await make_probe(rig.db, PID)

    real_row = arming._row

    async def _boom(session, probe_id):  # noqa: ANN001, ANN202
        raise RuntimeError("row write failed")

    # the install succeeds, the row write after it fails: the unwind must restore the incumbent composition
    arming._row = _boom
    try:
        with pytest.raises(RuntimeError):
            await _arm(rig, alpha=0.1)
    finally:
        arming._row = real_row
    assert not arming.is_armed_to_steer(PID)
    assert rig.runtime.composition(2).ids == before.ids == ("pr_incumbent01",)
    assert [r.probe_id for r in await arm_rows(rig.db)] == ["pr_incumbent01"]


@pytest.mark.asyncio
async def test_a_failed_first_install_leaves_no_handle(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    rig.runtime.fail_install = True
    with pytest.raises(RuntimeError):
        await _arm(rig)
    assert rig.runtime.handles == 0 and await arm_rows(rig.db) == [] and not arming.is_armed_to_steer(PID)


@pytest.mark.asyncio
async def test_disarm_removes_the_hook_and_an_unarmed_disarm_changes_nothing(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    async with rig.db() as session:
        first = await arming.disarm(session, PID, "operator")
        second = await arming.disarm(session, PID, "operator")
    assert first["changed"] is True and first["state"] == "disarmed" and first["reason"] == "operator"
    assert second["changed"] is False
    assert rig.runtime.handles == 0
    (row,) = await arm_rows(rig.db)
    assert (row.state, row.disarm_reason) == ("disarmed", "operator")


@pytest.mark.asyncio
async def test_steering_arm_is_independent_of_the_monitor_arm(rig):  # noqa: F811
    """FTASKS 3.6 (FR-056.10): the monitor flag is untouched both ways."""
    from miserver.db.models.probe import Probe

    await make_probe(rig.db, PID, armed=True)
    await _arm(rig)
    async with rig.db() as session:
        assert (await session.get(Probe, PID)).armed is True
        await arming.disarm(session, PID, "operator")
        assert (await session.get(Probe, PID)).armed is True
    await make_probe(rig.db, "pr_unmonitored", armed=False)
    await _arm(rig, "pr_unmonitored")
    async with rig.db() as session:
        assert (await session.get(Probe, "pr_unmonitored")).armed is False
    assert arming.is_armed_to_steer("pr_unmonitored")


# ── scope (FR-056.40/.40a/.40b; NCs M46b, the barrier_ids read, the expiry check) ──────────────────────────────


@pytest.mark.asyncio
async def test_a_barrier_the_active_profile_does_not_name_is_not_in_scope(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    await activate_scope(rig.db, [])
    assert arming.in_scope(object()) is False and arming.in_scope(object(), PID) is False
    assert arming.scoped_probe_ids(object()) == frozenset()


@pytest.mark.asyncio
async def test_a_barrier_the_active_profile_names_is_in_scope(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    await activate_scope(rig.db, [PID])
    assert arming.in_scope(object()) is True and arming.in_scope(object(), PID) is True
    assert arming.scoped_probe_ids(object()) == frozenset({PID})


@pytest.mark.asyncio
async def test_only_the_named_barrier_is_in_scope(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await make_probe(rig.db, "pr_other000001", layer=1)
    await _arm(rig)
    await _arm(rig, "pr_other000001")
    await activate_scope(rig.db, ["pr_other000001"])
    assert arming.scoped_probe_ids(object()) == frozenset({"pr_other000001"})
    assert arming.in_scope(object(), PID) is False


@pytest.mark.asyncio
async def test_a_request_body_profile_never_changes_scope(rig):  # noqa: F811
    """D28: a body `profile` naming a profile that lists X, while the active profile does not → not in scope."""
    from types import SimpleNamespace

    from miserver.db.models.profile import Profile

    await make_probe(rig.db, PID)
    await _arm(rig)
    async with rig.db() as session:
        session.add(Profile(id="prof_inactive", name="lists-x", steering={}, is_active=False, barrier_ids=[PID]))
        await session.commit()
    await activate_scope(rig.db, [])
    request = SimpleNamespace(profile="lists-x", body={"profile": "lists-x"})
    assert arming.in_scope(request) is False


@pytest.mark.asyncio
async def test_no_active_profile_is_fail_closed(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    await arming.refresh_scope_now()
    assert arming.active_scope() is None and arming.in_scope(object()) is False


@pytest.mark.asyncio
async def test_the_comparison_window_takes_everything_out_of_scope_until_it_lapses(rig, monkeypatch):  # noqa: F811
    """FTASKS 5.7 (FR-056.40a): in force → out of scope with the label; after the end time → in scope, no write."""
    await make_probe(rig.db, PID)
    await _arm(rig)
    await activate_scope(rig.db, [PID])
    now = datetime.now(UTC)
    monkeypatch.setattr(settings, "BARRIER_STEER_COMPARISON_UNTIL", now + timedelta(hours=1))
    monkeypatch.setattr(settings, "BARRIER_STEER_COMPARISON_LABEL", "eval-7")
    assert arming.in_scope(object(), now=now) is False
    assert arming.comparison_label(now) == "eval-7"
    later = now + timedelta(hours=2)
    assert arming.in_scope(object(), now=later) is True
    assert arming.comparison_label(later) is None


@pytest.mark.asyncio
async def test_status_reports_layers_scope_and_never_zero_for_no_history(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    await activate_scope(rig.db, [PID])
    async with rig.db() as session:
        answer = await arming.status(session)
    from miserver.api.schemas.barrier_steer import BarrierSteeringStatus

    BarrierSteeringStatus.model_validate(answer)
    assert answer["enabled"] is True and answer["observed_ms_per_position"] is None
    (layer,) = answer["layers"]
    assert layer["layer"] == 2 and layer["alpha_composed"] == 0.1 and layer["constraints"] == 2
    assert layer["barriers"][0]["cost_ms_b1"] == 0.5 and layer["barriers"][0]["by"] == "operator"
    assert answer["scope"]["barrier_ids"] == [PID] and answer["scope"]["profile"] == "guarded"
    assert arming.summary() == {"enabled": True, "armed": 1, "layers": [2]}


@pytest.mark.asyncio
async def test_the_describer_facts_carry_the_ic_056_8_keys(rig):  # noqa: F811
    """FTASKS 3.2: the fact keys (a snapshot)."""
    await make_probe(rig.db, PID)
    async with rig.db() as session:
        plan = await arming.check(session, PID, 0.1)
        facts = await arming.facts(session, plan)
    assert set(facts) == {
        "probe", "architecture", "layer", "kappa", "delta", "merge_rule", "alpha", "alpha_range",
        "alpha_recommended", "acceptance", "parity", "model", "lineage", "incumbents", "alpha_composed", "cost",
        "scope", "throughput", "failure"}
    assert "chat_template" not in facts["model"]


@pytest.mark.asyncio
async def test_the_preview_returns_a_refusal_instead_of_raising(rig, monkeypatch):  # noqa: F811
    await make_probe(rig.db, PID)
    async with rig.db() as session:
        ok = await arming.preview(session, PID, 0.1)
        monkeypatch.setattr(settings, "BARRIER_STEERING_ENABLED", False)
        refused = await arming.preview(session, PID, 0.1)
    assert ok["refusal"] is None and ok["confirm_token"] and ok["facts"]["alpha"] == 0.1
    assert refused["refusal"]["code"] == "BARRIER_STEER_DISABLED" and refused["confirm_token"] is None


def test_measure_steer_times_on_the_device_and_is_positive():
    """FTASKS 3.8 on CPU: the timer is the real one; a head with a real value_and_grad."""
    import torch

    class Head:
        def value_and_grad(self, h):  # noqa: ANN001, ANN202
            return h.sum(-1, keepdim=True), h.unsqueeze(1)

    from miserver.services import probe_cost

    calls = []
    real = probe_cost._default_timer

    def timer(fn, k, device):  # noqa: ANN001, ANN202 - the conftest stubs the timer to 0; the real one, counted
        calls.append(device)
        return real(fn, k, device)

    import pytest as _pytest

    mp = _pytest.MonkeyPatch()
    mp.setattr(probe_cost, "_timer", timer)
    try:
        ms1 = arming.measure_steer([Head()], torch.device("cpu"), d_model=32, rows=1)
        msn = arming.measure_steer([Head()], torch.device("cpu"), d_model=32, rows=arming.COST_ROWS_N)
    finally:
        mp.undo()
    assert ms1 > 0 and msn > 0 and calls == [torch.device("cpu")] * 2


def test_measure_steer_times_the_float64_path_the_hook_runs(monkeypatch):
    """TD-056-3: the cost is the hook's path, float64 heads on float64 states, and it equals the hook's default."""
    import torch

    from miserver.services import probe_cost

    def _once(fn, k, device):  # noqa: ANN001, ANN202 - the conftest stub never runs `fn`
        fn()
        return 1.0

    monkeypatch.setattr(probe_cost, "_timer", _once)

    from miserver.ml.barrier_steer_hooker import Composition

    seen: list = []

    class Head:
        dtype = torch.float32

        def to(self, device=None, dtype=None):  # noqa: ANN001, ANN202
            seen.append(("to", dtype))
            return self

        def value_and_grad(self, h):  # noqa: ANN001, ANN202
            seen.append(("vg", h.dtype))
            return h.sum(-1, keepdim=True), h.unsqueeze(1)

    arming.measure_steer([Head()], torch.device("cpu"), d_model=8, rows=1, dtype=torch.bfloat16)
    assert seen[0] == ("to", torch.float64) and set(seen[1:]) == {("vg", torch.float64)}
    assert Composition.__dataclass_fields__["compute_dtype"].default == arming.HOOK_COMPUTE_DTYPE == torch.float64


# ── review MEDIUM-2: the float64 working copy is budgeted at arm ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_float64_copy_is_counted_and_recorded_in_the_cost(rig):  # noqa: F811
    await make_probe(rig.db, PID)
    await _arm(rig)
    (row,) = await arm_rows(rig.db)
    head = arming._ARMED[PID].head
    expected = 8 * (head.parameter_count + head.mean.numel() + head.std.numel())
    assert expected > 0 and row.cost["f64_bytes"] == expected == arming.float64_bytes(head)
    async with rig.db() as session:
        [layer] = (await arming.status(session))["layers"]
    assert layer["barriers"][0]["cost_f64_bytes"] == expected  # the status answer reports it


@pytest.mark.asyncio
async def test_a_copy_that_does_not_fit_the_card_is_refused_before_install(rig, monkeypatch):  # noqa: F811
    from miserver.core.errors import BarrierSteerLimitError

    await make_probe(rig.db, PID)
    seen: list = []

    def _free(device):  # noqa: ANN001, ANN202
        seen.append(str(device))
        return 100  # below this head's 800-byte float64 copy

    monkeypatch.setattr(arming, "_free_bytes", _free)
    with pytest.raises(BarrierSteerLimitError) as err:
        await _arm(rig)
    assert err.value.details["reason"] == "memory" and err.value.details["free_bytes"] == 100
    assert err.value.next_tool == err.value.details["next"] == "miserver_disarm_barrier_steering"  # 11.1
    assert err.value.details["f64_bytes"] == 800 and seen == ["cpu"]
    assert rig.runtime.handles == 0 and await arm_rows(rig.db) == [] and not arming.is_armed_to_steer(PID)


# ── 4.9b (D37, FR-056.19a): a model split across devices ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_split_model_builds_the_head_and_measures_on_its_layers_device(rig, monkeypatch):  # noqa: F811
    """CPU stand-in for two cards: layer 0 (the model's FIRST device) lives on `meta`, layer 1 on `cpu`. The barrier
    at layer 1 must be built, budgeted and measured on `cpu`, by the REAL layer-device resolution, with no gate
    refusing the placement. True two-card execution stays for live acceptance 12.6a."""
    import torch

    from miserver.ml.layer_resolution import get_layer, layer_device
    from tests.unit.weights_fixtures import tiny_llama

    model = tiny_llama()
    model.model.embed_tokens.to("meta")
    get_layer(model, 0).to("meta")
    assert next(model.parameters()).device.type == "meta" and layer_device(model, 1).type == "cpu"
    monkeypatch.setattr(arming, "_layer_device", _REAL_LAYER_DEVICE)

    async def _loaded(session):  # noqa: ANN001, ANN202
        from tests.unit.barrier_steer_fixtures import IDENTITY

        return IDENTITY, model, None

    built, budgeted, measured = [], [], []

    async def _head(probe, device):  # noqa: ANN001, ANN202
        built.append(torch.device(device))
        from tests.unit.barrier_steer_fixtures import FakeHead

        return FakeHead(probe.id)

    real_check = arming._check_memory
    monkeypatch.setattr(arming, "_loaded", _loaded)
    monkeypatch.setattr(arming, "_build_head", _head)
    monkeypatch.setattr(arming, "_check_memory", lambda head, device: (budgeted.append(torch.device(device)),
                                                                        real_check(head, device))[1])
    monkeypatch.setattr(arming, "_measure_cost", lambda heads, device, d, dtype: (
        measured.append(torch.device(device)), _REAL_MEASURE_COST(heads, device, d, dtype))[1])
    await make_probe(rig.db, PID, layer=1)
    outcome = await _arm(rig)
    assert outcome["changed"] is True and outcome["layer"] == 1
    assert built == budgeted == measured == [torch.device("cpu")]
    (row,) = await arm_rows(rig.db)
    assert row.cost["device_uuid"] == "cpu"


# ── 056 review r2 (R2-2): the fail mode and the breaker count reach the composition the hook reads ──────────────


def test_the_composition_carries_the_fail_mode_the_breaker_count_and_each_alpha(monkeypatch):
    """The REAL `_composition` (the rig replaces it with a stand-in, which is how this went unseen): it passed neither
    setting, so every layer refused on a failure and tripped at 3 whatever the operator set; nor each head's α, so the
    armed snapshot reported every barrier at the layer's minimum."""
    from tests.unit.ml.barrier_steer_fixtures import head

    monkeypatch.setattr(settings, "BARRIER_STEER_FAIL_MODE", "flag")
    monkeypatch.setattr(settings, "BARRIER_STEER_BREAKER_FAILURES", 7)
    entries = [arming.ArmEntry(probe_id=pid, name=pid, layer=1, alpha=alpha, kappa=20.0, delta=0.0, merge_rule="lse",
                               k=1, head=head(1.0, seed=i)) for i, (pid, alpha) in enumerate([("pr_a", 0.4), ("pr_b", 0.2)])]
    comp = _REAL_COMPOSITION(1, entries)
    assert (comp.fail_mode, comp.breaker_failures, comp.alphas, comp.alpha) == ("flag", 7, (0.4, 0.2), 0.2)
    monkeypatch.setattr(settings, "BARRIER_STEER_FAIL_MODE", "refuse")
    monkeypatch.setattr(settings, "BARRIER_STEER_BREAKER_FAILURES", 2)
    again = _REAL_COMPOSITION(1, entries)
    assert (again.fail_mode, again.breaker_failures) == ("refuse", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("key, value, field", [("BARRIER_STEER_FAIL_MODE", "flag", "fail_mode"),
                                               ("BARRIER_STEER_BREAKER_FAILURES", 7, "breaker_failures")])
async def test_a_fail_mode_or_breaker_write_rebuilds_every_armed_layer(rig, key, value, field):  # noqa: F811
    """The settings say "next request": a write rebuilds each armed layer's composition, once, between requests (the
    admission slot held), from the setting's new value. Through `save_changes`, the one write path every caller
    shares, so the registration in `ASYNC_APPLY_HOOKS` is what is tested."""
    from types import SimpleNamespace

    from miserver.services import runtime_settings as rs

    rig.monkeypatch.setattr(settings, key, getattr(settings, key))  # restored after the test
    rig.monkeypatch.setattr(arming, "_composition", lambda layer, entries: SimpleNamespace(
        layer=layer, ids=tuple(e.probe_id for e in entries), alpha=arming.composed_alpha(entries),
        fail_mode=settings.BARRIER_STEER_FAIL_MODE, breaker_failures=settings.BARRIER_STEER_BREAKER_FAILURES))
    other = "pr_barrier0002"
    await make_probe(rig.db, PID, layer=1)
    await make_probe(rig.db, other, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
        await arming.arm(session, other, 0.1, by="operator")
        rig.runtime.calls.clear()
        holds = rig.inference.holds
        await rs.save_changes(session, {key: value})
    assert rig.runtime.calls == [("rebuild", 1), ("rebuild", 2)]
    assert [getattr(rig.runtime.compositions[layer], field) for layer in (1, 2)] == [value, value]
    assert rig.inference.holds == holds + 1
