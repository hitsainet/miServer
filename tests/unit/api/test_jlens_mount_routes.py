"""ENH-016 046 P5 and P6 on the LIVE app (FTASKS 4.9 M39, 5.4 to 5.7, 5.10, 6.2, 6.3): mount, unmount, delete and the
readout routes; the unload's J-Lens step.

Every call goes through `create_app()` with the test database and a counting `run_model_work`, so removing a route's
registration or its gate turns these red. NCs (recorded in 0xcc/reviews/046_controls_2026-12-09.md): M39 (the gate
decorator removed from mount: the agent's call mounts), M22 (unmount callback dispatch removed), M23 (an agent
unmounts a lens in use), M24 (the teardown step removed), M40 (the readout releases its owner only on success),
the delete's mounted check removed.
"""

from __future__ import annotations

from datetime import UTC
from types import SimpleNamespace

import pytest
import torch
from sqlalchemy import select

from miserver.api.dependencies import get_inference_service
from miserver.core.config import settings
from miserver.db.models.approval import ApprovalRequest
from miserver.db.models.jlens_lens import JLensLens, JLensOverride
from miserver.services import approval_facts, jlens_mount, jlens_readout, jlens_store, unload_teardown
from tests.support import jlens_mount_fixtures as mf
from tests.unit.batch_fixtures import app_with_db, client_for

AGENT = {"X-miLLM-Agent": "agent:test-bot"}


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
async def h(app_db, jroot, tmp_path, monkeypatch):
    loaded = mf.install()
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    case = mf.find_semantic_case(loaded.model, loaded.tokenizer, mf.host_of(p))
    monkeypatch.setattr(jlens_readout, "READOUT_CASES", mf.write_cases(tmp_path / "cases.json", default=case))
    mf.arm_acceptance(monkeypatch, tmp_path / "eval-sets", loaded.model, loaded.tokenizer, mf.host_of(p))
    inference = mf.RecordingInference()
    app = app_with_db(app_db, {get_inference_service: lambda: inference})
    return SimpleNamespace(app=app, db=app_db, row=row, inference=inference, loaded=loaded, root=jroot)


# --- mount (FR-046.14) and its gate (4.9, M39) ---------------------------------------------------------------


async def test_the_operator_mounts_at_once(h):
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["mounted"] is True and data["placed"] == {} and data["lens_gate"] == "ungated"
    assert data["validation"]["SEMANTIC"]["status"] == "pass"
    assert h.inference.calls == 1 and jlens_mount.get(h.row.id) is not None


async def test_place_all_answers_the_placement_per_card(h):
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={"place_all": True})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["placed"] == {"cpu": {"layers": list(mf.FITTED), "mb": 0.0}}


async def test_an_agent_mount_waits_and_the_approval_runs_it_exactly_once(h, monkeypatch):
    calls = []
    real = jlens_mount.mount

    async def recording(session, inference, lens_id, *, place_all=False):
        calls.append((lens_id, place_all))
        return await real(session, inference, lens_id, place_all=place_all)

    monkeypatch.setattr(jlens_mount, "mount", recording)
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={"place_all": True}, headers=AGENT)
        assert r.status_code == 202, r.text
        assert r.json()["data"]["action"] == "jlens_mount"
        # The card the operator decides on (approval_facts.jlens_mount), every line.
        assert r.json()["data"]["summary"] == {
            "Lens": f"tiny ({h.row.id})",
            "Lens SHA-256": h.row.lens_sha256,
            "Its model": h.row.model_id,
            "Fitted layers": ", ".join(str(x) for x in mf.FITTED),
            "miWorkbench's gate": "ungated",
            "Places on the cards now": "every fitted layer",
            "Runs": "a short model pass for the semantic and round-trip checks; chat requests wait meanwhile",
        }
        assert calls == [] and jlens_mount.get(h.row.id) is None
        ok = await c.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve")
        assert ok.json()["data"]["status"] == "executed", ok.text
    assert calls == [(h.row.id, True)]
    assert jlens_mount.placed_count(h.row.id) == len(mf.FITTED)


async def test_an_agent_mount_of_a_missing_lens_is_404_and_files_nothing(h):
    async with client_for(h.app) as c:
        r = await c.post("/api/jlens/lenses/jl_ffffffffffff/mount", json={}, headers=AGENT)
    assert r.status_code == 404 and r.json()["error"]["code"] == "JLENS_NOT_FOUND"
    async with h.db() as session:
        assert (await session.execute(select(ApprovalRequest))).scalars().all() == []


async def test_a_gguf_resident_is_refused_engine_unsupported(h):
    mf.install(engine="llama_cpp")
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})
    assert r.status_code == 400 and r.json()["error"]["code"] == "JLENS_ENGINE_UNSUPPORTED", r.text


# --- unmount (FR-046.16) --------------------------------------------------------------------------------------


async def _mounted(h, **body):
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json=body)
    assert r.status_code == 200, r.text


async def test_the_operator_unmount_calls_each_callback_once_with_the_payload(h):
    await _mounted(h, place_all=True)
    seen = []
    before = list(jlens_mount._ON_UNMOUNT)
    jlens_mount.register_on_unmount(lambda lens_id, sha, reason: seen.append((lens_id, sha, reason)))
    try:
        jlens_mount.register_use(h.row.id, jlens_mount.Owner("watch", "jw_1"))
        async with client_for(h.app) as c:
            r = await c.post(f"/api/jlens/lenses/{h.row.id}/unmount")
    finally:
        jlens_mount._ON_UNMOUNT[:] = before
    assert r.status_code == 200, r.text
    assert r.json()["data"] == {"lens_id": h.row.id, "uses_stopped": ["watch:jw_1"]}
    assert seen == [(h.row.id, h.row.lens_sha256, "operator")]
    assert jlens_mount.get(h.row.id) is None and jlens_mount.placed_count() == 0
    async with h.db() as session:
        row = await session.get(JLensLens, h.row.id)
        assert not row.mounted and row.mount_fact is None


async def test_an_agent_unmount_under_a_use_is_refused_naming_it(h):
    await _mounted(h)
    jlens_mount.register_use(h.row.id, jlens_mount.Owner("profile", "jp_7"))
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/unmount", headers=AGENT)
        assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_IN_USE", r.text
        assert r.json()["error"]["details"]["uses"] == ["profile:jp_7"]
        assert jlens_mount.get(h.row.id) is not None
        jlens_mount.release_use(h.row.id, jlens_mount.Owner("profile", "jp_7"))
        ok = await c.post(f"/api/jlens/lenses/{h.row.id}/unmount", headers=AGENT)
    assert ok.status_code == 200 and jlens_mount.get(h.row.id) is None


async def test_unmounting_an_unmounted_lens_is_409(h):
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/unmount")
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_MOUNTED"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="card memory needs a CUDA card; this host has none "
                                                          "(FR-046.16's memory AC runs on the GPU node, 13.3)")
async def test_card_memory_returns_within_the_allocators_block_after_unmount(h):  # pragma: no cover - CUDA only
    before = torch.cuda.memory_allocated()
    await _mounted(h, place_all=True)
    async with client_for(h.app) as c:
        await c.post(f"/api/jlens/lenses/{h.row.id}/unmount")
    assert torch.cuda.memory_allocated() - before <= 2 * 1024 * 1024


# --- delete (FR-046.18) -----------------------------------------------------------------------------------------


async def test_delete_refuses_a_mounted_lens_then_removes_row_and_file_and_keeps_history(h):
    from datetime import datetime, timezone

    async with h.db() as session:
        session.add(JLensOverride(id="jo_00000000dd01", lens_sha256=h.row.lens_sha256, use_class="watch",
                                  approval_id="apr_x", approved_at=datetime.now(UTC), reason="r",
                                  decided_in="miserver", requested_by="operator",
                                  ended_at=datetime.now(UTC), ended_reason="revoked"))
        await session.commit()
    await _mounted(h)
    lens_dir = h.root / "lenses" / h.row.lens_sha256
    async with client_for(h.app) as c:
        r = await c.delete(f"/api/jlens/lenses/{h.row.id}")
        assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_IN_USE", r.text
        assert lens_dir.is_dir()
        await c.post(f"/api/jlens/lenses/{h.row.id}/unmount")
        ok = await c.delete(f"/api/jlens/lenses/{h.row.id}")
    assert ok.status_code == 200, ok.text
    assert ok.json()["data"] == {"lens_id": h.row.id, "lens_sha256": h.row.lens_sha256}
    assert not lens_dir.exists() and list((h.root / "lenses").iterdir()) == []
    async with h.db() as session:
        assert await session.get(JLensLens, h.row.id) is None
        assert len((await session.execute(select(JLensOverride))).scalars().all()) == 1


# --- readout (FR-046.19) ----------------------------------------------------------------------------------------


async def _readout(h, **body):
    async with client_for(h.app) as c:
        return await c.post("/api/jlens/readout", json={"lens_id": h.row.id, **body})


async def test_the_readout_answers_every_position_and_fitted_layer(h):
    await _mounted(h)
    calls = h.inference.calls
    r = await _readout(h, text=mf.PROMPT, top_n=5)
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["request_id"].startswith("jr_") and h.inference.calls == calls + 1
    meta = data["meta"]
    assert meta["types"] == ["jacobian", "logit"] and meta["top_n"] == 5
    assert meta["layers_by_type"] == {"jacobian": list(mf.FITTED), "logit": list(mf.FITTED)}
    ids = jlens_readout.encode(h.loaded.tokenizer, mf.PROMPT, True)
    assert meta["prompt_len"] == len(ids) == len(data["positions"])
    for p, entry in enumerate(data["positions"]):
        assert entry["position"] == p and entry["id"] == ids[p] and entry["is_generated"] is False
        for result in entry["results"]:
            assert len(result["top_tokens"]) == len(mf.FITTED)
            assert all(len(t) == 5 and all(t) for t in result["top_tokens"])
    assert data["lens_id"] == h.row.id and data["lens_gate"] == "ungated"
    assert data["ungated_override"] == {"watch": None, "intervene": None}
    assert data["identity_check"] == "not_checked" and data["stale"] is False
    assert data["add_special_tokens"] is True
    # ENH-018 049 (FR-049.20): centring and affine bias are declared absent for text.
    assert (data["reference_centring"], data["affine_bias"]) == ("none", "none")
    assert jlens_mount.placed_count(h.row.id) == 0


async def test_logit_on_an_unfitted_layer_answers_and_jacobian_is_refused(h):
    await _mounted(h)
    ok = await _readout(h, text=mf.PROMPT, layers=[0], types=["logit"])
    assert ok.status_code == 200, ok.text
    bad = await _readout(h, text=mf.PROMPT, layers=[0], types=["jacobian"])
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "JLENS_LAYER_NOT_FITTED"


async def test_token_ids_read_and_bad_inputs_are_refused(h):
    await _mounted(h)
    ok = await _readout(h, token_ids=[1, 5, 9], layers=[2], types=["jacobian"])
    assert ok.status_code == 200 and [e["id"] for e in ok.json()["data"]["positions"]] == [1, 5, 9]
    assert ok.json()["data"]["add_special_tokens"] is None
    for body in ({"text": "w1", "token_ids": [1]}, {}, {"token_ids": [mf.VOCAB]}):
        r = await _readout(h, **body)
        assert r.status_code == 400 and r.json()["error"]["code"] == "JLENS_READOUT_INPUT", r.text


async def test_an_unmounted_lens_and_a_missing_model_are_refused(h):
    r = await _readout(h, text=mf.PROMPT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_MOUNTED"
    assert r.json()["error"]["next"] == "miserver_mount_jlens_lens"  # 046 12.1: the hint reaches the envelope
    await _mounted(h)
    mf.clear()
    r = await _readout(h, text=mf.PROMPT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "MODEL_NOT_RESIDENT"
    assert r.json()["error"]["next"] == "miserver_load_model"


async def test_a_model_without_a_final_norm_is_refused(h):
    await _mounted(h)
    h.loaded.model.model.norm = None
    r = await _readout(h, text=mf.PROMPT)
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_FINAL_NORM_UNRESOLVED", r.text


async def test_the_readout_releases_its_layers_on_success_and_on_failure(h, monkeypatch):
    """M40: the owner is released in `finally`."""
    await _mounted(h)
    jlens_mount.place_layers(h.row.id, [1], jlens_mount.Owner("watch", "jw_keep"))
    assert jlens_mount.placed_count(h.row.id) == 1
    assert (await _readout(h, text=mf.PROMPT)).status_code == 200
    assert jlens_mount.placed_count(h.row.id) == 1

    def boom(*a, **k):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(jlens_readout, "compute", boom)
    r = await _readout(h, text=mf.PROMPT)
    assert r.status_code == 500
    assert jlens_mount.placed_count(h.row.id) == 1
    assert jlens_mount.require(h.row.id).owners == {1: {jlens_mount.Owner("watch", "jw_keep")}}


# --- the unload step (FR-046.17) ------------------------------------------------------------------------------


async def test_an_unload_unmounts_every_lens_through_the_operator_path(h, monkeypatch):
    """The live teardown calls `jlens_mount.unmount` once per mounted lens with `reason="unload"` (payload and
    count), the row reads unmounted, nothing is placed, and the card names the lens beforehand."""
    await _mounted(h, place_all=True)
    async with h.db() as session:
        found = await unload_teardown.read_dependents(session)
        card = await approval_facts._unload_effects(session, None, after="gone")
    assert [lens.id for lens in found.lenses] == [h.row.id]
    assert card["J-Lens lenses it unmounts"] == f"tiny (id {h.row.id}); gone"
    calls = []
    real = jlens_mount.unmount

    async def recording(session, lens_id, *, reason, agent=False):
        calls.append((lens_id, reason, agent))
        return await real(session, lens_id, reason=reason, agent=agent)

    monkeypatch.setattr(jlens_mount, "unmount", recording)
    report = await unload_teardown.release_dependents(mf.MODEL_ID, session_factory=h.db)
    assert calls == [(h.row.id, "unload", False)]
    assert report.unmounted_lenses == [f"tiny (id {h.row.id})"] and report.failures == []
    assert jlens_mount.get(h.row.id) is None and jlens_mount.placed_count() == 0
    async with h.db() as session:
        assert not (await session.get(JLensLens, h.row.id)).mounted


async def test_a_reload_mounts_nothing(h):
    await _mounted(h)
    await unload_teardown.release_dependents(mf.MODEL_ID, session_factory=h.db)
    mf.install()  # the same model loaded again
    assert jlens_mount.mounted() == []
    async with h.db() as session:
        assert not (await session.get(JLensLens, h.row.id)).mounted


# --- review 046 round 1 (0xcc/reviews/046_review_2026-12-09.md): the readout's refusals, each before a slot -----------


def _fake_card_for_readout(monkeypatch, room_mb: int):
    """Every layer and the unembedding on a card `cuda:0` whose room is `room_mb` (the copies stay on the CPU).
    Patched AFTER the mount, which runs the real model."""
    from miserver.ml import layer_resolution
    from miserver.services import card_room

    monkeypatch.setattr(layer_resolution, "layer_device", lambda model, layer: torch.device("cuda:0"))
    monkeypatch.setattr(card_room, "card_room_mb", lambda device: room_mb)
    monkeypatch.setattr(card_room, "kv_reserve_mb", lambda *a, **k: (0, None))
    monkeypatch.setattr(card_room, "working_reserve_mb", lambda *a, **k: 0)
    monkeypatch.setattr(card_room, "gpu_uuid_of", lambda device: "GPU-readout-fixture")


async def test_r1_a_readout_without_working_room_is_refused_naming_the_card_before_a_slot(h, monkeypatch):
    """R1-3 (RD1 survived): the readout's working memory is room-checked per card (FR-046.19) before a slot."""
    await _mounted(h)
    calls = h.inference.calls
    _fake_card_for_readout(monkeypatch, room_mb=0)
    r = await _readout(h, text=mf.PROMPT, types=["logit"])
    assert r.status_code == 507, r.text
    err = r.json()["error"]
    assert err["code"] == "INSUFFICIENT_MEMORY" and err["details"]["gpu_uuid"] == "GPU-readout-fixture"
    assert h.inference.calls == calls and jlens_mount.placed_count(h.row.id) == 0


def test_r1_the_working_projection_counts_the_logits_chunk():
    """R1-4: `top_n_softmax` holds a float32 `[positions, chunk]` logits block beside the `W_U` chunk; the projection
    must count it, or a long prompt passes the room check and then runs the card out of memory."""
    from miserver.ml import jlens_lens

    loaded = mf.install()
    try:
        W_U = jlens_lens.unembedding(loaded.model)
        rows = min(jlens_lens.CHUNK_ROWS, int(W_U.shape[0]))
        positions = 4096
        projection = jlens_readout.working_projection(loaded.model, positions, [], mf.D_MODEL)
        (_, nbytes), = projection.values()
        assert nbytes >= rows * int(W_U.shape[1]) * 4 + positions * rows * 4
    finally:
        mf.clear()


async def test_r1_a_missing_final_norm_is_refused_before_a_slot(h):
    """R1-5 (RD4 survived): `JLENS_FINAL_NORM_UNRESOLVED` takes no admission slot."""
    await _mounted(h)
    calls = h.inference.calls
    h.loaded.model.model.norm = None
    r = await _readout(h, text=mf.PROMPT, types=["logit"])
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_FINAL_NORM_UNRESOLVED", r.text
    assert h.inference.calls == calls


async def test_r1_a_layer_outside_the_model_is_refused_for_logit_too(h):
    """R1-5 (RD5 survived): a logit readout on a layer the served model lacks is a 400, not a server fault."""
    await _mounted(h)
    n_layers = mf.N_LAYERS
    r = await _readout(h, text=mf.PROMPT, layers=[n_layers], types=["logit"])
    assert r.status_code == 400 and r.json()["error"]["code"] == "JLENS_READOUT_INPUT", r.text
    assert r.json()["error"]["details"]["layers"] == [n_layers]


async def test_r1_a_logit_readout_needs_a_mounted_lens_and_its_unchanged_file(h):
    """R1-5 (RD2, RD9 survived): a logit-only readout places nothing, so only the readout's own checks refuse an
    unmounted lens and a changed file; the changed file also unmounts the lens."""
    r = await _readout(h, text=mf.PROMPT, types=["logit"])
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_MOUNTED", r.text
    await _mounted(h)
    path = jlens_store.lens_file(h.row)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    r = await _readout(h, text=mf.PROMPT, types=["logit"])
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_MOUNTED", r.text
    assert jlens_mount.get(h.row.id) is None


async def test_r1_the_readout_carries_the_standing_override(h):
    """R1-5 (RD7 survived): `ungated_override` names the standing override per use class."""
    await _mounted(h)
    async with client_for(h.app) as c:
        granted = await c.post(f"/api/jlens/lenses/{h.row.id}/override",
                               json={"use_class": "intervene", "reason": "review fixture"})
    assert granted.status_code == 200, granted.text
    r = await _readout(h, text=mf.PROMPT, types=["logit"])
    assert r.json()["data"]["ungated_override"] == {"watch": None, "intervene": granted.json()["data"]["id"]}


async def test_r1_a_blank_override_reason_is_refused_and_records_nothing(h):
    """R1-6: a whitespace reason passed the schema and broke the table's CHECK, a 500 after the operator's decision
    row was written in the same transaction. It is a 422 now, and nothing is recorded."""
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/override", json={"use_class": "watch", "reason": "   "})
    assert r.status_code == 422, r.text
    async with h.db() as s:
        assert (await s.execute(select(JLensOverride))).scalars().all() == []
        assert (await s.execute(select(ApprovalRequest))).scalars().all() == []


async def test_r1_add_special_tokens_reaches_the_tokenizer(h, monkeypatch):
    """R1-5 (RD11 survived): the fixture tokenizer adds no special tokens, so `add_special_tokens` changed nothing it
    could see. The readout's call is asserted by its payload and count."""
    await _mounted(h)
    seen: list[bool] = []
    real = jlens_readout.encode

    def spy(tokenizer, text, add_special_tokens):
        seen.append(add_special_tokens)
        return real(tokenizer, text, add_special_tokens)

    monkeypatch.setattr(jlens_readout, "encode", spy)
    for flag in (False, True):
        r = await _readout(h, text=mf.PROMPT, types=["logit"], add_special_tokens=flag)
        assert r.status_code == 200 and r.json()["data"]["add_special_tokens"] is flag, r.text
    assert seen == [False, True]


async def test_r1_a_failing_unmount_at_unload_still_drops_the_lens_from_memory(h, monkeypatch):
    """The teardown's guard (TD-guard-mem survived): when the operator's unmount raises, the unload still frees the
    lens's matrices and names the failure; it never leaves a lens mounted on a model that is gone."""
    await _mounted(h, place_all=True)

    async def broken(session, lens_id, *, reason, agent=False):
        raise RuntimeError("row write failed")

    monkeypatch.setattr(jlens_mount, "unmount", broken)
    report = await unload_teardown.release_dependents(mf.MODEL_ID, session_factory=h.db)
    assert report.unmounted_lenses == []
    assert [f for f in report.failures if f.startswith(f"lens {h.row.id}: RuntimeError")]
    assert jlens_mount.get(h.row.id) is None and jlens_mount.placed_count() == 0


def test_r1_the_jlens_changed_payload_is_exactly_its_three_fields(monkeypatch):
    """`jlens:changed` (SOCK-payload survived: every test replaced `emit_jlens_changed` whole): exactly
    `{lens_id, mounted, stale}`, typed."""
    from miserver.sockets import progress

    sent: list = []
    monkeypatch.setattr(progress.progress_emitter, "emit_jlens_changed_event", sent.append)
    progress.emit_jlens_changed("jl_x", mounted=1, stale=1)
    progress.emit_jlens_changed("jl_y", mounted=0, stale=0)
    assert sent == [{"lens_id": "jl_x", "mounted": True, "stale": True},
                    {"lens_id": "jl_y", "mounted": False, "stale": False}]
    assert all(type(e["mounted"]) is bool and type(e["stale"]) is bool for e in sent)
