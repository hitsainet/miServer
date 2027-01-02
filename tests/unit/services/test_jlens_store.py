"""ENH-016 046 P2 (FTASKS 2.1 to 2.8): import, safe loading, import validation, the changed-file rule.

NCs recorded in 0xcc/reviews/046_controls_2026-12-09.md: M1 (weights_only dropped), M2 (hash a second read), M3
(declared-size check removed), M4 (handoff digest compared with itself), M5 (ENVELOPE call removed), M17 (a changed
file does not end overrides), M41 (handoff file compared with the LOCAL digest).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sqlalchemy import select

from miserver.core.config import settings
from miserver.core.errors import (
    JLensImportSourceError,
    JLensPathOutsideRootError,
    JLensSha256MismatchError,
    JLensUnsafeFileError,
    JLensValidationFailedError,
)
from miserver.db.models.jlens_lens import JLensLens, JLensOverride
from miserver.services import jlens_mount, jlens_store
from miserver.services import jlens_validation as jv
from tests.support import jlens_fixtures as fx

pytestmark = pytest.mark.usefixtures("app_db")


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()


async def _session(app_db):
    return app_db()


def _lenses(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "lenses").iterdir())


# --- 2.1 / 2.6 sources -----------------------------------------------------------------------------------------


async def test_a_local_import_lands_in_the_store_with_its_import_classes(app_db, jroot):
    _, sha = fx.write_lens_dir(jroot / "incoming" / "tiny")
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "tiny"))
    assert row.id.startswith("jl_") and len(row.id) == 15
    assert row.import_status == "imported" and row.lens_sha256 == sha and row.source == "local"
    assert row.fitted_layers == [0, 1] and row.d_model == 8 and row.file_dtype == "float16"
    assert (jroot / "lenses" / sha / "tiny_jacobian_lens.pt").is_file()
    assert {k: v["status"] for k, v in row.validation.items()} == {
        "STRUCTURAL": "pass", "NAMING": "pass", "ENVELOPE": "pass", "ACCEPTANCE": "not_run", "SEMANTIC": "not_run", "ROUND_TRIP": "not_run"}
    assert _lenses(jroot) == [sha]


async def test_one_import_per_sha256(app_db, jroot):
    fx.write_lens_dir(jroot / "incoming" / "a")
    fx.write_lens_dir(jroot / "incoming" / "b")
    async with app_db() as session:
        first = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "a"))
        second = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "b"))
        assert first.id == second.id
        assert len((await session.execute(select(JLensLens))).scalars().all()) == 1


async def test_exactly_one_source(app_db, jroot):
    async with app_db() as session:
        with pytest.raises(JLensImportSourceError):
            await jlens_store.import_lens(session)
        with pytest.raises(JLensImportSourceError):
            await jlens_store.import_lens(session, local_path="x", hub={"repo_id": "a", "path_in_repo": "b"})


async def test_a_path_outside_the_root_and_a_symlink_escape_are_refused(app_db, jroot, tmp_path):
    outside = tmp_path / "outside"
    fx.write_lens_dir(outside)
    (jroot / "incoming" / "escape").symlink_to(outside)
    async with app_db() as session:
        with pytest.raises(JLensPathOutsideRootError):
            await jlens_store.import_lens(session, local_path=str(outside))
        with pytest.raises(JLensPathOutsideRootError):
            await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "escape"))
    assert _lenses(jroot) == []


def _hub_from(monkeypatch, directory: Path, calls: list):
    def fetch(repo_id, revision, path_in_repo):
        calls.append((repo_id, revision, path_in_repo))
        return directory, "c" * 40

    monkeypatch.setattr(jlens_store, "hub_fetch", fetch)


async def test_a_hub_import_runs_in_the_background_on_the_resolved_commit(app_db, jroot, monkeypatch, tmp_path):
    _, sha = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    calls: list = []
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", calls)
    async with app_db() as session:
        row = await jlens_store.import_lens(session, hub={"repo_id": "org/l", "path_in_repo": "tiny"})
        assert row.import_status == "importing"
        again = await jlens_store.import_lens(session, hub={"repo_id": "org/l", "path_in_repo": "tiny"})
        assert again.id == row.id  # IC-046-9: the in-flight row
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        done = await session.get(JLensLens, row.id)
    assert calls == [("org/l", "main", "tiny")]
    assert done.import_status == "imported" and done.lens_sha256 == sha and done.resolved_revision == "c" * 40


async def test_a_handoff_stores_the_shipped_digest_and_the_local_one_apart(app_db, jroot, monkeypatch, tmp_path):
    """R1 / M41: the received file's digest is the SHIPPED one; the local digest is kept for the gate."""
    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    local = hashlib.sha256(b"miWorkbench's local file").hexdigest()
    assert local != shipped
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    doc = fx.handoff(shipped=shipped, local=local, gate_decision="go",
                     override={"approval_id": "x", "decided_in": "miworkbench"})
    async with app_db() as session:
        row = await jlens_store.import_lens(session, handoff=doc)
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        done = await session.get(JLensLens, row.id)
    assert done.import_status == "imported", done.import_error
    assert (done.lens_sha256, done.workbench_lens_sha256) == (shipped, local)
    assert done.gate["decision"] == "go" and done.workbench_override["decided_in"] == "miworkbench"


async def test_a_handoff_whose_file_is_not_the_shipped_bytes_fails(app_db, jroot, monkeypatch, tmp_path):
    fx.write_lens_dir(tmp_path / "snap" / "tiny")
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    doc = fx.handoff(shipped="e" * 64, local="d" * 64)
    async with app_db() as session:
        row = await jlens_store.import_lens(session, handoff=doc)
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        done = await session.get(JLensLens, row.id)
    assert done.import_status == "failed" and done.import_error["code"] == "JLENS_SHA256_MISMATCH"
    assert done.import_error["details"]["expected"] == "e" * 64
    assert _lenses(jroot) == []


async def test_a_handoff_breaking_r3_is_refused(app_db, jroot):
    doc = fx.handoff(shipped="e" * 64, local="d" * 64)
    doc["lens"]["publication"]["local_lens_sha256"] = "f" * 64
    async with app_db() as session:
        with pytest.raises(JLensValidationFailedError):
            await jlens_store.import_lens(session, handoff=doc)


# --- 2.2 / 2.3 safe loading ------------------------------------------------------------------------------------


def test_a_planted_callable_never_runs_and_is_refused(tmp_path, jroot):
    marker = tmp_path / "MARKER"
    fx.write_planted(tmp_path / "planted", marker)
    with pytest.raises(JLensUnsafeFileError) as info:
        jlens_store.ingest_directory(tmp_path / "planted")
    assert info.value.details["reason"] == "weights_only_refused"
    assert not marker.exists()
    assert _lenses(jroot) == []


def test_a_legacy_pickle_is_refused(tmp_path, jroot):
    fx.write_legacy_pickle(tmp_path / "legacy")
    with pytest.raises(JLensUnsafeFileError) as info:
        jlens_store.ingest_directory(tmp_path / "legacy")
    assert info.value.details["reason"] == "legacy_pickle_format"


def test_a_zip_bomb_is_refused_before_any_member_is_read(tmp_path, jroot, monkeypatch):
    bound = jv.envelope_bound(8, 2, 2)
    fx.write_zip_bomb(tmp_path / "bomb", declared_bytes=bound * 50)
    loads: list = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(1))
    with pytest.raises(JLensUnsafeFileError) as info:
        jlens_store.ingest_directory(tmp_path / "bomb")
    assert info.value.details["reason"] == "expansion" and info.value.details["declared"] == bound * 50
    assert loads == []


def test_a_zip_bomb_under_an_inflated_config_is_refused_before_any_member_is_read(tmp_path, jroot, monkeypatch):
    """Review 046 R1-2: the dimension bound comes from the file's OWN `config.yaml`, which the sender writes. A
    config claiming a huge model widens that bound past any bomb, so the archive is also held to its own length:
    `torch.save` stores its members, so a lens can never declare more bytes than the archive carries."""
    declared = 64 * 1024 * 1024
    fx.write_zip_bomb(tmp_path / "bomb", declared_bytes=declared)
    fx.write_config(tmp_path / "bomb", d_model=65536, n_layers=1024)
    archive = (tmp_path / "bomb" / "tiny_jacobian_lens.pt").stat().st_size
    assert jv.envelope_bound(65536, 1024, 2) > declared > archive * 100  # the dimension bound alone admits it
    loads: list = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(1))
    with pytest.raises(JLensUnsafeFileError) as info:
        jlens_store.ingest_directory(tmp_path / "bomb")
    assert info.value.details["reason"] == "expansion" and info.value.details["declared"] == declared
    assert info.value.details["archive_bytes"] == archive
    assert loads == [] and _lenses(jroot) == []


def test_a_real_lens_declares_no_more_than_its_archive(tmp_path, jroot):
    """The archive rule refuses nothing `torch.save` writes (its members are stored, not compressed)."""
    path, sha = fx.write_lens_dir(tmp_path / "ok", d_model=64, layers=(0, 1, 2))
    loaded = jlens_store.load_verified(path, sha, bound=jv.envelope_bound(64, 3, 2))
    assert sorted(loaded.payload["J"]) == [0, 1, 2]


def test_the_loaded_bytes_are_the_hashed_bytes(tmp_path, jroot, monkeypatch):
    """The swap test (M2): the file is replaced right after the one read; the digest is the read buffer's."""
    path, sha = fx.write_lens_dir(tmp_path / "swap")
    other = fx.lens_payload(seed=99)
    real_read = Path.read_bytes

    def read_then_swap(self):
        data = real_read(self)
        if self.name.endswith("_jacobian_lens.pt"):
            torch.save(other, self)
        return data

    monkeypatch.setattr(Path, "read_bytes", read_then_swap)
    loaded = jlens_store.load_verified(path, sha, bound=10**9)
    assert loaded.sha256 == sha
    assert torch.equal(loaded.payload["J"][0], fx.lens_payload()["J"][0])


def test_a_sha256_mismatch_is_refused(tmp_path, jroot):
    fx.write_lens_dir(tmp_path / "m")
    with pytest.raises(JLensSha256MismatchError):
        jlens_store.ingest_directory(tmp_path / "m", "0" * 64)
    assert _lenses(jroot) == []


# --- 2.4 / 2.6 classes -----------------------------------------------------------------------------------------


def test_each_import_class_fails_on_its_fixture_naming_the_class(tmp_path, jroot):
    # NAMING: a second .pt file
    d = tmp_path / "naming"
    fx.write_lens_dir(d)
    torch.save({}, d / "extra.pt")
    with pytest.raises(JLensValidationFailedError) as info:
        jlens_store.ingest_directory(d)
    assert info.value.details["class"] == "NAMING"
    # STRUCTURAL: a non-square matrix
    bad = fx.lens_payload()
    bad["J"][1] = torch.zeros(8, 7, dtype=torch.float16)
    fx.write_lens_dir(tmp_path / "structural", payload=bad)
    with pytest.raises(JLensValidationFailedError) as info:
        jlens_store.ingest_directory(tmp_path / "structural")
    assert info.value.details["class"] == "STRUCTURAL"
    # STRUCTURAL: non-finite values
    inf = fx.lens_payload()
    inf["J"][0][0, 0] = float("inf")
    fx.write_lens_dir(tmp_path / "inf", payload=inf)
    with pytest.raises(JLensValidationFailedError) as info:
        jlens_store.ingest_directory(tmp_path / "inf")
    assert info.value.details["detail"]["reason"] == "non_finite"
    assert _lenses(jroot) == []
    assert not any(p.name.startswith(".staging-") for p in (jroot / "lenses").iterdir())


def test_an_oversized_lens_fails_envelope(tmp_path, jroot):
    """Inside the pre-load bound (the model's 32 layers) and above the fitted bound (2 layers): only ENVELOPE can
    refuse it (M5)."""
    payload = fx.lens_payload()
    payload["pad"] = torch.zeros(1500, dtype=torch.float16)
    path, _ = fx.write_lens_dir(tmp_path / "env", payload=payload, n_layers=32)
    size = path.stat().st_size
    assert jv.envelope_bound(8, 2, 2) < size < jv.envelope_bound(8, 32, 2)
    with pytest.raises(JLensValidationFailedError) as info:
        jlens_store.ingest_directory(tmp_path / "env")
    assert info.value.details["class"] == "ENVELOPE"


def test_the_envelope_tolerance_is_miworkbenchs():
    assert jv.ENVELOPE_TOLERANCE == 1.5


# --- 2.7 / 2.8 the changed-file rule ---------------------------------------------------------------------------


async def test_a_changed_file_voids_validation_ends_overrides_and_cascades(app_db, jroot):
    path_dir = jroot / "incoming" / "tiny"
    fx.write_lens_dir(path_dir)
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(path_dir))
        for use_class in ("watch", "intervene"):
            session.add(JLensOverride(id=f"jo_{use_class}", lens_sha256=row.lens_sha256, use_class=use_class,
                                      approval_id="apr_" + "0" * 32, approved_at=datetime.now(timezone.utc),
                                      reason="r", decided_in="miserver", requested_by="operator"))
        await session.commit()
        lens_id, sha = row.id, row.lens_sha256
    jlens_mount.add_mounted(jlens_mount.MountedLens(
        lens_id=lens_id, sha256=sha, slug="tiny", size=row.size_bytes, mtime_ns=row.file_mtime_ns, fitted=[0, 1],
        host=dict(fx.lens_payload()["J"]), fact={}))
    changed: list = []
    unmounted: list = []
    jlens_mount._ON_LENS_CHANGED.append(lambda *a: changed.append(a))
    jlens_mount._ON_UNMOUNT.append(lambda *a: unmounted.append(a))
    try:
        torch.save(fx.lens_payload(seed=5), jroot / "lenses" / sha / "tiny_jacobian_lens.pt")
        async with app_db() as session:
            row = await session.get(JLensLens, lens_id)
            assert await jlens_store.recheck(session, row) is False
        async with app_db() as session:
            row = await session.get(JLensLens, lens_id)
            overrides = (await session.execute(select(JLensOverride))).scalars().all()
        assert row.file_changed is True and row.mounted is False
        assert {v["status"] for v in row.validation.values()} == {"no_verdict"}
        assert sorted((o.use_class, o.ended_reason) for o in overrides) == [
            ("intervene", "lens_changed"), ("watch", "lens_changed")]
        assert all(o.ended_at is not None for o in overrides)
        assert changed == [(lens_id, sha)]
        assert unmounted == [(lens_id, sha, "lens_changed")]
        assert jlens_mount.get(lens_id) is None
    finally:
        jlens_mount._ON_LENS_CHANGED.clear()
        jlens_mount._ON_UNMOUNT.clear()


async def test_an_unchanged_file_rechecks_true_without_a_hash_when_the_stat_holds(app_db, jroot, monkeypatch):
    fx.write_lens_dir(jroot / "incoming" / "tiny")
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "tiny"))
        hashed: list = []
        real = hashlib.sha256
        monkeypatch.setattr(jlens_store.hashlib, "sha256", lambda *a: (hashed.append(1), real(*a))[1])
        assert await jlens_store.recheck(session, row) is True
        assert hashed == []


# --- review 046 round 1 (0xcc/reviews/046_review_2026-12-09.md) -------------------------------------------------


def test_r1_hub_fetch_downloads_the_commit_it_resolved_not_the_branch(jroot, monkeypatch):
    """IC-046-14 (ST-hub-commit survived: every Hub test stubbed `hub_fetch` whole): the download names the commit
    `model_info` resolved, so a branch moving between the two calls cannot swap the bytes."""
    import huggingface_hub

    from miserver.core import hf_credentials

    seen: dict = {}

    class Api:
        def model_info(self, repo_id, revision, token):
            seen["info"] = (repo_id, revision)
            seen["info_token"] = token
            return SimpleNamespace(sha="c" * 40)

    def snapshot(**kw):
        seen["snap"] = kw
        return str(jroot / "hub" / "snap")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(hf_credentials, "hub_token", lambda _t: False)
    path, commit = jlens_store.hub_fetch("org/l", "main", "tiny/")
    assert seen["info"] == ("org/l", "main") and commit == "c" * 40
    assert (seen["snap"]["repo_id"], seen["snap"]["revision"]) == ("org/l", "c" * 40)
    assert seen["snap"]["allow_patterns"] == ["tiny/*"]
    # No stored token sends NONE (False), never None, which lets huggingface_hub use an ambient login (R1-14).
    assert seen["info_token"] is False and seen["snap"]["token"] is False
    assert path == jroot / "hub" / "snap" / "tiny/"


async def test_r1_a_second_handoff_of_the_same_shipped_bytes_answers_the_first_row(app_db, jroot, monkeypatch,
                                                                                    tmp_path):
    """FR-046.5 one row per file (ST-handoff-dedupe survived): a handoff re-sent answers the existing row and starts
    no second download."""
    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    calls: list = []
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", calls)
    doc = fx.handoff(shipped=shipped, local="d" * 64, gate_decision="go")
    async with app_db() as session:
        row = await jlens_store.import_lens(session, handoff=doc)
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        again = await jlens_store.import_lens(session, handoff=doc)
        rows = (await session.execute(select(JLensLens))).scalars().all()
    assert again.id == row.id and len(rows) == 1 and len(calls) == 1


async def test_r1_a_hub_import_of_bytes_already_imported_fails_naming_the_first(app_db, jroot, monkeypatch, tmp_path):
    """One import per SHA-256 on the Hub path (ST-hub-dup survived): the second row fails `JLENS_DUPLICATE` naming
    the first, and holds no digest."""
    fx.write_lens_dir(jroot / "incoming" / "a")
    _, sha = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    async with app_db() as session:
        first = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "a"))
    assert first.lens_sha256 == sha
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    async with app_db() as session:
        row = await jlens_store.import_lens(session, hub={"repo_id": "org/l", "path_in_repo": "tiny"})
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        done = await session.get(JLensLens, row.id)
    assert done.import_status == "failed" and done.import_error["code"] == "JLENS_DUPLICATE"
    assert done.import_error["details"]["lens_id"] == first.id and done.lens_sha256 is None


async def test_r1_a_changed_file_stays_changed_when_its_bytes_come_back(app_db, jroot):
    """The changed-file rule is sticky (ST-sticky survived): once a re-check found other bytes, putting the original
    bytes back does not clear it; only a re-import does."""
    fx.write_lens_dir(jroot / "incoming" / "tiny")
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "tiny"))
        lens_id, sha = row.id, row.lens_sha256
    path = jroot / "lenses" / sha / "tiny_jacobian_lens.pt"
    original = path.read_bytes()
    path.write_bytes(original + b"\0")
    async with app_db() as session:
        assert await jlens_store.recheck(session, await session.get(JLensLens, lens_id)) is False
    path.write_bytes(original)
    async with app_db() as session:
        row = await session.get(JLensLens, lens_id)
        assert row.file_changed and await jlens_store.recheck(session, row) is False


async def test_r1_a_local_lens_records_the_identity_its_config_carries(app_db, jroot):
    """D50 (ST-config-identity survived): a local import with `weights_identity` in its config records it, so the
    mount's identity check has something to compare."""
    identity = {"repo_id": "org/m", "revision": "a" * 40, "origin": "hub", "quantization": None}
    fx.write_lens_dir(jroot / "incoming" / "tiny", config_extra={"weights_identity": identity})
    async with app_db() as session:
        row = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "tiny"))
    assert row.identity == identity


async def test_r1_a_stored_lens_larger_than_its_model_is_refused_before_it_is_loaded(app_db, jroot, monkeypatch):
    """The pre-load bound over the model's layers (ST-pre-bound survived): an honest, uncompressed archive far larger
    than any lens of the model is refused as `expansion` before `torch.load` reads a byte of it."""
    payload = fx.lens_payload()
    payload["pad"] = torch.zeros(100_000)
    fx.write_lens_dir(jroot / "incoming" / "tiny", payload=payload)
    loads: list = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    async with app_db() as session:
        with pytest.raises(JLensUnsafeFileError) as info:
            await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "tiny"))
    assert info.value.details["reason"] == "expansion" and loads == []
    assert _lenses(jroot) == []


# ── 2026-12-18 (miWorkbench MCP gap): a handoff of bytes already imported delivers its facts ───────────────────────


async def test_a_handoff_after_a_hub_import_of_the_same_bytes_attaches_its_facts(app_db, jroot, monkeypatch, tmp_path):
    """The only route of a lens into miServer was its Hub publication; a handoff of those bytes afterwards answered
    the Hub row UNCHANGED, so the gate, override, local digest and slug it carried were dropped. They land on the row.
    Control: `return existing` without `carry_handoff_facts` fails here."""
    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    calls: list = []
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", calls)
    async with app_db() as session:
        hub_row = await jlens_store.import_lens(session, hub={"repo_id": "org/lenses", "path_in_repo": "tiny"})
    await jlens_store.wait_for_import(hub_row.id)
    async with app_db() as session:
        before = await session.get(JLensLens, hub_row.id)
    assert before.lens_sha256 == shipped and before.gate is None and before.workbench_lens_sha256 is None
    local = "d" * 64
    doc = fx.handoff(shipped=shipped, local=local, gate_decision="go", slug="tiny-wb",
                     override={"approval_id": "x", "decided_in": "miworkbench"})
    async with app_db() as session:
        answered = await jlens_store.import_lens(session, handoff=doc)
    async with app_db() as session:
        after = await session.get(JLensLens, hub_row.id)
        rows = (await session.execute(select(JLensLens))).scalars().all()
    assert answered.id == hub_row.id and len(rows) == 1 and len(calls) == 1  # still one row, no second download
    assert after.workbench_lens_sha256 == local and after.slug == "tiny-wb"
    assert after.gate["decision"] == "go" and after.gate["lens_sha256"] == local
    assert after.workbench_override["decided_in"] == "miworkbench"
    assert after.source == "hub" and after.lens_sha256 == shipped  # the bytes' own facts are untouched


async def test_a_newer_handoff_of_the_same_bytes_replaces_the_gate(app_db, jroot, monkeypatch, tmp_path):
    """The latest handoff is miWorkbench's current word on the file: a re-export after a new gate decision updates
    the row (it was ignored before 2026-12-18)."""
    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    async with app_db() as session:
        row = await jlens_store.import_lens(session, handoff=fx.handoff(shipped=shipped, local="d" * 64,
                                                                         gate_decision="no_go"))
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        await jlens_store.import_lens(session, handoff=fx.handoff(shipped=shipped, local="d" * 64,
                                                                  gate_decision="go"))
    async with app_db() as session:
        done = await session.get(JLensLens, row.id)
    assert done.gate["decision"] == "go"


async def test_a_handoff_that_loses_the_race_to_an_import_of_its_bytes_hands_its_facts_over(app_db, jroot,
                                                                                            monkeypatch, tmp_path):
    """A handoff row whose download finds its bytes already imported (another import won) fails `JLENS_DUPLICATE`
    as before, and its facts go to the row that holds the file. Control: drop the `carry_handoff_facts` call in
    `_run_hub_import`; this fails."""
    from miserver.api.schemas.jlens_handoff import JLensHandoff

    fx.write_lens_dir(jroot / "incoming" / "a")
    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    async with app_db() as session:
        first = await jlens_store.import_lens(session, local_path=str(jroot / "incoming" / "a"))
    assert first.lens_sha256 == shipped and first.gate is None
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    doc = fx.handoff(shipped=shipped, local="d" * 64, gate_decision="go")
    facts = jlens_store.handoff_facts(JLensHandoff.model_validate(doc))
    async with app_db() as session:
        # The handoff row as `_start_handoff_import` writes it while the other import was still in flight.
        late = JLensLens(id="jl_racehandoff1", source="handoff", import_status="importing", repo_id="org/lenses",
                         requested_revision="c" * 40, path_in_repo="tiny", **facts)
        session.add(late)
        await session.commit()
    await jlens_store._run_hub_import("jl_racehandoff1", "org/lenses", "c" * 40, "tiny", shipped)
    async with app_db() as session:
        lost = await session.get(JLensLens, "jl_racehandoff1")
        won = await session.get(JLensLens, first.id)
    assert lost.import_status == "failed" and lost.import_error["code"] == "JLENS_DUPLICATE"
    assert won.gate["decision"] == "go" and won.workbench_lens_sha256 == "d" * 64 and won.slug == "tiny"


# ── review F4/F5 (2026-12-18): what a later handoff may and may not change ─────────────────────────────────────────

_ID_A = {"model": "org/m", "revision": "a" * 40}
_ID_B = {"model": "org/m", "revision": "b" * 40}


async def _handed_twice(app_db, monkeypatch, tmp_path, first: dict, second: dict):
    from miserver.api.schemas.jlens_answers import detail_answer

    _, shipped = fx.write_lens_dir(tmp_path / "snap" / "tiny")
    _hub_from(monkeypatch, tmp_path / "snap" / "tiny", [])
    async with app_db() as session:
        row = await jlens_store.import_lens(session, handoff=fx.handoff(shipped=shipped, local="d" * 64, **first))
    await jlens_store.wait_for_import(row.id)
    async with app_db() as session:
        answered = await jlens_store.import_lens(session, handoff=fx.handoff(shipped=shipped, local="d" * 64,
                                                                             **second))
        answer = detail_answer(answered)
    async with app_db() as session:
        stored = await session.get(JLensLens, row.id)
    return stored, answer


async def test_a_handoff_with_no_identity_or_override_keeps_the_rows(app_db, jroot, monkeypatch, tmp_path):
    """F4: null means the handoff does not say, never 'clear it'. Control (S3): drop the null skip; this fails."""
    override = {"approval_id": "x", "decided_in": "miworkbench"}
    stored, answer = await _handed_twice(app_db, monkeypatch, tmp_path,
                                         {"gate_decision": "go", "identity": _ID_A, "override": override},
                                         {"gate_decision": "go", "identity": None, "override": None})
    assert stored.identity == _ID_A and stored.workbench_override == override
    assert answer.identity_conflict is None


async def test_a_handoff_naming_other_weights_keeps_the_rows_identity_and_says_so(app_db, jroot, monkeypatch,
                                                                                tmp_path, caplog):
    """F5: the identity says which weights the FILE was fitted on; a handoff naming others disagrees with the file.
    The row keeps its identity, the answer carries {kept, offered}, the log names both by digest only. Control:
    let the identity be overwritten; this fails."""
    import logging

    caplog.set_level(logging.WARNING)
    stored, answer = await _handed_twice(app_db, monkeypatch, tmp_path, {"gate_decision": "go", "identity": _ID_A},
                                         {"gate_decision": "go", "identity": _ID_B})
    assert stored.identity == _ID_A
    assert answer.identity_conflict == {"kept": _ID_A, "offered": _ID_B}
    assert "a" * 40 not in caplog.text and "b" * 40 not in caplog.text  # digests, not the values


async def test_a_handoff_naming_the_same_weights_reports_no_conflict(app_db, jroot, monkeypatch, tmp_path):
    stored, answer = await _handed_twice(app_db, monkeypatch, tmp_path, {"gate_decision": "go", "identity": _ID_A},
                                         {"gate_decision": "no_go", "identity": dict(_ID_A)})
    assert stored.identity == _ID_A and stored.gate["decision"] == "no_go" and answer.identity_conflict is None
