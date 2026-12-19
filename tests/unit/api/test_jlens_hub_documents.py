"""Hub profiles (2026-12-18): `GET /api/jlens/hub-documents` and `POST /api/jlens/hub-documents/import` on the LIVE
app, against a fake Hub (the two seams `resolve_commit` and `download`, which every Hub read goes through).

Pinned: the index is read at the commit the revision resolves to; a file the index does not list, bytes that are not
the listed digest, and a lens miServer does not hold are refused with their codes and import nothing; a profile and a
watchlist import through the ordinary stores and stay inactive (not active, not armed).

Wiring: every test calls the live app, so removing a route, the router registration or the service call turns them red
(controls H1-H6 in 0xcc/reviews/hub_profiles_controls_2026-12-18.md).
"""

from __future__ import annotations

import hashlib
import json

import pytest
import sqlalchemy as sa

from miserver.core.config import settings
from miserver.db.models.jlens_profile import JLensProfile
from miserver.db.models.jlens_watchlist import JLensWatchlist
from miserver.services import jlens_hub_documents as hub
from miserver.services import jlens_mount, jlens_store
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf
from tests.support.jlens_watch_fixtures import complete_entry
from tests.unit.batch_fixtures import app_with_db, client_for
from tests.unit.services.test_jlens_gate import lens_row

LOCAL = "1" * 64
COMMIT = "c" * 40
REPO, PATH = "owner/lenses", "llama/jlens/set"


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()
    mf.clear()


class FakeHub:
    """Files by path at one commit; records every read as (commit, filename)."""

    def __init__(self, monkeypatch):
        self.files: dict[str, bytes] = {}
        self.reads: list[tuple[str, str]] = []
        self.resolved: list[tuple[str, object]] = []
        monkeypatch.setattr(hub, "resolve_commit", self._resolve)
        monkeypatch.setattr(hub, "download", self._download)

    def _resolve(self, repo_id, revision):
        self.resolved.append((repo_id, revision))
        return COMMIT

    def _download(self, repo_id, commit, filename):
        self.reads.append((commit, filename))
        if filename not in self.files:
            raise FileNotFoundError(filename)
        return self.files[filename]

    def publish(self, lens_sha, documents):
        """documents: {file: (kind, obj or raw bytes)}; writes the files and an index listing their digests."""
        entries = []
        for file, (kind, obj) in documents.items():
            raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.files[f"{PATH}/{file}"] = raw
            entries.append({"file": file, "kind": kind, "id": file.split("/")[1][:-5], "name": None,
                            "sha256": hashlib.sha256(raw).hexdigest(), "lens_sha256": lens_sha,
                            "handoff_id": "ho_0000000000000001"})
        index = {"kind": hub.INDEX_KIND, "lens": {"shipped_lens_sha256": lens_sha}, "documents": entries}
        self.files[f"{PATH}/{hub.INDEX_FILE}"] = json.dumps(index).encode()
        return index


@pytest.fixture
def fake(monkeypatch):
    return FakeHub(monkeypatch)


@pytest.fixture
async def held(app_db, jroot):
    """A resident 4-layer model, its lens imported, and a profile document bound to it."""
    loaded = mf.install()
    lens = await mf.import_lens(app_db, jroot)
    W = loaded.model.get_output_embeddings().weight.detach()
    doc = pf.profile(shipped=lens.lens_sha256, local=LOCAL, layers=[2],
                     directions=[pf.direction("w40", [40], [2], [pf.mean_row_unit(W, [40])])])
    return lens, doc


def _body(file, **kw):
    return {"repo_id": REPO, "path_in_repo": PATH, "file": file, **kw}


async def _profiles(app_db):
    async with app_db() as s:
        return (await s.execute(sa.select(JLensProfile))).scalars().all()


async def test_a_listed_profile_imports_inactive_from_the_resolved_commit(app_db, held, fake):
    lens, doc = held
    fake.publish(lens.lens_sha256, {"profiles/pr_a.json": ("profile", doc)})
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post("/api/jlens/hub-documents/import", json=_body("profiles/pr_a.json", revision="v1"))
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["kind"], data["file"], data["revision"], data["lens_id"]) == ("profile", "profiles/pr_a.json",
                                                                               COMMIT, lens.id)
    assert data["sha256"] == hashlib.sha256(json.dumps(doc).encode()).hexdigest() and data["watchlist_id"] is None
    assert fake.resolved == [(REPO, "v1")]
    assert fake.reads == [(COMMIT, f"{PATH}/{hub.INDEX_FILE}"), (COMMIT, f"{PATH}/profiles/pr_a.json")]
    (row,) = await _profiles(app_db)
    assert row.id == data["profile_id"] and row.is_active is False and row.lens_id == lens.id


async def test_the_index_lists_documents_and_whether_the_lens_is_held(app_db, held, fake):
    lens, doc = held
    fake.publish(lens.lens_sha256, {"profiles/pr_a.json": ("profile", doc)})
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/jlens/hub-documents", params={"repo_id": REPO, "path_in_repo": PATH})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert (data["revision"], data["lens_sha256"], data["lens_held"], data["lens_id"]) == (
        COMMIT, lens.lens_sha256, True, lens.id)
    assert [d["file"] for d in data["documents"]] == ["profiles/pr_a.json"]


async def test_bytes_that_are_not_the_listed_digest_are_refused(app_db, held, fake):
    lens, doc = held
    fake.publish(lens.lens_sha256, {"profiles/pr_a.json": ("profile", doc)})
    fake.files[f"{PATH}/profiles/pr_a.json"] = json.dumps({**doc, "strength": 9.0}).encode()
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post("/api/jlens/hub-documents/import", json=_body("profiles/pr_a.json"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "JLENS_SHA256_MISMATCH", r.text
    assert await _profiles(app_db) == []


async def test_a_file_the_index_does_not_list_is_refused(app_db, held, fake):
    lens, doc = held
    fake.publish(lens.lens_sha256, {"profiles/pr_a.json": ("profile", doc)})
    fake.files[f"{PATH}/profiles/pr_b.json"] = json.dumps(doc).encode()
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post("/api/jlens/hub-documents/import", json=_body("profiles/pr_b.json"))
        bad = await c.post("/api/jlens/hub-documents/import", json=_body("../config.yaml"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "JLENS_HUB_INDEX_INVALID"
    assert r.json()["error"]["details"]["reason"] == "not_listed"
    assert bad.status_code == 422 and bad.json()["error"]["details"]["reason"] == "file"
    assert await _profiles(app_db) == []


async def test_no_index_is_refused(app_db, fake):
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/jlens/hub-documents", params={"repo_id": REPO, "path_in_repo": PATH})
    assert r.status_code == 422 and r.json()["error"]["details"]["reason"] == "missing"


async def test_a_lens_not_held_is_refused_and_imports_nothing(app_db, held, fake):
    _, doc = held
    other = "e" * 64
    fake.publish(other, {"profiles/pr_a.json": ("profile", pf.variant(doc, lens={**doc["lens"],
                                                                                 "shipped_lens_sha256": other}))})
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post("/api/jlens/hub-documents/import", json=_body("profiles/pr_a.json"))
    assert r.status_code == 409, r.text
    error = r.json()["error"]
    assert error["code"] == "JLENS_HUB_LENS_NOT_HELD" and error["details"]["lens_sha256"] == other
    assert error["next"] == "miserver_import_jlens_lens"
    assert await _profiles(app_db) == []


async def test_a_document_binding_another_lens_than_its_index_is_refused(app_db, held, fake):
    lens, doc = held
    fake.publish(lens.lens_sha256, {"profiles/pr_a.json": ("profile", pf.variant(
        doc, lens={**doc["lens"], "shipped_lens_sha256": "e" * 64}))})
    async with client_for(app_with_db(app_db)) as c:
        r = await c.post("/api/jlens/hub-documents/import", json=_body("profiles/pr_a.json"))
    assert r.status_code == 422 and r.json()["error"]["details"]["reason"] == "lens_disagrees"


async def test_a_listed_watchlist_imports_unarmed_once_its_lens_is_held(app_db, fake):
    entry = complete_entry()
    shipped = entry["scoring"]["lens"]["shipped_lens_sha256"]
    fake.publish(shipped, {"watchlists/w.json": ("watchlist", entry)})
    async with client_for(app_with_db(app_db)) as c:
        refused = await c.post("/api/jlens/hub-documents/import", json=_body("watchlists/w.json"))
        async with app_db() as s:
            row = lens_row()
            row.lens_sha256 = shipped
            s.add(row)
            await s.commit()
        r = await c.post("/api/jlens/hub-documents/import", json=_body("watchlists/w.json"))
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "JLENS_HUB_LENS_NOT_HELD"
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["kind"] == "watchlist" and data["profile_id"] is None
    async with app_db() as s:
        (w,) = (await s.execute(sa.select(JLensWatchlist))).scalars().all()
    assert w.id == data["watchlist_id"] and w.armed is False and w.entry == entry


# --- review round 1 (2026-12-18): size before download, Hub failures coded, a malformed index refused -------------


def test_an_oversized_file_is_refused_before_any_byte_is_fetched(monkeypatch):
    import huggingface_hub

    from miserver.core.errors import JLensHubIndexInvalidError

    fetched = []

    class Api:
        def get_paths_info(self, repo_id, paths, revision=None, token=None):
            return [type("I", (), {"size": hub.MAX_DOCUMENT_BYTES + 1})()]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **k: fetched.append(k))
    with pytest.raises(JLensHubIndexInvalidError) as err:
        hub.download(REPO, COMMIT, f"{PATH}/profiles/big.json")
    assert err.value.details["reason"] == "too_large" and fetched == []


async def test_a_hub_failure_is_a_coded_refusal_naming_the_class_only(app_db, monkeypatch):
    def boom(repo_id, revision):
        raise RuntimeError("https://huggingface.co/api/models/secret-text 404")

    monkeypatch.setattr(hub, "resolve_commit", boom)
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/jlens/hub-documents", params={"repo_id": REPO, "path_in_repo": PATH})
    assert r.status_code == 422, r.text
    details = r.json()["error"]["details"]
    assert (details["reason"], details["file"], details["error"]) == ("hub_unreachable", None, "RuntimeError")
    assert "secret-text" not in r.text


async def test_an_index_whose_lens_is_not_an_object_is_refused(app_db, fake):
    fake.files[f"{PATH}/{hub.INDEX_FILE}"] = json.dumps({"kind": hub.INDEX_KIND, "lens": "x",
                                                          "documents": []}).encode()
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/jlens/hub-documents", params={"repo_id": REPO, "path_in_repo": PATH})
    assert r.status_code == 422 and r.json()["error"]["details"]["reason"] == "lens_sha256", r.text
