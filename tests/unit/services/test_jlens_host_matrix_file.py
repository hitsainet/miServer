"""ENH-016 048 task 2.4a / 046 5.3a: `host_matrix` re-checks the lens FILE (M44): on a real imported and mounted lens,
a changed file raises `JLENS_NOT_MOUNTED` (`reason: lens_changed`) and unmounts the lens; an unchanged one answers the
file's `J[layer]` and places nothing."""

from __future__ import annotations

import pytest
import torch

from miserver.core.config import settings
from miserver.core.errors import JLensNotMountedError
from miserver.services import jlens_mount, jlens_store
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf

pytestmark = pytest.mark.usefixtures("app_db")


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    yield root
    jlens_mount.reset_for_tests()


async def test_host_matrix_on_a_real_lens_then_a_changed_file_unmounts(app_db, jroot):
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    pf.mount_host(row.id, row.lens_sha256, mf.host_of(p), slug=row.slug, size=int(row.size_bytes),
                  mtime_ns=int(row.file_mtime_ns))
    assert torch.equal(jlens_mount.host_matrix(row.lens_sha256, 2), p["J"][2])
    assert jlens_mount.placed_count() == 0
    path = jroot / "lenses" / row.lens_sha256 / f"{row.slug}_jacobian_lens.pt"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(JLensNotMountedError) as info:
        jlens_mount.host_matrix(row.lens_sha256, 2)
    assert info.value.details["reason"] == "lens_changed"
    assert jlens_mount.get(row.id) is None
    await jlens_mount.settle()


async def test_host_matrix_on_an_imported_unmounted_lens_refuses_and_places_nothing(app_db, jroot):
    """046 5.3a: an imported lens that is not mounted answers JLENS_NOT_MOUNTED; no call places a layer."""
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    assert jlens_mount.get(row.id) is None
    with pytest.raises(JLensNotMountedError) as info:
        jlens_mount.host_matrix(row.lens_sha256, 2)
    assert info.value.details["lens_sha256"] == row.lens_sha256
    assert jlens_mount.placed_count() == 0
    pf.mount_host(row.id, row.lens_sha256, mf.host_of(p), slug=row.slug, size=int(row.size_bytes),
                  mtime_ns=int(row.file_mtime_ns))
    for layer in sorted(mf.host_of(p)):
        assert torch.equal(jlens_mount.host_matrix(row.lens_sha256, layer), p["J"][layer])
    assert jlens_mount.placed_count() == 0
