"""ENH-016 048 tasks 2.4, 2.4a, 2.4b (FR-048.3, FR-048.4; R1, R8-final): directions recomputed from their own
sources, the carried tolerance, the shape rules, the bytes, and `jlens_mount.host_matrix`.

The cases are the STAGED `tests/fixtures/jlens/jlens-profile-cases.staged.json` (generator
`tests/support/make_jlens_profile_cases.py`, float64 NumPy from the basis definitions, never this module). The byte-
identity pin against miWorkbench's `jlens-handoff-cases.json` waits for its push (FTASKS 0.3 ⏸).

NCs (0xcc/reviews/048_controls_2026-12-10.md): M33 (pull-back arm removed), M34 (pull-back recomputed from the row),
M35 (lens resolved by slug), M37 (carried min replaced by 0.9999), M38 (vector-count check dropped), M39 (positions
agreement dropped), M44 (`host_matrix` skips the file re-check).
"""

from __future__ import annotations

import pytest
import torch

from miserver.api.schemas.jlens_handoff import JLensInterventionProfileV1
from miserver.core.errors import (
    JLensDirectionBasisUnsupportedError,
    JLensDirectionMismatchError,
    JLensLayerNotFittedError,
    JLensNotMountedError,
)
from miserver.services import jlens_directions as jd
from miserver.services import jlens_mount
from tests.support import jlens_profile_fixtures as pf

SHIP = "2" * 64
LOCAL = "1" * 64
OTHER = "9" * 64
VOCAB = 32


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    jlens_mount.reset_for_tests()
    monkeypatch.setattr(jlens_mount, "_file_ok", lambda lens: True)  # these lenses have no file; M44 uses a real one
    yield
    jlens_mount.reset_for_tests()


def _model_for(case) -> object:
    W = torch.zeros(VOCAB, case["d_model"])
    for i, row in case["unembedding_rows"].items():
        W[int(i)] = torch.tensor(row)
    return pf.stub_model(W)


def _host(case) -> dict[int, torch.Tensor]:
    return {int(L): torch.tensor(m, dtype=torch.float32) for L, m in case.get("lens", {}).items()}


def _doc(case, *, basis=None, vectors=None, tol=0.9999, positions="all", layers=None):
    vecs = vectors if vectors is not None else [torch.tensor(v) for v in case["expected"]["values"]]
    layers = layers or case["layers"]
    d = pf.direction("tok", case["token_ids"], layers, vecs, basis=basis or case["direction_basis"],
                     positions=positions)
    return JLensInterventionProfileV1.model_validate(
        pf.profile(shipped=SHIP, local=LOCAL, directions=[d], layers=layers, tol_min=tol))


# --- the cases (2.4, 2.4a) ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(pf.cases()))
def test_each_case_recomputes_to_its_pinned_vector_and_sha256(name):
    case = pf.cases()[name]
    pf.mount_host("jl_a", SHIP, _host(case))
    model = _model_for(case)
    for i, layer in enumerate(case["layers"]):
        got = jd.recompute(case["direction_basis"], model, case["token_ids"], SHIP, layer)
        want = torch.tensor(case["expected"]["values"][0 if len(case["expected"]["values"]) == 1 else i])
        assert torch.allclose(got, want.float(), rtol=1e-5, atol=1e-5)
    doc = _doc(case)
    for d, v in zip(doc.directions[0].vectors, case["expected"]["vectors"]):
        assert (d.sha256, d.data_b64) == (v["sha256"], v["data_b64"])
    results = jd.check(doc, model)
    assert [r.layer for r in results] == case["layers"] and all(r.ok for r in results)


def test_the_pullback_fixture_is_not_the_unembedding_row_so_relabelling_it_is_refused():
    """M34's guard: the fixture J is a seeded non-identity, so the pull-back and the row differ far below 0.9999."""
    case = pf.cases()["pullback_one_layer"]
    model = _model_for(case)
    row = jd.mean_row(model, case["token_ids"])
    pull = torch.tensor(case["expected"]["values"][0])
    assert float(torch.dot(row / row.norm(), pull.float())) < 0.99
    pf.mount_host("jl_a", SHIP, _host(case))
    with pytest.raises(JLensDirectionMismatchError) as info:
        jd.check(_doc(case, basis="unembedding_row_mean_unit"), model)
    assert info.value.details["token"] == "tok" and info.value.details["layer"] == case["layers"][0]
    assert info.value.details["basis"] == "unembedding_row_mean_unit"


def test_a_pullback_reads_the_lens_by_the_profiles_sha256_once_per_direction_and_layer(monkeypatch):
    """Two lenses mounted (the other one first, same slug): a spy on host_matrix records the profile's shipped SHA-256
    and each layer, exactly once per (direction, layer). M35."""
    case = pf.cases()["pullback_two_layers_multi_piece"]
    host = _host(case)
    pf.mount_host("jl_other", OTHER, {L: torch.eye(case["d_model"]) for L in host})
    pf.mount_host("jl_a", SHIP, host)
    calls = []
    real = jlens_mount.host_matrix
    monkeypatch.setattr(jlens_mount, "host_matrix", lambda sha, layer: calls.append((sha, layer)) or real(sha, layer))
    jd.check(_doc(case), _model_for(case))
    assert calls == [(SHIP, L) for L in case["layers"]]


def test_a_pullback_with_its_lens_unmounted_is_refused_not_mounted():
    case = pf.cases()["pullback_one_layer"]
    with pytest.raises(JLensNotMountedError) as info:
        jd.check(_doc(case), _model_for(case))
    assert info.value.details["lens_sha256"] == SHIP


def test_a_perturbed_vector_is_refused_naming_token_and_layer():
    case = pf.cases()["unembedding_single_piece"]
    v = torch.tensor(case["expected"]["values"][0]).float()
    bent = v + 1e-2 * torch.tensor([1.0, -1, 1, -1, 1, -1, 1, -1])
    with pytest.raises(JLensDirectionMismatchError) as info:
        jd.check(_doc(case, vectors=[bent], tol=0.99999), _model_for(case))
    assert info.value.details["token"] == "tok" and info.value.details["layer"] == case["layers"][0]


def test_a_model_without_output_embeddings_is_refused_naming_it():
    class NoHead:
        def get_output_embeddings(self):
            return None

    with pytest.raises(JLensDirectionBasisUnsupportedError) as info:
        jd.mean_row(NoHead(), [1])
    assert info.value.details["reason"] == "no_output_embeddings" and info.value.details["model"] == "NoHead"


# --- the carried tolerance and the shape (2.4b, R8-final) -----------------------------------------------------


def test_a_stricter_carried_min_refuses_vectors_that_pass_at_0_9999():
    """M37: the carried `min` is the one applied."""
    case = pf.cases()["unembedding_single_piece"]
    model = _model_for(case)
    v = torch.tensor(case["expected"]["values"][0]).float()
    near = pf.unit(v + 3e-3 * torch.tensor([1.0, -1, 1, -1, 1, -1, 1, -1]))
    cos = float(torch.dot(near, v))
    assert 0.9999 < cos < 0.999999
    assert all(r.ok for r in jd.check(_doc(case, vectors=[near], tol=0.9999), model))
    with pytest.raises(JLensDirectionMismatchError) as info:
        jd.check(_doc(case, vectors=[near], tol=0.999999), model)
    assert info.value.details["min"] == 0.999999


def test_a_pullback_with_three_layers_and_two_vectors_is_refused_vector_count():
    """M38."""
    case = pf.cases()["pullback_two_layers_multi_piece"]
    vecs = [torch.tensor(v) for v in case["expected"]["values"]]
    with pytest.raises(JLensDirectionBasisUnsupportedError) as info:
        jd.shape_check(_doc(case, vectors=vecs, layers=[1, 2, 5]))
    assert info.value.details["reason"] == "vector_count"
    assert (info.value.details["vectors"], info.value.details["layers"]) == (2, [1, 2, 5])


@pytest.mark.parametrize("n", [1, 3])
def test_an_unembedding_direction_with_one_or_one_per_layer_vectors_passes(n):
    case = pf.cases()["unembedding_single_piece"]
    v = torch.tensor(case["expected"]["values"][0])
    doc = _doc(case, vectors=[v] * n, layers=[1, 2, 5])
    assert jd.shape_check(doc) == "all"
    assert len(jd.check(doc, _model_for(case))) == 3


def test_an_unembedding_direction_with_two_vectors_for_three_layers_is_refused():
    case = pf.cases()["unembedding_single_piece"]
    v = torch.tensor(case["expected"]["values"][0])
    with pytest.raises(JLensDirectionBasisUnsupportedError) as info:
        jd.shape_check(_doc(case, vectors=[v, v], layers=[1, 2, 5]))
    assert info.value.details["reason"] == "vector_count"


def test_directions_with_different_positions_are_refused_positions_disagree():
    """M39."""
    case = pf.cases()["unembedding_single_piece"]
    v = [torch.tensor(case["expected"]["values"][0])]
    a = pf.direction("a", [7], [2], v, positions="prompt")
    b = pf.direction("b", [7], [2], v, positions="all")
    doc = JLensInterventionProfileV1.model_validate(
        pf.profile(shipped=SHIP, local=LOCAL, directions=[a, b], layers=[2]))
    with pytest.raises(JLensDirectionBasisUnsupportedError) as info:
        jd.shape_check(doc)
    assert info.value.details == {"reason": "positions_disagree", "positions": ["all", "prompt"]}


def test_altered_bytes_are_refused_sha256():
    case = pf.cases()["unembedding_single_piece"]
    raw = pf.profile(shipped=SHIP, local=LOCAL, layers=case["layers"], directions=[
        pf.direction("tok", case["token_ids"], case["layers"], [torch.tensor(case["expected"]["values"][0])])])
    raw["directions"][0]["vectors"][0]["sha256"] = "0" * 64
    with pytest.raises(JLensDirectionMismatchError) as info:
        jd.verify_bytes(JLensInterventionProfileV1.model_validate(raw))
    assert info.value.details["reason"] == "sha256" and info.value.details["token"] == "tok"


# --- host_matrix (046 FR-046.15a, built here; 2.4a) -----------------------------------------------------------


def test_host_matrix_returns_the_host_copy_by_sha256_and_places_nothing():
    J = torch.randn(4, 4)
    pf.mount_host("jl_a", SHIP, {3: J})
    assert jlens_mount.host_matrix(SHIP, 3) is not None
    assert torch.equal(jlens_mount.host_matrix(SHIP, 3), J)
    assert jlens_mount.placed_count() == 0
    with pytest.raises(JLensLayerNotFittedError):
        jlens_mount.host_matrix(SHIP, 2)
    with pytest.raises(JLensNotMountedError):
        jlens_mount.host_matrix(OTHER, 3)
