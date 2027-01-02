"""Every encode case through all five served paths (ENH-018 049, FR-049.4 to .7; FTASKS 2.1, 3.5).

The five paths (049 FTDD section 3) and their path kinds (057 FTDD 4.1):

| path | kind | entry point driven here |
|---|---|---|
| monitoring | full_width | `SAEHooker.install` on a tiny model, a real forward, the monitoring capture |
| request activations | full_width | `RequestActivationCapture.observe` (per-request `return_sae_activations`) |
| cluster sensing | member_slice | `arm_sensing` + `_sense` (the hook's own call), acts read at the hit buffer |
| edge sensing | member_slice | `arm_edge_sensing` + `_sense_edges`, acts read at the matcher |
| probe slice | member_slice | `SaeFeatureSlice.load` on the case's weights file |

Every SAE is loaded by `SAELoader.load` from the files a download leaves, so the cfg-to-rule wiring
is under test too. The tolerance is the DOCUMENT's: this runner holds no literal (057 D6).

Two documents run: the vendored golden file `docs/schemas/sae-encode-cases.json` (miWorkbench 057),
and local reference cases (`tests/unit/sae_encode_fixtures.py`). The golden tests FAIL while the file
is absent: it is the contract, and 049-A does not ship without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
import torch
import torch.nn as nn

from miserver.ml.sae_encode import ENCODE_RULES, SaeEncodeUnsupported, attach_block
from miserver.ml.sae_hooker import SAEHooker
from miserver.ml.sae_loader import SAELoader
from miserver.ml.sae_wrapper import CircuitSensingConfig, SensingConfig
from miserver.ml.edge_sensing import EdgeSensingRequestContext
from miserver.api.schemas.miserver_extension import ReturnSaeActivations
from miserver.services.probe_sae_slice import SaeFeatureSlice
from miserver.services.request_activations import RequestActivationCapture
from tests.unit.sae_encode_fixtures import (
    GOLDEN_PATH,
    expectation,
    golden_document,
    local_document,
    write_sae_dir,
)

# ── the five paths ─────────────────────────────────────────────────────────────────


class _Identity(nn.Module):
    def forward(self, x):  # the residual passes through, so the hook reads `x` itself
        return x


def _tiny_model() -> nn.Module:
    inner = nn.Module()
    inner.layers = nn.ModuleList([_Identity()])
    model = nn.Module()
    model.model = inner
    return model


def _load(sae_dir: Path):
    return SAELoader().load(sae_dir, device="cpu", dtype=torch.float32)


def path_monitoring(sae_dir: Path, x: torch.Tensor) -> torch.Tensor:
    sae = _load(sae_dir)
    model = _tiny_model()
    handle = SAEHooker().install(model, 0, sae)
    try:
        sae.enable_monitoring(True)
        with torch.no_grad():
            model.model.layers[0](x.unsqueeze(0))
        return sae.get_feature_activations_for_item(0)
    finally:
        handle.remove()


def path_request_activations(sae_dir: Path, x: torch.Tensor) -> torch.Tensor:
    sae = _load(sae_dir)
    cap = RequestActivationCapture(
        spec=ReturnSaeActivations(top_k=sae.d_sae, positions="all"), n_prompt=x.shape[0],
        sae=sae, sae_id="case", layer=0, read_point="post_steering")
    cap.observe(x.unsqueeze(0), "post")
    dense = torch.zeros(x.shape[0], sae.d_sae)
    for row in cap.kept:
        dense[row.position, torch.tensor(row.indices)] = torch.tensor(row.values)
    return dense


def path_cluster_sensing(sae_dir: Path, x: torch.Tensor) -> torch.Tensor:
    sae = _load(sae_dir)
    members = list(range(sae.d_sae))
    sae.arm_sensing(SensingConfig(
        profile_id="case", member_indices=members,
        # -inf: every member "fires" at every position, so the hit buffer sees every code.
        thresholds=torch.full((len(members),), float("-inf")), threshold_mode="epsilon_max",
        min_k=1, context_tokens=0, max_events_per_request=10_000))
    seen: dict[int, torch.Tensor] = {}

    def spy(hot_positions, acts_hot, fired_hot):  # observe the encode, not a re-computation
        for row, pos in enumerate(hot_positions):
            seen[pos] = acts_hot[row].float()

    sae._append_sensing_hits = spy
    sae.begin_sensing_request("case")
    with torch.no_grad():
        sae._sense(x.unsqueeze(0))
    assert sorted(seen) == list(range(x.shape[0])), "the sensing pass did not run"
    return torch.stack([seen[p] for p in range(x.shape[0])])


def path_edge_sensing(sae_dir: Path, x: torch.Tensor) -> torch.Tensor:
    sae = _load(sae_dir)
    members = list(range(sae.d_sae))
    config = CircuitSensingConfig(
        circuit_id="case", layer=0, member_indices=members,
        thresholds=torch.full((len(members),), float("-inf")), threshold_mode="epsilon_max",
        edges=[], max_token_lag=4, context_tokens=0)
    sae.arm_edge_sensing(config)
    seen: list[torch.Tensor] = []
    sae._match_edges = lambda base, seq_len, acts_cpu, fired_cpu: seen.append(acts_cpu)
    sae.bind_context(EdgeSensingRequestContext(request_id="case", circuit_ids=frozenset({"case"}), cap=20))
    sae.begin_edge_sensing_request("case")
    with torch.no_grad():
        sae._sense_edges(x.unsqueeze(0))
    assert len(seen) == 1, "the edge-sensing pass did not reach the matcher"
    return seen[0]


def path_probe_slice(sae_dir: Path, x: torch.Tensor) -> torch.Tensor:
    # The probe definition states the SAE as miWorkbench records it: architecture, activation,
    # normalisation and centring, all from the same export cfg.
    cfg = SAELoader().load_config(sae_dir)
    params = SAELoader().encode_params_for(sae_dir)
    weights = next(sae_dir.glob("*.safetensors"), None) or next(sae_dir.glob("*.npz"))
    slice_ = SaeFeatureSlice.load(
        weights, list(range(cfg.d_sae)), architecture=cfg.architecture or "standard",
        activation_fn=cfg.activation_fn_str, normalization_mode=cfg.normalize_activations,
        centred=params.centred)
    return slice_.encode(x)


PATHS: dict[str, tuple[str, Callable[[Path, torch.Tensor], torch.Tensor]]] = {
    "monitoring": ("full_width", path_monitoring),
    "request_activations": ("full_width", path_request_activations),
    "cluster_sensing": ("member_slice", path_cluster_sensing),
    "edge_sensing": ("member_slice", path_edge_sensing),
    "probe_slice": ("member_slice", path_probe_slice),
}

#: The five paths of 049 FTDD section 3. Removing one from `PATHS` fails `test_every_path_runs`.
FIVE_PATHS = frozenset(
    {"monitoring", "request_activations", "cluster_sensing", "edge_sensing", "probe_slice"})


def run_case(doc: dict[str, Any], case: dict[str, Any], tmp_path: Path) -> list[str]:
    """Run one case on every path; return the list of mismatches (empty when all agree)."""
    tol = doc["tolerance"]
    sae_dir = write_sae_dir(tmp_path / case["id"], case)
    problems = []
    for name, (kind, run) in PATHS.items():
        want = expectation(case, kind)
        try:
            # Every served path reads the SAE at the layer its cfg names; `attach_sae` checks that layer
            # (`attach_block`) before anything runs, so the runner asks the same question first.
            cfg = SAELoader().load_config(sae_dir)
            attach_block(SAELoader().encode_params_for(sae_dir), cfg.hook_layer)
            got = run(sae_dir, torch.tensor(case["x"], dtype=torch.float32)) \
                if "x" in case else run(sae_dir, torch.zeros(1, int(case["cfg"]["d_in"])))
        except SaeEncodeUnsupported as refusal:
            if want["outcome"] != "refused":
                problems.append(f"{name}: refused {refusal.reason}, expected served")
            elif (refusal.code, refusal.reason) != (want.get("code", refusal.code),
                                                    want.get("reason", refusal.reason)):
                problems.append(f"{name}: refused {refusal.code}/{refusal.reason}, expected "
                                f"{want.get('code')}/{want.get('reason')}")
            continue
        if want["outcome"] != "served":
            problems.append(f"{name}: served, expected refused {want.get('reason')}")
            continue
        z = torch.tensor(case["z"], dtype=torch.float32)
        if not torch.allclose(got.float(), z, atol=tol["atol"], rtol=tol["rtol"]):
            worst = (got.float() - z).abs().max().item()
            l0_got = int((got != 0).sum().item())
            problems.append(f"{name}: codes differ (worst {worst:.3g}; L0 {l0_got} vs "
                            f"{int((z != 0).sum().item())})")
    return problems


def _ids(doc):
    return [c["id"] for c in doc["cases"]] if doc else []


LOCAL = local_document()
GOLDEN = golden_document()


# ── local reference cases (run before the golden file exists) ───────────────────────


@pytest.mark.parametrize("case", LOCAL["cases"] + LOCAL["refusals"],
                         ids=[c["id"] for c in LOCAL["cases"] + LOCAL["refusals"]])
def test_local_case_on_every_path(case, tmp_path):
    assert run_case(LOCAL, case, tmp_path) == []


def test_every_path_runs():
    """The runner drives exactly the five paths; dropping one is red."""
    assert frozenset(PATHS) == FIVE_PATHS


def test_every_rule_pair_has_a_local_case():
    covered = set()
    for case in LOCAL["cases"]:
        arch = case["cfg"].get("architecture", "standard")
        covered.add((arch, case["cfg"].get("activation_fn_str")))
    assert set(ENCODE_RULES) <= covered, set(ENCODE_RULES) - covered


def test_the_runner_reads_the_documents_tolerance(tmp_path):
    """A tolerance tighter than a perturbation makes the same case red: the number comes from the doc."""
    case = dict(next(c for c in LOCAL["cases"] if c["id"] == "standard_cnr"))
    case["z"] = [[v + 1e-3 if v else v for v in row] for row in case["z"]]
    assert run_case({**LOCAL, "tolerance": {"atol": 1e-2, "rtol": 0.0}}, case, tmp_path / "a") == []
    assert run_case({**LOCAL, "tolerance": {"atol": 1e-6, "rtol": 0.0}}, case, tmp_path / "b") != []


# ── the golden file (miWorkbench 057) ───────────────────────────────────────────────


def _require_golden():
    if GOLDEN is None:
        pytest.fail(f"{GOLDEN_PATH.name} is not vendored yet: copy miWorkbench 057's published file "
                    "byte-identical to docs/schemas/ (049 FTASKS 2.1)")
    return GOLDEN


def test_golden_file_is_vendored():
    _require_golden()


@pytest.mark.parametrize("index", range(len(GOLDEN["cases"]) if GOLDEN else 0),
                         ids=_ids(GOLDEN))
def test_golden_case_on_every_path(index, tmp_path):
    doc = _require_golden()
    assert run_case(doc, doc["cases"][index], tmp_path) == []


@pytest.mark.parametrize("index", range(len(GOLDEN["refusals"]) if GOLDEN else 0),
                         ids=[r["id"] for r in GOLDEN["refusals"]] if GOLDEN else [])
def test_golden_refusal_on_every_path(index, tmp_path):
    doc = _require_golden()
    refusal = doc["refusals"][index]
    if "weights" not in refusal:  # a shape-only refusal: zeros under the keys and shapes it names
        refusal = {**refusal, "weights": {key: torch.zeros(*shape).tolist()
                                          for key, shape in refusal["weight_shapes"].items()}}
    assert run_case(doc, refusal, tmp_path) == []
    if "resolved_layer" in refusal:  # the refusal names the block the SAE must be attached at
        from miserver.ml.sae_loader import SAELoader as _L

        sae_dir = write_sae_dir(tmp_path / "named", refusal)
        with pytest.raises(SaeEncodeUnsupported) as err:
            attach_block(_L().encode_params_for(sae_dir), _L().load_config(sae_dir).hook_layer)
        assert f"layer {refusal['resolved_layer']}" in err.value.details["next"]


def test_every_rule_pair_has_a_golden_case():
    """049's table and 057's cases agree: a pair in ENCODE_RULES that no golden case covers is red."""
    doc = _require_golden()
    covered = {(c["cfg"].get("architecture", "standard"), c["cfg"].get("activation_fn_str"))
               for c in doc["cases"]}
    assert set(ENCODE_RULES) <= covered, set(ENCODE_RULES) - covered


def test_golden_tolerance_is_the_agreed_one():
    doc = _require_golden()
    assert set(doc["tolerance"]) >= {"atol", "rtol"}
    assert set(doc["path_kinds"]) == {"full_width", "member_slice"}
