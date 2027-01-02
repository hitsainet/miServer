"""055 FTASKS 2.1-2.5: every v1-literal reader admits v2.

* `descriptor_from_row` reads the row's kind and the head's semantics from the registry (2.1, IC-055-8; M18);
* one build with a v1 and a v2 probe emits each kind in its own result, valid against the strict contract (2.2, M8);
* telemetry keeps both kinds as enum values and nothing free-text (2.3);
* the Hub service reads a v2 document with the v2 mirror and a v1 one with v1's (2.4).

And, once 070's barrier was vendored (2026-12-28): a barrier result carries `barrier_margin` under the strict contract,
and a Hub listing holding v1, MLP and barrier definitions lists all three and fetches each with its own mirror. The
status entry of an armed v1 and v2 probe is in `test_probe_events.py` (`test_each_armed_entry_carries_its_rows_kind_and_type`).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema

from miserver.api.schemas.probe import ProbeDefinitionV1
from miserver.api.schemas.probe_result import strict_schema, wire
from miserver.api.schemas.probe_v2 import ProbeDefinitionV2
from miserver.services.probe_arming import armed_probe_from_row, descriptor_from_row
from miserver.services.probe_hub_service import ProbeHubService
from miserver.services.probe_result import build_probe_results
from miserver.services.probe_runtime import ExecutionFacts, Verdict
from miserver.telemetry import allowlist
from tests.unit.score_fixtures import tiny_definition

STRICT = jsonschema.Draft202012Validator(strict_schema())
CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas"
                    / "probe-identity-cases.json").read_text())
V2_MLP = next(c["document"] for c in CASES["cases"] if c["name"] == "mlp")
V2_BARRIER = next(c["document"] for c in CASES["cases"] if c["name"] == "barrier")
V1, V2 = "mistudio.probe-definition/v1", "mistudio.probe-definition/v2"


def _row(definition: dict, probe_id: str, **extra) -> SimpleNamespace:
    model = definition["model"]
    return SimpleNamespace(
        id=probe_id, name=probe_id, definition=definition, rule=definition["aggregation"]["rule"],
        scope=definition["scope"], layer=definition["read"]["layer"], rung=2,
        threshold=definition["decision"]["threshold"], threshold_revision=1, threshold_calibration_id=None,
        basis=definition["basis"], revision=model["revision"], template_sha256=model.get("chat_template_sha256"),
        parity={"passed": True, "model": {"hf_id": model["hf_id"]}}, detector_digest=None, decision_digest=None,
        detector_digest_source=None, identity_algorithm=None, decision_revision=None, **extra)


def test_the_descriptor_reads_the_rows_kind_and_the_registrys_semantics():
    v2_row = _row(copy.deepcopy(V2_MLP), "pr_0000000000b2", definition_kind=V2, architecture_type="mlp")
    d = descriptor_from_row(v2_row)
    assert (d.definition_schema, d.score_semantics) == (V2, "raw_margin")
    v1_row = _row(tiny_definition("one", layer=0, threshold=0.0), "pr_0000000000a1")  # a row written before 051
    assert descriptor_from_row(v1_row).definition_schema == V1


def test_one_build_emits_each_kind_in_its_own_result():
    v1_armed = armed_probe_from_row(_row(tiny_definition("one", layer=0, threshold=0.0), "pr_0000000000a1"),
                                    windows=["all"])
    # The v2 head is built by 055's 4.x/5.x; here the descriptor (what the result reads) is the v2 row's.
    v2_desc = descriptor_from_row(_row(copy.deepcopy(V2_MLP), "pr_0000000000b2", definition_kind=V2, architecture_type="mlp"))
    v2_armed = dataclasses.replace(v1_armed, probe_id="pr_0000000000b2", name="pr_0000000000b2", descriptor=v2_desc)
    verdicts = [Verdict(probe_id=p.probe_id, name=p.name, rung=2, rung_language="detects on unseen tasks",
                        scored=True, score=0.5, threshold=0.0, fires=True, n_scored_tokens=3, threshold_revision=1)
                for p in (v1_armed, v2_armed)]
    context = SimpleNamespace(request_id="chatcmpl-1", probes=[v1_armed, v2_armed], session=None, trace=None,
                              execution=ExecutionFacts("transformers", "serial"))
    data = [wire(r) for r in build_probe_results(verdicts, context)]
    for item in data:
        STRICT.validate(item)
    assert {d["probe_id"]: d["definition_schema"] for d in data} == {"pr_0000000000a1": V1, "pr_0000000000b2": V2}
    assert {d["score_semantics"] for d in data} == {"raw_margin"}


def test_telemetry_keeps_both_kinds_and_drops_free_text():
    key = allowlist.RESULT_PREFIX + "definition_schema"
    for kind in (V1, V2):
        kept, dropped = allowlist.filter("log_result", {key: kind})
        assert (kept, dropped) == ({key: kind}, 0)
    kept, dropped = allowlist.filter("log_result", {key: "a free text kind"})
    assert (kept, dropped) == ({}, 1)


def test_the_hub_reads_each_kind_with_its_own_mirror():
    hub = ProbeHubService.__new__(ProbeHubService)
    assert hub.definition_model(copy.deepcopy(V2_MLP)) is ProbeDefinitionV2
    assert hub.definition_model(tiny_definition("one", layer=0, threshold=0.0)) is ProbeDefinitionV1


def test_a_barrier_result_carries_barrier_margin():
    """2.5: a v2 `barrier_mlp` row's result names its kind and `barrier_margin`, valid against the strict contract."""
    v1_armed = armed_probe_from_row(_row(tiny_definition("one", layer=0, threshold=0.0), "pr_0000000000a1"),
                                    windows=["all"])
    barrier_desc = descriptor_from_row(_row(copy.deepcopy(V2_BARRIER), "pr_0000000000c3", definition_kind=V2,
                                            architecture_type="barrier_mlp"))
    assert (barrier_desc.definition_schema, barrier_desc.score_semantics) == (V2, "barrier_margin")
    barrier = dataclasses.replace(v1_armed, probe_id="pr_0000000000c3", name="pr_0000000000c3", descriptor=barrier_desc)
    verdicts = [Verdict(probe_id=p.probe_id, name=p.name, rung=2, rung_language="detects on unseen tasks",
                        scored=True, score=-0.25, threshold=0.0, fires=False, n_scored_tokens=3, threshold_revision=1)
                for p in (v1_armed, barrier)]
    context = SimpleNamespace(request_id="chatcmpl-2", probes=[v1_armed, barrier], session=None, trace=None,
                              execution=ExecutionFacts("transformers", "serial"))
    data = {d["probe_id"]: d for d in (wire(r) for r in build_probe_results(verdicts, context))}
    for item in data.values():
        STRICT.validate(item)
    assert (data["pr_0000000000c3"]["definition_schema"], data["pr_0000000000c3"]["score_semantics"]) == \
        (V2, "barrier_margin")
    assert data["pr_0000000000a1"]["score_semantics"] == "raw_margin"
    key = allowlist.RESULT_PREFIX + "score_semantics"
    assert allowlist.filter("log_result", {key: "barrier_margin"}) == ({key: "barrier_margin"}, 0)


async def test_a_hub_listing_with_both_kinds_lists_both_and_reads_each_with_its_mirror(tmp_path):
    """2.5: the listing is kind-blind (manifest rows by suffix), so v1, MLP and barrier definitions are all listed; each
    fetched file is read by its own kind's mirror."""
    docs = {"one.probe.json": tiny_definition("one", layer=0, threshold=0.0),
            "mlp.probe.json": copy.deepcopy(V2_MLP), "barrier.probe.json": copy.deepcopy(V2_BARRIER)}
    for name, doc in docs.items():
        (tmp_path / name).write_text(json.dumps(doc))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps({"file": n, "name": n.split(".")[0]}) + "\n" for n in docs))

    def download(repo_id, filename, revision, cache_dir):
        return str(manifest if filename == "manifest.jsonl" else tmp_path / filename)

    with patch("miserver.services.cluster_hub_service.settings") as st, \
            patch("miserver.services.cluster_hub_service._list_repo_files_sync",
                  return_value=["manifest.jsonl", *docs]), \
            patch("miserver.services.cluster_hub_service._download_file_sync", side_effect=download):
        st.PROBE_HUB_CACHE_TTL_S = 300
        st.PROBE_HUB_TAG = "mistudio-probe-definition"
        st.SAE_CACHE_DIR = str(tmp_path)
        hub = ProbeHubService()
        listed = await hub.list_definitions("org/mixed")
        assert {r.file for r in listed} == set(docs)
        models = {name: type((await hub.fetch_definition("org/mixed", name))[0]) for name in docs}
    assert models == {"one.probe.json": ProbeDefinitionV1, "mlp.probe.json": ProbeDefinitionV2,
                      "barrier.probe.json": ProbeDefinitionV2}
