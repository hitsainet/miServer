"""ENH-016 046 IC-046-18, FTASKS 9.9: the J-Lens acceptance harness (`tests/hardware/jlens_acceptance.py`), on the
CPU, against the fake server `tests/hardware/jlens_fake_server.py`.

What must hold, and why each test exists:

* the arguments refuse before any call (exit 2): a section a later feature adds (047 `watchlist`, 048 `profile`), a
  mount with no import source or with two, a readout with no lens and no mount, a readout with no prompt;
* the window is read-only and blocks the run (exit 1, no write made) on every kind of work in flight: the cutover
  preflight's conditions, a request in flight (a WARN at a cutover, a FAIL here), the wrong resident model, a server
  with no served identity, an empty record of who checked that the node is idle;
* a clean dry run passes and its record carries what 13.3 and 13.4 need: times in US Eastern, the card UUID, the model
  and its served identity, the lens's SHA-256, the override's approval id, the overlap with miWorkbench's readout;
* each server defect turns a step to FAIL and the exit to 1, and the record is still written; a missing
  miWorkbench readout is a FAIL, never a pass by omission.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests" / "hardware"))
import cutover_fake_server as cutover_fake  # noqa: E402
import jlens_acceptance as ja  # noqa: E402
import jlens_fake_server as fake_mod  # noqa: E402

IDLE = "operator, 2026-12-10 10:00 ET, nvidia-smi and miForge/miWorkbench job lists empty"
PROMPT = "The capital of France is"


@pytest.fixture(autouse=True)
def _no_poll_wait(monkeypatch):
    monkeypatch.setattr(ja, "POLL_S", 0.0)


@pytest.fixture
def fake():
    server = fake_mod.JLensFakeServer().start()
    yield server
    server.stop()


@pytest.fixture
def workbench(tmp_path):
    path = tmp_path / "wb_readout.json"
    path.write_text(json.dumps({"layers": {str(layer): fake_mod.TOKENS for layer in fake_mod.FITTED}}))
    return path


def argv(fake, out, *extra, sections=("mount", "readout")):
    return ["--base", fake.base, *[a for s in sections for a in ("--section", s)],
            "--model", fake_mod.MODEL, "--node-idle-checked-by", IDLE, "--cards-from", "status",
            "--out", str(out), *extra]


def full(fake, out, workbench, *extra):
    return argv(fake, out, "--hub-repo", "org/lenses", "--hub-path", "tiny", "--override", "watch",
                "--override-reason", "BR-028 step 1, ungated lens", "--prompt", PROMPT,
                "--workbench-readout", str(workbench), *extra)


def record(out: Path) -> dict:
    files = sorted(out.glob("jlens_acceptance_*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text())


def steps(doc: dict) -> dict[str, dict]:
    return {s["step"]: s for s in doc["steps"]}


def writes(fake) -> list[tuple[str, str]]:
    return [(m, p) for m, p, _ in fake.bodies if m != "GET"]


# ── arguments ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("section,feature", [("watchlist", "047"), ("profile", "048")])
def test_a_section_a_later_feature_adds_is_refused_before_any_call(fake, tmp_path, section, feature, capsys):
    code = ja.main(argv(fake, tmp_path, "--lens-id", fake_mod.LENS_ID, "--prompt", PROMPT, sections=(section,)))
    assert code == 2
    assert feature in capsys.readouterr().err
    assert sum(fake.calls.values()) == 0
    assert not list(tmp_path.glob("*.json"))


def test_all_is_every_built_section():
    args = ja.parse_args(["--base", "http://x", "--section", "all", "--model", "m", "--node-idle-checked-by", IDLE,
                          "--local-path", "lens", "--prompt", PROMPT])
    assert args.sections == ["mount", "readout"]


@pytest.mark.parametrize("extra,why", [
    ((), "exactly one import source"),
    (("--hub-repo", "o/r", "--hub-path", "p", "--local-path", "x"), "exactly one import source"),
    (("--hub-repo", "o/r"), "--hub-path"),
    (("--local-path", "x", "--override", "watch"), "--override-reason"),
    (("--local-path", "x", "--lens-id", "jl_0123456789ab"), "--lens-id"),
])
def test_mount_argument_refusals(fake, tmp_path, extra, why, capsys):
    assert ja.main(argv(fake, tmp_path, *extra, sections=("mount",))) == 2
    assert why in capsys.readouterr().err
    assert sum(fake.calls.values()) == 0


def test_a_readout_alone_needs_a_lens_and_a_prompt(fake, tmp_path, capsys):
    assert ja.main(argv(fake, tmp_path, "--prompt", PROMPT, sections=("readout",))) == 2
    assert "--lens-id" in capsys.readouterr().err
    assert ja.main(argv(fake, tmp_path, "--lens-id", fake_mod.LENS_ID, sections=("readout",))) == 2
    assert "--prompt" in capsys.readouterr().err
    assert sum(fake.calls.values()) == 0


# ── the window ─────────────────────────────────────────────────────────────────────────────────────────────


def _blocked(fake, tmp_path, workbench, check):
    code = ja.main(full(fake, tmp_path, workbench))
    doc = record(tmp_path)
    failed = [w["check"] for w in doc["window"] if w["status"] == "FAIL"]
    assert code == 1
    assert check in failed, doc["window"]
    assert doc["steps"] == []
    assert writes(fake) == [], "the window is read-only: nothing may be written when it is not clear"


@pytest.mark.parametrize("condition", sorted(cutover_fake.PREFLIGHT_CONDITIONS))
def test_work_in_flight_blocks_the_window_before_any_write(fake, tmp_path, workbench, condition):
    fake.busy.add(condition)
    _blocked(fake, tmp_path, workbench, cutover_fake.PREFLIGHT_CONDITIONS[condition])


@pytest.mark.parametrize("defect,check", [
    ("inference_in_flight", "inference"),
    ("other_model_resident", "resident_model"),
    ("no_served_identity", "served_identity"),
])
def test_the_window_blocks_on_its_own_checks(fake, tmp_path, workbench, defect, check):
    fake.jdefects.add(defect)
    _blocked(fake, tmp_path, workbench, check)


def test_an_empty_node_idle_record_blocks(fake, tmp_path, workbench):
    args = full(fake, tmp_path, workbench)
    args[args.index("--node-idle-checked-by") + 1] = "  "
    assert ja.main(args) == 1
    doc = record(tmp_path)
    assert {"status": "FAIL", "check": "node_idle", "detail": "no record that the node is idle"} in doc["window"]
    assert writes(fake) == []


# ── a clean run and its record ─────────────────────────────────────────────────────────────────────────────


def test_a_clean_dry_run_passes_and_records_what_13_3_needs(fake, tmp_path, workbench):
    code = ja.main(full(fake, tmp_path, workbench, "--unload-check"))
    doc = record(tmp_path)
    s = steps(doc)
    assert code == 0, doc
    assert list(s) == ["import", "validation_at_import", "gate", "override_watch", "mount", "placement", "readout",
                       "cross_implementation", "revoke_watch", "unmount", "unload_with_lens_mounted"]
    assert all(step["pass"] for step in doc["steps"])
    assert doc["kind"] == "miserver.jlens-acceptance-record/v1"
    assert all(t.endswith((" EST", " EDT")) for t in [doc["started_at_et"], doc["finished_at_et"]]
               + [step["at_et"] for step in doc["steps"]])
    assert doc["model"]["name"] == fake_mod.MODEL and doc["model"]["id"] == 1
    assert doc["model"]["served_identity"]["repo_id"] == fake_mod.MODEL
    assert doc["lens"]["lens_sha256"] == fake_mod.SHA and doc["lens"]["id"] == fake_mod.LENS_ID
    assert s["placement"]["placed"] == {fake_mod.CARD: {"layers": fake_mod.FITTED, "mb": 128.0}}
    assert s["placement"]["cards_after_mount"] == {fake_mod.CARD: 128.0}
    assert s["override_watch"]["approval_id"].startswith("apr_")
    assert doc["overrides"] == {"watch": "jo_watc00000000"}
    assert s["cross_implementation"]["overlap_per_layer"] == {str(layer): 1.0 for layer in fake_mod.FITTED}
    assert s["cross_implementation"]["mean_overlap"] == 1.0
    assert s["unmount"]["card_mib_mounted_then_after"] == {fake_mod.CARD: [128.0, None]}
    assert s["unload_with_lens_mounted"]["model_reloaded"] is True
    assert doc["node_idle_checked_by"] == IDLE


def test_the_calls_carry_the_operator_choices(fake, tmp_path, workbench):
    assert ja.main(full(fake, tmp_path, workbench, "--layers", "27", "28", "--top-n", "4")) == 0
    sent = {(m, p): b for m, p, b in fake.bodies if m != "GET"}
    assert sent[("POST", "/api/jlens/lenses/import")] == {"hub": {"repo_id": "org/lenses", "path_in_repo": "tiny"}}
    assert sent[("POST", f"/api/jlens/lenses/{fake_mod.LENS_ID}/override")] == {
        "use_class": "watch", "reason": "BR-028 step 1, ungated lens"}
    assert sent[("POST", f"/api/jlens/lenses/{fake_mod.LENS_ID}/mount")] == {"place_all": True}
    assert sent[("POST", "/api/jlens/readout")] == {"lens_id": fake_mod.LENS_ID, "text": PROMPT, "top_n": 4,
                                                    "types": ["jacobian", "logit"], "layers": [27, 28]}
    assert fake.calls[f"DELETE /api/jlens/lenses/{fake_mod.LENS_ID}/override/watch"] == 1
    assert fake.calls[f"POST /api/jlens/lenses/{fake_mod.LENS_ID}/unmount"] == 1


def test_a_readout_of_an_already_mounted_lens_makes_no_mount_write(fake, tmp_path, workbench):
    assert ja.main(argv(fake, tmp_path, "--lens-id", fake_mod.LENS_ID, "--prompt", PROMPT, "--workbench-readout",
                        str(workbench), sections=("readout",))) == 0
    assert writes(fake) == [("POST", "/api/jlens/readout")]


# ── defects: each one a FAIL, the record still written ─────────────────────────────────────────────────────


@pytest.mark.parametrize("defect,failed", [
    ("import_fails", ["import", "readout"]),
    ("acceptance_fail", ["mount"]),
    ("override_without_approval", ["override_watch"]),
    ("unmount_keeps_placed", ["unmount"]),
    ("unload_keeps_lens", ["unload_with_lens_mounted"]),
])
def test_each_defect_fails_its_step_and_the_run(fake, tmp_path, workbench, defect, failed):
    fake.jdefects.add(defect)
    code = ja.main(full(fake, tmp_path, workbench, "--unload-check"))
    s = steps(record(tmp_path))
    assert code == 1
    assert [name for name, v in s.items() if not v["pass"]] == failed


def test_a_failed_import_does_not_count_a_readout_as_passed(fake, tmp_path, workbench):
    fake.jdefects.add("import_fails")
    assert ja.main(full(fake, tmp_path, workbench)) == 1
    s = steps(record(tmp_path))
    assert s["readout"] == {**s["readout"], "pass": False, "reason": "not run: no mounted lens"}
    assert fake.calls[f"POST /api/jlens/lenses/{fake_mod.LENS_ID}/mount"] == 0


def test_a_missing_workbench_readout_is_a_fail_not_a_pass_by_omission(fake, tmp_path):
    code = ja.main(argv(fake, tmp_path, "--hub-repo", "org/lenses", "--hub-path", "tiny", "--prompt", PROMPT))
    s = steps(record(tmp_path))
    assert code == 1
    assert s["readout"]["pass"] is True
    assert s["cross_implementation"] == {**s["cross_implementation"], "pass": False,
                                         "reason": "not run: no --workbench-readout given"}


def test_a_gate_other_than_the_one_expected_fails(fake, tmp_path, workbench):
    assert ja.main(full(fake, tmp_path, workbench, "--expect-gate", "go")) == 1
    s = steps(record(tmp_path))
    assert s["gate"]["pass"] is False and s["gate"]["lens_gate"] == "ungated" and s["gate"]["expected"] == "go"


def test_overlap_reads_miworkbench_answer_shape_too():
    answer = {"meta": {"layers_by_type": {"jacobian": [3, 4]}},
              "positions": [{"results": [{"type": "jacobian", "top_tokens": [["a", "b"], ["c", "d"]]}]}]}
    theirs = ja.workbench_tops({"data": answer})
    assert theirs == {3: ["a", "b"], 4: ["c", "d"]}
    assert ja.overlap({3: ["a", "x"], 4: ["c", "d"]}, theirs, 2) == {3: 0.5, 4: 1.0}
