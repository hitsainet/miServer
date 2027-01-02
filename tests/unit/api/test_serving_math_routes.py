"""ENH-018 049 (FR-049.25, .26): `GET /api/serving-math` and `GET /api/serving-math/rerun`, against the test database.

The conventions' names are compared with the vendored miWorkbench 057 files, so a rename fails here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from miserver.core import serving_math
from tests.unit.batch_fixtures import app_with_db, client_for

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"


def _published_names() -> dict[str, str]:
    """057's registered names, read from the vendored files (not from miServer's own constants)."""
    encode = json.loads((SCHEMAS / "sae-encode-cases.json").read_text())["encoder"]
    steering = (SCHEMAS / "steering-document-cases.json").read_text()
    sign = re.search(r"\((mi\w+\.steering-sign/\d+)\)", json.loads(steering)["sign_rule"]).group(1)
    handoff = (SCHEMAS / "jlens-handoff-cases.json").read_text()
    assert "unembedding_bias is excluded by the definition" in handoff
    return {"sae_encode": encode, "sign_rule": sign, "strength_unit": "raw_decoder_absolute", "steering_scope": "all"}


async def test_the_served_math_names_equal_057s(app_db):
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/serving-math")
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["fix_version"] == serving_math.FIX_VERSION == "049.1"
    conv = data["conventions"]
    for name, value in _published_names().items():
        assert conv[name] == value, name
    assert "raw_decoder_absolute" in (SCHEMAS / "steering-document-cases.json").read_text()
    assert conv["watchlist_bias"] == {"unembedding_bias": "excluded"}
    assert (conv["reference_centring"], conv["affine_bias"]) == ("none", "none")
    assert conv["parity_rule"] == "miserver.parity-rule/1"
    assert {t["name"] for t in data["thresholds"]} >= {"STEERING_RANGE", "SENSING_THETA_FLOOR"}
    assert data["encode_rules"]


ACTIVATIONS_LINE = {"custom_id": "a", "response": {"status_code": 200, "body": {
    "id": "x", "millm": {"sae_activations": {"sae_id": "s", "layer": 0, "positions": []}}}}}
PLAIN_LINE = {"custom_id": "b", "response": {"status_code": 200, "body": {"id": "y"}}}


def _write_outputs(root):
    import json

    for fid in ("file_out", "file_gone"):
        path = root / "2026-12" / f"{fid}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(PLAIN_LINE) + "\n" + json.dumps(ACTIVATIONS_LINE) + "\n")


async def _seed(app_db):
    from miserver.db.models.profile import Profile
    from miserver.db.models.sensing_event import SensingEvent

    async with app_db() as session:
        def profile(pid, strength, hi):
            meta = {"kind": "mistudio.cluster-definition", "schema_version": "1", "name": pid,
                    "members": [{"feature_idx": 1, "strength": strength}]}
            if hi is not None:
                meta["budget"] = {"intensity_range": [0, hi]}
            return Profile(id=pid, name=pid, model_id=None, sae_id=None, layer=0, steering={"1": strength},
                           source_kind="cluster", cluster_meta=meta)
        session.add_all([profile("p_ok", 150.0, None), profile("p_was_clamped", 150.0, 2.0),
                         profile("p_refused", 250.0, 1.5)])
        await session.commit()
        from datetime import datetime, timedelta, timezone

        from miserver.db.models.batch import Batch

        now = datetime.now(timezone.utc)
        from miserver.db.models.batch import BatchFile, BatchRow

        for fid, deleted in (("file_out", None), ("file_gone", now)):
            session.add(BatchFile(id=fid, purpose="batch_output", filename=f"{fid}.jsonl", bytes=1, line_count=2,
                                  storage_path=f"2026-12/{fid}.jsonl", sha256="0" * 64, expires_at=now,
                                  deleted_at=deleted))
        await session.flush()
        # 049-C review F4: only a pre-049 batch whose stored results carry SAE activations is listed.
        for bid, version, output in (("batch_old", None, None), ("batch_new", "049.1", None),
                                     ("batch_old_plain", None, None), ("batch_old_file", None, "file_out"),
                                     ("batch_old_gone", None, "file_gone")):
            session.add(Batch(id=bid, endpoint="/v1/completions", completion_window="24h", status="completed",
                              pack=False, output_expires_after_s=3600, created_at=now,
                              expires_at=now + timedelta(hours=24), serving_math_version=version,
                              output_file_id=output))
        await session.flush()
        for bid, line in (("batch_old", ACTIVATIONS_LINE), ("batch_new", ACTIVATIONS_LINE),
                          ("batch_old_plain", PLAIN_LINE)):
            session.add(BatchRow(batch_id=bid, line_no=1, kind="generation", byte_offset=0, byte_length=1,
                                 state="done", result=line))
        for version in (None, None, "049.1"):
            session.add(SensingEvent(profile_id="p_ok", request_id="r", phase="decode", pos_start=0, pos_end=1,
                                     fired_members=[], fired_count=0, score=0.0, summary="s", truncated=False,
                                     serving_math_version=version))
        # Watch rows: null and `049.1` were computed before `049.2` (special tokens left out of windows).
        from miserver.db.models.jlens_watchlist import JLensWatchEvent, JLensWatchlist

        session.add(JLensWatchlist(id="jw_0123456789ab", name="w", entry={}, entry_sha256="1" * 64, definition_id="d",
                                   definition_version=1, window_aggregation="mean", lens_slug="l", lens_sha256="2" * 64,
                                   lens_local_sha256="3" * 64, layers=[0], n_concepts=1, n_controls=0,
                                   calibration_scope="all"))
        await session.flush()
        for i, version in enumerate((None, "049.1", "049.2")):
            session.add(JLensWatchEvent(watchlist_id="jw_0123456789ab", result={"kind": "jlens"}, result_id=f"w-{i}",
                                        event_time=now, origin="live", window="all", outcome="completed",
                                        serving_math_version=version))
        await session.commit()


async def test_the_rerun_list_counts_unlabelled_rows_and_changed_steering(app_db, tmp_path, monkeypatch):
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "BATCH_FILES_DIR", str(tmp_path))
    _write_outputs(tmp_path)
    await _seed(app_db)
    async with client_for(app_with_db(app_db)) as c:
        r = await c.get("/api/serving-math/rerun")
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    by_kind = {k["kind"]: k for k in data["kinds"]}
    assert set(by_kind) == {"sensing_event", "circuit_edge_event", "watch_event", "probe_event", "batch_activations"}
    assert by_kind["batch_activations"]["count"] == 2
    assert by_kind["batch_activations"]["ids"] == ["batch_old", "batch_old_file"]
    assert by_kind["batch_activations"]["next"]["tool"] == "miserver_submit_batch"
    sensing = by_kind["sensing_event"]
    assert sensing["count"] == 2 and len(sensing["ids"]) == 2 and sensing["truncated"] is False
    assert sensing["label"] == "computed before ENH-018 fix 049.1 (encode, sensing floor)"
    assert sensing["next"]["tool"] == "miserver_sensing_enable"
    watch = by_kind["watch_event"]
    assert watch["count"] == 2, "a `049.1` watch row predates 049.2 and is listed beside the null one"
    assert watch["label"] == "computed before ENH-018 fix 049.2 (watchlist bias, special tokens left out of windows)"
    changed = {c["id"]: c for c in data["steering_changed"]}
    assert set(changed) == {"p_was_clamped", "p_refused"}
    assert changed["p_was_clamped"]["outcome"] == "served_differently" and changed["p_was_clamped"]["max_abs"] == 300
    assert changed["p_refused"]["outcome"] == "now_refused" and changed["p_refused"]["max_abs"] == 375
