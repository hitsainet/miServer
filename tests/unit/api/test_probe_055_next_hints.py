"""055 11.1: each nonlinear-probe refusal names the tool that resolves it as `error.next`, and the published
`next-tool-hints.json` carries every one.

The class defaults are held here; the live answers (the management envelope's `error.next`) are asserted through the
live app for the import's architecture refusals below and for the upload's refusals in `test_probe_weights_upload.py`;
the arm-time refusals at their real raise sites in `tests/unit/services/test_probe_head_store.py`. That every published
name is a tool of miWorkbench's live registry is the cross-repo pair `test_jlens_recipe_tools_are_live.py` (the
`miserver_*` relays) and `test_ui_mcp_parity_relays.py::test_every_published_hint_is_a_deployed_tool` (every name,
`export_probe_definition` included, against miWorkbench's deployed server).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from miserver.core import errors, next_tools
from miserver.core.config import settings
from tests.support.probe_weights import v2_document
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

ROOT = Path(__file__).resolve().parents[3]

#: Every 055 refusal class and the tool its class names (None: no tool changes the fact).
CLASS_HINTS = {
    "ProbeArchitectureUnsupportedError": "miserver_probe_status",
    "ProbeArchitectureCapabilityMismatchError": "export_probe_definition",
    "ProbeNotStreamableError": None,
    "ProbeHeadTensorMismatchError": "export_probe_definition",
    "ProbeHeadSizeMismatchError": "export_probe_definition",
    "ProbeHeadTooLargeError": "miserver_set_environment",
    "ProbeHeadShaMismatchError": "export_probe_definition",
    "ProbeHeadNotReadyError": "miserver_upload_probe_weights",
    "ProbeHeadNotExpectedError": None,
    "ProbeHeadCeilingUnknownError": "miserver_download_model",
    "InsufficientStorageError": None,  # shared with checkpoints: the probe store's callers name delete_probe
}

#: Names only a raise site sends (a `next_tool=` keyword).
SITE_HINTS = {
    "miserver_delete_probe",  # INSUFFICIENT_STORAGE on the probe store
    "miserver_upload_probe_weights",  # the store's `missing` / `sha256` at arm time
    "export_probe_definition",  # a rule or basis the type does not admit
}


def test_every_055_refusal_class_is_listed():
    codes = {getattr(errors, name).code for name in CLASS_HINTS}
    found = {name for name, cls in vars(errors).items()
             if isinstance(cls, type) and issubclass(cls, errors.MiServerError)
             and (cls.code.startswith(("PROBE_HEAD_", "PROBE_ARCHITECTURE_")) or cls.code == "PROBE_NOT_STREAMABLE")}
    assert found | {"InsufficientStorageError"} == set(CLASS_HINTS), found ^ set(CLASS_HINTS)
    assert len(codes) == len(CLASS_HINTS)


@pytest.mark.parametrize("name", sorted(CLASS_HINTS))
def test_each_refusal_class_names_its_fix(name):
    cls = getattr(errors, name)
    assert cls("m").next_tool == CLASS_HINTS[name]
    if CLASS_HINTS[name] is not None:
        assert cls.__dict__.get("next_tool") == CLASS_HINTS[name], "a class-level hint (both walkers read it)"


def test_every_055_hint_is_published():
    published = set(json.loads((ROOT / "docs" / "schemas" / "next-tool-hints.json").read_text())["next_tools"])
    wanted = {h for h in CLASS_HINTS.values() if h} | SITE_HINTS
    assert wanted <= published == next_tools.ALL, sorted(wanted - published)
    assert next_tools.EXPORT_PROBE_DEFINITION in next_tools.MIWORKBENCH_NATIVE


def test_a_checkpoint_short_of_disk_names_no_probe_tool(tmp_path, monkeypatch):
    """Control: the class stays hint-free, so a weights checkpoint's refusal never says `miserver_delete_probe`."""
    from miserver.services import checkpoint_store

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=10, used=10, free=0))
    with pytest.raises(errors.InsufficientStorageError) as err:
        checkpoint_store.check_free_space(tmp_path, 1)
    assert err.value.next_tool is None
    with pytest.raises(errors.InsufficientStorageError) as err:
        checkpoint_store.check_free_space(tmp_path, 1, factor=1.0, next_tool=next_tools.DELETE_PROBE)
    assert err.value.next_tool == "miserver_delete_probe"


def test_a_header_that_is_not_the_layout_names_the_re_export(tmp_path):
    """The store's header check (`_tensor_refusal` with no site hint) inherits the class's `export_probe_definition`."""
    from miserver.services.probe_head_store import check_header
    from tests.support.probe_weights import layout_of

    doc, data = v2_document()
    (tmp_path / "w").write_bytes(data[:8] + b"{}" + data[10:])
    with pytest.raises(errors.ProbeHeadTensorMismatchError) as err:
        check_header(tmp_path / "w", layout_of(doc))
    assert err.value.next_tool == "export_probe_definition"


# ── the live answer: the import's architecture refusals through the app ───────────────────────────────────────────


def _import(client, doc):  # noqa: F811
    return client.post("/api/probes/import", json=doc)


@pytest.fixture
def ceiling(monkeypatch):
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 64 * 1024 * 1024)


def test_a_reserved_architecture_answers_the_status_tool(client, ceiling):  # noqa: F811
    doc, _ = v2_document()
    doc["architecture"]["type"] = "attention_pooled"
    error = _import(client, doc).json()["error"]
    assert (error["code"], error["next"]) == ("PROBE_ARCHITECTURE_UNSUPPORTED", "miserver_probe_status"), error
    assert error["details"]["served"] == ["barrier_mlp", "linear", "mlp"]


def test_a_rule_the_type_does_not_admit_answers_the_re_export(client, ceiling):  # noqa: F811
    doc, _ = v2_document()
    doc["aggregation"]["rule"] = "attention"
    error = _import(client, doc).json()["error"]
    assert (error["code"], error["details"]["reason"], error["next"]) == (
        "PROBE_ARCHITECTURE_UNSUPPORTED", "rule", "export_probe_definition"), error


def test_a_capability_claim_answers_the_re_export(client, ceiling):  # noqa: F811
    doc, _ = v2_document()
    doc = copy.deepcopy(doc)
    doc["architecture"]["capabilities"]["steerable"] = True
    error = _import(client, doc).json()["error"]
    assert (error["code"], error["next"]) == ("PROBE_ARCHITECTURE_CAPABILITY_MISMATCH", "export_probe_definition"), error
