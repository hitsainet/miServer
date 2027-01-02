"""ENH-018 049 (FR-049.24): every recorder writes `049.1`; a null row's answer says "computed before"; the
per-request activations block carries the version, so a stored batch line does too."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from miserver.core import serving_math
from miserver.db.models.circuit_edge_sensing_event import CircuitEdgeSensingEvent
from miserver.db.models.profile import Profile
from miserver.db.models.sensing_event import SensingEvent
from miserver.db.repositories.circuit_edge_sensing_repository import CircuitEdgeSensingRepository
from miserver.db.repositories.probe_repository import ProbeEventRepository, ProbeRepository
from miserver.db.repositories.sensing_repository import SensingRepository
from tests.support.probe_event_rows import event_row
from tests.unit.db.test_circuit_edge_sensing_repository import make_event as edge_event
from tests.unit.db.test_sensing_repository import make_event as sensing_event


async def test_the_cluster_sensing_recorder_writes_the_version(test_session):
    test_session.add(Profile(id="prof_sense01", name="c", steering={"7": 50.0}, source_kind="cluster"))
    await test_session.flush()
    (row,) = await SensingRepository(test_session).create_many([sensing_event()])
    assert row.serving_math_version == "049.1"
    assert row.to_dict()["computed_before"] is None


async def test_the_circuit_edge_recorder_writes_the_version(test_session):
    from miserver.db.models.circuit import Circuit

    test_session.add(Circuit(id="circ_sense01", name="c", circuit_meta={}, rung=2, edge_count=1, layers=[10, 13],
                             serveable=True, sensing_enabled=True))
    await test_session.flush()
    (row,) = await CircuitEdgeSensingRepository(test_session).create_many([edge_event()])
    assert row.serving_math_version == "049.1"


async def test_the_probe_recorder_writes_the_version(test_session):
    from tests.unit.db.test_probe_repository import probe_row

    await ProbeRepository(test_session).create(**probe_row())
    (row,) = await ProbeEventRepository(test_session).create_many([event_row(probe_id="pr_0001", scored=True,
                                                                             score=1.0)])
    assert row.serving_math_version == "049.3"  # every layer leaves the template prefix out (2027-01-01)


def test_the_watch_recorder_writes_the_version(monkeypatch):
    from miserver.services import jlens_watch_store as store

    monkeypatch.setattr(store, "watch_results", lambda results: list(results))
    monkeypatch.setattr(store, "columns", lambda r: {"watchlist_id": "jw_1", "request_id": "r"})
    (row,) = store.rows_for([object()])
    assert row.serving_math_version == "049.2"  # watch rows: special tokens left out of windows (2026-12-18)


@pytest.mark.parametrize("model,kind", [(SensingEvent, "sensing_event"), (CircuitEdgeSensingEvent, "circuit_edge_event")])
def test_a_row_written_before_reads_computed_before(model, kind):
    row = model(serving_math_version=None)
    answer = row.to_dict(include_context=False)
    assert answer["serving_math_version"] is None
    assert answer["computed_before"] == serving_math.label(kind)
    assert answer["computed_before"].startswith("computed before ENH-018 fix 049.1 (")


def test_the_activations_block_carries_the_version():
    """T17: a batch row with `return_sae_activations` stores this block, so its line carries `049.1`."""
    from miserver.api.schemas.miserver_extension import MillmExtension, SaeActivationsBlock

    block = SaeActivationsBlock(sae_id="s", layer=0, read_point="post_steering", positions=[], note="n")
    dumped = MillmExtension(sae_activations=block).model_dump()
    assert dumped["sae_activations"]["serving_math_version"] == "049.1"


@pytest.mark.parametrize("version", [None, "049.1", "049.3"])
def test_a_probe_event_answer_carries_the_version_and_label(version):
    """ENH-018 049 (FR-049.24): the probe event answer (REST list and socket) says when its number was computed."""
    from miserver.db.models.probe import ProbeEvent
    from miserver.services.probe_event_service import event_summary

    answer = event_summary(ProbeEvent(**event_row(probe_id="pr_0001", scored=True, score=1.0),
                                      serving_math_version=version))
    assert answer["serving_math_version"] == version
    assert answer["computed_before"] == (None if version == "049.3" else serving_math.label("probe_event", version))
    if version == "049.1":
        assert answer["computed_before"] == (
            "computed before ENH-018 fix 049.3 (template prefix left out on every layer)")



@pytest.mark.parametrize("version", [None, serving_math.FIX_VERSION, "049.2"])
def test_a_watch_event_answer_carries_the_version_and_label(version):
    """049-C review F2: a recorded watch result carries, beside the stored object (like `id`), the row's
    `serving_math_version` and, for a row written before 049, the `computed_before` label."""
    from miserver.services.jlens_watch_store import watch_summary

    answer = watch_summary(SimpleNamespace(id=1, event_time=None, result=None, serving_math_version=version))
    assert answer["serving_math_version"] == version
    assert answer["computed_before"] == (None if version == "049.2" else serving_math.label("watch_event", version))
    if version == serving_math.FIX_VERSION:
        assert answer["computed_before"] == "computed before ENH-018 fix 049.2 (special tokens left out of windows)"
