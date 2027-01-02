"""ENH-018 049 (FR-049.23): every threshold row equals the live constant, and the answers carry its source."""

from __future__ import annotations

import pytest

from miserver.core import threshold_sources as ts

FPRD_SECTION_10 = {
    "STEERING_RANGE", "CIRCUIT_INTENSITY_MAX", "SENSING_THETA_FLOOR", "CIRCUIT_SENSING_THETA_FLOOR",
    "SENSING_EPSILON", "CIRCUIT_SENSING_EPSILON", "CIRCUIT_SENSING_MAX_TOKEN_LAG", "PROBE_PARITY_SCORE_TOLERANCE",
    "PROBE_PARITY_MATCHED_DTYPE_FLOOR", "PROBE_PARITY_MATCHED_RELATIVE_FLOOR", "PROBE_PARITY_MIN_ROBUST_FRACTION",
    "PRODUCER_PRECISION_GAP", "FLIP_RISK_SIGMAS", "PROBE_SLOWDOWN_BUDGET_PCT",
}


def test_every_row_of_section_10_is_listed():
    assert set(ts.BY_NAME) == FPRD_SECTION_10


@pytest.mark.parametrize("row", ts.SOURCES, ids=lambda r: r.name)
def test_the_declared_value_is_the_live_constant(row):
    """Change a constant without its row and this fails."""
    assert row.live() == row.value


@pytest.mark.parametrize("row", ts.SOURCES, ids=lambda r: r.name)
def test_each_source_is_measured_to_be_measured_or_decided(row):
    assert row.source["kind"] in {"measured", "to_be_measured", "operator_decision"}
    assert row.source.get("ref")
    if row.source["kind"] == "to_be_measured":
        assert row.experiment == row.source["ref"]


def test_the_steering_status_range_carries_the_source():
    from miserver.api.routes.management.saes import _range_info

    info = _range_info()
    assert (info.value, info.source) == (300.0, ts.source_of("STEERING_RANGE"))


def test_the_parity_report_carries_the_floor_sources():
    from miserver.services.probe_parity import ParityReport, VectorResult

    details = ParityReport(tolerance=0.05, vectors=[VectorResult(index=0, combined_diff=0.0)]).as_details()
    names = [e["name"] for e in details["threshold_sources"]]
    assert "PROBE_PARITY_SCORE_TOLERANCE" in names
    assert all("source" in e for e in details["threshold_sources"])


async def test_the_sensing_status_answers_carry_the_sources(app_db):
    """The cluster and circuit sensing status answers list epsilon and the floor with their sources."""
    from httpx import ASGITransport, AsyncClient

    from miserver.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        cluster = (await c.get("/api/sensing/status")).json()["data"]
        circuit = (await c.get("/api/circuit-sensing/status")).json()["data"]
    assert {e["name"] for e in cluster["thresholds"]} == {"SENSING_EPSILON", "SENSING_THETA_FLOOR"}
    assert {e["name"] for e in circuit["thresholds"]} >= {"CIRCUIT_SENSING_THETA_FLOOR"}
    assert all(e["source"]["kind"] for e in cluster["thresholds"] + circuit["thresholds"])
