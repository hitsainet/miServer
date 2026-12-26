"""The pending approval's card for `miserver_request_probe_limits` approving a recommendation shows the values
miServer would write (train S-1, 2026-11-28).

An approval (`source: "recommended-approved"`, `recommendation_digest`) writes the RECOMPUTED recommendation, never
the body's values (`probe_limits.set_limits`). The card (`approval_facts.probe_limits_write`) rendered the body's
absent budgets as "global default", so the operator read "global default" while miServer was about to write 5 pct
for each budget. The card now shows the recommendation recomputed at request time, with a note that it is
recomputed again when the approval runs. Control: the old `_limits_words(requested)` line -> red.
"""

from __future__ import annotations

import pytest

from miserver.services import approval_facts
from tests.unit.api.test_model_probe_limits import client  # noqa: F401 - fixture used by `_cpu_model`
from tests.unit.api.test_probe_limit_approval import _cpu_model, resident  # noqa: F401 - fixtures
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

pytestmark = pytest.mark.asyncio


async def _card(db, row, digest):  # noqa: F811
    async with db() as session:
        return await approval_facts.probe_limits_write(
            {"model_id": row.id,
             "request": {"source": "recommended-approved", "recommendation_digest": digest}},
            session)


async def test_the_card_shows_the_recommended_budgets_it_would_write(client, db, resident):  # noqa: F811
    row = client.holder["row"] = await _cpu_model(db)
    resident(row)
    rec = client.get(f"/api/models/{row.id}/probe-limits/recommendation").json()["data"]
    facts = await _card(db, row, rec["recommendation_digest"])
    requested = facts["Requested limits"]
    assert requested == {
        "max_armed": "global default (kept)",
        "max_behaviours": "cleared (not enforced since D83)",
        "decode_budget": "5 pct",
        "prefill_budget": "5 pct",
    }, requested
    assert "global default" not in (requested["decode_budget"], requested["prefill_budget"])
    assert "recomputed when this was requested" in facts["Note"]
    assert "recomputes it again when this runs" in facts["Note"]


async def test_a_changed_recommendation_says_it_will_be_refused(client, db, resident):  # noqa: F811
    row = client.holder["row"] = await _cpu_model(db)
    resident(row)
    facts = await _card(db, row, "0" * 64)
    assert "will be refused" in facts["Requested limits"]["changed"]
    assert facts["Requested limits"]["decode_budget"] == "5 pct"


async def test_no_measurement_says_there_is_nothing_to_approve(client, db):  # noqa: F811
    from tests.unit.api.test_model_probe_limits import _model

    row = await _model(db, seed=False)
    facts = await _card(db, row, "0" * 64)
    assert facts["Requested limits"].startswith("no recommendation")


async def test_an_operator_override_still_shows_the_body(client, db):  # noqa: F811
    from tests.unit.api.test_model_probe_limits import _model

    row = await _model(db, seed=False)
    async with db() as session:
        facts = await approval_facts.probe_limits_write(
            {"model_id": row.id, "request": {"decode_budget": {"value": 2.0, "unit": "pct"}}}, session)
    assert facts["Requested limits"]["decode_budget"] == "2.0 pct"
    assert facts["Requested limits"]["prefill_budget"] == "global default"


async def test_a_stored_max_armed_is_shown_as_kept(client, db, resident):  # noqa: F811
    """S-1 review (mutation `kept = None` survived): an approval keeps the stored `max_armed`, and the card says which
    value; every other test ran with none stored, so "global default (kept)" passed for a model with 3 stored."""
    from miserver.db.models.probe_capacity import ModelProbeLimits

    row = client.holder["row"] = await _cpu_model(db)
    resident(row)
    async with db() as session:
        session.add(ModelProbeLimits(model_id=row.id, max_armed=3, source="operator"))
        await session.commit()
    rec = client.get(f"/api/models/{row.id}/probe-limits/recommendation").json()["data"]
    facts = await _card(db, row, rec["recommendation_digest"])
    assert facts["Requested limits"]["max_armed"] == "3 (kept)"
