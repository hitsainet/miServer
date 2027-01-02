"""Train S-7 item 1 (2026-12-01): every gated route publishes WHAT it waits on, as `x-approval-when`
beside `x-approval-action`, so a consumer (miAssist) reads from the OpenAPI alone that an agent's
`DELETE /v1/files/{file_id}` waits only for a batch RESULT file, and an input file's delete runs at once.

The suite convention is miDataworks 022 FR-022.30 (suite CHAIN_PLAN A19, A33): EVERY gated route carries
the marker, `always` for an unconditional gate, so "marked without a condition" never comes from miServer
and a consumer can refuse it as unknown. The vocabulary is `approval_gate.WHEN_MARKERS`.

What is checked, all on the LIVE app (`create_app`, the production routers and `mark_gated_routes`):
- the published `x-approval-when` of every gated route equals the literal table below (payload), on exactly
  the routes that carry `x-approval-action` (count);
- each marker agrees with the gate's own predicate: `always` exactly when the gate has no `when`;
- the predicate is still the wrapper's closure variable `when`, which miAssist's cross-repo probe reads
  (`tests/cross_repo/test_openapi_live.py::GATES_PROBE`, `inspect.getclosurevars(...).nonlocals["when"]`);
- the batch-file marker is truthful: one agent delete waits (a result file), one runs at once (an input file);
- the decorator refuses, at import, a `when` with no marker, a conditional marker with no `when`, and a marker
  outside the vocabulary.
"""

from __future__ import annotations

import inspect

import pytest
from fastapi.routing import APIRoute, iter_route_contexts

from miserver.api import approval_gate
from miserver.api.approval_gate import (
    APPROVAL_HEADER,
    WHEN_ALWAYS,
    WHEN_MARKERS,
    X_APPROVAL_ACTION,
    X_APPROVAL_WHEN,
    requires_approval_when_agent,
)
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.parity_wave1_fixtures import file_status, seed_batch_file

#: Literal on purpose (never derived from the code): the route, its action and what it waits on.
EXPECTED: dict[tuple[str, str], tuple[str, str]] = {
    ("post", "/api/models/{model_id}/load"): ("model_load", "always"),
    ("post", "/api/models/{model_id}/unload"): ("model_unload", "always"),
    ("delete", "/api/models/{model_id}"): ("model_delete", "always"),
    ("put", "/api/models/{model_id}/probe-limits"): ("probe_limits_write", "always"),
    ("post", "/api/models/{model_id}/probe-capacity/measure"): ("capacity_measure", "always"),
    ("put", "/api/models/{model_id}/context-ceiling"): ("model_context_write", "always"),
    ("delete", "/api/probes/sessions/{session_id}"): ("probe_session_delete", "always"),
    ("post", "/api/jlens/lenses/{lens_id}/override"): ("jlens_ungated_use", "always"),
    ("delete", "/api/jlens/lenses/{lens_id}/override/{use_class}"): ("jlens_override_revoke", "always"),
    ("post", "/api/jlens/lenses/{lens_id}/mount"): ("jlens_mount", "always"),
    # ENH-016 047 FR-047.6: an agent's arm waits only on a blocking lens with no standing watch override.
    ("post", "/api/jlens/watchlists/{watchlist_id}/arm"): ("jlens_ungated_use",
                                                       "state:jlens_lens_blocking_no_watch_override"),
    # ENH-016 048 FR-048.6: an agent's activation always waits (its refusals answer first, in the describer).
    ("post", "/api/jlens/profiles/{profile_id}/activate"): ("jlens_intervention_activate", "always"),
    # ENH-019 056 FR-056.4 / FR-056.28 (PD-056-1, PD-056-2): an agent's arm-to-steer and disarm always wait; the
    # operator's own call runs at once (its confirm is the approval, D35).
    ("post", "/api/probes/{probe_id}/steer"): ("barrier_steer_arm", "always"),
    ("post", "/api/probes/{probe_id}/steer/disarm"): ("barrier_steer_disarm", "always"),
    ("post", "/api/adapter/apply"): ("adapter_apply", "always"),
    ("post", "/api/adapter/remove"): ("adapter_remove", "always"),
    ("post", "/api/rule-sets/import"): ("code_rule_import", "field:body.code_modules,field:body..kind"),
    ("put", "/api/environment"): ("telemetry_write", "field:body.values,field:body.reset"),
    ("put", "/api/environment/{key}"): ("telemetry_write", "field:path.key"),
    ("delete", "/api/environment/{key}"): ("telemetry_write", "field:path.key"),
    ("delete", "/v1/files/{file_id}"): ("batch_output_delete", "state:batch_output_file"),
}


def _live_endpoints(app):
    """(method, path) -> the mounted endpoint, for every gated route."""
    out = {}
    for ctx in iter_route_contexts(app.routes):
        if not isinstance(ctx.original_route, APIRoute):
            continue
        if getattr(ctx.endpoint, "__miserver_approval_action__", None):
            for method in ctx.methods or ():
                out[(method.lower(), str(ctx.path))] = ctx.endpoint
    return out


def test_every_gated_route_publishes_its_condition(harness):  # noqa: F811
    spec = harness.app.openapi()
    ops = [(m, p, op) for p, item in spec["paths"].items() for m, op in item.items() if isinstance(op, dict)]
    published = {(m, p): (op[X_APPROVAL_ACTION], op[X_APPROVAL_WHEN]) for m, p, op in ops if X_APPROVAL_ACTION in op}
    assert published == EXPECTED
    with_when = [(m, p) for m, p, op in ops if X_APPROVAL_WHEN in op]
    assert len(with_when) == len(published) == len(EXPECTED), "a marker on an ungated route, or one missing"
    assert {w for _, w in published.values()} <= set(WHEN_MARKERS)


def test_the_batch_file_delete_says_only_some_calls_wait(harness):  # noqa: F811
    op = harness.app.openapi()["paths"]["/v1/files/{file_id}"]["delete"]
    assert op[X_APPROVAL_ACTION] == "batch_output_delete"
    assert op[X_APPROVAL_WHEN] == "state:batch_output_file"
    assert op[X_APPROVAL_WHEN] != WHEN_ALWAYS
    assert "batch result file" in WHEN_MARKERS[op[X_APPROVAL_WHEN]]


def test_each_marker_agrees_with_its_gates_predicate(harness):  # noqa: F811
    endpoints = _live_endpoints(harness.app)
    assert set(endpoints) == set(EXPECTED)
    for key, endpoint in endpoints.items():
        when = inspect.getclosurevars(endpoint).nonlocals.get("when")
        marker = endpoint.__miserver_approval_when__
        assert marker == EXPECTED[key][1], key
        assert (when is None) == (marker == WHEN_ALWAYS), f"{key}: predicate {when!r} published as {marker!r}"


def test_miassists_probe_still_reads_the_predicate(harness):  # noqa: F811
    """miAssist derives miServer's conditional set from the wrapper's closure `when` (its GATES_PROBE). Renaming
    or dropping that variable would make miAssist's equality check fail, or pass by finding nothing."""
    endpoints = _live_endpoints(harness.app)
    conditional = {k for k, e in endpoints.items() if inspect.getclosurevars(e).nonlocals.get("when") is not None}
    assert conditional == {k for k, (_, w) in EXPECTED.items() if w != WHEN_ALWAYS}
    assert len(conditional) == 6  # 047 adds the watchlist arm (R047-10; miAssist reads this set)


async def test_the_published_condition_is_true_both_ways(harness):  # noqa: F811
    h = harness
    await seed_batch_file(h, "batch", file_id="file-in01")
    ran = h.client.delete("/v1/files/file-in01", headers=AGENT)
    assert ran.status_code == 200 and APPROVAL_HEADER not in ran.headers, ran.text
    assert await file_status(h, "file-in01") == "deleted"
    await seed_batch_file(h, "batch_output", file_id="file-out01")
    waits = h.client.delete("/v1/files/file-out01", headers=AGENT)
    assert waits.status_code == 202 and waits.headers[APPROVAL_HEADER] == "pending", waits.text
    (stored,) = await rows(h.db)
    assert stored.action == "batch_output_delete"
    assert await file_status(h, "file-out01") == "processed"


async def _route(**_: object) -> None:
    return None


def _pred(values: dict) -> bool:
    return True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"when": _pred}, "needs its conditional when_marker"),
        ({"when": _pred, "when_marker": "always"}, "needs its conditional when_marker"),
        ({"when_marker": "state:batch_output_file"}, "needs its when= predicate"),
        ({"when": _pred, "when_marker": "state:not_a_marker"}, "not a registered x-approval-when"),
    ],
)
def test_the_decorator_refuses_an_unpublished_or_unknown_condition(kwargs, message):
    with pytest.raises(ValueError, match=message):
        requires_approval_when_agent("model_load", **kwargs)


def test_a_gate_with_no_predicate_is_always():
    wrapped = requires_approval_when_agent("model_load")(_route)
    assert wrapped.__miserver_approval_when__ == WHEN_ALWAYS


def test_mark_gated_routes_refuses_a_gate_without_a_registered_marker(harness):  # noqa: F811
    endpoint = _live_endpoints(harness.app)[("post", "/api/models/{model_id}/load")]
    saved = endpoint.__miserver_approval_when__
    endpoint.__miserver_approval_when__ = None
    try:
        with pytest.raises(ValueError, match="no registered x-approval-when"):
            approval_gate.mark_gated_routes(harness.app)
    finally:
        endpoint.__miserver_approval_when__ = saved
