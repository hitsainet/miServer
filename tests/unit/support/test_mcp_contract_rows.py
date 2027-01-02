"""`tests/support/mcp_contract_rows.endpoints()` reads §4 of `docs/mcp-contract.md` (044 task 2.4).

A parser that matched nothing would make every test parametrized from it pass empty, so its count is pinned: §4 named
100 endpoints on 2026-11-25, and 101 once 044 adds the `GET /api/health/inference` that `miserver_list_models`
already calls (FR-044.22), and 102 once v1.33 adds `GET /api/probes/sessions` for `miserver_probe_sessions`
(train S-3 review, 2026-11-28), and 109 once v1.34 adds the seven routes of the operator's SAE and profile
controls (train S-5, UI-MCP-PARITY), and 137 once v1.35 adds the 28 routes of UI/MCP parity wave 1 (train PW1-S), and 147
once v1.37 adds the ten J-Lens routes (ENH-016 046). A row
added to §4 moves this number on purpose.
"""

from __future__ import annotations

from tests.support.mcp_contract_rows import MINIMUM, endpoints, normalise

#: §4's endpoint count: 100 on 2026-11-25, 101 with `GET /api/health/inference` (FR-044.22), 102 with
#: `GET /api/probes/sessions` (v1.33), 109 with `GET /api/saes`, `POST /api/saes/{}/attach`, `POST /api/saes/attach-set`,
#: `POST /api/saes/{}/detach`, `PATCH /api/profiles/{}`, `DELETE /api/profiles/{}` and `DELETE /api/clusters/{}` (v1.34), 137 with
#: parity wave 1's 28 (v1.35: the four family tools' routes, the lock, the session and batch-file deletes, the token test, the
#: environment save, the breaker reset and the per-cluster dial), 147 with the ten J-Lens routes (v1.37, ENH-016 046).
#: 156 with the nine watchlist routes (v1.38, ENH-016 047). 162 with the six intervention-profile routes (v1.39, 048).
#: 164 with the two serving-math routes (v1.49, miWorkbench 057-D). 166 with the two Hub-document routes (v1.50).
#: 167 with `POST /api/jlens/profiles/{}/scope` (v1.51, write-level profile scope). 168 with `PATCH /api/jlens/profiles/{}` (v1.53).
#: 170 with `POST /api/adapter/apply` and `/remove` (v1.54, migration 050).
#: 171 with `PUT /api/probes/{}/weights` (v1.55, 055: the nonlinear probe weights upload).
#: 175 with the four barrier-steering routes (v1.56, 056: steer, steer/disarm, steering, steering/captures).
#: 176 with `GET /api/probes/{}/steer/preview` (v1.56, TD-056-1: the preview relay for UI/MCP parity).
#: 177 with `GET /api/agent-endpoints/status` (v1.60, 057).
SECTION_4_ENDPOINTS = 177


def test_it_reads_every_section_4_endpoint():
    found = endpoints()
    assert len(found) >= MINIMUM
    assert len(found) == SECTION_4_ENDPOINTS


def test_it_reads_rows_of_every_shape():
    found = endpoints()
    # a plain row, a row with a body note, a query string, and a parameter named differently from the route's
    for row in [
        ("GET", "/api/sensing/status"),
        ("PUT", "/api/clusters/active/intensity"),
        ("GET", "/api/clusters/hub/search"),
        ("POST", "/api/profiles/{}/activate"),
        ("GET", "/api/approvals/actions"),
    ]:
        assert row in found, row


def test_normalise():
    assert normalise("/api/x/{id}/y?q=1") == "/api/x/{}/y"
    assert normalise("/api/x/{repo_id:path}") == "/api/x/{}"
