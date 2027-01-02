"""miServer's code-backed parity exemptions (ENH-014 PW0, miServer's share; PW0 FPRD Q-B1 (a), FR-11 to FR-15).

One record per (route, side) that lacks its side on purpose. A record carries a KIND and a BACKING that
`backings.py` checks by behaviour; its `reason` is for a human reader and is never sufficient alone (BR-1's fourth
control). The `source` is the sweep row (`reviews/2026-11-29_ui-mcp-parity-sweep.md`, miServer table), a BRD decision
(D1 to D17) or a PW0 ruling recorded in `0xcc/reviews/train_pw1s-b_2026-11-30.md` §4.

* OPERATOR_ONLY — the route refuses an agent in code. The guard drives it through the live app with the agent header
  (`X-miLLM-Agent`) and the recorded body, and requires the recorded status and code, the named service never called,
  and no row changed (FR-12).
* COVERED — a twin route reaches the same service function. The guard drives both with the function replaced by a
  recorder and requires one call each with equal arguments (FR-14; BRD D13 keeps an alias in use as a tested
  equivalent).
* INTERNAL — a named non-operator caller in a sibling repository. The guard proves the call from the sibling's own
  code, in the CI job that checks that sibling out (FR-13, FR-21): `function_calls` (the named function issues the
  method and path), `op_table` (the client's op table maps the op to the route, its `call` reads the table, and the
  sibling's code calls the op). A miWorkbench MCP relay is never an INTERNAL caller (ENH014-PW0-R1): it is the
  route's MCP side.
* DECISION — a dated row of the architecture record's "Parity decisions" table that names the route.

STANDARD LIBRARY ONLY (read by the cross-repo jobs too).
"""

from __future__ import annotations

from tests.support.parity.guard import Exemption

APPROVAL = "apr_" + "0" * 32

# ── OPERATOR_ONLY: the MCP side is refused to agents in code ─────────────────────────────────────────────────────

_APPROVALS = ("ENH-008 OSD-56: a request an agent files waits for the operator; if the agent could decide it, the "
              "approval would mean nothing. Agents poll with miserver_list_approvals and "
              "miserver_get_approval_status.")
_HF = ("BRD D1: the Hugging Face token is saved and cleared by the operator only; agents check it with "
       "miserver_test_hf_token, which sends no token.")
#: A saved token already present, so the refused save and the refused clear each have a row to leave as it was.
_SAVED_TOKEN = [("miserver.db.models.app_setting:AppSetting",
                 {"key": "hf_token", "value": "parity-guard-envelope", "updated_at": "@now"})]
_WEIGHTS = ("BRD D9: an operator-token action. The admin UI panel asks for the token each time (PW1 FR-22); an agent "
            "holds no weights token, so the route refuses it before the service runs.")

OPERATOR_ONLY = (
    Exemption("POST", "/api/approvals/approve-batch", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "approval_operator_only", "status": 403,
        "drive": {"path": "/api/approvals/approve-batch", "json": {"approval_ids": [APPROVAL]}},
        "service": "miserver.services.approval_service:approve_batch"}, _APPROVALS, "sweep miServer 1"),
    Exemption("POST", "/api/approvals/{approval_id}/approve", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "approval_operator_only", "status": 403,
        "drive": {"path": f"/api/approvals/{APPROVAL}/approve"},
        "service": "miserver.services.approval_service:approve"}, _APPROVALS, "sweep miServer 2"),
    Exemption("POST", "/api/approvals/{approval_id}/reject", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "approval_operator_only", "status": 403,
        "drive": {"path": f"/api/approvals/{APPROVAL}/reject", "json": {"reason": "agent"}},
        "service": "miserver.services.approval_service:reject"}, _APPROVALS, "sweep miServer 3"),
    Exemption("PUT", "/api/settings/hf-token", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "settings_operator_only", "status": 403,
        "drive": {"path": "/api/settings/hf-token", "json": {"token": "hf_parityGuardFake000000000000000000000"}},
        "service": "miserver.services.hf_token:save_token", "seed": _SAVED_TOKEN}, _HF, "D1"),
    Exemption("DELETE", "/api/settings/hf-token", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "settings_operator_only", "status": 403,
        "drive": {"path": "/api/settings/hf-token"},
        "service": "miserver.services.hf_token:clear_token", "seed": _SAVED_TOKEN}, _HF, "D1"),
    Exemption("POST", "/api/weights/adapter/load", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "WEIGHTS_UNAUTHORIZED", "status": 401,
        "drive": {"path": "/api/weights/adapter/load", "json": {"path": "/data/adapters/parity-guard"}},
        "service": "miserver.services.adapter_service:AdapterService.load"}, _WEIGHTS, "D9"),
    Exemption("POST", "/api/weights/adapter/unload", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "WEIGHTS_UNAUTHORIZED", "status": 401,
        "drive": {"path": "/api/weights/adapter/unload"},
        "service": "miserver.services.adapter_service:AdapterService.unload"}, _WEIGHTS, "D9"),
    Exemption("POST", "/api/weights/clear-stale", "mcp", "OPERATOR_ONLY", {
        "refusal_code": "WEIGHTS_UNAUTHORIZED", "status": 401,
        "drive": {"path": "/api/weights/clear-stale"},
        "service": "miserver.services.weight_attachment:WeightService.clear_stale"}, _WEIGHTS, "D9"),
)

# ── COVERED: a twin route reaches the same service function ──────────────────────────────────────────────────────

_MONITORING_ALIAS = ("BRD D13 and PW1-D19: the deprecated alias of POST /api/monitoring/configure (same "
                     "MonitoringService.configure). No alias gets its own tool or control; it is retired later.")
_MONITORING = {
    "twin": "POST /api/monitoring/configure",
    "service": "dependency:miserver.api.dependencies:get_monitoring_service.configure",
    "returns": {"get_state": {"enabled": True, "sae_attached": True, "sae_id": "sae-x", "monitored_features": [1, 2],
                              "history_size": 100, "history_count": 0, "top_k": 10}},
    "drive": {"path": "/api/saes/monitoring", "json": {"enabled": True, "features": [1, 2]}},
    "twin_drive": {"path": "/api/monitoring/configure", "json": {"enabled": True, "features": [1, 2]}},
}
_CLUSTER = {
    "twin": "PUT /api/clusters/{cluster_id}/intensity",
    "service": "dependency:miserver.api.dependencies:get_cluster_service.set_intensity", "async": True,
    "returns": {"get_active_cluster": {"id": "cluster-parity"}},
    "result": {"profile_id": "cluster-parity", "intensity": 0.5, "reapplied": True},
    "drive": {"method": "PUT", "path": "/api/clusters/active/intensity", "json": {"intensity": 0.5, "reapply": True}},
    "twin_drive": {"method": "PUT", "path": "/api/clusters/cluster-parity/intensity",
                   "json": {"intensity": 0.5, "reapply": True}},
}
_SAVE = "function:miserver.services.runtime_settings:save_changes"
_ENV_SET = {"method": "PUT", "path": "/api/environment/LOG_LEVEL", "json": {"value": "INFO", "reason": "parity"}}
_ENV_BULK_SET = {"method": "PUT", "path": "/api/environment",
                 "json": {"values": {"LOG_LEVEL": "INFO"}, "reset": [], "reason": "parity"}}
_ENV_RESET = {"method": "DELETE", "path": "/api/environment/LOG_LEVEL?reason=parity"}
_ENV_BULK_RESET = {"method": "PUT", "path": "/api/environment",
                   "json": {"values": {}, "reset": ["LOG_LEVEL"], "reason": "parity"}}
_ENV = ("Sweep rows 20, 22 and 23: one key written through the per-key routes and through the one-save route reaches "
        "the same runtime_settings.save_changes with the same arguments (the per-key routes are its one-key form).")

COVERED = (
    Exemption("POST", "/api/saes/monitoring", "ui", "COVERED", _MONITORING, _MONITORING_ALIAS, "sweep miServer 81"),
    Exemption("POST", "/api/saes/monitoring", "mcp", "COVERED", _MONITORING, _MONITORING_ALIAS, "sweep miServer 81"),
    Exemption("PUT", "/api/clusters/active/intensity", "ui", "COVERED", _CLUSTER,
              "Sweep row 13: the admin UI's per-cluster dial (ClusterCard) sets the active cluster's intensity "
              "through PUT /api/clusters/{id}/intensity, the same ClusterService.set_intensity.", "sweep miServer 13"),
    Exemption("PUT", "/api/environment", "ui", "COVERED",
              {"twin": "PUT /api/environment/{key}", "service": _SAVE, "drive": _ENV_BULK_SET, "twin_drive": _ENV_SET},
              _ENV, "sweep miServer 20"),
    Exemption("PUT", "/api/environment/{key}", "mcp", "COVERED",
              {"twin": "PUT /api/environment", "service": _SAVE, "drive": _ENV_SET, "twin_drive": _ENV_BULK_SET},
              _ENV, "sweep miServer 23"),
    Exemption("DELETE", "/api/environment/{key}", "mcp", "COVERED",
              {"twin": "PUT /api/environment", "service": _SAVE, "drive": _ENV_RESET, "twin_drive": _ENV_BULK_RESET},
              _ENV, "sweep miServer 22"),
)

# ── INTERNAL: a named non-operator caller in a sibling ───────────────────────────────────────────────────────────

_SAMPLE = ("Sweep row 55: miWorkbench's backend draws the turns a session spot-check reads (038). Agents start and read "
           "spot-checks with start_probe_spot_check; the operator with miWorkbench's spot-check screen.")
_SAMPLE_CALLER = {"repo": "miWorkbench", "caller": "backend/src/services/miserver_read.py#SessionReader.sample",
                  "proof": "function_calls"}

#: miForge's hot-update protocol (BRD D9): the op each route is, in miForge's `OPS` table.
HOT_UPDATE_OPS = {
    "attach": 102, "commit-begin": 104, "commit-end": 105, "detach": 106, "heartbeat": 107, "load": 108,
    "quiesce": 109, "resume": 110, "save": 111,
}
_HOT_UPDATE = ("BRD D9: miForge's hot-update protocol under a trainer token (step barrier, attach, save and load). "
               "Not an operator capability on either surface; a cross-repo test proves miForge's client still calls "
               "the path.")


def _hot_update(op: str, side: str) -> Exemption:
    return Exemption("POST", f"/api/weights/{op}", side, "INTERNAL", {
        "repo": "miForge", "caller": "backend/src/training/hotupdate/client.py#WeightsClient.call", "proof": "op_table",
        "table": "OPS", "op": op, "call_sites_under": "backend/src/training/hotupdate"},
        _HOT_UPDATE, f"sweep miServer {HOT_UPDATE_OPS[op]}")


#: ENH014-PW0-R1 (operator, 2026-11-30, about 7:15 AM ET): the ten routes of the model lease and the OpenAI-compatible
#: `/v1` plane that the admin UI does not call are OPEN UI-side gaps, held as baseline rows (`baseline.json`, each
#: citing its sweep row) for a later train to build. They are NOT exempt as INTERNAL "called by the relay": a relay is
#: the route's MCP side, never a stand-in for its UI side (`guard.validate_exemption` refuses such a record).

#: 055 FR-055.24 (2026-12-28, when miWorkbench main registered `miserver_upload_probe_weights` and the relay left
#: `awaited_relays`): the weights upload's MCP side. The tool never carries tensor bytes, so it does not call miServer
#: itself: it asks miWorkbench's backend (`POST /probe-monitors/probes/{id}/send-weights-to-miserver`), whose
#: `send_weights` streams the built file to this route. The registry's relay reader sees only direct miServer calls,
#: so the side is proven from the backend function's own code, in the cross-repo job: `_put_file`, the one function
#: issuing the PUT for `send_weights` and (056) `send_steer_parity` since miWorkbench `2456ec779`. The caller is a backend service,
#: not a relay (ENH014-PW0-R1 is kept: `src/mcp_server/` callers stay refused).
_WEIGHTS_UPLOAD = ("055 FR-055.24: an agent uploads probe weights with miWorkbench's miserver_upload_probe_weights, which "
                   "has miWorkbench's backend stream the file server to server (tool arguments never carry tensor "
                   "bytes); that backend's send_weights issues this PUT through _put_file.")

INTERNAL = (
    Exemption("PUT", "/api/probes/{probe_id}/weights", "mcp", "INTERNAL",
              {"repo": "miWorkbench", "caller": "backend/src/services/miserver_probe_send.py#_put_file",
               "proof": "function_calls"}, _WEIGHTS_UPLOAD, "FR-055.24"),
    Exemption("POST", "/api/probes/sessions/sample", "ui", "INTERNAL", _SAMPLE_CALLER, _SAMPLE, "sweep miServer 55"),
    Exemption("POST", "/api/probes/sessions/sample", "mcp", "INTERNAL", _SAMPLE_CALLER, _SAMPLE, "sweep miServer 55"),
    *(_hot_update(op, side) for op in sorted(HOT_UPDATE_OPS) for side in ("ui", "mcp")),
)

# ── DECISION ─────────────────────────────────────────────────────────────────────────────────────────────────────

_AGENT_PROTOCOL = ("058 FPRD §4 and FTID IC-058-9, 059 FTID IC-059-8: the address a coding agent connects to. It is the loaded model's "
                   "answer in that agent's own protocol; the operator and MCP clients get the same answer from "
                   "POST /v1/chat/completions, which has the playground and miserver_generate.")

DECISION = tuple(
    Exemption("POST", path, side, "DECISION", {"decision": "ENH020-PD1"}, _AGENT_PROTOCOL, "ENH020-PD1")
    for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/responses") for side in ("ui", "mcp"))

EXEMPTIONS: tuple[Exemption, ...] = (*OPERATOR_ONLY, *COVERED, *INTERNAL, *DECISION)
