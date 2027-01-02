"""Every MCP tool an error's `next` field can name (040 FR-040.17, FR-040.35; ID-3).

miWorkbench checks each name against its LIVE tool registry (BR-071, 042 FR-042.20), reading the
published copy `docs/schemas/next-tool-hints.json` (pinned equal to this module by
`tests/unit/core/test_next_tools.py`). The values are miWorkbench tool names: `miserver_*` since P4-H
(2026-11-11, after its MCP rename went live; FR-040.35), `millm_*` before. Plain module-level assignments on purpose: (p9: keep, frozen value)
042's resolver reads module-level string constants (F-6). Every `next_tool` in `miserver/` names one.
ENH-016 (046 12.1, 047 13.1, 048 9.1; 2026-12-12): the J-Lens, watchlist and intervention-profile hints.
ENH-018 (049 round 1, 2026-12-16): `miserver_attach_sae` for SAE_ENCODE_UNSUPPORTED.
ENH-019 (056 11.1, FR-056.46; 2026-12-28): the barrier-steering refusals' hints. One name is NOT a relay of miServer:
`start_barrier_acceptance` is miWorkbench's own steering-acceptance tool (070 FR-070.8), the fix for a definition that
carries no acceptance or one for another head. It is the only name without the `miserver_` prefix (MIWORKBENCH_NATIVE);
the cross-repo tests resolve it against miWorkbench's native categories.
ENH-019 (055 11.1; 2026-12-29): the nonlinear-probe refusals' hints. `miserver_probe_status` (its `architectures` lists
the served types), `miserver_download_model` (a ceiling resolves from the downloaded checkpoint) and
`export_probe_definition`, miWorkbench's own tool that fetches the definition it built (MIWORKBENCH_NATIVE): the fix
for a definition or weights file this server cannot take as sent.
"""

ACTIVATE_JLENS_PROFILE = "miserver_activate_jlens_profile"
ARM_BARRIER_STEERING = "miserver_arm_barrier_steering"
ARM_BEHAVIOUR = "miserver_arm_behaviour"
ARM_PROBE = "miserver_arm_probe"
ATTACH_SAE = "miserver_attach_sae"
BARRIER_STEERING_STATUS = "miserver_barrier_steering_status"
CLEAR_BEHAVIOUR_RULE_SIGNALS = "miserver_clear_behaviour_rule_signals"
DEACTIVATE_CIRCUIT = "miserver_deactivate_circuit"
DEACTIVATE_CLUSTER = "miserver_deactivate_cluster"
DEACTIVATE_JLENS_PROFILE = "miserver_deactivate_jlens_profile"
DEACTIVATE_PROFILE = "miserver_deactivate_profile"
DELETE_PROBE = "miserver_delete_probe"
DELETE_RULE_SET = "miserver_delete_rule_set"
DISARM_BARRIER_STEERING = "miserver_disarm_barrier_steering"
DISARM_BEHAVIOUR = "miserver_disarm_behaviour"
DISARM_WATCHLIST = "miserver_disarm_watchlist"
DOWNLOAD_MODEL = "miserver_download_model"
EVALUATE_RULE_SET = "miserver_evaluate_rule_set"
EXPORT_PROBE_DEFINITION = "export_probe_definition"
GET_APPROVAL_STATUS = "miserver_get_approval_status"
GET_PROBE_LIMIT_RECOMMENDATION = "miserver_get_probe_limit_recommendation"
IMPORT_JLENS_LENS = "miserver_import_jlens_lens"
LIST_APPROVALS = "miserver_list_approvals"
LIST_PROBES = "miserver_list_probes"
LIST_RULE_SETS = "miserver_list_rule_sets"
LIST_RULE_VALIDATORS = "miserver_list_rule_validators"
LOAD_MODEL = "miserver_load_model"
MEASURE_PROBE_CAPACITY = "miserver_measure_probe_capacity"
MOUNT_JLENS_LENS = "miserver_mount_jlens_lens"
PREVIEW_BARRIER_STEERING = "miserver_preview_barrier_steering"
PROBE_PARITY = "miserver_probe_parity"
PROBE_STATUS = "miserver_probe_status"
REQUEST_JLENS_UNGATED_OVERRIDE = "miserver_request_jlens_ungated_override"
SCORE_PROBES = "miserver_score_probes"
SET_ENVIRONMENT = "miserver_set_environment"
START_BARRIER_ACCEPTANCE = "start_barrier_acceptance"
UNMOUNT_JLENS_LENS = "miserver_unmount_jlens_lens"
UPLOAD_PROBE_WEIGHTS = "miserver_upload_probe_weights"
VALIDATE_RULE_SET = "miserver_validate_rule_set"

#: Names on miWorkbench's own surface, not relays of miServer (no `miserver_` prefix).
MIWORKBENCH_NATIVE: frozenset[str] = frozenset({START_BARRIER_ACCEPTANCE, EXPORT_PROBE_DEFINITION})

__all__ = [
    "ACTIVATE_JLENS_PROFILE",
    "ARM_BARRIER_STEERING",
    "ARM_BEHAVIOUR",
    "ARM_PROBE",
    "ATTACH_SAE",
    "BARRIER_STEERING_STATUS",
    "CLEAR_BEHAVIOUR_RULE_SIGNALS",
    "DEACTIVATE_CIRCUIT",
    "DEACTIVATE_CLUSTER",
    "DEACTIVATE_JLENS_PROFILE",
    "DEACTIVATE_PROFILE",
    "DELETE_PROBE",
    "DELETE_RULE_SET",
    "DISARM_BARRIER_STEERING",
    "DISARM_BEHAVIOUR",
    "DISARM_WATCHLIST",
    "DOWNLOAD_MODEL",
    "EVALUATE_RULE_SET",
    "EXPORT_PROBE_DEFINITION",
    "GET_APPROVAL_STATUS",
    "GET_PROBE_LIMIT_RECOMMENDATION",
    "IMPORT_JLENS_LENS",
    "LIST_APPROVALS",
    "LIST_PROBES",
    "LIST_RULE_SETS",
    "LIST_RULE_VALIDATORS",
    "LOAD_MODEL",
    "MEASURE_PROBE_CAPACITY",
    "MOUNT_JLENS_LENS",
    "PREVIEW_BARRIER_STEERING",
    "PROBE_PARITY",
    "PROBE_STATUS",
    "REQUEST_JLENS_UNGATED_OVERRIDE",
    "SCORE_PROBES",
    "SET_ENVIRONMENT",
    "START_BARRIER_ACCEPTANCE",
    "UNMOUNT_JLENS_LENS",
    "UPLOAD_PROBE_WEIGHTS",
    "VALIDATE_RULE_SET",
]

ALL: frozenset[str] = frozenset(globals()[name] for name in __all__)
