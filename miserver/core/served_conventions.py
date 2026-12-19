"""The conventions miServer serves under, by the names miWorkbench 057 registered (ENH-018 049 FR-049.26).

`GET /api/serving-math` answers these. `test_serving_math_routes.py` compares each name with the vendored 057 files
(`sae-encode-cases.json`, `steering-document-cases.json`, the handoff schema), so a rename here fails there.
"""

from __future__ import annotations

from typing import Any

#: The frozen document prefix (ENH-009), spelled in two parts as miWorkbench does.
_FROZEN_PREFIX = "mi" + "studio"


def conventions() -> dict[str, Any]:
    from miserver.core.document_versions import SERVED_SCOPE, SERVED_UNIT
    from miserver.core.steering_sign import SIGN_RULE_ID
    from miserver.services import jlens_watch_registry as registry
    from miserver.services import parity_rule

    definition = registry.DEFINITIONS[registry.REFERENCE_DEFINITION_ID]
    return {
        "sae_encode": _FROZEN_PREFIX + ".sae-encode/1",
        "strength_unit": SERVED_UNIT,
        "steering_scope": SERVED_SCOPE,
        "sign_rule": SIGN_RULE_ID,
        "sensing_threshold": "theta = max(floor, epsilon * max_activation); a missing max_activation refuses",
        "watchlist_bias": {"unembedding_bias": definition.unembedding_bias},
        "reference_centring": "none",
        "affine_bias": "none",
        "parity_rule": parity_rule.RULE_ID,
    }
