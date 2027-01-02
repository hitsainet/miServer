"""Which model an agent's request means (FR-057.22 to FR-057.25, D4).

The loaded model, or a refusal. Chat loads a named model on demand; an agent sends a name from its own
settings with every request, so the same rule here would replace the operator's model by accident.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from miserver.services.agent_requests.errors import AgentModelUnknownError, AgentNoModelError


def resolve_agent_model(name: str, inference: Any, mapped: Collection[str]) -> str:
    """The served name of the loaded model, when `name` means it.

    Args:
        mapped: the operator's extra names for "the loaded model" (`AGENT_MODEL_NAMES`). Passed in, so a
            caller that forgets the setting fails instead of refusing every mapped name.

    Raises:
        AgentNoModelError: nothing is loaded.
        AgentModelUnknownError: another name; the message gives the loaded model's name.
    """
    # Imported here: the routes that call this module are in the same package as the resolver.
    from miserver.api.routes.openai.model_resolution import resident_names, served_name_of

    info = inference.get_loaded_model_info()
    if info is None:
        raise AgentNoModelError("No model is loaded. Load one in miServer, then try again.")
    served = served_name_of(info) or str(info.name)
    if name in resident_names(info) or name in mapped:
        return served
    raise AgentModelUnknownError(
        f"The model '{name}' is not loaded. This server has '{served}' loaded and does not change models for "
        f"an agent's request. Use '{served}', or ask the operator to map '{name}' to the loaded model.",
        details={"param": "model", "model": name, "loaded": served},
    )
