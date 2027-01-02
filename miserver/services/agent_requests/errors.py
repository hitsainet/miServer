"""Refusals of the agent endpoints (057 FTDD §7). Each endpoint writes them in its own client's form.

One class per code: `ERROR_STATUS_MAP` and its completeness test read codes from the classes.
"""

from __future__ import annotations

from miserver.core import next_tools
from miserver.core.backpressure import SHOULD_RETRY_HEADER
from miserver.core.errors import MiServerError


class AgentRefusal(MiServerError):
    """Base of every refusal decided before an agent's answer starts."""

    code = "AGENT_REQUEST_REFUSED"
    status_code = 400


class AgentModelUnknownError(AgentRefusal):
    """The request names a model that is neither the loaded one nor a mapped name (FR-057.25)."""

    code = "AGENT_MODEL_UNKNOWN"
    #: Codex stops at once on this code and shows the message. It tries again on any other 404.
    openai_error_code = "model_not_found"
    status_code = 404
    next_tool = next_tools.SET_ENVIRONMENT


class AgentNoModelError(AgentRefusal):
    """No model is loaded. Waiting does not help, so the client is told not to retry (FR-057.25)."""

    code = "AGENT_NO_MODEL"
    status_code = 503
    headers = {SHOULD_RETRY_HEADER: "false"}
    message_is_client_safe = True
    next_tool = next_tools.LOAD_MODEL


class AgentPromptTooLongError(AgentRefusal):
    """The prompt does not leave room for an answer. `details` holds both numbers (FR-057.16)."""

    code = "AGENT_PROMPT_TOO_LONG"
    #: The code clients of the OpenAI form know this by. Chat keeps its own refusal.
    openai_error_code = "context_length_exceeded"


class AgentNoUsableToolsError(AgentRefusal):
    """Tools were sent and none can be offered, or the one the client requires cannot (FR-057.13)."""

    code = "AGENT_NO_USABLE_TOOLS"


class AgentContentUnsupportedError(AgentRefusal):
    """Content the loaded model cannot read, such as an image in a user message (FR-057.6)."""

    code = "AGENT_CONTENT_UNSUPPORTED"
