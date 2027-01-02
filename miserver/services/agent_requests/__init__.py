"""What the coding-agent endpoints share (Feature 057): one internal request, built on the chat request.

No route lives here, and nothing here can load, unload or change a model (D4).
"""

from miserver.services.agent_requests.context import AgentChatRequest, AgentContext, agent_context
from miserver.services.agent_requests.messages import (
    Call,
    Image,
    Mapped,
    Pdf,
    Reasoning,
    Result,
    Text,
    to_chat_messages,
)
from miserver.services.agent_requests.names import resolve_agent_model
from miserver.services.agent_requests.prepare import PreparedAgentRequest, prepare
from miserver.services.agent_requests.stream import (
    AgentEvent,
    Failed,
    Finished,
    KeepAlive,
    ReasoningDelta,
    Report,
    Started,
    TextDelta,
    ToolCall,
    agent_events,
)
from miserver.services.agent_requests.tools import AgentTools, ClientTool, build_tools

__all__ = [
    "AgentChatRequest",
    "AgentContext",
    "AgentEvent",
    "AgentTools",
    "Call",
    "ClientTool",
    "Failed",
    "Finished",
    "Image",
    "KeepAlive",
    "Mapped",
    "Pdf",
    "PreparedAgentRequest",
    "Reasoning",
    "ReasoningDelta",
    "Report",
    "Result",
    "Started",
    "Text",
    "TextDelta",
    "ToolCall",
    "agent_context",
    "agent_events",
    "build_tools",
    "prepare",
    "resolve_agent_model",
    "to_chat_messages",
]
