"""The internal request of the agent endpoints, and what travels with it (057 FTID §3.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Optional

from pydantic import PrivateAttr

from miserver.api.schemas.openai import ChatCompletionRequest
from miserver.core.errors import ModelBusyError
from miserver.services.generation_stop import first_stop

if TYPE_CHECKING:
    from miserver.api.request_policy import Endpoint


@dataclass
class AgentContext:
    """Facts the engines need that no chat field holds. Built by an endpoint, never read from JSON."""

    endpoint: "Endpoint"
    #: The tools the template lists, by the name the model is shown.
    visible: frozenset[str] = frozenset()
    #: The same tools with the schemas the grammar can enforce.
    grammar_tools: list[dict[str, Any]] = field(default_factory=list)
    #: Shown name -> the client's own schema, for the check after generation.
    full_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Shown name -> (namespace, the client's name), to answer with the name the client sent.
    names: dict[str, tuple[Optional[str], str]] = field(default_factory=dict)
    #: The run `prepare` made (GGUF only), and a weak reference to the model object it counted the prompt for.
    prepared_run: Any = None
    prepared_model: Any = None
    prompt_tokens: int = 0
    #: Of those, how many the engine read: the rest it still had from the last prompt. None: not measured.
    prompt_tokens_read: Optional[int] = None
    #: The client's stop string that ended the answer. Chat's `finish_reason` is "stop" for that and for the
    #: model's own end alike, so the engine states it here (058 FR-058.5).
    stop_sequence: Optional[str] = None


class AgentChatRequest(ChatCompletionRequest):
    """A chat request an agent endpoint built.

    The context is a private attribute: Pydantic never fills one from input, and `model_copy` keeps it.
    A public field could be posted to `/v1/chat/completions`, whose schema keeps unknown fields.
    """

    renders_own_prompt: ClassVar[bool] = True

    _agent: Optional[AgentContext] = PrivateAttr(default=None)

    @classmethod
    def build(cls, context: AgentContext, **fields: Any) -> "AgentChatRequest":
        request = cls(**fields)
        request._agent = context
        return request


def agent_context(request: Any) -> Optional[AgentContext]:
    """The context of an agent request, or None for any other request."""
    return request._agent if isinstance(request, AgentChatRequest) else None


def note_stop(request: Any, text: str, stops: Optional[Sequence[str]]) -> None:
    """Record which stop string ended an agent's answer. Nothing for any other request."""
    context = agent_context(request)
    found = first_stop(text, stops or ()) if context is not None else None
    if context is not None and found is not None:
        context.stop_sequence = found[1]


def loaded_again(request: Any, inference: Any) -> Optional[ModelBusyError]:
    """The refusal when an agent's request was prepared for another model object than the one loaded now.

    It may have the same name and another context window. Ask where the answer starts: once the slot is held, or,
    with continuous batching, which holds none, just before the batch takes the request.

    The model is read for an agent's request only: reading it raises when none is loaded, and chat has its own answer.
    """
    context = agent_context(request)
    if context is None or context.prepared_model is None or context.prepared_model() is inference._model:
        return None
    return ModelBusyError("The model was loaded again while this request waited. Send it again.")
