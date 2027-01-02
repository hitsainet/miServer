"""A client's tools, conversation and settings as one internal request, for the model that is loaded (057, 058).

Each endpoint reads its own wire form into `ClientTool`, `Choice` and neutral parts. What depends on the model
(its template, its call format, its grammar) is decided here, once for both.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import weakref
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

from miserver.services.agent_requests.context import AgentChatRequest, AgentContext
from miserver.services.agent_requests.errors import AgentNoUsableToolsError
from miserver.services.agent_requests.messages import Mapped
from miserver.services.agent_requests.prepare import model_kept_open
from miserver.services.agent_requests.tools import AgentTools, ClientTool, build_tools, shown_name
from miserver.services.tool_calls import (
    UNRECOGNISED_FORMAT,
    UNSUPPORTED_TEMPLATE,
    _template_text,
    detect_format,
    template_takes_tools,
)

if TYPE_CHECKING:
    from miserver.api.request_policy import Endpoint


@dataclass(frozen=True)
class Choice:
    """What the client says about calling. `name` is its own name for the one tool it requires."""

    mode: Literal["auto", "none", "required"] = "auto"
    name: Optional[str] = None
    namespace: Optional[str] = None
    parallel: bool = True


#: model object -> what `build_tools` worked out for it. Weak: an unloaded model takes its entry along.
_BUILT: weakref.WeakKeyDictionary[Any, MutableMapping[str, Any]] = weakref.WeakKeyDictionary()


def chat_template(inference: Any) -> str:
    """The text of the loaded model's chat template, or ""."""
    if inference._engine_is_llamacpp():
        text = (getattr(inference._model, "metadata", None) or {}).get("tokenizer.chat_template")
        return text if isinstance(text, str) else ""
    return _template_text(inference._tokenizer)


def template_reads(template: str, name: str) -> bool:
    """Whether the template names this variable. Jinja ignores one it does not name, and says nothing."""
    return re.search(rf"\b{re.escape(name)}\b", template) is not None


def _build(inference: Any, tools: Sequence[ClientTool], demanded: Any, template: str) -> AgentTools:
    fmt = detect_format(template)
    if not template_takes_tools(template) or fmt is None:
        why = UNRECOGNISED_FORMAT if template_takes_tools(template) else UNSUPPORTED_TEMPLATE
        raise AgentNoUsableToolsError(f"The request has tools, and {why}.", details={"param": "tools"})
    if not inference._engine_is_llamacpp():
        return build_tools(tools, demanded=demanded)
    from miserver.services.llamacpp_tools import GGUF_FORMATS, UNCONSTRAINED_FORMAT

    if fmt not in GGUF_FORMATS:
        raise AgentNoUsableToolsError(
            f"The request has tools, and {UNCONSTRAINED_FORMAT.format(fmt=fmt)}.", details={"param": "tools"})

    def builds(tool: dict[str, Any]) -> Any:
        return inference._llamacpp_call_grammar(
            fmt, [tool], allowed=frozenset({tool["function"]["name"]}), parallel=False)

    return build_tools(tools, fmt=fmt, builds=builds, demanded=demanded,
                       built=_BUILT.setdefault(inference._model, {}))


def _offer(inference: Any, tools: Sequence[ClientTool], demanded: Any) -> AgentTools:
    with model_kept_open(inference):
        return _build(inference, tools, demanded, chat_template(inference))


async def offer_tools(tools: Sequence[ClientTool], choice: Choice, inference: Any) -> AgentTools:
    """The client's tools as the loaded model can be offered them.

    Raises:
        AgentNoUsableToolsError: none can be offered, or the one the client requires cannot.
    """
    if choice.mode == "none" or not tools:
        if choice.mode == "required":
            raise AgentNoUsableToolsError("`tool_choice` requires a call, and the request has no tools.",
                                          details={"param": "tool_choice"})
        # Nothing is shown or called. The names are still needed for the calls of earlier turns.
        return build_tools([dataclasses.replace(t, callable=False) for t in tools])
    demanded = (choice.namespace, choice.name) if choice.name is not None else None
    if demanded is not None and demanded not in {(t.namespace, t.name) for t in tools if t.callable}:
        raise AgentNoUsableToolsError(
            f"`tool_choice` requires the tool '{choice.name}', which the request does not offer.",
            details={"param": "tool_choice"})
    if not any(t.callable for t in tools):
        raise AgentNoUsableToolsError(
            "None of the tools in the request can be called: each of them is still to be loaded, and the request "
            "has no tool that loads them.", details={"param": "tools"})
    # In a thread: a hundred large tools take seconds the first time, and other answers are running.
    return await asyncio.to_thread(_offer, inference, tools, demanded)


def name_in_history(tools: AgentTools, name: str, namespace: Optional[str] = None) -> str:
    """What an earlier call is shown as. A tool no longer in the list keeps the name it would have had."""
    return tools.shown(name, namespace) or shown_name(name, namespace)


def definition(tools: AgentTools, name: str, namespace: Optional[str] = None) -> Optional[str]:
    """One callable tool as a line of JSON, the same object the template is given for a listed one."""
    shown = tools.shown(name, namespace)
    for tool in tools.chat_tools:
        if tool["function"]["name"] == shown:
            return json.dumps(tool, ensure_ascii=False)
    return None


def build_request(endpoint: "Endpoint", model: str, mapped: Mapped, tools: AgentTools, choice: Choice,
                  **fields: Any) -> AgentChatRequest:
    """The internal request. `fields` are chat's own; None means the client did not say."""
    context = AgentContext(endpoint=endpoint, visible=tools.visible, grammar_tools=tools.grammar_tools,
                           full_schemas=tools.full_schemas, names=tools.names)
    body = {k: v for k, v in fields.items() if v is not None}
    if tools.chat_tools:
        body["tools"] = tools.chat_tools
        body["tool_choice"] = choice.mode if choice.name is None else {
            "type": "function", "function": {"name": name_in_history(tools, choice.name, choice.namespace)}}
        body["parallel_tool_calls"] = choice.parallel
    return AgentChatRequest.build(context, model=model, messages=mapped.messages, stream=True, **body)
