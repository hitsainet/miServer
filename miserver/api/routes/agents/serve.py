"""What the coding-agent routes do alike, whatever the protocol (058, 059).

Nothing here can load, unload or change a model (ENH-020 D4): there is no load path in this module.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import Request, Response

from miserver.api.probe_request_meta import (
    parse_origin_header,
    parse_session_header,
    resolve_request_meta,
    response_headers,
)
from miserver.api.provenance import pre_generation, report_headers
from miserver.api.request_policy import (
    IGNORED_FIELDS_HEADER,
    STRICT_HEADER,
    Endpoint,
    PolicyResult,
    engine_of,
    evaluate,
    ignored_fields_header,
    model_name_of,
    parse_strict,
    report_unused,
)
from miserver.api.routes.agents.client import EventStream, unless_client_leaves
from miserver.api.routes.openai.errors import OpenAIRefusal, refuse_if_non_generative
from miserver.core.config import settings
from miserver.core.errors import ModelBusyError, UnusedFieldsRefusedError
from miserver.services.agent_requests import (
    AgentChatRequest,
    agent_events,
    prepare,
    resolve_agent_model,
    to_chat_messages,
)
from miserver.services.agent_requests.build import Choice, build_request, chat_template, offer_tools
from miserver.services.agent_requests.errors import AgentRefusal
from miserver.services.agent_requests.prepare import PreparedAgentRequest, model_kept_open
from miserver.services.agent_requests.stream import Failed
from miserver.services.agent_requests.write import AnswerWriter, Wire, sse


@dataclass(frozen=True)
class Protocol:
    """One client's form: how its request is read and how the answer is written."""

    endpoint: Endpoint
    map_tools: Callable[[Any], tuple[list[Any], list[str]]]
    map_choice: Callable[[Any], Choice]
    map_parts: Callable[[Any, Any], tuple[list[Any], list[str]]]
    map_settings: Callable[[Any, str], Any]
    #: (body, prepared request) -> the writer.
    writer: Callable[[Any, PreparedAgentRequest], AnswerWriter]
    collect: Callable[[AsyncIterator[Wire]], Awaitable[Wire]]
    #: The answer to a request that failed after it was accepted.
    error: Callable[[Failed, Mapping[str, str]], Response]
    #: The name this protocol gives a chat field whose value was changed.
    own_name: Mapping[str, str] = field(default_factory=dict)
    #: Fields its client sends with every request and nothing here uses. They alone are no warning in the log.
    usual: frozenset[str] = frozenset()


@dataclass
class Mapped:
    request: AgentChatRequest
    policy: PolicyResult
    strict: bool
    #: The model all of it was worked out for.
    loaded: Any


def refuse_if_replaced(loaded: Any, name: str, inference: Any) -> None:
    """After every wait: what was worked out for one model must not be used with the next.

    Raises:
        AgentNoModelError, AgentModelUnknownError: see `resolve_agent_model`.
        ModelBusyError: the model was loaded again, or another one answers to the same name. A retry works.
    """
    if inference._model_state.current is not loaded:
        resolve_agent_model(name, inference, settings.AGENT_MODEL_NAMES)
        raise ModelBusyError("The model was replaced while this request was being read. Try again.")


async def map_request(
    protocol: Protocol, body: Any, http_request: Request, service: Any, inference: Any,
) -> Mapped:
    """Everything that is decided before the prompt is counted. The order decides which error a client sees."""
    strict = parse_strict(http_request.headers.get(STRICT_HEADER))
    model, loaded = resolve_agent_model(body.model, inference, settings.AGENT_MODEL_NAMES), inference._model_state.current
    info = inference.get_loaded_model_info()
    row = await service.get_model(info.model_id)
    try:
        refuse_if_non_generative(model, row)
    except OpenAIRefusal as refusal:  # a finished response, in chat's form
        raise AgentRefusal(json.loads(bytes(refusal.response.body))["error"]["message"]) from None
    policy = evaluate(body, protocol.endpoint, engine_of(row), strict=strict, model_name=model_name_of(row))

    own, hosted = protocol.map_tools(body)
    choice = protocol.map_choice(body)
    tools = await offer_tools(own, choice, inference)
    refuse_if_replaced(loaded, body.model, inference)
    with model_kept_open(inference):  # read now: a long conversation takes a while to map
        template = chat_template(inference)
    parts, dropped = protocol.map_parts(body, tools)
    chat = to_chat_messages(parts)
    wanted = protocol.map_settings(body, template)
    policy.unused += hosted + [where for where, _ in tools.left_out] + dropped + chat.replaced + wanted.unused
    request = build_request(
        protocol.endpoint, model, chat, tools, choice, temperature=getattr(body, "temperature", None),
        top_p=getattr(body, "top_p", None), **wanted.fields)
    return Mapped(request, policy, strict, loaded)


def report(
    protocol: Protocol, mapped: Mapped, adjusted: list[tuple[str, str]], http_request: Request,
) -> Optional[str]:
    """Log what is not used, or refuse it under strict mode. Returns the header's value."""
    named = [protocol.own_name.get(name, name) for name, _ in adjusted]
    unused = mapped.policy.unused = list(dict.fromkeys(mapped.policy.unused + named))
    if unused and mapped.strict:
        raise UnusedFieldsRefusedError(
            f"{STRICT_HEADER} is set and this request carries content the server would not use as sent: "
            + ", ".join(unused), details={"param": unused[0], "fields": unused})
    report_unused(mapped.policy, protocol.endpoint, http_request.headers, protocol.usual)
    return ignored_fields_header(mapped.policy)


async def answer(
    protocol: Protocol, body: Any, limit: Optional[int], http_request: Request, response: Response, service: Any,
    inference: Any, session: Optional[str], origin: Optional[str],
) -> Any:
    """The answer, streamed or whole.

    Args:
        limit: the output limit the client asked for, or None for the rest of the window.
        session, origin: the values of the two probe headers.
    """
    session_id, origin_name = parse_session_header(session), parse_origin_header(origin)
    mapped = await map_request(protocol, body, http_request, service, inference)
    prepared = await prepare(mapped.request, limit, inference)
    ignored = report(protocol, mapped, prepared.adjusted, http_request)

    request = prepared.request
    pre = await pre_generation(request, inference, chat=True)
    meta = await resolve_request_meta(request.messages, session_id, served_model=request.model, origin=origin_name)
    headers = {"X-miLLM-Backend": inference.backend_name, **response_headers(meta)}
    if ignored:
        headers[IGNORED_FIELDS_HEADER] = ignored

    writer = protocol.writer(body, prepared)
    wire = writer.write(agent_events(prepared, inference, pre=pre, ignored_header=ignored))
    if body.stream:
        async def lines() -> AsyncGenerator[str, None]:
            async with aclosing(wire) as events:  # type: ignore[type-var]
                async for event in events:
                    yield sse(event)

        return EventStream(lines(), headers)

    async def whole() -> Wire:
        async with aclosing(wire) as events:  # type: ignore[type-var]
            return await protocol.collect(events)

    message = await unless_client_leaves(whole(), http_request)
    if message is None:
        return Response(status_code=499)  # nobody reads it
    if writer.failure is not None:
        return protocol.error(writer.failure, headers)
    response.headers.update(headers)
    response.headers.update(report_headers(message.get("miserver") or {}))  # known only now, as in chat
    return message
