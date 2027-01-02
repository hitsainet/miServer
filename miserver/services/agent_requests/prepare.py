"""Render, count and fit an agent's request before any part of its answer is sent (057 FR-057.15 to FR-057.17).

After this returns, the endpoint may send its 200: what can still fail is the model, not the request.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from miserver.api.schemas.openai import renders_tools
from miserver.core.errors import FieldNotHonouredError, ModelBusyError
from miserver.core.logging import get_logger
from miserver.services.agent_requests.context import AgentChatRequest, agent_context
from miserver.services.agent_requests.errors import AgentNoModelError, AgentPromptTooLongError

logger = get_logger(__name__)

#: The room every prompt must leave for the answer (PD-057-1): this many tokens, or an eighth of a small window.
ANSWER_ROOM = 1024
#: The template variable for a level of effort.
EFFORT = "reasoning_effort"


@dataclass
class PreparedAgentRequest:
    request: AgentChatRequest
    prompt_tokens: int
    #: None when the model states none (transformers only).
    window: Optional[int]
    #: The output limit that applies. Never None: an agent that sends no limit gets the rest of the window.
    limit: int
    #: (chat field, why) for a value that was changed or not used. The endpoint reports it under its own name.
    adjusted: list[tuple[str, str]] = field(default_factory=list)


def fit(prompt_tokens: int, window: Optional[int], requested: Optional[int]) -> int:
    """The output limit for a prompt in a window.

    Raises:
        AgentPromptTooLongError: the prompt leaves less than the answer's room.
    """
    if window is None:
        from miserver.api.schemas.openai import DEFAULT_MAX_TOKENS

        return requested or DEFAULT_MAX_TOKENS
    # At least 2: llama.cpp refuses a prompt that fills the window, which takes one, and an answer needs one.
    maximum = max(0, window - max(2, min(ANSWER_ROOM, window // 8)))
    if prompt_tokens > maximum:
        raise AgentPromptTooLongError(
            f"prompt is too long: {prompt_tokens} tokens > {maximum} maximum",
            details={"prompt_tokens": prompt_tokens, "max_prompt_tokens": maximum, "max_context_tokens": window},
        )
    room = window - prompt_tokens - 1
    return min(requested or room, room)


@contextlib.contextmanager
def model_kept_open(inference: Any) -> Iterator[None]:
    """No unload closes the model while the block reads it.

    Raises:
        AgentNoModelError: it is gone already.
        ModelBusyError: it is being unloaded.
    """
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(inference._model_state.reading())
        except ModelBusyError:
            inference.refuse_if_unloading()
            raise AgentNoModelError("The model was unloaded while the request was being read. Load one in miServer, "
                                    "then try again.") from None
        yield


def _count_gguf(request: AgentChatRequest, inference: Any, count_only: bool) -> tuple[int, int]:
    """(prompt tokens, window). Keeps the run, so the stream does not render a second time."""
    with model_kept_open(inference):
        model = inference._model
        run = inference._llamacpp_tool_run(request, count_only=count_only)
        context = agent_context(request)
        assert context is not None
        if not count_only:
            context.prepared_run = run
        return len(run.prompt_tokens), int(model.n_ctx())


def _count_transformers(request: AgentChatRequest, inference: Any) -> tuple[int, Optional[int]]:
    from miserver.services.inference.memory import _served_max_context
    from miserver.services.prompt_encoding import encode_rendered_chat

    with model_kept_open(inference):
        prompt, _ = inference._chat_prompt(request)
        ids = encode_rendered_chat(inference._tokenizer, prompt, return_tensors="pt")["input_ids"]
        return int(ids.shape[1]), _served_max_context(getattr(inference._model, "config", None))


async def _count(
    request: AgentChatRequest, inference: Any, *, count_only: bool, adjusted: list[tuple[str, str]],
) -> tuple[int, Optional[int]]:
    """(prompt tokens, window) of a request the engine can serve. The only place a prompt is counted.

    A template may refuse a level of effort it does not know, and the client sends one with every request. The prompt
    is then rendered without it, and `adjusted` says so.
    """
    if request.stop and renders_tools(request):
        # A stop string inside a call's arguments would end the call there, and half of it would be sent as text.
        raise FieldNotHonouredError("Stop strings (`stop_sequences`) are not honoured together with tools: one could end "
                                    "a call part-way.", details={"param": "stop", "fields": ["stop"]})
    settings = request.chat_template_kwargs or {}
    try:
        return await _count_as_sent(request, inference, count_only)
    except AgentNoModelError:
        raise
    except Exception:  # noqa: BLE001 - whatever a template raises; the second try reports what is really wrong
        if EFFORT not in settings:
            raise
    request.chat_template_kwargs = {k: v for k, v in settings.items() if k != EFFORT} or None
    counted = await _count_as_sent(request, inference, count_only)
    adjusted.append((EFFORT, "the model's chat template does not accept this level"))
    return counted


async def _count_as_sent(request: AgentChatRequest, inference: Any, count_only: bool) -> tuple[int, Optional[int]]:
    if inference._engine_is_llamacpp():
        # The client's numbers are not fitted yet, and chat's check compares them.
        try:
            inference._refuse_unsupported_llamacpp_request(
                request.model_copy(update={"max_reasoning_tokens": None}), streaming=True)
            return await asyncio.to_thread(_count_gguf, request, inference, count_only)
        except FieldNotHonouredError as exc:
            # "'x' is not honoured on <chat's path> with the ... engine: <why>". Only the last part is true here.
            raise FieldNotHonouredError(
                "The loaded model cannot be given this request: " + exc.message.partition(": ")[2],
                details=exc.details) from exc
    # On the event loop, as chat does it: a tokenizer must not be used from two threads at once.
    return _count_transformers(request, inference)


def _refuse_if_not_ready(inference: Any) -> None:
    inference.refuse_if_unloading()
    inference.refuse_if_weights_torn()
    if not inference._model_state.is_loaded:
        raise AgentNoModelError("No model is loaded. Load one in miServer, then try again.")


async def count_prompt(request: AgentChatRequest, inference: Any) -> tuple[int, list[tuple[str, str]]]:
    """(the prompt's tokens, what was not used), as `prepare` finds them. A prompt that is too long gets its number too, and no slot,
    queue place or grammar is taken: a client asks this while it, or another, is being answered."""
    _refuse_if_not_ready(inference)
    request, adjusted = request.model_copy(), []
    return (await _count(request, inference, count_only=True, adjusted=adjusted))[0], adjusted


async def prepare(request: AgentChatRequest, limit: Optional[int], inference: Any) -> PreparedAgentRequest:
    """Every refusal that can be known now, and the output limit that fits.

    Args:
        limit: the output limit the client asked for, or None.

    Raises:
        AgentPromptTooLongError: see `fit`.
        MiServerError: the model is being unloaded or its weights are torn, the queue is full, or the engine
            cannot honour the request (chat's own refusals).
    """
    from miserver.services.llamacpp_tools import reasoning_allowance

    _refuse_if_not_ready(inference)
    request = request.model_copy()
    context = agent_context(request)
    assert context is not None, "prepare takes a request built with AgentChatRequest.build"
    request._agent = context = dataclasses.replace(context)  # the caller's request stays as it was

    adjusted: list[tuple[str, str]] = []
    gguf, model = inference._engine_is_llamacpp(), inference._model
    budget = request.max_reasoning_tokens
    if budget is not None and not (gguf and renders_tools(request)):
        request.max_reasoning_tokens = budget = None
        adjusted.append(("max_reasoning_tokens", "reasoning is bounded only before a tool call on a GGUF model"))
    prompt_tokens, window = await _count(request, inference, count_only=False, adjusted=adjusted)
    if window is None:
        logger.info("agent_window_unknown", model=request.model, detail="the model states no context length")
    fitted = fit(prompt_tokens, window, limit)
    if limit is not None and fitted < limit:
        adjusted.append(("max_tokens", f"reduced from {limit} to {fitted}, the room left in the context window"))
    if budget is not None and budget >= fitted:
        request.max_reasoning_tokens = budget = fitted // 2
        adjusted.append(("max_reasoning_tokens", f"reduced to {budget}, half of the output limit"))
    request.max_tokens = fitted
    context.prompt_tokens = prompt_tokens
    # Weak, not `id()`: an id is used again once the model is unloaded, and a strong reference would keep it in memory.
    context.prepared_model = weakref.ref(model)
    run = context.prepared_run
    if run is not None and run.reasoning_allowance is not None:
        context.prepared_run = dataclasses.replace(run, reasoning_allowance=reasoning_allowance(fitted, budget))

    queue = inference.request_queue
    if queue.pending_count >= queue.max_pending:
        from miserver.services.request_queue import QueueFullError

        raise QueueFullError(
            f"Request queue is full ({queue.pending_count}/{queue.max_pending} pending). Please retry shortly.")
    return PreparedAgentRequest(request, prompt_tokens, window, fitted, adjusted)
