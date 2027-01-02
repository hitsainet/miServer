"""Chat-template rendering and the completion-as-chat adapters (moved from inference_service.py, A29; inference_service re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
from typing import (
    Any,
    Optional,
)

from miserver.api.schemas.openai import (
    ChatMessage,
)
from miserver.core.errors import (
    FieldNotHonouredError,
)
from miserver.services.inference.request_state import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _request_has_tools,
)
from miserver.services.reasoning_split import (
    OPEN as THINK_OPEN,
)
from miserver.services.reasoning_split import (
    split_reasoning,
)
from miserver.services.tool_calls import (
    ToolPlan,
    carries_tool_history,
    parse_tool_calls,
    plan_tools,
    template_messages,
)


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


def _render_chat_template(
    template: str, messages: list[dict], *, bos: str, eos: str
) -> str:
    """Render a GGUF chat template with the generation prompt OPEN.

    `add_generation_prompt=True` is the whole point: it emits the header that
    starts the assistant's turn and stops, so the caller can append a partial
    answer and have the model resume it.

    The globals mirror what real templates reach for — `raise_exception` is used
    by most HuggingFace-derived templates to reject unsupported role orders, and
    a missing one turns a clear template error into an obscure UndefinedError.
    """
    import jinja2

    # LENIENT undefined, deliberately. Real templates reference variables that
    # only a tool-calling request supplies — the gemma-4-31b template fails
    # outright on `tools` under StrictUndefined. A chat template is arbitrary
    # third-party code shipped inside a model file; the standard variables are
    # passed explicitly below, and anything else it reaches for renders empty
    # rather than costing the caller their continuation.
    env = jinja2.Environment(
        loader=jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True
    )

    def _raise_exception(message: str):
        raise ValueError(message)

    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: __import__("datetime").datetime.now().strftime(fmt)

    return env.from_string(template).render(
        messages=messages,
        add_generation_prompt=True,
        bos_token=bos,
        eos_token=eos,
        # The tool-calling variables templates branch on. Absent, gemma-4-31b
        # raises before emitting anything.
        tools=None,
        tool_choice=None,
        documents=None,
    )


def _completion_as_chat(raw: dict) -> dict:
    """Reshape a raw completion into the chat-completion envelope.

    The continuation path calls `create_completion`, which returns
    `choices[].text`; every consumer downstream reads `choices[].message.content`.
    Translating here keeps that difference inside the one function that causes
    it, rather than teaching each caller about two shapes.
    """
    choices = []
    for choice in raw.get("choices") or []:
        choices.append(
            {
                "index": choice.get("index", 0),
                "message": {
                    "role": "assistant",
                    "content": choice.get("text") or "",
                },
                "finish_reason": choice.get("finish_reason"),
            }
        )
    out = dict(raw)
    out["choices"] = choices
    return out


def _completion_chunks_as_chat(stream):
    """The streaming counterpart: `text` deltas become `delta.content` deltas."""
    for chunk in stream:
        choices = []
        for choice in chunk.get("choices") or []:
            choices.append(
                {
                    "index": choice.get("index", 0),
                    "delta": {"content": choice.get("text") or ""},
                    "finish_reason": choice.get("finish_reason"),
                }
            )
        out = dict(chunk)
        out["choices"] = choices
        yield out


class ChatFormatMixin:
    """InferenceService: chat-prompt formatting (moved from inference_service.py, A29)."""

    @staticmethod
    def _prompt_opened_think(prompt: Optional[str]) -> bool:
        """Did the chat template leave a `<think>` block open?

        Knowable exactly -- it is the string the template produced. This is the
        positive evidence `split_reasoning` needs before it will treat a
        completion as reasoning, which is what stops a non-reasoning model's
        answer being moved into `reasoning_content`.
        """
        return bool(prompt) and prompt.rstrip().endswith(THINK_OPEN)

    def _assistant_message(
        self, text: Optional[str], prompt: Optional[str] = None
    ) -> ChatMessage:
        """Build the assistant message, splitting any reasoning trace out."""
        reasoning, content = split_reasoning(
            text, self._prompt_opened_think(prompt)
        )
        return ChatMessage(
            role="assistant", content=content, reasoning_content=reasoning
        )

    def _chat_prompt(
        self, request: Any, messages: Optional[list[ChatMessage]] = None
    ) -> tuple[str, Optional[ToolPlan]]:
        """The served prompt for a chat request and its tool plan (function calling, 2026-10-28).

        The template render — given the request's `tools` unless `tool_choice` is "none" — then
        a forced call's opening (`tool_choice` "required" or a named function). The text is
        encoded by `prompt_encoding.encode_rendered_chat` like every chat: the render still
        begins with the template's BOS text, so the double-BOS rule decides exactly as before.

        Raises:
            FieldNotHonouredError: tools on a model whose template takes none, or whose call
                format is not recognised (`tool_calls.plan_tools`).
        """
        conversation = request.messages if messages is None else messages
        # Only a request that renders tools reads the tokenizer's template here; every other
        # request takes exactly the render path it took before function calling existed.
        plan = plan_tools(request, self._tokenizer) if _request_has_tools(request) else None
        if plan is None:
            return self._format_chat_messages(conversation, request.chat_template_kwargs), None
        render = self._format_chat_messages(
            conversation, request.chat_template_kwargs, tools=plan.template_tools
        )
        return render + plan.prefill, plan

    def _chat_reply(
        self,
        text: Optional[str],
        prompt: Optional[str],
        constraint: Any = None,
        plan: Optional[ToolPlan] = None,
    ) -> tuple[ChatMessage, bool]:
        """The assistant message for one generated reply, and whether it called a tool.

        A constrained document is returned whole. With a tool plan, the reply (after the
        reasoning split; with a forced call, the plan's prefill + the reply) is parsed; a call
        becomes `tool_calls` with the text outside it as `content`, and anything that does not
        parse is served as content — never an error.
        """
        if constraint is not None:
            return ChatMessage(role="assistant", content=text), False
        if plan is None:
            return self._assistant_message(text, prompt), False
        if plan.prefill:
            full = plan.prefill + (text or "")
            parsed = parse_tool_calls(full, plan)
            if parsed is None:
                return ChatMessage(role="assistant", content=full), False
            return ChatMessage(
                role="assistant", content=parsed.content, tool_calls=parsed.tool_calls
            ), True
        message = self._assistant_message(text, prompt)
        parsed = parse_tool_calls(message.content, plan)
        if parsed is None:
            return message, False
        return ChatMessage(
            role="assistant", content=parsed.content,
            reasoning_content=message.reasoning_content, tool_calls=parsed.tool_calls,
        ), True

    def _format_chat_messages(
        self,
        messages: list[ChatMessage],
        template_kwargs: Optional[dict] = None,
        tools: Optional[list[dict]] = None,
    ) -> str:
        """
        Format chat messages into prompt string.

        Uses model's chat template if available, otherwise falls back
        to Gemma-style format with turn markers.

        Args:
            messages: List of chat messages

        Returns:
            Formatted prompt string
        """
        # Log the SHAPE of incoming messages for debugging template issues — never their text.
        # These lines carried the first 200 characters of every message (and the rendered prompt
        # below its first 500) at DEBUG, and DEBUG can be switched on while the server runs
        # (Feature 35), which would have put users' chat text into the pod log.
        for i, m in enumerate(messages):
            _svc.logger.debug(
                "chat_message",
                index=i,
                role=m.role,
                content_chars=len(m.content) if m.content else 0,
            )

        template_kwargs = dict(template_kwargs or {})
        # Function calling: tool-call history must reach the template or be refused — the
        # generic fallback below drops it, which is the silent drop Feature 25 exists to end.
        tool_history = carries_tool_history(messages)
        tool_kwargs = {"tools": tools} if tools else {}

        # Prefer model's built-in chat template
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                # Check if chat_template is actually set
                if self._tokenizer.chat_template:
                    formatted = self._tokenizer.apply_chat_template(
                        template_messages(messages),
                        tokenize=False,
                        add_generation_prompt=True,
                        **tool_kwargs,
                        **template_kwargs,
                    )
                    _svc.logger.debug(
                        "formatted_prompt",
                        length=len(formatted),
                        template_kwargs=sorted(template_kwargs) or None,
                    )
                    return formatted
            except Exception as e:
                # FAIL LOUDLY when the caller asked for something specific.
                #
                # The fallback below is a generic Gemma-style format. Reaching
                # it after an explicit chat_template_kwargs request is doubly
                # wrong: the model is formatted for the wrong family AND the
                # request is discarded, and the caller still gets a 200. For
                # enable_thinking=False that means reasoning stays on and the
                # deliberation lands in their parsed output looking like an
                # answer. A 500 they can see beats a wrong answer they cannot.
                if template_kwargs:
                    raise ValueError(
                        "chat template rejected "
                        f"{sorted(template_kwargs)}: {e}"
                    ) from e
                if tools or tool_history:
                    raise FieldNotHonouredError(
                        "this model's chat template refused the request's tools or tool-call "
                        f"history: {e}",
                        details={"param": "tools" if tools else "messages"},
                    ) from e
                _svc.logger.warning(
                    "chat_template_failed_using_fallback", error=str(e)
                )

        if tools or tool_history:
            raise FieldNotHonouredError(
                "this model has no chat template, so tools and tool-call history cannot be "
                "rendered (the generic fallback format would drop them)",
                details={"param": "tools" if tools else "messages"},
            )

        if template_kwargs:
            raise ValueError(
                "chat_template_kwargs was requested "
                f"({sorted(template_kwargs)}) but this model has no chat "
                "template, so the generic fallback format would silently "
                "ignore it"
            )

        # Fallback: Gemma-style format with turn markers
        # This format works well with Gemma 2 and similar models
        parts = []
        pending_system = None
        for msg in messages:
            if msg.role == "system":
                # Buffer system message to prepend to next user turn
                pending_system = msg.content
            elif msg.role == "user":
                if pending_system:
                    parts.append(
                        f"<start_of_turn>user\n{pending_system}\n\n{msg.content}<end_of_turn>"
                    )
                    pending_system = None
                else:
                    parts.append(f"<start_of_turn>user\n{msg.content}<end_of_turn>")
            elif msg.role == "assistant":
                parts.append(f"<start_of_turn>model\n{msg.content}<end_of_turn>")

        # If there's a dangling system message with no user turn after it
        if pending_system:
            parts.append(f"<start_of_turn>user\n{pending_system}<end_of_turn>")

        # Add generation prompt
        parts.append("<start_of_turn>model")
        return "\n".join(parts)


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ChatFormatMixin",
]
