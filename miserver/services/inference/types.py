"""Value types and stopping criteria of the inference service (moved from inference_service.py, A29; inference_service re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
from dataclasses import dataclass
from datetime import datetime
from threading import Event
from typing import (
    Any,
    Optional,
)


class _Origin:
    """Reads `miserver.services.inference_service` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.services.inference_service"), name)


_svc = _Origin()


@dataclass(frozen=True)
class ScoreSpec:
    """One prompt to score and its options (Feature 26's packed path; one per batch row)."""

    text: str
    add_special_tokens: bool
    allowed: Optional[list[int]]
    temperature: float
    top_k: int
    #: A chat-template render: encoded under `prompt_encoding.encode_rendered_chat` (never a
    #: duplicate BOS) and `add_special_tokens` is ignored. False: raw text, which honours it.
    rendered_chat: bool = False


@dataclass(frozen=True)
class PackedScore:
    scores: Any
    prompt_tokens: int


class LoadedModelInfo:
    """Information about the currently loaded model.

    `name` is the ROW's name (the carrier row). `served_name` is what `/v1` reports for the
    resident (032 FR-32.6.1: the resident identity's name, overlays applied) and
    `base_served_name` the same without overlays (033 D12: a request naming the base still means
    the resident). Both default to `name`, which is what they are for a plain row load.
    """

    def __init__(
        self,
        name: str,
        model_id: int,
        loaded_at: datetime,
        *,
        served_name: Optional[str] = None,
        base_served_name: Optional[str] = None,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.loaded_at = loaded_at
        self.served_name = served_name if served_name is not None else name
        self.base_served_name = base_served_name if base_served_name is not None else name


def _make_event_stopping_criteria(event: "Event"):
    """Build a transformers StoppingCriteria that halts generate() when `event`
    is set.

    Used by the streaming path so that when the consumer stops early (a stop
    sequence matched, or the client disconnected) the background generate()
    thread ends promptly instead of running to max_new_tokens while holding the
    GPU and the request-queue slot.  Returns None if transformers' stopping
    criteria API is unavailable.
    """
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    class _EventStoppingCriteria(StoppingCriteria):
        def __init__(self, ev: "Event") -> None:
            self._ev = ev

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            return self._ev.is_set()

    return StoppingCriteriaList([_EventStoppingCriteria(event)])


@dataclass(frozen=True)
class SensingRequestContext:
    """Begin-time snapshot carried through a sensed request (R3 #10: the
    positional 3-tuple had six touch points and a test fixture had already
    drifted off its contract). Frozen: the whole point is that a
    mid-request re-arm cannot rewrite it."""

    sae: Any
    profile_id: Optional[str]
    config: Any  # SensingConfig snapshot


def _make_id_capture_criteria():
    """Zero-copy token-id capture for streaming sensing context (Feature 11).

    Stopping criteria run every generation step with the full input_ids
    tensor; storing the reference survives early stops. Returns None when
    transformers' stopping-criteria API is unavailable.
    """
    try:
        from transformers import StoppingCriteria
    except Exception:
        return None

    class _IdCapture(StoppingCriteria):
        def __init__(self) -> None:
            self.latest_ids = None

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            self.latest_ids = input_ids
            return False

    return _IdCapture()


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "LoadedModelInfo",
    "PackedScore",
    "ScoreSpec",
    "SensingRequestContext",
]
