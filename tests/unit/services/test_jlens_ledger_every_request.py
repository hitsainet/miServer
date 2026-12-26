"""The J-Lens write ledger starts empty for EVERY request, on every engine (defect 2026-12-22).

Live: with a GGUF model resident (llama.cpp), every `/v1/chat/completions` answer carried
`X-miLLM-Steering: jlens;id="jp_…";primitive=unknown;…` although no J-Lens profile was active: the
ledger was reset only in `_dispatch_request_steering`, which the llama.cpp paths never call, so the
last transformers request's entries were reported forever. miForge's WSP gateway then refused every
GGUF editor session as `editor_steered`.

The reset now happens at admission (`InferenceService._admit`), the one slot every engine path takes,
and on every model load and unload (`LoadedModelState.set` / `.clear`).

MUTATION CONTROLS (each turns this file red, 2026-12-22):
  L1 `_reset_jlens_ledger()` removed from `_admit`'s outer (slot-taking) branch
  L2 `_reset_jlens_ledger()` removed from `LoadedModelState.clear`
  L3 `_reset_jlens_ledger()` removed from `LoadedModelState.set`
  L4 `_reset_jlens_ledger()` removed from `_admit`'s re-entrant (batch row) branch
"""

from __future__ import annotations

from datetime import datetime

import pytest

from miserver.api.schemas.openai import ChatCompletionRequest
from miserver.ml.loaded_model import LoadedModelState
from miserver.ml.model_loader import ENGINE_LLAMACPP, LoadedModel
from miserver.services import inference_service as _svc
from miserver.services.jlens_write_ledger import LEDGER
from tests.unit.f25_fixtures import clear_loaded
from tests.unit.services.test_gguf_tool_calls import FakeLlama, service

STALE = "jp_7ce0fea96844"


class ChatLlama(FakeLlama):
    """The plain (no tools) chat path calls llama-cpp-python's own `create_chat_completion`."""

    def create_chat_completion(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        return {"choices": [{"message": {"role": "assistant", "content": "hello"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    LEDGER.reset()
    yield
    LEDGER.reset()
    clear_loaded()


def _stale_entry() -> None:
    """What a transformers request with an active profile leaves behind."""
    LEDGER.record(STALE, 7, 12)
    assert LEDGER.snapshot() == {STALE: 12}


def _header() -> str:
    report = _svc._STEERING_REPORT.get()
    assert report is not None, "the llama.cpp path published no steering report"
    return report.header


@pytest.mark.asyncio
async def test_a_gguf_chat_answer_does_not_report_a_previous_requests_jlens_run():
    _stale_entry()
    llama = ChatLlama(None, [])
    req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=8)
    await service(llama)._llamacpp_chat_completion(req)
    assert len(llama.calls) == 1  # the real llama.cpp path ran
    assert LEDGER.snapshot() == {}
    header = _header()
    assert header == "none", header
    assert STALE not in header


@pytest.mark.asyncio
async def test_admission_itself_empties_the_ledger():
    _stale_entry()
    svc = service(FakeLlama(None, []))
    async with svc._admit():
        assert LEDGER.snapshot() == {}


@pytest.mark.asyncio
async def test_a_batch_row_admitted_inside_its_chunks_slot_starts_empty():
    """A batch row re-enters `_admit` in its chunk's slot; each row is its own request (L4)."""
    svc = service(FakeLlama(None, []))
    async with svc._admit():
        _stale_entry()
        async with svc._admit():
            assert LEDGER.snapshot() == {}


def _loaded() -> LoadedModel:
    return LoadedModel(model_id=1, model_name="m", model=None, tokenizer=None,
                       loaded_at=datetime.now(), engine=ENGINE_LLAMACPP)


def test_a_model_load_empties_the_ledger():
    state = LoadedModelState()
    _stale_entry()
    state.set(_loaded())
    assert LEDGER.snapshot() == {}
    state.clear()


def test_a_model_unload_empties_the_ledger():
    state = LoadedModelState()
    state.set(_loaded())
    _stale_entry()
    state.clear()
    assert LEDGER.snapshot() == {}
