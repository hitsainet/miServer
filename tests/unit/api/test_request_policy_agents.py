"""057 task 6.3 (FR-057.28): the coding-agent columns of the request policy, and the outcome `Reported`.

The paths themselves join `ENDPOINT_PATHS` with their routes (058, 059); until then the table is tested here.
MUTATION CONTROL: M-12 (a `Reported` name added to `handled` leaves the ignored-fields header without a word).
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from miserver.api import request_policy as rp
from miserver.api.request_policy import Endpoint, Engine, Honoured, Refused, Reported, evaluate
from miserver.api.schemas.openai import ChatCompletionRequest
from miserver.core.errors import FieldNotHonouredError, UnusedFieldsRefusedError

AGENTS = (Endpoint.MESSAGES, Endpoint.RESPONSES)


class AgentBody(BaseModel):
    """A stand-in for the request models 058 and 059 bring."""

    model_config = ConfigDict(extra="allow")
    model: str = "m"
    tools: list | None = None
    store: bool | None = None


def chat(**over) -> ChatCompletionRequest:
    return ChatCompletionRequest(**{"model": "m", "messages": [{"role": "user", "content": "hi"}], **over})


@pytest.fixture
def reported_row(monkeypatch):
    """`store` refused on the agent endpoints and reported on the older ones, as 058 and 059 add rows."""
    row = {(e, g): rp.refused("no") if e in AGENTS else Reported() for e in Endpoint for g in Engine}
    monkeypatch.setitem(rp.OUTPUT_CHANGING, "store", row)


class TestReported:
    @pytest.mark.parametrize("value", [True, False, None])
    def test_the_field_is_reported_exactly_as_without_a_row(self, monkeypatch, reported_row, value):
        with_row = evaluate(chat(store=value, foo=1), Endpoint.CHAT, Engine.LLAMACPP, strict=False).unused
        monkeypatch.delitem(rp.OUTPUT_CHANGING, "store")
        without = evaluate(chat(store=value, foo=1), Endpoint.CHAT, Engine.LLAMACPP, strict=False).unused
        assert with_row == without == ["store", "foo"]

    def test_it_reaches_the_header(self, reported_row):
        result = evaluate(chat(store=True), Endpoint.CHAT, Engine.TRANSFORMERS, strict=False)
        assert rp.ignored_fields_header(result) == '"store"'

    def test_strict_mode_refuses_it_like_any_unused_field(self, reported_row):
        with pytest.raises(UnusedFieldsRefusedError, match="store"):
            evaluate(chat(store=True), Endpoint.CHAT, Engine.TRANSFORMERS, strict=True)

    def test_a_declared_field_is_reported_too(self, reported_row):
        """A schema field never reaches `model_extra`, so it would be dropped without a word."""
        for value, unused in ((True, ["store"]), (None, [])):
            assert evaluate(AgentBody(store=value), Endpoint.CHAT, Engine.LLAMACPP, strict=False).unused == unused

    def test_the_same_row_still_refuses_elsewhere(self, reported_row):
        with pytest.raises(FieldNotHonouredError, match="/v1/responses"):
            evaluate(AgentBody(store=True), Endpoint.RESPONSES, Engine.LLAMACPP, strict=False)


class TestTheAgentColumns:
    @pytest.mark.parametrize("column", ["msg_tf", "resp_lc", "emb_tf"])
    def test_a_forgotten_column_is_an_error(self, column):
        columns = {**dict.fromkeys(rp._OLDER, rp.HONOURED), **rp._agents(rp.HONOURED)}
        assert set(rp._cells(**columns)) == {(e, g) for e in Endpoint for g in Engine}
        del columns[column]
        with pytest.raises(TypeError, match=column):
            rp._cells(**columns)

    def test_what_is_honoured(self):
        honoured = {(name, e.value) for name, cells in rp.OUTPUT_CHANGING.items() for e in AGENTS for g in Engine
                    if isinstance(cells[(e, g)], Honoured)}
        assert honoured == {("tools", "messages"), ("tools", "responses"), ("tool_choice", "messages"),
                            ("tool_choice", "responses"), ("parallel_tool_calls", "responses"),
                            ("stop_sequences", "messages"), ("thinking", "messages"), ("output_config", "messages"),
                            ("instructions", "responses"), ("max_output_tokens", "responses"),
                            ("reasoning", "responses"), ("text", "responses")}

    @pytest.mark.parametrize("endpoint", AGENTS)
    @pytest.mark.parametrize("field, value", [
        ("seed", 7), ("n", 2), ("logprobs", True), ("steering", {"features": [{"index": 1, "strength": 1.0}]}),
        ("profile", "calm"), ("response_format", {"type": "json_object"}), ("max_completion_tokens", 5)])
    def test_a_refusal_names_the_field_and_the_path(self, endpoint, field, value):
        for engine in Engine:
            with pytest.raises(FieldNotHonouredError) as caught:
                evaluate(AgentBody(**{field: value}), endpoint, engine, strict=False)
            assert f"'{field}'" in caught.value.message and f"/v1/{endpoint.value} " in caught.value.message
            assert caught.value.details["param"] == field

    @pytest.mark.parametrize("endpoint, name", [(Endpoint.MESSAGES, "`max_tokens`"),
                                                (Endpoint.RESPONSES, "`max_output_tokens`")])
    def test_the_wrong_limit_field_names_the_right_one(self, endpoint, name):
        with pytest.raises(FieldNotHonouredError, match=name):
            evaluate(AgentBody(max_completion_tokens=5), endpoint, Engine.LLAMACPP, strict=False)

    @pytest.mark.parametrize("endpoint", AGENTS)
    def test_asking_for_an_unsteered_answer_is_refused_where_live_steering_applies(self, endpoint):
        """D3: the empty set asks for no steering. Live steering applies to an agent on transformers, so taking
        the set as "no change" would answer steered. On llama.cpp nothing is ever steered, so it holds there."""
        body = AgentBody(steering={"features": []})
        with pytest.raises(FieldNotHonouredError, match="what is active on this server"):
            evaluate(body, endpoint, Engine.TRANSFORMERS, strict=False)
        assert evaluate(body, endpoint, Engine.LLAMACPP, strict=True).unused == []

    def test_every_refusal_has_a_reason(self):
        for name, cells in rp.OUTPUT_CHANGING.items():
            for endpoint in AGENTS:
                for engine in Engine:
                    outcome = cells[(endpoint, engine)]
                    assert not isinstance(outcome, Refused) or outcome.reason.strip(), name
