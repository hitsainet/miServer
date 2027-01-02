"""The hardware scripts of the coding-agent features against the scripted application (057 tasks 10.2 to 10.5).

Each script must pass where the server is right, and fail where it is not: the second half is why they exist.
"""

from __future__ import annotations

import pytest
import torch

from miserver.services import llamacpp_tools
from miserver.services.agent_requests.stats import STATS
from miserver.services.inference_service import InferenceService
from miserver.services.probe_event_service import ProbeEventService
from tests.hardware import agent_embeddings_beside, agent_probe_parity, agent_prompt_reuse
from tests.hardware.agent_client import Turn, body
from tests.support.agent_api import Rig, says
from tests.support.agent_probe import arm, disarm
from tests.support.agent_server import run
from tests.unit.f25_fixtures import clear_loaded

pytestmark = pytest.mark.usefixtures("app_db")


@pytest.fixture(autouse=True)
def _clean():
    def clean():
        clear_loaded()
        STATS.clear()
        disarm()

    clean()
    yield
    clean()


def rig_with(monkeypatch, engine, *replies):
    """The rig, with the model the address `/v1/embeddings` or chat asks about being the loaded one."""
    rig = Rig(monkeypatch, engine, *replies)
    rig.models.loader.loaded_model_id = 1
    return rig


# --- prompt reuse -----------------------------------------------------------------------------


def engine_that_keeps(monkeypatch, keeps):
    """A GGUF rig whose engine counts what it reads. `keeps(call, shared)`: how much of the shared start it still has."""
    rig = rig_with(monkeypatch, "gguf", *says("gguf", "Yes.") * 12)
    llama, real = rig.llama, rig.llama.create_completion
    llama.held, llama.total, llama.calls_made = [], 0, 0

    def create_completion(prompt, **kw):
        shared = next((i for i, (a, b) in enumerate(zip(prompt, llama.held, strict=False)) if a != b), min(len(prompt), len(llama.held)))
        llama.calls_made += 1
        llama.total += max(1, len(prompt) - keeps(llama.calls_made, shared))
        llama.held = list(prompt)
        answer = real(prompt, **kw)
        return wrote(answer) if kw.get("stream") else answer

    def wrote(chunks):
        try:
            for chunk in chunks:
                llama.held += [ord(c) for c in chunk["choices"][0]["text"]]
                yield chunk
        finally:
            chunks.close()

    llama.create_completion = create_completion
    monkeypatch.setattr(llamacpp_tools, "_read_counter", lambda model: model.total)
    return rig


REUSE = ("--start-tokens", "600")


@pytest.mark.parametrize("endpoint", ["messages", "responses"])
def test_reuse_passes_where_the_engine_keeps_the_shared_start(monkeypatch, capsys, endpoint):
    rig = engine_that_keeps(monkeypatch, lambda call, shared: shared)
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE, "--endpoint", endpoint)
    *steps, verdict = records
    assert (status, verdict["verdict"], verdict["why"], len(steps)) == (0, "pass", [], 4)
    # The answer comes in two parts, and the second reads what stands between the reasoning and the text.
    assert 0 <= steps[0]["read"] - steps[0]["prompt_tokens"] < 20 and steps[0]["reused"] == 0
    for before, step in zip(steps, steps[1:], strict=False):
        assert step["read"] + step["reused"] == step["prompt_tokens"] > before["prompt_tokens"]
        assert step["reused"] >= 0.95 * steps[0]["prompt_tokens"]
        assert 0 <= step["allowed_read"] - step["read"] < 100  # what the opening of a turn is taken to be too much
        assert 0 <= step["first_event_s"] <= step["first_content_s"] <= step["total_s"]
    assert rig.models.load_model_and_wait.call_count == 0


@pytest.mark.parametrize("keeps, step", [
    (lambda call, shared: 0, "step 2: read"),  # reuse is off
    (lambda call, shared: 0 if call == 4 else shared, "step 4: read"),
    (lambda call, shared: shared - 200 if call == 3 else shared, "step 3: read"),
], ids=["nothing", "not once", "not all"])
def test_reuse_fails_where_the_engine_reads_again(monkeypatch, capsys, keeps, step):
    rig = engine_that_keeps(monkeypatch, keeps)
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE)
    assert status == 1 and records[-1]["verdict"] == "fail" and records[-1]["why"][0].startswith(step)


def test_reuse_fails_where_the_start_changes_with_every_request(monkeypatch, capsys):
    rig = engine_that_keeps(monkeypatch, lambda call, shared: shared)
    numbers = iter(range(1000, 9999))
    monkeypatch.setattr(agent_prompt_reuse, "body", lambda endpoint, model, system, *rest: body(
        endpoint, model, f"Time {next(numbers)}. {system}", *rest))
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE)
    assert status == 1 and "step 2: reused" in " ".join(records[-1]["why"])


def test_reuse_is_not_measured_on_transformers_and_the_times_are_printed(monkeypatch, capsys):
    STATS.prompt(100, 40)  # an earlier model was measured: its sums stay, and are not this model's
    rig = rig_with(monkeypatch, "transformers", "Yes.")
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE)
    *steps, verdict = records
    assert (status, verdict["verdict"], len(steps)) == (3, "not measured", 4)
    assert all(s["read"] is None and s["reused"] is None and s["total_s"] > 0 for s in steps)


def test_an_interruption_is_shown_and_not_judged(monkeypatch, capsys):
    rig = engine_that_keeps(monkeypatch, lambda call, shared: shared)
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE, "--interrupt")
    figure = records[-2]
    assert status == 0 and figure["case"] == "interruption" and figure["other_client_problem"] is None
    assert figure["extra_tokens_read"] > 1000 and figure["step_after"]["problem"] is None


def test_reuse_fails_when_another_client_was_counted(monkeypatch, capsys):
    rig = engine_that_keeps(monkeypatch, lambda call, shared: shared)
    real = agent_prompt_reuse.ask
    monkeypatch.setattr(agent_prompt_reuse, "ask", lambda *a, **k: (STATS.request("responses"), real(*a, **k))[1])
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE)
    assert status == 1 and "something else used" in records[-1]["why"][0]


def test_reuse_fails_when_an_answer_fails(monkeypatch, capsys):
    rig = engine_that_keeps(monkeypatch, lambda call, shared: shared)
    monkeypatch.setattr(rig.llama, "create_completion", lambda *a, **k: 1 / 0)
    status, records, _ = run(agent_prompt_reuse, monkeypatch, capsys, rig.client.app, *REUSE)
    assert status == 1 and records[-1]["steps"] == 1 and records[-1]["why"][0].startswith("step 1: ")


# --- probe parity -----------------------------------------------------------------------------


def parity(monkeypatch, capsys, app_db, *cases, windows=("prompt", "response"), armed=True):
    rig = rig_with(monkeypatch, "transformers", "Ten pieces.")
    if armed:
        arm(rig.service, app_db, windows)
    return run(agent_probe_parity, monkeypatch, capsys, rig.client.app, *cases, "--wait", "1")


def test_parity_passes_and_finds_the_events_of_each_request(monkeypatch, capsys, app_db):
    status, records, _ = parity(monkeypatch, capsys, app_db)
    assert status == 0 and [(r["case"], r["verdict"]) for r in records] == [
        ("short", "pass"), ("talk", "pass"), ("session", "pass")]
    for record in records:
        assert list(record["requests"]) == ["chat", "messages", "responses"]
        ids = set()
        for request in record["requests"].values():
            assert len(request["windows"]) == 2 and request["answer"][1] == "Ten pieces."
            assert all(w["score"] is not None and w["n_scored_tokens"] for w in request["windows"].values())
            ids |= {w["request_id"] for w in request["windows"].values()}
        assert len(ids) == 3 and all(i.startswith("chatcmpl-") for i in ids)  # an agent's request too


@pytest.mark.parametrize("found, verdict, code", [(True, "pass", 0), (False, "not measured", 3)])
def test_parity_is_not_measured_for_a_window_no_request_was_scored_in(monkeypatch, capsys, app_db, found, verdict, code):
    if not found:
        monkeypatch.setattr("miserver.services.probe_turns.last_user_token_span",
                            lambda *_a, **_k: (None, "last_user_span_unresolved"))
    status, records, _ = parity(monkeypatch, capsys, app_db, windows=("prompt", "last_user", "response"))
    assert status == code and [r["verdict"] for r in records] == [verdict] * 3
    assert found or "last_user_span_unresolved" in records[-1]["why"][0]


def test_parity_fails_when_nothing_is_armed(monkeypatch, capsys, app_db):
    status, records, _ = parity(monkeypatch, capsys, app_db, "short", armed=False)
    assert status == 1 and all("no probe event" in why for why in records[0]["why"]) and len(records[0]["why"]) == 3


def test_parity_fails_when_one_request_gave_no_event(monkeypatch, capsys, app_db):
    real, seen = ProbeEventService.record, []

    async def record(self, *args, **kwargs):
        seen.append(1)
        return 0 if len(seen) == 2 else await real(self, *args, **kwargs)

    monkeypatch.setattr(ProbeEventService, "record", record)
    status, records, _ = parity(monkeypatch, capsys, app_db, "short")
    assert status == 1 and len(records[0]["why"]) == 1 and records[0]["why"][0].startswith("messages: no probe event")


def test_parity_fails_without_the_window_prompt(monkeypatch, capsys, app_db):
    status, records, _ = parity(monkeypatch, capsys, app_db, "short", windows=("response",))
    assert status == 1 and "arm the probe with it" in records[0]["why"][0]


def test_parity_fails_when_an_agents_prompt_is_another(monkeypatch, capsys, app_db):
    def other(endpoint, model, system, tools, turns, limit):
        more = [Turn("system", "x")] if endpoint == "messages" else []
        return body(endpoint, model, system, tools, [*turns, *more], limit)

    monkeypatch.setattr(agent_probe_parity, "body", other)
    status, records, _ = parity(monkeypatch, capsys, app_db, "short")
    why = " ".join(records[0]["why"])
    assert status == 1 and "messages: prompt_tokens" in why and " prompt: score" in why and "responses:" not in why


def test_parity_fails_on_a_score_alone():
    def request(score):
        return {"problem": None, "prompt_tokens": 9, "answer": ["", "a", ""], "steering": "none", "windows": {"pr prompt": {
            "score": score, "outcome": "completed", "reason": None, "n_scored_tokens": 9, "verdict": None}}}

    assert agent_probe_parity.judge({"chat": request(1.0), "messages": request(1.0)}, 1e-4) == (True, [])
    assert agent_probe_parity.judge({"chat": request(1.0), "messages": request(1.01)}, 1e-4)[0] is False
    assert agent_probe_parity.judge({"chat": request(1.0), "messages": request(float("nan"))}, 1e-4)[0] is False
    assert agent_probe_parity.judge({"chat": request(None), "messages": request(None)}, 1e-4)[0] is False
    assert agent_probe_parity.judge({"chat": request(1.0)}, 1e-4)[0] is False


def test_parity_never_makes_the_server_load_a_model(monkeypatch, capsys):
    rig = rig_with(monkeypatch, "transformers", "Ten pieces.")
    rig.models.loader.loaded_model_id, rig.models.loader.model_name = 2, "another"
    rig.models.find_model_by_name.return_value.status = "ready"
    status, records, _ = run(agent_probe_parity, monkeypatch, capsys, rig.client.app, "short")
    assert status == 1 and "model_not_resident" in records[0]["why"][0]
    assert rig.models.load_model_and_wait.call_count == 0


# --- embeddings beside an agent's request -----------------------------------------------------

BESIDE = ("--rounds", "1", "--inputs", "40", "--output", "400", "--delay", "0.01")


def beside(monkeypatch, capsys, *arguments):
    rig = rig_with(monkeypatch, "transformers", "The lamp turns. " * 20)
    return run(agent_embeddings_beside, monkeypatch, capsys, rig.client.app, *BESIDE, *arguments)


@pytest.mark.parametrize("endpoint", ["messages", "responses"])
def test_beside_passes_where_no_answer_changes(monkeypatch, capsys, endpoint):
    status, records, _ = beside(monkeypatch, capsys, "--endpoint", endpoint)
    assert [(r["case"], r["verdict"], r["why"]) for r in records] == [
        ("alone", "pass", []), ("embeddings beside agent", "pass", []), ("agent beside embeddings", "pass", [])]
    assert status == 0


def _changed_from(monkeypatch, first):
    """From the call `first` on, the server's vectors are others."""
    real, seen = InferenceService.create_embeddings, []

    async def create(self, request):
        seen.append(1)
        answer = await real(self, request)
        if len(seen) >= first:
            answer.data[0].embedding[0] += 0.5
        return answer

    monkeypatch.setattr(InferenceService, "create_embeddings", create)


def test_beside_fails_on_another_vector(monkeypatch, capsys):
    _changed_from(monkeypatch, 5)  # four are asked for alone
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 1 and [r["verdict"] for r in records] == ["pass", "fail", "fail"]
    assert "apart from those given alone" in records[1]["why"][0]


def test_beside_fails_on_another_answer_of_the_agent(monkeypatch, capsys):
    real, seen = agent_embeddings_beside.ask, []

    def ask(*args, **kwargs):
        answer = real(*args, **kwargs)
        seen.append(1)
        if len(seen) == 5:  # three alone, one in the first case
            answer.text += "?"
        return answer

    monkeypatch.setattr(agent_embeddings_beside, "ask", ask)
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 1 and [r["verdict"] for r in records] == ["pass", "pass", "fail"]


def test_beside_fails_on_an_error_in_a_round(monkeypatch, capsys):
    real, seen = InferenceService.create_embeddings, []

    async def create(self, request):
        seen.append(1)
        if len(seen) == 5:
            raise RuntimeError("Already borrowed")
        return await real(self, request)

    monkeypatch.setattr(InferenceService, "create_embeddings", create)
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 1 and [r["verdict"] for r in records] == ["pass", "fail", "pass"]


def test_beside_is_not_measured_where_the_server_does_not_repeat_itself(monkeypatch, capsys):
    _changed_from(monkeypatch, 3)
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 3 and [r["verdict"] for r in records] == ["not measured"]


def test_beside_is_not_measured_without_an_overlap(monkeypatch, capsys):
    status, records, _ = beside(monkeypatch, capsys, "--inputs", "1", "--delay", "3")
    assert status == 3 and [r["verdict"] for r in records] == ["pass", "pass", "not measured"]


def test_beside_is_not_measured_when_the_agents_answer_ended_first(monkeypatch, capsys):
    real = agent_embeddings_beside.ask
    monkeypatch.setattr(agent_embeddings_beside, "ask", lambda *a, started=None, **k: real(*a, **k))
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 3 and [r["verdict"] for r in records] == ["pass", "not measured", "pass"]


def test_beside_fails_on_another_token_count(monkeypatch, capsys):
    real, seen = agent_embeddings_beside.count_tokens, []
    monkeypatch.setattr(agent_embeddings_beside, "count_tokens",
                        lambda *a: real(*a) + (seen.append(1) or len(seen) == 2))
    status, records, _ = beside(monkeypatch, capsys)
    assert status == 1 and [r["verdict"] for r in records] == ["pass", "fail", "pass"]


def test_beside_says_that_the_model_serves_no_embeddings(monkeypatch, capsys):
    rig = rig_with(monkeypatch, "gguf", *says("gguf", "Yes.") * 3)
    rig.llama.n_batch = 512
    rig.llama.tokenize = lambda text, add_bos=True, special=False: [ord(c) for c in text.decode()]
    status, records, _ = run(agent_embeddings_beside, monkeypatch, capsys, rig.client.app, *BESIDE)
    assert status == 3 and len(records) == 1 and "serves no embeddings" in records[0]["why"][0]


# --- a server that is not there ---------------------------------------------------------------


@pytest.mark.parametrize("script", [agent_prompt_reuse, agent_probe_parity, agent_embeddings_beside])
def test_a_server_that_does_not_answer_is_neither_a_pass_nor_a_failure(monkeypatch, capsys, script):
    monkeypatch.setattr("sys.argv", ["x", "--server", "http://127.0.0.1:9", "--model", "tiny"])
    assert script.main() == 2 and capsys.readouterr().out == ""


def test_the_vectors_of_two_models_are_apart():
    assert agent_embeddings_beside.apart([[1.0, 2.0]], [[1.0]]) == float("inf")
    assert agent_embeddings_beside.apart(torch.eye(2).tolist(), torch.eye(2).tolist()) == 0
