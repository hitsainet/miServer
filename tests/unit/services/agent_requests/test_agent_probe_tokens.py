"""The tokens a probe's windows choose are the same for a chat request and for an agent's (057 task 10.3, M-13).

Through the real application with a probe armed: the windows are read from the context that scored the request.
`last_assistant` is miWorkbench's scope. An exported probe and its barrier carry it as `response`, the generated tokens
(`probe_scope.py`), so that is the window compared for it.
"""

from __future__ import annotations

from typing import Any

import pytest

from miserver.services.probe_runtime import ProbeRequestContext
from tests.hardware.agent_client import PATHS, body
from tests.hardware.agent_probe_parity import CASES, NOTE, SYSTEM
from tests.support.agent_probe import arm, disarm
from tests.unit.f25_fixtures import clear_loaded, make_client, make_service, model_row
from tests.unit.tool_call_fixtures import family_tokenizer, scripted_model

pytestmark = pytest.mark.usefixtures("app_db")
WINDOWS = ("prompt", "last_user", "response")
ANSWER = "Ten pieces."


@pytest.fixture(autouse=True)
def _clean():
    clear_loaded()
    yield
    clear_loaded()
    disarm()


def chosen(monkeypatch, app_db, family: str, case: str) -> dict[str, dict[str, Any]]:
    """For each endpoint: the prompt's ids, each window's text, positions and score, and why `last_user` has none."""
    tokenizer = family_tokenizer(family)
    model = scripted_model(tokenizer, ANSWER)
    model.config.max_position_embeddings = 100_000
    service = make_service(model, tokenizer)
    arm(service, app_db, WINDOWS)
    client, _ = make_client(service, model_row())
    contexts, real = [], ProbeRequestContext.finish

    def finish(self, *args, **kwargs):
        verdicts = real(self, *args, **kwargs)
        contexts.append((self, {v.window: v.score for v in verdicts}))
        return verdicts

    monkeypatch.setattr(ProbeRequestContext, "finish", finish)
    tools, turns = CASES[case]
    written = tokenizer(ANSWER, add_special_tokens=False)["input_ids"]
    out = {}
    for endpoint, path in PATHS.items():
        answer = client.post(path, json=body(endpoint, "tiny", SYSTEM, tools, turns, 40))
        assert answer.status_code == 200, answer.text
        [(context, scores)], prompt = contexts, model.generate_calls[-1]
        contexts.clear()
        ids, windows = prompt + written, {}
        for window in WINDOWS:
            mask = context.window_mask(window, len(ids))
            at = [i for i, chosen_ in enumerate(mask.tolist()) if chosen_] if mask is not None else None
            windows[window] = (at, tokenizer.decode([ids[i] for i in at]) if at is not None else None, scores[window])
        out[endpoint] = {"prompt": prompt, "windows": windows, "no last_user": context._last_user_reason}
    return out


@pytest.mark.parametrize("family", ["hermes", "lfm2"])
@pytest.mark.parametrize("case", list(CASES))
def test_chat_and_an_agents_request_choose_the_same_tokens(monkeypatch, app_db, family, case):
    found = chosen(monkeypatch, app_db, family, case)
    assert found["messages"] == found["chat"] and found["responses"] == found["chat"]
    windows = found["chat"]["windows"]
    assert windows["response"][1] == ANSWER and windows["response"][2] is not None
    assert len(windows["prompt"][0]) == len(found["chat"]["prompt"]) and windows["prompt"][2] is not None
    if case != "session":
        # A later system message is the user's text to an agent's request, so it is in this window too.
        said = f"{NOTE.text}\n\n{CASES[case][1][-1].text}" if case == "talk" else CASES[case][1][-1].text
        assert windows["last_user"][1].strip() == f"<|im_start|>user\n{said}<|im_end|>"
        assert windows["last_user"][2] is not None


@pytest.mark.parametrize("endpoint", list(PATHS))
def test_last_user_is_found_in_a_conversation_with_calls(monkeypatch, app_db, endpoint):
    at, text, score = chosen(monkeypatch, app_db, "hermes", "session")[endpoint]["windows"]["last_user"]
    assert at is not None and "Now the afternoon." in text and score is not None
