"""Counting tokens while a real llama.cpp model generates (058 task 5.2).

Runs only where llama-cpp-python is importable and `MISERVER_TINY_GGUF` names a GGUF file, as
`tests/unit/services/test_gguf_tool_calls_real.py` says; CI has neither, so there it skips.
The count reads the same model object the generation is using: a wrong number, a crash or a changed answer
would show that the two disturb each other.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

llama_cpp = pytest.importorskip("llama_cpp", reason="llama-cpp-python is not installed (CI installs no GGUF engine)")
from tests.support.env_flags import flag  # noqa: E402

_PATH = flag("TINY_GGUF")
if not _PATH or not Path(_PATH).is_file():
    pytest.skip("MISERVER_TINY_GGUF does not name a GGUF file", allow_module_level=True)

from tests.support.agent_api import TOOL  # noqa: E402
from tests.unit.f25_fixtures import make_client, model_row  # noqa: E402
from tests.unit.services.agent_requests.test_prepare import gguf  # noqa: E402
from tests.unit.services.test_gguf_tool_calls_real import QWEN3_XML, TEMPLATE  # noqa: E402

pytestmark = pytest.mark.usefixtures("app_db")
COUNTS = 200


def test_200_counts_during_one_generation_are_right_and_leave_the_answer_alone():
    llm = llama_cpp.Llama(model_path=_PATH, n_ctx=2048, n_threads=4, seed=0, verbose=False)
    llm.metadata["tokenizer.chat_template"] = TEMPLATE[QWEN3_XML]
    client, _ = make_client(gguf(llm), model_row(gguf_files=["m.gguf"]))
    asked = {"model": "tiny", "messages": [{"role": "user", "content": "Tell me a story."}]}
    other = {**asked, "messages": [{"role": "user", "content": "A longer question, about a dog and a red ball."}],
             "tools": [TOOL]}

    def answer():
        return client.post("/v1/messages", json={**asked, "max_tokens": 1500, "temperature": 0}).json()

    def count(body):
        return client.post("/v1/messages/count_tokens", json=body).json()["input_tokens"]

    alone, expected = answer(), (count(asked), count(other))
    assert alone["usage"]["input_tokens"] == expected[0] and alone["usage"]["output_tokens"] > 200
    llm.reset()  # the second answer reads its prompt again, as the first did

    answers, during, seen = [], 0, set()
    thread = threading.Thread(target=lambda: answers.append(answer()))
    thread.start()
    time.sleep(0.1)
    for _ in range(COUNTS):
        seen.add((count(asked), count(other)))
        during += thread.is_alive()
    thread.join(60)
    print(f"{during} of {COUNTS} pairs of counts ran while the model was generating")
    assert seen == {expected}
    assert during > 20, "the generation ended too soon to prove anything"
    assert answers[0]["content"] == alone["content"] and answers[0]["usage"] == alone["usage"]
