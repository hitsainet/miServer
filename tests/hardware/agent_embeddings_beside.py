"""Embeddings beside a coding agent's request: no answer may change (057 task 10.5).

    python tests/hardware/agent_embeddings_beside.py --server http://HOST:8000 --model NAME [--endpoint messages|responses]
        [--rounds 3] [--output 200] [--inputs 64]

It loads nothing: the model must be loaded already. A GGUF model serves embeddings only when it was loaded with
GGUF_ENABLE_EMBEDDINGS on.

First everything is asked alone: some texts' vectors, a prompt's token count and an agent's answer at temperature 0, each
more than once, and the agent's both after an embedding and after itself. Where these differ, the server does not repeat itself
and nothing can be compared. Then, for each round:
  embeddings beside agent   the vectors and the token count, asked for once the agent's answer has begun
  agent beside embeddings   the agent's answer and the token count, asked for while a long list of texts is embedded

Each case prints one JSON record. Every answer must be the one given alone: the agent's text exactly, the vectors within
--tolerance (the largest difference of any number in them). A round counts only when the second request was sent before the first
one's answer had ended. Exit status 0: pass. 1: an answer was wrong or missing. 2: the server did not answer.
3: not measured: the model serves no embeddings, the server does not repeat itself, or a round did not overlap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.hardware.agent_client import (  # noqa: E402
    FAILED,
    NEVER_LOAD,
    NO_READING,
    NOT_MEASURED,
    PASS,
    Answer,
    Turn,
    ask,
    body,
    count_tokens,
    post,
    refusal,
    show,
)

SYSTEM = "You are a careful writer."
TURNS = [Turn("user", "Write one long paragraph about how a lighthouse works.")]
TEXTS = ["The lamp turns once in ten seconds.", "Invoices are paid within thirty days.",
         "Öl und Wasser mischen sich nicht.", "def total(prices): return sum(prices)"]
WORDS = {True: "pass", False: "fail", None: "not measured"}


class NoEmbeddings(Exception):
    """The loaded model does not serve them."""


def embed(server: str, model: str, texts: list[str], timeout: float) -> tuple[list[list[float]], float, float]:
    """(the vectors in order, when it was sent, when its answer ended).

    Raises:
        NoEmbeddings: the server says it has none.
        ValueError: the answer is an error, or not one usable vector for each text.
    """
    sent = time.monotonic()
    try:
        with post(server, "/v1/embeddings", {"model": model, "input": texts}, NEVER_LOAD, timeout) as response:
            data = json.load(response)["data"]
    except urllib.error.HTTPError as error:
        text = refusal(error)
        if error.code in (404, 405) and "not_found" not in text or '"engine_unsupported"' in text:
            raise NoEmbeddings(text) from None
        raise ValueError(text) from None
    vectors = [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
    if len(vectors) != len(texts) or not all(v and all(math.isfinite(x) for x in v) for v in vectors):
        raise ValueError(f"{len(vectors)} vectors for {len(texts)} texts, or one that is empty or not finite")
    return vectors, sent, time.monotonic()


def apart(one: list[list[float]], other: list[list[float]]) -> float:
    """The largest difference of any number in two lists of vectors."""
    if [len(v) for v in one] != [len(v) for v in other]:
        return math.inf
    return max(abs(a - b) for v, w in zip(one, other, strict=False) for a, b in zip(v, w, strict=False))


class Session:
    """The requests of one run, and what each one answered alone."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.server = args, args.server.rstrip("/")
        self.many = [f"{text} Line {n}." for n, text in enumerate(TEXTS * (-(-args.inputs // len(TEXTS))))]

    def embed(self, texts: list[str]) -> tuple[list[list[float]], float, float]:
        return embed(self.server, self.args.model, texts, self.args.timeout)

    def count(self) -> int:
        return count_tokens(self.server, self.args.model, SYSTEM, [], TURNS)

    def agent(self, started: threading.Event | None = None) -> Answer:
        sent = body(self.args.endpoint, self.args.model, SYSTEM, [], TURNS, self.args.output)
        answer = ask(self.server, self.args.endpoint, sent, timeout=self.args.timeout, started=started)
        if answer.problem:
            raise ValueError(f"the agent's request failed: {answer.problem}")
        return answer

    def alone(self) -> tuple[bool | None, list[str]]:
        self.vectors = self.embed(TEXTS)[0]
        self.answer = self.agent().said()
        self.again = self.agent().said()
        self.many_vectors = self.embed(self.many)[0]
        vectors, many, after = self.embed(TEXTS)[0], self.embed(self.many)[0], self.agent().said()
        self.tokens = self.count()
        if not any(self.answer):
            return False, ["the agent's answer is empty"]
        if apart(self.vectors[:1], self.vectors[1:2]) <= self.args.tolerance:
            return False, ["two different texts have the same vector"]
        unsteady = [] if self.answer == self.again == after else ["the agent's answer differs when asked again"]
        if max(apart(self.vectors, vectors), apart(self.many_vectors, many)) > self.args.tolerance:
            unsteady.append("the vectors differ when asked again")
        return (None, unsteady) if unsteady else (True, [])

    def check(self, vectors: Any = None, many: Any = None, answer: Answer | None = None, tokens: int = 0) -> list[str]:
        """What is not as it was alone."""
        wrong = [f"the vectors are {distance} apart from those given alone" for distance in (
            apart(got, alone) for got, alone in ((vectors, self.vectors), (many, self.many_vectors)) if got is not None)
            if distance > self.args.tolerance]
        if answer is not None and answer.said() != self.answer:
            wrong.append(f"the agent answered {answer.said()!r}, and alone {self.answer!r}")
        return wrong + ([f"{tokens} prompt tokens were counted, and alone {self.tokens}"] if tokens != self.tokens else [])

    def embeddings_beside_agent(self) -> tuple[bool | None, list[str]]:
        started = threading.Event()
        with ThreadPoolExecutor(3) as pool:
            agent = pool.submit(self.agent, started)
            while not started.wait(0.01) and not agent.done():
                pass
            embedded, counted = pool.submit(self.embed, TEXTS), pool.submit(self.count)
            vectors, sent, _ = embedded.result()
            answer, tokens = agent.result(), counted.result()
        if wrong := self.check(vectors=vectors, answer=answer, tokens=tokens):
            return False, wrong
        return (True, []) if sent < answer.ended else (
            None, ["the agent's answer had ended before the texts were sent; use a larger --output"])

    def agent_beside_embeddings(self) -> tuple[bool | None, list[str]]:
        with ThreadPoolExecutor(3) as pool:
            embedded = pool.submit(self.embed, self.many)
            time.sleep(self.args.delay)
            agent, counted = pool.submit(self.agent), pool.submit(self.count)
            many, _, ended = embedded.result()
            answer, tokens = agent.result(), counted.result()
        if wrong := self.check(many=many, answer=answer, tokens=tokens):
            return False, wrong
        return (True, []) if answer.sent < ended else (
            None, ["the texts were embedded before the agent's request was sent; use a larger --inputs"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True, help="the loaded model's own name: embeddings know no other")
    parser.add_argument("--endpoint", choices=("messages", "responses"), default="messages")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=int, default=200, help="the output limit of the agent's request, in tokens")
    parser.add_argument("--inputs", type=int, default=64, help="texts in the long list")
    parser.add_argument("--delay", type=float, default=0.05, help="seconds between the long list and the agent's request")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--timeout", type=int, default=600, help="seconds of silence allowed")
    args = parser.parse_args()
    if min(args.rounds, args.output, args.inputs) < 1:
        parser.error("--rounds, --output and --inputs must be at least 1")
    session = Session(args)
    found: list[bool | None] = []

    def case(name: str, run: Any, **more: Any) -> bool | None:
        try:
            ok, why = run()
        except ValueError as problem:
            ok, why = False, [str(problem)]
        except OSError as problem:
            if not found:
                raise  # it never answered
            ok, why = False, [f"the server stopped answering: {problem}"]
        found.append(ok)
        show(case=name, verdict=WORDS[ok], why=why, **more)
        return ok

    try:
        if case("alone", session.alone):
            for n in range(1, args.rounds + 1):
                case("embeddings beside agent", session.embeddings_beside_agent, round=n)
                case("agent beside embeddings", session.agent_beside_embeddings, round=n)
    except NoEmbeddings as why:
        show(case="alone", verdict=WORDS[None], why=[f"the loaded model serves no embeddings: {why}"])
        found.append(None)
    except OSError as problem:
        print(f"{session.server} did not answer: {problem}", file=sys.stderr)
        return NO_READING
    return FAILED if False in found else NOT_MEASURED if None in found else PASS


if __name__ == "__main__":
    sys.exit(main())
