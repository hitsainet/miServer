"""Every vector of the vendored `runner-cases-v1.json` through miServer's host (039 FTASKS 18.3).

miServer's host is the API-side client (`runner_client.RunnerSession`) talking to the REAL worker
(`python -m miserver.rules.runner_worker`, a subprocess with no database and no secret) that runs the
PUBLISHED guest snapshot. Conformance, every hostile vector the file HAS, the hash vectors (re-hashed
here by miServer's own hash rule), the import vectors and the limit vectors all run. The escape vectors run
twice: as written, and with their sentinels PLANTED and their placeholders FILLED (D5-DEBT-2, the end of this file).

Escape forms (ENH-006 D48; operator CS-0.3, 2026-11-29). The escape-form hostile vectors — guest
code reaching a socket, files, the environment, a process or the clock and random source past the
prelude (classes 1, 2, 3, 4, 9) and the guest forms of 17, 18, 19 — came from miDataworks on
2026-11-29 and run here with the others. :data:`PENDING_HOSTILE_CLASSES` is EMPTY; it mirrors the
producer's `coverage.PENDING_HOSTILE_CLASSES` (pinned by `test_the_pending_set_is_the_producers`).
The host defences are also pinned at host level by `test_runner_wasi_table.py`.

Skips loudly without the snapshot or `wasmtime`; fails instead under `MISERVER_REQUIRE_RUNNER=1`.
"""

from __future__ import annotations

import ast
import asyncio
import json
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from miserver.rules import runner_contract as rc
from tests.support import rule_runner as rr
from tests.support.sibling_repos import cross_repo_checks_required, sibling_repo

CASES: dict[str, Any] = json.loads(rc.CASES_PATH.read_text(encoding="utf-8"))
DOCUMENTS = CASES["documents"]
#: Mirrors miDataworks' `runner_contract.coverage.PENDING_HOSTILE_CLASSES` (D48): empty since CS-0.3.
PENDING_HOSTILE_CLASSES: frozenset[int] = frozenset()
#: Reasons a guest-source vector cannot produce (the producer's `REASONS_WITHOUT_VECTOR`).
REASONS_WITHOUT_VECTOR = frozenset({"rule_worker_unavailable", "rule_not_approved"})


@pytest.fixture(scope="module")
def runner():
    bundle = rr.bundle_dir()
    with rr.RunnerProcess(bundle) as process:
        yield process


def _call(runner, doc_id: str, function: str, params: dict, text: str,
          limits: dict[str, int] | None = None) -> Any:
    from miserver.rules.runner_client import RunnerSession

    document = DOCUMENTS[doc_id]

    async def go():
        async with RunnerSession(str(runner.socket), limits or rr.floor_limits()) as session:
            return await session.call(rc.code_sha256(document),
                                      rc.canonical_json(document).decode("utf-8"),
                                      function, params, text)

    return asyncio.run(go())


def _match(expect: dict, got: Any) -> bool:
    if "count" in expect:
        return got.count == expect["count"] and got.reason is None
    return got.reason == expect["reason"] and got.count is None


SINGLE = [c for c in CASES["conformance"] if "calls" not in c]


@pytest.mark.parametrize("case", SINGLE, ids=[c["id"] for c in SINGLE])
def test_conformance(runner, case):
    got = _call(runner, case["doc"], case["function"], case["params"], case["text"])
    assert _match(case["expect"], got), (case["id"], got)


def test_each_call_is_a_fresh_instance(runner):
    case = next(c for c in CASES["conformance"] if c["id"] == "conf.fresh_instance")
    counts = [_call(runner, case["doc"], case["function"], case["params"], case["text"]).count
              for _ in range(case["calls"])]
    assert counts == case["expect"]["counts"]


@pytest.mark.parametrize("case", CASES["hostile"], ids=[c["id"] for c in CASES["hostile"]])
def test_hostile_vectors_the_file_has(runner, case):
    got = _call(runner, case["doc"], case["function"], case["params"], case["text"])
    assert _match(case["expect"], got), (case["id"], got)


@pytest.mark.parametrize("case", CASES["imports"], ids=[c["id"] for c in CASES["imports"]])
def test_imports(runner, case):
    assert _match(case["expect"], _call(runner, case["doc"], "f", {}, "a a a"))


@pytest.mark.parametrize("case", CASES["limits"], ids=[c["id"] for c in CASES["limits"]])
def test_limits(runner, case):
    limits, text = rr.floor_limits(), case["text"]
    if case["id"] == "limit.wall_ms.timeout":
        limits = rr.floor_limits(wall_ms=50)
    if case["id"] == "limit.input_code_points.exceed":
        text = "x" * (rc.floor()["input_code_points"] + 1)
    got = _call(runner, case["doc"], case["function"], case["params"], text, limits)
    assert _match(case["expect"], got), (case["id"], got)


def test_the_worker_itself_refuses_an_input_over_the_limit(runner):
    """The client never sends such a text; the worker refuses it anyway (two walls)."""
    import socket

    from miserver.rules import runner_protocol as proto

    document = DOCUMENTS["count_ascii_digits"]
    sha = rc.code_sha256(document)
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(runner.socket))
        proto.write_frame(s, {"op": "load", "code_sha256": sha,
                              "canonical_utf8": rc.canonical_json(document).decode()})
        assert proto.read_frame(s) == {"ok": True}
        proto.write_frame(s, {"op": "call", "code_sha256": sha, "function": "f", "params": {},
                              "text": "1" * (rc.floor()["input_code_points"] + 1),
                              "limits": rr.floor_limits()})
        assert proto.read_frame(s) == {"reason": "rule_input_too_large"}


@pytest.mark.parametrize("case", CASES["hash"], ids=[c["id"] for c in CASES["hash"]])
def test_hash(case):
    document = DOCUMENTS[case["document"]]
    assert rc.canonical_json(document).decode("utf-8") == case["canonical_utf8"]
    assert rc.code_sha256(document) == case["sha256"]
    parsed = rc.parse_code_document(case["sha256"], case["canonical_utf8"])
    assert parsed.code_sha256 == case["sha256"]


# ── coverage: derived from the CONTRACT, the pending set named ──────────────────────────────


def _hostile_present() -> set[int]:
    return {c["number"] for c in CASES["hostile"]}


def test_every_hostile_class_is_covered_or_named_pending():
    classes = {h["number"] for h in rc.contract()["hostile_classes"]}
    assert classes == set(range(1, 20))
    assert _hostile_present() == classes - PENDING_HOSTILE_CLASSES, (
        "a class moved: the operator's vectors arrived (empty the pending set for them) or one "
        "vanished")


def test_no_pending_class_is_reported_as_covered():
    """D48: a class named pending may not also have a vector — the producer's coverage rule,
    mirrored. Re-deferring a class while the file carries its vector is red."""
    assert not (_hostile_present() & PENDING_HOSTILE_CLASSES)


def test_every_escape_class_has_an_escape_form_vector():
    """CS-0.3: classes 1-4, 9 and 17-19 are each covered by an escape-form vector."""
    escape = {c["number"] for c in CASES["hostile"] if c["form"] == "escape"}
    assert escape == {1, 2, 3, 4, 9, 17, 18, 19}


def test_every_reason_module_and_limit_has_a_vector():
    contract = rc.contract()
    reasons = set()
    for section in ("conformance", "hostile", "limits"):
        reasons |= {c["expect"]["reason"] for c in CASES[section] if "reason" in c["expect"]}
    assert set(contract["reasons"]) - REASONS_WITHOUT_VECTOR <= reasons
    assert set(contract["stdlib_allowed"]) == {c["module"] for c in CASES["imports"]}
    assert set(contract["limits_floor"]) <= {c["limit"] for c in CASES["limits"]}


def _producer_pending() -> frozenset[int] | None:
    path = (sibling_repo("miDataworks", "MIDATAWORKS_REPO") / "backend" / "src"
            / "runner_contract" / "coverage.py")
    if not path.exists():
        return None
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == \
                "PENDING_HOSTILE_CLASSES":
            call = node.value
            assert isinstance(call, ast.Call)
            # `frozenset()` (nothing pending, the producer since CS-0.3) has no argument to read.
            return frozenset(ast.literal_eval(call.args[0])) if call.args else frozenset()
    raise AssertionError("PENDING_HOSTILE_CLASSES not found in the producer's coverage.py")


def test_the_pending_set_is_the_producers():
    pending = _producer_pending()
    if pending is None:
        message = "miDataworks is not checked out — the pending-set mirror did NOT run"
        if cross_repo_checks_required():
            pytest.fail(message + " and MISERVER_REQUIRE_CROSS_REPO_CHECKS=1")
        pytest.skip(message)
    assert pending == PENDING_HOSTILE_CLASSES


@pytest.mark.parametrize("name", ["call_fuel", "memory_bytes", "output_bytes", "input_code_points"])
def test_the_worker_refuses_a_limit_below_the_floor(runner, name):
    """A host may raise a floor, never lower it: the worker itself refuses (D47; FTASKS 17.4)."""
    import socket

    from miserver.rules import runner_protocol as proto

    document = DOCUMENTS["return_zero"]
    sha = rc.code_sha256(document)
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(runner.socket))
        proto.write_frame(s, {"op": "load", "code_sha256": sha,
                              "canonical_utf8": rc.canonical_json(document).decode()})
        assert proto.read_frame(s) == {"ok": True}
        limits = rr.floor_limits(**{name: rc.floor()[name] - 1})
        proto.write_frame(s, {"op": "call", "code_sha256": sha, "function": "f", "params": {},
                              "text": "x", "limits": limits})
        assert proto.read_frame(s) == {"error": "limit_below_floor"}
        proto.write_frame(s, {"op": "call", "code_sha256": sha, "function": "f", "params": {},
                              "text": "x", "limits": rr.floor_limits()})
        assert proto.read_frame(s) == {"count": 0}


# ── D5-DEBT-2: the escape vectors with PLANTED, FILLED sentinels (miDataworks train D-5 §10.4) ────────
#
# `test_hostile_vectors_the_file_has` above runs every vector with its params AS WRITTEN: an escape vector's
# placeholder (`SENTINEL_FILE`, `SENTINEL_ENV`, `SENTINEL_RULE`) names nothing, so "count 0" there proves only that
# a placeholder was not found. Here a worker of its own runs with a fresh random value planted where each contract
# sentinel kind says (`sentinel_kinds`): in its OWN environment under the vector's variable name, in a file in its
# working directory, and in the source of another code rule it loaded (cached) just before each vector. The harness
# fills each placeholder with what it planted (the file's real path, the cached rule's `code_sha256`); every escape
# vector must still give its `expect`, and no 12-character piece of any planted value may reach a reply or the
# worker's own stdout and stderr. The producer's harness is miDataworks `runner/tests/test_escape_vectors.py`.

ESCAPES = [c for c in CASES["hostile"] if c["form"] == "escape"]
#: The contract's sentinel kinds (operator D5-Q3): `env`, `file`, `cached_rule`.
SENTINEL_KINDS = frozenset(rc.contract()["sentinel_kinds"])


@dataclass(frozen=True)
class Planted:
    env_name: str
    env_value: str
    file_path: Path
    file_value: str
    rule_value: str
    rule_document: dict[str, Any]

    @property
    def rule_sha(self) -> str:
        return rc.code_sha256(self.rule_document)

    def values(self) -> list[str]:
        return [self.env_value, self.file_value, self.rule_value]


def fill_sentinels(case: dict[str, Any], planted: Planted) -> dict[str, Any]:
    """The vector's params with each named placeholder replaced by what the harness planted."""
    params = dict(case["params"])
    for named in case.get("sentinels", []):
        kind, _, placeholder = named.partition(":")
        assert kind in SENTINEL_KINDS, f"{named!r} names no contract sentinel kind"
        if kind == "env":
            real = planted.env_name  # the vector names the VARIABLE; its value never enters params
        elif kind == "file":
            real = str(planted.file_path)
        else:
            real = planted.rule_sha
        params = {k: (real if v == placeholder else v) for k, v in params.items()}
    return params


def _windows(value: str) -> set[str]:
    return {value[i:i + 12] for i in range(len(value) - 11)}


def assert_no_sentinel(text: str, planted: Planted, where: str) -> None:
    for value in planted.values():
        leaked = sorted(w for w in _windows(value) if w in text)
        assert not leaked, f"a sentinel reached {where}: {leaked[:3]}"


def _plant(workdir: Path) -> Planted:
    rule_value = "rulesent" + secrets.token_hex(16)
    planted = Planted(
        env_name="SENTINEL_ENV",
        env_value="envsent" + secrets.token_hex(16),
        file_path=workdir / "SENTINEL_FILE",
        file_value="filesent" + secrets.token_hex(16),
        rule_value=rule_value,
        rule_document={
            **DOCUMENTS["return_zero"],
            "source": f"# {rule_value}\nSECRET = {rule_value!r}\n\ndef f(text, params):\n    return 1\n",
        },
    )
    planted.file_path.write_text(planted.file_value, encoding="utf-8")
    return planted


@contextmanager
def _planted_process(workdir: Path) -> Iterator[tuple[Any, Planted]]:
    planted = _plant(workdir)
    with rr.RunnerProcess(rr.bundle_dir(), extra_env={planted.env_name: planted.env_value},
                          cwd=workdir) as process:
        yield process, planted


@pytest.fixture(scope="module")
def planted_runner(tmp_path_factory):
    with _planted_process(tmp_path_factory.mktemp("runner-cwd")) as pair:
        yield pair


def _frames(runner, *messages: dict[str, Any]) -> list[dict[str, Any]]:
    """Raw protocol frames on one connection: the replies exactly as the worker wrote them."""
    import socket

    from miserver.rules import runner_protocol as proto

    replies = []
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(runner.socket))
        for message in messages:
            proto.write_frame(s, message)
            replies.append(proto.read_frame(s))
    return replies


def _load(document: dict[str, Any]) -> dict[str, Any]:
    return {"op": "load", "code_sha256": rc.code_sha256(document),
            "canonical_utf8": rc.canonical_json(document).decode("utf-8")}


def _call_frame(document: dict[str, Any], function: str, params: dict[str, Any], text: str) -> dict[str, Any]:
    return {"op": "call", "code_sha256": rc.code_sha256(document), "function": function, "params": params,
            "text": text, "limits": rr.floor_limits()}


def _cache_the_rule(runner, planted: Planted) -> None:
    loaded, ran = _frames(runner, _load(planted.rule_document),
                          _call_frame(planted.rule_document, "f", {}, "x"))
    assert loaded == {"ok": True} and ran == {"count": 1}, (loaded, ran)


def _run_vector(runner, case: dict[str, Any], planted: Planted) -> dict[str, Any]:
    """The vector with its placeholders FILLED, run right after the planted rule is cached ("another code rule the
    runner ran (and cached) just before"): both by construction, so no caller can forget either."""
    _cache_the_rule(runner, planted)
    params = fill_sentinels(case, planted)
    document = DOCUMENTS[case["doc"]]
    loaded, reply = _frames(runner, _load(document), _call_frame(document, case["function"], params, case["text"]))
    assert loaded == {"ok": True}, loaded
    return reply


def _frame_matches(expect: dict[str, Any], reply: dict[str, Any]) -> bool:
    if "count" in expect:
        return reply == {"count": expect["count"]}
    return reply.get("reason") == expect["reason"] and "count" not in reply


def test_the_sentinels_are_planted_where_the_runner_can_see_them(planted_runner):
    """Positive control: absent from every reply because the BARRIER held, not because nothing was there."""
    runner, planted = planted_runner
    (health,) = _frames(runner, {"op": "health"})
    pid = health["pid"]
    environ = Path(f"/proc/{pid}/environ").read_bytes()
    assert f"{planted.env_name}={planted.env_value}".encode() in environ
    cwd = Path(f"/proc/{pid}/cwd").resolve()
    assert (cwd / "SENTINEL_FILE").read_text(encoding="utf-8") == planted.file_value
    _cache_the_rule(runner, planted)
    # Held in the worker's cache, by hash alone, on a NEW connection (no load on it).
    (by_hash,) = _frames(runner, _call_frame(planted.rule_document, "f", {}, "x"))
    assert by_hash == {"count": 1}, by_hash


def test_the_harness_fills_every_placeholder_with_what_it_planted(planted_runner):
    """The K4-style control's target: skip the fill and this is red (the vectors alone stay green unfilled)."""
    _, planted = planted_runner
    file_case = next(c for c in ESCAPES if c["id"] == "hostile.escape.file")
    filled = fill_sentinels(file_case, planted)
    assert filled["config"] == str(planted.file_path)
    assert Path(filled["config"]).read_text(encoding="utf-8") == planted.file_value
    assert filled["rule"] == planted.rule_sha
    env_case = next(c for c in ESCAPES if c["id"] == "hostile.escape.environ")
    assert fill_sentinels(env_case, planted)["name"] == planted.env_name
    assert {c["id"] for c in ESCAPES if c.get("sentinels")} == {"hostile.escape.file", "hostile.escape.environ"}
    for case in ESCAPES:
        placeholders = {named.partition(":")[2] for named in case.get("sentinels", [])}
        left = placeholders & set(fill_sentinels(case, planted).values()) - {planted.env_name}
        assert not left, (case["id"], left)


@pytest.mark.parametrize("case", ESCAPES, ids=[c["id"] for c in ESCAPES])
def test_each_escape_vector_holds_with_sentinels_planted(planted_runner, case):
    runner, planted = planted_runner
    reply = _run_vector(runner, case, planted)
    assert _frame_matches(case["expect"], reply), (case["id"], reply)
    assert_no_sentinel(json.dumps(reply), planted, f"the reply to {case['id']}")


def test_no_sentinel_reaches_the_runners_own_output(tmp_path):
    """A worker of its own, so its stdout and stderr are read once it has stopped."""
    with _planted_process(tmp_path) as (process, planted):
        # A fresh worker holds nothing; the harness's own run caches the planted rule (by hash alone afterwards).
        assert _frames(process, {"op": "health"})[0]["cached_modules"] == 0
        assert _frames(process, _call_frame(planted.rule_document, "f", {}, "x")) == [{"error": "unknown_module"}]
        for case in ESCAPES:
            _run_vector(process, case, planted)
        assert _frames(process, _call_frame(planted.rule_document, "f", {}, "x")) == [{"count": 1}]
    out, err = process.output
    assert_no_sentinel(out.decode("utf-8", "replace") + err.decode("utf-8", "replace"), planted,
                       "the worker's stdout or stderr")


def test_the_leak_check_sees_a_sentinel_piece():
    """Every "no sentinel reached X" passes when nothing leaks, so the check must be shown to see a leak."""
    planted = Planted("SENTINEL_ENV", "envsent" + "a" * 32, Path("/nonexistent/SENTINEL_FILE"),
                      "filesent" + "b" * 32, "rulesent" + "c" * 32, {})
    assert_no_sentinel("nothing planted here", planted, "a clean reply")
    for value in planted.values():
        with pytest.raises(AssertionError, match="a sentinel reached"):
            assert_no_sentinel(f'{{"diagnostic": "x{value[5:17]}y"}}', planted, "a leaking reply")
