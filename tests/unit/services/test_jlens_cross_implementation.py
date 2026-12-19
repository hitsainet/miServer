"""ENH-016 046 6.7 (FR-046.22; NC M28, case half): miServer's J-Lens readout and its ACCEPTANCE rule agree with an
INDEPENDENT implementation, case by case and layer by layer.

The independent side shares no code with `miserver.ml.jlens_lens`, `jlens_readout` or `jlens_acceptance`: it reads a
decoder layer's output with a plain forward hook on `model.model.layers[L]`, does the arithmetic in float64 NumPy
(`J h`, its own RMSNorm from the norm's weight and `rms_norm_eps`, `W_U`, a stable softmax, a full sort), tokenizes
with the tokenizer's own `encode`, and computes pass@k from the reference's definition (per item the fraction of
intermediates whose best rank over the layers is <= k, an intermediate with no single-token form a miss; the mean over
items; the lens passes iff its value is strictly above the logit lens's).

Cases:
- the vendored `docs/schemas/jlens-readout-cases.json` (v2) `cases` a tiny model can run (`model_repo` equal to the
  fixture's) are run through both sides and compared with their recorded tops. At v2 the producer records none, so
  this prints the count loudly; the producer's copy in miWorkbench is read too, and is REQUIRED under
  `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1` (its byte identity with ours is `test_jlens_vendored_contracts.py`'s);
- a fixture case on the tiny model (`tests/support/jlens_mount_fixtures.py`) whose recorded tops come from the
  independent side: miServer's readout must reproduce them, and a one-token change in a copy turns the check red.
"""

from __future__ import annotations

import copy
import json
import subprocess
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch

from miserver.services import jlens_acceptance as ja
from miserver.services import jlens_readout
from tests.support import jlens_mount_fixtures as mf
from tests.unit.test_jlens_vendored_contracts import PHASE3_COMMIT
from tests.support.sibling_repos import cross_repo_checks_required, workbench_repo

TOP_N = 8
#: Relative probability tolerance per readout type. The served `jacobian` transport runs in the lens file's dtype
#: (`jlens_lens.transport`: float16 for this fixture, as for the shipped lenses), measured at <= 2e-4 relative against
#: float64 on the fixture (2026-12-12); `logit` runs in float32 (<= 7e-7). Two tokens whose probabilities are within
#: the tolerance may trade places; any other difference in a top-n list is a disagreement.
RTOL = {"jacobian": 1e-3, "logit": 1e-5}


# --- the independent implementation -----------------------------------------------------------------------------


def _layer_outputs(model: Any, ids: Sequence[int], layers: Sequence[int]) -> dict[int, np.ndarray]:
    """`{L: [P, d]}` float64: the output of decoder layer `L` (0-based), read by a forward hook."""
    seen: dict[int, np.ndarray] = {}
    handles = []
    for layer in layers:
        def hook(_module, _inputs, output, _layer=int(layer)):
            hidden = output[0] if isinstance(output, tuple) else output
            seen[_layer] = (hidden[0] if hidden.dim() == 3 else hidden).detach().double().numpy()
        handles.append(model.model.layers[int(layer)].register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(torch.tensor([list(ids)], dtype=torch.long))
    finally:
        for h in handles:
            h.remove()
    return seen


def _rms_norm(model: Any, x: np.ndarray) -> np.ndarray:
    weight = model.model.norm.weight.detach().double().numpy()
    eps = float(model.config.rms_norm_eps)
    return weight * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def _logits(model: Any, h: np.ndarray, J: np.ndarray | None) -> np.ndarray:
    t = h if J is None else h @ J.T
    W_U = model.lm_head.weight.detach().double().numpy()
    return _rms_norm(model, t) @ W_U.T


def independent_readout(model: Any, ids: Sequence[int], host: dict[int, torch.Tensor], layers: Sequence[int],
                        top_n: int) -> dict[str, dict[int, list[tuple[list[int], list[float]]]]]:
    """`{type: {layer: [(top ids, top probs) per position]}}`."""
    hidden = _layer_outputs(model, ids, layers)
    out: dict[str, dict[int, list[tuple[list[int], list[float]]]]] = {}
    for kind in ("jacobian", "logit"):
        per: dict[int, list[tuple[list[int], list[float]]]] = {}
        for layer in layers:
            J = host[layer].double().numpy() if kind == "jacobian" else None
            z = _logits(model, hidden[layer], J)
            z = z - z.max(axis=-1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=-1, keepdims=True)
            rows = []
            for row in p:
                order = np.argsort(-row, kind="stable")[:top_n]
                rows.append(([int(i) for i in order], [float(row[i]) for i in order]))
            per[int(layer)] = rows
        out[kind] = per
    return out


def independent_pass_at_k(model: Any, tokenizer: Any, items: list[dict[str, Any]], host: dict[int, torch.Tensor],
                          layers: Sequence[int], k: int) -> dict[str, float]:
    def forms(word: str) -> list[int]:
        found = []
        for text in (word, " " + word):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in found:
                found.append(int(ids[0]))
        return found

    totals = {"jacobian": 0.0, "logit": 0.0}
    for item in items:
        ids = tokenizer.encode(item["prompt"])
        hidden = _layer_outputs(model, ids, layers)
        for kind in totals:
            hits = 0
            for word in item["intermediates"]:
                best = None
                for layer in layers:
                    z = _logits(model, hidden[layer][-1:], host[layer].double().numpy() if kind == "jacobian"
                                else None)[0]
                    for t in forms(str(word)):
                        rank = int((z > z[t]).sum()) + 1
                        best = rank if best is None else min(best, rank)
                hits += int(best is not None and best <= k)
            totals[kind] += hits / len(item["intermediates"])
    return {kind: v / len(items) for kind, v in totals.items()}


# --- the case check ---------------------------------------------------------------------------------------------


def check_case(case: dict[str, Any], model: Any, tokenizer: Any, host: dict[int, torch.Tensor]) -> None:
    """Both implementations reproduce the case's recorded tops, per type and layer at its read position."""
    ids = tokenizer.encode(case["text"]) if "text" in case else [int(i) for i in case["token_ids"]]
    if "text" in case:
        assert jlens_readout.encode(tokenizer, case["text"], True) == ids, "miServer tokenizes the case differently"
    layers = [int(x) for x in case["layers"]]
    top_n = int(case.get("top_n", TOP_N))
    position = int(case.get("position", -1))
    served = jlens_readout.compute(model, tokenizer, ids, {"jacobian": layers, "logit": layers}, top_n,
                                   lambda layer: host[layer])[position]["results"]
    served_by_kind = {r["type"]: r for r in served}
    ours = independent_readout(model, ids, host, layers, top_n)
    for kind, per_layer in case["expected"].items():
        for li, layer in enumerate(layers):
            want = per_layer[str(layer)]
            got = (served_by_kind[kind]["top_tokens"][li], served_by_kind[kind]["top_probs"][li])
            ind_ids, ind_probs = ours[kind][layer][position]
            ind = ([tokenizer.convert_ids_to_tokens(i) for i in ind_ids], ind_probs)
            for side, (tokens, probs) in (("miServer", got), ("independent", ind)):
                problem = disagreement(tokens, probs, want["tokens"], want["probs"], RTOL[kind])
                assert problem is None, (case["id"], kind, layer, side, problem)


def disagreement(tokens: list[str], probs: list[float], want_tokens: list[str], want_probs: list[float],
                 rtol: float) -> str | None:
    """None when the two top-n lists agree: rank by rank the same token with the same probability within `rtol`, or a
    swap of tokens whose probabilities are within `rtol` of each other (a tie at this precision), including a swap
    across the list's end."""
    if len(tokens) != len(want_tokens):
        return f"{len(tokens)} tokens, {len(want_tokens)} recorded"
    recorded = dict(zip(want_tokens, want_probs))
    floor = want_probs[-1]
    for rank, (token, p) in enumerate(zip(tokens, probs)):
        if token in recorded:
            if abs(p - recorded[token]) > rtol * recorded[token]:
                return f"{token!r}: {p} against the recorded {recorded[token]}"
            if token != want_tokens[rank] and abs(recorded[token] - want_probs[rank]) > rtol * want_probs[rank]:
                return f"rank {rank + 1}: {token!r} where {want_tokens[rank]!r} is recorded, not a tie"
        elif abs(p - floor) > rtol * floor:
            return f"rank {rank + 1}: {token!r} ({p}) is not recorded and not a tie at the list's end ({floor})"
    return None


def fixture_case(model: Any, tokenizer: Any, host: dict[int, torch.Tensor]) -> dict[str, Any]:
    """A case on the tiny model, its tops recorded from the INDEPENDENT side only."""
    layers = sorted(host)
    ids = tokenizer.encode(mf.PROMPT)
    ours = independent_readout(model, ids, host, layers, TOP_N)
    expected = {kind: {str(L): {"tokens": [tokenizer.convert_ids_to_tokens(i) for i in ours[kind][L][-1][0]],
                                "probs": ours[kind][L][-1][1]} for L in layers} for kind in ours}
    # The orders compared must not hang on a float tie: every adjacent gap in the recorded tops is, relative to the
    # probability, well above the float32 rounding of the served side (~1e-7).
    for kind in expected:
        for L in layers:
            p = expected[kind][str(L)]["probs"]
            assert min((a - b) / a for a, b in zip(p, p[1:])) > 1e-5, (kind, L, p)
    return {"id": "tiny-fixture", "model_repo": mf.REPO, "text": mf.PROMPT, "layers": layers, "top_n": TOP_N,
            "position": -1, "expected": expected}


@pytest.fixture
def tiny():
    loaded = mf.install()
    host = mf.host_of(mf.payload())
    yield loaded.model, loaded.tokenizer, host
    mf.clear()


def test_the_independent_hook_reads_what_the_served_capture_reads(tiny):
    """Guards the independent side itself: if the hook read another tensor than the served capture, every agreement
    below would be the served side agreeing with something else."""
    model, tok, host = tiny
    ids = tok.encode(mf.PROMPT)
    ours = _layer_outputs(model, ids, sorted(host))
    served = jlens_readout.capture(model, ids, sorted(host))
    for L in host:
        np.testing.assert_allclose(served[L].double().numpy(), ours[L], rtol=1e-6, atol=1e-6)


def test_miserver_reproduces_a_case_recorded_by_the_independent_side(tiny):
    model, tok, host = tiny
    check_case(fixture_case(model, tok, host), model, tok, host)


def test_a_one_token_change_in_a_copy_of_the_case_is_red(tiny):
    model, tok, host = tiny
    case = fixture_case(model, tok, host)
    for kind in ("jacobian", "logit"):
        broken = copy.deepcopy(case)
        tokens = broken["expected"][kind][str(case["layers"][0])]["tokens"]
        tokens[0] = next(t for t in (f"w{i}" for i in range(200)) if t not in tokens)
        with pytest.raises(AssertionError):
            check_case(broken, model, tok, host)


def _vendored_documents() -> list[tuple[str, dict[str, Any]]]:
    docs = [("miServer docs/schemas", json.loads(jlens_readout.READOUT_CASES.read_text(encoding="utf-8")))]
    # Read at the pinned producer commit, as `test_jlens_vendored_contracts.py` does, not from the sibling's working
    # tree: a checkout behind that commit has no file and failed the required mode (review 2026-12-12).
    repo = workbench_repo()
    path = "docs/schemas/jlens-readout-cases.json"
    shown = subprocess.run(["git", "-C", str(repo), "show", f"{PHASE3_COMMIT}:{path}"], capture_output=True,
                           check=False)
    producer = f"{repo}@{PHASE3_COMMIT}:{path}"
    if shown.returncode == 0:
        docs.append(("miWorkbench docs/schemas (producer)", json.loads(shown.stdout.decode("utf-8"))))
    elif cross_repo_checks_required():
        pytest.fail(f"MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 but the producer's cases are absent at {producer}")
    else:
        print(f"CROSS-REPO, SKIPPED LOUDLY: the producer's cases are absent at {producer}; ours only")
    return docs


def test_every_vendored_case_a_tiny_model_can_run_agrees(tiny):
    model, tok, host = tiny
    docs = _vendored_documents()
    for where, doc in docs:
        assert doc.get("version") == 2 and isinstance(doc.get("cases"), list), (where, "not the v2 cases document")
        runnable = [c for c in doc["cases"] if c.get("model_repo") == mf.REPO]
        print(f"{where}: {len(doc['cases'])} recorded case(s), {len(runnable)} on the tiny model "
              f"({mf.REPO}); the others need their own model and run on the node")
        for case in runnable:
            check_case(case, model, tok, host)


# --- the v2 acceptance computation --------------------------------------------------------------------------------


def _vendored_rule() -> dict[str, Any]:
    rule = json.loads(jlens_readout.READOUT_CASES.read_text(encoding="utf-8"))["acceptance"]
    assert rule["rule"] == ja.RULE and rule["comparison"] == "strictly_greater"
    return rule


ITEMS = [
    {"name": "a", "prompt": "w40 w41 w42 w43", "intermediates": ["w7", "w200"]},
    {"name": "b", "prompt": "w90 w91 w92", "intermediates": ["w5"]},
    {"name": "c", "prompt": "w10 w11", "intermediates": ["w12", "w13", "notaword zzz"]},
    {"name": "d", "prompt": "w120 w121 w122 w123 w124", "intermediates": ["w60"]},
    {"name": "e", "prompt": "w33", "intermediates": ["w34", "w100"]},
]


@pytest.mark.parametrize("k", [None, 1, 3, 40])
def test_acceptance_matches_an_independent_pass_at_k(tiny, tmp_path, k):
    """`k=None` is the vendored v2 rule as written (k=10); the others move k so the comparison is not read only at
    a value where both lenses happen to tie."""
    model, tok, host = tiny
    rule = _vendored_rule() if k is None else {**_vendored_rule(), "k": k}
    mf.write_eval_set(tmp_path, ITEMS, name=rule["set"])
    check = ja.check_acceptance(model, tok, rule, sorted(host), lambda layer: host[layer],
                                lambda t: jlens_readout.encode(tok, t, True), directory=tmp_path)
    kk = int(rule["k"])
    ours = independent_pass_at_k(model, tok, ITEMS, host, sorted(host), kk)
    assert check.detail[f"jlens_pass_at_{kk}"] == pytest.approx(ours["jacobian"], abs=1e-12)
    assert check.detail[f"logit_pass_at_{kk}"] == pytest.approx(ours["logit"], abs=1e-12)
    assert check.detail["passed"] is (ours["jacobian"] > ours["logit"])
    assert check.status == ("pass" if ours["jacobian"] > ours["logit"] else "fail")


def test_the_acceptance_values_are_not_degenerate(tiny):
    """The comparison above reads something: across the k values, both lenses move and differ at least once."""
    model, tok, host = tiny
    seen = [independent_pass_at_k(model, tok, ITEMS, host, sorted(host), k) for k in (1, 3, 10, 40)]
    assert len({round(s["jacobian"], 9) for s in seen}) > 1 and len({round(s["logit"], 9) for s in seen}) > 1
    assert any(s["jacobian"] != s["logit"] for s in seen)


def test_acceptance_counts_a_rank_equal_to_k(tiny, tmp_path):
    """k set to a best rank the independent side observed, so an item sits exactly at k: `rank <= k` counts it and
    `rank < k` would not (the mutation that survived the fixed-k cases, 2026-12-12)."""
    model, tok, host = tiny
    layers = sorted(host)
    item = ITEMS[0]
    hidden = _layer_outputs(model, tok.encode(item["prompt"]), layers)
    t = tok.encode(item["intermediates"][0], add_special_tokens=False)[0]
    k = min(int((z > z[t]).sum()) + 1 for z in (_logits(model, hidden[L][-1:], host[L].double().numpy())[0]
                                               for L in layers))
    items = [{**item, "intermediates": [item["intermediates"][0]]}]
    rule = {**_vendored_rule(), "k": k}
    mf.write_eval_set(tmp_path, items, name=rule["set"])
    check = ja.check_acceptance(model, tok, rule, layers, lambda layer: host[layer],
                                lambda s: jlens_readout.encode(tok, s, True), directory=tmp_path)
    assert check.detail[f"jlens_pass_at_{k}"] == 1.0 == independent_pass_at_k(model, tok, items, host, layers, k)[
        "jacobian"]
