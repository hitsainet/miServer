"""ENH-016 Phase 3: the ACCEPTANCE rule's arithmetic (ranks, pass@k, the strict comparison), checked against an
independent full-vocabulary sort on the tiny real model, and the set loader's digest refusal."""

from __future__ import annotations

import json

import torch

from miserver.ml import jlens_lens
from miserver.services import jlens_acceptance as ja
from miserver.services import jlens_readout
from tests.support import jlens_mount_fixtures as mf


def test_pass_at_k_is_the_mean_of_per_item_fractions():
    assert ja.pass_at_k([[1, 50], [3]], 10) == (0.5 + 1.0) / 2
    assert ja.pass_at_k([[10], [11]], 10) == 0.5  # rank k counts, k + 1 does not


def test_ranks_match_a_full_sort_per_layer_min_for_both_lenses():
    loaded = mf.install()
    host = mf.host_of(mf.payload())
    tok = loaded.tokenizer
    items = [{"prompt": "w40 w41 w42 w43", "intermediates": ["w7", "w200"]},
             {"prompt": "w90 w91 w92", "intermediates": ["w5"]}]
    enc = lambda t: jlens_readout.encode(tok, t, True)  # noqa: E731
    got = ja.item_ranks(loaded.model, tok, items, sorted(host), lambda layer: host[layer], enc)
    norm, W_U = jlens_lens.final_norm(loaded.model), jlens_lens.unembedding(loaded.model).float()
    for kind in ("jacobian", "logit"):
        for i, item in enumerate(items):
            hidden = jlens_readout.capture(loaded.model, enc(item["prompt"]), sorted(host))
            for j, word in enumerate(item["intermediates"]):
                tid = tok.encode(word, add_special_tokens=False)[0]
                want = min(
                    int((torch.argsort(
                        W_U @ jlens_lens.apply_norm(norm, jlens_lens.transport(
                            kind, hidden[L][-1:], host[L] if kind == "jacobian" else None)).float()[0],
                        descending=True) == tid).nonzero()[0]) + 1
                    for L in sorted(host))
                assert got[kind][i][j] == want, (kind, i, word)


def test_an_intermediate_with_no_single_token_form_is_a_miss_not_dropped():
    loaded = mf.install()
    host = mf.host_of(mf.payload())
    items = [{"prompt": "w40 w41", "intermediates": ["w7", "notaword zzz"]}]
    got = ja.item_ranks(loaded.model, loaded.tokenizer, items, sorted(host), lambda layer: host[layer],
                        lambda t: jlens_readout.encode(loaded.tokenizer, t, True))
    assert len(got["jacobian"][0]) == 2 and got["jacobian"][0][1] == mf.VOCAB + 1


def test_equal_pass_at_k_is_a_fail_strictly_greater_is_required(monkeypatch, tmp_path):
    loaded = mf.install()
    host = mf.host_of(mf.payload())
    mf.write_eval_set(tmp_path, [{"name": "a", "prompt": "w40", "intermediates": ["w7"]}])
    monkeypatch.setattr(ja, "item_ranks", lambda *_a, **_k: {"jacobian": [[3]], "logit": [[4]]})
    check = ja.check_acceptance(loaded.model, loaded.tokenizer, mf.ACCEPTANCE_RULE, sorted(host),
                                lambda layer: host[layer], lambda _t: [1], directory=tmp_path)
    assert check.status == "fail" and check.detail["jlens_pass_at_10"] == check.detail["logit_pass_at_10"] == 1.0


def test_load_set_refuses_altered_bytes(tmp_path):
    mf.write_eval_set(tmp_path, [{"name": "a", "prompt": "w40", "intermediates": ["w7"]}])
    assert ja.load_set("multihop", tmp_path)[1] is None
    f = tmp_path / "lens-eval-multihop.json"
    f.write_text(json.dumps({"items": [{"name": "b", "prompt": "w41", "intermediates": ["w7"]}]}))
    assert ja.load_set("multihop", tmp_path) == (None, "eval_set_digest_mismatch")
