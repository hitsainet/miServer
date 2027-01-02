"""The J-Lens ACCEPTANCE check at mount (ENH-016 Phase 3): miServer computes the rule itself, never trusting a verdict.

The rule is miWorkbench's (`docs/schemas/jlens-readout-cases.json` v2, `acceptance`): a lens passes iff its pass@k on
the named evaluation set is STRICTLY GREATER than the logit lens's, both read over the lens's fitted layers at the set's
read position (the last prompt token for `multihop`: the prompt ends where the target begins). pass@k is the mean over
items of the fraction of `intermediates` whose min-over-layers rank is <= k; an intermediate with no single-token form
(bare or after a space) counts as not recovered, never dropped (the reference's definition, as miWorkbench measures it
in `jlens_replication_tasks.measure_set`).

The set is vendored byte-identically at `docs/schemas/jlens-eval-sets/` and checked against its `MANIFEST.json`
SHA-256 before use; a missing or altered set is `not_run`, which refuses the mount.

Cost: one forward pass per item to capture the last position at every fitted layer (kept on the CPU, `items x layers x
d_model` floats), then per layer ONE move of `J_L` to the layer's card and one batched `[items, d] @ W_U.T` read in
row chunks. `J` is never moved per item.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from miserver.ml import jlens_lens

EVAL_SETS_DIR = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "jlens-eval-sets"
RULE = "pass_at_k_beats_logit_lens"
LAST_TOKEN_SETS = ("multihop", "multilingual", "association", "typo", "order_ops")


def load_set(name: str, directory: Path | None = None) -> tuple[list[dict[str, Any]] | None, str | None]:
    """`(items, None)`, or `(None, reason)` when the set is absent, unlisted or its bytes are not the manifest's."""
    base = EVAL_SETS_DIR if directory is None else directory
    try:
        manifest = json.loads((base / "MANIFEST.json").read_text(encoding="utf-8"))
        entry = manifest["sets"][name]
        raw = (base / entry["file"]).read_bytes()
    except (OSError, KeyError, TypeError, ValueError):
        return None, "eval_set_missing"
    if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
        return None, "eval_set_digest_mismatch"
    try:
        items = json.loads(raw)["items"]
    except (ValueError, KeyError, TypeError):
        return None, "eval_set_unreadable"
    if not isinstance(items, list) or not items:
        return None, "eval_set_empty"
    return items, None


def single_token_ids(tokenizer: Any, form: str) -> list[int]:
    out: list[int] = []
    for text in (form, " " + form):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1 and int(ids[0]) not in out:
            out.append(int(ids[0]))
    return out


def pass_at_k(item_ranks: Sequence[Sequence[int]], k: int) -> float:
    if not item_ranks:
        raise ValueError("pass@k needs at least one item")
    return sum(sum(1 for r in ranks if r <= k) / len(ranks) for ranks in item_ranks) / len(item_ranks)


def item_ranks(model: Any, tokenizer: Any, items: Sequence[dict[str, Any]], layers: Sequence[int],
               matrices: Callable[[int], torch.Tensor],
               encode: Callable[[str], list[int]]) -> dict[str, list[list[int]]]:
    """`{"jacobian": ranks, "logit": ranks}`, `ranks[i]` holding item i's intermediates' best (1-based) ranks."""
    from miserver.services.jlens_readout import capture

    layers = sorted(int(x) for x in layers)
    norm = jlens_lens.final_norm(model)
    W_U = jlens_lens.unembedding(model)
    n_vocab = int(W_U.shape[0])
    miss = n_vocab + 1
    rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    forms: list[list[list[int]]] = []
    for index, item in enumerate(items):
        prompt, intermediates = item.get("prompt"), item.get("intermediates")
        if not isinstance(prompt, str) or not prompt or not isinstance(intermediates, list) or not intermediates:
            raise ValueError(f"item {index} has no prompt or no intermediates")
        ids = encode(prompt)
        hidden = capture(model, ids, layers)
        for layer in layers:
            rows[layer].append(hidden[layer][-1].detach().float().cpu())
        forms.append([single_token_ids(tokenizer, str(x)) for x in intermediates])
    # Each item compares only ITS OWN intermediates' tokens against the vocabulary: `[items, m, chunk]`, m the most
    # single-token forms any item has (a handful), padded with that item's first id.
    own = [sorted({t for ts in f for t in ts}) for f in forms]
    width = max((len(o) for o in own), default=0)
    best = {kind: [[miss for _ in f] for f in forms] for kind in ("jacobian", "logit")}
    if width == 0:
        return best
    index = torch.tensor([o + [o[0] if o else 0] * (width - len(o)) for o in own], dtype=torch.long,
                         device=W_U.device)  # [items, m]
    chunk_rows = int(getattr(jlens_lens, "CHUNK_ROWS", 8192))
    with torch.no_grad():
        for layer in layers:
            h = torch.stack(rows[layer])  # [items, d]
            for kind in ("jacobian", "logit"):
                J = matrices(layer) if kind == "jacobian" else None
                x = jlens_lens.apply_norm(norm, jlens_lens.transport(kind, h, J)).to(W_U.device, torch.float32)
                # Two passes over the same chunked product: the targets are read FROM it, so a token never ranks
                # below itself through a rounding difference between two kernels.
                target = torch.zeros(index.shape, dtype=torch.float32, device=W_U.device)
                for start in range(0, n_vocab, chunk_rows):
                    logits = x @ W_U[start:start + chunk_rows].to(torch.float32).T  # [items, C]
                    inside = (index >= start) & (index < start + logits.shape[1])
                    local = (index - start).clamp(0, logits.shape[1] - 1)
                    target = torch.where(inside, torch.gather(logits, 1, local), target)
                above = torch.zeros_like(index)
                for start in range(0, n_vocab, chunk_rows):
                    logits = x @ W_U[start:start + chunk_rows].to(torch.float32).T
                    above += (logits.unsqueeze(1) > target.unsqueeze(2)).sum(-1)
                ranks = (above + 1).cpu()
                for i, item_forms in enumerate(forms):
                    col = {t: c for c, t in enumerate(own[i])}
                    for j, token_ids in enumerate(item_forms):
                        for t in token_ids:
                            r = int(ranks[i, col[t]])
                            if r < best[kind][i][j]:
                                best[kind][i][j] = r
    return best


def check_acceptance(model: Any, tokenizer: Any, rule: dict[str, Any] | None, layers: Sequence[int],
                     matrices: Callable[[int], torch.Tensor], encode: Callable[[str], list[int]], *,
                     model_name: str | None = None, directory: Path | None = None) -> Any:
    """The ACCEPTANCE class: `pass` iff the lens's pass@k beats the logit lens's strictly; `not_run` without a rule
    or a verified set (which refuses the mount)."""
    from miserver.services.jlens_validation import Check

    if not isinstance(rule, dict) or rule.get("rule") != RULE:
        return Check("ACCEPTANCE", "not_run", {"reason": "no_acceptance_rule"}, model=model_name)
    name, k = str(rule.get("set") or "multihop"), int(rule.get("k") or 10)
    if name not in LAST_TOKEN_SETS:
        return Check("ACCEPTANCE", "not_run", {"reason": "read_position_unsupported", "set": name},
                     model=model_name)
    items, why = load_set(name, directory)
    if items is None:
        return Check("ACCEPTANCE", "not_run", {"reason": why, "set": name}, model=model_name)
    scan = sorted(int(x) for x in layers)
    if not scan:
        return Check("ACCEPTANCE", "fail", {"reason": "no_fitted_layers"}, model=model_name)
    ranks = item_ranks(model, tokenizer, items, scan, matrices, encode)
    lens, logit = pass_at_k(ranks["jacobian"], k), pass_at_k(ranks["logit"], k)
    passed = lens > logit
    detail = {"rule": RULE, "set": name, "k": k, "items": len(items), "layers": scan,
              f"jlens_pass_at_{k}": lens, f"logit_pass_at_{k}": logit, "passed": passed,
              "eval_sets_commit": rule.get("eval_sets_commit")}
    if not passed:
        detail["reason"] = "not_above_logit_lens"
    return Check("ACCEPTANCE", "pass" if passed else "fail", detail, model=model_name, case=f"eval:{name}")
