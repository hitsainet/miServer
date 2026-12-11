"""Write the STAGED direction cases for J-Lens intervention profiles (ENH-016 048 tasks 2.4, 2.4a) to
``tests/fixtures/jlens/jlens-profile-cases.staged.json``.

miWorkbench has not published ``docs/schemas/jlens-handoff-cases.json`` with its ``direction_cases`` (BR-121; 048
FTASKS 0.3 ⏸). Until it does, 048's direction tests read these cases, built in the SHAPE of miWorkbench's unpushed
draft (051 A1, ``d95cb26d6``): per case ``direction_basis``, ``d_model``, ``layers``, ``token_ids``,
``unembedding_rows`` (every piece id named), ``lens`` (``{layer: J_L}``, a seeded NON-identity matrix, so a pull-back
and the unembedding row of one token differ far below 0.9999), and ``expected.vectors`` (the handoff encoding) and
``expected.values``. When the vendored file lands, the byte-identity pin replaces this file and the tests read its
``direction_cases``.

The expected values are computed HERE in float64 NumPy from the basis definitions' text (x-direction-bases), never by
``miserver.services.jlens_directions``: a case the module wrote for itself would agree by construction.

Run: ``python -m tests.support.make_jlens_profile_cases`` (deterministic; the seeds are in the case list).
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "jlens" / "jlens-profile-cases.staged.json"
D_MODEL = 8
VOCAB = 32

#: (name, seed, basis, layers, token piece ids)
CASES = [
    ("unembedding_single_piece", 21, "unembedding_row_mean_unit", [2, 5], [7]),
    ("unembedding_multi_piece", 22, "unembedding_row_mean_unit", [3], [4, 19, 26]),
    ("pullback_two_layers_multi_piece", 23, "jacobian_pullback", [2, 5], [3, 11]),
    ("pullback_one_layer", 24, "jacobian_pullback", [6], [9]),
]


def encode(v: np.ndarray) -> dict:
    raw = v.astype("<f4").tobytes()
    return {"dtype": "float32", "byteorder": "little", "shape": [int(v.shape[0])],
            "data_b64": base64.b64encode(raw).decode("ascii"), "sha256": hashlib.sha256(raw).hexdigest()}


def build() -> dict:
    cases = []
    for name, seed, basis, layers, ids in CASES:
        rng = np.random.default_rng(seed)
        rows = {i: rng.standard_normal(D_MODEL).astype(np.float32) for i in ids}
        m = np.mean([rows[i].astype(np.float64) for i in ids], axis=0)
        case = {"name": name, "direction_basis": basis, "d_model": D_MODEL, "layers": layers, "token_ids": ids,
                "unembedding_rows": {str(i): [float(x) for x in rows[i]] for i in ids}}
        if basis == "unembedding_row_mean_unit":
            values = [m / np.linalg.norm(m)]
        else:
            lens = {L: (np.eye(D_MODEL) + 0.6 * rng.standard_normal((D_MODEL, D_MODEL))).astype(np.float32)
                    for L in layers}
            case["lens"] = {str(L): [[float(x) for x in row] for row in lens[L]] for L in layers}
            values = []
            for L in layers:
                v = lens[L].astype(np.float64).T @ m
                values.append(v / np.linalg.norm(v))
        case["expected"] = {"vectors": [encode(v) for v in values], "values": [[float(x) for x in v] for v in values]}
        cases.append(case)
    return {
        "staged": True,
        "note": "STAGED by miServer 048 until miWorkbench publishes jlens-handoff-cases.json direction_cases (BR-121). "
                "Regenerate with python -m tests.support.make_jlens_profile_cases.",
        "golden_relative_tolerance": 1e-05,
        "golden_absolute_floor": 1e-05,
        "d_model": D_MODEL,
        "vocab": VOCAB,
        "direction_cases": cases,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(OUT)
