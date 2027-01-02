"""Regenerate miServer's parity baseline from the open gaps (ENH-014 PW0 FR-16, FR-17; train PW1-S-b).

    python -m tests.support.parity.regenerate            print the open gaps (route, side) and the counts
    python -m tests.support.parity.regenerate --write    write baseline.json from the open gaps
    python -m tests.support.parity.regenerate --seal     ALSO write baseline_origin.json and print its pins (PW0 only)

Needs miWorkbench beside this repository (or `$MIWORKBENCH_REPO`) with its MCP dependencies importable: the MCP side
is miWorkbench's deployed relays. A new gap is never baselined silently: each row's `source` must be a sweep row or a
PW0 ruling recorded in the review record (FR-17), and the sealed origin pins (sha256, rows) live in
`tests/unit/test_ui_mcp_parity.py`, so a re-seal is one visible diff of the file and the pins.
"""

from __future__ import annotations

import hashlib
import sys

import pytest

from tests.support.parity import guard as g
from tests.support.parity.exemptions import EXEMPTIONS


def main(argv: list[str]) -> int:
    writes = g.write_routes(g.contract_routes())
    ui = g.ui_routes(g.load_index())
    mp = pytest.MonkeyPatch()
    try:
        _tools, mcp = g.deployed_relays(g.sibling("miWorkbench"), mp)
    finally:
        mp.undo()
    # The same AWAITED overlay the guard applies (`test_ui_mcp_parity_relays.mcp`): a relay shipped ahead of its
    # miWorkbench tool is not a gap to baseline.
    from tests.support import awaited_relays

    mcp = {k: set(v) for k, v in mcp.items()}
    for tool, (method, path, row) in awaited_relays.AWAITED.items():
        if method != "GET":
            mcp.setdefault((method, g.normalise(path)), set()).add(f"awaited {row}: {tool}")
    gaps = sorted(g.open_gaps(writes, ui, mcp, EXEMPTIONS), key=lambda k: (k[1], k[0], k[3]))
    for method, path, _field, side in gaps:
        print(f"{method} {path} side {side}")
    print(f"{len(writes)} write routes, {len(gaps)} open gap side(s)", file=sys.stderr)
    if "--write" in argv or "--seal" in argv:
        old = {r.key(): r for r in g.load_baseline()}
        rows = []
        for key in gaps:
            if key not in old:
                print(f"NEW GAP without a reconciled source: {key}; add the row by hand with its sweep row or ruling",
                      file=sys.stderr)
                return 1
            rows.append(old[key])
        g.BASELINE_PATH.write_text(g.baseline_text(rows), encoding="utf-8")
        if "--seal" in argv:
            text = g.baseline_text(rows)
            g.ORIGIN_PATH.write_text(text, encoding="utf-8")
            print(f'ORIGIN_SHA256 = "{hashlib.sha256(text.encode()).hexdigest()}"\nORIGIN_ROWS = {len(rows)}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
