"""miServer routes documented in `docs/mcp-contract.md` §4 AHEAD of the miWorkbench relay that will call them.

A feature's miServer half ships first (the suite's push ledger orders it so); its `miserver_*` relays land in miWorkbench
in the paired ledger row. Until then three cross-repo guards would be red for exactly these tools and routes, and a red
cross-repo job skips the image build, so the miServer half would deploy nothing. Each entry names the ONE tool, the
ONE route it relays to, and the ledger row whose miWorkbench push closes it.

The list may only shrink. `tests/unit/test_mcp_contract_consistency.py`, `tests/unit/test_mcp_tool_paths_are_real.py`
and `tests/unit/test_ui_mcp_parity_relays.py` each fail when an entry here is already registered / called in
miWorkbench (delete it then), and each keeps failing for a missing tool or route that is NOT listed here.
"""

from __future__ import annotations

import re

#: tool -> (METHOD, path as §4 writes it, ledger row that closes it)
AWAITED: dict[str, tuple[str, str, str]] = {
    # Empty since ledger rows 047-2 and 048-2 (miWorkbench registers the fifteen J-Lens watchlist and
    # intervention-profile relays). A future feature whose miServer half ships first adds its entries here.
}

_LEDGER_ROW = re.compile(r"\d{3}-\d+")


def _normalise(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path.split("?")[0]).rstrip("/") or "/"


def tools() -> set[str]:
    return set(AWAITED)


def routes() -> set[tuple[str, str]]:
    """(METHOD, path with parameters as `{}`)."""
    return {(m, _normalise(p)) for m, p, _ in AWAITED.values()}


def problems() -> list[str]:
    """Shape rules: a `miserver_` tool, an HTTP method, an `/api/` path and a ledger row on every entry."""
    out = []
    for tool, (method, path, row) in AWAITED.items():
        if not tool.startswith("miserver_") or method not in {"GET", "POST", "PUT", "PATCH", "DELETE"} \
                or not path.startswith("/api/") or not _LEDGER_ROW.fullmatch(row):
            out.append(f"{tool}: {(method, path, row)}")
    return out
