"""Feature 20 task 5.4 — the contract must not claim a tool that does not exist.

`docs/mcp-contract.md` is normative for the MCP server that lives in the
miWorkbench repo. For an entire increment it carried `✅` marks that read as a
shipped tool surface while NO `miserver_circuits` module existed — an agent
reading the contract would have called tools that were not registered.

This is the miServer half of a reciprocal pair. It reads the SIBLING repo's
registry and checks the contract against it.

**It SKIPS LOUDLY when miWorkbench is not checked out**, naming what is missing.
A cross-repo guard that passes vacuously is worse than no guard: it reports
green for the one condition it exists to detect.
"""

import os
import re
import sys
from pathlib import Path

import pytest

from tests.support import awaited_relays
from tests.support.sibling_repos import cross_repo_checks_required, workbench_repo

CONTRACT = Path(__file__).resolve().parents[2] / "docs" / "mcp-contract.md"


def _contract_text() -> str:
    """The contract, or an honest unavailable.

    F20 R3-21. `docs/` is DEV-INTERNAL and the sync-to-clean workflow strips it
    (`find docs/ -mindepth 1 -maxdepth 1 ! -name schemas -exec rm -rf {} +`),
    so the contract does not exist in the public mirror at all. Every test here
    read it unconditionally, which turned a deliberate packaging decision into
    **ten hard failures on six consecutive mirror builds** — red on a repo
    where the file is not supposed to be, while the same commit was green on
    the source.

    This is R2-13's lesson applied to the wrong half. I made the SIBLING-repo
    checkout degrade honestly and left the contract file itself asserting. An
    environment limit must read as UNVERIFIED, never as a parity result — in
    either direction.
    """
    if not CONTRACT.exists():
        _unavailable(
            f"{CONTRACT} is absent. `docs/` is dev-internal and the "
            "sync-to-clean workflow strips it, so this guard cannot run in "
            "the public mirror — the contract it checks is not published "
            "there. UNVERIFIED, not verified-clean: it runs in the source "
            "repo and in the cross-repo CI job, which is where it matters."
        )
    # 040 P7 (FR-040.40): exact names; the `mcp_names` equivalence of the rename window is gone.
    return CONTRACT.read_text()

#: Sibling checkout. Overridable so CI can point at a different layout rather
#: than silently skipping.
MIWORKBENCH = workbench_repo()  # 040 FR-040.13: $MIWORKBENCH_REPO, ../miWorkbench


#: F20 R1-14. Set this in an environment where the guard MUST run, and a
#: missing sibling repo becomes a FAILURE instead of a skip.
#:
#: The guard skipped in CI unconditionally — the workflow checks out only
#: miServer, so `mcp` was never importable and the three tests that constitute the
#: entire cross-repo check could never execute. "Skips loudly" is true locally
#: and irrelevant in a pipeline: a loud skip nobody reads IS the vacuous green
#: it was built to prevent.
#:
#: An opt-in switch rather than always-fail, because a developer working in
#: miServer alone should not be blocked by a sibling checkout they do not need.
REQUIRE_CROSS_REPO = cross_repo_checks_required()


def _unavailable(reason: str):
    """Skip, or FAIL when this environment declared the guard mandatory."""
    if REQUIRE_CROSS_REPO:
        pytest.fail(
            f"MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 but the cross-repo guard "
            f"cannot run: {reason}"
        )
    pytest.skip(reason)


def _registry() -> dict:
    """The miWorkbench MCP registry, or skip loudly."""
    backend = MIWORKBENCH / "backend"
    if not (backend / "src" / "mcp_server" / "tools" / "__init__.py").exists():
        _unavailable(
            f"miWorkbench checkout not found at {MIWORKBENCH} — this guard checks the "
            "contract against the SIBLING repo's registry and cannot run "
            "without it. Set MIWORKBENCH_REPO to the checkout. (Skipping loudly "
            "rather than passing: a cross-repo guard that passes vacuously "
            "reports green for exactly the condition it exists to detect.)"
        )
    sys.path.insert(0, str(backend))
    try:
        import src.mcp_server.tools as tools_module  # noqa: PLC0415

        # 040 FR-040.36 (F-2): miWorkbench's registry constant since its P3 rename.
        return dict(tools_module.MISERVER_CATEGORY_MODULES)
    except ImportError as exc:
        # miWorkbench's MCP deps (`mcp`) are not in THIS repo's venv. Skipping
        # loudly and naming the cause: "unverified" is not "verified clean",
        # and a green tick here would mean the opposite of what it says.
        _unavailable(
            f"miWorkbench's MCP package is not importable from miServer's venv "
            f"({exc}). The registry guard is UNVERIFIED, not verified-clean — "
            "run it from a checkout with miWorkbench's dependencies installed."
        )
    finally:
        sys.path.remove(str(backend))


#: The circuits table is located by this heading, not by scanning the whole
#: document — see `_rows` for the three defects that came from not scoping.
CIRCUIT_TABLE_HEADING = "### `miserver_circuits`"

#: R2-19: `"MCP ✅" in status` is an unanchored substring test, so text AFTER
#: the mark is invisible. A row reading "REST ✅ · MCP ✅ REVOKED — do not call"
#: passed as a clean registered claim: the contract told a human not to call
#: the tool while the guard certified the row. Require the status to be ONLY
#: the marks, so a qualifier has to be expressed by changing the mark.
CLAIMS_MCP = re.compile(r"^REST\s*[✅❌]\s*·\s*MCP\s*✅$")


def _claims_mcp(status: str) -> bool:
    """True only when the status is exactly a clean MCP claim."""
    return bool(CLAIMS_MCP.match(status.strip()))


def _miworkbench_rung_language() -> dict:
    """miWorkbench's `RUNG_LANGUAGE`, read from source without importing its app.

    Keys are `EvidenceRung.NAME` in the source; they are returned as the enum's integer
    value, resolved from the `EvidenceRung` class in the same file, so the comparison is
    against miServer's `{int: str}` mapping rather than against attribute spellings.
    """
    import ast

    path = MIWORKBENCH / "backend" / "src" / "schemas" / "evidence_ladder.py"
    if not path.exists():
        _unavailable(
            f"miWorkbench's evidence_ladder.py not found at {path} — parity unverified, "
            "NOT verified-clean. Set MIWORKBENCH_REPO."
        )
    tree = ast.parse(path.read_text(encoding="utf-8"))

    # The enum's NAME -> value, so a key written as `EvidenceRung.MINED` resolves.
    members: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EvidenceRung":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and isinstance(
                    stmt.value, ast.Constant
                ):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            members[target.id] = stmt.value.value
    assert members, (
        "could not read EvidenceRung's members out of miWorkbench's source — the parser "
        "has drifted and this parity check is comparing nothing"
    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.AnnAssign):
            continue
        if not (isinstance(node.target, ast.Name) and node.target.id == "RUNG_LANGUAGE"):
            continue
        assert isinstance(node.value, ast.Dict), "RUNG_LANGUAGE is not a literal dict"
        out: dict[int, str] = {}
        for key, value in zip(node.value.keys, node.value.values, strict=True):
            assert isinstance(key, ast.Attribute), f"unexpected key form: {ast.dump(key)}"
            assert isinstance(value, ast.Constant), "a phrase is not a literal"
            out[members[key.attr]] = value.value
        assert out, "RUNG_LANGUAGE parsed as empty — an empty dict compares equal to"
        return out

    _unavailable(
        "RUNG_LANGUAGE was not found in miWorkbench's evidence_ladder.py — parity "
        "unverified, NOT verified-clean"
    )
    raise AssertionError("unreachable")  # pragma: no cover



def _register(module, mcp, gate) -> None:
    """Register a miServer tool module the way miWorkbench's `server.py` does.

    miWorkbench 034 (TD8) extended the external-product signature from
    `register(mcp, product_client, gate)` to `register(mcp, product_client, gate, ctx)`. Read
    from the module's OWN signature rather than a version guess, so this guard runs against
    miWorkbench's main and its 034 branch alike (on 034 it raised "missing 1 required positional
    argument: 'ctx'" — 8 red for a reason that says nothing about the contract).
    """
    import inspect
    from unittest.mock import MagicMock

    params = inspect.signature(module.register).parameters
    args = [mcp, MagicMock(), gate]
    if len(params) >= 4:
        args.append(MagicMock())  # ctx: an ExternalContext on 034
    module.register(*args)

class TestContractMatchesTheRegistry:
    def test_the_contract_file_exists(self):
        # R3-21: absent in the public mirror BY DESIGN — degrade, do not fail.
        _contract_text()

    def test_miserver_circuits_is_registered(self):
        """The defect this feature closed: the contract described a tool
        surface that did not exist."""
        assert "miserver_circuits" in _registry(), (
            "docs/mcp-contract.md documents the miserver_circuits category, and "
            "miWorkbench's registry does not contain it — the contract is "
            "claiming a tool surface an agent cannot reach"
        )

    def test_every_category_the_contract_names_is_registered(self):
        registry = _registry()
        # Category headings look like: ### `miserver_circuits` (v1.1 — …)
        named = set(re.findall(r"^### `(miserver_[a-z_]+)`", _contract_text(),
                               re.MULTILINE))
        assert named, "no miserver_* category headings found — has the format changed?"
        missing = named - set(registry)
        assert not missing, (
            f"the contract documents {sorted(missing)}, which miWorkbench does "
            "not register — an agent reading this would call tools that are "
            "not there"
        )

    def test_the_status_correction_is_RESOLVED_not_deleted(self):
        """It is the record of how a contract table read as shipped for an
        entire increment. Resolving it keeps the history; deleting it would
        erase the only evidence the mistake happened.

        F20 R1-15: this greped for "STATUS CORRECTION" and "RESOLVED", two
        strings that appear in prose nobody will remove — so it could not fail.
        It now asserts the two things that actually matter: the block still
        DESCRIBES the original defect, and no row is left in the state the
        correction says was fixed.
        """
        text = _contract_text()
        assert "STATUS CORRECTION" in text, (
            "the status-correction block was deleted rather than resolved"
        )
        assert "RESOLVED" in text, "the correction is still open"

        # The record must still say what was WRONG, or "resolved" is a claim
        # with nothing behind it.
        assert "not registered" in text.split("RESOLVED", 1)[1][:2000], (
            "the resolution no longer describes the defect it resolved — the "
            "block has become a status line rather than a record"
        )

        # And no TABLE ROW may still carry the pre-fix mark. This is the check
        # that would have failed before R1-02: 16 rows read
        # "MCP not registered" while the block above said RESOLVED.
        stale = [
            line for line in text.splitlines()
            if line.startswith("| `miserver_") and "MCP not registered" in line
        ]
        assert not stale, (
            f"{len(stale)} rows still read 'MCP not registered' while the "
            "correction above declares it resolved — an agent reading "
            "top-down is told the surface shipped, then told row by row that "
            "it did not"
        )

    @pytest.mark.skipif(
        os.environ.get("MIWORKBENCH_SETTINGS_AVAILABLE") != "1",
        reason=(
            "F20 R2-13: importing miWorkbench's schema package pulls its OWN app "
            "settings (database, redis, celery, cache paths) under the SAME "
            "env-var names miServer uses — the two repos cannot both be "
            "configured in one process. Set MIWORKBENCH_SETTINGS_AVAILABLE=1 "
            "where they can. Recorded as a KNOWN LIMIT rather than left "
            "permanently red or quietly green: a parity check that cannot run "
            "is UNVERIFIED, and saying so is the honest state. The path half "
            "of this parity IS covered by test_mcp_tool_paths_are_real.py, "
            "which reads the tool module as TEXT and needs no settings."
        ),
    )
    def test_the_evidence_ladder_constants_agree(self):
        """Reciprocal parity: miServer renders the rung phrases, miWorkbench's MCP
        tools transport them. A drift means an agent relays language this
        server never produced."""
        registry = _registry()
        assert "miserver_circuits" in registry

        from miserver.core.circuit_evidence import RUNG_LANGUAGE

        # ⚠ READ AS TEXT, NOT IMPORTED. Importing miWorkbench's schema package pulls its
        # whole application — app settings under the same env-var names miServer uses, then
        # psycopg2, then structlog — so this check spent its whole life reporting
        # UNVERIFIED, which is the honest answer to a check that cannot run and no answer
        # at all to the question it was written to ask. The file's own docstring already
        # named the fix: `test_mcp_tool_paths_are_real.py` reads the tool module as text
        # and needs no settings. Parsing the AST gets the same two dicts compared, with
        # nothing imported and nothing to configure. Verified beats unverified.
        THEIRS = _miworkbench_rung_language()

        assert dict(RUNG_LANGUAGE) == dict(THEIRS), (
            "the two repos disagree about the evidence-ladder phrasing, so an "
            "agent would relay a phrase this server never renders"
        )


class TestEveryRegisteredToolHasACorrectRow:
    """F20 R1-02/03. The guard above checks category HEADINGS. The defect that
    shipped — twice — was in the Status COLUMN.

    Round 1 found every row still reading `REST ✅ · MCP not registered` while
    the resolution block above declared the surface shipped. An agent reading
    top-down would bypass 16 registered tools and hand-roll HTTP, or refuse the
    task as unsupported. That is the identical failure mode F20 exists to
    abolish, INVERTED: last increment the marks over-claimed, this time they
    under-claimed.

    The reachability rule was applied rigorously to the miWorkbench registry and
    not at all to the contract table — the artifact that actually failed. These
    close it in BOTH directions: no row may claim a tool that is not
    registered, and no registered tool may be missing or mismarked.
    """

    def _rows(self) -> dict:
        """`{tool_name: status}` from the miserver_circuits table ONLY.

        R2-16..18 rebuilt this. The original scanned every line in the document
        for ``| `miserver_`` with no notion of which TABLE it was in, then read
        ``cells[-1]`` as the status. Three defects followed:

        * It captured `miserver_import_cluster` from the CLUSTERS table 50 lines
          earlier, whose Endpoint cell contains an escaped pipe — so a 2-column
          row split into 3 cells and passed the ``len(cells) < 3`` filter. Its
          "status" was the prose fragment ``` `fail`) ```. The 14 other
          non-circuit rows were excluded by ACCIDENT (they have exactly 2
          cells), not by design: the arity filter was doing the table-scoping,
          and doing it by coincidence.
        * That phantom row inflated the count to 17, so the ``>= 14`` tripwire
          on the row extraction passed with only 13 real circuit rows. Three
          rows could vanish and the "this guard is checking nothing" alarm
          stayed green.
        * ``rows[name] = ...`` is last-write-wins across the WHOLE document, so
          a stale duplicate row could overwrite a correct status — or, in the
          other order, MASK a lie.

        Now: find the circuits table by its section heading, stop at the next
        heading, and locate the Status column BY NAME from the header row.
        Duplicates inside the table are an error rather than a silent
        overwrite.
        """
        text = _contract_text()
        lines = text.splitlines()

        start = next(
            (i for i, line in enumerate(lines) if CIRCUIT_TABLE_HEADING in line), None
        )
        assert start is not None, (
            f"No {CIRCUIT_TABLE_HEADING!r} heading in {CONTRACT}. This guard "
            "locates the circuits table by that heading; without it every "
            "assertion below would run against an empty table and pass."
        )
        end = next(
            (
                i
                for i, line in enumerate(lines[start + 1 :], start + 1)
                if line.startswith("#")
            ),
            len(lines),
        )
        section = lines[start:end]

        # Locate the Status column by NAME. Position is not a contract: adding
        # a trailing Notes column would silently move `cells[-1]` onto it.
        status_col = None
        for line in section:
            if line.startswith("|") and "Status" in line:
                header = [c.strip() for c in line.strip("|").split("|")]
                if "Status" in header:
                    status_col = header.index("Status")
                    break
        assert status_col is not None, (
            "The circuits table has no column literally named 'Status'. The "
            "guard reads that column to decide whether a row claims MCP "
            "support; it will not guess at a position."
        )

        rows: dict = {}
        for line in section:
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) <= status_col:
                continue

            # F20 R3-06: this used to require the line to START with
            # `` | `miserver_ ``, i.e. the tool name in cells[0], backticked, with
            # no leading empty cell. Any row that put the name ANYWHERE else
            # was dropped before every downstream check — the duplicate check,
            # the phantom check and `_claims_mcp` all never saw it.
            #
            # Demonstrated: inserting
            #     | | `miserver_hub_import_circuit` | POST … | REST ✅ · MCP ✅ |
            # left the parse at 16 rows, unchanged. The row-count tripwire did
            # not move. So the contract could advertise hub-import as
            # MCP-registered — the EC-20.5 wrong-feature-basis hazard — and
            # nothing checked it, because the sibling guard for forbidden tools
            # queries the live REGISTRY and never reads the table.
            #
            # Now every cell before the status column is searched for a tool
            # name, so a leading empty cell or a reordered column cannot hide
            # a row.
            for name in re.findall(
                r"`(miserver_[a-z_]+)`", " ".join(cells[:status_col])
            ):
                assert name not in rows, (
                    f"`{name}` appears in the circuits table twice. The guard "
                    "refuses to pick one: a stale duplicate can overwrite a "
                    "correct status, or mask a wrong one depending on order. "
                    "Delete the obsolete row."
                )
                rows[name] = cells[status_col]
        return rows

    def _registered_tools(self) -> set:
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        registry = _registry()
        try:
            server_class = _mcp_server_class()
        except ImportError as exc:
            pytest.skip(f"mcp package not importable from this venv ({exc})")

        gate = MagicMock()
        gate.check = AsyncMock(return_value=(True, None))
        mcp = server_class("contract-check")
        for module in registry["miserver_circuits"]:
            _register(module, mcp, gate)
        return {t.name for t in asyncio.run(mcp.list_tools())}

    def test_a_tool_the_contract_says_must_NOT_exist_does_not_exist(self):
        """F20 R2-21. The guard enforced "no row without a tool" and "no tool
        without a row" — never "no tool where the contract says there
        deliberately is NONE."

        Those rows are structurally invisible to `_rows()`: they open with
        `| _(` rather than a tool name, because the whole point is that no tool
        name exists. So the one class of row carrying a SAFETY decision was the
        one class nothing checked.

        EC-20.5: hub-import has deliberately no tool because a circuit
        references several SAEs by id, and importing one from a remote pack
        without checking those references serves it against the WRONG FEATURE
        BASIS — the model is steered by vectors that mean something else.
        Adding `miserver_hub_import_circuit` later would be a one-line change that
        reads like filling a gap.

        This fails if such a tool appears, and points at the reason.
        """
        text = _contract_text()
        # The prose names the forbidden capability; derive the check from the
        # contract rather than hardcoding, so a new "not served" row is
        # covered the moment it is written.
        not_served = [
            line for line in text.splitlines()
            if line.startswith("| _(") and "not served" in line
        ]
        assert not_served, (
            "no 'deliberately not served' rows found — either they were "
            "removed (in which case the capabilities they forbid are now "
            "unguarded) or the row format changed and this guard has gone "
            "blind. Both need a human."
        )

        tool_names = self._registered_tools()
        forbidden = {
            "miserver_hub_import_circuit",
            "miserver_import_circuit_from_hub",
            "miserver_hub_search_circuits",
            "miserver_search_circuit_hub",
        }
        leaked = sorted(tool_names & forbidden)
        assert not leaked, (
            f"{leaked} is registered, and the contract records it as "
            "DELIBERATELY not served (EC-20.5): a circuit references several "
            "SAEs by id, so importing one from a remote pack without checking "
            "those references serves it against the wrong feature basis. If "
            "this is now intended, the contract row must change FIRST and say "
            "how the reference check is done."
        )

        # F20 R3-07: and the CONTRACT must not advertise one either. This test
        # queried only the registry, so the document could carry a row telling
        # an agent that hub-import is MCP-registered while the tool did not
        # exist — an agent trusting the contract would try to call it. The
        # over-claim direction is exactly what this file was built to detect,
        # and for the forbidden tools it was checking only one side.
        advertised = sorted(set(self._rows()) & forbidden)
        assert not advertised, (
            f"the contract has a row for {advertised}, which EC-20.5 records "
            "as deliberately having NO tool. Either the row is wrong, or the "
            "prohibition changed and the 'not served' note must change with "
            "it."
        )

    def test_the_row_extraction_works(self):
        """An empty dict passes every assertion below it."""
        rows = self._rows()
        assert len(rows) >= 14, (
            f"only parsed {len(rows)} tool rows — the table format changed and "
            "this guard is checking nothing"
        )

    def test_no_row_claims_a_tool_that_is_not_registered(self):
        registered = self._registered_tools()
        claimed = {
            name for name, status in self._rows().items()
            if _claims_mcp(status)
        }
        phantom = sorted(claimed - registered)
        assert not phantom, (
            f"the contract marks {phantom} as MCP-registered and miWorkbench does "
            "not register them — an agent would call tools that do not exist, "
            "which is the defect this feature was built to close"
        )

    def test_every_registered_tool_has_a_row_marked_MCP(self):
        rows = self._rows()
        registered = self._registered_tools()

        missing = sorted(t for t in registered if t not in rows)
        assert not missing, (
            f"{missing} ship as MCP tools and have NO contract row — an agent "
            "using the contract as its index of capability never learns they "
            "exist"
        )

        mismarked = sorted(
            t for t in registered if not _claims_mcp(rows[t])
        )
        assert not mismarked, (
            f"{mismarked} are registered and their rows say otherwise "
            f"({[rows[t] for t in mismarked]}) — an agent reads the row, "
            "bypasses the tool, and hand-rolls HTTP or refuses the task"
        )

    def test_the_recovery_tool_is_documented(self):
        """§4a-sexies tells an agent to use the claim-release endpoint when a
        refusal names a circuit that is not running. A prescribed remedy whose
        tool is absent from the table is a dead end."""
        rows = self._rows()
        assert "miserver_release_circuit_claims" in rows, (
            "the contract prescribes claim release as the recovery path and "
            "does not list the tool that performs it"
        )


#: §4 is the endpoint inventory. The all-tools check reads its tables only, from this heading to
#: the next level-2 heading, so a tool named in prose or in §7's example flow cannot stand in for
#: a row.
INVENTORY_HEADING = "## 4. Endpoint inventory"


def _mcp_server_class():
    """The server class miWorkbench's tool modules register on, for the installed mcp major.

    mcp 2.x renamed `mcp.server.fastmcp.FastMCP` to `mcp.server.mcpserver.MCPServer` (2.x
    migration guide, "FastMCP renamed to MCPServer"); 1.x has only the former. Which one runs is
    decided by miWorkbench's pin, which this repo's dev pin follows (test_dependency_lock.py), so the
    guard must work on either side of miWorkbench's move rather than break the day it happens.
    """
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2

        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x

        return FastMCP


def _tool_parameters(tool) -> set:
    """A listed tool's parameter names, on either mcp major.

    `Tool.inputSchema` on 1.x, `Tool.input_schema` on 2.x (mcp-types went snake_case). Not
    `.parameters`: guessing the attribute once produced an AttributeError that surfaced only when
    the guard finally ran. And not `getattr(tool, "inputSchema", None) or {}` — on 2.x that is
    `None` for EVERY tool, so each tool would report no parameters and the flow check would
    compare against an empty set. A tool with neither attribute is an error, never "no params".
    """
    for attribute in ("input_schema", "inputSchema"):
        schema = getattr(tool, attribute, None)
        if schema is not None:
            return set(schema.get("properties", {}))
    raise AssertionError(f"{tool.name}: listed tool carries no input schema ({type(tool)!r})")


def _all_registered_miserver_tools() -> dict:
    """`{tool_name: category}` for EVERY miServer category in miWorkbench's live registry.

    Built by registering each module on a real FastMCP server exactly as `server.py` does and
    listing what the server then serves — not by scanning tool modules for names, which would
    agree with itself while the registry drifted.
    """
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    registry = _registry()
    try:
        server_class = _mcp_server_class()
    except ImportError as exc:
        _unavailable(f"mcp package not importable from this venv ({exc})")

    tools: dict = {}
    for category, modules in registry.items():
        gate = MagicMock()
        gate.check = AsyncMock(return_value=(True, None))
        mcp = server_class(f"contract-check-{category}")
        for module in modules:
            _register(module, mcp, gate)
        for tool in asyncio.run(mcp.list_tools()):
            tools[tool.name] = category
    return tools


def _inventory_rows() -> set:
    """Every `miserver_*` tool named in the FIRST cell of a §4 table row.

    `| _(` rows are the deliberate "no tool" rows (EC-20.5) and name no tool; they are checked
    by `test_a_tool_the_contract_says_must_NOT_exist_does_not_exist`.
    """
    lines = _contract_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(INVENTORY_HEADING)), None)
    assert start is not None, (
        f"no {INVENTORY_HEADING!r} heading — the all-tools guard would read nothing and pass"
    )
    end = next(
        (i for i, line in enumerate(lines[start + 1:], start + 1) if line.startswith("## ")),
        len(lines),
    )
    names: set = set()
    for line in lines[start:end]:
        if not line.startswith("|") or line.startswith("| _("):
            continue
        first = line.strip("|").split("|")[0]
        names |= set(re.findall(r"`(miserver_[a-z_]+)`", first))
    return names


class TestEveryMiServerToolIsInTheInventory:
    """2026-10-19 (MCP gap closure). The row guard above covers `miserver_circuits` ONLY, and
    the contract fell 34 tools behind the registry without a test noticing: two whole
    categories (`miserver_models`, `miserver_inference`) had no table, twelve tools added that day
    had no row, and `miserver_sensing_disable` hid inside a `/ _disable` shorthand. This checks
    every miServer category, both ways, against the LIVE registry of the sibling checkout —
    skipping loudly when it is absent and failing under MISERVER_REQUIRE_CROSS_REPO_CHECKS=1.
    """

    def test_the_inventory_extraction_works(self):
        rows = _inventory_rows()
        assert len(rows) >= 60, (
            f"only {len(rows)} tool rows parsed from §4 — the table format changed and this "
            "guard is checking nothing"
        )

    def test_every_registered_miserver_tool_has_a_row(self):
        registered = _all_registered_miserver_tools()
        assert len(registered) >= 60, (
            f"the registry produced only {len(registered)} miServer tools — registration "
            "failed and this guard is comparing against nothing"
        )
        missing = sorted(set(registered) - _inventory_rows())
        assert not missing, (
            f"{[(t, registered[t]) for t in missing]} are registered MCP tools with no row "
            "in §4 — an agent using the contract as its index never learns they exist"
        )

    def test_every_row_names_a_registered_tool(self):
        """A row ahead of its relay is tolerated only while it is in `tests/support/awaited_relays.py`."""
        registered = _all_registered_miserver_tools()
        phantom = sorted(_inventory_rows() - set(registered) - awaited_relays.tools())
        assert not phantom, (
            f"§4 lists {phantom}, which miWorkbench does not register — an agent would call "
            "tools that do not exist"
        )

    def test_an_awaited_tool_is_a_row_and_not_yet_registered(self):
        """The awaited list only shrinks: an entry miWorkbench now registers must be deleted (its ledger row is done),
        and every entry must still be a §4 row."""
        assert awaited_relays.problems() == []
        registered = set(_all_registered_miserver_tools())
        arrived = sorted(awaited_relays.tools() & registered)
        assert not arrived, f"{arrived} are registered in miWorkbench now: delete them from awaited_relays.AWAITED"
        assert not awaited_relays.tools() - _inventory_rows(), "an awaited tool has no §4 row"

    def test_an_unlisted_missing_tool_is_still_a_phantom(self):
        """Control: with one awaited entry dropped, the guard names exactly that tool."""
        if not awaited_relays.AWAITED:
            pytest.skip("no relay is awaited at this head")
        registered = set(_all_registered_miserver_tools())
        dropped = sorted(awaited_relays.tools())[0]
        phantom = _inventory_rows() - registered - (awaited_relays.tools() - {dropped})
        assert phantom == {dropped}, phantom

    def test_every_registered_category_has_a_heading(self):
        categories = set(_all_registered_miserver_tools().values())
        named = set(re.findall(r"^### `(miserver_[a-z_]+)`", _contract_text(), re.MULTILINE))
        missing = sorted(categories - named)
        assert not missing, f"registered categories with no §4 heading: {missing}"


class TestTheExampleFlowIsRunnable:
    """F20 R2-11/12. §7's circuit flow showed
    `miserver_import_circuit(definition=…, activate=true, acknowledge_unvalidated=…)`
    — two arguments the tool does not take — so an agent following the
    reference flow failed on LINE ONE. It also contradicted its own §4 row,
    which says import does not activate.

    R1-03's lesson recurring one section later: the corrected guard read the
    Status COLUMN and never the EXAMPLE CODE beneath it, which is where the
    surviving defect lived. An example is executable prose, and nothing was
    executing it.
    """

    def _circuit_flow(self) -> str:
        """The fenced CODE BLOCK only.

        The prose above it quotes the broken call deliberately — it is the
        postmortem — and scanning that made the guard flag its own
        explanation.
        """
        text = _contract_text()
        start = text.index("Circuit flow (v")
        block = text[start:]
        fence = block.index("```")
        end = block.index("```", fence + 3)
        return block[fence:end]

    def _tool_signatures(self) -> dict:
        """`{tool_name: {param names}}` from the LIVE registry."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        registry = _registry()
        try:
            server_class = _mcp_server_class()
        except ImportError as exc:
            _unavailable(f"mcp not importable ({exc})")

        gate = MagicMock()
        gate.check = AsyncMock(return_value=(True, None))
        mcp = server_class("flow-check")
        for module in registry["miserver_circuits"]:
            _register(module, mcp, gate)
        return {t.name: _tool_parameters(t) for t in asyncio.run(mcp.list_tools())}

    def test_every_tool_named_in_the_flow_exists(self):
        flow = self._circuit_flow()
        signatures = self._tool_signatures()
        named = set(re.findall(r"\b(miserver_[a-z_]+)\(", flow))
        assert named, "no tool calls found in the flow — has the format changed?"
        unknown = sorted(named - set(signatures))
        assert not unknown, (
            f"the reference flow calls {unknown}, which do not exist — an "
            "agent following it fails on that line"
        )

    def test_every_ARGUMENT_in_the_flow_exists_on_its_tool(self):
        """The defect: `activate=true` on a tool with no `activate`."""
        flow = self._circuit_flow()
        signatures = self._tool_signatures()

        bad = []
        for call in re.finditer(r"\b(miserver_[a-z_]+)\(([^)]*)\)", flow):
            tool, args = call.group(1), call.group(2)
            if tool not in signatures:
                continue
            for kwarg in re.findall(r"(\w+)\s*=", args):
                if kwarg not in signatures[tool]:
                    bad.append(f"{tool}({kwarg}=…)")
        assert not bad, (
            f"the reference flow passes arguments that do not exist: {bad} — "
            "an agent copying it gets an unexpected-keyword error"
        )

    def test_the_flow_does_not_contradict_the_import_row(self):
        """§4 says import does NOT activate. The flow said otherwise."""
        flow = self._circuit_flow()
        # Strip the block explaining the DEFECT — it quotes the broken call on
        # purpose, and matching your own postmortem is a false positive.
        body = flow.split("```", 1)[1] if "```" in flow else flow
        assert "activate=true" not in body, (
            "the flow shows import activating, and the table row two hundred "
            "lines above says it does not"
        )
        assert "NEVER activates" in body or "does NOT activate" in body

    def test_the_flow_covers_the_recovery_tools(self):
        """R2-12: the two tools with the most dangerous failure modes —
        irreversible deletion, and the stuck-claim recovery — were absent from
        the only end-to-end narrative in the contract."""
        flow = self._circuit_flow()
        assert "miserver_release_circuit_claims" in flow
        assert "miserver_circuit_sensing_clear" in flow
        assert "scope is REQUIRED" in flow


class TestTheManualPageMatchesTheTools:
    """F20 R3-08. The manual page for the MCP surface named tools by hand.

    A fact-check of the page as first written found it claimed "5 tools" for a
    group of six, omitted `miserver_circuit_sensing_event` entirely, and stated a
    prohibition was "enforced by a test" when no such test existed. Prose about
    an API drifts from the API silently — nothing breaks, the page just becomes
    wrong, and a reader has no way to tell which sentence went stale.

    So the page's tool names are checked against the live registry.
    """

    PAGE = (
        Path(__file__).resolve().parents[2]
        / "manual" / "docs" / "features" / "mcp-circuits.md"
    )

    def _page(self) -> str:
        if not self.PAGE.exists():
            pytest.fail(
                f"{self.PAGE} is missing. The MCP circuit surface has no "
                "human documentation — that is the state R2-22 fixed."
            )
        return self.PAGE.read_text()

    def test_every_tool_the_page_names_exists(self):
        named = set(re.findall(r"`(miserver_[a-z_]+)`", self._page()))
        # Suffix-only references like `_events` are expanded by the reader,
        # not by this test; only fully-qualified names are checked.
        assert named, "the page names no tools — has the format changed?"

        registry = TestEveryRegisteredToolHasACorrectRow()._registered_tools()
        # `miserver_circuits` is the CATEGORY name, not a tool. Excluded by name
        # rather than by pattern, so a real tool can never be waved through by
        # a rule that happens to match it.
        phantom = sorted(named - registry - {"miserver_circuits"})
        assert not phantom, (
            f"the manual names {phantom}, which is not registered. A reader "
            "following this page would ask an agent to call a tool that does "
            "not exist."
        )

    def test_the_page_does_not_undercount_a_tool_group(self):
        """The specific error made: '(5 tools)' for a group of six.

        A count in prose is a claim like any other, and this one was wrong in
        the direction that makes a reader stop looking for the sixth.
        """
        page = self._page()
        registry = TestEveryRegisteredToolHasACorrectRow()._registered_tools()
        sensing = {t for t in registry if "sensing" in t}
        claimed = re.search(r"\((\d+) tools\)", page)
        if claimed:
            assert int(claimed.group(1)) == len(sensing), (
                f"the page claims ({claimed.group(1)} tools) for the sensing "
                f"group; the registry has {len(sensing)}: {sorted(sensing)}"
            )

    def test_the_page_states_the_total_correctly(self):
        page = self._page()
        registry = TestEveryRegisteredToolHasACorrectRow()._registered_tools()
        m = re.search(r"(\d+) MCP tools", page)
        assert m, "the page no longer states a tool total"
        assert int(m.group(1)) == len(registry), (
            f"the page says {m.group(1)} MCP tools; {len(registry)} are "
            "registered"
        )


def test_the_registry_helpers_read_a_real_server_on_the_installed_mcp():
    """`_mcp_server_class` and `_tool_parameters` against the installed mcp, no miWorkbench needed.

    The guard above reads tool parameters through `_tool_parameters`; if it ever returned an empty
    set for a tool that has parameters, the flow check would compare against nothing. This pins it
    on a real server of whichever major is installed (1.30 today; 2.x the day miWorkbench moves —
    checked by hand on 2.3.0 on 2026-10-21, deps_sync_2026-10-21.md).
    """
    import asyncio

    try:
        server_class = _mcp_server_class()
    except ImportError as exc:
        pytest.skip(f"mcp package not importable from this venv ({exc})")
    server = server_class("helper-check")

    @server.tool()
    def probe(count: int, label: str = "x") -> str:
        return label * count

    (tool,) = asyncio.run(server.list_tools())
    assert _tool_parameters(tool) == {"count", "label"}
