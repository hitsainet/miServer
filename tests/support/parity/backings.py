"""The exemption backings, checked by behaviour (ENH-014 PW0 FPRD Q-B2 (a), FR-12 to FR-15; miServer's share).

* `check_operator_only` (unit job): the live app over a private SQLite database, the agent header and the recorded
  body; the recorded status and code; the named service a recorder never called; every table's rows unchanged
  (content, not only counts).
* `check_covered` (unit job): both routes driven as the operator with the named service function (a module function,
  or one method of the object a FastAPI dependency returns) replaced by a recorder; one call each, equal arguments.
* `check_internal` (cross-repo jobs): the caller's own code in the sibling checkout, by AST, never a text search, and
  for a relay the deployed route walker.
* `check_decision`: a dated row of the PADR's "Parity decisions" table naming the route (no record uses it yet).

The INTERNAL half is STANDARD LIBRARY ONLY: the cross-repo jobs import this module without miServer's dependencies.
The two driven halves import FastAPI, httpx and SQLAlchemy inside their functions.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from tests.support.parity.guard import AGENT_HEADER, Exemption, Route, normalise

VERBS = {"get", "post", "put", "patch", "delete"}


# ── shared ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _resolve(spec: str) -> tuple[Any, str]:
    """`module:attr` or `module:Class.method` → (owner, attribute name)."""
    module_name, _, attr = spec.partition(":")
    owner: Any = importlib.import_module(module_name)
    *path, name = attr.split(".")
    for part in path:
        owner = getattr(owner, part)
    if not hasattr(owner, name):
        raise AssertionError(f"{spec}: {owner!r} has no {name!r}")
    return owner, name


def _plain(value: Any) -> Any:
    """A call argument as comparable data: lists and tuples alike, mappings sorted, a pydantic model by its dump;
    anything else (a session, a request) None, so only what is not data is dropped (PW1-S-b review)."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump) and type(value).__module__.split(".")[0] not in ("unittest",):
        return ("model", type(value).__name__, _plain(dump()))
    if isinstance(value, (list, tuple)):
        return tuple(_plain(v) for v in value)
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _plain(v)) for k, v in value.items()))
    return None


def _call_shape(call: Any) -> tuple[Any, Any]:
    args, kwargs = call
    return tuple(_plain(a) for a in args), tuple(sorted((k, _plain(v)) for k, v in kwargs.items()))


async def _row_counts(factory: Any) -> dict[str, str]:
    """Every table's CONTENT, as a digest of its rows in a fixed order (PW1-S-b review: a count alone misses an UPDATE
    that changes no count, or a delete paired with an insert)."""
    import hashlib

    from sqlalchemy import select

    from miserver.db.base import Base

    out: dict[str, str] = {}
    async with factory() as session:
        for table in Base.metadata.sorted_tables:
            rows = (await session.execute(select(table))).all()
            text = "\n".join(sorted(repr(tuple(r)) for r in rows))
            out[table.name] = f"{len(rows)}:{hashlib.sha256(text.encode()).hexdigest()}"
    return out


def _client(app: Any) -> Any:
    import httpx

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                             base_url="http://test")


def _app(factory: Any) -> Any:
    from miserver.api.dependencies import get_db
    from miserver.main import create_app

    app = create_app()

    async def _db() -> Any:
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db] = _db
    return app


async def _send(client: Any, method: str, drive: Mapping[str, Any], headers: Optional[dict[str, str]] = None) -> Any:
    kwargs: dict[str, Any] = {"headers": headers or {}}
    if "json" in drive:
        kwargs["json"] = drive["json"]
    return await client.request(drive.get("method", method), drive["path"], **kwargs)


async def _seed(factory: Any, rows: Any) -> set[str]:
    """Rows to put in the private database before the drive (`[("module:Model", {column: value})]`; the value
    `"@now"` is the current time), so "no row changed" has something to protect: a refused save must leave an existing
    row as it was, and a refused clear must leave it present (PW1-S-b review)."""
    from datetime import UTC, datetime

    tables: set[str] = set()
    if not rows:
        return tables
    async with factory() as session:
        for spec, values in rows:
            owner, name = _resolve(spec)
            model = getattr(owner, name)
            session.add(model(**{k: datetime.now(UTC) if v == "@now" else v for k, v in values.items()}))
            tables.add(model.__tablename__)
        await session.commit()
    return tables


# ── FR-12: OPERATOR_ONLY ─────────────────────────────────────────────────────────────────────────────────────────

async def check_operator_only(e: Exemption, factory: Any, monkeypatch: Any) -> list[str]:
    """Drive the route as an agent; require the refusal, the service untouched and no row changed."""
    from unittest.mock import AsyncMock, MagicMock

    b = e.backing
    owner, name = _resolve(b["service"])
    real = getattr(owner, name)
    recorder: Any = AsyncMock() if inspect.iscoroutinefunction(real) else MagicMock()
    monkeypatch.setattr(owner, name, recorder)
    seeded = await _seed(factory, b.get("seed") or ())
    app = _app(factory)
    before = await _row_counts(factory)
    empty = sorted(name for name in seeded if before.get(name, "0:").startswith("0:"))
    async with _client(app) as client:
        r = await _send(client, e.method, b["drive"], {AGENT_HEADER: "agent:parity-guard"})
    problems = []
    where = f"{e.method} {e.path}"
    if empty:
        problems.append(f"{where}: the record's seed did not land in {empty}, so 'no row changed' protects nothing")
    if r.status_code != b["status"]:
        problems.append(f"{where}: an agent's call answered {r.status_code}, not {b['status']}: {r.text[:300]}")
    else:
        body = r.json()
        code = (body.get("error") or {}).get("code") if isinstance(body, dict) else None
        if code != b["refusal_code"]:
            problems.append(f"{where}: refused with {code!r}, not {b['refusal_code']!r}")
    if recorder.call_count:
        problems.append(f"{where}: {b['service']} ran {recorder.call_count} time(s) for an agent")
    after = await _row_counts(factory)
    if after != before:
        changed = sorted(t for t in after if after[t] != before.get(t))
        problems.append(f"{where}: an agent's refused call changed rows in {changed}")
    return problems


# ── FR-14: COVERED ───────────────────────────────────────────────────────────────────────────────────────────────

class _Record(dict):  # type: ignore[type-arg]
    """A stub return value read either way: `state["enabled"]` and `active.id`."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


async def check_covered(e: Exemption, factory: Any, monkeypatch: Any) -> list[str]:
    """Drive the route and its twin as the operator; one call each to the shared service, with equal arguments."""
    from unittest.mock import AsyncMock, MagicMock

    b = e.backing
    kind, _, spec = b["service"].partition(":")
    app = _app(factory)
    if kind == "function":
        owner, name = _resolve(spec)
        real = getattr(owner, name)
        recorder: Any = AsyncMock(return_value=[]) if inspect.iscoroutinefunction(real) else MagicMock()
        monkeypatch.setattr(owner, name, recorder)
    elif kind == "dependency":
        getter_spec, _, method = spec.rpartition(".")
        owner, getter_name = _resolve(getter_spec)
        getter = getattr(owner, getter_name)
        result = b.get("result")
        target = AsyncMock(return_value=result) if b.get("async") else MagicMock(return_value=result)
        fake = MagicMock()
        setattr(fake, method, target)
        for other, value in (b.get("returns") or {}).items():
            result = _Record(value) if isinstance(value, Mapping) else value
            setattr(fake, other, AsyncMock(return_value=result) if b.get("async") else MagicMock(return_value=result))
        app.dependency_overrides[getter] = lambda: fake
        recorder = target
    else:
        return [f"{e.method} {e.path}: COVERED service {b['service']!r} is neither function: nor dependency:"]
    shapes = []
    problems = []
    async with _client(app) as client:
        for label, drive, method in (("route", b["drive"], e.method), ("twin", b["twin_drive"],
                                                                         b["twin"].split(" ", 1)[0])):
            before = recorder.call_count
            r = await _send(client, method, drive)
            if r.status_code >= 400:
                problems.append(f"{e.method} {e.path}: the {label} {drive['path']} answered {r.status_code}: "
                                f"{r.text[:300]}")
            if recorder.call_count - before != 1:
                problems.append(f"{e.method} {e.path}: the {label} {drive['path']} reached {b['service']} "
                                f"{recorder.call_count - before} time(s), not once")
            elif recorder.call_args_list:
                shapes.append(_call_shape(recorder.call_args_list[-1]))
    if not problems and len(shapes) == 2 and shapes[0] != shapes[1]:
        problems.append(f"{e.method} {e.path}: the route and its twin {b['twin']} call {b['service']} with different "
                        f"arguments: {shapes[0]} != {shapes[1]}")
    return problems


# ── FR-13: INTERNAL ──────────────────────────────────────────────────────────────────────────────────────────────

def _function(tree: ast.Module, qualname: str) -> Optional[ast.AST]:
    """The function `qualname` names: `Class.method` or a top-level function; a bare name not at the top level is
    found anywhere (a relay is defined inside its module's `register(mcp, …)`), and must be unique there."""
    found_top = _qualified(tree, qualname)
    if found_top is not None or "." in qualname:
        return found_top
    hits = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == qualname]
    return hits[0] if len(hits) == 1 else None


def _qualified(tree: ast.Module, qualname: str) -> Optional[ast.AST]:
    nodes: list[ast.AST] = [tree]
    found: Optional[ast.AST] = None
    for part in qualname.split("."):
        found = None
        for parent in nodes:
            for child in ast.iter_child_nodes(parent):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                    found = child
                    break
            if found is not None:
                break
        if found is None:
            return None
        nodes = [found]
    return found if isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)) else None


def _constants(tree: ast.Module) -> dict[str, str]:
    out = {}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) \
            else []
        value = getattr(node, "value", None)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for t in targets:
                if isinstance(t, ast.Name):
                    out[t.id] = value.value
    return out


def _path_of(node: ast.AST, consts: Mapping[str, str]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    # `ROUTE.format(probe_id=...)`: a module constant's template, its fields read as parameters (`normalise`).
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format" \
            and isinstance(node.func.value, ast.Name) and node.func.value.id in consts:
        return consts[node.func.value.id]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                parts.append("{}")
        return "".join(parts)
    return None


def function_calls(source: str, qualname: str) -> Optional[set[Route]]:
    """Every `(METHOD, path)` the named function issues: a call whose method is a verb attribute (`.post(path)`) or a
    verb string argument (`self._call("POST", PATH)`), and whose path is a literal, an f-string, a module constant or
    a module constant's `.format(...)`.
    None when the function is not there."""
    tree = ast.parse(source)
    fn = _function(tree, qualname)
    if fn is None:
        return None
    consts = _constants(tree)
    out: set[Route] = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        methods = set()
        if isinstance(node.func, ast.Attribute) and node.func.attr in VERBS:
            methods.add(node.func.attr.upper())
        for a in node.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.lower() in VERBS:
                methods.add(a.value.upper())
        paths = {p for a in node.args if (p := _path_of(a, consts)) and p.startswith("/")}
        out |= {(m, normalise(p.split("?", 1)[0])) for m in methods for p in paths}
    return out


def op_table_problems(repo: Path, e: Exemption) -> list[str]:
    """The client's op table maps the op to the route, the named `call` reads the table, and the sibling's code under
    `call_sites_under` calls the op with a literal (`client.call("attach")`)."""
    b = e.backing
    module_rel, _, qualname = b["caller"].partition("#")
    module = repo / module_rel
    where = f"{e.method} {e.path} [{e.side}]"
    if not module.is_file():
        return [f"{where}: {b['repo']} has no {module_rel}"]
    tree = ast.parse(module.read_text(encoding="utf-8"))
    table = None
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign)
                                                                       and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id == b["table"] and node.value is not None:
            table = ast.literal_eval(node.value)
    problems = []
    if not isinstance(table, dict):
        return [f"{where}: {module_rel} has no literal {b['table']} table"]
    entry = table.get(b["op"])
    if not entry or tuple(entry[:2]) != (e.method, e.path):
        problems.append(f"{where}: {b['table']}[{b['op']!r}] is {entry!r}, not ({e.method!r}, {e.path!r})")
    fn = _function(tree, qualname)
    if fn is None:
        problems.append(f"{where}: {module_rel} has no {qualname}")
    elif not any(isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == b["table"]
                 for n in ast.walk(fn)):
        problems.append(f"{where}: {qualname} does not read {b['table']}, so the table is not what it sends")
    sites = []
    for path in sorted((repo / b["call_sites_under"]).rglob("*.py")):
        if path == module:
            continue
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "call" and n.args \
                    and isinstance(n.args[0], ast.Constant) and n.args[0].value == b["op"]:
                sites.append(f"{path.relative_to(repo)}:{n.lineno}")
    if not sites:
        problems.append(f"{where}: nothing under {b['call_sites_under']} calls .call({b['op']!r}): the op is dead")
    return problems


def check_internal(e: Exemption, repo: Path) -> list[str]:
    """FR-13 by the record's proof (`function_calls` or `op_table`)."""
    b = e.backing
    module_rel, _, qualname = b["caller"].partition("#")
    where = f"{e.method} {e.path} [{e.side}]"
    if b["proof"] == "op_table":
        return op_table_problems(repo, e)
    module = repo / module_rel
    if not module.is_file():
        return [f"{where}: {b['repo']} has no {module_rel}"]
    source = module.read_text(encoding="utf-8")
    if b["proof"] == "function_calls":
        calls = function_calls(source, qualname)
        if calls is None:
            return [f"{where}: {module_rel} has no {qualname}"]
        if (e.method, normalise(e.path)) not in calls:
            return [f"{where}: {b['caller']} issues {sorted(calls)}, not {e.method} {normalise(e.path)}"]
        return []
    return [f"{where}: unknown proof {b['proof']!r}"]


# ── FR-15: DECISION ──────────────────────────────────────────────────────────────────────────────────────────────

PADR_GLOB = "0xcc/adrs/000_PADR|*.md"
_ROW = re.compile(r"^\|\s*(?P<id>[A-Z][A-Z0-9-]*\d)\s*\|\s*(?P<date>[^|]*)\|\s*(?P<routes>[^|]*)\|")


def padr_path(repo: Path) -> Optional[Path]:
    found = sorted(repo.glob(PADR_GLOB))
    return found[0] if found else None


def check_decision(e: Exemption, padr_text: str) -> list[str]:
    """The decision id is a dated row of the PADR's "Parity decisions" table, and the row names the route."""
    where = f"{e.method} {e.path} [{e.side}]"
    start = padr_text.find("## Parity decisions")
    if start < 0:
        return [f"{where}: the PADR has no '## Parity decisions' table"]
    for line in padr_text[start:].splitlines()[1:]:
        if line.startswith("## "):
            break
        m = _ROW.match(line)
        if not m or m["id"] != e.backing["decision"]:
            continue
        problems = []
        if not re.search(r"\d{4}-\d{2}-\d{2}", m["date"]):
            problems.append(f"{where}: {m['id']} has no date")
        if f"`{e.method} {e.path}`" not in m["routes"]:
            problems.append(f"{where}: {m['id']} does not name `{e.method} {e.path}`")
        return problems
    return [f"{where}: {e.backing['decision']} is not in the PADR's Parity decisions table"]
