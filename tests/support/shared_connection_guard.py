"""Name the lost write an in-memory SQLite engine allows, instead of letting a test read a wrong value later.

`sqlite+aiosqlite:///:memory:` is served through a `StaticPool`: every session runs on ONE DBAPI connection, and a
transaction belongs to the connection, not the session. A session that ends with a ROLLBACK (its close, or an
explicit rollback) while ANOTHER session has executed an INSERT/UPDATE/DELETE and not committed undoes that work;
the writer's commit then commits nothing and reports success. PostgreSQL, with a pooled connection per session,
cannot do this (records `rule_runner_resource_limit_2026-11-21.md`, `056_implementation_controls_2026-12-28.md`
"PR #10 CI fold-in", `test_races_2026-12-28.md`).

`SharedConnectionGuard(engine)` listens on the engine while it is entered and records each such rollback in
`violations`. `tests/conftest.py`'s `test_engine` fails the test that produced one. A test that needs concurrent
or nested sessions with writes should use `app_db` (a file, one connection per session) instead.
"""

from __future__ import annotations

from typing import Any

MESSAGE = ("a session's ROLLBACK discarded another session's uncommitted writes on the in-memory engine's ONE "
           "shared connection (StaticPool): give this test `app_db` (tests/support/app_db.py), whose sessions "
           "each have their own connection, or let the writer commit before another session closes")

#: The guard entered on each engine, by `id(sync_engine)`: how a test reaches the guard its fixture installed.
ACTIVE: dict[int, "SharedConnectionGuard"] = {}


class SharedConnectionGuard:
    WRITES = ("INSERT", "UPDATE", "DELETE")

    def __init__(self, engine: Any) -> None:
        from sqlalchemy import event

        self._event = event
        self.engine = getattr(engine, "sync_engine", engine)
        #: `id(Connection)` -> the Connection, for every one with executed, uncommitted DML.
        self.writing: dict[int, Any] = {}
        self.violations: list[str] = []
        self._hooks = (("after_cursor_execute", self._executed), ("commit", self._ended),
                       ("rollback", self._rolled_back))

    def __enter__(self) -> "SharedConnectionGuard":
        for name, fn in self._hooks:
            self._event.listen(self.engine, name, fn)
        ACTIVE[id(self.engine)] = self
        return self

    def __exit__(self, *exc: Any) -> None:
        ACTIVE.pop(id(self.engine), None)
        for name, fn in self._hooks:
            self._event.remove(self.engine, name, fn)

    def _executed(self, conn, _cursor, statement, _params, _context, _executemany) -> None:  # noqa: ANN001
        if statement.lstrip()[:6].upper() in self.WRITES:
            self.writing[id(conn)] = conn

    def _ended(self, conn) -> None:  # noqa: ANN001
        self.writing.pop(id(conn), None)

    def _rolled_back(self, conn) -> None:  # noqa: ANN001
        others = [key for key in self.writing if key != id(conn)]
        if others:
            self.violations.append(f"{len(others)} writer(s) rolled back by another session")
        self._ended(conn)
