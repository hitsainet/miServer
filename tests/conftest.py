"""
Shared pytest fixtures for miServer tests.
"""

# 044 FR-044.10 (TD2): FIRST, before any `miserver` import, because a route's handler is built when the
# route is created; a router built earlier would escape the answer validator silently.
import tests.support.answer_validator  # noqa: F401,I001  (installs the validator)
# DEBT-043-c: next, so no module keeps the factory bound to the workstation's database.
from tests.support import session_factory_guard  # noqa: I001
session_factory_guard.install()

import asyncio
import socket
from collections.abc import AsyncGenerator
from typing import Generator

import pytest
import pytest_asyncio
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from miserver.db.base import Base
from tests.support.env_flags import setdefault_flag

# 038 (FTID §3.3): every probe result a test builds is checked against the conditional rules of
# FTDD §5.1, and a violation RAISES rather than being logged as it is in production.
# 040 FR-040.8: the new name; every strict-mode site reads it through `strict_results()`.
setdefault_flag("STRICT_RESULTS", "1")


# Tests run against in-memory SQLite, which has no JSONB type.  Several models
# (models.config_json, profiles.steering) use PostgreSQL JSONB; without this
# compiler override, Base.metadata.create_all() fails on SQLite with
# "SQLiteTypeCompiler has no attribute visit_JSONB".  Render JSONB as plain
# JSON when compiling for SQLite — production (PostgreSQL) still uses native
# JSONB.  Registered once at import time; harmless if already registered.
@compiles(JSONB, "sqlite")
def _compile_jsonb_as_json_on_sqlite(element, compiler, **kw):  # noqa: ANN001
    return "JSON"


_FACTORY_OPENS_SEEN = [0]


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "opens_unpatched_factory: the test opens the sandboxed application factory on purpose (DEBT-043-d)",
    )


#: Names only the cluster or its LAN resolves. Tests write them freely; a CI runner inside the cluster, or a
#: workstation beside it, resolves them to the live apps.
CLUSTER_NAMES = (".svc", ".cluster.local", ".hitsai.local")
#: The opt-in checks that mean to reach a live app.
LIVE_TESTS = {"integration", "e2e", "hardware"}


@pytest.fixture(autouse=True)
def no_live_cluster(request, monkeypatch):
    """No test reaches a live app by name, wherever it runs. On 2026-12-30 a miForge test on a cluster-hosted
    runner read the live miServer."""
    if not LIVE_TESTS & set(request.node.path.parts):
        real = socket.getaddrinfo

        def refuse(host, *args, **kwargs):
            name = host.decode() if isinstance(host, bytes) else host
            if isinstance(name, str) and name.rstrip(".").endswith(CLUSTER_NAMES):
                raise socket.gaierror(socket.EAI_NONAME, f"tests do not reach the cluster: {name}")
            return real(host, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


@pytest.fixture(scope="session")
def _app_db_template(tmp_path_factory):
    from tests.support import app_db as harness

    path = tmp_path_factory.mktemp("app_db") / "template.db"
    harness.create_schema(path)
    return path


@pytest.fixture
def app_db(tmp_path, monkeypatch, _app_db_template):
    """A real, empty SQLite database behind `miserver.db.base.async_session_factory` and its module copies
    (`tests/support/app_db.py`); yields the session factory."""
    from tests.support import app_db as harness

    engine, factory = harness.make(tmp_path / "app.db", _app_db_template)
    harness.bind(monkeypatch, factory)
    yield factory
    engine.sync_engine.dispose()


@pytest.fixture(autouse=True)
def _no_unpatched_factory_open(request) -> Generator[None, None, None]:
    """DEBT-043-d (DEBT_TASKS 6.4): a test that opens the application's own session factory unpatched fails, even
    when the code under test caught the refused connection (unload teardown, the detailed health endpoint, the
    lease routes did). Such a test was exercising a database-failure path it never stated. Give it a database of
    its own (the `app_db` fixture above, `tests/support/app_db.py`) or stub the call; a test that opens the sandbox
    on purpose carries `@pytest.mark.opens_unpatched_factory`. An open between tests (a module fixture) is charged
    to the next test. The opens are recorded by `session_factory_guard` on the sandbox engine."""
    yield
    _FACTORY_OPENS_SEEN[0], failure = session_factory_guard.unpatched_opens_since(_FACTORY_OPENS_SEEN[0])
    if failure and request.node.get_closest_marker("opens_unpatched_factory") is None:
        pytest.fail(failure, pytrace=False)


@pytest.fixture(autouse=True)
def _answers_match_the_contract() -> Generator[None, None, None]:
    """044 IC-4: an answer off its contract fails the test that produced it, even when the app's
    generic handler turned the validator's raise into a 500 the test never asserted on."""
    from tests.support.answer_validator import FAILURES

    FAILURES.clear()
    yield
    if FAILURES:
        first = FAILURES[0]
        count = len(FAILURES)
        FAILURES.clear()
        pytest.fail(f"{count} answer(s) off the contract; the first: {first}", pytrace=False)


@pytest.fixture(autouse=True)
def _release_model_load_slot() -> Generator[None, None, None]:
    """The one-load-at-a-time slot is process-wide, so a test that leaves a
    load 'in progress' (a stubbed executor never runs the worker's finally)
    must not make every later test's load busy."""
    from miserver.services import model_service

    model_service._LOAD_SLOT["model_id"] = None
    yield
    model_service._LOAD_SLOT["model_id"] = None


@pytest.fixture(autouse=True)
def _fresh_lease_registry() -> Generator[None, None, None]:
    """The lease registry is process-wide (Feature 29). A lease one test takes must not
    refuse the next test's load, so every test starts and ends with a fresh registry."""
    from miserver.services.model_lease import set_lease_registry

    set_lease_registry(None)
    yield
    set_lease_registry(None)


@pytest.fixture(autouse=True)
def _fresh_weight_barrier_and_service() -> Generator[None, None, None]:
    """The weight barrier and the weight service are process-wide (Feature 31). A barrier one
    test leaves `torn` would refuse every later test's request, and an attachment would refuse
    every later load, so both are dropped after every test (addendum §8)."""
    yield
    from miserver.services.weight_attachment import set_weight_service
    from miserver.services.weight_barrier import set_weight_barrier

    set_weight_barrier(None)
    set_weight_service(None)


@pytest.fixture(autouse=True)
def _fresh_jlens_runtime() -> Generator[None, None, None]:
    """ENH-016 048: the installed J-Lens profiles are process-wide; one test's installed profile
    must not refuse the next test's steering on its layers."""
    from miserver.services.jlens_runtime import JLensRuntime

    JLensRuntime().reset()
    yield
    JLensRuntime().reset()


@pytest.fixture(autouse=True)
def _fresh_probe_event_state() -> Generator[None, None, None]:
    """The probe event state (socket throttle, dropped counts, last overhead, last not-persisted)
    is process-wide and every `ProbeEventService` shares it by default (2026-11-21). One test's
    emit must not throttle the next test's, so every test starts and ends with a fresh one."""
    from miserver.services.probe_event_service import reset_shared_state

    reset_shared_state()
    yield
    reset_shared_state()


@pytest.fixture(autouse=True)
def _no_saved_hf_token() -> Generator[None, None, None]:
    """The saved Hugging Face token is process memory (Feature 34). One test's save must not
    become the next test's credential, so every test starts and ends with none saved."""
    from miserver.services import hf_token

    hf_token._reset_memory()
    hf_token._forget_check()
    yield
    hf_token._reset_memory()
    hf_token._forget_check()


@pytest.fixture(autouse=True)
def _no_runtime_overrides() -> Generator[None, None, None]:
    """Runtime overrides (Feature 35) are assigned onto the process-wide `settings` singleton.
    One test's override must not become the next test's configuration, so every test ends with
    each writable key back at the value it had BEFORE the test (taken here, ahead of any
    monkeypatch the test applies, so a monkeypatched baseline cannot outlive the test), the root
    log level restored, and the override state forgotten."""
    import logging

    from miserver.core.config import settings
    from miserver.services import runtime_settings

    from miserver import telemetry

    before = {key: getattr(settings, key) for key in runtime_settings.RUNTIME_KEYS}
    root_level = logging.getLogger().level
    pipeline_before = telemetry._PIPELINE
    yield
    runtime_settings._forget_for_tests()
    telemetry_changed = any(getattr(settings, key) != before[key]
                            for key in runtime_settings.TELEMETRY_RUNTIME_KEYS)
    for key, value in before.items():
        setattr(settings, key, value)
    logging.getLogger().setLevel(root_level)
    # ENH-006 D75: a telemetry save rebuilds the export pipeline. One test's save must not leave a
    # pipeline exporting (or a refused configuration in health) into the next test.
    if telemetry_changed or telemetry._PIPELINE is not pipeline_before:
        telemetry.shutdown(0.5)
        telemetry.configure(settings)


@pytest.fixture(autouse=True)
def _structlog_never_caches_loggers(monkeypatch) -> Generator[None, None, None]:
    """A test that runs the real `main.lifespan` calls `setup_logging()`, which configures structlog
    with `cache_logger_on_first_use=True`. Every module-level logger used after that is frozen for
    the rest of the PROCESS, and `structlog.testing.capture_logs` in any later test then captures
    nothing — so a log-asserting test passed alone and failed whenever the CI shard split happened
    to put a lifespan test before it (`test_weight_barrier_states.py`, `test_weight_attachment.py`,
    `test_runtime_settings.py`; pre-existing on `main` 68a73375, found 2026-10-21 when new files
    re-balanced the shards). Caching is a production speed-up with no behaviour to test, so the suite
    forces it off: configuration still runs for real, it just never freezes a logger."""
    import structlog

    from miserver.core import logging as miserver_logging

    real = structlog.configure

    def configure(*args, **kwargs):
        kwargs["cache_logger_on_first_use"] = False
        return real(*args, **kwargs)

    monkeypatch.setattr(miserver_logging.structlog, "configure", configure)
    yield


@pytest.fixture(autouse=True)
def _probe_cost_timer_is_injected(monkeypatch) -> Generator[None, None, None]:
    """Feature 37: arming measures each probe's cost with a wall-clock timer. Unit tests never
    depend on a wall clock (memory `check-ci-not-just-local-green`): every test sees a timer that
    reports 0 ms unless it injects its own figures. The real timer has its own direct test
    (`test_probe_cost.py::test_the_default_timer_really_times`)."""
    from miserver.services import probe_cost

    monkeypatch.setattr(probe_cost, "_timer", lambda fn, k, device: 0.0)
    yield


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def test_engine():
    """Create a test database engine using SQLite."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    # ⚠ SQLite ignores FOREIGN KEY constraints unless this pragma is set PER CONNECTION, so
    # without it every `ondelete="CASCADE"` in the repo is untested — a broken one passes the
    # whole suite and only fails in production, where PostgreSQL does enforce it. Added
    # 2026-09-27 while building Feature 024, when a probe cascade test passed against a cascade
    # that had never run.
    @event.listens_for(engine.sync_engine, "connect")
    def _enforce_sqlite_foreign_keys(dbapi_connection, _record):  # noqa: ANN001
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # ⚠ ONE connection for every session (an in-memory engine is a StaticPool), so a session's close can roll back
    # another session's uncommitted write. Kept in memory because it is fast and the shared `test_session` is one
    # session; the guard fails the test the moment a second session loses a write that way (2026-12-28,
    # `0xcc/reviews/test_races_2026-12-28.md`). A test that needs concurrent writers takes `app_db` instead.
    from tests.support.shared_connection_guard import MESSAGE, SharedConnectionGuard

    with SharedConnectionGuard(engine) as lost:
        yield engine
        await engine.dispose()
    if lost.violations:
        pytest.fail(f"{MESSAGE}: {lost.violations}", pytrace=False)


@pytest_asyncio.fixture
async def test_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    """Create a test database session."""
    async_session_factory = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_factory() as session:
        yield session
        await session.rollback()



def pytest_ignore_collect(collection_path, config):
    """CI shards: with `CI_SHARD=<i>/<n>` set, skip every test file another shard owns.

    Unset (every local run, every other job) this ignores nothing. The split and its proof
    live in tests/support/ci_shard.py and tests/unit/test_ci_shards.py.
    """
    from pathlib import Path

    from tests.support import ci_shard

    return ci_shard.ignore(collection_path, config, Path(__file__).resolve().parent)


@pytest.fixture(autouse=True)
def _no_real_decode_check_child(monkeypatch) -> Generator[None, None, None]:
    """A GGUF window above the prediction is decode-checked in a CHILD PROCESS that loads the real
    model with llama_cpp (`miserver/ml/gguf_decode_check.py`, 2026-11-21). A unit test must never
    start that child by accident: on a box with llama_cpp it would load whatever path the test
    wrote. A test that reaches the check passes a fake `run_decode_check`, or calls it with its
    own `command=` (a scripted fake child); anything else fails here, loudly."""
    from miserver.ml import gguf_decode_check

    def _refuse() -> list[str]:
        raise AssertionError(
            "a unit test reached the real GGUF decode-check child; patch "
            "gguf_decode_check.run_decode_check or pass command= to it")

    monkeypatch.setattr(gguf_decode_check, "child_command", _refuse)
    yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After every fixture (monkeypatch's undo included) has finished: a test that left a method shadow on a
    process-wide singleton fails here, by name, and the shadow is removed so the next test runs against the real
    class (review of train S-2, 2026-11-28; `tests/support/singleton_guard.py`)."""
    from tests.support import singleton_guard

    result = yield
    shadows = singleton_guard.method_shadows()
    if shadows:
        singleton_guard.remove_shadows()
        raise AssertionError(
            f"{item.nodeid} left {shadows} on a process-wide singleton: patch the CLASS "
            "(monkeypatch.setattr(<Class>, name, fn)), never the singleton instance"
        )
    return result


@pytest.fixture
def barrier_counts_in_memory(monkeypatch):
    """056 lifetime counters stay in `barrier_steer_arming._UNSAVED` (the save has its own test,
    `unit/services/test_barrier_steer_counters.py`). For tests that serve requests through `TestClient` over an
    in-memory SQLite: its loop ends under the background save, and the closed connection takes the database with it."""
    from miserver.services import barrier_steer_arming as arming

    async def _not_saved() -> None:
        return None

    monkeypatch.setattr(arming, "_save_counters", _not_saved)
