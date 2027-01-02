"""Agent origin and the approval gate (ENH-008 D1; BUILD_SPEC §3.1).

Pattern copied from miForge's ``backend/src/api/agent_origin.py`` (itself adapted from
miDataworks); not imported: the apps stay standalone. Changed for miServer: async routes and sessions;
FastAPI dependencies (services, repositories) are REBUILT for the replay rather than refused;
a route that reads its raw body through ``Request`` has the body stored and replayed; values the
operator must never see (the lease id) go to ``secret_payload``.

**Origin.** A request carrying ``X-miLLM-Agent`` is an agent's; any other request is the
operator's. There is no login in the suite (operator decision 2026-10-06), so the header is
SELF-DECLARED: it binds agents that identify themselves, not adversaries. Anyone who can reach
``/api`` could already act as the operator, exactly as before this feature and exactly as in the
sibling apps. miWorkbench's MCP client sends the header on every request it makes to miServer. The gate
FAILS CLOSED on the header: any value at all, even empty or malformed, marks the call an agent's.

**The gate.** :func:`requires_approval_when_agent` wraps a route function. The operator's call runs
it unchanged. An agent's call (when the ``when`` predicate holds; a predicate that raises gates)
is described (``describe=``: the route's own refusals run here, before anything is stored), stored
as a pending request and answered ``202`` with ``X-miLLM-Approval: pending``. Approving runs the
stored request through :data:`EXECUTORS`, the ORIGINAL function, in-process, exactly once
(``miserver.services.approval_service``). It is never an HTTP self-call, which would have to drop the
agent header or re-enter this gate.
"""

from __future__ import annotations

import functools
import inspect
import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_args, get_origin

from fastapi import Depends, Request
from fastapi.encoders import jsonable_encoder
from fastapi.params import Depends as DependsParam
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from miserver.api.dependencies import get_db
from miserver.core.errors import (
    ApprovalOperatorOnlyError,
    HfTokenFromAgentError,
    SettingsOperatorOnlyError,
    ValidationError,
)
from miserver.core.logging import get_logger

logger = get_logger(__name__)

AGENT_HEADER = "X-miLLM-Agent"
APPROVAL_HEADER = "X-miLLM-Approval"

#: The OpenAPI extension every gated route publishes (read by the coverage guard and by
#: ``GET /api/approvals/actions``).
X_APPROVAL_ACTION = "x-approval-action"
#: What the gate waits on, published beside ``x-approval-action`` on EVERY gated route (train S-7,
#: 2026-12-01; the suite convention of miDataworks 022 FR-022.30, suite CHAIN_PLAN A19 and A33), so a
#: consumer (miAssist) can tell from the OpenAPI alone whether every agent call waits or only some.
X_APPROVAL_WHEN = "x-approval-when"
#: 055 D36: a route's further gated actions (`AlsoGate`), `[{action, when}]`.
X_APPROVAL_ALSO = "x-approval-also"
#: The marker of a gate with no predicate: every agent call waits.
WHEN_ALWAYS = "always"
#: The one vocabulary of ``x-approval-when`` values. A consumer reads a route's value from the live
#: OpenAPI, verbatim, and never copies this table or names a Python predicate. Tokens are separated
#: by commas: ``field:<location>.<name>`` gates on what a request field names (``..kind`` is any
#: object's ``kind`` at any depth); ``state:<name>`` on stored state the request does not carry;
#: ``always`` on every agent call. A conditional marker means some agent calls run at once.
WHEN_MARKERS: dict[str, str] = {
    WHEN_ALWAYS: "every agent call waits for the operator",
    "field:body.values,field:body.reset": "waits when the body's values or reset names a telemetry "
    "setting; any other environment write runs at once",
    "field:path.key": "waits when the path's key is a telemetry setting; any other key runs at once",
    "field:body.code_modules,field:body..kind": "waits when the rule-set document names operator "
    "code (a code_modules key, or any object whose kind is code_rule); a declarative rule set "
    "is imported at once",
    "state:batch_output_file": "waits when the stored file is a batch result file "
    "(purpose batch_output); an uploaded input file, or an unknown id, is answered at once",
    "state:jlens_lens_blocking_no_watch_override": "waits when the watchlist's lens is NO-GO or ungated "
    "and no standing watch override exists for its SHA-256; an open lens, or one with a standing "
    "override, arms at once",
    # 055 D36 (`guard_setting_write`, an `also` gate on the environment routes).
    "guard:body.values,guard:body.reset": "waits when the body's values or reset names a guard setting "
    "(PROBE_HEAD_MAX_BYTES); other keys follow the route's other gate",
    "guard:path.key": "waits when the path's key is a guard setting (PROBE_HEAD_MAX_BYTES); other keys follow the "
    "route's other gate",
}

#: Where a route's raw request body is kept in the stored payload, for a route that reads it
#: through ``Request`` (the rule-set import posts the producer's document unchanged).
BODY_KEY = "request_body"

#: The longest agent name kept (the ``requested_by`` column's width).
_REQUESTED_BY_MAX = 64
_PRINTABLE = re.compile(r"[^\x21-\x7e]")


@dataclass(frozen=True)
class ApprovalAction:
    label: str
    description: str
    #: Which "Approve all" batch may approve this action (``POST /api/approvals/approve-batch``
    #: with ``kind``), or ``None``: approved one at a time only. A batch never mixes kinds.
    #: * ``settings`` (ENH-006 D79): only changes a stored setting (no GPU work, nothing deleted,
    #:   nothing imported).
    #: * ``code_rules`` (ENH-006 D81): an import of operator code; the batch confirm shows each
    #:   rule set and its code hashes.
    batch_kind: Literal["settings", "code_rules"] | None = None

    @property
    def settings_change(self) -> bool:
        return self.batch_kind == "settings"


#: Every gated action with the label the operator reads on the card and the sentence
#: ``GET /api/approvals/actions`` serves. Pinned equal to
#: ``miserver.db.models.approval.APPROVAL_ACTION_NAMES`` (the CHECK constraint) by a test.
APPROVAL_ACTIONS: dict[str, ApprovalAction] = {
    "model_load": ApprovalAction(
        "Load a model in miServer",
        "Loads a model onto a graphics card. The model being served now is unloaded first, and "
        "requests already running are given time to finish. Naming the loaded model with another "
        "context ceiling or card reloads it; naming it with nothing different is refused."),
    "model_unload": ApprovalAction(
        "Unload a model in miServer",
        "Unloads the served model. Chat requests then have no model until one is loaded. Before "
        "the weights go, active circuits and profiles are deactivated, attached sparse "
        "autoencoders are detached and armed probes are disarmed; the card names each, and "
        "nothing is attached or activated again by a later load."),
    "model_delete": ApprovalAction(
        "Delete a model from miServer",
        "Deletes a downloaded model from disk and from miServer's list. It cannot be recovered; it "
        "has to be downloaded again."),
    "probe_limits_write": ApprovalAction(
        "Change a model's probe limits in miServer",
        "Sets how many probes and behaviours may be armed on a model, and the time each pass may "
        "spend on them.", batch_kind="settings"),
    "capacity_measure": ApprovalAction(
        "Measure a model's probe capacity in miServer",
        "Runs the resident model on its graphics card to measure the step time and the cost of "
        "each probe. Chat requests wait while it runs."),
    "code_rule_import": ApprovalAction(
        "Import a rule set with operator code into miServer",
        "Imports a rule set that names operator code. The code runs in miServer's isolated rule "
        "runner on chat text after each response.", batch_kind="code_rules"),
    # ENH-006 D76: telemetry settings became changeable while miServer runs (D75).
    "telemetry_write": ApprovalAction(
        "Change telemetry settings in miServer",
        "Changes where miServer's OpenTelemetry export goes or whether it runs (the switches, the "
        "receiver endpoint, sampling, queue and timing). Approving drains and restarts the export "
        "pipeline with the new values.", batch_kind="settings"),
    # Migration 042 (2026-11-21): a GGUF model's stored context ceiling.
    "model_context_write": ApprovalAction(
        "Change a model's context ceiling in miServer",
        "Sets the most context a GGUF model is loaded with at every later load (tokens, max, or "
        "the server default). Nothing is loaded or unloaded now; the loaded window changes at the "
        "model's next load.", batch_kind="settings"),
    # Migration 044 (ENH-014 PW1, BRD D7): deletes of recorded text. Never in an "Approve all" batch.
    "probe_session_delete": ApprovalAction(
        "Delete a probe session in miServer",
        "Deletes a probe session, its turns and the users' text recorded with them. It cannot be "
        "recovered. With events kept, the session's verdicts stay, detached from it; with events "
        "deleted, they go too."),
    "batch_output_delete": ApprovalAction(
        "Delete a batch result file in miServer",
        "Deletes a batch's result file: the generated text it holds, which may exist nowhere else "
        "unless a client downloaded it. It cannot be recovered."),
    # Migration 045 (ENH-016 046, PD-046-T6): J-Lens. Never in an "Approve all" batch.
    "jlens_mount": ApprovalAction(
        "Mount a J-Lens lens in miServer",
        "Mounts an imported Jacobian lens (J-Lens) on the served model: miServer re-checks the file's "
        "SHA-256, compares the weights the lens was fitted on with the served ones, holds a copy in host "
        "memory and runs the semantic and round-trip checks with a short model pass. With place-all, "
        "every fitted layer is copied to the graphics card that holds it; otherwise layers are placed only "
        "when a readout, watchlist or profile needs them. Chat requests wait while the checks run."),
    "jlens_ungated_use": ApprovalAction(
        "Allow an ungated J-Lens use in miServer",
        "Records an override that lets one lens be used for one use class (watching or intervening) "
        "although miWorkbench's gate does not open that use (no decision recorded, or NO-GO). The "
        "override stands until it is revoked or the lens file changes; the reason is kept with it."),
    "jlens_override_revoke": ApprovalAction(
        "Revoke a J-Lens override in miServer",
        "Ends a standing J-Lens override. Every use it allowed stops at once: armed watchlists of that "
        "lens are disarmed and active intervention profiles deactivated; the answer names each."),
    # Migration 047 (ENH-016 048, FR-048.6): an agent's activation of a J-Lens intervention profile.
    "jlens_intervention_activate": ApprovalAction(
        "Activate a J-Lens intervention profile in miServer",
        "Changes what the served model writes on the profile's layers with its primitive (additive, "
        "projective ablation, clamp or coordinate swap), for every request until it is deactivated. "
        "The card shows the lens, its gate and any override, the layers and the direction check."),
    # Migration 050 (2026-12-23, operator decision for miForge 024 11.2): the operator's path to apply a LoRA adapter
    # with no weights token. Never in an "Approve all" batch: it changes every answer the served model gives.
    "adapter_apply": ApprovalAction(
        "Apply a LoRA adapter in miServer",
        "Applies a LoRA adapter from a checkpoint directory to the served model. Every answer changes until it is "
        "removed; the served name and the served weights' identity become the adapter's, so mounted J-Lens lenses "
        "read stale and probe verdicts read provisional. The base the adapter was trained on must be the served "
        "model, or it is refused."),
    "adapter_remove": ApprovalAction(
        "Remove the applied LoRA adapter in miServer",
        "Removes the applied LoRA adapter. The served model answers as its base again; lenses marked stale stay "
        "stale until they are mounted again."),
    # Migration 051 (055 FR-055.7b, suite D36): an agent's change of a size or safety guard setting. Never in an
    # "Approve all" batch: a guard decides what this server admits.
    "guard_setting_write": ApprovalAction(
        "Change a guard setting in miServer",
        "Changes a setting that bounds what miServer admits or does to served replies (the probe-head ceiling "
        "override, PROBE_HEAD_MAX_BYTES; the barrier-steering settings, BARRIER_STEER_*). "
        "The card shows the value now, the value requested and the ceiling derived from the served model. It takes "
        "effect at the next import or weights upload; the barrier-steering settings (056, BARRIER_STEER_*) take "
        "effect at the next arm or admission."),
    # 056 (ENH-019, FR-056.4, FR-056.28, FTDD §6.8). Never in an "Approve all" batch: each changes every served reply.
    "barrier_steer_arm": ApprovalAction(
        "Arm a barrier probe to steer in miServer",
        "Steers every served reply at the barrier's layer wherever the barrier is violated, while the active profile "
        "names it. The card shows what it guards (the acceptance figures), how it steers (layer, merge rule, alpha and "
        "the composed alpha with the barriers already there), the parity verdict, the model and what it costs. While "
        "any barrier is armed every request is decoded one at a time.", batch_kind=None),
    "barrier_steer_disarm": ApprovalAction(
        "Disarm a steering barrier in miServer",
        "Removes a safety guard from served replies: the barrier stops steering at its layer at once. Arming it again "
        "needs a fresh approval.", batch_kind=None),
}


#: The batch kinds, in the order the UI offers them.
BATCH_KINDS: tuple[str, ...] = ("settings", "code_rules")


def batch_actions(kind: str) -> frozenset[str]:
    """The actions one "Approve all" batch of ``kind`` may approve (ENH-006 D79, D81)."""
    return frozenset(name for name, a in APPROVAL_ACTIONS.items() if a.batch_kind == kind)


def settings_actions() -> frozenset[str]:
    """The actions "Approve all settings changes" may approve (ENH-006 D79)."""
    return batch_actions("settings")


@dataclass(frozen=True)
class Actor:
    """Who is calling, as far as the request says."""

    origin: Literal["operator", "agent"]
    #: ``agent:<name>``, or ``agent`` when the header carried no name.
    agent: str | None = None
    #: Set while an approved request runs, so the action can name its approval.
    approval_id: str | None = None


_executing: ContextVar[Actor | None] = ContextVar("miserver_executing_actor", default=None)


@contextmanager
def executing_as(actor: Actor) -> Iterator[None]:
    """Run the block as ``actor``: the identity of a stored request while its executor runs.

    The executor replays only a route's values, so a route cannot learn through its signature who
    asked. Reset in ``finally``: later work on this task never inherits an agent's identity.
    """
    token = _executing.set(actor)
    try:
        yield
    finally:
        _executing.reset(token)


def executing_actor() -> Actor | None:
    """The approved request's requester while its executor runs; ``None`` otherwise."""
    return _executing.get()


def agent_name(raw: str) -> str:
    """The ``requested_by`` value for a header value: ``agent:<name>``, printable, at most 64.

    Never refuses: whatever an agent sent, the call is an agent's (fail closed), and the name is
    only a label for the card.
    """
    name = _PRINTABLE.sub("", raw)
    if name.startswith("agent:"):
        name = name[len("agent:"):]
    if not name:
        return "agent"
    return ("agent:" + name)[:_REQUESTED_BY_MAX]


def actor_of(request: Request) -> Actor:
    raw = request.headers.get(AGENT_HEADER)
    if raw is None:
        return Actor(origin="operator")
    return Actor(origin="agent", agent=agent_name(raw))


def actor_label(request: Request) -> str:
    """The actor a route records for this call (ENH-014 PW1 DEF-5): ``agent:<name>`` (or ``agent``)
    for an agent's call, the approved request's requester while an executor runs, else
    ``operator``."""
    running = executing_actor()
    if running is not None and running.origin == "agent":
        return running.agent or "agent"
    actor = actor_of(request)
    if actor.origin == "agent":
        return actor.agent or "agent"
    return "operator"


def is_agent_call(request: Request | None) -> bool:
    """True for an agent's request, or while an agent's approved request runs (fail closed on the
    header: any value at all is an agent's)."""
    running = executing_actor()
    if running is not None and running.origin == "agent":
        return True
    return request is not None and request.headers.get(AGENT_HEADER) is not None


def refuse_agent_settings(request: Request, what: str) -> None:
    """``403 settings_operator_only`` for an agent's settings write the operator alone makes (ENH-014
    PW1, BRD D1 and FPRD FR-19); nothing for the operator. Call it before anything is read or
    stored."""
    if is_agent_call(request):
        raise SettingsOperatorOnlyError(
            f"Only the operator can {what}, in miServer's admin UI. Nothing was read or changed.",
            details={"header": AGENT_HEADER},
        )


def refuse_agent_token(request: Request, token: Any, field_name: str = "hf_token") -> None:
    """``403 hf_token_from_agent`` when an agent's request carries a Hugging Face token (ENH-014 PW1,
    BRD D1 and FPRD FR-21): no credential reaches miServer through an agent, whose transcript would
    hold it. Any non-null value refuses. Call it before the Hub is called."""
    if token is not None and is_agent_call(request):
        raise HfTokenFromAgentError(
            f"An agent's request may not carry a Hugging Face token (`{field_name}`). Leave it out: "
            "miServer uses the token the operator saved on its Settings page, then its HF_TOKEN. "
            "Nothing was sent to the Hub.",
            details={"param": field_name, "header": AGENT_HEADER},
        )


def refuse_agent(request: Request) -> None:
    """``403 approval_operator_only`` for any agent; nothing for the operator (OSD-56)."""
    if request.headers.get(AGENT_HEADER) is not None:
        raise ApprovalOperatorOnlyError(
            "An agent cannot approve or reject a request; the operator decides in miServer's "
            "Approvals page.",
            details={"header": AGENT_HEADER},
        )


# --------------------------------------------------------------------------------------------
# Annotations and dependencies
# --------------------------------------------------------------------------------------------


def resolve_annotation(annotation: Any, owner: Callable[..., Any]) -> Any:
    """An annotation as an object. Route modules using ``from __future__ import annotations``
    hold strings, evaluated here against the module that declared them."""
    if isinstance(annotation, str):
        return eval(annotation, getattr(owner, "__globals__", {}))  # noqa: S307 - own source
    return annotation


def base_type(hint: Any) -> Any:
    """``Annotated[X, ...]`` -> ``X``; anything else unchanged."""
    if get_origin(hint) is Annotated:
        return get_args(hint)[0]
    return hint


def dependency_of(hint: Any, default: Any) -> Callable[..., Any] | None:
    """The callable a ``Depends`` names, from the default or the ``Annotated`` metadata."""
    if isinstance(default, DependsParam):
        return default.dependency
    if get_origin(hint) is Annotated:
        for meta in get_args(hint)[1:]:
            if isinstance(meta, DependsParam):
                return meta.dependency
    return None


def _is_request(hint: Any) -> bool:
    return base_type(hint) is Request


def check_replayable(dependency: Callable[..., Any], seen: frozenset[Any] = frozenset()) -> None:
    """Refuse at import time a dependency the executor could not rebuild.

    Every parameter must itself be a dependency, the ``Request``, or have a default. Recursive.
    """
    if dependency in seen:
        return
    for name, param in inspect.signature(dependency).parameters.items():
        hint = resolve_annotation(param.annotation, dependency)
        sub = dependency_of(hint, param.default)
        if sub is not None:
            check_replayable(sub, seen | {dependency})
        elif _is_request(hint) or param.default is not inspect.Parameter.empty:
            continue
        else:
            raise TypeError(
                f"{getattr(dependency, '__qualname__', dependency)!r}: parameter {name!r} cannot "
                f"be rebuilt when an approved request runs"
            )


class DependencyResolver:
    """Rebuild a route's FastAPI dependencies for a stored request, outside any HTTP request.

    The app's ``dependency_overrides`` apply, as they do for a live request. Each dependency is
    built once per replay (FastAPI's per-request cache), generator dependencies are closed by
    :meth:`aclose`, and a ``Request`` parameter receives a synthetic request bound to the app.
    """

    def __init__(self, app: Any, request: Request) -> None:
        self._overrides: dict[Any, Any] = dict(getattr(app, "dependency_overrides", {}) or {})
        self._request = request
        self._cache: dict[Any, Any] = {}
        self._stack = AsyncExitStack()

    async def resolve(self, dependency: Callable[..., Any]) -> Any:
        if dependency in self._cache:
            return self._cache[dependency]
        call = self._overrides.get(dependency, dependency)
        kwargs: dict[str, Any] = {}
        for name, param in inspect.signature(call).parameters.items():
            hint = resolve_annotation(param.annotation, call)
            sub = dependency_of(hint, param.default)
            if sub is not None:
                kwargs[name] = await self.resolve(sub)
            elif _is_request(hint):
                kwargs[name] = self._request
        produced = call(**kwargs)
        if inspect.isasyncgen(produced):
            value = await produced.__anext__()
            self._stack.push_async_callback(produced.aclose)
        elif inspect.isgenerator(produced):
            value = next(produced)
            self._stack.callback(produced.close)
        elif inspect.isawaitable(produced):
            value = await produced
        else:
            value = produced
        self._cache[dependency] = value
        return value

    async def aclose(self) -> None:
        await self._stack.aclose()


def synthetic_request(app: Any, body: bytes = b"") -> Request:
    """A ``Request`` for a replay: bound to the app, carrying the stored body, and with NO
    agent header (the stored request runs as approved, never back through the gate)."""
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {"type": "http", "method": "POST", "path": "/", "headers": [],
             "query_string": b"", "app": app}
    return Request(scope, receive)


# --------------------------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------------------------

#: ``values`` -> bool. Values are the route's path, query and body parameters as parsed (and the
#: raw body under :data:`BODY_KEY` for a route that reads it).
Predicate = Callable[[dict[str, Any]], bool]
#: ``(values, session)`` -> the operator-facing facts; raises the route's own refusal.
Describer = Callable[[dict[str, Any], AsyncSession], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class Executor:
    """How to run a stored request once the operator approves it."""

    key: str
    action: str
    fn: Callable[..., Awaitable[Any]]
    #: name -> the annotation the stored JSON value is rebuilt with (``Annotated`` stripped).
    value_params: dict[str, Any]
    #: name -> the dependency callable rebuilt for the replay.
    dependency_params: dict[str, Callable[..., Any]]
    #: The parameter receiving a ``Request`` (with the stored body), if the route has one.
    request_param: str | None
    #: Value parameters kept in ``secret_payload``, never in ``payload``.
    secret_params: tuple[str, ...] = field(default=())


#: Every gated route, keyed by ``module.qualname``. Read by the approval service on approve,
#: through :func:`resolve_executor`.
EXECUTORS: dict[str, Executor] = {}

#: Key prefixes of executor keys stored by earlier package names (041 FR-041.11, DR-35). Read only;
#: a stored ``executor_key`` is never rewritten. A prefix, with its dot, as stored keys start.
LEGACY_PREFIXES: tuple[str, ...] = ("millm.",)  # p8: keep


def resolve_executor(key: str) -> Executor | None:
    """The executor for a stored ``executor_key``.

    The exact key first. Else, when the key starts with an earlier name of this package
    (``LEGACY_PREFIXES``), the same ``module.qualname`` under today's package: an approval filed
    before a package rename still runs. Nothing outside ``EXECUTORS`` is reachable; an unknown key
    is ``None`` and the caller refuses it.
    """
    hit = EXECUTORS.get(key)
    if hit is not None:
        return hit
    current = __name__.split(".", 1)[0] + "."
    for prefix in LEGACY_PREFIXES:
        if prefix != current and key.startswith(prefix):
            return EXECUTORS.get(current + key[len(prefix):])
    return None

GATE_REQUEST_PARAM = "miserver_gate_request"
GATE_SESSION_PARAM = "miserver_gate_session"


#: ``(values, session)`` -> bool, for a class that needs a row read (ENH-014 PW1 BC-5: a batch file's
#: stored purpose). Fails closed like :data:`Predicate`.
AsyncPredicate = Callable[[dict[str, Any], AsyncSession], Awaitable[bool]]


@dataclass(frozen=True)
class AlsoGate:
    """055 D36: a second approval action on one route, with its own class predicate, describer and published
    marker. Checked BEFORE the route's primary gate: the first gate whose predicate holds files the request (the
    environment routes gate a guard key as `guard_setting_write`, a telemetry key as `telemetry_write`)."""

    action: str
    when: Any
    when_marker: str
    describe: Any = None


async def adecide(when: Predicate | AsyncPredicate | None, values: dict[str, Any],
                  session: AsyncSession, key: str) -> bool:
    """:func:`decide` for either predicate form. An asynchronous predicate receives the gate's
    session. A predicate that raises gates the call (FAIL CLOSED)."""
    if when is None or not inspect.iscoroutinefunction(when):
        return decide(when, values, key)  # type: ignore[arg-type]
    try:
        return bool(await when(values, session))
    except Exception:
        logger.warning("approval_predicate_raised", route=key, detail="gating the call")
        return True


def decide(when: Predicate | None, values: dict[str, Any], key: str) -> bool:
    """True when this agent call waits for the operator. A predicate that raises gates."""
    if when is None:
        return True
    try:
        return bool(when(values))
    except Exception:
        # FAIL CLOSED: a predicate that cannot decide gates the call.
        logger.warning("approval_predicate_raised", route=key, detail="gating the call")
        return True


def requires_approval_when_agent(
    action: str,
    *,
    when: Predicate | AsyncPredicate | None = None,
    describe: Describer | None = None,
    secret: tuple[str, ...] = (),
    when_marker: str | None = None,
    also: tuple[AlsoGate, ...] = (),
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Gate a route for agent calls.

    Args:
        action: the approval action this route's agent calls wait for.
        when: the class predicate; the call is gated only when it returns true. A predicate that
            raises FAILS CLOSED (gated). Absent: always gated. Either ``(values) -> bool`` or, for a
            class that needs a row read, ``async (values, session) -> bool``.
        describe: the facts shown on the card. Runs the route's own refusals (a missing model is
            the route's 404) before anything is stored.
        secret: value parameters stored apart and never returned (the lease id).
        when_marker: what the gate waits on, from :data:`WHEN_MARKERS`, published as
            ``x-approval-when``. A gate without ``when`` is ``always`` without being told; a gate
            WITH ``when`` must name its condition, so a predicate never ships unpublished.

    Every route parameter must be a plain value (path, query, body, header), the ``Request``, or
    a dependency the executor can rebuild; anything else is refused at import time, and so are a
    ``when`` without its marker, a conditional marker without a ``when``, and a marker outside the
    vocabulary.
    """
    if action not in APPROVAL_ACTIONS:
        raise ValueError(f"{action!r} is not a registered approval action")
    if when is None:
        when_marker = when_marker or WHEN_ALWAYS
        if when_marker != WHEN_ALWAYS:
            raise ValueError(f"when_marker {when_marker!r} needs its when= predicate")
    elif when_marker is None or when_marker == WHEN_ALWAYS:
        raise ValueError("a when= predicate needs its conditional when_marker= (x-approval-when)")
    if when_marker not in WHEN_MARKERS:
        raise ValueError(f"{when_marker!r} is not a registered x-approval-when marker")
    marker: str = when_marker
    for gate in also:
        if gate.action not in APPROVAL_ACTIONS:
            raise ValueError(f"{gate.action!r} is not a registered approval action")
        if gate.when is None or gate.when_marker not in WHEN_MARKERS or gate.when_marker == WHEN_ALWAYS:
            raise ValueError(f"an also= gate ({gate.action!r}) needs its predicate and a conditional marker")

    def decorate(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        sig = inspect.signature(fn)
        hints: dict[str, Any] = {}
        value_params: dict[str, Any] = {}
        dependency_params: dict[str, Callable[..., Any]] = {}
        request_param: str | None = None
        for name, param in sig.parameters.items():
            hint = resolve_annotation(param.annotation, fn)
            hints[name] = hint
            dependency = dependency_of(hint, param.default)
            if dependency is not None:
                check_replayable(dependency)
                dependency_params[name] = dependency
            elif _is_request(hint):
                request_param = name
            else:
                value_params[name] = base_type(hint)
        unknown = set(secret) - set(value_params)
        if unknown:
            raise TypeError(f"{fn.__qualname__}: secret names no value parameter: {unknown}")

        key = f"{fn.__module__}.{fn.__qualname__}"
        EXECUTORS[key] = Executor(
            key=key, action=action, fn=fn, value_params=value_params,
            dependency_params=dependency_params, request_param=request_param,
            secret_params=tuple(secret),
        )

        @functools.wraps(fn)
        async def wrapper(**kwargs: Any) -> Any:
            # FastAPI hands the request to ONE parameter only: the route's own when it has one.
            gate_request: Request = (kwargs[request_param] if request_param is not None
                                     else kwargs.pop(GATE_REQUEST_PARAM))
            gate_session: AsyncSession = kwargs.pop(GATE_SESSION_PARAM)
            actor = actor_of(gate_request)
            if actor.origin != "agent":
                return await fn(**kwargs)
            values = {name: kwargs[name] for name in value_params}
            if request_param is not None:
                raw = await kwargs[request_param].body()
                try:
                    values[BODY_KEY] = raw.decode("utf-8")
                except UnicodeDecodeError:
                    raise ValidationError("the request body is not UTF-8 text",
                                          details={"param": "body"}) from None
            chosen: tuple[str, Describer | None] | None = None
            for gate in also:
                if await adecide(gate.when, values, gate_session, key):
                    chosen = (gate.action, gate.describe)
                    break
            if chosen is None and await adecide(when, values, gate_session, key):
                chosen = (action, describe)
            if chosen is None:
                return await fn(**kwargs)
            chosen_action, chosen_describe = chosen
            summary = await chosen_describe(values, gate_session) if chosen_describe is not None else {}
            from miserver.services import approval_service

            approval = await approval_service.create_pending(
                gate_session,
                action=chosen_action,
                executor_key=key,
                payload={n: jsonable_encoder(v) for n, v in values.items() if n not in secret},
                secret_payload={n: jsonable_encoder(values[n]) for n in secret
                                if values.get(n) is not None} or None,
                requested_by=actor.agent or "agent",
                summary=summary,
            )
            return JSONResponse(
                status_code=202,
                content={"success": True, "data": approval_service.pending_body(approval),
                         "error": None},
                headers={APPROVAL_HEADER: "pending"},
            )

        # FastAPI reads THIS signature: the route's own parameters with their annotations
        # resolved (a string annotation would otherwise be evaluated against this module), plus
        # the request (for the agent header) and a session (to store the request). Keyword-only,
        # so parameters with and without defaults may sit in any order.
        params = [p.replace(annotation=hints[n], kind=inspect.Parameter.KEYWORD_ONLY)
                  for n, p in sig.parameters.items()]
        if request_param is None:
            params.append(inspect.Parameter(GATE_REQUEST_PARAM, inspect.Parameter.KEYWORD_ONLY,
                                            annotation=Request))
        params.append(inspect.Parameter(
            GATE_SESSION_PARAM, inspect.Parameter.KEYWORD_ONLY,
            annotation=Annotated[AsyncSession, Depends(get_db)]))
        wrapper.__signature__ = sig.replace(  # type: ignore[attr-defined]
            parameters=params, return_annotation=sig.return_annotation)
        del wrapper.__wrapped__  # FastAPI must read the signature above
        wrapper.__miserver_approval_action__ = action  # type: ignore[attr-defined]
        wrapper.__miserver_approval_when__ = marker  # type: ignore[attr-defined]
        wrapper.__miserver_approval_also__ = tuple(  # type: ignore[attr-defined]
            (gate.action, gate.when_marker) for gate in also)
        wrapper.__millm_executor_key__ = key  # type: ignore[attr-defined]
        return wrapper

    return decorate


def gated_routes(app: Any) -> list[tuple[str, str, str]]:
    """``(METHOD, path, action)`` for every gated route the app serves, from the LIVE route
    table (``fastapi.routing.iter_route_contexts``, the walk FastAPI's own OpenAPI uses; from
    FastAPI 0.14x ``app.routes`` holds an included router as one opaque entry)."""
    from fastapi.routing import APIRoute, iter_route_contexts

    out: list[tuple[str, str, str]] = []
    for route in iter_route_contexts(app.routes):
        if not isinstance(route.original_route, APIRoute):
            continue
        action = getattr(route.endpoint, "__miserver_approval_action__", None)
        if action:
            also = [a for a, _ in getattr(route.endpoint, "__miserver_approval_also__", ())]
            for method in sorted(route.methods or ()):
                for each in (action, *also):
                    out.append((method, str(route.path), str(each)))
    return sorted(out)


def mark_gated_routes(app: Any) -> int:
    """Publish each gated route's action as ``x-approval-action``, and what it waits on as
    ``x-approval-when``, in the OpenAPI document. Returns how many routes were marked. Run on the
    assembled app (``register_routes``)."""
    from fastapi.routing import APIRoute, iter_route_contexts

    marked = 0
    for route in iter_route_contexts(app.routes):
        declared = route.original_route
        if not isinstance(declared, APIRoute):
            continue
        action = getattr(route.endpoint, "__miserver_approval_action__", None)
        if not action:
            continue
        when = getattr(route.endpoint, "__miserver_approval_when__", None)
        if when not in WHEN_MARKERS:
            raise ValueError(f"{sorted(route.methods or ())} {route.path}: gated as {action!r} with no "
                             f"registered x-approval-when ({when!r})")
        extra = {**(declared.openapi_extra or {}), X_APPROVAL_ACTION: action, X_APPROVAL_WHEN: when}
        also = getattr(route.endpoint, "__miserver_approval_also__", ())
        if also:
            # 055 D36: the route's other gated actions, each with what it waits on (checked before the primary).
            extra[X_APPROVAL_ALSO] = [{"action": a, "when": w} for a, w in also]
        declared.openapi_extra = extra
        # An included route's effective context COPIES openapi_extra when it is built, and
        # walking the table builds it; set both so the generator reads the marker.
        effective = getattr(route, "_route_context", None)
        if effective is not None:
            effective.openapi_extra = extra
        marked += 1
    return marked


# ── 044: the pending 202 declared on every gated route (FR-044.7, TD1) ─────────────────────────


@functools.cache
def _pending_union(model: Any) -> type[Any]:
    """`RootModel` of the pending envelope OR the route's own envelope, for a route whose own success
    is also 202. A `RootModel`, not a bare `Union`: FastAPI deep-merges a `responses` schema into the
    route's own `$ref`, and a bare union would read "own AND one of" (FTDD §6.4, measured). Cached, so
    the component name is stable."""
    from pydantic import RootModel, create_model

    from miserver.api.schemas.approval_answers import ApprovalPending
    from miserver.api.schemas.common import ApiResponse

    root: Any = RootModel[ApiResponse[ApprovalPending] | ApiResponse[model]]
    named: type[Any] = create_model(f"{model.__name__}OrPending", __base__=root)
    return named


def gated_responses(model: type[Any] | None, status_code: int | None = None) -> dict[int | str, Any]:
    """The `responses=` entry of a gated route: what an agent's call answers (`requires_approval_
    when_agent`'s 202, `X-miLLM-Approval: pending`). The one place it is declared; a guard over the
    live `gated_routes(app)` (`tests/unit/api/test_gated_responses.py`) fails a gated route without it.

    `status_code` is the route's own success status: 202 (a model load) makes the 202 a union of the
    pending answer and the route's own, told apart by the pending answer's required `approval_id`."""
    from miserver.api.schemas.approval_answers import ApprovalPending
    from miserver.api.schemas.common import ApiResponse

    if status_code == 202:
        if model is None:
            raise ValueError("a route whose own status is 202 must name its own answer model")
        own: Any = model
        return {202: {"model": _pending_union(own),
                      "description": "The model, or the pending approval (an agent's call)"}}
    return {202: {"model": ApiResponse[ApprovalPending],
                  "description": "Waiting for the operator (an agent's call)"}}
