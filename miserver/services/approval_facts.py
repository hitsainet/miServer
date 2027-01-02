"""The facts on each approval card (ENH-008; BUILD_SPEC §3.1 "Card facts").

One describer per gated action: ``async (values, session) -> {label: value}``. The labels are
the words the operator reads, in the order they are shown; the admin UI renders keys and values as
text, in this order. Each describer runs the route's own first refusal (an unknown model is the
route's 404 ``MODEL_NOT_FOUND``) BEFORE anything is stored, so an agent never files a request that
could only fail.

⚠ Never a lease id: the load and unload describers say only whether one was sent.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from miserver.core.errors import ModelBusyError, ModelNotFoundError, ModelNotLoadedError, ProbeNotFoundError

NOTHING_LOADED = "nothing (no model is loaded)"


async def _model(session: AsyncSession, model_id: int) -> Any:
    from miserver.db.repositories.model_repository import ModelRepository

    row = await ModelRepository(session).get_by_id(int(model_id))
    if row is None:
        raise ModelNotFoundError(f"Model with ID '{model_id}' not found",
                                 details={"model_id": model_id})
    return row


def _name(row: Any) -> str:
    return f"{row.name} (id {row.id})"


def _resident() -> Any | None:
    """The model being served now, from the loader's process state."""
    from miserver.ml.model_loader import LoadedModelState

    return LoadedModelState().current


def _wanted_gpu(request: Any) -> Any:
    """The card the load places by: `gpu_uuid` (G4, 2026-12-19) when sent, else `gpu`."""
    uuid = _field(request, "gpu_uuid")
    return uuid if uuid is not None else _field(request, "gpu")


def _gpu_words(request: Any, card: Any = None) -> str:
    if card is not None:  # G4: the card a `gpu_uuid` names, as the live enumeration read it when filed
        return f"{card.name} ({card.uuid}), this card only; checked again when the load runs"
    gpu = _field(request, "gpu")
    if gpu is None or gpu == "auto":
        return "automatic: the card with the most free memory that fits"
    if gpu == "all":
        return "split across every visible card"
    return str(gpu)


def _field(request: Any, name: str) -> Any:
    if isinstance(request, dict):
        return request.get(name)
    return getattr(request, name, None) if request is not None else None


async def _ceiling_words(row: Any, requested: Any) -> str:
    """The context ceiling the load will use, refused here as the load itself would refuse it."""
    import asyncio

    from miserver.core.config import settings
    from miserver.services import context_ceiling

    if not (getattr(row, "gguf_files", None) or []):
        if requested is not None:
            context_ceiling.validate_for_model(row, requested)  # raises: GGUF only
        return "not applicable (not a GGUF model)"
    await asyncio.to_thread(context_ceiling.validate_for_model, row, requested)
    ceiling, source = context_ceiling.effective(row, requested)
    return context_ceiling.words(ceiling, source, int(settings.GGUF_CONTEXT_LENGTH))


def _locked_now(row: Any) -> bool:
    return bool(getattr(row, "locked", False))


def _armed_probe_names() -> list[str]:
    from miserver.services.probe_runtime import ProbeRuntimeState

    return [getattr(p, "name", None) or p.probe_id for p in ProbeRuntimeState().armed()]


#: What a card says the load that follows does with what the unload detached (RR-1: nothing is
#: attached or activated again, a reload of the same model included).
AFTER_UNLOAD = "a later load does not attach or activate them again"
AFTER_RELOAD = "the reload does not attach or activate them again"


def _after_swap(new_row: Any) -> str:
    return f"they are not attached to or activated on {_name(new_row)}"


async def _unload_effects(session: AsyncSession, resident_row: Any | None, *,
                          after: str) -> dict[str, Any]:
    """What unloading the resident model takes with it, named, as it REALLY happens: the same
    read `unload_teardown.release_dependents` acts on (`read_dependents`), so the card cannot name
    something the unload leaves or leave out something it takes.

    RR-1 (2026-11-21): the unload detaches every attached SAE and deactivates every active circuit
    and profile (cluster) before the weights go. Before that fix it detached nothing, and these
    lines said so."""
    from miserver.services import unload_teardown

    found = await unload_teardown.read_dependents(session)
    probes = _armed_probe_names()

    def _listed(items: Any, what: str, tail: str) -> str:
        if what in found.unreadable:
            return ("could not be read now; the unload deactivates every active one "
                    "when it runs")
        if not items:
            return "none"
        return ", ".join(item.words() for item in items) + f"; {tail}"

    return {
        "SAEs it detaches": _listed(
            found.saes, "sae", "detached before the weights are released (hooks removed, GPU "
            f"memory freed); {after} (POST /api/saes/{{sae_id}}/attach attaches one)"),
        "Circuits it deactivates": _listed(found.circuits, "circuits", after),
        "Profiles it deactivates": _listed(found.profiles, "profiles", after),
        "J-Lens intervention profiles it deactivates": _listed(found.jlens_profiles, "jlens_profiles", after),
        "J-Lens lenses it unmounts": _listed(found.lenses, "lenses", after),
        "Armed probes it disarms": ", ".join(probes) if probes else "none",
        # 056 FR-056.29: the steering barriers go first (teardown step −2); a later load does not arm them again.
        "Steering barriers it disarms": _steering_barrier_words(),
        "Steering lock it releases": ("yes (the model is locked for steering now)"
                                      if resident_row is not None and _locked_now(resident_row)
                                      else "none"),
    }


def _steering_barrier_words() -> str:
    """056 FR-056.29: the barriers armed to steer, named, with "a later load does not arm them again"."""
    from miserver.services import barrier_steer_arming

    entries = barrier_steer_arming.armed_entries()
    if not entries:
        return "none"
    return (", ".join(f"{e.name} (id {e.probe_id}) at layer {e.layer}" for e in entries)
            + "; disarmed before the weights are released; a later load does not arm them again")


def _refuse_weights_origin(row: Any) -> None:
    """A weights-origin row is refused by every management load (it loads only through
    `POST /api/weights/load`): a card for it could only fail."""
    from miserver.core.errors import LoadThroughWeightsApiError

    origin = getattr(row, "weights_origin", None)
    if isinstance(origin, str) and origin:
        raise LoadThroughWeightsApiError(
            f"Model '{row.name}' holds weights from a checkpoint and is loaded only through "
            "POST /api/weights/load, where its files are verified.",
            details={"model_id": row.id, "weights_origin": origin, "operation": "load"})


async def model_load(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    import asyncio

    from miserver.services import resident_reload

    row = await _model(session, values["model_id"])
    _refuse_weights_origin(row)
    request = values.get("request")
    requested = _field(request, "context_ceiling")
    ceiling = await _ceiling_words(row, requested)
    resident = _resident()
    # The load's own rule (`resident_reload`, the one `ModelService.load_model` applies): the
    # resident named again is a reload when it changes the ceiling or the card, and refused HERE,
    # before anything is filed, when it changes nothing (2026-11-21: a card once promised a load
    # at max that the action could only refuse as "already loaded").
    card = None
    if _field(request, "gpu_uuid") is not None:  # refused before anything is filed, as the load would refuse it
        from miserver.ml.gpu_placement import require_live_gpu_uuid

        card = await asyncio.to_thread(require_live_gpu_uuid, _field(request, "gpu_uuid"))
    plan = await asyncio.to_thread(
        resident_reload.compare, row, resident, requested, _wanted_gpu(request))
    if plan is not None and not plan.reload:
        raise resident_reload.already_loaded(row, plan)
    facts: dict[str, Any] = {
        "Model": _name(row),
        "Repository": row.repo_id or row.local_path or "—",
        "Precision": getattr(row.quantization, "value", row.quantization),
    }
    if resident is None:
        facts["Unloads first"] = NOTHING_LOADED
    elif plan is not None:
        facts["Unloads first"] = f"this model, {_name(row)}: it is reloaded"
        facts["Reloads"] = _reload_words(plan, ceiling, values.get("request"), card)
    else:
        facts["Unloads first"] = f"{resident.model_name} (id {resident.model_id})"
    if resident is not None:
        resident_row = row if plan is not None else await _resident_row(session, resident)
        facts.update(await _unload_effects(
            session, resident_row, after=AFTER_RELOAD if plan is not None else _after_swap(row)))
    facts["Graphics card"] = _gpu_words(values.get("request"), card)
    facts["Context ceiling"] = ceiling
    facts["Lease"] = ("sent by the agent; kept hidden and checked again when the load runs"
                      if values.get("x_miserver_lease") else "none sent")
    return facts


async def _resident_row(session: AsyncSession, resident: Any) -> Any | None:
    from miserver.db.repositories.model_repository import ModelRepository

    try:
        return await ModelRepository(session).get_by_id(int(resident.model_id))
    except Exception:  # noqa: BLE001 - the lock line says "none"; never blocks filing
        return None


def _reload_words(plan: Any, ceiling: str, request: Any, card: Any = None) -> str:
    from miserver.services import resident_reload

    window = (f"a {plan.window_now:,}-token window" if plan.window_now
              else "its current window")
    now = (f"this model is loaded with {window} (ceiling "
           f"{resident_reload.ceiling_words(plan.ceiling_now)}) on "
           f"{resident_reload.cards_words(plan.gpu_indices)}")
    after: list[str] = []
    if resident_reload.CHANGE_CEILING in plan.changes:
        after.append(f"with {ceiling}")
    if resident_reload.CHANGE_PLACEMENT in plan.changes:
        after.append(f"on {_gpu_words(request, card)}")
    return (f"{now}; after approval it is unloaded (requests already running are given time "
            f"to finish) and loaded again {' and '.join(after)}")


async def model_context_write(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """The card for PUT /api/models/{id}/context-ceiling: the ceiling now and after."""
    import asyncio

    from miserver.core.config import settings
    from miserver.services import context_ceiling

    row = await _model(session, values["model_id"])
    requested = _field(values.get("request"), "context_ceiling")
    await asyncio.to_thread(context_ceiling.validate_for_model, row, requested)
    server_default = int(settings.GGUF_CONTEXT_LENGTH)
    now = getattr(row, "context_ceiling", None)
    return {
        "Model": _name(row),
        "Context ceiling now": context_ceiling.words(
            now, context_ceiling.SOURCE_MODEL if now is not None else context_ceiling.SOURCE_SERVER,
            server_default),
        "After approval": context_ceiling.words(
            requested,
            context_ceiling.SOURCE_MODEL if requested is not None
            else context_ceiling.SOURCE_SERVER,
            server_default),
        "Takes effect": ("at the model's next load, the OpenAI path's automatic loads included; "
                         "a loaded model keeps its window until then"),
        **_context_write_resident_words(row),
    }


def _context_write_resident_words(row: Any) -> dict[str, Any]:
    """For the loaded model: the window it keeps, and that ONE load applies the new ceiling (a
    load of the resident that changes its ceiling reloads it, `resident_reload`)."""
    from miserver.services import resident_reload

    resident = _resident()
    if resident is None or resident.model_id != row.id:
        return {}
    window = int(getattr(resident, "context_length", 0) or 0)
    return {"Loaded now": (
        f"yes, with {f'a {window:,}-token window' if window else 'its current window'} (ceiling "
        f"{resident_reload.ceiling_words(resident_reload.loaded_ceiling(resident))}); to apply the "
        f"new ceiling now, load it again (POST /api/models/{row.id}/load): that one approval "
        "reloads it")}


async def model_unload(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    row = await _model(session, values["model_id"])
    resident = _resident()
    if resident is None or resident.model_id != row.id:
        # The unload's own refusal, before anything is filed: the card said "Loaded now: no
        # (unloading it changes nothing)" and the approved unload could only fail (2026-11-21).
        raise ModelNotLoadedError(
            f"Model {row.id} is not currently loaded",
            details={"model_id": row.id,
                     "loaded_model_id": resident.model_id if resident is not None else None,
                     "fix": "Nothing to unload. miserver_list_models shows which model is "
                            "loaded; unload that one, or load this one."})
    return {
        "Model": _name(row),
        "Loaded now": "yes",
        **(await _unload_effects(session, row, after=AFTER_UNLOAD)),
        "Lease": ("sent by the agent; kept hidden and checked again when the unload runs"
                  if values.get("x_miserver_lease") else "none sent"),
    }


async def model_delete(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    row = await _model(session, values["model_id"])
    resident = _resident()
    if getattr(row.status, "value", row.status) == "loaded" or (
            resident is not None and resident.model_id == row.id):
        # The delete's own refusal (`ModelService.delete_model`), before anything is filed: a card
        # for a loaded model could only fail (2026-11-21).
        raise ModelBusyError(
            f"Cannot delete model {row.id} while it is loaded. Unload it first.",
            details={"model_id": row.id,
                     "fix": "Unload it first (miserver_unload_model), then delete it."})
    size = row.disk_size_mb
    return {
        "Model": _name(row),
        "Repository": row.repo_id or row.local_path or "—",
        "Size on disk": f"{size:,} MB" if size else "unknown",
        "Warning": "A deleted model cannot be recovered; it has to be downloaded again.",
    }


def _limits_words(limits: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("max_armed", "max_behaviours", "decode_budget", "prefill_budget"):
        value = limits.get(key)
        if isinstance(value, dict) and "value" in value:
            value = f"{value['value']} {value.get('unit', '')}".strip()
        out[key] = "global default" if value is None else value
    return out


async def _recommended_words(session: AsyncSession, row: Any, current: dict[str, Any],
                             digest: Any) -> Any:
    """What approving the recommendation would write now (`probe_limits.set_limits`): the budgets in per
    cent, `max_behaviours` cleared (D83), `max_armed` kept at its stored value."""
    from miserver.core.config import settings
    from miserver.services import probe_limits
    from miserver.services.probe_limit_recommendation import recommend, settings_snapshot

    try:
        measurement = await probe_limits.latest_measurement(session, row)
        rec = recommend(row, measurement, settings_snapshot(settings))
    except Exception:  # noqa: BLE001 - the card says so; never blocks filing
        return "could not be computed now; miServer recomputes it when this runs"
    if rec is None:
        return ("no recommendation: this model has no capacity measurement, so the approval "
                "will be refused when it runs")
    v = rec["values"]
    kept = current.get("max_armed")
    words: dict[str, Any] = {
        "max_armed": f"{'global default' if kept is None else kept} (kept)",
        "max_behaviours": "cleared (not enforced since D83)",
        "decode_budget": f"{float(v['decode_budget_pct']):g} pct",
        "prefill_budget": f"{float(v['prefill_budget_pct']):g} pct",
    }
    if digest and digest != rec["recommendation_digest"]:
        words["changed"] = ("the recommendation has changed since it was read (digest now "
                            f"{rec['recommendation_digest'][:12]}…): the approval will be refused "
                            "when it runs")
    return words


async def probe_limits_write(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    from miserver.services import probe_limits

    row = await _model(session, values["model_id"])
    body: Any = values.get("request")
    requested: dict[str, Any] = (body.model_dump() if hasattr(body, "model_dump")
                                 else dict(body or {}))
    current: dict[str, Any] = {}
    try:
        capacity = await probe_limits.capacity(session, row)
        current = dict(capacity.get("configured") or {})
    except Exception:  # noqa: BLE001 - the card says it could not read them; never blocks filing
        current = {}
    approving = requested.get("source") == "recommended-approved"
    facts: dict[str, Any] = {
        "Model": _name(row),
        "Current limits": _limits_words(current) if current else "could not be read",
        # An approval writes the RECOMPUTED recommendation, never the body's values: the card showed
        # the body's (absent) budgets as "global default" while miServer was about to write 5 pct
        # (train S-1, 2026-11-28).
        "Requested limits": (await _recommended_words(session, row, current,
                                                      requested.get("recommendation_digest"))
                             if approving else _limits_words(requested)),
        "Source": requested.get("source") or "operator",
    }
    if approving:
        facts["Recommendation digest"] = requested.get("recommendation_digest")
        facts["Note"] = ("The requested limits are the recommendation recomputed when this was "
                         "requested. miServer recomputes it again when this runs and writes those "
                         "values; a changed recommendation is refused then.")
    facts["Reason"] = requested.get("reason") or "none given"
    return facts


async def capacity_measure(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    from miserver.services.probe_capacity_measure import refuse_unmeasurable

    row = await _model(session, values["model_id"])
    # The measurement's own refusals that waiting cannot clear (not resident, an engine with no
    # module tree), before anything is filed: the card said "no (the measurement needs it loaded
    # and will refuse)" and filed it anyway (2026-11-21). Armed probes can be disarmed while it
    # waits, so that refusal stays at run time.
    refuse_unmeasurable(row)
    resident = _resident()
    return {
        "Model": _name(row),
        "Loaded now": "yes",
        "Graphics card": str(getattr(resident, "device", "")) or "unknown",
        "What it does": "Runs the resident model on its graphics card to time each step and the "
                        "cost of each probe. Chat requests wait while it runs.",
    }


async def code_rule_import(values: dict[str, Any], _session: AsyncSession) -> dict[str, Any]:
    """The D4 code-rule card: every code document IN FULL, its hash, functions and runner
    contract, and the set's own case results. Runs every check import runs (it writes nothing),
    so an import that would be refused is refused now, with import's own error."""
    from miserver.rules import runner_contract as rc
    from miserver.services import rule_set_service

    raw = str(values.get("request_body") or "").encode("utf-8")
    prepared = rule_set_service.check(raw, declared_digest=values.get("digest"),
                                      origin=values.get("origin"))
    document = prepared.document
    modules = []
    for code_sha256, text in sorted((prepared.code_modules or {}).items()):
        try:
            parsed = rc.parse_code_document(code_sha256, text)
            functions = sorted(parsed.functions)
            source = parsed.source
        except Exception:  # noqa: BLE001 - already verified by check(); never hide the text
            functions, source = [], text
        modules.append({"code_sha256": code_sha256, "functions": functions,
                        "runner_contract": rc.contract_format(), "source": source})
    named = sorted({s.get("code_sha256") for s in document.get("signals") or []
                    if s.get("kind") == "code_rule" and s.get("code_sha256")})
    missing = [h for h in named if h not in (prepared.code_modules or {})]
    return {
        "Rule set": f"{document.get('name')} (behaviour {document.get('behaviour_key')})",
        "Digest": prepared.digest,
        "Version": values.get("version"),
        "Cases": f"{prepared.cases.passed} passed, {prepared.cases.unverified} not verifiable here",
        "Code rules named": ", ".join(named) if named else "none",
        "Code documents missing": (", ".join(missing) + " (those rules stay pending)"
                                   if missing else "none"),
        "Revocation": "miServer asks for each import; there is no revoked state here.",
        "code_modules": modules,
    }


def names_operator_code(values: dict[str, Any]) -> bool:
    """True when a rule-set import names operator code anywhere. Port of miWorkbench's
    ``names_operator_code``, FAILING CLOSED: any ``code_modules`` key, or any object anywhere
    whose ``kind`` is ``code_rule``. A body that is not JSON raises, and the gate then gates."""
    from miserver.rules.code_modules import names_operator_code as scan

    return scan(json.loads(str(values.get("request_body") or "")))


# ENH-006 D76: an agent's change to telemetry settings. Each describer runs the save's own
# validation (`runtime_settings.plan_changes`): a refused value — an endpoint with a user name or a
# query string, an environment-only key — answers the route's own 422 and is never stored.


def _setting_values(values: dict[str, Any]) -> tuple[dict[str, Any], list[str], Any]:
    """(values to set, keys to reset, reason) from any of the three environment write routes."""
    body: Any = values.get("body")
    data: dict[str, Any] = (body.model_dump() if hasattr(body, "model_dump")
                            else dict(body or {}))
    key = values.get("key")
    if key is not None and "value" in data:  # PUT /api/environment/{key}
        return {str(key): data.get("value")}, [], data.get("reason")
    if key is not None:  # DELETE /api/environment/{key}
        return {}, [str(key)], values.get("reason")
    return dict(data.get("values") or {}), list(data.get("reset") or []), data.get("reason")


async def telemetry_write(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    from miserver.services import runtime_settings

    to_set, to_reset, reason = _setting_values(values)
    # ENH-014 PW1 (FR-23): this describer runs only for an agent's write; one that also names an operator-only key
    # is refused here, before an approval is filed.
    runtime_settings.refuse_agent_keys([*to_set, *to_reset])
    return await runtime_settings.describe_save(session, to_set, to_reset, reason)


async def guard_setting_write(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """055 D36: an agent's write of a guard setting. The save's facts (key, value now, value requested) plus the
    probe-head ceiling the served model derives, so the operator sees what the override replaces."""
    from miserver.services import probe_head_ceiling, runtime_settings

    to_set, to_reset, reason = _setting_values(values)
    runtime_settings.refuse_agent_keys([*to_set, *to_reset])
    facts = await runtime_settings.describe_save(session, to_set, to_reset, reason)
    if any(str(k).strip().upper() == "PROBE_HEAD_MAX_BYTES" for k in [*to_set, *to_reset]):
        served = await probe_head_ceiling.served_bytes_for(session, None)
        facts["Ceiling derived from the served model"] = (
            f"{served} bytes" if served else "none (no model served, or its size is not measured)")
    return facts


def names_guard(values: dict[str, Any]) -> bool:
    """True when an environment write names a guard setting (`guard_setting_write`'s predicate)."""
    from miserver.services.runtime_settings import is_guard_key

    to_set, to_reset, _ = _setting_values(values)
    return any(is_guard_key(k) for k in [*to_set, *to_reset])


def names_telemetry(values: dict[str, Any]) -> bool:
    """True when an environment write names a telemetry setting (the gate's predicate). Read
    generously (`runtime_settings.is_telemetry_key`); a body it cannot read gates (it raises)."""
    from miserver.services.runtime_settings import is_telemetry_key

    to_set, to_reset, _ = _setting_values(values)
    return any(is_telemetry_key(k) for k in [*to_set, *to_reset])



# ENH-014 PW1 (BRD D7, migration 044): an agent's delete of recorded text. Counts and ids only, never text.


async def probe_session_delete(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`DELETE /api/probes/sessions/{session_id}`: the route's 404 first, then what would go."""
    from miserver.core.errors import ProbeSessionNotFoundError
    from miserver.db.repositories.probe_session_repository import ProbeSessionRepository

    session_id = str(values.get("session_id"))
    repo = ProbeSessionRepository(session)
    row = await repo.get(session_id)
    if row is None:
        raise ProbeSessionNotFoundError(f"No probe session {session_id}")
    counts = await repo.delete_counts(session_id)
    keep = values.get("events", "keep") != "delete"
    return {
        "Session": session_id,
        "Client session id": row.client_session_id or "none",
        "Served model": row.served_model or "unknown",
        "Turns it deletes": counts["turns"],
        "Recorded texts it deletes": counts["transcripts"],
        "Verdicts": (f"{counts['events']} kept, detached from the session" if keep
                     else f"{counts['events']} deleted"),
        "Can it be undone": "No: the users' text is gone for good",
    }


async def _batch_file(values: dict[str, Any], session: AsyncSession) -> Any | None:
    from miserver.db.repositories.batch_repository import BatchRepository

    return await BatchRepository(session).get_file(str(values.get("file_id")))


async def is_batch_output(values: dict[str, Any], session: AsyncSession) -> bool:
    """The gate's predicate for `DELETE /v1/files/{file_id}` (BC-5): true for a batch RESULT file
    (`purpose: batch_output`). An uploaded input file is not gated; an unknown file is not gated either
    (the route answers its own 404). A read that raises gates (the gate fails closed)."""
    from miserver.core.batch_values import FilePurpose

    row = await _batch_file(values, session)
    return row is not None and row.purpose == FilePurpose.BATCH_OUTPUT.value


async def batch_output_delete(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`DELETE /v1/files/{file_id}` of a result file: the route's own refusals first, then the file."""
    from sqlalchemy import or_, select

    from miserver.api.routes.openai.files import deletable_file
    from miserver.db.models.batch import Batch
    from miserver.db.repositories.batch_repository import BatchRepository

    row = await deletable_file(BatchRepository(session), str(values.get("file_id")))
    producer = (await session.execute(
        select(Batch.id).where(or_(Batch.output_file_id == row.id, Batch.error_file_id == row.id)).limit(1)
    )).scalar_one_or_none()
    return {
        "File": row.id,
        "File name": row.filename,
        "Kind": "a batch result file (generated text)",
        "Size": f"{row.bytes} bytes, {row.line_count} lines",
        "Batch that produced it": producer or "unknown",
        "Can it be undone": "No: unless a client downloaded it, the text exists nowhere else",
    }


# --- J-Lens (ENH-016 046 FR-046.12, FR-046.13): the route's own refusals first, then the card ------------------


async def _jlens_row(session: AsyncSession, lens_id: Any) -> Any:
    from miserver.services import jlens_store

    return await jlens_store.get_row(session, str(lens_id))


async def jlens_ungated_use(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`POST /api/jlens/lenses/{lens_id}/override`: a missing lens is the route's 404 and an open gate its 409, both
    before anything is filed."""
    from miserver.services import jlens_gate

    row = await _jlens_row(session, values.get("lens_id"))
    body = values.get("body")
    use_class = str(_field(body, "use_class"))
    gate_state = jlens_gate.state(row)
    jlens_gate.refuse_if_open(row, gate_state)
    return {
        "Lens": f"{row.slug} ({row.id})",
        "Lens SHA-256": row.lens_sha256 or "not known yet",
        "miWorkbench's gate": gate_state,
        "Use it allows": "watching (watchlists)" if use_class == "watch" else "intervening (intervention profiles)",
        "Reason given": str(_field(body, "reason") or ""),
        "Until": "revoked, or the lens file changes",
    }


async def jlens_override_revoke(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`DELETE /api/jlens/lenses/{lens_id}/override/{use_class}`: the route's 404s (lens, standing override) first."""
    from miserver.core.errors import JLensOverrideNotFoundError
    from miserver.services import jlens_gate

    row = await _jlens_row(session, values.get("lens_id"))
    use_class = str(values.get("use_class"))
    standing = await jlens_gate.standing_override(session, row.lens_sha256, use_class)
    if standing is None:
        raise JLensOverrideNotFoundError(
            "No standing override for this lens and use class.", details={"lens_id": row.id, "use_class": use_class})
    return {
        "Lens": f"{row.slug} ({row.id})",
        "Override": f"{standing.id}, granted by {standing.requested_by} ({standing.approval_id})",
        "Use it ends": "watching (watchlists)" if use_class == "watch" else "intervening (intervention profiles)",
        "What stops": "every use it allowed, at once; the answer names each",
    }


async def jlens_mount(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`POST /api/jlens/lenses/{lens_id}/mount`: a missing lens is the route's 404 before anything is filed."""
    from miserver.services import jlens_gate

    row = await _jlens_row(session, values.get("lens_id"))
    body = values.get("body")
    place_all = bool(_field(body, "place_all")) if body is not None else False
    return {
        "Lens": f"{row.slug} ({row.id})",
        "Lens SHA-256": row.lens_sha256 or "not known yet",
        "Its model": row.model_id or "not named",
        "Fitted layers": ", ".join(str(x) for x in (row.fitted_layers or [])) or "none recorded",
        "miWorkbench's gate": jlens_gate.state(row),
        "Places on the cards now": "every fitted layer" if place_all else "nothing until a use needs a layer",
        "Runs": "a short model pass for the semantic and round-trip checks; chat requests wait meanwhile",
    }


async def jlens_intervention_activate(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """`POST /api/jlens/profiles/{profile_id}/activate` (ENH-016 048 FR-048.6, FTID §3.8): a missing profile is the
    route's 404; then FR-048.5 steps 1-7 run on facts gathered now (`check_activation`, the same pure function the
    route's pipeline runs), so an activation that would refuse answers the refusal and nothing is filed (M29's
    sibling). The card names the lens, its gate, the override, the primitive, the layers, the budget and its
    acknowledgement, the incumbents checked and the evidence source."""
    from miserver.services import jlens_profile_service as svc

    row = await svc.get(session, str(values.get("profile_id")))
    body = values.get("body")
    acknowledged = bool(_field(body, "acknowledge_layer_budget")) if body is not None else False
    facts = await svc.gather_facts(session, row, acknowledged=acknowledged)
    result = svc.check_activation(facts)
    budget = result["budget"]
    evidence = row.evidence or {}
    reason = _field(body, "reason") if body is not None else None
    card = {
        "Profile": f"{row.name} ({row.id})",
        "Lens": f"{row.lens_id} ({row.lens_sha256[:12]})",
        "miWorkbench's gate": result["lens_gate"],
        "Override": (f"standing intervene override (approval {result['override_approval_id']})"
                     if result["ungated_override"] else "none needed"),
        "Primitive": row.primitive,
        "Layers": ", ".join(str(x) for x in result["layers"]),
        "Layer budget": f"{budget['requested']} of {budget['budget']} "
                        f"({'acknowledged' if budget['acknowledged'] else 'within budget'})",
        "Incumbents checked": "circuits, SAE profiles and clusters, manual steering, other J-Lens profiles: none",
        "Evidence": f"{evidence.get('record_key', 'unrecorded')} (rung {evidence.get('evidence_rung', '?')})",
        "Direction check": "recomputed now: pass",
    }
    if result.get("identity") == "not_checked":
        card["Lens identity"] = "not recorded (not_checked)"
    if reason:
        card["Reason"] = str(reason)
    return card


async def adapter_apply(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """The card for an agent's adapter apply (migration 050). Runs the apply's cheap refusals first, so a card is
    never filed for an apply that could only refuse: a model is loaded, no adapter is applied, the directory resolves
    inside a checkpoint root with its three files, and the adapter's base is the served model (D-09's rule, the one
    the apply runs again on the bytes it hashes)."""
    import asyncio
    import json

    from miserver.core.errors import AdapterAlreadyLoadedError, ModelNotLoadedError
    from miserver.services.adapter_artifact import (
        MANIFEST_FILE,
        require_base_match,
        resolve_adapter_dir,
    )
    from miserver.services.adapter_service import get_adapter_service, get_adapter_state

    resident = _resident()
    if resident is None:
        raise ModelNotLoadedError("adapter_apply refused: no model is loaded, so there is no base to apply it to")
    current = get_adapter_state().current
    if current is not None:
        raise AdapterAlreadyLoadedError(
            f"adapter_apply refused: {current.name!r} is applied; remove it first",
            details={"applied": current.name})
    path = _field(values.get("body"), "path")
    location = await asyncio.to_thread(resolve_adapter_dir, path, get_adapter_service().roots())
    base = await get_adapter_service().resident_base_for(resident)
    manifest: dict[str, Any] = {}
    try:
        with open(location.files[MANIFEST_FILE], "rb") as handle:
            parsed = json.loads(handle.read(1024 * 1024))
        manifest = parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        manifest = {}  # the apply reads and validates it; an unreadable manifest is refused there
    manifest_base = manifest.get("base") if isinstance(manifest.get("base"), dict) else None
    if manifest_base is not None:
        roots = get_adapter_service().roots()
        await asyncio.to_thread(require_base_match, manifest_base, base, roots)
    return {
        "Adapter": str(manifest.get("name") or location.root_relative),
        "Directory": f"{location.root_relative} (root {location.root_label})",
        "Trained on": str((manifest_base or {}).get("name") or "not recorded (checked when it is applied)"),
        "Served model now": f"{resident.model_name} (id {resident.model_id})",
        "Effect": "every answer changes until it is removed; mounted J-Lens lenses read stale "
                  "(adapter_applied) and probe verdicts read provisional",
    }


async def adapter_remove(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:  # noqa: ARG001
    """The card for an agent's adapter remove (migration 050). Refuses before filing when nothing is applied."""
    from miserver.core.errors import NoAdapterLoadedError
    from miserver.services.adapter_service import get_adapter_state

    current = get_adapter_state().current
    if current is None:
        raise NoAdapterLoadedError("adapter_remove refused: no adapter is applied")
    return {
        "Adapter": current.name,
        "Directory": current.root_relative,
        "Served model after": f"{current.base_name} (its base)",
    }


# 056 (ENH-019, FR-056.6, FTDD §6.8, IC-056-8): an agent's arm and disarm of a steering barrier.


async def barrier_steer_arm(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """Runs FR-056.5's gates (a refusal raises its typed error before anything is filed, M25), then the facts of
    IC-056-8: the same content the operator's confirm dialog renders (`GET /{probe_id}/steer/preview`)."""
    from miserver.services import barrier_steer_arming

    plan = await barrier_steer_arming.check(session, str(values["probe_id"]), values.get("alpha"))
    return await barrier_steer_arming.facts(session, plan)


async def barrier_steer_disarm(values: dict[str, Any], session: AsyncSession) -> dict[str, Any]:
    """What the barrier guards, since when, its counters (FR-056.28). A probe not armed to steer is described as such:
    the approved disarm then answers `changed: false`."""
    from miserver.db.models.probe import Probe
    from miserver.services import barrier_steer_arming

    probe_id = str(values["probe_id"])
    probe = await session.get(Probe, probe_id)
    if probe is None:
        raise ProbeNotFoundError(f"No probe {probe_id}", details={"probe_id": probe_id})
    row = await barrier_steer_arming._row(session, probe_id)
    live = {e.probe_id: e for e in barrier_steer_arming.armed_entries()}.get(probe_id)
    guards = ((probe.definition or {}).get("architecture") or {}).get("params", {}).get("concepts")
    return {
        "probe": {"id": probe_id, "name": probe.name},
        "guards": guards or probe.name,
        "state": "armed" if live is not None else (row.state if row is not None else "not armed to steer"),
        "layer": live.layer if live is not None else (row.layer if row is not None else probe.layer),
        "alpha": live.alpha if live is not None else (row.alpha if row is not None else None),
        "armed_since": row.armed_at.isoformat() if row is not None and row.armed_at is not None else None,
        "counters": barrier_steer_arming.counters_of(probe_id, row),
        "effect": "Removes a safety guard from every served reply at once; arming it again needs a fresh approval.",
    }
