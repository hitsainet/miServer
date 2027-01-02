---
sidebar_position: 2
title: Error Codes
---

# Error Codes

Machine-readable error codes returned by the management API in the [error envelope](/api/overview#the-management-envelope) (`error.code`), with their HTTP status. The `/v1` OpenAI-compatible endpoints translate the same conditions into OpenAI-format errors.

## Model errors

| Code | HTTP | Meaning |
|------|------|---------|
| `MODEL_NOT_FOUND` | 404 | No model with that ID |
| `MODEL_ALREADY_EXISTS` | 409 | Same repo + quantization already downloaded |
| `MODEL_LOAD_FAILED` | 500 | Load crashed — see server logs |
| `MODEL_NOT_LOADED` | 400 | The operation needs a loaded model, or an unload names a model that is not the loaded one. An agent's unload of a model that is not loaded is refused before an approval is filed |
| `MODEL_ALREADY_LOADED` | 409 | A load of the loaded model that would change nothing: the same context ceiling, and no other card. A load that changes either reloads the model. `details.fix` says what to send. 400 before 2026-11-21 |
| `MODEL_BUSY` | 409 | Operation conflicts with one in progress: a load is running, or the model is being unloaded (a second unload, or a load that would unload it again), or a weights operation (a checkpoint load or a serving pause) holds the resident weights (`details.reason: weights_operation`, `details.operation`). On `/v1` it is `503 model_busy`, typed `server_error`: the request is fine and succeeds once the other operation finishes, including a request for a model that is being unloaded |
| `MODEL_LOCKED` | 409 | Another model is locked for steering: a lock request, or a `/v1` request that would auto-load over it (`model_locked`). The management load and unload do not read it |
| `MODEL_LEASED` | 409 | A load, unload or swap while another holder leases the resident model. `details`: `holder`, `reason`, `expires_at`, `leased_model_id`, `leased_model_name`, `operation`, `target_model_id`. On `/v1` it is `409 model_leased`, typed `invalid_request_error` — never `model_locked`, even when the model is also locked. The holder proceeds by sending `X-miLLM-Lease` |
| `MODEL_NOT_RESIDENT` | 409 | A lease was requested on a model that is not the resident, loaded one; `details` name the resident model. On `/v1`, `model_not_resident` answers `X-miLLM-Load-Policy: refuse` for a model that is not resident: nothing loads |
| `LEASE_NOT_FOUND` | 404 | Renew or release with an unknown lease ID, or one for another model. The message says that a restart ends every lease |
| `LEASE_EXPIRED` | 409 | Renew or release with a lease ID that has ended; `details.end_reason` is `released`, `expired`, `model_unloaded` or `restart` |
| `INVALID_LEASE_REQUEST` | 400 | `holder` (1–128 chars), `reason` (1–512), `ttl_seconds` (1–7200, integer, never clamped) or the `X-miLLM-Lease` header is missing or out of bounds; `details.param` names it and the limit |
| `MODEL_LOADING` (`/v1`) | 503 | `X-miLLM-Load-Policy: refuse` and the model named is being loaded now; retry after `Retry-After` |

## `Retry-After` on every 503

Every response miServer sends with status `503`, on any route, carries a `Retry-After` header in whole
seconds (at least 1), except `AGENT_NO_MODEL`. The error envelope, type and code are unchanged — the header is the only
addition.

| Code | `Retry-After` |
|---|---|
| `QUEUE_FULL` | The [estimated wait](/api/management-api#queue-state-the-inference-block-of-apihealthdetailed) rounded up, at most `RETRY_AFTER_MAX_S` (60); `RETRY_AFTER_QUEUE_DEFAULT_S` (5) with no estimate |
| `MODEL_BUSY`, `MODEL_LOADING` | `RETRY_AFTER_LOAD_S` (15) for a load in progress; `RETRY_AFTER_UNLOAD_S` (5) for an unload |
| `MODEL_NOT_LOADED` | `RETRY_AFTER_NOT_LOADED_S` (30) — a retry succeeds only after a model is loaded |
| `INSUFFICIENT_MEMORY` (`/v1`) | `RETRY_AFTER_MEMORY_S` (30) |
| `HUB_UNAVAILABLE` | The hub circuit breaker's remaining recovery time (1 when it is closed) |
| `GET /api/health/ready` not ready | `RETRY_AFTER_READINESS_S` (5) |
| `WEIGHTS_TORN` | `RETRY_AFTER_WEIGHTS_TORN_S` (30) — serving returns after a late `commit-end` or a weights load |
| `AGENT_NO_MODEL` | None. It carries `x-should-retry: false` instead: waiting does not load a model |
| any other 503 | `RETRY_AFTER_FALLBACK_S` (10), added by a safety net that also logs `retry_after_defaulted` |

A refusal raised inside a stream whose `200` is already sent cannot carry a header; its in-stream
error event carries `"retry_after": <seconds>` instead.

## Resource errors

| Code | HTTP | Meaning |
|------|------|---------|
| `INSUFFICIENT_MEMORY` | 507 | A card the model would use cannot hold its weights, its KV cache at `TRANSFORMERS_MIN_CONTEXT` tokens, a request's working memory at that length and its CUDA context. `details.per_card` gives each card's free, weights, KV, working memory (`working_mb`), bitsandbytes staging (`staging_mb`) and context MiB; `details.working_memory` says how the working memory was sized (`method`: `traced` or `estimated`) and at how many tokens; `details.short_devices` names the short cards; `details.min_context_tokens` is the context the cache was sized at and `details.model_max_context_tokens` the model's own limit; `details.rebalance_passes` says how many times a split was re-planned before it was refused. An SAE attachment refused for memory carries `device`, `projected_mb`, `kv_reserve_mb`, `kv_context_tokens`, `working_reserve_mb` (the request working memory the load kept on that card) and `available_mb`. For a model whose KV cache miServer cannot size, the estimate exceeds what is free. A request on `/v1` that loads the model gets `503 insufficient_memory`. A request that runs a card out of memory while generating gets this code too, typed `invalid_request_error` on `/v1` (`503`; a stream ends with that error event and `[DONE]`), with `details.device`, `device_name`, `prompt_tokens`, `max_new_tokens` and `batch_rows`: send a shorter prompt or fewer `max_tokens` |
| `INSUFFICIENT_DISK` | 507 | Not enough disk for the download |
| `UNSUPPORTED_QUANTIZATION` | 400 | The load asks for a quantization its engine cannot apply (Q2 on a transformers checkpoint that is not already quantized) |
| `GPU_NOT_FOUND` | 404 | The `gpu` named in a load is not visible to miServer |
| `GPU_UUID_UNKNOWN` | 422 | The `gpu_uuid` named in a load is not a card miServer sees now (checked when the load is asked for and again when an approved load runs). `details.gpu_uuid` is the value sent; `details.live_gpu_uuids` lists every visible card's UUID |
| `SPLIT_NOT_HONOURED` | 409 | `"gpu": "all"` was requested, and at least one card would get none of the model: it is too full to take a share, or the model's whole layers leave it empty. `details.unused_devices` names the cards. `details.mapped_mb_by_device` shows the layout when it was worked out before loading; otherwise `details.landed_on_devices` shows where the model landed |
| `INVALID_GGUF_TENSOR_SPLIT` | 500 | `GGUF_TENSOR_SPLIT` does not name one proportion per card the GGUF split uses; only the setting fixes it |

## Download errors

| Code | HTTP | Meaning |
|------|------|---------|
| `DOWNLOAD_FAILED` | 502 | Upstream (HuggingFace) failure |
| `DOWNLOAD_CANCELLED` | 499 | Cancelled by user |
| `REPO_NOT_FOUND` | 404 | Repository doesn't exist |
| `GATED_MODEL_NO_TOKEN` | 401 | Gated repo, no token — accept the license and supply `hf_token` |
| `INVALID_HF_TOKEN` | 401 | Token rejected by HuggingFace |
| `SETTINGS_KEY_MISSING` | 409 | Saving the Settings page's Hugging Face token needs `SETTINGS_ENCRYPTION_KEY` (unset or under 32 characters); the message carries the command that creates it |
| `HF_TOKEN_INVALID_VALUE` | 400 | The value given to save is not a token (empty, `none`, whitespace inside, non-ASCII, over 256 characters); never echoed |
| `HF_TOKEN_NOT_CONFIGURED` | 404 | Token test asked for with no token at any tier |
| `HF_HUB_UNREACHABLE` | 503 | Token test could not reach Hugging Face — the token was not judged |
| `INVALID_LOCAL_PATH` | 400 | Local import path missing, malformed, or in a protected system directory |

## SAE & steering errors

| Code | HTTP | Meaning |
|------|------|---------|
| `SAE_NOT_FOUND` | 404 | No SAE with that ID |
| `SAE_NOT_ATTACHED` | 400 | The SAE the call needs is not attached: none is, or another one is (a profile or cluster bound to SAE X while SAE Y is attached). The message names the SAE needed and those attached; `details` carries them |
| `SAE_ALREADY_ATTACHED` | 409 | That exact `(sae_id, layer)` is already attached (re-attach is rejected; multi-SAE `attach_set` on other layers is fine); also raised deleting an attached SAE |
| `SAE_INCOMPATIBLE` | 400 | `d_in` doesn't match the loaded model's hidden size |
| `SAE_LOAD_FAILED` | 500 | Weight loading crashed |
| `INVALID_FEATURE_INDEX` | 400 | Feature index outside `[0, d_sae)` — `details` names the offender |
| `SAE_SET_INCOMPLETE` | 422 | Serving a cross-layer circuit but a member's layer has no (unique) attached SAE — `details.offenders` names each `{feature_idx, layer, sae_id?, reason?}` (Feature 12 multi-SAE) |
| `SAE_ENCODE_UNSUPPORTED` | 400 | The SAE's config states no encode rule miServer serves (an unknown architecture or activation, a TopK SAE on a sensing or probe slice, a hook point other than the residual stream, a weight orientation it cannot read). `details.reason` says which. Nothing is attached or armed. **Next:** re-export the SAE from miWorkbench with its encode fields, or use a residual-stream SAE; see [SAE management](/features/sae-management) |
| `STEERING_STRENGTH_OUT_OF_RANGE` | 400 | A steering value \|strength\| x intensity exceeds 300. `details` names `feature_idx`, `layer`, `value`, `intensity`, `max_intensity` and `where`. Nothing is applied. **Next:** dial at or below `max_intensity`, or lower the strength in miWorkbench and export again |
| `STEERING_SIGN_CONFLICT` | 400 | A version 2 document's member sign contradicts its strength. **Next:** export the document again from miWorkbench |
| `STEERING_SCOPE_NOT_SUPPORTED` | 400 | The document steers a scope other than `all` (every position); miServer serves only `all`. **Next:** export with scope `all` |
| `STEERING_UNIT_UNSUPPORTED` | 400 | The document's strength unit is not `raw_decoder_absolute`. **Next:** export in that unit |
| `DOCUMENT_VERSION_UNSUPPORTED` | 400 | A cluster, circuit or steering document at a version miServer does not read (it reads cluster and circuit 1 and 2, steering definition 1). **Next:** update miServer, or export the version it reads |
| `DOCUMENT_FIELD_REFUSED` | 400 | A version 1 document carries a key only a newer version defines (`details` names it), so reading it as v1 would drop it. **Next:** send the document at the version that defines the key |

:::note Steering value range: refused, never clamped (ENH-018)
Every steering value is checked against ±300 (`|strength| x intensity`; exactly 300 passes) on every path: setting a value, profile create and update, every import and export, activation, the per-request dial and the stored cluster and circuit dial. A value outside it is **refused** with `400 STEERING_STRENGTH_OUT_OF_RANGE` and nothing changes. Before ENH-018 the dial path clamped to ±200, which changed the direction of a multi-feature push. The stored cluster and circuit dials also refuse a value outside the authored `intensity_range` (`400 VALIDATION_ERROR`, `details.range`).
:::

## Profile errors

| Code | HTTP | Meaning |
|------|------|---------|
| `PROFILE_NOT_FOUND` | 404 | Unknown profile ID/name (including the per-request `profile` parameter) |
| `PROFILE_ALREADY_EXISTS` | 409 | Duplicate name |
| `PROFILE_INCOMPATIBLE` | 400 | Profile can't apply to the current configuration |
| `VALIDATION_ERROR` | 200† | Malformed import payload — steering entries that can't convert to `int→float` (returned in the envelope, `details.invalid_keys` names them) |
| `IS_CLUSTER_DOCUMENT` | 200† | A **cluster** definition/bundle was posted to `/api/profiles/import`; import it via `/api/clusters/import` instead (the flat profile format has no member/budget semantics) |

† Handler-level refusal returned inside the `{success:false, error}` envelope with HTTP 200 — see the [200-envelope note](#the-200-envelope-house-style) below.

## Probe identity errors

| Code | HTTP | Meaning |
|------|------|---------|
| `PROBE_IDENTITY_MISMATCH` | 409 | A definition's `identity` digest (or a recalibration's `decision_digest`) differs from the digest miServer recomputes. `details`: `field`, `carried`, `recomputed`, `algorithm`, `next_step`. Nothing is stored: re-export the definition from miWorkbench (`export_probe_definition`) |
| `PROBE_IDENTITY_ALGORITHM_UNKNOWN` | 409 | The definition's `identity.algorithm` is not one this server can verify. `details`: `algorithm`, `supported`, `next_step`. Refused rather than stored unverified |
| `LAYER_MEANING_CHANGED` | 409 | A probe, circuit or cluster profile imported before miServer resolved layers on the text decoder first, refused for arming, scoring and activation because, on the loaded model, one of its layer numbers now names a different module. On a model with a vision tower (Gemma 3 and 4, LLaVA, Qwen2.5-VL), the old resolver took the vision encoder's layers. A text-only model is never refused. `details`: `kind`, `id`, and `layers`, which lists each moved layer's `old_module_path` and `new_module_path`. Record the artefact again in miWorkbench and import the new one; the old row is kept |

## Probe head errors

Nonlinear probes (a definition plus a `.safetensors` weights file); see [Nonlinear Probes](/features/nonlinear-probes#refusals).

| Code | HTTP | Meaning |
|------|------|---------|
| `PROBE_ARCHITECTURE_UNSUPPORTED` | 422 | The definition's `architecture.type` is not one this server runs |
| `PROBE_ARCHITECTURE_CAPABILITY_MISMATCH` | 422 | The definition's `architecture.capabilities` differ from what miServer derives for its type; re-export the probe |
| `PROBE_HEAD_SIZE_MISMATCH` | 422 | The declared size does not fit the declared layout (`declared_size`), or the upload is not the declared size (`content_length`, `longer_than_declared`, `shorter_than_declared`) |
| `PROBE_HEAD_TOO_LARGE` | 413 | The head exceeds the ceiling of the model it reads. `details`: `declared`, `ceiling`, `ceiling_source`; `fix` names `PROBE_HEAD_MAX_BYTES` |
| `VALIDATION_ERROR` (`details.code` `PAYLOAD_TOO_LARGE`) | 422 | An imported document is larger than its bound, refused while it is counted, before it is parsed: a probe definition, a J-Lens profile or a steering profile past `PROBE_DEFINITION_MAX_BYTES` (`details.setting` names it), or a J-Lens watchlist entry past `PROBE_MAX_IMPORT_BYTES`. `details`: `max_bytes`, `bytes_read_at_least`, and for the setting `setting` and `fix` |
| `PROBE_HEAD_SHA_MISMATCH` | 422 | The uploaded file's SHA-256 is not the definition's |
| `PROBE_HEAD_TENSOR_MISMATCH` | 422 | The file's tensors differ from the declaration (`names`, `dtype`, `shape`, `offsets`, `header_length`), or a stored file is missing or no longer verifies at arm |
| `PROBE_HEAD_NOT_READY` | 409 | Arm, parity or recalibrate on a probe still waiting for its weights file |
| `PROBE_HEAD_NOT_EXPECTED` | 409 | An upload to a probe that takes no weights file |
| `PROBE_HEAD_CEILING_UNKNOWN` | 409 | The ceiling cannot be derived (model neither downloaded nor loaded, no override) |
| `INSUFFICIENT_STORAGE` | 507 | Not enough free space in `PROBE_HEADS_ROOT` for the weights file. `details`: `need_bytes`, `free_bytes` |

## Behaviour set errors

Every one of these is a management-route refusal and carries `error.next`, the MCP tool that resolves it (Feature 39).

| Code | HTTP | Meaning | `next` |
|---|---|---|---|
| `BEHAVIOUR_LIMIT` | 409 | No longer raised (2026-10-29, decision D83): there is no limit in behaviours; probes may slow each token by at most 5% of the model's own time, and `PROBE_BUDGET` refuses a set that does not fit. Kept here for older clients | `miserver_get_probe_limit_recommendation` |
| `BEHAVIOUR_VERSION_MIXED` | 409 | The behaviour's probes span several versions; arm one (`version`) or name the probes (`probe_ids`) | `miserver_arm_behaviour` |
| `INVALID_PROBE_SELECTION` | 400 | A `probe_ids` entry is not a probe of that behaviour | `miserver_list_probes` |
| `MODEL_CHANGED` | 409 | The loaded model changed while the set's gates ran; nothing was armed | `miserver_arm_behaviour` |
| `CATALOGUE_LIMIT` | 409 | A deployment limit (`PROBE_MAX_IMPORTED`, `PROBE_MAX_PER_BEHAVIOUR`, `RULE_SETS_MAX_IMPORTED`, `RULE_SET_MAX_SIGNALS`) would be passed | `miserver_delete_probe` (a rule-set limit names its own tool) |
| `RECOMMENDATION_CHANGED` | 409 | An approval named a recommendation that has since changed; nothing was written; `details` carry the new values | `miserver_get_probe_limit_recommendation` |
| `INVALID_CURSOR` | 400 | A page cursor this list did not issue | `miserver_list_probes` |
| `RULE_SET_INVALID` | 422 | The rule-set document is too large, is not strict JSON, does not match the vendored rule-set schema or names something it does not declare. `details.rule` says which; `details.pointer` or the signal / case says where — never the document's text | `miserver_validate_rule_set` |
| `RULE_PATTERN_UNSUPPORTED` | 422 | A pattern uses a construct the linear-time dialect refuses (a back-reference, look-around, …); `details` name the signal, the construct and its code-point position | `miserver_validate_rule_set` |
| `RULE_FORM_UNAVAILABLE` | 422 | A signal kind this miServer does not evaluate, or a validator id/version it does not register | `miserver_list_rule_validators` |
| `RULE_VECTORS_FAILED` | 422 | The rule set disagrees with one of its own cases; `details` name the case index and id, the column and the signal | `miserver_validate_rule_set` |
| `RULE_SET_DIGEST_MISMATCH` | 422 | The declared digest is not the document's identity (RFC 8785 + SHA-256) | `miserver_validate_rule_set` |
| `RULE_SET_NOT_FOUND` | 404 | No imported rule set has that id | `miserver_list_rule_sets` |
| `RULE_SET_IN_USE` | 409 | The rule set is attached to a behaviour that has an armed probe; clear the attachment or disarm first | `miserver_clear_behaviour_rule_signals` |
| `RULE_SET_BEHAVIOUR_MISMATCH` | 409 | A rule set keyed to another behaviour cannot be attached here | `miserver_list_rule_sets` |

`PROBE_LIMIT` (the armed-probe backstop, `next`: `miserver_disarm_behaviour`), `PROBE_BUDGET` (the cost of the whole set, every probe's own cost in `details.probes`; `next`: `miserver_get_probe_limit_recommendation`) and `INVALID_PROBE_SCORE_REQUEST` (`next`: `miserver_score_probes`) also carry `next`.

## Approval queue errors

An AI agent's request to a gated route waits on the [Approvals page](../features/approvals.md).
These codes are lower case, the same spelling as the other suite apps' approval queues.

| Code | HTTP | Meaning | `next` |
|---|---|---|---|
| `approval_operator_only` | 403 | An agent tried to approve or reject. Only the operator decides, on the Approvals page; nothing changed | — |
| `approval_not_found` | 404 | No approval request has that id | `miserver_list_approvals` |
| `approval_not_pending` | 409 | The request was already decided, or is running; `details.status` says which | `miserver_get_approval_status` |
| `approval_expired` | 409 | Nobody decided it in time; it will never run. The agent must ask again | `miserver_get_approval_status` |
| `approval_tampered` | 409 | The stored request no longer matches the digest taken when it was made; it ended `failed` and did not run | `miserver_get_approval_status` |
| `approval_executor_missing` | 409 | The request names a route this miServer no longer serves; reject it | — |
| `approval_batch_refused` | 409 | "Approve all settings changes" or "Approve all code rules" named a request that is not waiting or not of that kind (the two kinds are never mixed); `details.refused` lists each one and why. Nothing in the batch was approved | `miserver_list_approvals` |

## Circuit & sensing errors

Circuit serving spans several SAEs and carries an evidence rung; several of these are **handler-level refusals returned in the envelope with HTTP 200** (see the note below) rather than HTTP error statuses, so the client can surface the rung/contention and re-send with an acknowledgement.

| Code | HTTP | Meaning |
|------|------|---------|
| `CIRCUIT_NOT_FOUND` | 404 | No circuit with that ID |
| `UNVALIDATED_CIRCUIT` | 200† | Activating a circuit below rung 2 (`CAUSALLY_VALIDATED`) without acknowledgement — re-send with `acknowledge_unvalidated=true`. The payload carries the evidence rung so the override is deliberate |
| `CIRCUIT_LAYER_CONTENTION` | 200† | The circuit's layers are already served by another active circuit. `details` names the incumbent(s) and the measured hazard; overridable with `allow_layer_overlap=true` **unless** a same-key collision (`colliding_keys` present) makes it non-overridable |
| `NO_ACTIVE_CIRCUIT` | 200† | An operation needing an active circuit (e.g. `PUT /api/circuits/active/intensity`) was called with none serving |
| `AMBIGUOUS_ACTIVE_CIRCUIT` | 200† | Several circuits serve, so there is no single "active circuit" to dial — `details.active_circuits` lists them; deactivate all but one, or dial through the owning cluster |
| `SAE_SET_INCOMPLETE` | 422 | A circuit member's layer has no (unique) attached SAE (also listed under SAE & steering above) |
| `CIRCUIT_SENSING_EVENT_NOT_FOUND` | 404 | Circuit **edge** sensing event id that doesn't exist (pruned, cleared, or never existed) |
| `SENSING_EVENT_NOT_FOUND` | 404 | Cluster **co-activation** sensing event id that doesn't exist |
| `SENSING_THRESHOLD_MISSING` | 400 | Sensing refuses to arm: a cluster member has no usable `max_activation` (`details.members` lists them), so its firing threshold cannot be computed. **Next:** export the cluster again from miWorkbench with the statistic |

† Handler-level refusal in the envelope with HTTP 200 — see below.

### The 200-envelope house style

Most errors map to an HTTP error status. A few **circuit refusals** deliberately do not: `UNVALIDATED_CIRCUIT`, `CIRCUIT_LAYER_CONTENTION`, `NO_ACTIVE_CIRCUIT`, `AMBIGUOUS_ACTIVE_CIRCUIT` (and the profile import guards `VALIDATION_ERROR` / `IS_CLUSTER_DOCUMENT`) return **HTTP 200** with the standard `{success:false, data:null, error:{code, message, details}}` envelope. These are *decisions the handler makes about a well-formed request* — an evidence-rung gate, a layer-contention gate, "no/ambiguous active circuit" — rather than malformed input or a missing resource. The `code` is still stable and machine-readable; clients must branch on `success`/`error.code`, not on the HTTP status, for these. The rich `details` (the rung, the incumbent, the measured hazard) is what lets the caller re-send with `acknowledge_unvalidated` or `allow_layer_overlap`.

## J-Lens errors

Jacobian lens (J-Lens) lenses, watchlists and intervention profiles answer real HTTP statuses with
`{error: {code, message, details}}`. Each feature page explains when its codes occur:
[lenses](/features/jlens-lenses#errors), [watchlists](/features/jlens-watchlists) and
[intervention profiles](/features/jlens-intervention-profiles#errors).

| Code | HTTP | Meaning |
|------|------|---------|
| `JLENS_NOT_FOUND` | 404 | No lens with that id, or a profile names a lens that is not imported |
| `JLENS_IMPORT_SOURCE` | 400 | An import named not exactly one source (Hub, server path or handoff) |
| `JLENS_PATH_OUTSIDE_ROOT` | 400 | A server path outside `JLENS_ROOT` |
| `JLENS_UNSAFE_FILE` | 422 | The file is not a weights-only archive; nothing in it ran |
| `JLENS_HUB_INDEX_INVALID` | 422 | A Hub document import: the lens directory has no readable `documents-index.json`, or it does not list the file; `details.reason` says which |
| `JLENS_HUB_LENS_NOT_HELD` | 409 | A Hub profile or watchlist binds a lens miServer has not imported: import the lens from the same repository and path first |
| `JLENS_SHA256_MISMATCH` | 422 | The bytes are not the digest named, or the file changed on disk: delete and import again |
| `JLENS_VALIDATION_FAILED` | 422 | A validation check failed or did not run; `details.class` names it |
| `JLENS_ENGINE_UNSUPPORTED` | 400 | The engine cannot read a lens (a GGUF model under llama.cpp) |
| `JLENS_IDENTITY_MISMATCH` | 409 | The lens was fitted on other weights than those served |
| `JLENS_NOT_BASE_WEIGHTS` | 409 | An adapter or another change is on the base weights |
| `JLENS_NOT_MOUNTED` | 409 | The lens is not mounted |
| `JLENS_IN_USE` | 409 | The lens is mounted or in use, or the watchlist is armed; `details.uses` names the uses |
| `JLENS_LENS_STALE` | 409 | The served weights changed since the mount; a watch or intervention refuses a stale lens (a readout does not) |
| `JLENS_UNGATED`, `JLENS_NO_GO` | 409 | Watching or intervening with no open gate and no standing override for that use |
| `JLENS_OVERRIDE_NOT_NEEDED` | 409 | The gate already opens this use |
| `JLENS_OVERRIDE_NOT_FOUND` | 404 | No override stands for this use |
| `JLENS_LAYER_NOT_FITTED` | 400 | A requested layer has no matrix in the lens |
| `JLENS_READOUT_INPUT` | 400 | A readout's input is not exactly one of text or token ids, or is out of range |
| `JLENS_FINAL_NORM_UNRESOLVED` | 409 | The served model exposes no final norm the readout can apply |
| `JLENS_RECIPE_UNSUPPORTED` | 422 | The lens's stored recipe names an aggregation miServer does not mount (`details.aggregation`); refused at import and at mount. **Next:** fit the lens again in miWorkbench with a supported aggregation |
| `WATCHLIST_UNSCORABLE` | 422 | A watchlist entry cannot be scored as miWorkbench scored it; `details` names each problem |
| `WATCHLIST_DEFINITION_UNKNOWN` | 422 | miServer does not hold the scoring definition the entry names |
| `WATCHLIST_CONFLICT` | 409 | The same entry is already imported, or the name is taken under `on_conflict=fail` |
| `WATCHLIST_NOT_FOUND` | 404 | No watchlist with that id |
| `WATCH_EVENT_NOT_FOUND` | 404 | No recorded watch result with that id (never recorded, or cleared) |
| `WATCHLIST_OVER_BUDGET` | 409 | Arming would exceed the shared probe cost budget, or its cost could not be measured (`details.reason`) |
| `WATCHLIST_PARITY_FAILED` | 409 | The resident model does not reproduce miWorkbench's scores; `details.worst` names the vector and concept |
| `JLENS_PROFILE_NOT_FOUND` | 404 | No intervention profile with that id |
| `JLENS_PRIMITIVE_UNSUPPORTED` | 422 | A primitive other than additive, projective ablation, clamp or coordinate swap |
| `JLENS_DIRECTION_BASIS_UNSUPPORTED` | 422 | A direction basis miServer cannot recompute, or directions whose shape does not fit it |
| `JLENS_DIRECTION_MISMATCH` | 422 | A direction does not match its stated digest or miServer's recomputation |
| `JLENS_SWAP_DIRECTIONS_TOO_SIMILAR` | 422 | A swap pair's directions have a cosine above 0.99 |
| `JLENS_WRITE_SCOPE_UNSUPPORTED` | 422 | A profile's write scope cannot be served: not a linear primitive, or the block's write matrices cannot be found |
| `JLENS_PROFILE_ACTIVE` | 409 | A profile's scope was changed while it is active |
| `JLENS_LAYER_BUDGET` | 422 | The profile asks for more layers than the budget; activate again with `acknowledge_layer_budget: true` |
| `JLENS_LAYER_CONTENTION` | 409 | A layer is held by another J-Lens profile, a circuit, an SAE profile, a cluster or a manual steer (and the reverse); never overridable |

With them, `MODEL_NOT_RESIDENT` (409) and `INSUFFICIENT_MEMORY` (507, `details.gpu_uuid` names the card).

## Attachable weights errors

Raised by the `/api/weights` routes (weight attachment and the step barrier, checkpoints, adapter
serving). No refusal ever carries a token, an attachment ID or a path outside the checkpoint roots.

### Attachment, step barrier and tokens

| Code | HTTP | Meaning |
|------|------|---------|
| `WEIGHTS_UNAUTHORIZED` | 401 | A gated weights call without a valid bearer token. The response carries `WWW-Authenticate: Bearer`. `details.reason`: `missing` (no `Authorization: Bearer` header), `invalid_token`, `no_tokens_configured` (`WEIGHTS_TOKENS` is empty, so the gate fails closed) or `tokens_malformed` (the setting does not parse; the server log names the faulty entry) |
| `WEIGHTS_FORBIDDEN` | 403 | The token's role may not perform this call; `details.required_roles` names the roles that may |
| `NOT_ATTACHMENT_HOLDER` | 403 | A holder-only call whose `X-miLLM-Attachment` is missing or names another attachment, or whose token label is not the one that attached |
| `ALREADY_ATTACHED` | 409 | A trainer holds the resident weights (active or stale); `details` name its role, label, state, `attached_at` and the refused operation. On `/v1` an auto-load refused for this reason is `409 already_attached`, typed `invalid_request_error` |
| `WEIGHTS_UNSAVED` | 409 | A `/v1` request named a model other than the resident while the resident weights carry commits no checkpoint records (commits since the weights were last loaded or last saved). Answering it would auto-load the other model and discard those commits, so nothing is loaded or unloaded. `details`: `operation` (`auto_load`), `resident` (its served name), `resident_model_id`, `unsaved_commits`, `requested_model`, `requested_model_id`, `recovery`. Save the commits (`POST /api/weights/save`, as the attachment holder) or replace them deliberately (`POST /api/weights/load`, or the management load `POST /api/models/{id}/load`); either clears it. On `/v1`, `409 weights_unsaved` typed `invalid_request_error`; the message carries the same names and count (decision D-45) |
| `NOT_ATTACHABLE` | 400 | The resident model cannot be attached. `details.reason`: `gguf`, `quantized`, `dtype`, `not_on_gpu`, `continuous_batching_running`, `allocator` (not loaded as an attachable load), `concurrency` (`MAX_CONCURRENT_REQUESTS` above 1) or `model_transition` (a load, unload or internal write in progress); `details.parameter` names the first offending tensor where there is one |
| `NOT_ATTACHED` | 409 | A holder-only call while nothing is attached |
| `NOT_QUIESCED` | 409 | `commit-begin` while serving, or `resume` while a quiesce is still draining (`details.reason: quiesce_in_progress`); a `resume` while serving is a no-op success |
| `ALREADY_QUIESCED` | 409 | `quiesce` while already quiesced |
| `NO_OPEN_COMMIT` | 409 | `commit-end` with no open commit, or from someone other than its owner |
| `ATTACHMENT_NOT_STALE` | 409 | `clear-stale` against an attachment that is still sending heartbeats |
| `WEIGHTS_NOT_CLEAN` | 409 | The operation needs clean weights and a commit is open (`writing`) or the weights are `torn`; `details.weights_state` says which. A holder that re-attached after a watchdog tear gets this from `commit-begin` and `resume` (it is checked before the holder check) |
| `WEIGHTS_TORN` | 503 | The resident weights were left mid-write and are not served. A late `commit-end` from the writer or a load through `POST /api/weights/load` restores serving. On `/v1`, `503 weights_torn` typed `server_error`, with `Retry-After` |
| `PAUSE_IN_PROGRESS` | 409 | A serving pause (a save snapshot, an adapter load or unload) is in progress, so a `commit-begin`, a second pause or a concurrent save is refused; `details.operation` names the pause. No `Retry-After` (a 409) |
| `BARRIER_UNAVAILABLE` | 409 | Serving cannot be paused under this deployment's settings. `details.reason`: `cbm` (continuous batching is enabled and generates without the request slot) or `concurrency` (`MAX_CONCURRENT_REQUESTS` above 1). A retry does not help; change the setting |

### Checkpoints

| Code | HTTP | Meaning |
|------|------|---------|
| `INVALID_RUN_ID` | 400 | A `run_id` outside the save rule or the load rule, or too long for a model name; `details`: `run_id`, `pattern` |
| `MANIFEST_FIELD_NOT_CALLERS` | 400 | The save request sets manifest fields that miServer writes itself; `details.fields` names them |
| `INVALID_MANIFEST` | 400 | A manifest fails the vendored schema; `details.errors[]` gives each `json_path` and `message` |
| `CHECKPOINT_EXISTS` | 409 | A checkpoint already exists at that step; `details.path` |
| `CHECKPOINT_AMBIGUOUS` | 409 | The run exists under more than one checkpoint root (`WEIGHTS_CHECKPOINT_DIR` and `WEIGHTS_CHECKPOINT_READ_ROOTS`); `details.roots` |
| `INSUFFICIENT_STORAGE` | 507 | Free disk below the checkpoint's estimate times `WEIGHTS_SAVE_FREE_SPACE_FACTOR`, refused before serving pauses; `details`: `need_bytes`, `free_bytes`, `factor` |
| `CHECKPOINT_WRITE_FAILED` | 500 | Writing the checkpoint failed after the snapshot; nothing was published. `details`: `stage`, `error_id` |
| `INVALID_CHECKPOINT_PATH` | 400 | The path resolves outside every checkpoint root; `details.input` is what was sent, never the resolved path |
| `CHECKPOINT_NOT_FOUND` | 404 | No checkpoint by that name or path |
| `CHECKPOINT_HASH_MISMATCH` | 422 | The weights file's SHA-256 differs from the manifest (`expected`, `actual`), or it changed after hashing (`changed_since_hash: true`). Nothing was written |
| `CHECKPOINT_NOT_LOADABLE` | 400 | A verified checkpoint miServer will not load as it stands. `details.reason`: `dtype` (weights not 16-bit; never cast silently) or `remote_code` (its config names custom code and the request did not set `trust_remote_code: true` with an operator token) |
| `WEIGHTS_LOAD_FAILED` | 500 | A weights load failed after its first write; the weights are `torn`. `details`: `stage`, `weights_state`, `error_id` |
| `LOCAL_PATH_REGISTERED` | 409 | The checkpoint directory is already registered as a plain local model; delete or re-register that model first (`details.model_id`) |
| `LOAD_THROUGH_WEIGHTS_API` | 409 | A checkpoint model named by the management load or by `/v1`; it loads only through `POST /api/weights/load`, which verifies its hash. `details`: `model_id`, `weights_origin` |
| `MODEL_NAME_TAKEN` | 409 | Another model already uses the name a checkpoint or a new registration needs (a taken `custom_name`); `details.name`, `details.model_id` |
| `NOT_INSTANTIABLE` | 400 | Reserved for instantiate, which is deferred |

### Adapters

| Code | HTTP | Meaning |
|------|------|---------|
| `ADAPTER_NOT_SERVABLE` | 400 | The resident model cannot serve an adapter. `details.reason`: `engine` (GGUF), `quantization` or `cbm` (continuous batching enabled) |
| `ADAPTER_INVALID` | 400 | The adapter directory is outside the checkpoint roots, a file is missing or not a regular file, or the manifest names a scaling miServer does not implement. The path is never echoed beyond the root |
| `ADAPTER_MANIFEST_INVALID` | 400 | `adapter_manifest.json` fails the vendored schema; each failing field is named |
| `ADAPTER_HASH_MISMATCH` | 400 | The adapter weights' SHA-256 differs from the manifest; `details`: `expected`, `actual`. Nothing reached the GPU |
| `ADAPTER_BASE_MISMATCH` | 400 | The manifest names another base model (name or manifest hash); both identities in `details` |
| `ADAPTER_SHAPE_MISMATCH` | 400 | A target module is missing, not linear, the wrong shape or rank, fused by transformers, or the adapter carries tensors other than LoRA's A and B. `details.reason` and the first offender with both shapes |
| `ADAPTER_SCHEMA_NOT_VENDORED` | 409 | The adapter manifest schema is not installed, so every adapter load is refused |
| `ADAPTER_ALREADY_LOADED` | 409 | Another adapter is applied (named in `details`); unload it first |
| `NO_ADAPTER_LOADED` | 409 | Adapter unload with nothing applied |
| `ADAPTER_BASE_CHANGED` | 409 | The base model was replaced between verification and the pause; nothing was applied |
| `ADAPTER_INSTALL_FAILED` | 500 | Installing the adapter failed partway and every installed hook was removed; `details.reason`, `details.error_id` |
| `ADAPTER_APPLIED` | 409 | Probe parity (a comparison against the base) refused while an adapter is applied; `details.adapter` names it |

## General

| Code | HTTP | Meaning |
|------|------|---------|
| `VALIDATION_ERROR` | 422 | Request body failed schema validation (also FastAPI's native 422s). A few handlers also return this code in a 200 envelope for semantic input problems — see the [200-envelope note](#the-200-envelope-house-style) |
| `CONTEXT_LENGTH_EXCEEDED` | 400 | A `/v1` request whose prompt plus `max_tokens` (or an embeddings input) is longer than the model's context window. `details` carries `max_context_tokens`, `requested_tokens`, `prompt_tokens` and `max_tokens`. On `/v1` it is `400 context_length_exceeded`, typed `invalid_request_error`; a streamed request is refused before its stream starts. Retrying unchanged cannot succeed: shorten the prompt or ask for fewer `max_tokens` |
| `GENERATION_ABANDONED` | 499 | The client of a `/v1/chat/completions` or `/v1/completions` request disconnected before the answer was ready, so miServer stopped generating (within about one token) and released the model for the next request. Nobody receives this response; the server logs `generation_abandoned` with the tokens generated and the time spent |

## Coding-agent errors

These refuse a coding agent's request before its answer starts.

Under `/v1/messages`, every error has the form that agent expects:
`{"type": "error", "error": {"type": ..., "message": ...}, "request_id": ...}`. The code is not in it, but the server log
has it on the line with the same `request_id`, and the counts on the Monitoring page have it. An error inside a stream
that has already started has no `request_id`. A `503` that carries `Retry-After` is sent as `529` `overloaded_error` there.

Under `/v1/responses`, errors have the same form as on the other `/v1` addresses. A prompt that is too long has the code
`context_length_exceeded` there and a model that is not the loaded one has `model_not_found`, which are the ones Codex
knows.

| Code | HTTP | Meaning |
|------|------|---------|
| `AGENT_MODEL_UNKNOWN` | 404 | The request names a model that is not the loaded one. miServer never changes models for an agent's request. **Next:** use the loaded model's name, which the message gives, or add the agent's name to `AGENT_MODEL_NAMES` in Settings |
| `AGENT_NO_MODEL` | 503 | No model is loaded. The answer has no `Retry-After` and carries `x-should-retry: false`, so Claude Code stops instead of waiting. Codex ignores that header and tries for about half a minute before it stops. **Next:** load a model, then send the request again |
| `AGENT_PROMPT_TOO_LONG` | 400 | The prompt leaves no room for an answer in the model's context window. `details` gives both numbers. **Next:** shorten or compact the conversation, or load the model with a larger context |
| `AGENT_NO_USABLE_TOOLS` | 400 | The request sent tools and none of them can be offered, or it requires one that cannot. **Next:** read why in the message, then send at least one function tool the loaded model can be offered |
| `AGENT_CONTENT_UNSUPPORTED` | 400 | The request holds content the loaded model cannot read, such as an image or a PDF file in a user message. **Next:** send it as text |

## Server faults and the error id

A server fault is any `5xx` other than `503` (busy, retry later) and `507` (not enough memory or
disk). Its text can wrap an internal exception (a file path, a library's own message), so miServer
never sends that text to the client, whatever `LOG_LEVEL` is set to. The response carries the
code, a fixed sentence and an `error_id`: in `details.error_id` and `details.technical_message` on
the management API, and in `error.message` on `/v1`. The server log line for the fault carries the
same `error_id` with the full text and traceback, so search the log for it:

```bash
kubectl -n miserver logs deploy/miserver-backend | grep <error_id>
```

An unexpected exception (one that is not a miServer error) is answered as `INTERNAL_ERROR` (500) the
same way. The `inference` and `weights` blocks of `GET /api/health/detailed` report a read failure
as `unavailable (error id …)` in their `error` field, for the same reason.

## Handling errors in code

```python
r = requests.post(f"{MISERVER}/api/saes/steering",
                  json={"feature_idx": 999999, "value": 40})
body = r.json()
if not body["success"]:
    code = body["error"]["code"]          # "INVALID_FEATURE_INDEX"
    details = body["error"]["details"]    # {"feature_idx": 999999, "d_sae": 16384}
```

For `/v1` endpoints, OpenAI SDKs raise their native exceptions (`NotFoundError`, `RateLimitError`, …) based on the HTTP status.
