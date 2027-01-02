---
sidebar_position: 13
---

# Approvals

When an AI agent asks miServer to do something that changes what it serves, the request waits for
you. Nothing happens until you approve it. This page explains where those requests appear, what
approving does, and what History keeps.

An agent is any client that sends the `X-miLLM-Agent` request header. miWorkbench's Model Context
Protocol (MCP) server sends it on every request it makes to miServer, so a request an agent makes
through miWorkbench's `miserver_*` tools waits **here, in miServer**, not in miWorkbench. A client that does not
send the header is treated as you, the operator, and runs at once, exactly as before.

## What waits for you

| Action | What it does |
|---|---|
| Load a model in miServer | Loads a model onto a graphics card. The model being served now is unloaded first. Naming the loaded model with another context ceiling or card reloads it: the card's **Unloads first** names the model itself, and **Reloads** gives the window now and the one after approval |
| Unload a model in miServer | Unloads the served model. Before the weights go, it deactivates active circuits and profiles, detaches attached sparse autoencoders (SAEs) and disarms armed probes. The next load attaches and activates none of them again |
| Delete a model from miServer | Deletes a downloaded model from disk. It cannot be recovered |
| Change a model's probe limits in miServer | Sets how many probes and behaviours may be armed on a model, and the time each pass may spend on them |
| Measure a model's probe capacity in miServer | Runs the resident model on its graphics card to measure the step time and the cost of each probe |
| Import a rule set with operator code into miServer | Imports a rule set that names operator code. The card shows every code document in full. A rule set without code never asks |
| Change telemetry settings in miServer | Changes the OpenTelemetry export settings (switches, endpoint, sampling, queue and timing). The card shows each setting's value now and after approval, the endpoint without credentials; approving drains and restarts the export pipeline. An agent's change of any other setting does not ask (since 2026-10-29), except the guard settings in the next row |
| Change a guard setting in miServer | Changes a setting that guards what miServer serves, records or accepts: every [barrier steering](./barrier-steering.md) setting, the two probe size limits (`PROBE_HEAD_MAX_BYTES`, `PROBE_DEFINITION_MAX_BYTES`), or the [extra model names](./agent-endpoints.md#extra-model-names) for coding agents. The card shows the value now and after approval |
| Change a model's context ceiling in miServer | Sets the most context a GGUF model is loaded with at every later load (tokens, max, or the server default). Nothing is loaded or unloaded now; the loaded window changes at the model's next load |
| Delete a probe session in miServer | Deletes a session, its turns and the users' text recorded with them (since 2026-11-30). The card shows counts and ids, never the text. With events kept, the session's verdicts stay, detached from it. It cannot be recovered |
| Delete a batch result file in miServer | Deletes a Batch API result file: generated text that may exist nowhere else (since 2026-11-30). An uploaded input file is deleted at once. It cannot be recovered |
| Mount a J-Lens lens in miServer | Mounts an imported Jacobian lens (J-Lens) on the served model. miServer re-checks the file's SHA-256 (Secure Hash Algorithm, 256-bit) digest, compares the weights the lens was fitted on with the served ones, and runs the semantic and round-trip checks with a short model pass; chat requests wait while the checks run. See [J-Lens lenses](/features/jlens-lenses#mounting-a-lens) |
| Allow an ungated J-Lens use in miServer | Records an override that lets one lens be used for watching or intervening although miWorkbench's gate does not open that use. It is asked for in two ways: a request for the override itself, and an agent's arming of a watchlist whose lens is no-go or ungated with no standing watch override (an open lens, or one with a standing override, arms at once). See [The gate and overrides](/features/jlens-lenses#the-gate-and-overrides) |
| Revoke a J-Lens override in miServer | Ends a standing J-Lens override. Every use it allowed stops at once: armed watchlists of that lens are disarmed and active intervention profiles deactivated, and the result names each |
| Activate a J-Lens intervention profile in miServer | Changes what the served model writes on the profile's layers with its primitive (additive, projective ablation, clamp or coordinate swap), for every request until it is deactivated. The card shows the lens, its gate and any override, the layers and the direction check. The checks run first, so an activation that would be refused is refused at once and never filed. See [J-Lens intervention profiles](/features/jlens-intervention-profiles#activating-a-profile) |

Neither delete, and no J-Lens request, is ever in an **Approve all** batch.

Downloads, reads, scoring and everything else an agent does run at once.

**A request that could only fail is never filed** (since 2026-11-21). The agent gets the refusal at
once, with the reason and what to do instead, and no card appears. This happens when:

- it loads the model that is already loaded with nothing changed (`409 MODEL_ALREADY_LOADED`);
- it loads a checkpoint's model, which loads only through the weights API (`409 LOAD_THROUGH_WEIGHTS_API`);
- it unloads a model that is not loaded (`400 MODEL_NOT_LOADED`);
- it deletes the loaded model (`409 MODEL_BUSY`);
- it measures the probe capacity of a model that is not loaded, or of a model on an engine with no hooks
  (`409 PROBE_CAPACITY_REFUSED`).

A condition that can clear while the request waits, such as a lease or an armed probe, is checked again
only when you approve.

Every card that unloads a model (an unload, a load that switches models, a reload) lists what the unload
takes with it, by name and id:

- **SAEs it detaches**: each SAE and its layer; it is detached before the weights are released;
- **Circuits it deactivates**;
- **Profiles it deactivates**: the active profile or cluster;
- **J-Lens intervention profiles it deactivates**;
- **J-Lens lenses it unmounts**;
- **Armed probes it disarms**;
- **Steering lock it releases**.

Each SAE, circuit and profile line also says that the load that follows attaches and activates none of them again.
A reload card says "the reload does not attach or activate them again", and a switch card names the model
they are not carried to.

## The banner and the Approvals page

While any request waits, a banner sits at the top of every page, below the header. It shows up to
three requests, the ones that expire soonest first, each with its **Approve** and **Reject**
buttons, and a line "and N more waiting" when there are more. **Collapse** shrinks it to its
heading line for this browser tab; a new request opens it again.

The **Approvals** menu entry carries the number waiting. Its page has two sections:

- **Waiting for you**: every waiting request, the soonest to expire first.
- **History**: every decided request, the most recent decision first, with the outcome, what was
  asked, who asked and when, who decided and when, the reason, and the result. **Show older** loads
  200 more.

Each card shows the action, the agent that asked, when it asked and when the request expires, the
facts of the request, every argument the agent sent (under **All arguments the agent sent**), and
the request id. A lease the agent sent with a load or an unload is never shown: miServer keeps it
hidden, checks it again when the request runs, and forgets it once the request is decided.

## Approving and rejecting

**Approve** carries the request out once, exactly as shown. The outcome appears in History:
**Approved and run** with the result, or **Approved, then failed** with the error, for example
`MODEL_LEASED` when another tool leased the model before you approved. A long request, such as a
capacity measurement, shows **Running** until it finishes.

**Approve all settings changes (N)** appears in the banner and above the waiting list when two
or more waiting requests change a setting (a model's probe limits, a model's context ceiling, or telemetry settings): it lists
every request it will approve, with what changes and who asked, and one confirmation approves them
all; each still runs once and appears in History on its own row, marked with the shared batch.
**Approve all code rules (N)** does the same for two or more waiting imports of operator code, as a
separate button and batch (code rules and settings are never approved together); its confirmation
shows each rule set, the first 12 characters of each code document's hash, and the full code.

**Reject** opens a reason field. The reason is optional; left blank, History records "Rejected by
the operator." A rejected request never runs.

A request nobody decides expires after 24 hours (the `APPROVAL_TTL_HOURS` setting, changeable on
the Settings page) and can never run; History shows it as **Expired**, decided by nobody. The agent
must ask again.

An agent can never approve or reject: miServer refuses it (`approval_operator_only`). If miServer restarts
while an approved request is running, that request is recorded as failed ("interrupted by a
restart; ask again").

## For agents

An agent's gated call returns `202` with the header `X-miLLM-Approval: pending` and the request's
`approval_id`. The agent polls `miserver_get_approval_status` (or `GET /api/approvals/{approval_id}`)
and never sends the request again. The full contract is in the MCP contract, section 2 "Pending
approval", and the error codes are in [Error codes](../reference/error-codes.md#approval-queue-errors).
