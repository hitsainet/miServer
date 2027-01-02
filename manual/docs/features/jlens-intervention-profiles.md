---
sidebar_position: 7
title: J-Lens intervention profiles
description: "Serve a J-Lens intervention profile exported from miWorkbench: what each primitive changes, the layer budget, how a profile shares the model with other steering, and what each request reports"
---

# J-Lens intervention profiles

A **J-Lens intervention profile** is exported from miWorkbench. It names a [J-Lens lens](/features/jlens-lenses), a
primitive, the layers to act on and the positions, and carries the unit directions miWorkbench built for a token or
a pair of tokens. While a profile is **active**, miServer changes what the served model writes on those layers, on
every request. It is steering, like an SAE (sparse autoencoder) profile or a circuit: it changes the model's hidden
states, and each request it changed says so.

The **Intervention profiles** panel on the **J-Lens** page lists every profile. Every action on it is also an MCP
(Model Context Protocol) tool that an AI (artificial intelligence) agent can call through miWorkbench. An agent's
activation waits for you on the [Approvals](/features/approvals) page; deactivating, importing and deleting do not.

## Importing a profile

**Import profile** takes one profile document (kind `miworkbench.jlens-intervention-profile/v1`), pasted as JSON.
The lens it names must already be imported here: the profile names it by the digest of the file miServer received.
Import checks the document and refuses, naming what failed:

- a primitive other than the four below (`JLENS_PRIMITIVE_UNSUPPORTED`);
- a direction basis miServer cannot recompute, a direction whose number of vectors does not fit its basis, or
  directions that disagree on their positions (`JLENS_DIRECTION_BASIS_UNSUPPORTED`, with the reason);
- a swap pair whose two directions point almost the same way, with a cosine above 0.99
  (`JLENS_SWAP_DIRECTIONS_TOO_SIMILAR`);
- a vector whose bytes do not match the digest the document states, or that does not match miServer's own
  recomputation (`JLENS_DIRECTION_MISMATCH`).

Importing the same document again answers the profile already there. Importing changes nothing the server serves.

### The direction check

miServer does not take a direction on trust. From the served model's own unembedding it recomputes each direction the
way its basis names, and requires the cosine between its vector and the carried one to be at least the tolerance the
profile carries:

- **unembedding row**: the mean of the tokens' unembedding rows, made unit length;
- **Jacobian pull-back**: that mean row pulled back through the lens's matrix at each layer, made unit length. This
  reads the mounted lens, so it runs once the lens is mounted.

When a model is resident at import the check runs then and reads **pass**; otherwise it reads **not checked** and
runs at activation. A mismatch is refused either way.

## The four primitives

With `h` one position's hidden state on a layer and `û`, `â`, `b̂` unit directions:

| Primitive | What it writes |
|---|---|
| Additive | `h' = h + s·û`, with `s` the profile's strength |
| Projective ablation | `h' = h − (h·û)·û`: the component along the direction is removed |
| Clamp | `h' = h + (v − h·û)·û`: the component along the direction is set to `v`, the **authored value** chosen in miWorkbench |
| Coordinate swap | the **pseudoinverse exchange**: with `V = [â b̂]` and `c = V⁺h` (`V⁺ = (VᵀV)⁻¹Vᵀ`, the pair's own coordinates), `h' = h + V(σ(c) − c)`, where `σ` swaps the two coordinates. The two components trade places exactly even when the pair is not orthogonal, and everything outside the plane of the pair is left as it was. (Before ENH-016 B2 the swap used the unit projections `h·â`, `h·b̂`, which is exact only for an orthogonal pair.) |

A clamp's basis is shown everywhere as **authored value**: the value is the one written in miWorkbench, not one
measured here. A profile's values are applied as imported; the steering intensity dial does not scale them.

**Positions** are `all` (the prompt and every generated token), `prompt` or `generated`.

## Where a profile acts (scope)

A profile acts at one of two places in each of its layers:

- **`block_output`** (the default): the block's output, after its residual add. Every profile imported before
  2026-12-19 acts here, unchanged.
- **`write`**: the output of the block's two write matrices, the attention output projection and the MLP output
  projection, before the residual add. A weight edit of those two matrices (miForge's fold) gives exactly the output a
  write-scoped profile serves. Projective ablation and the swap only, because they are linear.

miServer finds the two write matrices in the loaded model itself: in each part of the block, the last projection back
to the model's width. It never reads a model name. A block it cannot read this way, such as one with a list of experts,
is refused at activation (`JLENS_WRITE_SCOPE_UNSUPPORTED`).

Set the scope in the profile's details while it is inactive, or name it at import (`?scope=write`). The agent tool is
`miserver_set_jlens_profile_scope`.

## Renaming a profile

A profile takes its name from the document's `profile_id` at import. Rename it with the pencil beside the name in the
profile's details, active or not: 1 to 128 characters, trimmed; names need not be unique. Only the name changes: the
imported document, its digest, the scope and whether the profile is active stay as they were. The route is
`PATCH /api/jlens/profiles/{profile_id}` with `{"name": "..."}`; the agent tool is `miserver_rename_jlens_profile`.

## Counters

The details show **Requests served** (every request the profile changed, over its whole life) and, while the profile is
active, **Since activation**: the requests it steered and the token positions it changed since this activation. Those
two are counted in miServer's memory, so a restart or a deactivation starts them again. Agents read the same fields
(`requests_served`, `counters`) with `miserver_get_jlens_profile`.

## Activating a profile

**Activate** opens a dialog showing the primitive, the layers, the positions and the lens's gate, with an optional
reason kept with the activation. The checks run in this order, and a refusal changes nothing:

1. the lens's model is loaded, on an engine miServer can hook (a GGUF model under llama.cpp cannot);
2. the lens is mounted, fitted on the served weights, and not stale;
3. miWorkbench's gate opens use (**go**, or **go at larger scale**), or you granted an **intervene** override in the
   lens's details;
4. the layers are free (see [Sharing the model](#sharing-the-model));
5. the layer budget;
6. the direction check;
7. each layer's card has room for the directions.

Then the profile takes its layers, its hooks are installed, and the next request is steered.

### The layer budget

When the lens was imported with miWorkbench's **band report** beside it (`band-report.json`, with this model's own
workspace boundaries), the budget is the number of fitted layers in the lens's **workspace band**, from
`workspace_start` up to but not including `motor_start`, and a coordinate swap that states no layers takes those
layers. That follows the published method, which swaps across the workspace band. When the lens has no band report,
or its report draws no boundaries, the budget is a quarter of the served model's layers, at least one:
`max(1, n_layers // 4)`, counted from the model that is loaded, never from its name, and a swap that states no layers
takes the deepest budget's worth of the fitted layers. A profile with more layers than the budget is refused
`JLENS_LAYER_BUDGET` (its details say which rule set the budget, `source` `workspace_band` or `quarter`, and the band
when there is one); the dialog then reads "intervenes on N layers; the budget for this model is B" with the rule, and
offers an acknowledgement. Ticking it activates the profile anyway, and the acknowledgement is stored with it.

## Sharing the model

An active profile **holds** its layers. While it does, nothing else may steer them: an SAE profile, a cluster, a
circuit (even with the circuit overlap setting on), a manual steer, a request's own `steering`, or another J-Lens
profile. Each is refused `JLENS_LAYER_CONTENTION`, and a profile on a layer something else steers is refused the same
way. The refusal names every holder, its kind and its layers; deactivate the one in the way, or use other layers.
Steering on other layers runs alongside.

The [circuit claims](/features/circuits) view lists the layers profiles hold beside the circuits'.

## What each request reports

Every request a profile changed carries a `jlens` item in its `X-miLLM-Steering` header, with the profile's id, its
primitive, how many layers, the lens's gate, `override` when the ungated override was used, and `changed` when a
profile was activated or deactivated while the request ran. The item is built from what the hooks did, not from what
is active: a profile scoped to generated positions on a request that generated nothing reports nothing.

A request that asks to run **unsteered** runs with every profile bypassed and reports `none`. Scoring and embeddings
are never steered.

Each request a profile changed also sends one intervention result on its probe results message, and, with
[telemetry export](/features/telemetry-export) on, counts it under `millm.probe.jlens.results` with
`role=intervention` and the profile's id. No prompt or reply text is sent. The panel's **Served** column counts the
requests each profile changed.

## When a profile stops

A profile is deactivated by itself, with the reason shown, when:

- the served weights change (a trainer commits, a checkpoint is saved or loaded, an adapter is applied, the base is
  replaced): before the next request runs, the profile reads **stale**, with the reason;
- the intervene override it relied on is revoked, or its lens is unmounted or its file changes;
- the model is unloaded, or the server restarts.

Nothing reactivates a profile on its own: activate it again once the conditions hold.

**Deactivate** stops a profile at once and releases its layers. **Delete** removes the imported document; an active
profile is deactivated first.

## miWorkbench's record

The profile's details show, read-only under **From miWorkbench**, the experiment record miWorkbench exported with the
directions: its record id, its rung, and its result against a size-matched baseline. miServer does not run that
experiment again. A profile exported below miWorkbench's bar carries the acknowledgement that was given there, shown
with it.

## For agents

Every action here is a Model Context Protocol (MCP) tool in the `miserver_jlens` category, called through
miWorkbench: `miserver_import_jlens_profile`, `miserver_list_jlens_profiles`, `miserver_get_jlens_profile`,
`miserver_activate_jlens_profile`, `miserver_deactivate_jlens_profile` and `miserver_delete_jlens_profile`. Only the
activation waits for you, as **Activate a J-Lens intervention profile in miServer**; the agent polls
`miserver_get_approval_status`. `miserver_circuit_claims` lists the layers J-Lens profiles hold in `jlens_claims`,
beside the circuits' claims.

## Errors

| Code | Meaning | What to do |
|---|---|---|
| `JLENS_PROFILE_NOT_FOUND` | no profile has this id | refresh the list |
| `JLENS_NOT_FOUND` | the profile's lens is not imported | import the lens first |
| `JLENS_PRIMITIVE_UNSUPPORTED` | not one of the four primitives | export a profile with one of them |
| `JLENS_DIRECTION_BASIS_UNSUPPORTED` | a basis, vector count or positions miServer cannot serve | export the profile again |
| `JLENS_DIRECTION_MISMATCH` | a direction does not match the served model, or its bytes changed | export the profile again for this model |
| `JLENS_SWAP_DIRECTIONS_TOO_SIMILAR` | the swap pair is nearly one direction | choose a more distinct pair in miWorkbench |
| `JLENS_WRITE_SCOPE_UNSUPPORTED` | write scope for a primitive that is not linear, or a block whose write matrices cannot be found | use `block_output`, or projective ablation or the swap |
| `JLENS_PROFILE_ACTIVE` | the scope was changed while the profile is active | deactivate it first |
| `JLENS_LAYER_CONTENTION` | another holder steers these layers | deactivate the holder named, or use other layers |
| `JLENS_LAYER_BUDGET` | more layers than the budget | acknowledge it in the dialog, or use fewer layers |
| `JLENS_UNGATED`, `JLENS_NO_GO` | the gate does not open use | grant an intervene override in the lens's details |
| `JLENS_NOT_MOUNTED`, `JLENS_LENS_STALE` | the lens is not mounted, or the weights changed | mount the lens again |
| `MODEL_NOT_RESIDENT` | the lens's model is not loaded | load it on the Models page |
| `INSUFFICIENT_MEMORY` | a card has no room | free memory on the card named |
