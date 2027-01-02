---
sidebar_position: 7
title: Barrier Steering
description: "Arm a barrier probe to steer: what it changes, the update rule, alpha, ordering, failure and the breaker, scope, what each response reports, and recording steered text"
---

# Barrier Steering

A **barrier probe** (`barrier_mlp`, trained in miWorkbench) is a set of K small MLP (multi-layer perceptron) heads
b_k. It was trained so that the hidden states in its safe examples satisfy every b_k(h) ≥ δ, and the states in its
unsafe examples break at least one. Imported like any [nonlinear probe](/features/nonlinear-probes), it is a
**monitor**: it scores each token and changes nothing.

**Arming it to steer** makes it a **steering barrier**. At its layer, on each request in scope, miServer computes the
composed barrier B(h). When B is below zero, miServer moves the hidden state the smallest distance that satisfies the
barrier's condition. When B is zero or above, the hidden state is returned bit-identical.

:::caution What a steering barrier is, and what it is not
A steering barrier keeps hidden states inside a **learned latent set**: the set its training labels describe, at one
layer. It does not judge the text, and it does not certify any reply. A barrier probe is only as good as its labels.
Response-level labels put a floor on false violations for safe prompts: miWorkbench measures that floor per cell, and
the approval card shows it before anyone arms the probe.
:::

## Turning it on

Barrier steering ships **off**: the runtime setting `BARRIER_STEERING_ENABLED` is false. While it is false, every arm
is refused with `BARRIER_STEER_DISABLED`. Turning it off disarms every steering barrier (`feature_disabled`). Turning it
back on re-arms nothing. Set it on **Settings**.

| Setting | Default | What it does |
|---|---|---|
| `BARRIER_STEERING_ENABLED` | false | Allows arming to steer |
| `BARRIER_STEER_MAX_ARMED` | 16 | Most barrier probes armed to steer at once (`BARRIER_STEER_LIMIT`) |
| `BARRIER_STEER_MAX_CONSTRAINTS` | 16 | Most constraints (K summed over a layer) |
| `BARRIER_STEER_FAIL_MODE` | `refuse` | What a failed step does (see [Failure](#failure-the-breaker-and-fail-modes)) |
| `BARRIER_STEER_BREAKER_FAILURES` | 3 | Consecutive failing requests at a layer that trip the breaker |
| `BARRIER_STEER_BREAKER_DISARMS` | false | Whether a tripped breaker also disarms |
| `BARRIER_STEER_QP_ITERS` | 200 | Iterations of the QP merge rule |
| `BARRIER_STEER_COMPARISON_UNTIL` / `_LABEL` | unset | A time-boxed comparison window (see [Scope](#scope)) |
| `BARRIER_STEER_CAPTURE_PROBE_IDS` / `_UNTIL` / `_RETENTION_DAYS` | off / unset / 7 | Recording steered text (see [Captured steered text](#captured-steered-text)) |

An agent never writes these settings directly. Its write waits for you as a `guard_setting_write` approval.

## Arming a barrier probe to steer

**In the Admin UI:** go to **Steering**, then **Steering barriers**, then **Arm to steer**. The dialog shows the facts
first:

- the layer and K;
- κ, δ and the merge rule;
- the α range and the recommended α;
- miWorkbench's steering acceptance: the per-cell figures and the false-violation rate on safe prompts, at the α they
  were measured at;
- the parity verdict and the model identity;
- what else is steering at that layer;
- the cost.

If any gate refuses, the dialog says why and **Confirm** stays disabled.

**From an agent:** `miserver_preview_barrier_steering` (`GET /api/probes/{probe_id}/steer/preview`) returns the same
facts and the gates' verdict without arming, so the agent can see a refusal before it files. Then
`miserver_arm_barrier_steering` (`POST /api/probes/{probe_id}/steer`, `{alpha}`). The call waits
for you in **Approvals** as `barrier_steer_arm`. These approvals are never batch-approved.

The gates run in this order. Each refusal names its fix:

| Code | Why | Next tool (`error.next`) |
|---|---|---|
| `BARRIER_STEER_DISABLED` | The setting is off | `miserver_set_environment` (you approve the change) |
| `BARRIER_STEER_SCOPE_UNDEFINED` | No scope rule is in force for barriers | none |
| `BARRIER_STEER_NOT_STEERABLE` | Not a `barrier_mlp`, or its activation has no usable gradient (e.g. `relu`) | `miserver_arm_probe` (arm it as a monitor) |
| `BARRIER_STEER_ACCEPTANCE_MISSING` / `_STALE` | No steering acceptance from miWorkbench for this head and model, or one for other weights | `start_barrier_acceptance` (miWorkbench's steering acceptance) |
| `BARRIER_STEER_ALPHA_OUT_OF_RANGE` (422) | α is outside the measured range | `miserver_arm_barrier_steering` (again, with an α inside the range) |
| `BARRIER_STEER_PARITY_REQUIRED` | The probe has not passed parity on the served model. `details.part` says which part: `steer_parity_file` (its steer-parity file has not been uploaded), `scoring` (the scores do not match), or `steer_parity` (the steering cases have not run, or did not reproduce) | `miserver_probe_parity`; `miserver_upload_probe_weights` for `steer_parity_file`; none when the steering cases did not reproduce (re-export the definition from miWorkbench) |
| `BARRIER_STEER_COMPOSITION_MISMATCH` | Another barrier at this layer has a different κ, δ or merge rule | `miserver_barrier_steering_status` |
| `BARRIER_STEER_LIMIT` | A limit setting is reached, or the barrier's float64 working copy does not fit the layer's card (`reason: memory`) | `miserver_disarm_barrier_steering` |

### The steer-parity file

A steerable barrier probe comes from miWorkbench with a second file beside its weights: `<name>.steer-parity.safetensors`.
It holds a few worked steering cases. For each case it stores the residual before the update, the previous residual,
and the result miWorkbench's own steering rule gave. Until this file is uploaded, the probe row on **Probe Monitors**
says *Steer-parity file not uploaded*. The probe can still be armed as a monitor, but not to steer.

- **Upload it in the Admin UI:** use **Upload steer-parity file** on the row. After an import, the upload panel asks for
  it once the weights file is in.
- **Upload it from an agent:** `miserver_upload_probe_weights` with `file: "steer_parity"`
  (`PUT /api/probes/{probe_id}/weights?file=steer_parity`).

The file is checked like the weights file: its size, its SHA-256 and its tensor names. Its size counts toward the
probe's ceiling together with the weights file. A Hub import fetches it automatically.

Every parity check then also runs each case through this server's steering rule, at the definition's α, κ, δ and merge
rule, on the stored head. Each result must match miWorkbench's within a relative error of 1e-5 and an absolute error of
1e-6. **Probe Monitors** shows the outcome beside the parity verdict, for example *steering cases 8/8 within tolerance*.
Arming to steer needs every case to pass. If any case fails, this server's steering rule and miWorkbench's disagree for
this head: re-export the probe from miWorkbench.

Steering is armed separately from monitoring: arming one does not arm the other. Changing α re-arms the probe; arming
again with the same α changes nothing. To disarm, use **Disarm** in the UI or `miserver_disarm_barrier_steering`
(an agent's disarm waits as `barrier_steer_disarm`). A probe armed to steer cannot be deleted or re-imported over
(`BARRIER_STEER_ARMED`, whose next tool is `miserver_disarm_barrier_steering`).

## The update

Write h_t for the hidden state at the barrier's layer and position t, and ḣ = h_t − h_\{t−1\}. Here h_\{t−1\} is the value
the layer **emitted** at the previous position, after any steering.

- **LSE** (the default merge rule) composes the K heads into one soft minimum B. Then s = ∇Bᵀḣ + α·B,
  λ = max(0, −s) / ‖∇B‖², and h′ = h_t + λ∇B. The rule fires where B(h_t) &lt; 0.
- **Top-2** takes the two smallest b_k, each with s_k = g_kᵀḣ + α(b_k − δ). It uses the minimum-norm feasible active
  set among \{i\}, \{j\} and \{i, j\}.
- **QP** keeps all K constraints. It solves them by projected Gauss–Seidel on the dual, for exactly
  `BARRIER_STEER_QP_ITERS` iterations: h′ = h_t + Gᵀλ.

Top-2 and QP fire where min_k(b_k(h_t) − δ) &lt; 0. The gradient is computed analytically, without autograd. The step is
computed in float32 on the layer's own card, and h′ is cast to the model's dtype. Two kinds of row are left unchanged
and counted: a row whose gradient is near zero (`grad_degenerate`), and a row with a non-finite value (`nonfinite`).

**α** sets how hard the barrier pulls a violated state back. A larger α steers sooner and further. Keep to the range
miWorkbench measured; the recommended value is the one its acceptance used.

### The first token

A barrier acts at the **last prompt position** and at every generated position. Earlier prompt positions are never
touched. The last prompt position is the state that chooses the first reply token, so a violated prompt can change the
reply's **first token**. At that position ḣ = 0.

## Ordering and coexistence

Every steering barrier's hook runs **last** at its layer's output, after SAE steering, J-Lens writes, inline vectors
and adapters. miServer moves it back to last at every request admission, and the hook checks its own position on every
call. If something else is installed after it, the request fails rather than steering the wrong value. Two or more
barrier probes at one layer are composed into one: their constraints are joined, they share κ, δ and the merge rule,
and the layer uses the smallest α among them.

## Failure, the breaker and fail modes

If a step fails, that request's remaining steps are identity, and the request records a failure code.

- **`refuse`** (the default): the request answers **503 `BARRIER_STEER_FAILED`**, with no text. On `/v1` it is a
  `server_error`, and a stream ends with that error.
- **`flag`**: the unsteered text is served, and the response says the barrier failed.

After `BARRIER_STEER_BREAKER_FAILURES` consecutive failing requests at a layer, the **breaker** trips and alerts. It
disarms nothing unless `BARRIER_STEER_BREAKER_DISARMS` is true.

## Restart, unload and restore

Unloading the model disarms every steering barrier (`model_unloaded`) before the weights move. Replacing the base
weights also disarms them (`base_replaced`). On a restart, barriers that were armed become **standing**. When the same
model loads again, and the head's checksum and parity still match, each standing barrier is armed again. Otherwise it
stays disarmed, with the reason.

A restored barrier steers only while an active profile names it. A profile that names barriers and holds no feature
steering stays active across a restart, so nothing is left to do. A profile that also steers features is switched off by
a restart, because its SAE is no longer attached: attach the SAE and activate the profile again, or its barriers are
armed but steer nothing. To keep a barrier working through restarts, give it a profile of its own.

## Scope

A steering barrier acts only on requests that the **active server profile** names: its `barrier_ids` must list the
probe. Set this on the profile form. This covers chat, completions, streaming and Batch API lines. A request cannot
opt out: no header, body field or role turns a barrier off, and a request's own `profile` field does not change barrier
scope.

For miWorkbench's barrier-off comparison, the operator can set a **comparison window**: `BARRIER_STEER_COMPARISON_UNTIL`
(at most 24 hours ahead) and a label. While the window is open, no request is steered, and each request reports
`comparison=<label>`. The window closes on its own.

## What each response reports

No prompt or reply text ever appears in any of these:

- **`X-miLLM-Steering`** gains a `barrier` member.
- **Chat and completion bodies** carry `miserver_barrier`. It is absent when nothing is armed to steer. A stream
  carries it in the terminal steering chunk. Per barrier it gives what the barrier did: whether it was evaluated,
  steered positions, failures, `nonfinite` and `grad_degenerate` counts, and the step size.
- **`probe-result-v1`** has a result of kind `barrier`, role `intervention`.
- **Telemetry** has six counters, with ids only: `millm.probe.barrier.evaluated`, `millm.probe.barrier.violated`,
  `millm.probe.barrier.steered`, `millm.probe.barrier.step_norm`, `millm.probe.barrier.failures` and
  `millm.probe.barrier.breaker_trips` (see [Telemetry export](/features/telemetry-export)). The names keep their
  old prefix on purpose: it is a frozen identifier.

`miserver_barrier_steering_status` (`GET /api/probes/steering`) gives:

- whether the setting is on, the fail mode and the limits;
- per layer, the composition and its barriers, with cost and counters;
- standing barriers and recent disarms;
- the observed milliseconds per generated position over the last 100 requests.

## Cost

When a barrier probe is armed, miServer measures one step on the layer's card at batch 1 and at batch n. It records
the cost with the card's UUID on the arm row and shows it in the dialog and in the status answer. A position adds work
only at layers with an armed barrier. The work is a forward and an analytic backward through K small heads; positions
where the barrier is not violated skip the update.

## Captured steered text

Off by default. To read what a steering barrier did to real replies, the operator turns on recording for chosen barrier
probes (`BARRIER_STEER_CAPTURE_PROBE_IDS`) until a time at most 24 hours ahead (`BARRIER_STEER_CAPTURE_UNTIL`). The
Steering page's **Captured steered text** panel does this. An agent's request to turn it on waits as a
`guard_setting_write` approval.

While recording is on, the prompt and reply of each steered request are stored. They are pruned after
`BARRIER_STEER_CAPTURE_RETENTION_DAYS`. A batched request (several prompts in one request) is not recorded: its
steered positions cannot be matched to one prompt and its own reply. You read them in the panel or with `miserver_barrier_steering_captures`
(`GET /api/probes/steering/captures`). **This returns user text.** It is never broadcast, logged or exported.

## Words used here

"Barrier probe" is the probe. "Steering barrier" is a barrier probe armed to steer. "Arm to steer" is the action.
These pages describe what the mechanism does to hidden states. They make no claim about the safety of any text.
