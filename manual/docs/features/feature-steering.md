---
sidebar_position: 3
title: Feature Steering
---

# Feature Steering

Steering manipulates model behavior by adding scaled feature directions to the residual stream during inference. This is the primary tool for proving that an SAE feature **causally influences** model output.

For the underlying math and calibration guidance, see [Concepts: How Steering Works](/concepts/steering). For a complete worked example, see the [Steering Gemma tutorial](/tutorials/steering-gemma).

## Prerequisites

Both a **model** and an **SAE** must be loaded and attached before steering is available. The Steering page shows a waiting state until then.

## Which SAE is steered

With one SAE attached, the page steers it. With several attached, **Steer through** chooses which one: the default
is the first attached SAE, as before. Every change on the page then goes to the chosen SAE only, and the page says
which SAE (and layer) the steering shown is on. An API caller names it the same way, with `sae_id` and `layer` on the
`/api/saes/steering` routes; a name that matches no attached SAE, or an SAE attached at several layers named without
its layer, is refused.

## Adding Features

### Single Feature

Enter a feature index (`0` to `d_sae−1`) and click **Add**. Indices are validated against the attached SAE — out-of-range indices are rejected with a clear error rather than accepted silently.

### Batch Add

Click **Batch Add** and enter multiple features:

- One per line or comma-separated
- Optionally specify strength: `1234:2.5`
- Features without a strength use the default (1.0)
- Up to 1000 features per batch

### Finding feature indices

Feature indices come from exploration: browse [Neuronpedia](https://neuronpedia.org) for your model/SAE combination, or use the [Feature Monitor](/features/probe-monitoring) to see which features fire on your own prompts.

## Strength Values

Strengths are **raw coefficients** added to the residual stream, compatible with Neuronpedia's scale: the unit is
`raw_decoder_absolute`, an absolute multiple of the feature's decoder row `W_dec[i, :]` (the Steering page shows it, with
each feature's decoder norm and the norm it pushes). The API accepts **−300 to +300**. Every value, after any dial, is
checked against that range on every path; a value outside it is **refused** (`STEERING_STRENGTH_OUT_OF_RANGE`) and
nothing is applied. Before ENH-018 the dial path clamped to ±200, which turned the direction of a multi-feature push.

| Range | Effect |
|-------|--------|
| **0** | No intervention |
| **1 – 10** | Subtle influence, visible in A/B comparison |
| **10 – 50** | Moderate, concept clearly surfaces |
| **50 – 100** | Strong effect |
| **100 – 300** | Extreme — frequently repetitive or incoherent |
| **Negative** | Suppression (inhibits the concept) |

:::warning Strength Calibration
Start with low values (10–30) and increase gradually. The effective range depends on the specific SAE, layer, and feature. Values past the coherence cliff prove nothing except that you broke the forward pass.
:::

## How Steering Works (short version)

For each steered feature, miServer:

1. Takes the **decoder direction** (a column of the SAE's decoder matrix)
2. Computes `delta = Σ strength × decoder_direction` across all steered features
3. Adds the delta to **all token positions** at the hooked layer's output, every forward pass

Multiple features accumulate into a single delta vector, so steering many features has no extra inference cost.

## Enable / Disable / Clear

| Action | Values | Applied? |
|--------|--------|----------|
| **Toggle off** | Preserved | No — flip back on without reconfiguring |
| **Remove one feature** | That feature removed | Remaining features still applied; removing the *last* feature disables steering |
| **Clear all** | Removed | Steering disabled |
| **Detach SAE** | Removed | — (re-attach starts clean) |

Steering state is global: when enabled, it applies to every completion request from every client (embeddings are the [deliberate exception](/concepts/steering#scope-of-the-intervention)).

## Verifying the Intervention

`GET /api/saes/attachment` returns `steering_apply_count` — the number of forward passes where the delta was actually applied. Generate some tokens with steering enabled and confirm the counter advanced; if it didn't, the hook isn't firing ([troubleshooting](/troubleshooting#steering-has-no-effect)). For rigorous experiments, A/B the same prompt at `temperature: 0` with steering on and off.

## Steering one request only (inline steering)

A client of the OpenAI-compatible API can steer a single chat or text completion with its own
feature set, without saving a profile or touching the global steering shown on this page:

```json
"steering": {"sae_id": "<attached SAE id>", "features": [{"index": 1234, "strength": 8.0}]}
```

`"steering": {"features": []}` asks for an explicitly unsteered answer while a profile or circuit
stays active for everyone else. The global steering on this page is restored after the request.
Every completion now says how it was steered in the `X-miLLM-Steering` response header (or a final
stream chunk) — computed from what the hooks actually applied, so an answer steered by the values
set here is reported as `manual`, and one steered by an active profile names the profile and its
intensity. Full rules, the header grammar and the hash a client can recompute:
[OpenAI-Compatible API → Inline steering](/api/openai-compatible#inline-steering-with-steering).

## Save as Profile

Click **Save as Profile** to store the current feature configuration for later use — including per-request application via the API. See [Profiles](/features/profiles).
