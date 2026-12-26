---
sidebar_position: 2
title: SAE Management
---

# SAE Management

A Sparse Autoencoder must be attached to a model layer before steering or monitoring can work. miServer downloads SAEs in **SAELens format** from HuggingFace and manages their lifecycle: download → cache → attach → detach → delete.

![miServer SAEs Page](/img/miServer_SAEs_01.jpg)

New to SAEs? Read [Concepts: SAEs & Features](/concepts/interpretability) first.

## Downloading SAEs

1. Navigate to **SAEs** in the sidebar
2. Enter the SAE repository ID (e.g., `google/gemma-scope-2b-pt-res`)
3. Click **Preview** to browse available SAE files — GemmaScope repos contain hundreds, one per layer/width/sparsity combination
4. Select from the grouped file listing:
   - Files are grouped by **layer** and **width**
   - Each group shows dimensions (`d_in × d_sae`) and file size
   - Multi-select supported
5. Click **Download** (gated repos need a HuggingFace token)

:::tip Picking a GemmaScope SAE
- **Model size** must match your loaded model (`2b`, `9b`, `27b`) and its variant — `-pt-` SAEs are for the **base (pretrained)** models
- **Layer**: middle layers (e.g. 12 of 26 for the 2B) give features that are abstract enough to be interesting and early enough to influence downstream computation
- **Width**: 16k is the practical default; 65k/131k give finer-grained features at more VRAM ([sizing table](/getting-started/hardware))
- **`average_l0`**: sparsity of the SAE; middle values (~50–100) balance feature quality and coverage
:::

## Attaching an SAE

Once cached, click **Attach** and choose the target layer (defaults to the SAE's trained layer). This:

1. Runs a **compatibility check** — dimension mismatch (`d_in` ≠ model `hidden_size`) is a hard error; layer or model-family mismatch is a warning
2. Loads the SAE weights to GPU, cast to the model's dtype
3. Registers the forward hook on the target layer
4. **Locks the model** to prevent accidental unloading
5. Enables the steering and monitoring capabilities

The attach response includes:

- `layer_module_path` — the exact module hooked (e.g. `model.layers.12`); verify this on unusual architectures
- `memory_usage_mb` — measured SAE footprint
- `warnings` — any compatibility warnings

Only one SAE can be attached at a time. Detach before attaching another.

:::warning Attach to the trained layer
Attaching an SAE to any layer *works* mechanically, but features are only meaningful at the layer the SAE was trained on. miServer warns (rather than blocks) on mismatch so you can experiment deliberately.
:::

## Detaching

Detach waits for in-flight inference (including continuous-batching requests) to drain, removes the hook, **clears all steering values and turns steering off**, disables monitoring, frees GPU memory, and unlocks the model. Re-attaching later always starts from a clean steering state.

**Detach first deactivates whatever steers through that SAE** (since 2026-11-21): every active circuit with steering on it, and the active profile or cluster bound to it, each as its own **Deactivate** would. A circuit or cluster steering a *different* attached SAE keeps serving. The cluster's co-activation sensing is disarmed with it. Attaching the SAE again re-activates and re-arms nothing: activate the circuit or cluster again yourself. The detach's answer names what it deactivated (`deactivated_circuits`, `deactivated_profiles`). Before this, a detach cleared the steering and left those rows reading active while nothing steered.

Unloading, switching or reloading the model detaches every attached SAE the same way, and the next load does not attach it again (see [Model Management](/features/model-management#loading--unloading)).

On a compiled model (`torch.compile`), attach and detach each trigger a one-time recompilation on the next request (~20 s) — this is what guarantees the hook actually takes effect. See [Architecture](/concepts/architecture).

## SAE Card Information

- **d_in:** Input dimension — must match the model's hidden dimension
- **d_sae:** Number of features (valid steering indices are `0 … d_sae−1`)
- **Trained on / Layer:** Provenance used by the compatibility check
- **Width / L0:** Parsed from the GemmaScope path for quick identification

## API

Scriptable via the [SAEs & Steering API](/api/saes): preview, download, cancel, attach, detach, delete, and attachment status (which also exposes the `steering_apply_count` diagnostic).

## How miServer encodes (ENH-018)

miServer encodes every path (monitoring, request activations, cluster and edge sensing, probe slices) with one rule
read from the SAE's config, the same rule miWorkbench trained with (`mistudio.sae-encode/1`):

1. **Normalise** by the config's `normalize_activations` (`none`, `constant_norm_rescale`, or its centred form).
2. **Centre** by subtracting `b_dec` when the config says so (`apply_b_dec_to_input`, or the rule miWorkbench's export
   marker states; a Gemma Scope `params.npz` states none).
3. **Activate** by architecture: `standard` uses ReLU, `jumprelu` gates at its stored `threshold`, `topk` keeps the
   `activation_fn_kwargs.k` largest codes (ties go to the lower index).

An SAE whose config states no rule miServer serves is **refused** `SAE_ENCODE_UNSUPPORTED` at attach, with
`details.reason`: an unknown architecture, activation or normalisation (`architecture_unknown`,
`activation_fn_unknown`, `normalization_unknown`), a missing JumpReLU threshold or TopK `k` (`threshold_missing`,
`topk_k_missing`), an unstated centring (`centring_unstated`), a hook point other than the residual stream
(`hook_point_not_residual`, `hook_point_unparseable`), a hook layer other than the layer asked for
(`hook_layer_mismatch`, `layer_conflict`), or weights whose orientation cannot be told from their keys
(`orientation_ambiguous`). A TopK SAE serves monitoring but is refused for sensing and probe slices
(`topk_member_slice`), which read a few members and cannot rank the whole dictionary. An SAE whose config names no hook point attaches as a residual-stream SAE
with the warning `hook_point_unstated`. The compatibility check (`GET /api/saes/{id}/compatibility`) reports the same
refusal as an error before you attach. Settings, Serving math, lists every cached SAE that now refuses, with its
reason; `GET /api/serving-math` lists every encode rule served.
