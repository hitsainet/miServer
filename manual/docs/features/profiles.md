---
sidebar_position: 5
title: Profiles
---

# Profiles

Profiles save steering configurations — feature indices and strengths, plus the model/SAE context they were built for — so experiments are reproducible, shareable, and invocable per-request through the API.

![miServer Profiles Page](/img/miServer_Profiles_01.jpg)

## Creating a Profile

1. Configure features and strengths on the **Steering** page
2. Click **Save as Profile**
3. Enter a name (unique) and optional description

**Save as Profile** saves the attached SAE's live steering values (`POST /api/profiles/save-current`) and records
that SAE and its layer on the profile.

Or create one on the **Profiles** page with **New Profile**: with **Save current steering configuration** ticked it
does the same as **Save as Profile** (the SAE and layer are recorded); unticked, it creates an empty profile bound to no
SAE. Through the API, `POST /api/profiles` takes an explicit steering map.

## Editing a profile

**Edit** changes the name, the description (clear it to remove it), the bound SAE and layer, the profile's features
and the model it was made for:

- **Steering**: each stored feature with its value (-200 to 200), **Remove**, and **Add** for a new feature number;
  **Replace with the current steering** copies the Steering page's live values into the list. Nothing is sent until
  **Save Changes**, and then the whole list replaces the stored one (`PATCH /api/profiles/{id}` with `steering`).
- **Model it was made for**: miServer's models by their Hugging Face repository id, or **None**.

Only what changed is sent. Live steering changes at the profile's next activation. A cluster's strengths are not
edited here: use its dial on the Clusters page, or import an updated definition.

## Activating & Deactivating

| Action | Effect |
|--------|--------|
| **Activate** | Replaces the current steering values with the profile's and enables steering. An SAE must be attached. |
| **Deactivate** | Clears steering values |
| **Edit** | Modify the name, the description, or the SAE and layer the profile steers (the feature numbers are not remapped, so the new SAE must give them the same meaning; the change applies at the next activation) |
| **Delete** | Remove the profile permanently |

An unload of the model (or a switch, or a reload), a detach of the profile's own SAE, and a server restart deactivate the active profile, because its steering lives in that attached SAE. Activate it again after the next load and attach. One exception: a profile that names [steering barriers](barrier-steering.md) and holds no feature steering stays active across a restart, so its barriers steer again once they are restored.

Activation is a **replace**, not a merge — whatever was configured on the Steering page before is cleared first. Activating a profile with an *empty* steering map is a supported way to switch to a clean, unsteered state.

Profile steering values are validated at activation against the attached SAE: out-of-range feature indices are rejected with a 4xx error rather than partially applied, and validation runs BEFORE any live steering is touched. Strengths are scaled by the profile's intensity dial (λ, default 1.0) and **clamped to ±200** at apply time — imported cluster strengths (contract range ±300) times λ can legitimately exceed the steering range, so values clamp instead of rejecting.

## Per-Request Profiles (API)

The OpenAI-compatible chat endpoint accepts a `profile` parameter that applies a saved profile **for that single request only**, then restores the previous steering:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-2-2b",
    "messages": [{"role": "user", "content": "Describe a city street."}],
    "profile": "dogs-60"
  }'
```

This is the cleanest way to run **A/B experiments from client code**: alternate requests with different profiles (or none) without touching global state. Semantics:

- The override is applied inside the request lock, so concurrent requests can't observe each other's steering
- An unknown profile name returns `404 PROFILE_NOT_FOUND`; invalid steering in the profile returns `400` — the request is never silently served with the wrong steering
- If no SAE is attached, the request proceeds unsteered (a profile can't steer without a substrate)
- Requests carrying `profile` always use the serial backend (continuous batching shares steering across a batch, so per-request overrides are incompatible with it)

See the [Python scripting tutorial](/tutorials/python-scripting) for a full A/B harness.

## Import / Export

Profiles export as JSON (`GET /api/profiles/{id}/export`) and import on other miServer instances (`POST /api/profiles/import`):

```json
{
  "version": "1.0",
  "name": "honesty-amplification",
  "description": "Amplifies honesty-related features",
  "model": { "repo_id": "google/gemma-2-2b", "quantization": "FP16" },
  "sae": { "repo_id": "google/gemma-scope-2b-pt-res", "layer": 12 },
  "features": [
    { "index": 11859, "strength": 22.8 },
    { "index": 3807, "strength": 15.0 }
  ],
  "exported_at": "2026-03-24T..."
}
```

Imports are validated — malformed entries are rejected with `400 INVALID_PROFILE_FORMAT` rather than silently dropped.

:::info Cross-Instance Compatibility
Profiles include model and SAE metadata. Feature indices are only meaningful for the exact SAE they were created with — importing a profile is only useful on an instance with the **same model and SAE** available.
:::

## API

Full endpoint list with examples in the [Profiles API reference](/api/profiles).
