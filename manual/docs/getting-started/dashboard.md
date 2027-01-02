---
sidebar_position: 3
title: Dashboard &amp; Navigation
---

# Dashboard &amp; Navigation

![miServer Dashboard](/img/miServer_Dashboard_01.jpg)

## Sidebar Navigation

The collapsible sidebar provides access to all pages. A persistent **status bar** at the top right shows the loaded model, SAE status, GPU metrics, and WebSocket connection state.

| Page | Purpose |
|------|---------|
| **Dashboard** | System overview, GPU metrics, quick start guide |
| **Models** | Download, load, unload, and manage LLMs |
| **SAEs** | Download, attach, and manage Sparse Autoencoders |
| **Profiles** | Save/load steering configurations |
| **Clusters** | Import and activate cluster definitions from miWorkbench |
| **Circuits** | Import and serve multi-layer circuits from miWorkbench |
| **Steering** | Configure feature steering values |
| **Feature Monitor** | Real-time SAE feature activation monitoring |
| **Probe Monitors** | Trained detectors scoring live traffic |
| **J-Lens** (microscope icon) | Jacobian lens (J-Lens) lenses, readouts, watchlists and intervention profiles imported from miWorkbench ([J-Lens lenses](/features/jlens-lenses)) |
| **Sessions** | The conversations the armed probes saw, as timelines of behaviours |
| **Approvals** | Requests from AI agents that wait for you, and their History ([Approvals](/features/approvals)) |
| **Help** | Short summaries of every page, each linked to this manual |
| **Settings** | Theme, connection status, Hugging Face token, server info |

Every page's title bar carries a **Help** link to that page's summary, with a **Manual** link
beside it. A summary has its own address (`/help/<topic>`, for example `/help/steering`), so it can
be bookmarked or shared. The book icon beside **Settings** opens this manual.

## Dashboard Overview

### System Status

Four status cards show the current state at a glance:

| Card | States |
|------|--------|
| **Model** | `LOADED` (green, shows model name) or `No Model` warning |
| **SAE** | `ATTACHED` (green, shows layer) or `NOT ATTACHED` (yellow) |
| **Steering** | `ACTIVE` with feature count, or `WAITING` (attach SAE first) |
| **Feature Monitor** | `LIVE` when monitoring, or `WAITING` (attach SAE first) |

### System Metrics

Four real-time GPU metric cards below the status:

| Metric | Format | Notes |
|--------|--------|-------|
| **GPU Utilization** | Percentage (e.g., 24%) | 100% = fully utilized |
| **GPU Memory** | Used/Total GB (e.g., 9.5/24.0 GB) | Watch for &gt;90% before starting jobs |
| **GPU Temperature** | Degrees C (e.g., 64°C) | Green &lt;70°C, Yellow 70–85°C, Red ≥85°C |
| **CPU Usage** | Percentage | System CPU load |

### Quick Start Guide

The dashboard includes a **step-by-step Quick Start** checklist:

1. **Load a Model** — Download and load from HuggingFace *(green checkmark when complete)*
2. **Download &amp; Attach SAE** — Get an SAE and hook it to a model layer
3. **Configure Steering** — Add features and set strength values
4. **Monitor Activations** — Watch which features fire during inference

Steps unlock progressively — each step links directly to the relevant page.

### Quick Actions

Four shortcut buttons provide direct access to:
- **Manage Model** → Models page
- **Attach SAE** → SAEs page
- **Configure Steering** → Steering page
- **View Feature Monitor** → Feature Monitor page

### Hugging Face circuit breaker

Below the status cards, the breaker that guards calls to the Hugging Face Hub: **closed** (calls go through),
**open** (calls are refused after repeated failures) or **half-open** (testing). When it is not closed, **Reset**
(after a confirmation) lets calls through again. Reset it only once the problem that opened it is fixed. Nothing is
deleted and nothing is spent.

### Operator token actions

Three actions on the attached weights need the operator token, which AI agents never hold:

- **Apply adapter**: an adapter directory, given relative to a checkpoint root;
- **Remove adapter**;
- **Clear stale attachment**: when a trainer's attachment stopped sending its heartbeat.

Type the token for each action. It is sent once, with that action, and is not kept anywhere: not in the browser's
storage and not in the page after the request. A refusal (a wrong token, or a model lease held by another holder) is
shown with miServer's reason.

### Batch files

The files the Batch API holds: uploads (input files) and results. **Upload** sends a JSON Lines file as a batch input
(one request per line, in OpenAI's batch format); a file miServer cannot read, or one over the size limit, is refused
with the reason. **Delete** removes one after a confirmation. A result file's generated text is gone for good unless a
client downloaded it; an upload can be uploaded again. A file a batch still needs is refused, and the batch is named.

### Batches

The Batch API's jobs, newest first, with their endpoint, status and how many requests are done. **Start batch** runs
an uploaded input file against the endpoint its lines call (chat completions, completions, embeddings or probe
scoring). A batch never loads, unloads or swaps a model: it runs on the model already loaded, and waits while none
is. While a client holds the model lease, a start is refused and the holder is named. **Cancel** stops a batch that is
validating or in progress, after a confirmation: requests already answered keep their results, and the rest are not
run.
**Hand lease** (the key button) runs a waiting batch under a model lease you hold: paste the lease ID from the lease's
grant. An unknown lease, or one on another model, is refused.

### Request playground

Sends one request to the OpenAI-compatible API, as a client would: **chat completions** (one user turn),
**completions** or **embeddings**, not streamed. The model field starts as the loaded model's name; miServer serves only
the loaded model and refuses any other by name. The answer shows the reply text (or, for embeddings, the vector's size
and first values) and the token usage.

## Top Status Bar

The persistent bar across the top right of every page shows:
- **Model name** (teal badge) or nothing if unloaded
- **SAE status** — `No SAE` badge if not attached
- **GPU metrics** — utilization %, memory, temperature (compact)
- **Connection** — `Connected` (green) or `Disconnected` (red)

## Settings Page

![miServer Settings Page](/img/miServer_Settings_01.jpg)

The **Settings** page provides:
- **Theme toggle** — Switch between light and dark mode
- **Connection status** — WebSocket state and reconnect button
- **Hugging Face token** — save a token once so downloads and previews of gated or private
  repositories no longer need one typed in each time. **Save** stores it encrypted on the server
  (this needs `SETTINGS_ENCRYPTION_KEY`; see [Configuration](../reference/configuration.md#hugging-face-token)),
  **Test** asks Hugging Face which account it belongs to, and **Clear** removes it. The card shows the
  masked token (`hf_…abcd`), which source is active (saved token, the server's `HF_TOKEN`, or none)
  and when it was last verified. A token typed into a download form still overrides the saved one
  for that request; the forms say "Leave empty to use the saved token" when one is saved.
- **Environment** — every setting the server was started with. Thirty of them can be changed while
  miServer runs, with no restart: each row shows a plain name and what it does, **when a change takes
  effect**, the environment's value next to the one in force, and who changed it last and why. Type a
  value (and, optionally, a reason) and **Save** to store an override; **Use the environment value**
  removes it. Settings that apply at the next model load, or need a restart of `miserver-backend`, are
  listed read-only, and secrets show only "set" or "not set". **Recent changes** lists the last 50.
  The full list and rules are in
  [Configuration](../reference/configuration.md#changing-settings-while-miserver-runs).
- **Server information** — API version, base paths, WebSocket endpoint
- **Keyboard shortcuts** reference

:::tip Keyboard Shortcuts
- `G + D` — Go to Dashboard
- `G + M` — Go to Models
- `G + S` — Go to SAE
- `G + T` — Go to Steering
- `Ctrl+Shift+T` — Toggle theme
:::
