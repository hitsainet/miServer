---
sidebar_position: 6
title: Nonlinear Probes
description: "Import an MLP probe and its weights file, the exact-size rule, the head ceiling derived from the model, and what each refusal means"
---

# Nonlinear Probes

Most probes are **linear**: one vector and a bar, small enough to travel inside the definition document. A
**nonlinear** probe has a small neural network as its head: an MLP (multi-layer perceptron) of a few layers, trained in
miWorkbench. Its weights are too large for a JSON document, so a nonlinear probe arrives in **two parts**:

1. the **definition** (`mistudio.probe-definition/v2`, JSON): what the probe reads, its rule and bar, its architecture,
   and a reference to the weights file by checksum and exact size; and
2. the **weights file** (`.safetensors`): the head's tensors, and nothing else.

Once both are here, a nonlinear probe is armed, scored and reported exactly like a linear one. Everything on
[Probe Monitors](/features/probe-monitors) applies. Linear probes, old and new, are unchanged.

:::note Barrier heads
The definition format also names a `barrier_mlp` architecture (several heads that can also steer). It imports and
monitors like any nonlinear probe; arming it to steer is described on [Barrier Steering](/features/barrier-steering).
Its score is the negated barrier value (positive when a token is outside the region the barrier allows), not a
classifier's logit. Each of its results therefore says `score_semantics: barrier_margin` where a linear or MLP probe's
says `raw_margin`: compare a barrier's scores with other barriers', not with a classifier's.
:::

## Importing a nonlinear probe

**In the Admin UI** (Probe Monitors → **Import definition**):

1. Choose the definition (`.json`). miServer checks it and stores it. If it does not yet hold the weights file, the
   probe is stored as **Weights not uploaded**, and the page asks for the file at once.
2. Choose the weights file (`.safetensors`). The page compares the file's size with the size the definition declares
   **before sending anything**: a file of the wrong size is refused in the browser and no byte is sent. Otherwise the
   file is sent as it is, streamed from disk, and the page shows the share sent so far (a percentage and the bytes).
   If the connection drops part way, the page says so and the probe stays **Weights not uploaded**; choose the file
   again.
3. When the upload is accepted the row loses its **Weights not uploaded** line and can be armed.

A probe left waiting keeps an **Upload weights** button on its row, so the upload can be done later. It cannot be armed,
checked for parity or scored until then (`PROBE_HEAD_NOT_READY`).

**From the Hub**, importing a definition also fetches its weights file from the same repository, under the same checks.
If the fetch is refused (the Hub's checksum or size disagrees with the definition, the store's volume is too full, or no
head ceiling resolves for the probe's model), the probe is still imported, as **Weights not uploaded**, and the row says
why: the refusal's code and message, kept until the file is stored. Upload the file yourself, or fix the cause and
import again. The downloaded file is removed once the store holds its copy, so the Hub download leaves no second copy.

**From an AI agent** (through miWorkbench's MCP server): `miserver_import_probe`, then `miserver_upload_probe_weights`,
which streams the file from server to server. Tool arguments never carry tensor bytes.

## The exact-size rule

The architecture a definition declares fixes the weights file's layout: which tensors, their shapes, and so their byte
count. miServer computes it from the declaration and checks the declared file size against it **before reading any
byte of the file**, and checks the upload's length against the declared size before reading its body. A file that is
longer or shorter, or whose tensors do not match by name, shape or type (all float32), is refused and nothing is kept.
The file's SHA-256 must also equal the checksum the definition records.

The file is a safetensors file: an 8-byte header length, a small JSON header, then the tensor data. The data part is
`4 × (number of parameters)` bytes, plus the standardisation vectors (`mean` and `std`, one value per residual
dimension each). Some worked sizes:

| Head | Residual width | Tensors | Parameters | Tensor data |
|---|---|---|---|---|
| MLP, two hidden layers of 256 | 2,048 | 8 | 590,593 | 2,378,756 bytes (about 2.3 MiB) |
| MLP, two hidden layers of 256 | 4,096 | 8 | 1,114,881 | 4,492,292 bytes (about 4.3 MiB) |

The file is that, plus its header (a few kilobytes). The row's chips show the architecture, its capabilities and its
parameter count; the parameter count excludes the standardisation vectors, which are not trained weights.

## The head ceiling: no larger than the model it reads

There is no fixed size cap. A probe head may be as large as the model it reads, and no larger. miServer works the
ceiling out from that model, first that applies:

1. **The override**, `PROBE_HEAD_MAX_BYTES`, when set.
2. **The model's checkpoint**, when it is downloaded here: the bytes of the tensors it stores, read from its safetensors
   headers (or the weight files' sizes when it has none).
3. **The served model's parameter bytes**, only when no checkpoint bytes are known.

Otherwise the ceiling is **unknown**: the definition is still stored, but its weights file is refused
(`PROBE_HEAD_CEILING_UNKNOWN`) until the model is downloaded or loaded, or the override is set. A size is never
guessed from a parameter count and an assumed number type.

**Probe Monitors → status** shows the ceiling for the served model and where it came from.

### When to set the override

Leave `PROBE_HEAD_MAX_BYTES` unset unless the derived ceiling is wrong for you. The usual case is a **heavily quantized
model**: a checkpoint stored at 4 bits takes about an eighth of the bytes of the same model at 32 bits, while a probe
head is always float32, so a large head can be refused for a model it would fit beside comfortably. Set the override
on **Settings → Environment** (it takes effect at the next import or upload). An AI agent cannot set it directly: its
request waits for you on the **Approvals** page.

### The definition size limit

The ceiling above bounds the **weights file**. The definition document itself (a file import or a Hub import) has its
own limit, `PROBE_DEFINITION_MAX_BYTES` (default 64 MiB, at least the 2 MB v1 cap). It is counted as the document
arrives, before any of it is read as JSON, so an oversized document is refused without being held in memory. A
definition carries its weights by reference, so it never needs to be model-sized. The same limit bounds a J-Lens
profile import and a steering profile import. Change it on **Settings → Environment**; an AI agent's change waits for
you on the **Approvals** page.

## Storage

Weights files are kept in `PROBE_HEADS_ROOT` (default `/data/probe_heads`), one file per checksum, so two probes with
the same head share one file. **Give this directory persistent storage**: a weights file is not part of the database,
and a probe whose file is gone refuses to arm until it is uploaded again. Size the volume for the heads you mean to
keep; a head can be as large as the model it reads.

Before any byte of an upload is read, miServer checks the directory has room for it, and refuses
`INSUFFICIENT_STORAGE` (507) with the bytes needed and the bytes free. A Hub import asks for twice the file's size: the
download and the store's copy sit on the volume together until the download is removed. An upload that runs out of space part way is
removed, never kept half-written.

## Capacity

An MLP head costs more per token than a linear one, and a barrier head (four MLPs) more again. A **probe capacity
measurement** (Models → Probe capacity) taken since this feature carries an **MLP** cost line and a **Barrier MLP** line
(the default barrier shape, rule `max`) beside the linear ones. A probe that has not been armed on this model yet is
priced at its own architecture's line in the arming preview; once armed, its cost is the one measured at arm. A
measurement taken before these lines existed falls back to the linear line of the probe's rule, which under-states a
nonlinear head; measure again for a true figure.

## Refusals

Each refusal names the tool that fixes it as `error.next` (an AI agent calls it through miWorkbench); a dash means no
tool changes the fact.

| Code | HTTP | What it means | What to do | Next tool |
|---|---|---|---|---|
| `PROBE_ARCHITECTURE_UNSUPPORTED` | 422 | This server cannot run the declared architecture, or the type does not admit the declared rule or basis | Use a supported architecture (`linear`, `mlp`, `barrier_mlp`), or an allowed rule or basis | `miserver_probe_status` (lists the served types); `export_probe_definition` for a rule or basis |
| `PROBE_ARCHITECTURE_CAPABILITY_MISMATCH` | 422 | The capabilities the definition states differ from what miServer derives for its architecture | Re-export the probe from miWorkbench | `export_probe_definition` |
| `PROBE_HEAD_SIZE_MISMATCH` | 422 | The declared size does not fit the declared layout, or the file is not the declared size | Upload the file the definition was exported with, or re-export | `export_probe_definition` |
| `PROBE_HEAD_TOO_LARGE` | 413 | The head is larger than the ceiling for its model | Check the model; for a heavily quantized model, set `PROBE_HEAD_MAX_BYTES` | `miserver_set_environment` (waits for your approval) |
| `PROBE_HEAD_SHA_MISMATCH` | 422 | The file's SHA-256 is not the definition's | Upload the file the definition was exported with, or re-export | `export_probe_definition` |
| `PROBE_HEAD_TENSOR_MISMATCH` | 422 | The file's tensors differ in name, shape, type or position from the declaration, or a stored file no longer verifies | Re-export; for a stored file that is missing or changed on disk (`details.reason` `missing` or `sha256`), upload the file again: a changed file is removed when it is refused, so the upload stores it anew | `export_probe_definition`; `miserver_upload_probe_weights` for `missing` or `sha256` |
| `PROBE_HEAD_NOT_READY` | 409 | The probe's weights file has not been uploaded | Upload it | `miserver_upload_probe_weights` |
| `PROBE_HEAD_NOT_EXPECTED` | 409 | This probe takes no weights file (its weights are in the definition) | Nothing to upload | — |
| `PROBE_HEAD_CEILING_UNKNOWN` | 409 | The ceiling cannot be worked out: the model is neither downloaded nor loaded here | Download or load the model, or set `PROBE_HEAD_MAX_BYTES` | `miserver_download_model` |
| `INSUFFICIENT_STORAGE` | 507 | Not enough free space in `PROBE_HEADS_ROOT` | Free space (delete probes you no longer need) or enlarge the volume | `miserver_delete_probe` |
| `VALIDATION_ERROR` with `details.code` `PAYLOAD_TOO_LARGE` | 422 | The definition document is larger than `PROBE_DEFINITION_MAX_BYTES`; refused before it was read | Send a smaller document, or raise `PROBE_DEFINITION_MAX_BYTES` | — |

All of them are also listed in the [error codes reference](/reference/error-codes#probe-head-errors).
