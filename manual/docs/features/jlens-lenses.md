---
sidebar_position: 6
title: J-Lens lenses
description: "Import a J-Lens lens fitted in miWorkbench, mount it on the served model, and read what the model is poised to say at each layer"
---

# J-Lens lenses

A **J-Lens lens** is a set of matrices fitted in miWorkbench for one model, one per layer. Through it, miServer
reads what the served model is poised to say at each layer and position of an input. A readout is a read of where
the answer is heading at that layer; it is not an account of why the model answers as it does (see
[What a J-Lens readout is](/concepts/jlens)).

The **J-Lens** page of the admin interface lists every lens, and every action on this page is also an MCP (Model
Context Protocol) tool that an AI (artificial intelligence) agent can call through miWorkbench. An agent's mount,
override or revocation waits for you on the [Approvals](/features/approvals) page.

## Importing a lens

**Import lens** takes exactly one source:

- **Hugging Face Hub**: a repository, the lens directory inside it, and optionally a revision (a branch, tag or
  commit; `main` by default). The download runs in the background; the list shows the lens as *importing* until it
  is ready, and the commit the revision resolved to is recorded.
- **Server path**: a directory under the server's J-Lens root (the `JLENS_ROOT` setting) holding exactly one
  `<slug>_jacobian_lens.pt` and a `config.yaml`. A path outside the root is refused.
- **miWorkbench handoff**: the handoff document miWorkbench exports for a lens (`miworkbench.jlens-handoff/v1`). It names
  the file's digest and carries miWorkbench's gate. The file is downloaded in the background and must match the
  digest the document names.

The file is loaded as plain tensors only, from the bytes whose SHA-256 (Secure Hash Algorithm, 256-bit) digest was
recorded; a file that is not a weights-only archive is refused, and nothing in it is run. One import per digest: importing the same bytes
again answers the lens already there. Importing places nothing on a card and changes nothing the server serves.

## Validation

Six checks, shown per lens in its details:

| Check | When | What it checks |
|---|---|---|
| Structural | import | one square matrix per fitted layer, at the width of the model the lens names, with finite values |
| Naming | import | the directory holds exactly one `<slug>_jacobian_lens.pt` and a `config.yaml` |
| Envelope | import | the file is no larger than a lens of this width and layer count can be |
| Acceptance | mount | miServer runs the evaluation set the acceptance rule names (the 93 multihop prompts of the reference implementation, vendored unchanged and checked against their recorded SHA-256) through the lens and through the plain logit lens, over the lens's fitted layers, at the last prompt token. pass@10 is the share of each prompt's hidden intermediates that rank in the top 10 at some layer, averaged over the prompts. The lens passes only when its pass@10 is strictly higher than the logit lens's. Both numbers are recorded |
| Semantic | mount | *informational*: a known unspoken intermediate appears in the prompt's top tokens at some fitted layer, and in a matched control's at none. Recorded, never decides the mount: one case refused good lenses |
| Round trip | mount | a readout through the lens on the served model answers, on the first prompt of the acceptance set |

A lens mounts only when every check but Semantic reads **pass**. *Not run* is never a pass: with no acceptance rule,
or an evaluation set that is missing or whose bytes differ from its manifest, Acceptance reads *not run* and the mount
is refused. miServer computes Acceptance itself and does not rely on the verdict miWorkbench recorded for the lens. A file that changes on disk
voids every verdict (*no verdict*).

## The gate and overrides

miWorkbench records a **gate** for each lens's bytes: **go**, **go at larger scale** (open, with the note "the claim
set did not replicate at this scale"), **no go**, or **ungated** when no gate is bound to the file (a lens imported
from the Hub or a path, or a gate bound to other bytes). Every lens, the status and every readout carry the gate.

Mounting and reading need no gate. **Watching** (a watchlist reading the lens on live requests) and **intervening**
(an intervention profile using the lens) need the gate to open, or an **override**: your record that this lens may
be used for one use class although the gate does not open it. Grant one in the lens's details, with a reason; it is
recorded as your own approval and shown on the Approvals page history. An override miWorkbench recorded itself, and
carried in the handoff, is shown and never taken as approval here.

### Revoking an override

**Revoke** ends a standing override. Every use it allowed stops at once: watchlists are disarmed and profiles
deactivated, and the answer names each one. If a use fails to stop cleanly the revocation still stands, and the
failure is reported. An override also ends by itself when the lens file changes.

## Mounting a lens

**Mount** needs the lens's model loaded on the Models page. It runs, in order: the engine can read a lens (a GGUF
model under llama.cpp cannot), the resident model is the lens's model, the file is the imported bytes, the served
weights match the identity the lens was fitted on, the served weights are the base weights (no adapter), then the
acceptance, semantic and round-trip checks on a host copy of the lens. A refusal names the step that failed, its details and
what to do next.

### Memory and placement per card

With **Place every layer at mount** each fitted layer is placed on the card that holds that layer of the model, and
each card is checked for room first. A card without room refuses the mount with `INSUFFICIENT_MEMORY`, naming the
card by its UUID (universally unique identifier). Without it, nothing is placed until a use needs a layer. The
lens's details show the layers placed and their memory in MiB (mebibytes) per card.

**Unmount** stops every use of the lens and releases its layers and its host copy. Unloading the model unmounts
every lens first, and nothing is mounted again after a restart.

## Stale lenses

A lens is fitted on particular weights. When the served weights change after the mount, the lens is **stale**, with
the reason: the base weights were replaced (a model load, or weights loaded in place), a saved checkpoint now
identifies the served weights, an adapter was applied, or a trainer committed new weights. A stale lens stays
mounted and readouts still run, marked stale. Unmount and mount again to read the weights now served.

A lens whose **file changes on disk** is unmounted, its verdicts are voided and its overrides end; delete it and
import it again.

## Reading through a lens

The **Readout** panel takes text (tokenized without a chat template) or token ids, the layers to read (0-based;
every fitted layer by default), how many top tokens to keep (1 to 64), and the types:

- **jacobian**: the layer's state read through the lens, then unembedded;
- **logit**: the layer's state unembedded directly, with no lens, for comparison.

The answer is a grid of positions by layers for each type. Each cell shows the top token; hover it for the top
tokens and their probabilities. A readout takes one request slot, never loads a model, and its text and answer are
not stored or logged.

## For agents

Every action here is a Model Context Protocol (MCP) tool in the `miserver_jlens` category, called through
miWorkbench: `miserver_list_jlens_lenses`, `miserver_import_jlens_lens`, `miserver_get_jlens_lens`,
`miserver_delete_jlens_lens`, `miserver_mount_jlens_lens`, `miserver_unmount_jlens_lens`,
`miserver_request_jlens_ungated_override`, `miserver_revoke_jlens_ungated_override` and `miserver_jlens_readout`.
An agent's mount, override and revocation wait for you on the [Approvals](/features/approvals) page; the agent polls
`miserver_get_approval_status`. `miserver_status` reports every lens, watchlist and intervention profile, with what is mounted, armed and active,
in one call.

## Errors

| Code | Meaning | What to do |
|---|---|---|
| `MODEL_NOT_RESIDENT` | the lens's model is not the loaded one | load it on the Models page |
| `INSUFFICIENT_MEMORY` | a card has no room for the layers | unmount another lens, or mount without placing every layer |
| `JLENS_VALIDATION_FAILED` | a validation check failed or did not run | import a lens fitted for the served model |
| `JLENS_IDENTITY_MISMATCH` | the lens was fitted on other weights | load those weights, or import a lens fitted on these |
| `JLENS_NOT_BASE_WEIGHTS` | an adapter or other change is on the base weights | remove it or reload the base weights |
| `JLENS_SHA256_MISMATCH` | the file changed on disk | delete the lens and import it again |
| `JLENS_IN_USE` | the lens is mounted or in use | stop its uses, or unmount it |
| `JLENS_NOT_MOUNTED` | the lens is not mounted | mount it |
| `JLENS_LAYER_NOT_FITTED` | a requested layer has no matrix | choose fitted layers |
| `JLENS_READOUT_INPUT` | the input is not exactly one of text or token ids, or is out of range | correct the input |
| `JLENS_OVERRIDE_NOT_NEEDED` | the gate already opens this use | nothing to do |
| `JLENS_OVERRIDE_NOT_FOUND` | no override stands for this use | nothing to revoke |
| `JLENS_PATH_OUTSIDE_ROOT` | the path is outside the J-Lens root | use a directory under `JLENS_ROOT` |
| `JLENS_UNSAFE_FILE` | the file is not plain tensors | use a lens saved as weights only |
