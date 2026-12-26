---
sidebar_position: 6
title: Clusters
---

# Clusters — Imported Steering Definitions

The **Clusters** page runs portable cluster definitions — groups of SAE features tuned together in
miWorkbench (or shared by the community on Hugging Face) — as one-click steering profiles. A cluster
carries its author's narrative, every member's tuned strength, a validated strength budget, and full
provenance; activating it applies **all members together** with zero manual tuning.

## Importing

Click **Import** on the Clusters page. Three ways in:

- **Paste JSON** — paste a `mistudio.cluster-definition/v1` document (or a
  `mistudio.cluster-bundle/v1` with up to 50 definitions).
- **Upload file** — a `.cluster.json` exported from miWorkbench.
- **Hugging Face** — browse cluster packs (repos tagged
  `mistudio-cluster-definition`), optionally filtered to your loaded model, and import them.
  Public packs need no Hugging Face account. With a token saved on the **Settings** page (or
  `HF_TOKEN` set), the server's token is used, so private packs it can read are browsable too.

Imports are validated strictly against the frozen v1 contract (size ≤ 1 MB, ≤ 20 members, ≤ 50
definitions per bundle, no filesystem paths, nothing is ever executed). Bundle items import
independently — one bad definition never blocks the rest.

### Compatibility

Each import is assessed against the attached SAE:

| Outcome | Meaning |
|---|---|
| imported | Bound to the attached SAE (warnings shown for model/layer differences) |
| imported unbound | No SAE attached, or the definition's feature space differs — the cluster imports for inspection and binds later |
| blocked at activation | The hard gate: a cluster whose declared `n_features` doesn't match the attached SAE, or whose member indices are out of range, refuses to activate (nothing is partially applied) |

An **unbound** cluster binds automatically the first time it activates successfully against a
compatible SAE. Compatible includes the weights: when the definition records the SAE's
`weights_sha256` and the attached SAE's file has another, the activation is refused (`422
VALIDATION_ERROR`, naming both hashes) and nothing binds, because a different SAE of the same shape
gives the member indices other meanings. A request that names such a cluster (`profile` on a chat or
completions request) is refused the same way (`400`, code `invalid_feature_index`, the code its
width check uses). A cluster that was bound at import is not judged again while it is served
through the same SAE: its import already compared the hashes and warned. A bound cluster serves
only through the SAE id it is bound to (any other is refused, `400 SAE_NOT_ATTACHED`, whose message names the SAE
the cluster needs and the SAEs attached); if that SAE has since
been replaced by a different weights file under the same id, or the cluster has been pointed at
another SAE, the bind never compared it, so it is judged as a late bind and refused the same way
(the details also carry `import_sae_id` and `import_weights_sha256`). A cluster imported unbound and
then bound by editing its `sae_id` (`PATCH /api/profiles/{id}`) is judged the same way, since that
edit compares nothing (`import_sae_id` is then `null`). When either hash is unknown, nothing is
compared.

## Activating & the intensity dial (λ)

**Activate** applies every member at `strength x λ` (a version 2 document's strength already carries its sign; a member
whose sign contradicts it is refused `STEERING_SIGN_CONFLICT` at import). A value beyond the ±300 steering range is
**refused** (`STEERING_STRENGTH_OUT_OF_RANGE`), never clamped: the import answers `max_servable_intensity`, the
largest λ at which every member stays inside it, and a document whose authored `intensity_range` reaches past it is
refused at import. miServer serves scope `all` (every position) and unit `raw_decoder_absolute`; a document stating
another refuses `STEERING_SCOPE_NOT_SUPPORTED` or `STEERING_UNIT_UNSUPPORTED`. The cluster card shows both.
Member strengths are stored exactly as authored (λ=1 basis) — the **intensity dial** scales them at
apply time, within the definition's declared safe range (`budget.intensity_range`; dialing to 0 is
always allowed). Changing λ while the cluster is active re-applies immediately; a failed re-apply
rolls the dial back so the display never lies about what's running.

Clusters are profiles under the hood: activating one deactivates any active manual profile (one
active steering configuration at a time), and the per-request `profile` parameter on
`/v1/chat/completions` accepts cluster names too — scaled by the cluster's current λ.

:::caution Editing
An imported cluster's steering values can't be edited directly (that would silently diverge from
the stored definition and double-scale under λ). Adjust the dial, or re-import an updated
definition. Name and description edits are fine, and so is changing the bound SAE, all through **Edit** (below).
:::

## Changing the bound SAE

Each cluster card has an **Edit** button. Its dialog changes the cluster's name, its description, and the SAE and
layer it is bound to: it shows the binding now, lists the SAEs this miServer holds (with the layer each was trained
for, and where it is attached), and saves only the fields you changed with `PATCH /api/profiles/{id}` (`name`,
`description`, `sae_id`, `layer`). The layer defaults to where the chosen SAE is attached, else the layer it was
trained for. The feature strengths are not editable (miServer refuses `steering` for a cluster: use the dial, or
import an updated definition). Nothing changes in live steering until the cluster is activated again.

That next activation is judged against the **definition's** weights, like any late bind (operator decision
LATE-BIND-SWAP-READING, 2026-11-28): when the definition records a `weights_sha256` and the new SAE's weights file has
another, the activation is refused (`422 VALIDATION_ERROR`, naming both hashes; `details.import_sae_id` is the SAE the
cluster was bound to before, or `null` when it was bound by an edit) and nothing is steered. The card keeps the
refusal, with both hashes, until the next successful activation or a new binding. A matching SAE serves; an unknown
hash on either side is not compared. If you are refused, attach the SAE the cluster was built on, or point the cluster
back at it.

## Exporting

**Export** re-emits the exact original document — byte-for-byte lossless, including any additive
fields from newer producers. The file it downloads is the portable artifact; share it, publish it
to Hugging Face, or import it into another miServer or miWorkbench instance.

## Co-Activation Sensing

With a cluster active, **sensing** watches every forward pass for moments where the cluster's
members fire *together* — evidence that the concept the cluster encodes is live in the model's
processing. Toggle it per cluster (the pulse icon on the cluster card); it arms automatically
whenever that cluster is active with an SAE attached, and the **Co-Activation Sensing** panel
shows events live.

**What counts as an event:** at a token position, a member *fires* when its activation exceeds
`θᵢ = max(θ_floor, ε · max_activationᵢ)` (ε = 0.1 by default; definitions without
`max_activation` data — or with zero/negative values — get an **infinite threshold** and never
fire unless a positive `theta_floor` is configured; definitions with *no* usable thresholds
refuse to arm with an actionable message, and the panel shows a *floor-only thresholds* warning
when the floor alone governs). An **event** is a position where at least `min_k` members fire at once — by default **all**
members that *can* fire (members without usable activation statistics are excluded from the
baseline, since they never fire). Consecutive firing positions merge into one span. The quorum
is adjustable live from the sensing panel (or
`PUT /api/sensing/{id}/config`); the adjustment is stored miServer-locally, so re-exporting the
cluster stays lossless.

:::caution Upgrading from earlier builds
The default quorum used to be ~30% of members (minimum 2). Clusters that produced events under
the old default may go quiet after upgrading — that's the stricter all-members default, not a
fault. Lower the quorum from the sensing panel to taste.
:::

**One report per moment:** every request re-processes its full prompt (chat history included),
so without deduplication the same co-firing moment would re-report on every subsequent turn.
miServer suppresses re-read history — positions inside the longest common prefix with the previous
sensed request are skipped (`SENSING_DEDUP_HISTORY=false` restores per-turn re-reporting). The
comparison is token-exact: moments inside a previous *assistant reply* stay deduplicated only
when the chat template re-tokenizes that reply identically — on models where it doesn't
round-trip token-for-token, those moments may re-report once per turn (prompt/template moments,
the common case, always dedup).
Event detail views **highlight the fired span** inside the context window, so the prime token is
obvious at a glance.

**Attribution convention:** an event attaches to the token being *read* at that position — the
token the model emits next is unknowable at sensing time. **Speculative decoding disables
sensing** for those requests (verification passes re-run rejected positions, which would corrupt
position accounting) — with a draft model configured, expect zero events while status shows
armed; the skip is logged per request. The
`ambient_fired_count` field (how many features across the *whole* SAE fired — the
"alone vs. within a crowd" signal) is best-effort: it is filled only when full-width monitoring
happens to be running, and is never estimated.

**Context & privacy:** each event stores a ±K token context window (default 16, max 64;
set `context_tokens: 0` in the definition's `sensing` block to keep events without text).
Context is user content in the database — retention is bounded by construction
(newest 1000 events per cluster, 7-day age cap, pruned automatically), events can be cleared
from the panel, and WebSocket payloads never carry the context text.

**Performance:** sensing is a member-only encode (≤ 20 encoder columns) per pass — microseconds.
The panel shows per-request overhead and warns above 5 ms. Armed sensing forces requests onto
the serial path so events attribute to the right request; with sensing off the cost is one
boolean per pass.

## API

Everything is available programmatically under `/api/clusters` — list, import, hub search
(`/api/clusters/hub/search`), activate/deactivate, intensity (`PUT /api/clusters/{id}/intensity`,
`PUT /api/clusters/active/intensity`), and export. See the API reference for shapes.
