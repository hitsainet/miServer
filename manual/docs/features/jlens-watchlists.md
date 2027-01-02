---
sidebar_position: 7
title: J-Lens watchlists
description: "Import a J-Lens watchlist from miWorkbench, arm it on live requests through a mounted lens, and read what it recorded, with no text kept"
---

# J-Lens watchlists

A **J-Lens watchlist** names a few concepts, each as one or more token ids with a threshold, and says how to score
them through a [J-Lens lens](/features/jlens-lenses): at which layers, against which control tokens, and by which
scoring definition. miWorkbench fits the lens, calibrates the thresholds and exports the watchlist inside a J-Lens
handoff. Armed in miServer, a watchlist reads every live request at its layers and records, for each window (the
whole request, the prompt, the response, or the last user message), whether each concept was over its threshold.

## What a watchlist is, and is not

A watchlist result is a read of what the served model is **poised to say** at the watched layers, compared with the
threshold miWorkbench calibrated. It is not an account of why the model answers as it does, and it is not a
classifier of the user's text.

- A watchlist that does not fire is not evidence that the concept is absent: absence of a signal is not evidence of absence.
- A watch result is a reading of what the model is poised to say; it claims nothing about subjective experience.

**No text is kept or sent.** Results name concepts by their number (`concept_index`), never by their token text,
and carry no prompt or reply. The concept tokens live only in the stored watchlist, which the panel reads to label
the numbers. The live display, the events, the export and the telemetry records carry the numbers only.

## Importing a watchlist

On the **J-Lens** page, **Import watchlist** takes one watchlist entry of a miWorkbench J-Lens handoff: its
watchlist document and its scoring block, pasted or chosen as a file. Import checks that miServer can score the
entry exactly as miWorkbench did and refuses, naming every problem at once:

- `WATCHLIST_UNSCORABLE`: a field is missing, holds a value the scoring definition does not admit, or disagrees with
  another (for example the window aggregation against the calibration record). A bare watchlist document, without
  its scoring block, is refused: it carries no token ids.
- `WATCHLIST_DEFINITION_UNKNOWN`: miServer does not hold the scoring definition the entry names.
- `WATCHLIST_CONFLICT`: the same entry is already imported, or (when asked to fail) a watchlist has the name.

Importing arms nothing and needs no lens.

## Arming a watchlist

**Arm** opens a dialog with the windows to report (by default the whole request, the prompt and the response).
Arming runs these gates in order, and nothing is hooked into the model until every one passes. A refusal names the
gate that refused it.

1. **Cost budget.** The measured cost of every armed probe and watchlist together must stay within the advisory
   budget (`WATCHLIST_OVER_BUDGET`).
2. **Lens identity.** The watchlist's lens must be imported and mounted on the served weights it was fitted on, not
   stale, and on an engine that can read it (`JLENS_NOT_MOUNTED`, `JLENS_IDENTITY_MISMATCH`, `JLENS_LENS_STALE`,
   `JLENS_ENGINE_UNSUPPORTED`).
3. **miWorkbench's gate.** The lens's gate must open watching (*go*, or *go at larger scale* with its note), or a
   standing **watch override** must exist. When neither holds, the dialog shows an acknowledgement: tick it and give
   a reason, and the arm records a standing watch override with your reason. Without it the arm is refused
   `JLENS_UNGATED` or `JLENS_NO_GO`.
4. **Parity.** On the served model, the lens must reproduce miWorkbench's test vectors within their tolerance
   (`WATCHLIST_PARITY_FAILED` names the worst vector and concept).

Then the watched layers are placed on the cards that hold them (a card with no room refuses, naming it). An AI
(artificial intelligence) agent's arm on a lens whose gate is closed, with no standing watch override, waits for you
on the [Approvals](/features/approvals) page; once approved, the override carries that approval.

## Windows and calibration

Thresholds were cut under one window, the **calibration window**. Results on another window are recorded as
*provisional*. A watchlist reports the windows it was armed with, one result per window per request.

## Staleness

When the served weights change under a mounted lens (a new model, a checkpoint, an adapter or a trainer's commit),
the lens goes **stale** and every watchlist on it is marked stale: its results are recorded as provisional, with the
reason. Unmounting the lens, revoking the watch override or unloading the model disarms the watchlist; the list
shows why it stopped.

## Results

The **Results** list shows recorded results, newest first, and new ones as they arrive. Select a watchlist to see
only its results, with each concept labelled by its token from the stored watchlist; **Fired only** keeps the
results where a concept was over its threshold. Each result shows the window, the outcome (a skip names its
reason), how many concepts fired, and any judge-independence warning from miWorkbench's calibration record.

**Clear results** removes one watchlist's recorded results; **Clear all results** removes every watchlist's.
**Disarm** stops a watchlist and releases the lens layers nothing else needs; its results stay. **Delete** removes a
disarmed watchlist and its results.

## For agents

Every action here is a Model Context Protocol (MCP) tool in the `miserver_jlens` category, called through
miWorkbench: `miserver_import_watchlist`, `miserver_list_watchlists`, `miserver_get_watchlist`,
`miserver_arm_watchlist`, `miserver_disarm_watchlist`, `miserver_delete_watchlist`, `miserver_watchlist_events`,
`miserver_get_watchlist_event` and `miserver_clear_watchlist_events`.
