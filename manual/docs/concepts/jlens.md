---
sidebar_position: 4
title: What a J-Lens Readout Is
description: "A J-Lens readout reads what the served model is poised to say at each layer; it is a read, not an explanation of why"
---

# What a J-Lens readout is

A language model builds its answer in steps, one layer at a time. At every layer each position of the input holds a
vector, the **residual stream**, and only the last layer's vector is turned into a choice of next token. A **J-Lens**
(Jacobian lens) readout asks, at an earlier layer: *if the model had to answer from this vector, what would it say?*

It is a **read of what the model is poised to say** at that layer and position. It is **not a cause**: it does not say
why the model answers as it does, which part of the model produced the answer, or what would change if that layer were
different.

## How the read is made

For each fitted layer the lens holds one square matrix, fitted in miWorkbench on the same model. A readout at layer
*L* and position *p* takes the residual-stream vector *h* there and:

1. **transports** it with the layer's matrix, *J_L h*, toward the space the last layer works in;
2. applies the model's own **final norm**;
3. **unembeds** it with the model's own output matrix, turning it into a probability for every token, and keeps the
   top *n* tokens.

The **logit** type skips step 1: the vector is normed and unembedded as it is (the "logit lens"). Shown side by side,
the two types show how much the fitted matrices add over reading the raw vector.

The answer is a grid: one row per position, one column per layer, and in each cell the top tokens with their
probabilities.

## What a readout can tell you

- Where in the stack a token the model will say, or a related intermediate, first reaches the top of the list.
- Whether a concept the prompt never names is already present at a middle layer (the acceptance check at mount
  measures exactly this over the reference's multihop prompts: how often the hidden intermediate ranks in the top 10
  at some layer, compared with the plain logit lens).
- How the read differs with and without the lens (the jacobian and logit types).

## What a readout cannot tell you

- **Why.** A token near the top at layer 12 is a token the vector at layer 12 points toward. It does not show that
  layer 12 decided anything, nor that removing what it reads would change the answer.
- **Anything about other weights.** A lens is fitted on particular weights. When the served weights change (a new
  checkpoint, an adapter, a trainer's commit), the lens is marked **stale** and its reads describe weights that are no
  longer served.
- **Anything at another scale.** miWorkbench's **gate** records whether the lens's claims held up when they were
  tested. **Go at larger scale** means the claim set did not replicate at this scale: the lens is open for use, and
  its reads are reads, not established findings about this model.

A readout is evidence for where to look, not proof of what to change. To act on the model, use the tools built for
that and the evidence they need: a validated circuit, or a J-Lens [intervention profile](/features/jlens-intervention-profiles),
which carries miWorkbench's experiment record and needs the lens's gate to open intervening, or your override.

## Where to go next

- [J-Lens lenses](/features/jlens-lenses): import, validate, mount and read through a lens on miServer.
- [J-Lens watchlists](/features/jlens-watchlists): arm calibrated concepts on live requests and read what fired,
  with no text kept.
- [J-Lens intervention profiles](/features/jlens-intervention-profiles): change what the served model writes on a
  lens's layers (additive, projective ablation, clamp or coordinate swap).
- [How Monitoring Works](/concepts/monitoring): the other read-only view of the residual stream, through a sparse
  autoencoder (SAE).
