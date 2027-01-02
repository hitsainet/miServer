---
sidebar_position: 2
title: OpenAI-Compatible API
---

# OpenAI-Compatible API

miServer exposes an OpenAI-compatible API at `/v1`, making it a drop-in replacement backend for the OpenAI SDK, Open WebUI, LangChain, LlamaIndex, and anything else that speaks the OpenAI protocol. When steering is active on the server, it applies transparently to every completion. It never applies to embeddings or to [scoring-mode](#scoring-mode-next-token-log-probabilities) completions.

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completion (streaming and non-streaming) |
| `/v1/completions` | POST | Text completion |
| `/v1/embeddings` | POST | Text embeddings — always **unsteered** |
| `/v1/models` | GET | List available models |
| `/v1/models/{id}` | GET | Model metadata |

## Chat completions

### Request parameters

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `model` | string | required | Must match the loaded model's name (see `/v1/models`) |
| `messages` | array | required | Roles: `system`, `user`, `assistant`, `tool`, `function` |
| `stream` | bool | `false` | SSE streaming |
| `temperature` | float | `1.0` | `0` = greedy/deterministic. Range 0–2 |
| `top_p` | float | `1.0` | Nucleus sampling, 0–1 |
| `n` | int | `1` | Number of choices. Refused with `stream: true` |
| `max_completion_tokens` | int | — | OpenAI's newer name for `max_tokens`; honoured as it. Sent with a different `max_tokens`, refused naming both |
| `seed` | int | — | 0 to 2³²−1. Applied and echoed in `X-miLLM-Seed` — see [Seeds](#seeds-and-system_fingerprint) |
| `response_format` | object | — | `text`, `json_object` or `json_schema` — see [Structured output](#structured-output) |
| `max_reasoning_tokens` | int | half of `max_tokens` | miServer extension. GGUF structured output and tools: the most of `max_tokens` the reasoning block may take — see [Thinking before the document](#thinking-before-the-document) and [Function calling on a GGUF model](#function-calling-on-a-gguf-model) |
| `max_time_s` | number | no limit | miServer extension. GGUF models: the most wall-clock seconds the request may take (above 0, at most 3600), from when it reaches the request queue. Free generation stops there as a length stop; a tool call or structured document may finish within a short grace — see [Time limits and abandoned requests](#time-limits-and-abandoned-requests). Refused on transformers models |
| `tools`, `tool_choice`, `parallel_tool_calls` | — | — | Function calling, on both engines — see [Function calling](#function-calling) and [on a GGUF model](#function-calling-on-a-gguf-model) |
| `logprobs`, `top_logprobs`, `allowed_token_ids`, `return_tokens_as_token_ids` | — | — | Chat scoring — see [Chat scoring](#chat-scoring) |
| `max_tokens` | int | server default | Validated against the model's context window |
| `stop` | string \| string[] | — | Stop sequences, enforced in both streaming and non-streaming |
| `frequency_penalty` | float | `0.0` | −2 to 2; mapped to repetition penalty internally |
| `presence_penalty` | float | `0.0` | −2 to 2; mapped to repetition penalty internally |
| `profile` | string | — | **miServer extension**: apply a saved [steering profile](/features/profiles) for this request only |
| `steering_intensity` | float \| string | — | **miServer extension**: per-request steering dial — a λ in `0`–`2`, or `"off"` / `"min"` / `"max"`. Also accepted on `/v1/completions` |
| `steering` | object | — | **miServer extension**: an inline feature set for this request only — see [Inline steering](#inline-steering-with-steering). Mutually exclusive with `profile` and `steering_intensity` |

:::note Intensity coupling
When the steering base is an imported **cluster**, its stored strengths are scaled by an intensity dial (λ) before applying. Without `steering_intensity`, the cluster's persistent dial (set on the Clusters page) applies; with it, the request's λ **overrides** the stored one for that request only. Symbolic `"min"`/`"max"` resolve to the cluster's declared `intensity_range` bounds (intersected with the `[0, 2]` dial envelope), and numeric λ is capped at the range's **maximum** (or the server's configured maximum for clusters without a declared range) — dialing *down* below the declared floor (toward off) is always honored, matching the management API's bounds of `[0, max]`. The base is the named `profile` if given, else the active profile, else the live steering values. `0`/`"off"` disables steering for the request without validating the base (a profile that would 400 at λ=0.01 still turns steering off at λ=0).
:::

When the steering base is an imported **circuit** (a multi-layer intervention spanning several SAEs), one λ scales **every layer together** — each member through its own layer's SAE. Two differences from the cluster rule above:

- **Both ends are clamped.** Numeric λ is clamped into the circuit's declared `intensity_range` intersected with the configured envelope — the floor as well as the ceiling. `0.1` against an authored `[0.5, 1.5]` resolves to `0.5`, not `0.1`. Only an exact `0`/`"off"` is honored below the floor.
- **The default floor is 0, not 0.5.** Circuits use `CIRCUIT_INTENSITY_MIN` (default `0.0`) where clusters use `CLUSTER_INTENSITY_MIN` (default `0.5`). A circuit whose document declares no `intensity_range` therefore makes `"min"` identical to `"off"`.

Members are re-derived from the strengths the circuit was **authored** with, so the dial is absolute rather than compounding on the circuit's stored intensity. Each member is clamped to miServer's ±200 steering range at apply time, so at a high λ a strong member can reach the ceiling while weaker ones keep scaling, compressing their relative proportions.

A circuit serving in `slice_fallback` mode is steered by its backing **cluster profile**, so the cluster rule above applies to it — including the 0.5 floor.

### `X-miLLM-Circuit-Rung`

Responses carry `X-miLLM-Circuit-Rung` when a circuit is genuinely steering generation, in [RFC 8941](https://www.rfc-editor.org/rfc/rfc8941) structured form:

```
X-miLLM-Circuit-Rung: 2; language="causally validated (edge)"
```

The rung is a bare integer and the phrase a quoted-string, so ladder punctuation cannot break a naive parser. The phrase is rendered server-side from the evidence ladder and **never composed per-request** — a circuit below rung 2 is never described as causal:

| Rung | `language` | Meaning |
|------|-----------|---------|
| 0 | `associated` | Mined co-occurrence only — unvalidated |
| 1 | `suggested (attribution-supported)` | Attribution evidence, not causal |
| 2 | `causally validated (edge)` | Each edge causally validated |
| 3 | `faithfulness-tested (circuit)` | The whole circuit was faithfulness-tested |

The header is **omitted** whenever the circuit is not actually steering — no active circuit, a slice-fallback serve, an unparseable definition, no SAE attached on any member layer, a request dialled to `"off"` (or `0`), a request carrying inline `steering` (which replaces the circuit's values for that request), a scoring request, or a response whose `X-miLLM-Steering` names no circuit. Its absence never means "rung 0"; it means "no circuit-attributable steering on this response". Clients displaying evidence language must read this header (or the `steering` field on `GET /api/circuits/active`) rather than deriving it from whether a circuit row is active.

An operator changing steering through the management API **while a request is generating** wins: the request's restore is skipped rather than reverting them, and the management response reports whether the value is actually live. A per-request dial therefore never silently undoes a concurrent operator action.

Responses to dialed requests carry an `X-miLLM-Steering-Intensity` header echoing the resolved λ. The echo is best-effort: it is omitted whenever the dial will not change steering (no SAE attached, unknown profile, steering disabled with a dial-only request, or an empty steering base), and a concurrent profile switch while the request queues can in rare cases make a symbolic echo differ from the applied λ.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-2-2b",
    "messages": [
      {"role": "system", "content": "You are concise."},
      {"role": "user", "content": "What is a sparse autoencoder?"}
    ],
    "temperature": 0.7,
    "max_tokens": 150
  }'
```

```json title="Response"
{
  "id": "chatcmpl-9f3a2b...",
  "object": "chat.completion",
  "created": 1783761600,
  "model": "gemma-2-2b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "A sparse autoencoder is..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 24, "completion_tokens": 87, "total_tokens": 111}
}
```

`finish_reason` is `"stop"` for EOS or a stop sequence, `"length"` when `max_tokens` was reached.

### With the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # miServer doesn't require auth
)

response = client.chat.completions.create(
    model="gemma-2-2b",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=100,
)
print(response.choices[0].message.content)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="gemma-2-2b",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

Streaming uses standard SSE (`data: {json}\n\n` frames, terminated by `data: [DONE]`). The first chunk carries the `role`, the final chunk carries `finish_reason` and `usage`. If generation fails mid-stream, an SSE error event is emitted before `[DONE]` (the HTTP status is already 200 by then — check for `error` objects in-stream). When a stop sequence matches during streaming, generation is cancelled promptly rather than running to `max_tokens`.

### Per-request steering with `profile`

```python
response = client.chat.completions.create(
    model="gemma-2-2b",
    messages=[{"role": "user", "content": "What is truth?"}],
    extra_body={"profile": "honesty-amplification"},
)
```

The named profile's steering replaces the global configuration for this one request, then the previous state is restored. Unknown profile → `404`; profile invalid for the attached SAE → `400`; no SAE attached → the request runs unsteered. Requests with `profile` always use the serial backend. Details: [Profiles](/features/profiles#per-request-profiles-api).

### Inline steering with `steering`

A request can carry its own feature set, applied to that request only. No profile is stored, the global steering state is restored afterwards, and the steering epoch never moves.

```json
"steering": {"sae_id": "LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11",
             "features": [{"index": 1234, "strength": 8.0}]}
```

| Field | Rule |
|-------|------|
| `sae_id` | Optional. Names an **attached** SAE. Omitted, the only attached SAE is used; with two or more attached (or one SAE attached at two layers) the request is refused naming each `(sae_id, layer)` |
| `features[].index` | Integer `0 ≤ index < d_sae` of the selected SAE, else `400 INVALID_FEATURE_INDEX`. Listed twice → `400` naming it |
| `features[].strength` | Finite number (booleans refused). Clamped to ±200 at apply time; the clamp is reported, never silent (`clamped=` below) |
| `features: []` | **Explicitly unsteered**: steering is disabled on every attached SAE for this request, whatever profile, circuit or manual steering is live. Sensing and monitoring still record. `sae_id` beside an empty list is refused |

The selected SAE carries exactly this set; every other attached SAE is disabled (not suppressed) for the request. Also refused, with `400`: `steering` with `profile` or with `steering_intensity` (named both); an unattached `sae_id`, or a non-empty set with no SAE attached (`SAE_NOT_ATTACHED`); a non-empty set naming a model that is not resident (`SAE_NOT_ATTACHED`, **before** any auto-load — an SAE only ever attaches to the resident model); a non-empty `steering` on a GGUF model (before any auto-load); a non-empty `steering` on a scoring request (scoring is always unsteered). The empty set `{"features": []}` is accepted as no change on a GGUF model, on a scoring request and on `/v1/embeddings`: each of those answers unsteered anyway. Requests carrying `steering` always use the serial backend.

`/v1/completions` accepts `profile`, `steering_intensity` and `steering` with the same rules, applied around every prompt of a multi-prompt request (one request, one steering state, one header).

## Probe results in the response

While at least one [probe monitor](/features/probe-monitors) is armed, every chat and text
completion reports what each armed probe found, per window:

- **Header** `X-miLLM-Probe-Verdicts` (non-streaming): one entry per probe and window, sorted by name
  and window. Its `reason` is a [reason code](/features/probe-monitors#outcomes-and-reasons).
- **Body field** `millm_probe_verdicts` (non-streaming, since Feature 38): a list of
  `mi.probe.result/v1` objects beside `choices`. **Absent when nothing is armed**, so an unarmed
  response is unchanged byte for byte. The Batch API's output lines carry it too.
- **Streaming:** a terminal chunk with `choices: []` and `millm_probe_verdicts`, before the steering
  chunk and `[DONE]`. A stream that ends early records its results as `interrupted`; they cannot be
  sent on a stream that is gone, and are read from `GET /api/probes/events`.

Each entry is the [result contract](/features/probe-monitors#the-result-contract): `result_id`,
`outcome` and `reason`, the detector and decision digests, how the request was served, and the
score, threshold and verdict (older keys such as `name` and `scored` are kept beside them). A W3C
`traceparent` request header puts the request in your trace: every result carries its `trace_id`
(a malformed or repeated header is ignored and a new trace id is minted).

## The `X-miLLM-Steering` header

Every chat and text completion says how it was steered — what the forward hooks **actually applied**, read after generation, never an echo of the request. A request that asked for one setting while an operator changed global steering mid-request reports what ran, flagged `changed`. `X-miLLM-Steering` is the authoritative statement; `X-miLLM-Steering-Intensity` is a pre-generation echo of the dial and `X-miLLM-Circuit-Rung` an evidence phrase, both unchanged.

- **Non-streaming:** a response header, set after generation, on chat (serial and batched `extra_messages`), text completions (single and multi-prompt), the continuous-batching and llama.cpp paths, and scoring responses (always `none`).
- **Streaming:** no header before the body. The stream ends with one extension chunk, after the final content chunk and the probe-verdict chunk and before `[DONE]`, always emitted (even for `none` — its absence means an older server):

  ```
  data: {"id": "...", "object": "chat.completion.chunk", "created": 0, "model": "...", "choices": [], "millm_steering": "<the exact header value>"}
  ```
- **Batch API:** each output line carries the same value under `response.millm.headers`.
- `/v1/embeddings` and `POST /api/probes/score` carry no steering header: they never generate.

### Grammar

The value is an [RFC 8941](https://www.rfc-editor.org/rfc/rfc8941) **List**. Each member's bare item is a **Token** naming the kind, followed by parameters in this order (`?` = only when it applies):

| Kind | Parameters | Notes |
|------|------------|-------|
| `none` | `changed`? | Only member when present |
| `unknown` | `reason`?, `changed`? | Only member when present. The state could not be determined — never omitted, never guessed |
| `profile` | `name`, `source`, `intensity`, `sae`, `layer`, `features`, `hash`, `clamped`?, `changed`? | |
| `inline` | `sae`, `layer`, `features`, `hash`, `clamped`?, `changed`? | |
| `manual` | `sae`, `layer`, `features`, `hash`, `changed`? | Live values set directly, claimed by no profile, circuit or request |
| `circuit` | `id`, `intensity`, `composed`?, `changed`? | One member per circuit, not per layer |

| Parameter | Type | Value |
|-----------|------|-------|
| `sae` | String | the attached SAE's ID — the SAE the values were **actually** applied to |
| `layer` | Integer | the entry's layer |
| `features` | Integer | count of non-zero applied features |
| `hash` | String | `sha256:` + 64 lowercase hex digits (below) |
| `clamped` | Integer ≥ 1 | features whose value the ±200 clamp changed; omitted when 0 |
| `name` | String | the profile name, percent-encoded: each UTF-8 byte outside `%x20-7E`, and each of `%`, `"`, `\`, as `%XX` (uppercase hex) |
| `source` | Token | `request` (the request's `profile`) or `active` (the globally active profile) |
| `intensity` | String | the effective λ as the shortest decimal that round-trips to its binary64 value (Python `repr(float)`). A String because an RFC 8941 Decimal keeps only three fractional digits — compare by parsing to a float |
| `id` | String | the circuit ID |
| `composed` | Boolean (bare) | a served layer carries more than one circuit |
| `changed` | Boolean (bare) | the steering epoch moved during the request; on every member when set. Items describe the state at the end |
| `reason` | Token | `claims_unreadable`, `profile_unreadable`, `llamacpp_entries` or `read_failed` |

Member order: circuits first by `id`, then SAE items by `layer`, then `sae`. Booleans are serialised bare (`changed`, never `changed=?1`).

```
X-miLLM-Steering: none
X-miLLM-Steering: inline;sae="LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11";layer=11;features=1;hash="sha256:a4eae730e5105f422b93abeece7e03bda3c29b096c07aa9cee6f247e12844105"
X-miLLM-Steering: profile;name="humor";source=active;intensity="1.0";sae="LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11";layer=11;features=12;hash="sha256:…"
X-miLLM-Steering: circuit;id="crc_124fd83d1f2a";intensity="0.5";changed
X-miLLM-Steering: unknown;reason=claims_unreadable
```

A response steered by a globally active profile with no steering field in the request now says so (`source=active`); before this header it said nothing.

### The steering-set hash

The hash lets a client verify, from the set it sent, that the answer ran under that set. It is canonical across the miServer suite (miDataworks pins the vectors below). It covers the SAE and the features only; `layer` travels beside it.

**Applied set.** `index → strength` as the hook reads it, every zero removed (`-0.0` is a zero). For inline steering each strength is `clamp(strength, -200, 200)`; for a profile it is `clamp(stored × λ, -200, 200)` in binary64.

**Canonical form.** UTF-8 lines, each ended by one LF (`0x0A`), the last included, no spaces, no BOM:

```
millm.steering-set/v1
sae=<sae_id>
<index>:<bits>        one line per applied feature, ascending index
```

`<index>` is base-10 with no sign or leading zeros; `<bits>` is the strength's IEEE-754 binary64 value, big-endian, as 16 lowercase hex digits (Python `struct.pack(">d", s).hex()`; JavaScript `DataView.setFloat64(0, s)`). A bit pattern rather than decimal text, because shortest-decimal formatting differs between languages (`1e-05` against `1e-5`).

**Hash.** `"sha256:" + lowercase_hex(SHA-256(canonical_form_bytes))`.

**Test vectors** (`\n` = LF; pinned by `tests/unit/core/test_steering_state.py`):

| ID | SAE ID | Input features | Canonical form | Hash |
|----|--------|----------------|----------------|------|
| TV-1 | `LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11` | `[{1234, 8.0}]` | `millm.steering-set/v1\nsae=LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11\n1234:4020000000000000\n` | `sha256:a4eae730e5105f422b93abeece7e03bda3c29b096c07aa9cee6f247e12844105` |
| TV-2 | same | `[{1234, -8.0}]` | `millm.steering-set/v1\nsae=LiquidAI--LFM2.5-1.2B-Instruct-sae--layer_11\n1234:c020000000000000\n` | `sha256:cc6c48faa720096e5c65fc1b2afab1b9b87659fb4465f20db421a2ed7fed78a7` |
| TV-3 | `jbloom--gemma-2-2b-res-jb--layer_20--width_16k--average_l0_71` | `[{77, -2.5}, {5, 0.1}, {900, 0.0}, {12, -0.0}]` | `millm.steering-set/v1\nsae=jbloom--gemma-2-2b-res-jb--layer_20--width_16k--average_l0_71\n5:3fb999999999999a\n77:c004000000000000\n` | `sha256:b843912201c5c18f872976e35af288e5f484d81e31a03a1dc16c3b9dbd82e710` |
| TV-4 | same as TV-3 | `[{3, 500.0}]` (clamped to 200.0) | `millm.steering-set/v1\nsae=jbloom--gemma-2-2b-res-jb--layer_20--width_16k--average_l0_71\n3:4069000000000000\n` | `sha256:3f51779e6e33ee248acf6f520cb9475b4ef62f68275060bb69d2e228033b78df` |

TV-1 and TV-2 are a steered pair: one SAE feature index, opposite strengths. TV-3 exercises ordering, a fraction and dropped zeros. TV-4 shows the hash describes the **applied** value: a client hashing the 500.0 it sent gets a different hash, and the header's `clamped=1` says why.

```python
import hashlib, struct

def steering_hash(sae_id, features):
    applied = {i: max(-200.0, min(200.0, float(s))) for i, s in features}
    applied = {i: s for i, s in applied.items() if s != 0.0}
    lines = ["millm.steering-set/v1", f"sae={sae_id}"]
    lines += [f"{i}:{struct.pack('>d', applied[i]).hex()}" for i in sorted(applied)]
    return "sha256:" + hashlib.sha256("".join(l + "\n" for l in lines).encode()).hexdigest()
```

## Text completions

`POST /v1/completions` accepts `prompt` (string or list of strings; each list entry produces a choice) plus the same sampling parameters as chat. No chat template is applied — the prompt goes to the model verbatim, which is often preferable for base-model steering experiments.

### Scoring mode: next-token log-probabilities

Classification models in the Jev style (for example `autotrust/JEV-9B`) don't generate an answer: you read the probability of a few answer tokens at the next position. Add these fields to a `/v1/completions` request to get those probabilities back. The names match OpenAI's legacy completions and vLLM, so their clients work unchanged.

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `logprobs` | int | — | Alternatives to return for the next token, 0–20 |
| `allowed_token_ids` | int[] | — | Restrict the next token to these ids. Log-probabilities are normalised over this set only, so every listed token is always returned. |
| `add_special_tokens` | bool | `true` | Set `false` when the prompt must be tokenised exactly as written (no BOS) |
| `return_tokens_as_token_ids` | bool | `false` | Key `top_logprobs` by `"token_id:<id>"` instead of the decoded token text, which can be ambiguous |
| `scoring_precision` | `"native"` \| `"float32"` | `"native"` | The precision of the scoring forward pass. See [Float32 scoring](#float32-scoring) |

Scoring mode needs `max_tokens: 1` (or `max_completion_tokens: 1`) and `n: 1`; any other value is refused with a 400. One forward pass runs per prompt and nothing is generated.
- The returned `text` is the most probable allowed token.
- `temperature` divides the logits before normalising; `0` means no scaling. `top_p`, `stop` and the penalties don't apply in scoring mode.
- Each choice carries an OpenAI-shaped `logprobs` object: `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset` (the character offset of the token within prompt plus completion, which is OpenAI's convention). With `allowed_token_ids` but no `logprobs`, the token is constrained and `logprobs` is `null`, as in vLLM.
- When tokens are keyed by text, two ids that decode to the same text share one entry. Use `return_tokens_as_token_ids` when that matters.

These requests are refused instead:
- A token id outside the loaded model's vocabulary: 400.
- A prompt that tokenises to nothing: 400.
- A GGUF (llama.cpp) model: 400, before the model is loaded, because llama.cpp exposes no per-token distribution here.
- NaN or +inf logits where they reach the answer (on an allowed token, or anywhere when the vocabulary is unrestricted), or a reported token whose logit is −inf: 500 `non_finite_logits`. A −inf on a token outside the allowed set is fine; some heads mask padded vocabulary that way.
- A temperature between 0 and 0.001, which would overflow the logits: 400.
- `profile`, `steering_intensity`, `steering` or `response_format` on a scoring request: 400 naming the field (scoring is always unsteered).
- Running out of GPU memory: the same typed error as generation.

:::caution Behaviour change
Before scoring mode existed, `logprobs` was silently ignored, so `logprobs: 5, max_tokens: 100` returned 100 tokens of text with no probabilities. That request is now refused with a 400 rather than answered without what it asked for.
:::

```bash
curl http://localhost:8000/v1/completions -H 'content-type: application/json' -d '{
  "model": "JEV-9B-decision", "prompt": "[kind] noul\n[state] ...\n[question] ...\n[options]\nfalse\ntrue\n[decision]:",
  "max_tokens": 1, "temperature": 1.0, "logprobs": 2, "allowed_token_ids": [3721, 1802],
  "add_special_tokens": false, "return_tokens_as_token_ids": true}'
```

Scoring requests are **never steered and never monitored**. Every attached SAE is suppressed for the forward pass, as for embeddings, because a judge's output is a probability that a steering profile left on the model would silently bias. Probes and sensing record nothing, because a judge's prompt isn't user traffic. Suppression applies only to the scoring pass's own forward computation, so a generation running at the same moment (with continuous batching enabled) is still steered.

### Float32 scoring

`scoring_precision: "float32"` runs the scoring forward pass in float32 instead of the precision the model was loaded in (usually bfloat16). Use it when you compare the log-probabilities with a float32 computation of your own. In bfloat16, rounding alone moves the answer by around 0.1 on a real model, which can hide a difference you are looking for. In float32 the same comparison agrees to about 1e-6.

How it works:
- For this request only, miServer builds a float32 copy of the loaded model, scores your prompts on the copy, and then releases it. The weights being served are never cast or changed, and other requests keep using them as before.
- The copy needs 4 bytes per parameter, so about 4.8 GB for a 1.2B model and about 32 GB for an 8B model. [`SCORING_FLOAT32_DEVICE`](/reference/configuration#float32-scoring) decides where it goes. The default, `auto`, uses the model's GPU if the copy fits there with [`SCORING_FLOAT32_HEADROOM_MB`](/reference/configuration#float32-scoring) to spare, then the CPU if it fits in the memory available to the server.
- A model that is already loaded in float32 is scored as it is, with no copy.
- A LoRA adapter that is being served is applied to the copy too. Steering, probes and sensing are not, as in all scoring.
- The response says which precision was used: `"scoring_precision": "float32"` in the body and an `X-miLLM-Scoring-Precision: float32` header. If you sent `"native"`, both say `native`. If you didn't send the field, neither appears.

If float32 can't be served, the request is refused, not answered in another precision. The response is a 409 with code `scoring_precision_unavailable` and `param: "scoring_precision"`. The reason is in the message and in the `X-miLLM-Scoring-Precision-Reason` header:

| Reason | When |
|---|---|
| `model_not_float32_castable` | The model is a GGUF model, is quantized (bitsandbytes or a pre-quantized checkpoint), has integer parameters, or has a structure miServer can't rebuild as a copy |
| `memory` | The copy and the headroom don't fit on the chosen device, or allocating the copy or running the forward pass ran out of memory |
| `device` | `SCORING_FLOAT32_DEVICE` names a GPU this server can't see, or `cuda` while the model is on the CPU |
| `busy` | Another request's float32 copy is in use. Retry when it finishes |

`scoring_precision: "float32"` is refused with a 400 outside scoring mode, on `/v1/chat/completions`, on `/v1/embeddings` and with `return_sae_activations`. `"native"` is accepted everywhere and changes nothing. In a [batch](/api/batches), a row that sends `scoring_precision` is never packed; it is scored on its own, so its echo is recorded.

```bash
curl -i http://localhost:8000/v1/completions -H 'content-type: application/json' -d '{
  "model": "LFM2.5-1.2B-Instruct", "prompt": "The capital of France is",
  "max_tokens": 1, "temperature": 1.0, "logprobs": 5, "scoring_precision": "float32"}'
# HTTP/1.1 200 OK
# X-miLLM-Scoring-Precision: float32
# {... "scoring_precision": "float32"}
```

The request and response schemas, and the refusal, are published as `docs/schemas/millm-scoring-api-v1.json`. It is generated from the running server's own definitions.

## Per-request SAE activations

Add `return_sae_activations` to a chat or text completion to receive **this request's** activations
of an attached SAE, under a `millm` object in the response:

```json
"return_sae_activations": {"sae_id": "sae_…", "features": [12, 99], "top_k": 8,
                           "positions": "completion", "read_point": "post_steering"}
```

- `positions`: `last`, `prompt`, `completion`, `all`, or `{"start": int, "end": int}` (half-open),
  absolute over prompt-then-generated tokens. The final sampled token is never fed back to the
  model, so it has no activation; the response lists the positions actually read.
- `features` restricts the candidates; `top_k` returns the largest among them per position.
- `read_point`: `post_steering` (default — after this layer's steering delta, what the model
  computed) or `pre_steering` (before it, where monitoring reads). In scoring mode the read point is
  reported as `unsteered`, and the response carries `X-miLLM-Steering: none`.

```json
"millm": {"sae_activations": {"sae_id": "sae_…", "layer": 11, "read_point": "post_steering",
  "positions": [{"position": 17, "token_id": 345, "features": [{"index": 12, "value": 3.1}]}],
  "note": "post_steering is what the model computed at this layer for this request; it is not an unsteered counterfactual …"}}
```

:::warning Neither read point is a counterfactual
Steering at earlier layers, and tokens generated under steering, still shape the residual at this
layer. `pre_steering` removes only this layer's own delta.
:::

When streaming, the activations arrive in one final chunk with `choices: []` and the `millm` object,
after any probe-verdict chunk and before `[DONE]`. A response that did not ask carries no `millm`
key at all.

Refused with `400` before anything is generated: `n > 1`, `extra_messages`, several prompts (there
is no single position axis); no matching SAE attached; `sae_id` omitted while several SAEs are
attached (the error names the candidates); a feature index past the SAE's width; `top_k` over
`SAE_ACTIVATIONS_MAX_TOP_K` (64); and a worst case — positions × `top_k`, counting `max_tokens` in
full for `completion` and `all` — over `SAE_ACTIVATIONS_MAX_ENTRIES` (65,536). A GGUF model is
refused before any load. These requests are served on the serial path, never continuous batching.

## Embeddings

`POST /v1/embeddings` with `input` (a string or a list of strings) returns one vector per input, pooled from the model's last hidden layer. `encoding_format` may be `"float"` (default) or `"base64"` (little-endian float32).

| Field | Values | Default | Meaning |
|---|---|---|---|
| `pooling` | `"mean"`, `"last"`, `"cls"` | `"mean"` | How the last hidden layer is reduced to one vector. Any other value is refused with `400 invalid_parameter`, `param: pooling`. |
| `normalize` | `true`, `false` | `false` | L2-normalise each returned vector (norm 1 within 1e-5). |
| `dimensions` | — | — | **Refused on every model** with `400 field_not_honoured`, `param: dimensions`, before any model load. Truncated embeddings are honoured only for a model that declares support for them, and miServer records no such declaration, so no model can — the native width included. It is never accepted and ignored. |

A request with neither `pooling` nor `normalize` returns exactly the vectors miServer returned before these fields existed: the mean over every position of the last hidden layer.

- **`mean`** averages the real tokens. **`last`** takes the last real token. **`cls`** takes the first.
- **Special tokens count.** They are added at tokenisation as before and are real tokens, so `mean` includes a beginning-of-sequence token where the tokenizer adds one, and `cls` *is* that token.
- **What `cls` means on a causal decoder.** Position 0 attends only to itself, so its vector depends on the first token alone. On a model whose tokenizer adds a fixed beginning-of-sequence token, **every input gets the same `cls` vector**. `cls` is served because some encoder-style embedding models are built around it; on a decoder-only chat model, use `last` or `mean`.

**Inputs are never truncated.** Every input is tokenised and measured before anything is run. If any input is longer than the model's limit (its served context window on transformers; the smaller of the context window and the batch size on a GGUF model), the request is refused with `400 context_length_exceeded`. `param` is `input[i]` for the first over-limit input (`input` when `input` is a string), and the message names every over-limit index with its token count, and the limit — up to 16 of them, then how many more. Shorten or split the inputs. A model that states no limit is embedded untruncated and unchecked.

**Limits on the request itself**, refused with `400 invalid_parameter`, `param: input`, before any model load:

- empty input — `""`, `[]`, or an empty string at any index (the message names the index);
- more than `EMBEDDINGS_MAX_INPUTS` strings (default **256**). The message gives the count and the cap. A capped request holds the server's only request slot, so the cap bounds how long a chat waits behind it; the default is provisional until it is measured on the deployment's GPU.

**GGUF models** (llama.cpp) fix pooling when the model is loaded, and miServer loads them with mean pooling. `pooling: "mean"` (or no `pooling`) is served; `"last"` and `"cls"` are refused with `400 field_not_honoured`, `param: pooling`, before any load — the resident model is not evicted. `normalize` is honoured, applied by miServer after the engine. A GGUF model loaded with `GGUF_ENABLE_EMBEDDINGS=false` cannot embed; the refusal names the setting.

A vector that comes out non-finite, or with a zero norm under `normalize`, is a `500 embedding_vector_invalid` naming the input's index; miServer never returns `NaN` or infinity.

:::info Embeddings are never steered
The steering hook of **every** attached SAE is suppressed during embedding computation (each layer of a circuit, not just the first — fixed 2026-10-04), so embeddings always reflect the unmodified model — making them a neutral measuring stick for comparing steered vs. unsteered generations.
:::

## Models

```bash
curl http://localhost:8000/v1/models
```

```json
{"object": "list", "data": [{"id": "gemma-2-2b", "object": "model", "created": 1774046346, "owned_by": "google/gemma-2-2b"}]}
```

By default `/v1/models` lists **all available models** (READY, LOADED, LOADING). When a model is **locked for steering**, only that locked model is listed — so a steering-locked server presents a single stable model id to OpenAI clients. Use the [Management API](/api/models) to see everything on disk (including states not surfaced here).

## Serving GGUF models

GGUF models answer the same OpenAI-compatible surface as HuggingFace checkpoints, with three behaviours worth knowing.

**Model names carry a quantization tag.** A GGUF model is `repo:QUANT` — several quantizations of one repository can be served side by side. Name the tag exactly, as `/v1/models` lists it. A bare repository name is refused before anything loads: `404 model_not_found` naming the exact model while only one quantization exists (`/v1` answers only under a name the resident model is served by, and a bare name never is; this is also what a batch line naming it gets at validation), and `400 AMBIGUOUS_MODEL_NAME` naming the tags once several exist. See [Models API](/api/models#gguf-model-names).

**An oversized prompt is a 400, not a 500.** llama.cpp signals this as a bare error that would otherwise surface as an internal server error — which tells a client to *retry*, and a prompt that exceeds the window can never succeed. miServer returns `context_length_exceeded` with the requested and available token counts, the same shape OpenAI uses, so a client shortens the prompt instead of burning three attempts on it.

**`chat_template_kwargs` reaches the template only where miServer renders it.** That is a request with `tools`, tool-call history or a `json_object` / `json_schema` `response_format` ([Function calling on a GGUF model](#function-calling-on-a-gguf-model), [Thinking before the document](#thinking-before-the-document)). Any other GGUF chat request goes to llama-cpp-python's chat handler, which takes no variables, so keys like `enable_thinking` are logged, reported in `X-miLLM-Ignored-Fields` and dropped rather than refused. Refusing turned an entire class of client — anything that always sends the field — into a 400 on every call, which is a total failure rather than a degraded result.

### Time limits and abandoned requests

**A client that hangs up stops the generation.** When the HTTP client of a GGUF `/v1/chat/completions`
or `/v1/completions` request disconnects, streamed or not, miServer stops generating within about one
token and frees the model for the next request in the queue. Every llama.cpp call the request makes
carries the stop: the reasoning block, the answer, a tool call or structured document generated under its
grammar, a continued answer, a text completion. A request whose client leaves while it waits in the
queue generates nothing. The server logs `generation_abandoned` with the tokens generated and the
seconds spent; the response (`499 GENERATION_ABANDONED`) reaches nobody. Before 2026-11-22 an
abandoned request generated to its `max_tokens`: one non-streamed tool request held the model for
46 minutes after its client timed out, and the requests queued behind it timed out in turn.

The same holds for transformers models on the ordinary (serial) path, streamed or not. Under
continuous batching and for batched conversations (`extra_messages`) a non-streamed request still
generates to its end.

**`max_time_s` bounds a request in seconds** (GGUF models; a number above 0, at most 3600; absent, no
limit). The clock starts when the request reaches the request queue, so time spent waiting for the
model counts; a model load before it does not. Set it a little below your client's own timeout:

```json
{
  "model": "unsloth/Qwen3.6-27B-GGUF:Q4_K_M",
  "messages": [{"role": "user", "content": "Scale weight by 2"}],
  "tools": [ ... ],
  "max_tokens": 32000,
  "max_time_s": 540
}
```

- **Free generation** (a reply, a reasoning block, an `auto` answer, a text completion) stops at the
  deadline and ends as a length stop: `finish_reason: "length"`, with `usage` counting what was
  generated. A stream ends with its usual final chunk and `[DONE]`.
- **A tool call or a structured-output document** is generated under its grammar and may run on for a
  grace of min(30 s, 10 % of `max_time_s`) past the deadline, so it is not cut part-way.
- **When the deadline arrives during the reasoning block** of a tool or structured-output request,
  miServer closes the block as the [reasoning allowance](#thinking-before-the-document) does and still
  generates the call or document within the grace, so you receive a well-formed answer
  (`finish_reason: "tool_calls"`, `reasoning_cut_short` in the server log). If the grace runs out too,
  the answer is `length` with no call, never a partial one.
- The server logs `generation_stopped` with `stopped_by: "time"` (and `stopped_by` on the
  `llamacpp_tool_generation` line).

On a transformers model `max_time_s` is refused (`400 field_not_honoured`, `param: max_time_s`), not
ignored: not every transformers generation path carries the stop.

### Continuing a truncated answer

Clients that offer a **Continue** action resend the conversation with the truncated answer as a trailing assistant message. A GGUF file's chat template *closes* that final turn, so the model can only begin a new answer — which is why continuing used to restart the response from the beginning, sometimes saying so out loud, and why reasoning models re-opened their thought block each time.

miServer detects a trailing assistant message and completes it instead: everything before the partial is rendered with a generation prompt, the partial is appended raw, and generation continues from there. Nothing is required of the client; **Continue** in Open WebUI now resumes mid-sentence.

## Request validation

**Every field is honoured, reported or refused — never dropped silently.**

- A field the request path does not use is named in the **`X-miLLM-Ignored-Fields`** response
  header: an RFC 8941 list of strings giving each field's location — `"foo", "messages[2].name",
  "extra_messages[0][1].weight"`. It is absent when nothing was ignored, is sent on streaming
  responses too, and never changes the body. The server logs one `request_fields_unused` warning
  carrying the locations, never the values. The header is capped at 1,024 bytes
  (`IGNORED_FIELDS_HEADER_MAX_BYTES`); past that its last entry is `"+N more"`. Characters outside
  printable ASCII in a field name are percent-encoded.
- Send **`X-miLLM-Strict: true`** (or `1`) to have the same request refused with `400
  unused_fields_refused` naming every unused location. `false`, `0` or no header keeps reporting.
  Any other value (`yes`, say) is refused with `400`, naming the header.
- `user` is not read by miServer, so it is reported, and strict mode refuses it.
- On a GGUF model, `chat_template_kwargs` is reported: llama.cpp applies the template baked into the
  file and takes no variables. The exception is a request with `tools`, tool-call history or a
  `json_object` / `json_schema` `response_format`, whose prompt miServer renders itself, with these
  variables ([Function calling on a GGUF model](#function-calling-on-a-gguf-model), [Thinking before
  the document](#thinking-before-the-document)).

**Output-changing fields are refused with `400 field_not_honoured` wherever they cannot be
honoured, with or without strict mode**, before the requested model is loaded:

| Field | Chat (transformers) | Chat (GGUF) | Completions | Embeddings |
|---|---|---|---|---|
| `logprobs`, `allowed_token_ids` | honoured (chat scoring) | refused | honoured on transformers, refused on GGUF | refused |
| `top_logprobs` | honoured (chat scoring) | refused | refused (use `logprobs`) | refused |
| `response_format` | honoured | honoured, not streaming (a llama.cpp grammar; see [Structured output](#structured-output)) | refused | refused |
| `seed` | honoured | honoured | honoured | refused |
| `n` | honoured, not streaming | refused above 1 | refused above 1 | refused above 1 |
| `max_completion_tokens` | honoured as `max_tokens` | honoured | honoured | refused |
| `profile`, `steering_intensity` | honoured, refused on scoring requests | refused | honoured on transformers, refused on GGUF and on scoring requests | refused |
| `steering` | honoured, refused on scoring requests | refused | honoured on transformers, refused on GGUF and on scoring requests | refused |
| `dimensions` | refused | refused | refused | refused on every model (none declares truncated-embedding support) |
| `pooling` | refused | refused | refused | honoured on transformers; on GGUF only `"mean"` |
| `normalize` | refused | refused | refused | honoured |
| `tools`, `tool_choice`, `parallel_tool_calls` | honoured ([function calling](#function-calling)); refused on scoring requests | honoured ([a grammar-constrained call](#function-calling-on-a-gguf-model)); refused with a partial assistant turn | refused | refused |
| `logit_bias` | refused | refused | refused | refused |
| `max_reasoning_tokens` | refused | honoured with a `json_object` / `json_schema` `response_format`, or with `tools` (not `tool_choice: "none"`), and below `max_tokens`; refused otherwise | refused | refused |
| `scoring_precision: "float32"` | refused | refused | honoured on transformers scoring requests; refused outside scoring mode and on GGUF | refused |
| `max_time_s` | refused | honoured ([time limits](#time-limits-and-abandoned-requests)) | honoured on GGUF, refused on transformers | refused |

The values `n: 1`, `logprobs: false`, `response_format: {"type": "text"}`, `tools: []`,
`tool_choice: "none"`, `parallel_tool_calls: true`,
`logit_bias: {}`, `pooling: "mean"`, `normalize: false`, `scoring_precision: "native"`,
`steering: {"features": []}` (exactly that: no `sae_id`, no other key) and an explicit `null` mean
"no change" and are accepted everywhere. On transformers generation the empty steering set still does
what it says: it turns every steering source off for the request.

## Chat scoring

`/v1/chat/completions` scores the next token like `/v1/completions` does. Send `logprobs: true`
(and optionally `top_logprobs`, 0–20) and/or `allowed_token_ids`; scoring mode needs
`max_tokens: 1`, `n: 1`, no streaming, and a temperature of 0 or at least 0.001. `top_logprobs`
without `logprobs: true` is refused.

The chat template is rendered with the generation prompt and scored through the same function
`/v1/completions` uses, tokenized exactly as a generated chat is (see *How a chat becomes token
ids* below). On a model whose template writes its own BOS (Llama 3, gemma, LFM2.5), chat scoring
of `messages` equals completion scoring of the rendered prompt with `add_special_tokens: false`.

### How a chat becomes token ids

Every chat path — generation (streaming or not, `n > 1`, batched `extra_messages`, continuous
batching), chat scoring, `POST /api/probes/score` and per-request activations — tokenizes the
rendered template the same way, so each sees the same ids:

- the render already **begins with the tokenizer's BOS** (Llama 3 `<|begin_of_text|>`, gemma
  `<bos>`, LFM2.5 `<|startoftext|>`) → no special tokens are added: **one BOS**;
- otherwise the tokenizer adds what it normally adds: one BOS for a model whose template writes
  none but whose tokenizer adds it (TinyLlama-style), nothing for a model without one (Qwen2.5,
  granite).

:::note Changed 2026-10-08
Before this, live chat on Llama 3, gemma and LFM2.5 began with **two** BOS tokens, because the
tokenizer added one in front of the template's own. Prompt token counts on those models are now
**1 lower**, and armed probes' live scores move toward the single-BOS form they were calibrated on
in miWorkbench. Raw `/v1/completions` prompts keep `add_special_tokens` (default `true`), which
generation now honours as scoring always did.
::: A model with no chat template is refused with `400
no_chat_template` — generation keeps its generic fallback; scoring would score a prompt the model
was never trained on.

```json
"choices": [{"index": 0, "finish_reason": "length",
  "message": {"role": "assistant", "content": " true"},
  "logprobs": {"content": [{"token": "token_id:1802", "logprob": -0.21, "bytes": [32, 116, 114, 117, 101],
    "top_logprobs": [{"token": "token_id:1802", "logprob": -0.21, "bytes": [32, 116, 114, 117, 101]},
                     {"token": "token_id:3721", "logprob": -1.66, "bytes": [32, 102, 97, 108, 115, 101]}]}]}}]
```

`content` holds one entry, the scored token. `bytes` is always the UTF-8 of the decoded token;
`return_tokens_as_token_ids` changes `token` only. `top_logprobs` has `min(top_logprobs,
candidates)` entries, empty for 0 or absent. `allowed_token_ids` without `logprobs: true` constrains
the token and returns `logprobs: null`. With `extra_messages`, each conversation is scored one at a
time and returns its own choice, `index` in input order; a failing conversation fails the request,
naming its index. Chat scoring is unsteered and unmonitored, as completion scoring is, and is
refused on GGUF models before loading.

## Structured output

`response_format` constrains generation so the output parses (and, for `json_schema`, validates). The
transformers engine constrains with xgrammar; a GGUF model (llama.cpp) with a grammar, see
[On a GGUF model](#structured-output-on-a-gguf-model) below:

```json
"response_format": {"type": "json_schema",
  "json_schema": {"name": "judge_v1", "strict": true,
    "schema": {"type": "object", "properties": {"label": {"enum": ["humor", "not_humor"]}},
               "required": ["label"], "additionalProperties": false}}}
```

- `{"type": "json_object"}` constrains to one JSON object. `strict: false` is accepted, and the
  schema is still enforced.
- The response carries **`X-miLLM-Constrained`**: `json_object` or `json_schema;name="judge_v1"`.
- `finish_reason: "stop"` means the model ended the document itself and miServer validated it.
  `"length"` means `max_tokens` ended it, so the text is incomplete, even if it happens to parse.
  A complete document that fails validation is a `500 constrained_output_invalid`, never a 200.
- Refused with `400` naming `response_format`, before loading: `/v1/completions`,
  `/v1/embeddings`, streaming, `stop` (a stop string could cut a document and report it complete),
  scoring fields, and, for a transformers model, a server with continuous batching enabled.
- `n > 1` and `extra_messages` are constrained too, one constraint per choice or row.

**Supported JSON Schema subset.** `type` (all seven), `properties`, `required`,
`additionalProperties` (boolean or schema), `items`, `minItems`, `maxItems`, `enum`, `const`,
`minimum`, `maximum`, `minLength`, `maxLength`, `pattern`, `anyOf`, and local `$ref` into `$defs`;
the annotations `title`, `description`, `default`, `examples`, `$comment`, `deprecated`, `readOnly`
and `writeOnly` are accepted and ignored. So is `optional`, which is not JSON Schema: some tool
helpers write `{"optional": true}` to mean "not required". It has no effect: `required` alone decides
what must be present.
Anything else is refused with `400 response_format_unsupported`, naming each keyword and its JSON
pointer — including `multipleOf`, `not`, `uniqueItems`, `allOf`, `oneOf`, `if`/`then`/`else`,
`format`, `patternProperties`, `dependentRequired`, `$schema` and remote `$ref`. Some of these are
compiled by the constraint library without being enforced, which is why the subset is miServer's own
list. A schema is limited to 64 KB, nesting depth 32 and 256 properties per object.

**Order of properties (transformers models).** The model may write an object's optional properties in any order and
leave any of them out; required properties come in the order the schema declares them. Every order is accepted up to
120 per object (four optional properties and one required). Past that, or in a schema with hundreds of properties,
only some orders are: put the optional properties the model should write first at the front of `properties`, or make
them required.

### Structured output on a GGUF model

Since 2026-11-20 a GGUF model honours `json_object` and `json_schema` on `/v1/chat/completions`, not
streamed. miServer builds a llama.cpp grammar from the schema with llama-cpp-python's own converter,
checks that llama.cpp accepts it, and generates under it; the header, `finish_reason` and validation
rules above apply unchanged (a complete document that fails validation is still a `500`).

That converter enforces less of the subset than xgrammar, and silently drops what it does not
enforce. So on a GGUF model these are refused with **`400 field_not_honoured`**, naming each keyword
and its JSON pointer, before loading:

- `minimum`, `maximum` (not enforced) and `pattern` (translated unreliably);
- a keyword the converter would ignore beside another: anything next to `$ref` or `anyOf`, anything
  but `type` next to `enum` or `const` (and a `type` their values do not match), `minLength` or
  `maxLength` without `type: "string"`, `minItems` or `maxItems` without `items`, a `type` list with
  other keywords, a `required` name missing from `properties`, `required` without `properties`;
- a node with no `type` (or other generating keyword) that is not annotations alone, a boolean schema
  such as `items: true`, and a `$ref` whose target is missing;
- a conversation ending in a non-empty **assistant** message: llama.cpp continues that turn, and a
  grammar cannot pick up a document half-way.

**A schema of annotations alone is any JSON value** (since 2026-11-21). `{}`, or a node holding only
the annotations listed above, constrains nothing in JSON Schema, so it is generated as any JSON value:
an object, an array, a string, a number, a boolean or null. Nothing is left unenforced, because the
schema enforces nothing. For example, `"values": {"description": "nested list of numbers, or a
scalar"}` takes `[[1, 2.5], [3]]` and `0.5` alike. Until then `{}` was generated as an object only, and
such a node was refused with `no type the llama.cpp converter can generate`. At the root of a tool's
`parameters` it means an object with no declared arguments, because a call's arguments are always an
object. A schema the converter cannot convert, or a grammar llama.cpp rejects, is refused with `400
field_not_honoured` after the load and before generation. `n > 1` and streaming stay refused on
GGUF models.

#### Thinking before the document

Since 2026-11-21 miServer renders a structured-output request's prompt itself, from the GGUF file's
own chat template and with the request's `chat_template_kwargs`, so a reasoning model can think
before it answers. Before, the grammar applied from the first generated token: on a template that
opens `<think>` in the generation prompt (Qwen3.6 does by default) the JSON was forced inside the
reasoning block, and `enable_thinking` never reached the template.

| What the template renders | What is generated | The reply |
|---|---|---|
| An open `<think>` block (Qwen3.6 with `enable_thinking` true, or unset) | The reasoning, freely, within the reasoning allowance; then the document under the grammar, which starts after `</think>` and the template's `\n\n` | `reasoning_content`: the reasoning. `content`: the JSON only |
| A closed, empty block (Qwen3.6 with `enable_thinking: false` renders `<think>\n\n</think>\n\n`) | The document under the grammar from the first generated token, after that block | `content`: the JSON; no `reasoning_content` |
| No thinking (a template without it, Qwen2.5 for example) | As above | As above |

**Unset is the template's default.** Qwen3.6 thinks when `enable_thinking` is not sent. For a
deterministic choice, send `"chat_template_kwargs": {"enable_thinking": true}` or `false`. A template
that ignores the variable and still opens `<think>` gets thinking: miServer follows the prompt the
template rendered.

**The reasoning allowance.** `max_tokens` (or `max_completion_tokens`) bounds the whole completion,
reasoning included, as OpenAI defines it for reasoning models. **`max_reasoning_tokens`** (a miServer
extension, an integer) is the most of it the reasoning block may take, its closing `</think>`
included; the document gets the rest. Not sent, it is **half of `max_tokens`**, rounded down (`max_tokens`
not sent is 512, so 256). It must be smaller than `max_tokens`, and it is honoured only where miServer
bounds the block itself: on a GGUF chat request with a `json_object` or `json_schema` `response_format`,
or with `tools` ([the same rule](#function-calling-on-a-gguf-model)). Anywhere else, or at or
above `max_tokens`, it is refused with `400 field_not_honoured`, `param: max_reasoning_tokens`, before
any load. When the allowance runs out, or the model ends its turn without closing the block, miServer
closes it (`\n</think>`) and the document is generated under the grammar: thinking never starves the
answer, and a long reasoning never turns the reply into `length` or an error. A document the remaining
budget cuts short is `finish_reason: "length"`, as above.

**Usage.** On this path `usage.completion_tokens_details.reasoning_tokens` (OpenAI's field) counts the
reasoning block, its closing tag included; `completion_tokens` includes it. It is `0` when the prompt
opened no block, and it is absent from every other response. Counts are the returned text tokenized
with the model's vocabulary, as on a GGUF stream.

```bash
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.6-27B-GGUF:Q4_K_M",
  "messages": [{"role": "user", "content": "Pick the next action for probe_7."}],
  "max_tokens": 2048, "max_reasoning_tokens": 1536,
  "chat_template_kwargs": {"enable_thinking": true},
  "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": {
    "type": "object", "properties": {"action": {"type": "string", "enum": ["inspect", "repair"]}},
    "required": ["action"], "additionalProperties": false}}}}'
# choices[0].message: {"role": "assistant", "reasoning_content": "…", "content": "{\"action\": \"repair\"}"}
# usage: {"prompt_tokens": …, "completion_tokens": …, "total_tokens": …,
#         "completion_tokens_details": {"reasoning_tokens": …}}
```

A GGUF file with no chat template is served as before: llama-cpp-python's handler, the grammar from
the first token, `chat_template_kwargs` logged as ignored. Streaming a structured-output request stays
refused on both engines.

## Function calling

On the **transformers engine**, `/v1/chat/completions` honours OpenAI's `tools`, `tool_choice` and
`parallel_tool_calls`, streaming or not. The tools are rendered by the **model's own chat
template** (`apply_chat_template(..., tools=...)`), and the reply is parsed back into OpenAI
`tool_calls` with `finish_reason: "tool_calls"`:

```json
"message": {"role": "assistant", "content": null,
  "tool_calls": [{"id": "call_…", "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
```

Streaming sends any text before the call as ordinary `content` deltas, then **one** delta carrying
the calls in the standard shape (`{"index": 0, "id", "type": "function", "function": {"name",
"arguments"}}`, `arguments` whole), then the final chunk with `finish_reason: "tool_calls"`.

**Recognised call formats** (read off each model's template):

| Family | The model writes |
|---|---|
| LFM2 / LFM2.5 | `<\|tool_call_start\|>[get_weather(city='Paris')]<\|tool_call_end\|>` |
| Hermes-style, Qwen2.5 | `<tool_call>{"name": …, "arguments": {…}}</tool_call>` |
| Llama 3.1 / 3.2 / 3.3 | `{"name": …, "parameters": {…}}` as the whole reply |

- **`tool_choice`**: `"auto"` (the default when `tools` is sent) shows the tools and parses the
  reply. `"none"` does not show them, so the model cannot call one. `"required"` and
  `{"type": "function", "function": {"name": …}}` also **open the call** in the assistant turn
  (the template's call syntax, with the function's name when one is forced), so the model
  continues a call rather than choosing to make one. A forced function must be in `tools`.
- **`parallel_tool_calls: false`** returns at most one call.
- **History**: an assistant message's `tool_calls` (with `arguments` as the JSON string OpenAI
  clients send, or an object) and `role: "tool"` messages with `tool_call_id` are rendered by the
  template. A model with no chat template refuses tool history with `400` rather than dropping it.
- **A reply that does not parse is content, never an error**: no call found, a malformed call, or
  a call naming a function the request did not offer is returned as plain text with its usual
  `finish_reason`.
- **Refused with `400 field_not_honoured` naming `tools`**: a model
  whose template takes no tools; a model whose call format is not one of the three above (Gemma 4,
  for example, writes its calls with special tokens) — these two after the model is resident but
  before any generation, and before a stream's `200`; `/v1/completions` and `/v1/embeddings`; and
  scoring requests. `tools` with a non-text `response_format` is refused with `400` naming `tools`.
- Requests with tools are served on the serial path (never the continuous batching manager).
  Probes, steering and the response headers (`X-miLLM-Model` and the rest) apply as to any chat. A probe's `last_user` window
  is placed in the render that was served (with its tools); a forced call's opening follows the
  render and is part of the prompt, not the response.
- A Qwen3.5 / Qwen3.6 or Qwen3-Coder template (`<tool_call>` then `<function=NAME>` and one
  `<parameter=NAME>` block per argument, a string argument written as raw text) is recognised too,
  since 2026-11-21: such templates were taken for Hermes JSON before, and their calls came back as
  content.

**Open WebUI**: set the model's *Function Calling* to **Native** (Admin Panel → Settings → Models →
the model → Advanced Params, or per chat) so it sends `tools` and reads `tool_calls`.

### Function calling on a GGUF model

Since 2026-11-21 a GGUF model (llama.cpp engine) honours `tools`, `tool_choice` and
`parallel_tool_calls` on `/v1/chat/completions`, streaming or not, with the same response shape as
above (`message.tool_calls`, `content` null when the model wrote no text beside the call,
`finish_reason: "tool_calls"`; a stream sends one `tool_calls` delta, then the final chunk).

**The prompt is the model's own.** miServer renders the GGUF file's `tokenizer.chat_template` itself
(the renderer llama-cpp-python's chat handler uses, copied so the request is rendered exactly as that
handler would render it), with the tools, the history (`tool_calls` on assistant messages,
`tool` messages) and the request's `chat_template_kwargs`, such as `{"enable_thinking": false}`.
llama-cpp-python's own tool handling is not used: in 0.3.36 it neither constrains nor parses a call
for `auto` or `required`.

**A call cannot come back malformed.** It is generated under a llama.cpp grammar that admits exactly
the template's call syntax for the offered functions, each argument constrained by its parameter
schema, and nothing after the last call:

- `auto` (the default): the reply is generated freely, and streamed as it comes. If the model opens
  the template's call marker (`<tool_call>`) in its answer, generation continues under the grammar
  from there; text before the marker is the message's `content`. A marker inside a reasoning block is
  not a call.
- `required`, or a named function: the call is opened for the model (after its reasoning, if the
  template opened a `<think>` block) and generated under the grammar; a named function is the only one
  the grammar admits.
- `parallel_tool_calls: false`: the grammar admits one call; otherwise one or more.
- The arguments are then validated against the full parameter schema. A call that fails is a
  **`500 constrained_output_invalid`** naming the tool, the keyword and its pointer (in a stream, the
  error event), never a 200. A call the budget cut short is `finish_reason: "length"` with no
  `tool_calls`, and it is **not** returned as text (since 2026-11-21): `content` ends before the call
  marker, and a marker the budget left half-written is removed. The reasoning is kept.

**Reasoning.** A template that opens `<think>` in the generation prompt (Qwen3.6 does unless
`enable_thinking` is false) gets its reasoning generated freely and returned in `reasoning_content`
(miServer rendered that prompt, so it knows the block was opened). Since 2026-11-21 the reasoning
allowance of [Thinking before the document](#thinking-before-the-document) applies here too:
`max_reasoning_tokens`, else half of `max_tokens`, its closing tag included. When the reasoning
reaches it, miServer closes the block (`\n</think>\n\n`), and then:

- `required` or a named function: the call is generated under the grammar at once;
- `auto`: the answer continues freely from after the block, holding back enough of the budget for the
  shortest allowed call plus 64 tokens (never more than half of what is left), so a call the model
  opens late still has room. If it opens the marker, the call follows under the grammar.

Before this, a model that never closed its block could spend the whole `max_tokens` thinking and come
back `length` with no call. `usage.completion_tokens_details.reasoning_tokens` is reported on this path,
streamed and not (`0` when the prompt opened no block). A model that ends its turn inside the reasoning
under `auto` answers with that reasoning alone, as before.

**Formats with a grammar:** Qwen3.5 / Qwen3.6 / Qwen3-Coder (`<function=…>`, a string argument as raw
text that cannot contain `</parameter`, any other value as JSON) and Hermes / Qwen2.5 / Qwen3 (JSON
in `<tool_call>`). Every argument follows its schema's property order; a string with `minLength` or
`maxLength` in the raw-text format may not contain `<` (stricter than the schema, always valid).

**Parameter schemas.** The shared JSON Schema subset applies, and so do the llama.cpp converter's
limits listed under [Structured output on a GGUF model](#structured-output-on-a-gguf-model), with one
difference: **`minimum` and `maximum` are accepted** in a tool's parameters. The model sees them in
the rendered tools, the grammar enforces the type, and the validation after generation enforces the
bound (a violation is the `500` above, so a client may retry). `pattern` stays refused. An argument
whose schema is annotations alone takes any JSON value (see above). miForge's `weightspace` tool list,
`write_tensor`'s `values` included, is served whole.

**Refused with `400 field_not_honoured`:**

- before loading, naming `tools`: a parameter keyword the grammar would not enforce (each with its
  pointer, such as `/tools/0/function/parameters/properties/x/pattern`); a conversation ending in a
  non-empty assistant message (llama.cpp continues that turn, and a call cannot be continued into);
- before loading, naming `stop`: a `stop` string with tools (it could end a call part-way);
- after the load and before any generation, naming `tools`: a GGUF file with no chat template, a
  template that takes no tools, a template whose call format has no grammar here (LFM2's Pythonic
  calls, Llama 3.1's bare JSON: serve those models with the transformers engine), a template that
  raises, a parameter schema the format cannot express (the Qwen3.5/3.6 format needs an object with
  `properties`), and a grammar llama.cpp rejects. Tool-call history with no chat template is refused
  naming `messages`.

`n > 1` stays refused on GGUF models. Tool-call history is rendered even without `tools`, so it is no
longer reported in `X-miLLM-Ignored-Fields` on a GGUF model.

## Using miServer as an editor endpoint

miForge's weight-space programming runs an editor model that reads and edits weights through tool calls.
Its gateway can point that editor at miServer's `/v1/chat/completions`; the editor's requests are ordinary
function-calling requests ([Function calling](#function-calling)) with three additions, sent on every turn:

| Sent | Why |
|---|---|
| `X-miLLM-Origin: judge` | The editor's traffic is not user traffic. Every armed probe records `not_scored: judge_traffic` for it, and miServer keeps no session, no turn and no text, even with transcripts on. |
| `X-miLLM-Load-Policy: refuse` | The editor never swaps the served model. A model that is not resident is refused `409 model_not_resident`; one being loaded is refused `503 model_loading` with `Retry-After`. Nothing is loaded in either case. |
| `"steering": {"features": []}` in the body | The editor's answers are unsteered. The empty set turns off every steering source for that one request, so `X-miLLM-Steering` reads `none`. `steering_intensity: 0` is **not** enough: when several circuits serve at once, the dial is ignored. |

**Formats.** The served model's chat template decides the call format: LFM2 (`<|tool_call_start|>`), Qwen3.5 /
Qwen3.6 (`<tool_call>` with `<function=…>`), Hermes / Qwen2.5 (`<tool_call>` JSON), and Llama 3.1 JSON are
recognised; a GGUF editor (llama.cpp) serves the two `<tool_call>` formats, under a grammar ([Function calling on
a GGUF model](#function-calling-on-a-gguf-model)). Each call comes back as an OpenAI `tool_calls` entry
(`id` `call_` plus 24 hex digits, `type: "function"`, `arguments` a JSON string), with `finish_reason:
"tool_calls"`; a stream sends the call as one `tool_calls` delta. History turns are accepted as the OpenAI SDK
sends them: an assistant message with `content: null` and its `tool_calls`, then a `tool` message with
`tool_call_id`.

**What is reported, not refused.** Client fields miServer does not use (`reasoning_effort`, `service_tier`,
`prompt_cache_key`) are named in `X-miLLM-Ignored-Fields` and the request is served. `chat_template_kwargs` is
honoured on both engines (on a GGUF model, because miServer renders a tool request's, and a structured-output
request's, template itself). A thinking editor can bound its reasoning with `max_reasoning_tokens` on a
tool turn and on a `structured` turn alike ([Thinking before the document](#thinking-before-the-document)); not
sent, it is half of `max_tokens`. A gateway with a client timeout should send `max_time_s` a little below it
([Time limits and abandoned requests](#time-limits-and-abandoned-requests)): the turn then ends in time with a
well-formed answer, and a turn the gateway gives up on stops generating and frees the model.

**What is refused** (each a `400` before any generation, and before any load):
- a prompt past the model's context window: `context_length_exceeded`;
- on a GGUF model, a tool parameter keyword the call grammar would not enforce (`pattern`, for example; `minimum`
  and `maximum` are accepted and validated), or `stop` with tools. The empty steering set is accepted there as no
  change (since 2026-11-20), and so is the `structured` action protocol's `response_format` ([Structured output
  on a GGUF model](#structured-output-on-a-gguf-model));
- a model whose template takes no tools, or whose call format is not recognised (on a GGUF model: not one of the
  two `<tool_call>` formats): `param: "tools"`, after the model is resident and before generation;
- a non-empty `logit_bias` (never forwarded by the gateway).

**What every answer reports.** `X-miLLM-Model` (and `millm_model` on a stream's terminal chunk) names the weights
that answered; `X-miLLM-Steering` (and `millm_steering`) reads `none`. miServer computes no statistic on the
editor's behalf.

## Seeds and `system_fingerprint`

`seed` (an integer from 0 to 2³²−1; anything else, including `true`, is refused) is applied inside
the request's slot and echoed in **`X-miLLM-Seed`** with the scope of the promise:

| Header | Meaning |
|---|---|
| `7;scope="request"` | The same seed, body and loaded model give byte-identical text and `finish_reason` |
| `7;scope="batch-shape"` | `extra_messages` rows: identical only for the same batch composition |
| `7;scope="best-effort"` | Continuous batching runs in this process and draws from the same random generator |

The header is absent when no seed was sent; miServer never picks one. The seed is accepted and
echoed on greedy (`temperature: 0`) and scoring requests, where it changes nothing. A seeded request
is never served by the batching manager. On a text completion with several prompts, each prompt is
seeded separately. On a GGUF model the seed is forwarded to llama.cpp, whose repeatability was measured
on 2026-10-06 (same seed, same text, in one process and in a fresh one).

Every chat and text completion response (not streamed chunks) carries
**`system_fingerprint`**: `millm:<model>@<revision>:<dtype>/<quantization>:<engine>`, for example
`millm:LFM2.5-1.2B-Instruct@0f604ada:bfloat16/FP16:transformers`. A part miServer does not know is
written `unrecorded`, never guessed.

## Errors & backpressure

`/v1` errors use OpenAI's format so SDK exception handling works unchanged. Notable cases:

| Situation | Status | `code` |
|-----------|--------|--------|
| No model loaded | 503 | `model_not_loaded` |
| Unknown model name in request | 404 | `model_not_found` |
| Prompt + `max_tokens` exceeds the model's context window, on any engine and any route (an embeddings input past it too — the message then names every over-limit input index and `param` is `input[i]`; see [Embeddings](#embeddings)). The message gives the limit and what was asked for. A streamed request is refused with this 400 before the stream starts; if the stream has already started, it ends with this error event and `[DONE]` | 400 | `context_length_exceeded` |
| Steering error on an in-flight stream (mismatched cluster, bad index) | SSE `error` event, then `[DONE]` | `invalid_feature_index` |
| Request queue full (backpressure) | 503 | `queue_full` |
| An output-changing field this endpoint or engine cannot honour | 400 | `field_not_honoured` |
| `X-miLLM-Strict: true` and an unused field | 400 | `unused_fields_refused` |
| `response_format` that cannot be honoured (schema keyword, engine, combination) | 400 | `response_format_unsupported` |
| Chat scoring on a model with no chat template | 400 | `no_chat_template` |
| A complete constrained output that fails validation | 500 | `constrained_output_invalid` |
| The client disconnected and generation was stopped ([time limits and abandoned requests](#time-limits-and-abandoned-requests)); nobody receives it | 499 | `generation_abandoned` |
| An embedding vector that is non-finite, or has a zero norm under `normalize` | 500 | `embedding_vector_invalid` |
| A scoring token id outside the vocabulary; an empty prompt | 400 | `invalid_scoring_request` |
| `scoring_precision: "float32"` can't be served (the reason is in the message and `X-miLLM-Scoring-Precision-Reason`; see [Float32 scoring](#float32-scoring)) | 409 | `scoring_precision_unavailable` |
| Unknown `profile` | 404 | `profile_not_found` |
| Invalid `steering_intensity` (outside 0–2 / unknown symbol) | 400 | `invalid_parameter` |
| The named model has to be loaded and its quantization cannot be (a Q2 transformers checkpoint) | 400 | `unsupported_quantization` |
| The named model has to be loaded and no card, or split across cards, holds it | 503 | `insufficient_memory` |
| The named model has to be loaded and the load failed | 500 | `model_load_failed` |
| The named model has to be loaded and the resident weights carry commits no checkpoint records (a trainer committed and detached without saving). Nothing is unloaded; the message names the resident, the number of unsaved commits and the two ways forward (see [Weights](/api/weights#unsaved-commits-and-the-auto-load)) | 409 | `weights_unsaved` |
| The request names a model only by its repository, without the quantization tag (`org/Model-GGUF` for `org/Model-GGUF:Q4_K_M`). Refused before any load; the message names the exact model | 404 | `model_not_found` |
| The named model is being unloaded, or another load is in progress: retry once it finishes. Type `server_error`; a streamed request is refused before its stream starts | 503 | `model_busy` |
| Generation runs a card out of memory (the prompt and its KV cache do not fit beside the model); type `invalid_request_error`, the message names the card. A stream ends with this error event and `[DONE]` | 503 | `insufficient_memory` |

A request that names a model other than the one loaded loads it first. When that load is refused before the loaded model is unloaded, the response carries the refusal's own status and message, with the figures for each card. A load that fails after the unload, for example because free memory changed in between, answers `500 model_load_failed` with the failure's message.

**Requests during an unload.** From the moment an unload begins, before any weight is moved, a request for that model is refused with `503 model_busy` and told to retry. Requests already running when the unload begins finish first: the unload waits for them for up to [`GRACEFUL_UNLOAD_TIMEOUT`](/reference/configuration) seconds before it moves anything. A request for a different model is refused the same way while the unload runs, rather than starting a second one. Unloading a split model takes several seconds (8.5 s for Qwen2.5-7B, 15 s for OLMo-2-13B on the node), and before this a request in that window ran on a half-moved model and answered `500`.

## Behavior under continuous batching

If the opt-in [CBM backend](/concepts/architecture#continuous-batching-opt-in) is enabled, requests matching the server's fixed sampling parameters are batched for throughput; requests with different `temperature`/`top_p`, a frequency or presence penalty, `n > 1`, a `seed`, a `profile` or `steering_intensity` parameter, or (optionally) active monitoring fall back to the serial path automatically. `response_format` is refused while it is enabled. `GET /api/health/inference` shows which backend is active.

:::tip Integration with Other Tools
- **Open WebUI:** set the OpenAI API base URL to `http://<host>:8000/v1` — [tutorial](/tutorials/open-webui)
- **miWorkbench:** use the "OpenAI Compatible" method pointed at miServer's `/v1`
- **LangChain / LlamaIndex:** use the OpenAI provider with a custom base URL
:::
