import type { ProbeResultV1 } from './probeResult';

/**
 * Probe monitor types (Feature 24).
 *
 * ⚠ THE RUNG'S WORDING COMES FROM THE SERVER. `rung_language` and `next_step` are fields, not
 * something this client composes from `rung`. miWorkbench owns the vocabulary and miServer mirrors it
 * verbatim; a number→phrase map here would be a third copy, free to drift — and the thing most
 * likely to drift is a detector's language rising above its evidence.
 */

/** `all | prompt | response` — the CONTRACT's vocabulary, not miWorkbench's internal role scopes. */
export type ProbeScope = 'all' | 'prompt' | 'response';
export type ProbeBasis = 'residual' | 'sae_features';
export type ProbeRule =
  | 'mean'
  | 'max'
  | 'last'
  | 'softmax'
  | 'attention'
  | 'rolling_mean_max';

export interface ProbeParityReport {
  passed: boolean;
  /** ⚠ THE PER-TOKEN TOLERANCE, WHICH DECIDES NOTHING. Pairs with `max_abs_diff` below, and both
   *  are informational — see `per_token_is_informational`. The badge rendered exactly this pair
   *  and printed "parity passed · max Δ 9.37e+0 of 0.05", a number 187x its stated limit beside
   *  the word passed. */
  tolerance: number;
  /** `null` when no vector could be compared at all. Informational: a single token can drift far
   *  while the aggregate a probe actually scores on does not. */
  max_abs_diff: number | null;
  /** ⚠ THE PAIR THAT DECIDES `passed`: the aggregate score difference against its own tolerance.
   *  Optional because a backend or a stored report from before these existed omits them. */
  score_tolerance?: number;
  max_gated_diff?: number | null;
  max_combined_diff?: number | null;
  per_token_is_informational?: boolean;
  at_risk_tokens?: number;
  scored_tokens?: number;
  vector_index: number | null;
  vectors: Array<{
    index: number;
    max_abs_diff: number | null;
    combined_diff: number | null;
    comparable: boolean;
    reason: string | null;
  }>;
  /** Informational only — never contributes to `passed`. See the parity engine. */
  tokenization_drift: Record<string, unknown>;
  error: string | null;
  /** 056 (FR-056.5 gate 8): the base epoch the report was measured at. Absent from an older stored report. */
  base_epoch?: number;
  /** 056 amendment 2026-12-28: a steerable barrier's steer-parity cases, run through the served steer rule in the
   *  same check. Absent when the definition names no steer-parity file (and from an older server). */
  steer_parity?: ProbeSteerParity | null;
}

/**
 * 056 amendment 2026-12-28: miWorkbench's steer-parity sidecar (`case.{i}.h_prev|h_t|h_new`) run through this
 * server's steer rule at the definition's α, κ, δ and merge rule. Arming to steer needs `passed` for the sidecar the
 * definition names.
 */
export interface ProbeSteerParity {
  passed: boolean;
  /** Why no cases were compared: `awaiting_sidecar`, `sidecar_unverified` or `steer_failed`; null when they were. */
  reason: string | null;
  error: string | null;
  rule: string;
  sha256: string;
  cases: number;
  steered: number;
  /** The case indexes outside tolerance. */
  mismatched: number[];
  /** The largest |served − miWorkbench| over every number of every case; null when none was compared. */
  max_abs_err: number | null;
  worst_case: number | null;
  rtol: number;
  atol: number;
  alpha: number;
  kappa: number;
  delta: number;
  merge_rule: string;
  qp_iters: number | null;
  device: string | null;
  device_note: string | null;
}

/** `provenance.derived_from` of a probe definition (043 FR-043.15), as miServer projects it. */
export interface DerivedFrom {
  parent_probe_id: string;
  parent_detector_digest: string | null;
  patch_sha256: string;
  provider: string;
  provider_version: string;
  verdict: {
    value: 'improved' | 'not_significant' | 'regressed' | 'no_change' | 'unmeasured' | string;
    run_sha256: string;
  };
}

/** 055 (ENH-019): the probe head architectures. `barrier_mlp` is named but not served yet. */
export type ProbeArchitectureType = 'linear' | 'mlp' | 'barrier_mlp';
export type ProbeHeadState = 'ready' | 'awaiting_weights';
/** 056 amendment 2026-12-28: a steerable barrier's steer-parity sidecar; null when the definition names none. */
export type ProbeSteerParityState = 'ready' | 'awaiting_sidecar';

/** 055 debt (2026-12-28): the refusal that left a Hub-imported probe without its weights file. */
export interface ProbeHeadRefusal {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

/** What a head can do, derived by the server from its architecture type (never sent by a producer). */
export interface ProbeCapabilities {
  streamable?: boolean;
  differentiable?: boolean;
  steerable?: boolean;
  [key: string]: boolean | undefined;
}

/** 055: `POST /probes/import`'s answer. `ceiling`/`free_bytes` only for a v2 import; `next` only while awaiting. */
export interface ProbeImportResult extends Probe {
  ceiling?: { bytes: number; source: 'override' | 'checkpoint' | 'served_model' } | null;
  free_bytes?: number | null;
  next?: { route: string; tool: string; bytes: number } | null;
}

export interface ProbeArchitectureInfo {
  type: string;
  capabilities: ProbeCapabilities;
  armable: boolean;
}

export interface Probe {
  id: string;
  name: string;
  hf_id: string;
  layer: number;
  rule: ProbeRule;
  /**
   * The rule's parameters, e.g. `{ window: 32 }`. Two `rolling_mean_max` probes at one layer
   * differ ONLY here. Optional on the wire: a backend before 2026-10-04 omits it.
   */
  rule_params?: Record<string, unknown>;
  /** Each window's OWN bar (`decision.windows`). `{}` = one bar for every window. */
  window_thresholds?: Record<string, number>;
  /** Length bands refining the bar over the probe's own scope; 0 = none. */
  length_band_count?: number;
  scope: ProbeScope;
  basis: ProbeBasis;
  streamable: boolean;
  /** ⚠ `null` means NO threshold was placed — the probe ranks but does not decide. Not zero. */
  threshold: number | null;
  target_fpr: number | null;
  /**
   * WHICH CUT OF THE BAR THE STORED ROW IS AT. 1 is the one the producer's training run placed.
   *
   * ⚠ Optional on the wire: a backend from before 2026-10-02 omits it. An event carrying a
   * DIFFERENT revision was judged against a bar that has since moved — which is the only way a
   * reader can tell two verdicts apart once the two cuts land on similar numbers.
   */
  threshold_revision?: number;
  rung: number;
  /** Server-rendered. Never derived from `rung` here. */
  rung_language: string;
  next_step: string;
  /**
   * miWorkbench's own sentence for what positive means (`"positive = high-stakes"`), carried
   * through from the definition. Optional on the wire: a backend predating 2026-10-01 omits it.
   */
  concept?: string | null;
  /**
   * `{raw_label: "positive" | "negative" | "excluded"}` from the training view, verbatim.
   * Sent RAW so the client names both sides; the server does not format it.
   */
  label_mapping?: Record<string, string> | null;
  /**
   * The behaviour this probe monitors, as its definition states it (Feature 36). `null` = the
   * definition names none. `name` is the human sentence the tile leads with (2026-10-29).
   */
  behaviour?: { key: string; name: string | null; version: number | string | null } | null;
  /** The producer's (miWorkbench's) id for this probe, `definition.provenance.probe_id`. */
  source_probe_id?: string | null;
  /** 043 FR-043.18: set when weight-space programming derived this probe from another. Optional on
   *  the wire (a server from before 043 does not send it); `null` for a plain probe. */
  derived_from?: DerivedFrom | null;
  /**
   * How many layers the model it reads has, as the definition recorded it. Sent by
   * `GET /api/probes` since contract v1.24 (2026-10-29); an older server omits it and the tile
   * says "layer N" alone.
   */
  n_layers?: number | null;
  /**
   * This probe's own stored results (contract v1.24, 2026-10-29): all of them, those that fired,
   * and when the newest was recorded. Sent by the list and detail routes only; absent from an
   * older server, and from the single-probe answers of import / arm / disarm.
   */
  results_total?: number;
  results_fired?: number;
  last_result_at?: string | null;
  /** The precision the probe was fitted at, as its definition STATES it. Absent/null = the
   *  definition predates the field (miWorkbench 2026-10-03) — not assumed to be float16. */
  load_dtype?: string | null;
  /**
   * 055 (ENH-019): the head's architecture. All seven are optional on the wire: a server from
   * before 055 omits them, and a missing `architecture_type` reads as `linear` (a v1 definition).
   */
  definition_kind?: string | null;
  architecture_type?: ProbeArchitectureType | string | null;
  capabilities?: ProbeCapabilities | null;
  /** Fitted parameters of the head (weights and biases; standardisation statistics excluded). */
  parameter_count?: number | null;
  head_sha256?: string | null;
  /** The exact byte size the head's `.safetensors` file must have. */
  head_bytes?: number | null;
  /** `awaiting_weights`: the definition is stored, its weights file is not; it cannot be armed. */
  head_state?: ProbeHeadState | null;
  /** Why a Hub import left the probe `awaiting_weights` (the weights fetch's refusal); null otherwise,
   *  and cleared once the file is stored. Absent from a server before 2026-12-28. */
  head_refusal?: ProbeHeadRefusal | null;
  /**
   * 056 amendment 2026-12-28: a steerable barrier's steer-parity sidecar (`steering.parity_file`). Null when the
   * definition names none; absent from an older server. `awaiting_sidecar`: the file has not arrived, so the
   * barrier can be armed as a monitor but not to steer.
   */
  steer_parity_sha256?: string | null;
  steer_parity_bytes?: number | null;
  steer_parity_state?: ProbeSteerParityState | null;
  /** Why a Hub import left the sidecar awaited (its fetch's refusal); cleared once the file is stored. */
  steer_parity_refusal?: ProbeHeadRefusal | null;
  armed: boolean;
  /** Why an armed probe is not scoring. Displayed whenever present. */
  paused_reason: string | null;
  parity: ProbeParityReport | null;
  created_at: string;
  /** Only on the detail route. */
  definition?: Record<string, unknown>;
}

export interface ProbeEvent {
  /** ENH-018 049: `049.3`; an earlier version or null for a verdict computed before the fix (then `computed_before` labels it). */
  serving_math_version?: string | null;
  computed_before?: string | null;
  /** 039 S2: `rule` for a rule signal's result (a count, never a score); absent/`probe` else. */
  kind?: 'probe' | 'rule';
  /** Rule results only (039 S2). */
  rule_set_id?: string;
  signal?: string;
  form?: string;
  fires?: boolean | null;
  count?: number | null;
  id: number;
  probe_id: string;
  /** The `/v1` completion id — the only link between a response and its verdict. */
  request_id: string | null;
  scored: boolean;
  /** Present whenever `scored` is false. A probe never goes silently quiet. */
  not_scored_reason: string | null;
  score: number | null;
  threshold: number | null;
  /** ⚠ `null` is not `false`: either unscored, or no threshold was placed. */
  verdict: boolean | null;
  /** The rung AS OF THIS OBSERVATION, not the probe's rung today. */
  rung: number | null;
  top_positions: number[] | null;
  n_scored_tokens: number | null;
  summary: string | null;
  /**
   * Which slice of the request this verdict read. One probe reports several — the prompt says
   * something about the USER, the response about the MODEL — and without this the rows are
   * indistinguishable, since they share a probe and a request.
   *
   * ⚠ OPTIONAL ON THE WIRE. A backend from before 2026-09-30 does not send it, and during a
   * rolling deploy this bundle meets one. A strict check on an absent field has already taken
   * this page down once this week.
   */
  window?: string;
  /**
   * Either the window has no threshold of its own and is not the probe's scope, or the probe's
   * weights were never fitted on what it reads (`response`, unless the probe's scope is
   * `response`). A window's own bar retires only the first reason.
   */
  provisional?: boolean;
  /**
   * WHICH CUT OF THE BAR JUDGED THIS VERDICT. 1 is the bar the producer's training run placed.
   *
   * ⚠ A THRESHOLD CAN NOW MOVE UNDER AN ARMED PROBE, so two events are distinguishable by
   * `threshold` alone only while the two cuts landed on different numbers — and a reader who
   * watches `provisional` disappear between two events cannot otherwise tell whether a window
   * gained its own bar or never needed one. Optional on the wire, like `window`: a bundle meets
   * an older backend during a rolling deploy.
   */
  threshold_revision?: number;
  created_at: string;
  /**
   * ⚠ ONLY EVER PRESENT ON THE DETAIL ROUTE. The list route and the socket omit it: it is the
   * decoded window around a firing position, i.e. user content.
   */
  context_text?: string | null;
  context_token_ids?: number[] | null;
  /** The model whose residual was read: the adapter's name while one is applied (D-36).
   *  `null` = not recorded (events written before migration 022). */
  served_model?: string | null;
  /*
   * 038 (`mi.probe.result/v1`): the recorded contract object rides on every event. Optional on
   * the wire like the fields above — a bundle meets an older backend during a rolling deploy.
   */
  result_id?: string;
  outcome?: ProbeResultV1['outcome'];
  reason?: string | null;
  persistence?: ProbeResultV1['persistence'];
  detector_digest?: string;
  detector_digest_source?: ProbeResultV1['detector_digest_source'];
  decision_revision?: number | null;
  /** True for a row recorded before 038 and backfilled by migration 032. */
  migrated?: boolean;
  source_event_id?: number | null;
}

export interface ProbeStatusEntry {
  /**
   * Which windows this probe is actually reporting, from the LIVE registry — not what the
   * picker currently shows, which is an intention that resets on re-render.
   *
   * ⚠ Optional on the wire: a backend from before 2026-10-01 omits it. `null`/absent means no
   * live ArmedProbe, i.e. it is scoring nothing.
   */
  windows?: string[] | null;
  /**
   * THE BAR ACTUALLY IN FORCE, from the LIVE registry — and the row's, beside it.
   *
   * ⚠ THE ONLY SURFACE THAT CAN SEE A FAILED REGISTRY REFRESH. `GET /api/probes` serialises the
   * ROW, so if a threshold re-cut wrote the database and did not replace the in-memory
   * `ArmedProbe`, the tile would show the new number while every verdict kept using the old
   * one — invisible-but-visible. `threshold_disagreement` is the server's sentence for that, and
   * it is deliberately NOT folded into `paused_reason`: a probe judging against a previous bar
   * is still scoring, and conflating the two would dilute the field whose whole job is "a probe
   * never goes silently quiet".
   *
   * `threshold` is `null` when nothing is armed here. Not scoring is not a bar of zero.
   */
  threshold?: number | null;
  threshold_revision?: number | null;
  row_threshold?: number | null;
  row_threshold_revision?: number;
  /** Which bar the operator armed against, so consent can be read against the bar in force. */
  armed_threshold_revision?: number | null;
  threshold_disagreement?: string | null;
  /** Feature 37: what this probe costs per pass on its layer's card (by UUID). Optional on the wire. */
  cost?: ProbeCostInfo | null;
  id: string;
  name: string;
  layer: number;
  rule: ProbeRule;
  rung: number;
  rung_language: string;
  next_step: string;
  streamable: boolean;
  basis: ProbeBasis;
  /** 055 FR-055.9: the row's definition kind (v1 or v2). Optional on the wire for older servers. */
  definition_kind?: string;
  /** 055 FR-055.9: the row's head type (`linear`, `mlp`, `attention`, `barrier_mlp`). */
  architecture_type?: string;
  paused_reason: string | null;
}

/** Feature 37: one probe's measured cost, from the live registry. */
export interface ProbeCostInfo {
  decode_ms: number;
  prefill_ms_per_1k: number;
  layer_fixed_ms: number;
  layer_fixed_prefill_ms_per_1k: number;
  layer: number;
  /** `cuda:GPU-…` (by UUID, never an index), or `cpu`. */
  device: string;
  k: number;
  measured_at: string;
}

export interface ProbeBudget {
  decode_ms_per_pass: number;
  prefill_ms_per_1k: number;
  headroom: number;
}

export interface ProbeProjection {
  decode: number;
  prefill: number;
  over_budget: boolean;
}

/** 043 FR-043.5: whether the resident weights are the base the probes were fitted on. */
export interface ServedWeights {
  name: string | null;
  /** `model` for a plain row load; `checkpoint` / `instantiated` otherwise; `none` with nothing loaded. */
  origin: string;
  /** `null` when the server could not read the counter — which it treats as "differs". */
  commits_since_load: number | null;
  differs_from_base: boolean;
}

export interface ProbeStatus {
  /** 043: optional on the wire — a server from before 043 does not send it. */
  served_weights?: ServedWeights;
  /** Feature 37: the cost budget and the armed set's projection. Optional on the wire. */
  budget?: ProbeBudget;
  projected?: ProbeProjection;
  /** Feature 36: whether session text is being recorded (`off` | `on`). Optional on the wire. */
  transcripts?: string;
  last_retention_pass_at?: string | null;
  session_write_failures?: number;
  armed: ProbeStatusEntry[];
  armed_count: number;
  max_armed: number;
  imported_count: number;
  paused_reasons: string[];
  /** `null` when no request has been scored yet — distinguishable from "field missing". */
  last_request_overhead_ms: number | null;
  /** Absolute per-request backstop (pathology only). The RATE below is what decides the warning. */
  overhead_warn_threshold_ms: number;
  /** Forward passes that did probe work: one prefill plus one per generated token.
   *  ⚠ OPTIONAL ON THE WIRE. A backend from before 2026-09-30 does not send these three, and
   *  during a rolling deploy this bundle can meet one. `!== null` is TRUE for `undefined`, so a
   *  strict check here crashed the whole status tile on `.toFixed`. */
  last_request_n_passes?: number;
  /** null when nothing has been scored — distinct from a rate of 0. */
  last_overhead_ms_per_pass?: number | null;
  overhead_warn_threshold_ms_per_pass?: number;
  events_recorded: number;
  /** Feature 39: whole REQUESTS dropped by the socket throttle, and the results they carried
   *  (a number before 039). */
  socket_events_dropped: number | { requests: number; results: number };
  /** While true, continuous batching is off whenever anything is armed. */
  force_serial: boolean;
  /** Feature 39: armed behaviours with their partial state; behaviours armed before a stop. */
  behaviours?: BehaviourSummary[];
  armed_before_unload?: Array<{ key: string; probe_ids: string[]; reasons: string[] }>;
  catalogue?: { imported: number; behaviours: number };
  /** 055: the architectures this server can run, from its live registry. Optional on the wire. */
  architectures?: ProbeArchitectureInfo[];
  /** 055: the largest head the served model admits, and where the figure came from.
   *  `null` when no model is served or the ceiling cannot be derived. */
  head_ceiling?: { bytes: number; source: 'override' | 'checkpoint' | 'served_model' } | null;
  limits?: {
    /** D83: always null — there is no limit in behaviours. */
    max_behaviours: number | null;
    max_behaviours_source: string;
    /** D83: probes may slow each token by at most this share of the model's own time. */
    slowdown_budget_pct?: number;
    max_armed: number;
    stale: boolean;
  };
}

/** Feature 39: one behaviour's set state ("partial: n of m armed"). */
export interface BehaviourSetState {
  version: number | null;
  armed_members: number;
  total_members: number;
  complete: boolean;
  missing_probe_ids: string[];
  text: string | null;
}

/** Feature 39: one behaviour key as `GET /api/probes/behaviours` lists it. */
export interface BehaviourSummary {
  key: string;
  imported: number;
  armed: number;
  armed_probe_ids: string[];
  versions: Array<{
    version: number | null;
    probe_ids: string[];
    imported: number;
    armed: number;
    missing_probe_ids: string[];
  }>;
  set: BehaviourSetState | null;
  armed_before_unload: { probe_ids: string[]; reasons: string[] } | null;
  attached_rule_sets: Array<{ rule_set_id: string; rule_set_digest: string }>;
}

/** One probe's outcome in a set arm or dry run. */
export interface BehaviourProbeOutcome {
  probe_id: string;
  gate: string;
  outcome: 'passed' | 'refused';
  code?: string;
  cost?: {
    decode: number | null;
    prefill: number | null;
    first_on_layer: boolean;
    layer: number;
    device: string | null;
  };
}

/** `POST /api/probes/behaviours/{key}/arm` (with or without `dry_run`). */
export interface BehaviourArmResult {
  behaviour: { key: string; version: number | null };
  dry_run: boolean;
  armed: Probe[];
  already_armed: string[];
  probes: BehaviourProbeOutcome[];
  projected: { decode: number; prefill: number };
  budget: ProbeBudget;
  would_refuse?: { code: string; details: Record<string, unknown> };
  set: BehaviourSetState | null;
}

/** A paginated list: the page and the cursor of the next one (`null` at the end). */
export interface Page<T> {
  data: T[];
  next: string | null;
}

/** `probe:results` — every result of one request, together (Feature 39). */
export interface ProbeResultsMessage {
  request_id: string | null;
  results: ProbeEvent[];
}

/** The rung at or above which arming needs no explicit acknowledgement. */
export const ARM_WITHOUT_ACK_MIN_RUNG = 2;

/** A Hub repo tagged `mistudio-probe-definition` or `miworkbench-probe-definition`. */
export interface ProbeHubRepo {
  repo_id: string;
  author?: string | null;
  downloads?: number | null;
  likes?: number | null;
  last_modified?: string | null;
  tags?: string[];
}

/** One `.probe.json` inside a Hub repo. */
export interface ProbeHubDefinition {
  filename: string;
  name?: string | null;
  hf_id?: string | null;
  layer?: number | null;
  rung?: number | null;
  size_bytes?: number | null;
}
