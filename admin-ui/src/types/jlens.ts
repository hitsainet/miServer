/**
 * J-Lens types (ENH-016 046, FR-046.28). Written by hand from the answer models in
 * `miserver/api/schemas/jlens_answers.py`; the field names are the server's, unchanged.
 *
 * 047 (watchlists) and 048 (intervention profiles) add their own types beside these.
 */

/** A use a lens can be put to; the gate and the override are per use class. */
export type JLensUseClass = 'watch' | 'intervene';

export const JLENS_USE_CLASSES: JLensUseClass[] = ['watch', 'intervene'];

/** miWorkbench's gate for a lens's bytes. `go` and `go_at_larger_scale` open use; the others block it. */
export type JLensGate = 'go' | 'go_at_larger_scale' | 'no_go' | 'ungated';

export const JLENS_OPEN_GATES: ReadonlySet<string> = new Set(['go', 'go_at_larger_scale']);

export type JLensReadoutType = 'jacobian' | 'logit';

export interface JLensOverride {
  id: string;
  lens_sha256: string;
  use_class: JLensUseClass;
  approval_id: string;
  approved_at: string;
  reason: string;
  requested_by: string;
  ended_at: string | null;
  ended_reason: 'revoked' | 'lens_changed' | null;
  ended_approval_id: string | null;
}

export interface JLensOverrideRevoked {
  override: JLensOverride;
  uses_stopped: string[];
  failures: { callback: string; error: string }[];
}

export interface JLensPlacedCard {
  layers: number[];
  mb: number;
}

/** One validation class's result (STRUCTURAL, NAMING, ENVELOPE, ACCEPTANCE, SEMANTIC (informational), ROUND_TRIP). */
export interface JLensValidationClass {
  status: 'pass' | 'fail' | 'not_run' | 'no_verdict' | string;
  /** Why, as the check recorded it (e.g. `{reason: "d_model_differs", file: 4096, model: 2048}`). */
  detail?: Record<string, unknown> | null;
  /** When the check ran. */
  at?: string | null;
  model?: string | null;
  case?: string | null;
}

export interface JLensDetail {
  id: string;
  slug: string | null;
  lens_sha256: string | null;
  workbench_lens_sha256: string | null;
  source: 'hub' | 'local' | 'handoff';
  model_id: string | null;
  d_model: number | null;
  fitted_layers: number[] | null;
  file_dtype: string | null;
  size_bytes: number | null;
  identity: Record<string, unknown> | null;
  lens_gate: JLensGate | string;
  workbench_override: Record<string, unknown> | null;
  validation: Record<string, JLensValidationClass> | null;
  import_status: 'importing' | 'imported' | 'failed';
  import_error: Record<string, unknown> | null;
  mounted: boolean;
  mount_fact: Record<string, unknown> | null;
  mounted_at: string | null;
  placed: Record<string, JLensPlacedCard>;
  stale: boolean;
  stale_reason: string | null;
  file_changed: boolean;
}

export interface JLensList {
  lenses: JLensDetail[];
}

export interface JLensUnmounted {
  lens_id: string;
  uses_stopped: string[];
}

export interface JLensDeleted {
  lens_id: string;
  lens_sha256: string | null;
}

export interface JLensHubSource {
  repo_id: string;
  revision?: string | null;
  path_in_repo: string;
}

/** Exactly one source. */
export type JLensImportRequest =
  | { hub: JLensHubSource }
  | { local_path: string }
  | { handoff: Record<string, unknown> };

export interface JLensReadoutRequest {
  lens_id: string;
  text?: string;
  token_ids?: number[];
  layers?: number[];
  top_n?: number;
  types?: JLensReadoutType[];
  add_special_tokens?: boolean;
}

export interface JLensReadoutResult {
  type: JLensReadoutType;
  /** Per layer, in `meta.layers_by_type[type]` order, the top tokens. */
  top_tokens: string[][];
  top_probs: number[][];
}

export interface JLensReadoutPosition {
  position: number;
  token: string;
  id: number;
  is_generated: boolean;
  results: JLensReadoutResult[];
}

export interface JLensReadout {
  request_id: string;
  meta: {
    model: string;
    types: JLensReadoutType[];
    layers_by_type: Record<string, number[]>;
    top_n: number;
    prompt_len: number;
  };
  positions: JLensReadoutPosition[];
  add_special_tokens: boolean | null;
  lens_id: string;
  lens_sha256: string | null;
  lens_gate: JLensGate | string;
  ungated_override: Record<string, string | null>;
  identity_check: string | null;
  stale: boolean;
  stale_reason: string | null;
}

export interface JLensStatusLens {
  lens_id: string;
  slug: string | null;
  lens_sha256: string | null;
  model: string | null;
  lens_gate: JLensGate | string;
  overrides: Record<string, JLensOverride | null>;
  workbench_override: Record<string, unknown> | null;
  identity_check: string | null;
  validation: Record<string, JLensValidationClass> | null;
  mounted: boolean;
  placed: Record<string, JLensPlacedCard>;
  stale: boolean;
  stale_reason: string | null;
  file_changed: boolean;
  uses: string[];
}

export interface JLensStatus {
  served_identity: Record<string, unknown> | null;
  weights_may_change: boolean;
  lenses: JLensStatusLens[];
  watchlists: { watchlist_id: string; name: string; armed: boolean; lens_id: string | null }[];
  profiles: { profile_id: string; name: string; active: boolean; primitive: string; lens_id: string }[];
}

/** The `jlens:changed` socket event: ids and two booleans, never text. */
export interface JLensChangedEvent {
  lens_id: string;
  mounted: boolean;
  stale: boolean;
}

// --- 047: watchlists (FR-047.28, FTDD §6.9) ---------------------------------------------------------------------

/** The windows an armed watchlist can report (`POST /api/jlens/watchlists/{id}/arm`, `windows`). */
export type WatchWindow = 'all' | 'prompt' | 'response' | 'last_user';

export const WATCH_WINDOWS: WatchWindow[] = ['all', 'prompt', 'response', 'last_user'];

/** The windows an arm reports when none are named. */
export const DEFAULT_WATCH_WINDOWS: WatchWindow[] = ['all', 'prompt', 'response'];

/** `WatchlistSummary`: a stored watchlist. Never a concept's token text (that is only in the detail's `entry`). */
export interface WatchlistSummary {
  watchlist_id: string;
  name: string;
  entry_sha256: string;
  definition_id: string;
  window_aggregation: 'mean' | 'max';
  lens_slug: string;
  lens_sha256: string;
  lens_local_sha256: string;
  lens_id: string | null;
  layers: number[];
  n_concepts: number;
  n_controls: number;
  calibration_scope: string;
  judge_warnings: string[];
  armed: boolean;
  created_at: string;
}

/** `GET /api/jlens/watchlists` items: arm and stale state, and the recorded results' counts. */
export interface WatchlistListItem extends WatchlistSummary {
  stale: boolean;
  stale_reason: string | null;
  disarmed_reason: string | null;
  results_total: number;
  results_fired: number;
  last_result_at: string | null;
}

/** One concept of the stored entry's scoring block (the one place its token text lives). */
export interface WatchlistEntryConcept {
  concept_index: number;
  token?: string;
  token_ids?: number[];
  threshold?: number;
}

/** `GET /api/jlens/watchlists/{id}`: everything stored for one watchlist. */
export interface WatchlistDetail extends WatchlistListItem {
  entry: { document?: Record<string, unknown>; scoring?: { concepts?: WatchlistEntryConcept[] } & Record<string, unknown> };
  armed_at: string | null;
  armed_by: string | null;
  armed_windows: string[] | null;
  arm_reason: string | null;
  lens_gate: JLensGate | null;
  lens_gate_note: string | null;
  ungated_override: boolean;
  override_approval_id: string | null;
  identity_check: string | null;
  last_cost: Record<string, unknown> | null;
  parity: Record<string, unknown> | null;
}

export interface WatchlistArmRequest {
  windows?: WatchWindow[];
  acknowledge_ungated?: boolean;
  reason?: string;
}

export interface WatchlistArmed {
  watchlist_id: string;
  windows: string[];
  layers: number[];
  layers_placed_now: number[];
  cost_lines: Record<string, unknown>[];
  projection: Record<string, unknown>;
  lens_id: string;
  lens_gate: JLensGate;
  lens_gate_note: string | null;
  ungated_override: boolean;
  override_approval_id: string | null;
  identity_check: string | null;
  parity: Record<string, unknown>;
}

export interface WatchlistDeleted {
  watchlist_id: string;
  events_removed: number;
}

/** One concept of a `jlens` result: by index, never by text. */
export interface WatchConceptScore {
  concept_index: number;
  score: number | null;
  threshold: number;
  fires: boolean | null;
}

/** A recorded (or live, from `probe:results`) `jlens` watch result. No text. */
export interface WatchEvent {
  id?: number;
  source_event_id?: number;
  result_id: string;
  kind: 'jlens';
  role: 'watch' | 'intervention';
  watchlist_id: string | null;
  lens_id: string;
  lens_gate: JLensGate;
  ungated_override: boolean;
  stale: boolean;
  provisional: boolean;
  provisional_reasons: string[];
  window: string;
  outcome: string;
  reason: string | null;
  concepts: WatchConceptScore[];
  n_concepts: number;
  n_fired: number;
  fires: boolean | null;
  judge_warnings: string[];
  completed_at: string;
  created_at?: string;
  /** ENH-018 049: `049.1`, or null for a result recorded before the fix (then `computed_before` labels it). */
  serving_math_version?: string | null;
  computed_before?: string | null;
}

export interface WatchEventsCleared {
  removed: number;
  watchlist_id: string | null;
}

// --- Intervention profiles (ENH-016 048, FR-048.20, FR-048.23) -------------------------------------------------
// Profile shapes mirror `miserver/api/schemas/jlens_profiles.py` (reconciled at the lane merge, 2026-12-10).

/** The four served primitives (FR-048.2). */
export type JLensPrimitive = 'additive' | 'projective_ablation' | 'clamp' | 'coordinate_swap';

export type JLensPositions = 'all' | 'prompt' | 'generated';

export interface JLensProfileToken {
  text: string;
  token_ids: number[];
  role: string;
  direction_basis?: string;
  layers?: number[];
}

export interface JLensProfileBudget {
  requested: number;
  /** The fitted layers of the lens's workspace band (`source: workspace_band`), else `max(1, n_layers // 4)` of the
   * served model (`source: quarter`); null when no model is resident to count. */
  budget: number | null;
  acknowledged: boolean;
  /** Where the budget came from (answers revision 10); absent from an older miServer. */
  source?: 'workspace_band' | 'quarter' | null;
}

/** Where a profile acts: `block_output` (the default) or `write` (the block's attention and MLP write matrices). */
export type JLensProfileScope = 'block_output' | 'write';

/** `GET /api/jlens/profiles` rows (`JLensProfileSummary`). */
export interface JLensProfileSummary {
  id: string;
  name: string;
  lens_id: string;
  lens_sha256: string;
  primitive: JLensPrimitive | string;
  direction_basis: string;
  clamp_basis: string | null;
  positions: JLensPositions | string;
  /** Where the profile acts (2026-12-19): the block's output (default) or its two write matrices; absent before. */
  scope?: JLensProfileScope | string;
  layers: number[];
  layers_stated: boolean;
  lens_gate: JLensGate | string | null;
  direction_check: 'pass' | 'not_checked' | string;
  active: boolean;
  deactivated_reason: string | null;
  requests_served: number;
  last_served_at: string | null;
  created_at: string;
  /** G-G (2026-12-19): what the profile did since it was activated, counted in miServer's memory; null when inactive. */
  counters?: JLensProfileCounters | null;
}

/** An active profile's intervention counters since activation (`JLensProfileCounters`). */
export interface JLensProfileCounters {
  /** Requests whose output this profile's hooks changed. */
  requests_steered: number;
  /** Token positions changed, summed over those requests. */
  positions_changed: number;
}

/** `GET /api/jlens/profiles/{id}` and the import answer (`JLensProfileDetail`). */
export interface JLensProfileDetail extends JLensProfileSummary {
  strength: number | null;
  tokens: JLensProfileToken[];
  document_sha256: string;
  /** miWorkbench's experiment record, shown read-only. */
  evidence: Record<string, unknown> | null;
  acknowledgement: { reason: string; at: string; by: string } | null;
  direction_checked_at: string | null;
  activated_at: string | null;
  activated_by: 'operator' | 'agent' | null;
  approval_id: string | null;
  ungated_override: boolean;
  override_approval_id: string | null;
  identity_check: string | null;
  budget: JLensProfileBudget | null;
  budget_acknowledged: boolean;
  claims: number[];
  deactivated_at: string | null;
}

/** `POST /api/jlens/profiles/{id}/activate` body (IC-048-5). */
export interface JLensProfileActivateRequest {
  acknowledge_layer_budget: boolean;
  reason?: string;
}

/** `JLensProfileActivation` (FTDD §5). */
export interface JLensProfileActivation {
  profile_id: string;
  active: boolean;
  layers: number[];
  primitive: string;
  lens_gate: string | null;
  ungated_override: boolean;
  override_approval_id: string | null;
  identity_check: string | null;
  budget: JLensProfileBudget;
  claims: number[];
  direction_check: string;
  applied_epoch: number | null;
}

/** `JLensProfileDeactivation`. */
export interface JLensProfileDeactivation {
  profile_id: string;
  active: boolean;
  deactivated_reason: string | null;
  released_layers: number[];
  /** Handles left for the next admission to remove (the slot was busy). */
  handles_pending_removal: boolean;
  applied_epoch: number | null;
}

/** `DELETE /api/jlens/profiles/{id}`. */
export interface JLensProfileDeleted {
  deleted: string;
  deactivated: boolean;
}

/** One holder named by `JLENS_LAYER_CONTENTION`'s details. */
export interface JLensIncumbent {
  kind: string;
  id: string | null;
  name: string | null;
  layers?: number[];
}

// --- Hub documents: profiles and watchlists published beside a lens (2026-12-18) -----------------------------------

/** One file listed in a lens directory's `documents-index.json`. */
export interface JLensHubDocument {
  file: string;
  kind: 'profile' | 'watchlist';
  id: string | null;
  name: string | null;
  sha256: string;
  lens_sha256: string;
  handoff_id: string | null;
}

/** `GET /api/jlens/hub-documents`: the index read at the commit the revision resolved to. */
export interface JLensHubDocumentIndex {
  repo_id: string;
  path_in_repo: string;
  revision: string;
  lens_sha256: string;
  lens_held: boolean;
  lens_id: string | null;
  documents: JLensHubDocument[];
}

/** `POST /api/jlens/hub-documents/import` body. */
export interface JLensHubDocumentImportRequest {
  repo_id: string;
  path_in_repo: string;
  revision?: string;
  file: string;
  on_conflict?: 'rename' | 'fail';
}

/** `POST /api/jlens/hub-documents/import` answer. Nothing is activated or armed. */
export interface JLensHubDocumentImported {
  kind: 'profile' | 'watchlist';
  file: string;
  sha256: string;
  revision: string;
  lens_id: string;
  profile_id: string | null;
  watchlist_id: string | null;
}
