/**
 * 056 (ENH-019): barrier steering. Shapes of `GET /api/probes/steering` (FPRD FR-056.43, IC-056-11),
 * `GET /api/probes/{id}/steer/preview` (FR-056.7, describer facts IC-056-8), the arm and disarm routes
 * (FR-056.4, FR-056.9) and `GET /api/probes/steering/captures` (FR-056.59).
 *
 * ⚠ Most fields are optional and the UI shows "—" for a missing one, so a wrong name here fails silently. The
 * example answers in `test/fixtures/barrierSteering.json` are what the UI tests render, and the server's
 * `test_barrier_steer_ui_fixture.py` checks them against its own schemas: change a name there first.
 */

export interface BarrierCounters {
  evaluated?: number;
  violated?: number;
  steered?: number;
  failures?: number;
  [key: string]: number | undefined;
}

export interface BarrierSteerMember {
  probe_id: string;
  name?: string | null;
  alpha: number;
  state: 'armed' | 'standing' | 'disarmed' | string;
  armed_at?: string | null;
  restored_at?: string | null;
  by?: string | null;
  cost_ms_b1?: number | null;
  cost_ms_bn?: number | null;
  cost_f64_bytes?: number | null;
  counters?: BarrierCounters | null;
}

export interface BarrierSteerLayer {
  layer: number;
  merge_rule: string;
  kappa: number;
  delta: number;
  alpha_composed: number;
  constraints?: number;
  barriers: BarrierSteerMember[];
}

export interface BarrierSteerDisarm {
  probe_id: string;
  name?: string | null;
  layer?: number | null;
  disarmed_at?: string | null;
  reason?: string | null;
}

/** FR-056.40a: the time-boxed barrier-off comparison window (5.7). */
export interface BarrierComparisonWindow {
  label: string | null;
  until: string;
}

/** FR-056.40b: the active profile and the steering barriers it names. */
export interface BarrierScope {
  profile_id?: string | null;
  profile?: string | null;
  barrier_ids?: string[];
  comparison?: BarrierComparisonWindow | null;
}

/** TD-056-2: one row of the durable steering-event record (no text). */
export interface BarrierSteerEvent {
  id: number;
  at?: string | null;
  action: string;
  probe_ids: string[];
  layer?: number | null;
  reason?: string | null;
  alpha?: number | null;
  details?: Record<string, unknown>;
}

export interface BarrierSteeringStatus {
  enabled: boolean;
  fail_mode?: string;
  limits?: Record<string, number | boolean>;
  layers: BarrierSteerLayer[];
  standing?: BarrierSteerMember[];
  recent_disarms?: BarrierSteerDisarm[];
  recent_events?: BarrierSteerEvent[];
  scope?: BarrierScope | null;
}

/** A refusal as the preview reports it (or an `ApiError` turned into this shape). */
export interface BarrierRefusal {
  code: string;
  message: string;
  details?: Record<string, unknown> & { fix?: string; next?: string };
}

/** `GET /api/probes/{id}/steer/preview?alpha=`: gates 1–10 and the describer, read-only. */
export interface BarrierSteerPreview {
  probe_id: string;
  /** IC-056-8 describer facts. */
  facts: Record<string, unknown>;
  refusal?: BarrierRefusal | null;
  /** D35: the operator's confirm token; the arm sends it back. Absent on a refusal. */
  confirm_token?: string | null;
}

export interface BarrierSteerArmBody {
  alpha?: number;
  confirm_token: string;
}

export interface BarrierSteerChange {
  probe_id: string;
  changed?: boolean;
  state?: string;
  [key: string]: unknown;
}

/** One captured request (FR-056.58). ⚠ USER TEXT. */
export interface BarrierSteerCapture {
  id: number | string;
  probe_id: string;
  request_id: string;
  created_at: string;
  captured_under: 'barrier' | 'time_box' | string;
  layer: number;
  alpha: number;
  prompt: string;
  reply: string;
  /** 0-based generated-token positions where B < 0 before the update; -1 is the last prompt position. */
  violated_positions: number[];
  evaluated: number;
  steered: number;
}

export interface BarrierSteerCaptures {
  captures: BarrierSteerCapture[];
  retention_days: number;
  capture_active: { probe_ids: string[]; until: string | null };
}
