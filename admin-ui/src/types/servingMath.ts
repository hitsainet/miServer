/** ENH-018 049 (FR-049.25, .26): `GET /api/serving-math` and `GET /api/serving-math/rerun`. */

export interface ThresholdSource {
  name: string;
  value: number;
  source: { kind: string; ref: string; [key: string]: string };
  experiment?: string;
}

export interface ServingMath {
  fix_version: string;
  conventions: Record<string, unknown>;
  thresholds: ThresholdSource[];
  encode_rules: { architecture: string | null; activation_fn: string | null; rule: string | null }[];
}

export interface RerunKind {
  kind: string;
  label: string;
  count: number;
  ids: (string | number)[];
  truncated: boolean;
  next: { ui: string; tool: string };
}

export interface RerunList {
  fix_version: string;
  kinds: RerunKind[];
  refused_saes: { sae_id: string; reason: string }[];
  steering_changed: {
    id: string;
    kind: string;
    max_abs: number;
    max_servable_intensity: number | null;
    outcome: 'served_differently' | 'now_refused';
  }[];
}
