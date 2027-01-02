/**
 * J-Lens fixtures for the admin UI tests (ENH-016 046). Field names are the server's answer models
 * (`miserver/api/schemas/jlens_answers.py`); the digests and ids are made up.
 */
import type { JLensDetail, JLensProfileDetail, JLensReadout, JLensStatusLens } from '@/types/jlens';

const PASS = { status: 'pass', detail: {}, at: '2026-12-09T20:00:00Z', model: null, case: null };

export const CARD_UUID = 'GPU-247aa582-0d1b-e161-8156-983ed1fefc57';

export function lens(over: Partial<JLensDetail> = {}): JLensDetail {
  return {
    id: 'jl_aaaaaaaaaaaa',
    slug: 'llama-ungated',
    lens_sha256: 'a'.repeat(64),
    workbench_lens_sha256: null,
    source: 'hub',
    model_id: 'meta-llama/Llama-3.1-8B-Instruct',
    d_model: 4096,
    fitted_layers: [26, 27, 28, 29],
    file_dtype: 'bf16',
    size_bytes: 134_217_728,
    identity: null,
    lens_gate: 'ungated',
    workbench_override: null,
    validation: {
      STRUCTURAL: PASS,
      NAMING: PASS,
      ENVELOPE: PASS,
      ACCEPTANCE: { status: 'not_run', detail: { reason: 'no_acceptance_rule' }, at: null, model: null, case: null },
      SEMANTIC: { status: 'not_run', detail: { reason: 'no_semantic_case' }, at: null, model: null, case: null },
      ROUND_TRIP: { status: 'not_run', detail: null, at: null, model: null, case: null },
    },
    import_status: 'imported',
    import_error: null,
    mounted: false,
    mount_fact: null,
    mounted_at: null,
    placed: {},
    stale: false,
    stale_reason: null,
    file_changed: false,
    ...over,
  };
}

export function statusLens(l: JLensDetail, over: Partial<JLensStatusLens> = {}): JLensStatusLens {
  return {
    lens_id: l.id,
    slug: l.slug,
    lens_sha256: l.lens_sha256,
    model: l.model_id,
    lens_gate: l.lens_gate,
    overrides: { watch: null, intervene: null },
    workbench_override: l.workbench_override,
    identity_check: l.mounted ? 'not_checked' : null,
    validation: l.validation,
    mounted: l.mounted,
    placed: l.placed,
    stale: l.stale,
    stale_reason: l.stale_reason,
    file_changed: l.file_changed,
    uses: [],
    ...over,
  };
}

export const OVERRIDE = {
  id: 'jo_bbbbbbbbbbbb',
  lens_sha256: 'a'.repeat(64),
  use_class: 'watch' as const,
  approval_id: 'apr_cccccccccccc',
  approved_at: '2026-12-09T21:00:00Z',
  reason: 'acceptance window, operator present',
  requested_by: 'operator',
  ended_at: null,
  ended_reason: null,
  ended_approval_id: null,
};

export function readoutAnswer(over: Partial<JLensReadout> = {}): JLensReadout {
  return {
    request_id: 'jr_dddddddddddd',
    meta: { model: 'meta-llama/Llama-3.1-8B-Instruct', types: ['jacobian', 'logit'],
      layers_by_type: { jacobian: [26, 27], logit: [26, 27] }, top_n: 2, prompt_len: 2 },
    positions: [
      { position: 0, token: '<|begin_of_text|>', id: 128000, is_generated: false, results: [
        { type: 'jacobian', top_tokens: [['The', 'A'], ['In', 'The']], top_probs: [[0.5, 0.2], [0.4, 0.3]] },
        { type: 'logit', top_tokens: [['the', ','], ['.', 'the']], top_probs: [[0.1, 0.05], [0.2, 0.1]] },
      ] },
      { position: 1, token: 'Paris', id: 12366, is_generated: false, results: [
        { type: 'jacobian', top_tokens: [['France', 'city'], ['capital', 'France']], top_probs: [[0.61, 0.1], [0.33, 0.3]] },
        { type: 'logit', top_tokens: [[',', ' is'], [' is', ',']], top_probs: [[0.3, 0.2], [0.25, 0.2]] },
      ] },
    ],
    add_special_tokens: true,
    lens_id: 'jl_aaaaaaaaaaaa',
    lens_sha256: 'a'.repeat(64),
    lens_gate: 'ungated',
    ungated_override: { watch: null, intervene: null },
    identity_check: 'not_checked',
    stale: false,
    stale_reason: null,
    ...over,
  };
}

/** An intervention profile (ENH-016 048), shaped as the ASSUMED `JLensProfileDetail` (see types/jlens.ts). */
export function profile(over: Partial<JLensProfileDetail> = {}): JLensProfileDetail {
  return {
    id: 'jp_aaaaaaaaaaaa',
    name: 'swap-paris-rome',
    lens_id: 'jl_mmmmmmmmmmmm',
    lens_sha256: 'a'.repeat(64),
    primitive: 'coordinate_swap',
    direction_basis: 'jacobian_pullback',
    clamp_basis: null,
    positions: 'all',
    layers: [24, 25, 26, 27, 28, 29, 30, 31],
    layers_stated: false,
    lens_gate: 'go',
    direction_check: 'pass',
    active: false,
    deactivated_reason: null,
    requests_served: 0,
    last_served_at: null,
    created_at: '2026-12-10T15:00:00Z',
    strength: null,
    tokens: [
      { text: ' Paris', token_ids: [12366], role: 'a', direction_basis: 'jacobian_pullback' },
      { text: ' Rome', token_ids: [22463], role: 'b', direction_basis: 'jacobian_pullback' },
    ],
    document_sha256: 'd'.repeat(64),
    evidence: { record_key: 'jir_0001', evidence_rung: 2, separated_from_control: true, excess_top1_over_control: 0.41 },
    acknowledgement: null,
    direction_checked_at: '2026-12-10T15:00:01Z',
    activated_at: null,
    activated_by: null,
    approval_id: null,
    ungated_override: false,
    override_approval_id: null,
    identity_check: null,
    budget: { requested: 8, budget: 8, acknowledged: false },
    budget_acknowledged: false,
    claims: [],
    deactivated_at: null,
    ...over,
  };
}
