/**
 * ENH-018 049 (FR-049.25, .26, task 10.4): the Settings page's "Serving math" card.
 *
 * MUTATION CONTROLS (each must turn this file red):
 *   * SettingsPage stops rendering <ServingMathSettings>   -> "the Settings page shows the card"
 *   * the card drops a threshold's source                   -> "shows each threshold with its source"
 *   * the card drops the re-run label or its MCP tool       -> "shows what to re-run"
 */

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import type { RerunList, ServingMath } from '@/types/servingMath';

const api = vi.hoisted(() => ({ get: vi.fn(), rerun: vi.fn() }));
vi.mock('@/services/servingMath', () => ({ servingMathApi: api }));

import { ServingMathSettings } from '../ServingMathSettings';
import { SettingsPage } from '@pages/SettingsPage';

const MATH: ServingMath = {
  fix_version: '049.1',
  conventions: { strength_unit: 'raw_decoder_absolute', watchlist_bias: { unembedding_bias: 'excluded' } },
  thresholds: [
    { name: 'STEERING_RANGE', value: 300, source: { kind: 'to_be_measured', ref: 'relative-strength-study' },
      experiment: 'relative-strength-study' },
    { name: 'PRODUCER_PRECISION_GAP', value: 0.015, source: { kind: 'measured', ref: 'services/probe_sae_slice.py' } },
  ],
  encode_rules: [],
};
const RERUN: RerunList = {
  fix_version: '049.1',
  kinds: [{ kind: 'sensing_event', label: 'computed before ENH-018 fix 049.1 (encode, sensing floor)', count: 3,
            ids: [1, 2, 3], truncated: false,
            next: { ui: 're-arm sensing on the Clusters page', tool: 'miserver_sensing_enable' } }],
  refused_saes: [{ sae_id: 'sae_x', reason: 'hook_point_not_residual' }],
  steering_changed: [{ id: 'p1', kind: 'cluster', max_abs: 375, max_servable_intensity: 1.2, outcome: 'now_refused' }],
};

describe('ServingMathSettings', () => {
  beforeEach(() => {
    api.get.mockReset().mockResolvedValue(MATH);
    api.rerun.mockReset().mockResolvedValue(RERUN);
  });

  it('shows each threshold with its source', async () => {
    render(<ServingMathSettings />);
    expect(await screen.findByText('Fix version 049.1')).toBeInTheDocument();
    expect(screen.getByText('to be measured (relative-strength-study)')).toBeInTheDocument();
    expect(screen.getByText('measured: services/probe_sae_slice.py')).toBeInTheDocument();
    expect(screen.getByText('raw_decoder_absolute')).toBeInTheDocument();
  });

  it('shows what to re-run', async () => {
    render(<ServingMathSettings />);
    expect(await screen.findByText(/computed before ENH-018 fix 049\.1 \(encode, sensing floor\)/)).toBeInTheDocument();
    expect(screen.getByText('miserver_sensing_enable')).toBeInTheDocument();
    expect(screen.getByText(/cluster p1: now refused/)).toBeInTheDocument();
    expect(screen.getByText(/SAE sae_x: refused \(hook_point_not_residual\)/)).toBeInTheDocument();
  });

  it('the Settings page shows the card', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => null }));
    render(<SettingsPage />);
    expect(await screen.findByText('Serving math')).toBeInTheDocument();
    vi.unstubAllGlobals();
  });
});
