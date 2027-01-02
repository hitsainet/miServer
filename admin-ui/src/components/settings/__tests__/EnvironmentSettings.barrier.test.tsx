/**
 * 056 (ENH-019) FR-056.49, D36, D38: the Settings page renders the barrier steering keys in their own group, each
 * with "agents request through an approval"; the three capture keys also say they record user text.
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import type { EnvironmentRow } from '@/types/environment';

vi.mock('@/services/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/services/api')>();
  return { ...actual, environmentApi: { list: vi.fn(), set: vi.fn(), reset: vi.fn(), history: vi.fn() } };
});

import { EnvironmentSettings } from '../EnvironmentSettings';
import { groupIdOf } from '../environmentGroups';
import { BARRIER_WORDS } from '@/components/steering/barrierWords';

const KEYS = [
  'BARRIER_STEERING_ENABLED', 'BARRIER_STEER_MAX_ARMED', 'BARRIER_STEER_BREAKER_FAILURES', 'BARRIER_STEER_FAIL_MODE',
  'BARRIER_STEER_BREAKER_DISARMS', 'BARRIER_STEER_QP_ITERS', 'BARRIER_STEER_MAX_CONSTRAINTS',
  'BARRIER_STEER_COMPARISON_UNTIL', 'BARRIER_STEER_COMPARISON_LABEL',
  'BARRIER_STEER_CAPTURE_PROBE_IDS', 'BARRIER_STEER_CAPTURE_UNTIL', 'BARRIER_STEER_CAPTURE_RETENTION_DAYS',
];
const CAPTURE = KEYS.slice(-3);

function row(key: string): EnvironmentRow {
  return {
    key, label: key.toLowerCase(), description: `what ${key} does`, group: 'runtime', effect: 'next request',
    type: 'text', secret: false, set: null, value: null, env_value: null, source: 'env', runtime_writable: true,
    minimum: null, maximum: null, choices: null, updated_at: null, updated_by: null, reason: null,
  };
}

describe('barrier steering settings', () => {
  it('every key renders in the Steering barriers group with the approval marker', () => {
    const rows = [...KEYS.map(row), row('PROBE_RETENTION_DAYS')];
    render(
      <EnvironmentSettings
        state={{
          listing: { settings: rows, counts: { runtime: rows.length, model_load: 0, restart: 0, environment: 0 }, runtime_keys: rows.map((r) => r.key) },
          history: [], error: null, reload: async () => {},
        }}
      />,
    );
    for (const key of KEYS) {
      expect(groupIdOf(key)).toBe('barrier_steering');
      const r = screen.getByTestId(`env-row-${key}`);
      expect(within(r).getByTestId(`env-agents-approval-${key}`)).toHaveTextContent(BARRIER_WORDS.agentsRequest);
      expect(within(r).getByText(`what ${key} does`)).toBeInTheDocument();
      if (CAPTURE.includes(key)) expect(within(r).getByTestId(`env-user-text-${key}`)).toBeInTheDocument();
      else expect(within(r).queryByTestId(`env-user-text-${key}`)).toBeNull();
    }
    expect(screen.queryByTestId('env-agents-approval-PROBE_RETENTION_DAYS')).toBeNull();
  });
});
