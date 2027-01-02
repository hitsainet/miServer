/** 057 (FR-057.31): list and time settings can be edited, and what is sent is a list or the time as typed. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { EnvironmentRow } from '@/types/environment';

const set = vi.hoisted(() => vi.fn());
vi.mock('@/services/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/services/api')>();
  return { ...actual, environmentApi: { list: vi.fn(), set, reset: vi.fn(), history: vi.fn() } };
});

import { EnvironmentSettings } from '../EnvironmentSettings';
import { groupIdOf } from '../environmentGroups';
import { showValue } from '../environmentValues';

function show(key: string, type: EnvironmentRow['type'], value: unknown) {
  const row: EnvironmentRow = {
    key, label: key, description: null, group: 'runtime', effect: 'next request', type, secret: false, set: null,
    value, env_value: null, source: 'env', runtime_writable: true, minimum: null, maximum: null, choices: null,
    updated_at: null, updated_by: null, reason: null,
  };
  render(<EnvironmentSettings state={{
    listing: { settings: [row], counts: { runtime: 1, model_load: 0, restart: 0, environment: 0 }, runtime_keys: [key] },
    history: [], error: null, reload: async () => {},
  }} />);
  return screen.getByTestId(`env-input-${key}`) as HTMLTextAreaElement | HTMLInputElement;
}

async function save(key: string, field: HTMLElement, text: string) {
  fireEvent.change(field, { target: { value: text } });
  fireEvent.click(screen.getByTestId(`env-save-${key}`));
  await waitFor(() => expect(set).toHaveBeenCalledTimes(1));
  return set.mock.calls[0].slice(0, 2);
}

beforeEach(() => set.mockReset().mockResolvedValue({}));

describe('list and time settings', () => {
  it.each(['AGENT_MODEL_NAMES', 'BARRIER_STEER_CAPTURE_PROBE_IDS'])('%s: one entry per line, sent as a list', async (key) => {
    const field = show(key, 'list', ['one', 'two']);
    expect(field.tagName).toBe('TEXTAREA');
    expect(field).toHaveValue('one\ntwo');
    expect(screen.getByTestId(`env-values-${key}`)).toHaveTextContent('In force: one, two');
    expect(await save(key, field, ' one \n\n  three\r\n')).toEqual([key, ['one', 'three']]);
  });

  it('an emptied list is sent as an empty list', async () => {
    const field = show('AGENT_MODEL_NAMES', 'list', ['one']);
    expect(await save('AGENT_MODEL_NAMES', field, '\n')).toEqual(['AGENT_MODEL_NAMES', []]);
  });

  it('a time is typed as text and sent as typed; empty clears it', async () => {
    const key = 'BARRIER_STEER_CAPTURE_UNTIL';
    const field = show(key, 'datetime', null);
    expect(field).toHaveAttribute('type', 'text');
    expect(await save(key, field, ' 2027-01-31T17:00:00-05:00 ')).toEqual([key, '2027-01-31T17:00:00-05:00']);
    set.mockClear();
    expect(await save(key, field, '')).toEqual([key, '']);
  });

  it.each(['AGENT_MODEL_NAMES', 'PROBE_HEAD_MAX_BYTES', 'PROBE_DEFINITION_MAX_BYTES'])(
    '%s says that an agent\'s change waits for approval', (key) => {
      show(key, 'list', []);
      expect(screen.getByTestId(`env-agents-approval-${key}`)).toHaveTextContent('agents request through an approval');
    });

  it('the names sit with the serving settings, and an empty list reads "not set"', () => {
    expect(groupIdOf('AGENT_MODEL_NAMES')).toBe('serving');
    expect(showValue([])).toBe('not set');
  });
});
