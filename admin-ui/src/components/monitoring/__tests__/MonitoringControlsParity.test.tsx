/**
 * ENH-014 PW1 FR-9 and DEF-1 (train PW1-S): the Monitoring page's controls each send ONE configure carrying only
 * their own field, and Reset statistics sends one DELETE after a confirmation (nothing when cancelled).
 *
 * Real page, hooks and `services/api` over a mocked `fetch`; payload and count asserted. Before PW1 the top-K control
 * sent `{top_k}` alone and miServer reset the rest; the page still sends `{top_k}` alone, which is now safe
 * (contract v1.35), and the features and history size had no control at all.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useServerStore } from '@/stores/serverStore';
import { parseFeatureList } from '../MonitoringControls';
import { RESET_CONFIRM } from '../StatisticsPanel';

const { MonitoringPage } = await import('@/pages/MonitoringPage');

const STATE = { enabled: false, sae_attached: true, sae_id: 'sae_x', monitored_features: [1, 2], history_size: 300,
  history_count: 0, top_k: 10 };
type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

function handler(url: string, init?: RequestInit): Response {
  const method = init?.method ?? 'GET';
  sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
  const ok = (data: unknown) => json(200, { success: true, data, error: null });
  if (url === '/api/monitoring' && method === 'GET') return ok(STATE);
  if (url === '/api/monitoring/configure') return ok({ ...STATE, ...(sent.at(-1)?.body as object) });
  if (url === '/api/monitoring/statistics' && method === 'DELETE') return ok({ cleared: 2, message: 'm' });
  if (url.startsWith('/api/monitoring/statistics')) return ok({ features: [], total_activations: 0, since: null });
  if (url.startsWith('/api/monitoring/history')) return ok({ records: [], total: 0 });
  if (url === '/api/models') return ok([{ id: 1, name: 'm', status: 'loaded', repo_id: 'org/m' }]);
  if (url.startsWith('/api/saes')) return ok({ saes: [], total: 0, attachment: { is_attached: true, sae_id: 'sae_x',
    layer: 12, memory_usage_mb: 1, steering_enabled: false, monitoring_enabled: false } });
  return ok(null);
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <MonitoringPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const configures = () => sent.filter((s) => s.url === '/api/monitoring/configure');

beforeEach(() => {
  sent = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => handler(url, init)));
  useServerStore.setState({
    loadedModel: { id: 1, name: 'm' } as never,
    attachedSAE: { id: 'sae_x', layer: 12 } as never,
    monitoring: STATE as never,
  });
});
afterEach(() => vi.unstubAllGlobals());

describe('Monitoring controls send only their own field', () => {
  it('top-K sends exactly {top_k}', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.selectOptions(screen.getAllByRole('combobox')[0], '20');
    await waitFor(() => expect(configures()).toHaveLength(1));
    expect(configures()[0]).toEqual({ method: 'POST', url: '/api/monitoring/configure', body: { top_k: 20 } });
  });

  it('the features save sends exactly {features}, and "every feature" sends null', async () => {
    const user = userEvent.setup();
    renderPage();
    const field = await screen.findByLabelText('Feature numbers');
    await user.clear(field);
    await user.type(field, '7, 512');
    await user.click(screen.getByRole('button', { name: 'Save features' }));
    await waitFor(() => expect(configures()).toHaveLength(1));
    expect(configures()[0].body).toEqual({ features: [7, 512] });
    await user.click(screen.getByLabelText('Every feature'));
    await user.click(screen.getByRole('button', { name: 'Save features' }));
    await waitFor(() => expect(configures()).toHaveLength(2));
    expect(configures()[1].body).toEqual({ features: null });
  });

  it('the history size save sends exactly {history_size}; out of range sends nothing', async () => {
    const user = userEvent.setup();
    renderPage();
    const field = await screen.findByLabelText('History size');
    await user.clear(field);
    await user.type(field, '2000');
    expect(screen.getByRole('button', { name: 'Save history size' })).toBeDisabled();
    await user.clear(field);
    await user.type(field, '40');
    await user.click(screen.getByRole('button', { name: 'Save history size' }));
    await waitFor(() => expect(configures()).toHaveLength(1));
    expect(configures()[0].body).toEqual({ history_size: 40 });
  });

  it('Reset statistics sends ONE delete after the confirmation, and nothing when cancelled', async () => {
    const user = userEvent.setup();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    renderPage();
    const button = await screen.findByRole('button', { name: /Reset statistics/ });
    await user.click(button);
    expect(sent.filter((s) => s.method === 'DELETE')).toHaveLength(0);
    await user.click(button);
    await waitFor(() => expect(sent.filter((s) => s.method === 'DELETE')).toHaveLength(1));
    expect(sent.filter((s) => s.method === 'DELETE')[0].url).toBe('/api/monitoring/statistics');
    expect(confirm).toHaveBeenCalledWith(RESET_CONFIRM);
  });
});

describe('parseFeatureList', () => {
  it('reads commas and spaces and refuses anything else', () => {
    expect(parseFeatureList('12, 40 512')).toEqual([12, 40, 512]);
    expect(parseFeatureList('')).toBeNull();
    expect(parseFeatureList('1, -2')).toBeNull();
    expect(parseFeatureList('1.5')).toBeNull();
  });
});
