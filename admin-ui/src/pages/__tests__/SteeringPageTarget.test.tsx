/**
 * DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7) on the real Steering page, its real `useSteering` hook and
 * `services/api` over a mocked `fetch`:
 * - with two SAEs attached the page offers "Steer through"; the default sends NO target (miServer's first attached);
 * - choosing the second SAE sends its `sae_id` and `layer` in the body of a feature write and in the query of
 *   enable, disable, clear and the state read;
 * - the page says which SAE the steering is on, from miServer's answer;
 * - with one SAE attached there is no choice to make.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

const serverState = {
  loadedModel: { id: 1, name: 'org/tiny-model' },
  attachedSAE: { id: 'sae_alpha', d_sae: 64, trained_layer: 0 },
  steering: { enabled: false, sae_id: null, features: [] as { index: number; strength: number }[] },
  setSteering: vi.fn(),
};
vi.mock('@stores/serverStore', () => ({ useServerStore: () => serverState }));
vi.mock('@hooks/useModels', () => ({ useModels: () => ({}) }));
vi.mock('@hooks/useSAE', () => ({ useSAE: () => ({}) }));
vi.mock('@hooks/useProfiles', () => ({ useProfiles: () => ({ saveCurrentProfile: vi.fn(), isSavingCurrent: false }) }));
vi.mock('@hooks/useToast', () => ({ useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }) }));

const { SteeringPage } = await import('../SteeringPage');

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let entries = [
  { sae_id: 'sae_alpha', layer: 0 },
  { sae_id: 'sae_beta', layer: 1 },
];

function json(body: unknown) {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  entries = [{ sae_id: 'sae_alpha', layer: 0 }, { sae_id: 'sae_beta', layer: 1 }];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown) => json({ success: true, data, error: null });
    if (url === '/api/saes/attachments') {
      return ok({ is_attached: true, count: entries.length, total_memory_usage_mb: 1, vram_envelope_mb: null,
        vram_warning: false, entries: entries.map((e) => ({ ...e, memory_usage_mb: 1, steering_enabled: false,
          monitoring_enabled: false, steering_apply_count: 0 })) });
    }
    if (url.startsWith('/api/saes/steering')) {
      const target = new URL(url, 'http://x').searchParams.get('sae_id')
        ?? (init?.body ? (JSON.parse(init.body as string).sae_id as string | undefined) : undefined);
      const named = target ?? 'sae_alpha';
      return ok({ enabled: true, values: { '7': 2 }, sae_id: named, layer: named === 'sae_beta' ? 1 : 0 });
    }
    if (url.startsWith('/api/clusters')) return ok({ clusters: [] });
    return json({ success: true, data: null, error: null });
  }));
});
afterEach(() => vi.restoreAllMocks() && vi.unstubAllGlobals());

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <SteeringPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const writes = () => sent.filter((s) => s.method !== 'GET');
const steeringReads = () => sent.filter((s) => s.method === 'GET' && s.url.startsWith('/api/saes/steering'));

async function addFeature(user: ReturnType<typeof userEvent.setup>, index: string) {
  await user.type(screen.getByPlaceholderText('e.g., 1234'), index);
  await user.click(screen.getByRole('button', { name: 'Add' }));
}

describe('DEF-8: the SAE the steering is on', () => {
  it('by default sends no target: the first attached SAE, as before', async () => {
    const user = userEvent.setup();
    renderPage();
    const select = await screen.findByLabelText('Steer through');
    expect(select).toHaveValue('');
    await addFeature(user, '3');
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/saes/steering', body: { feature_idx: 3, value: 1 } });
  });

  it('the second SAE chosen: every call names it, and the page says so', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.selectOptions(await screen.findByLabelText('Steer through'), 'sae_beta@1');
    await waitFor(() => expect(steeringReads().some((s) => s.url === '/api/saes/steering?sae_id=sae_beta&layer=1'))
      .toBe(true));
    expect(await screen.findByText('Steering is on sae_beta, layer 1')).toBeInTheDocument();
    serverState.setSteering.mockClear(); // the default's first read went to the shared store; a target's never does
    await addFeature(user, '5');
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/saes/steering',
      body: { feature_idx: 5, value: 1, sae_id: 'sae_beta', layer: 1 } });
    await user.click(screen.getByRole('button', { name: 'Disable' }));
    await waitFor(() => expect(writes()).toHaveLength(2));
    expect(writes()[1]).toMatchObject({ method: 'POST', url: '/api/saes/steering/disable?sae_id=sae_beta&layer=1' });
    await user.click(screen.getByRole('button', { name: 'Clear All' }));
    await waitFor(() => expect(writes()).toHaveLength(3));
    expect(writes()[2]).toMatchObject({ method: 'DELETE', url: '/api/saes/steering?sae_id=sae_beta&layer=1' });
    expect(serverState.setSteering).not.toHaveBeenCalled();
  });

  it('with one SAE attached there is no choice', async () => {
    entries = [{ sae_id: 'sae_alpha', layer: 0 }];
    renderPage();
    await waitFor(() => expect(sent.some((s) => s.url === '/api/saes/attachments')).toBe(true));
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(screen.queryByLabelText('Steer through')).toBeNull();
    expect(within(document.body).queryByRole('option', { name: /sae_beta/ })).toBeNull();
  });
});
