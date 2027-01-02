/**
 * ENH-014 PW1 FR-17 (train PW1-S): a model whose status is `downloading` has a Cancel button that sends ONE
 * `POST /api/models/{id}/cancel`; no other status shows it. Real page, hooks and `services/api` over a mocked
 * `fetch`. Before PW1 `useModels().cancel` had no caller.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

const { ModelsPage } = await import('../ModelsPage');

const BASE = { repo_id: 'org/m', params: '1B', quantization: 'FP16', locked: false, lease: null, download_progress: 40 };
const MODELS = [
  { ...BASE, id: 7, name: 'fetching', status: 'downloading' },
  { ...BASE, id: 8, name: 'on-disk', status: 'ready' },
];
type Sent = { method: string; url: string };
let sent: Sent[] = [];

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (method === 'GET' && url === '/api/models') return ok(MODELS);
    if (method === 'POST' && url === '/api/models/7/cancel') return ok(null);
    return ok(null);
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe('Models page: cancel a download', () => {
  it('only the downloading model has Cancel, and it sends ONE cancel for that model', async () => {
    const user = userEvent.setup();
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <ModelsPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const button = await screen.findByRole('button', { name: 'Cancel the download of fetching' });
    expect(screen.queryByRole('button', { name: 'Cancel the download of on-disk' })).toBeNull();
    await user.click(button);
    await waitFor(() => expect(sent.filter((s) => s.method === 'POST')).toHaveLength(1));
    expect(sent.filter((s) => s.method === 'POST')).toEqual([{ method: 'POST', url: '/api/models/7/cancel' }]);
  });
});
