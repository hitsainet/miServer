/**
 * ENH-014 PW1 on the real Dashboard (train PW1-S), its hooks and `services/api` over a mocked `fetch`:
 * - FR-22 (BRD D9): each operator-token action sends ONE request with its method, path, body and
 *   `Authorization: Bearer <token>`; the token is never written to any Storage (`Storage.prototype.setItem` is spied)
 *   and the field is empty after the request; a 401 shows miServer's refusal;
 * - FR-24: the breaker row shows an open breaker with Reset, which sends ONE `POST /api/health/circuits/{name}/reset`
 *   after the confirmation (nothing when cancelled); a closed breaker has no Reset;
 * - FR-25: the Batch files card lists `GET /v1/files` and Delete sends ONE `DELETE /v1/files/{id}` after the
 *   confirmation; a file in use shows miServer's refusal with the batch.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { breakerConfirm } from '@components/dashboard/BreakerRow';

vi.mock('@hooks/useModels', () => ({ useModels: () => ({}) }));
vi.mock('@hooks/useSAE', () => ({ useSAE: () => ({}) }));
vi.mock('@hooks/useSteering', () => ({ useSteering: () => ({}) }));
vi.mock('@hooks/useMonitoring', () => ({ useMonitoring: () => ({}) }));

const { DashboardPage } = await import('../DashboardPage');

const TOKEN = 'op-token-SENTINEL-77';
type Sent = { method: string; url: string; body: unknown; auth: string | null };
let sent: Sent[] = [];
let breakerState = 'open';
let refuseWeights = false;
let fileInUse = false;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

const FILES = [
  { id: 'file-in1', object: 'file', bytes: 2048, created_at: 1, expires_at: 2, filename: 'prompts.jsonl',
    purpose: 'batch', status: 'processed' },
  { id: 'file-out1', object: 'file', bytes: 512, created_at: 1, expires_at: 2, filename: 'results.jsonl',
    purpose: 'batch_output', status: 'processed' },
];

beforeEach(() => {
  sent = [];
  breakerState = 'open';
  refuseWeights = false;
  fileInUse = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    const headers = new Headers(init?.headers);
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined,
      auth: headers.get('Authorization') });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (url === '/api/health/circuits') {
      return json(200, [{ name: 'huggingface', state: breakerState, failure_count: 5, is_open: breakerState === 'open' }]);
    }
    if (url === '/api/health/circuits/huggingface/reset') {
      return json(200, { name: 'huggingface', state: 'closed', failure_count: 0, is_open: false });
    }
    if (url.startsWith('/api/weights/') && method === 'POST') {
      if (refuseWeights) {
        return json(401, { success: false, data: null,
          error: { code: 'WEIGHTS_UNAUTHORIZED', message: 'the operator token was not accepted' } });
      }
      return ok({ applied: true });
    }
    if (url === '/v1/files?limit=100') return json(200, { object: 'list', data: FILES, has_more: false });
    if (url.startsWith('/v1/files/') && method === 'DELETE') {
      if (fileInUse) {
        return json(409, { error: { message: 'File file-in1 is in use by batch batch_9', type: 'invalid_request_error',
          code: 'batch_file_in_use' } });
      }
      return json(200, { id: 'file-in1', object: 'file', deleted: true });
    }
    return json(404, { detail: 'Not Found' });
  }));
});
afterEach(() => vi.restoreAllMocks() && vi.unstubAllGlobals());

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const writes = () => sent.filter((s) => s.method !== 'GET');

describe('FR-22: the operator-token actions', () => {
  it.each([
    ['Apply adapter', '/api/weights/adapter/load', { path: 'run-42/adapter' }],
    ['Remove adapter', '/api/weights/adapter/unload', undefined],
    ['Clear stale attachment', '/api/weights/clear-stale', undefined],
  ])('%s sends ONE request with the bearer token, stores nothing and empties the field', async (name, url, body) => {
    const user = userEvent.setup();
    const setItem = vi.spyOn(Storage.prototype, 'setItem');
    renderPage();
    const panel = await screen.findByTestId('weights-operator-actions');
    await user.type(within(panel).getByLabelText('Operator token'), TOKEN);
    await user.type(within(panel).getByLabelText('Adapter path'), 'run-42/adapter');
    await user.click(within(panel).getByRole('button', { name }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url, body, auth: `Bearer ${TOKEN}` });
    expect(within(panel).getByLabelText('Operator token')).toHaveValue('');
    expect(setItem.mock.calls.some((c) => String(c[1]).includes(TOKEN))).toBe(false);
    expect(await within(panel).findByRole('status')).toHaveTextContent('done');
  });

  it("shows miServer's refusal and still empties the field", async () => {
    refuseWeights = true;
    const user = userEvent.setup();
    renderPage();
    const panel = await screen.findByTestId('weights-operator-actions');
    await user.type(within(panel).getByLabelText('Operator token'), 'wrong');
    await user.click(within(panel).getByRole('button', { name: 'Clear stale attachment' }));
    expect(await within(panel).findByRole('alert')).toHaveTextContent('WEIGHTS_UNAUTHORIZED');
    expect(within(panel).getByLabelText('Operator token')).toHaveValue('');
  });
});

describe('FR-24: the circuit breaker', () => {
  it('an open breaker shows Reset, which sends ONE reset after the confirmation only', async () => {
    const user = userEvent.setup();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    renderPage();
    const reset = await screen.findByRole('button', { name: 'Reset huggingface' });
    await user.click(reset);
    expect(writes()).toHaveLength(0);
    await user.click(reset);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toMatchObject({ method: 'POST', url: '/api/health/circuits/huggingface/reset' });
    expect(confirm).toHaveBeenCalledWith(breakerConfirm('huggingface'));
  });

  it('a closed breaker has no Reset', async () => {
    breakerState = 'closed';
    renderPage();
    expect(await screen.findByText(/closed \(calls go through\)/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reset huggingface' })).toBeNull();
  });
});

describe('FR-25: the Batch files card', () => {
  it('lists the files and Delete sends ONE delete after the confirmation', async () => {
    const user = userEvent.setup();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderPage();
    const card = await screen.findByTestId('batch-files-card');
    await within(card).findByText('results.jsonl');
    await user.click(within(card).getByRole('button', { name: 'Delete prompts.jsonl' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toMatchObject({ method: 'DELETE', url: '/v1/files/file-in1' });
  });

  it('cancelling the confirmation sends nothing; a result file is named as generated text', async () => {
    // PW1-S-b review (control UA5 survived): the Delete without its confirmation stayed green.
    const user = userEvent.setup();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    renderPage();
    const card = await screen.findByTestId('batch-files-card');
    await user.click(await within(card).findByRole('button', { name: 'Delete results.jsonl' }));
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(String(confirm.mock.calls[0][0])).toContain('generated text');
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(writes()).toHaveLength(0);
  });

  it("a file in use shows miServer's refusal", async () => {
    fileInUse = true;
    const user = userEvent.setup();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderPage();
    const card = await screen.findByTestId('batch-files-card');
    await user.click(await within(card).findByRole('button', { name: 'Delete prompts.jsonl' }));
    expect(await within(card).findByRole('alert')).toHaveTextContent('in use by batch batch_9');
  });
});
