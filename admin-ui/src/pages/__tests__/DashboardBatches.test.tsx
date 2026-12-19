/**
 * Train S-7 (suite decision ENH014-PW0-R1: the client-plane routes with no admin UI caller are built in a later train)
 * on the real Dashboard, its cards and `services/api` over a mocked `fetch`:
 * - row 118: Upload sends ONE `POST /v1/files`, multipart, with the chosen file and `purpose=batch`, and NO JSON
 *   content type (the browser writes the multipart boundary); miServer's refusal is shown;
 * - row 112: Start batch sends ONE `POST /v1/batches` `{input_file_id, endpoint, completion_window: "24h"}` naming an
 *   uploaded INPUT file (a result file is not offered); nothing is sent until a file is chosen; a refusal is shown;
 * - row 113: Cancel is offered only for a batch miServer can still cancel, and sends ONE
 *   `POST /v1/batches/{id}/cancel` after the confirmation; cancelling the confirmation sends nothing.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { cancelConfirm } from '@components/dashboard/BatchesCard';

vi.mock('@hooks/useModels', () => ({ useModels: () => ({}) }));
vi.mock('@hooks/useSAE', () => ({ useSAE: () => ({}) }));
vi.mock('@hooks/useSteering', () => ({ useSteering: () => ({}) }));
vi.mock('@hooks/useMonitoring', () => ({ useMonitoring: () => ({}) }));

const { DashboardPage } = await import('../DashboardPage');

type Sent = { method: string; url: string; body: unknown; contentType: string | null };
let sent: Sent[] = [];
let refuse = false;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

const FILES = [
  { id: 'file-in1', object: 'file', bytes: 2048, created_at: 1, expires_at: 2, filename: 'prompts.jsonl',
    purpose: 'batch', status: 'processed' },
  { id: 'file-out1', object: 'file', bytes: 512, created_at: 1, expires_at: 2, filename: 'results.jsonl',
    purpose: 'batch_output', status: 'processed' },
];
const counts = { total: 4, completed: 1, failed: 0 };
const BATCHES = [
  { id: 'batch_run', object: 'batch', endpoint: '/v1/chat/completions', input_file_id: 'file-in1',
    completion_window: '24h', status: 'in_progress', output_file_id: null, error_file_id: null, created_at: 3,
    request_counts: counts },
  { id: 'batch_done', object: 'batch', endpoint: '/v1/embeddings', input_file_id: 'file-in1',
    completion_window: '24h', status: 'completed', output_file_id: 'file-out1', error_file_id: null, created_at: 2,
    request_counts: { total: 4, completed: 4, failed: 0 } },
];

function bodyOf(init?: RequestInit): unknown {
  if (init?.body instanceof FormData) {
    const file = init.body.get('file') as File | null;
    return { purpose: init.body.get('purpose'), file: file?.name, keys: [...init.body.keys()].sort() };
  }
  return init?.body ? JSON.parse(init.body as string) : undefined;
}

beforeEach(() => {
  sent = [];
  refuse = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: bodyOf(init), contentType: new Headers(init?.headers).get('Content-Type') });
    if (refuse && method === 'POST' && url.startsWith('/v1/')) {
      return json(400, { error: { message: 'Line 2 is not valid JSON', type: 'invalid_request_error',
        code: 'invalid_batch_request' } });
    }
    if (url === '/v1/files?limit=100') return json(200, { object: 'list', data: FILES, has_more: false });
    if (url === '/v1/files' && method === 'POST') return json(200, { ...FILES[0], id: 'file-new', filename: 'new.jsonl' });
    if (url === '/v1/batches?limit=20') return json(200, { object: 'list', data: BATCHES, has_more: false });
    if (url === '/v1/batches' && method === 'POST') return json(200, { ...BATCHES[0], id: 'batch_new', status: 'validating' });
    if (url.endsWith('/cancel') && method === 'POST') return json(200, { ...BATCHES[0], status: 'cancelling' });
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

describe('row 118: upload a batch input file', () => {
  it('sends ONE multipart POST /v1/files with the file and purpose batch, not labelled JSON', async () => {
    const user = userEvent.setup();
    renderPage();
    const card = await screen.findByTestId('batch-files-card');
    const file = new File(['{"custom_id":"a"}\n'], 'new.jsonl', { type: 'application/jsonl' });
    await user.upload(within(card).getByTestId('batch-file-input'), file);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/v1/files', contentType: null,
      body: { purpose: 'batch', file: 'new.jsonl', keys: ['file', 'purpose'] } });
    expect(await within(card).findByText(/Uploaded new\.jsonl \(file-new\)/)).toBeInTheDocument();
  });

  it("shows miServer's refusal", async () => {
    refuse = true;
    const user = userEvent.setup();
    renderPage();
    const card = await screen.findByTestId('batch-files-card');
    await user.upload(within(card).getByTestId('batch-file-input'), new File(['x'], 'bad.jsonl'));
    expect(await within(card).findByRole('alert')).toHaveTextContent('Line 2 is not valid JSON');
  });
});

describe('row 112: start a batch', () => {
  it('offers only uploaded input files and sends ONE POST /v1/batches with the chosen file and endpoint', async () => {
    const user = userEvent.setup();
    renderPage();
    const card = await screen.findByTestId('batches-card');
    const files = within(card).getByLabelText('Input file');
    await within(files).findByRole('option', { name: 'prompts.jsonl' });
    expect(within(files).queryByRole('option', { name: 'results.jsonl' })).toBeNull();
    const start = within(card).getByRole('button', { name: 'Start batch' });
    expect(start).toBeDisabled();
    await user.selectOptions(files, 'file-in1');
    await user.selectOptions(within(card).getByLabelText('Endpoint'), '/v1/embeddings');
    await user.click(start);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/v1/batches', contentType: 'application/json',
      body: { input_file_id: 'file-in1', endpoint: '/v1/embeddings', completion_window: '24h' } });
  });

  it("shows miServer's refusal", async () => {
    refuse = true;
    const user = userEvent.setup();
    renderPage();
    const card = await screen.findByTestId('batches-card');
    await within(within(card).getByLabelText('Input file')).findByRole('option', { name: 'prompts.jsonl' });
    await user.selectOptions(within(card).getByLabelText('Input file'), 'file-in1');
    await user.click(within(card).getByRole('button', { name: 'Start batch' }));
    expect(await within(card).findByRole('alert')).toHaveTextContent('Line 2 is not valid JSON');
  });
});

describe('row 113: cancel a batch', () => {
  it('a running batch has Cancel, which sends ONE cancel after the confirmation only; a finished one has none', async () => {
    const user = userEvent.setup();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    renderPage();
    const card = await screen.findByTestId('batches-card');
    const cancel = await within(card).findByRole('button', { name: 'Cancel batch_run' });
    expect(within(card).queryByRole('button', { name: 'Cancel batch_done' })).toBeNull();
    await user.click(cancel);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(writes()).toHaveLength(0);
    await user.click(cancel);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toMatchObject({ method: 'POST', url: '/v1/batches/batch_run/cancel', body: undefined });
    expect(confirm).toHaveBeenCalledWith(cancelConfirm(BATCHES[0] as never));
  });
});
