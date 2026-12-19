/**
 * UI7 (suite decision ENH015-MISERVER-UI7) and D2 (operator, 2026-12-13), over a mocked `fetch`:
 * - rows 30-32: Take lease sends ONE `POST /api/models/{id}/lease` {holder, reason, ttl_seconds}; the grant's lease ID
 *   is shown once and is what Renew and Release send as `X-miLLM-Lease`;
 * - row 114: the batch hand-over sends ONE `POST /v1/batches/{id}/lease` with the pasted lease ID; a dismissed prompt
 *   sends nothing;
 * - rows 115-117: the playground sends ONE request to the chosen `/v1` route with the client's body;
 * - D2: `no_model`, `not_stated` and `stated` read as three different lines.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReactElement } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { LeaseControls } from '@components/models/LeaseControls';
import { ContextWindowLine } from '@components/models/ContextWindowLine';
import { BatchesCard } from '@components/dashboard/BatchesCard';
import { PlaygroundCard } from '@components/dashboard/PlaygroundCard';

type Sent = { method: string; url: string; body: unknown; lease: string | null };
let sent: Sent[] = [];
let health: Record<string, unknown> = {};

const env = (data: unknown) => ({ success: true, data, error: null });
const json = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
const GRANT = { model_id: 7, model_name: 'm', holder: 'operator', reason: 'eval', expires_at: 'x', ttl_seconds: 600,
  lease_id: 'lease-secret-1' };
const BATCH = { id: 'batch_w', object: 'batch', endpoint: '/v1/chat/completions', input_file_id: 'f',
  completion_window: '24h', status: 'validating', output_file_id: null, error_file_id: null, created_at: 1,
  request_counts: { total: 1, completed: 0, failed: 0 } };

beforeEach(() => {
  sent = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    const h = (init?.headers ?? {}) as Record<string, string>;
    if (method !== 'GET') sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined,
      lease: h['X-miLLM-Lease'] ?? null });
    if (url === '/api/health/inference') return json(health);
    if (url.startsWith('/v1/batches?')) return json({ data: [BATCH], has_more: false });
    if (url.startsWith('/v1/files')) return json({ data: [], has_more: false });
    if (url === '/api/models/7/lease' && method === 'POST') return json(env(GRANT));
    if (url.startsWith('/api/models/7/lease')) return json(env({}));
    if (url === '/v1/batches/batch_w/lease') return json(BATCH);
    if (url === '/v1/chat/completions') return json({ choices: [{ message: { content: 'hi there' } }] });
    if (url === '/v1/completions') return json({ choices: [{ text: 'done' }] });
    if (url === '/v1/embeddings') return json({ data: [{ embedding: [0.5, 0.25] }] });
    return json(env(null));
  }));
});
afterEach(() => vi.unstubAllGlobals());

const wrap = (ui: ReactElement) =>
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{ui}</QueryClientProvider>);

describe('UI7 lease controls (rows 30-32)', () => {
  it('takes, renews and releases with the grant\'s lease ID', async () => {
    const user = userEvent.setup();
    vi.stubGlobal('confirm', () => true);
    wrap(<LeaseControls modelId={7} />);
    await user.type(screen.getByLabelText('Lease reason'), 'eval');
    await user.clear(screen.getByLabelText('Lease seconds'));
    await user.type(screen.getByLabelText('Lease seconds'), '600');
    await user.click(screen.getByText('Take lease'));
    await screen.findByText('lease-secret-1');
    expect(sent).toEqual([{ method: 'POST', url: '/api/models/7/lease',
      body: { holder: 'operator', reason: 'eval', ttl_seconds: 600 }, lease: null }]);
    await user.click(screen.getByText('Renew'));
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toEqual({ method: 'POST', url: '/api/models/7/lease/renew', body: { ttl_seconds: 600 },
      lease: 'lease-secret-1' });
    await user.click(screen.getByText('Release'));
    await waitFor(() => expect(sent).toHaveLength(3));
    expect(sent[2]).toEqual({ method: 'DELETE', url: '/api/models/7/lease', body: undefined, lease: 'lease-secret-1' });
  });
});

describe('UI7 batch lease hand-over (row 114)', () => {
  it('sends the pasted lease ID once; a dismissed prompt sends nothing', async () => {
    const user = userEvent.setup();
    wrap(<BatchesCard />);
    const button = await screen.findByLabelText('Hand lease to batch_w');
    vi.stubGlobal('prompt', () => null);
    await user.click(button);
    expect(sent).toEqual([]);
    vi.stubGlobal('prompt', () => ' lease-xyz ');
    await user.click(button);
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ method: 'POST', url: '/v1/batches/batch_w/lease', body: undefined, lease: 'lease-xyz' });
  });
});

describe('UI7 request playground (rows 115-117)', () => {
  it.each([
    ['chat', '/v1/chat/completions', { model: 'm1', messages: [{ role: 'user', content: 'hello' }], max_tokens: 128,
      temperature: 0.7 }, 'hi there'],
    ['completions', '/v1/completions', { model: 'm1', prompt: 'hello', max_tokens: 128, temperature: 0.7 }, 'done'],
    ['embeddings', '/v1/embeddings', { model: 'm1', input: 'hello' }, '2 dimensions'],
  ])('%s sends one request to %s', async (endpoint, url, body, answer) => {
    const user = userEvent.setup();
    wrap(<PlaygroundCard model="m1" />);
    await user.selectOptions(screen.getByLabelText('Playground endpoint'), endpoint);
    await user.type(screen.getByLabelText('Playground input'), 'hello');
    await user.click(screen.getByText('Send'));
    expect(await screen.findByTestId('playground-answer')).toHaveTextContent(answer);
    expect(sent).toEqual([{ method: 'POST', url, body, lease: null }]);
  });
});

describe('UI7 playground model field', () => {
  it('keeps what the operator cleared or typed when the resident model re-renders', async () => {
    const user = userEvent.setup();
    const client = new QueryClient();
    const view = render(<QueryClientProvider client={client}><PlaygroundCard model="m1" /></QueryClientProvider>);
    const field = screen.getByLabelText('Playground model') as HTMLInputElement;
    expect(field.value).toBe('m1');
    await user.clear(field);
    view.rerender(<QueryClientProvider client={client}><PlaygroundCard model="m1" /></QueryClientProvider>);
    expect(field.value).toBe('');
    await user.type(field, 'other');
    view.rerender(<QueryClientProvider client={client}><PlaygroundCard model="m2" /></QueryClientProvider>);
    expect(field.value).toBe('other');
  });
});

describe('D2 context window state', () => {
  it.each([
    [{ context_window: 'no_model' }, 'no model is resident'],
    [{ context_window: 'not_stated' }, 'not stated'],
    [{ context_window: 'stated', context_length: 4096 }, '4,096 tokens'],
  ])('%o reads distinctly', async (answer, text) => {
    health = { backend: 'serial', description: '', ...answer };
    wrap(<ContextWindowLine />);
    expect(await screen.findByTestId('context-window-state')).toHaveTextContent(text);
  });
});
