/**
 * 057 (FR-057.30): the coding-agent counts are on the Monitoring page with and without a loaded model, read from
 * `GET /api/agent-endpoints/status`. Real page, hook and client over a mocked `fetch`.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, within } from '@testing-library/react';
import { useServerStore } from '@/stores/serverStore';
import { MonitoringPage } from '../MonitoringPage';

const EMPTY = {
  since: '2027-01-01T12:00:00Z', model_names: [], endpoints: [], mismatches: [],
  prompt_tokens: { total: 0, read: null, reused: null },
};
const BUSY = {
  since: '2027-01-01T12:00:00Z', model_names: ['small-model', 'big-model'],
  endpoints: [{ endpoint: 'messages', requests: 12, errors: { context_length_exceeded: 2 } }],
  mismatches: [{ tool: 'Edit', keyword: 'pattern', count: 3 }],
  prompt_tokens: { total: 9000, read: 1500, reused: 7500 },
};
let reply: () => Response;
const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const answer = (data: unknown) => () => json(200, { success: true, data, error: null });

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn(async (url: string) =>
    url === '/api/agent-endpoints/status' ? reply() : json(200, { success: true, data: null, error: null })));
  useServerStore.setState({ loadedModel: null, attachedSAE: null, monitoring: null } as never);
});
afterEach(() => vi.unstubAllGlobals());

async function panel() {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><MonitoringPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  return within(await screen.findByTestId('agent-endpoints-panel'));
}

describe('the Coding agents card', () => {
  it('shows with no model loaded, beside the feature monitor\'s own notice', async () => {
    reply = answer(EMPTY);
    const card = await panel();
    expect(await card.findByText('No coding agent has sent a request.')).toBeInTheDocument();
    expect(screen.getByText('No Model Loaded')).toBeInTheDocument();
  });

  it('shows with a model loaded', async () => {
    useServerStore.setState({ loadedModel: { id: 1, name: 'm' } } as never);
    reply = answer(EMPTY);
    await panel();
    expect(screen.getByText('No SAE Attached')).toBeInTheDocument();
  });

  it('says "not measured" in words, never 0', async () => {
    reply = answer(EMPTY);
    const tokens = await (await panel()).findByTestId('agent-endpoints-tokens');
    expect(tokens).toHaveTextContent('Sent: 0 · Read by the engine: not measured · Reused: not measured');
  });

  it('shows a measured zero as 0', async () => {
    reply = answer({ ...EMPTY, prompt_tokens: { total: 5, read: 5, reused: 0 } });
    const tokens = await (await panel()).findByTestId('agent-endpoints-tokens');
    expect(tokens).toHaveTextContent('Sent: 5 · Read by the engine: 5 · Reused: 0');
  });

  it('shows requests, errors, mismatches, tokens and names', async () => {
    reply = answer(BUSY);
    const card = await panel();
    expect(await card.findByTestId('agent-endpoint-messages'))
      .toHaveTextContent('Messages (/v1/messages): 12 · context_length_exceeded: 2');
    expect(card.getByTestId('agent-endpoints-mismatches')).toHaveTextContent('Edit, rule pattern: 3');
    expect(card.getByTestId('agent-endpoints-tokens'))
      .toHaveTextContent('Sent: 9,000 · Read by the engine: 1,500 · Reused: 7,500');
    expect(card.getByTestId('agent-endpoints-names')).toHaveTextContent('small-model, big-model');
    expect(card.getByRole('link', { name: 'Change in Settings' })).toHaveAttribute('href', '/settings');
    expect(card.getByTestId('help-link-coding-agents')).toHaveAttribute('href', '/help/coding-agents');
  });

  it('a server without the route reads as not available, and a failure as a failure', async () => {
    reply = () => json(404, { detail: 'Not Found' });
    expect(await (await panel()).findByText('Not available on this server.')).toBeInTheDocument();
  });

  it('a failed read says so', async () => {
    reply = () => json(500, { success: false, data: null, error: { code: 'X', message: 'broken' } });
    expect(await (await panel()).findByRole('alert')).toHaveTextContent('Could not read the coding-agent counts');
  });
});
