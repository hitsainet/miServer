/**
 * ENH-014 PW1 FR-26 and FR-27 (train PW1-S) on the real Circuits page, hooks and `services/circuits` over a mocked
 * `fetch` (the attachment and edge-sensing panels are stubbed, as in the contention test):
 * - the ACTIVE circuit's dial sends ONE `PUT /api/circuits/active/intensity` `{intensity, reapply: true}`; an inactive
 *   circuit shows no dial; miServer's out-of-range refusal is shown under the dial;
 * - "Release claims of <circuit>" sends ONE `POST /api/circuits/claims/release?circuit_id=<that circuit>` after the
 *   confirmation, and nothing when cancelled; there is no "release all".
 * Before PW1 `useCircuits().setIntensity` and the release route had no UI caller.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { releaseConfirm } from '@components/circuits/ClaimsStrip';

vi.mock('@components/circuits', async (importActual) => {
  const actual = await importActual<Record<string, unknown>>();
  return { ...actual, AttachmentPanel: () => null, EdgeSensingPanel: () => null };
});

const { CircuitsPage } = await import('../CircuitsPage');

const CIRCUIT = { rung: 2, rung_language: 'causally validated (edge)', rung_next_step: 'n', validated: true,
  serving_mode: 'full', layers: [13], edge_count: 2, serveable: true, per_sae_warnings: [] };
const CIRCUITS = [
  { ...CIRCUIT, id: 'circ_on', name: 'serving-one', is_active: true, intensity: 1.0 },
  { ...CIRCUIT, id: 'circ_off', name: 'idle-one', is_active: false, intensity: 1.0 },
];
const CLAIMS = [{ layer: 13, circuit_id: 'circ_off', circuit_name: 'idle-one', composed: false }];
type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let refuseIntensity = false;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refuseIntensity = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (method === 'GET' && url.startsWith('/api/circuits/claims')) return ok(CLAIMS);
    if (method === 'GET' && url.startsWith('/api/circuits')) {
      return ok({ circuits: CIRCUITS, active_circuit_id: 'circ_on', total: 2 });
    }
    if (method === 'PUT' && url === '/api/circuits/active/intensity') {
      if (refuseIntensity) {
        return json(422, { success: false, data: null,
          error: { code: 'VALIDATION_ERROR', message: 'intensity 1.9 is outside the authored range [0, 1.5]' } });
      }
      return ok({ ...CIRCUITS[0], intensity: 1.5 });
    }
    if (method === 'POST' && url.startsWith('/api/circuits/claims/release')) {
      return ok({ circuit_id: 'circ_off', released_layers: [13], warnings: [] });
    }
    return ok(null);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CircuitsPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const writes = () => sent.filter((s) => s.method !== 'GET');

describe('Circuits page: the dial and Release claims', () => {
  it('only the active circuit has a dial, and Apply sends ONE PUT with reapply', async () => {
    const user = userEvent.setup();
    renderPage();
    const dial = await screen.findByLabelText('Intensity of serving-one');
    expect(screen.queryByLabelText('Intensity of idle-one')).toBeNull();
    fireEvent.change(dial, { target: { value: '1.5' } });
    await user.click(screen.getByRole('button', { name: 'Apply intensity' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'PUT', url: '/api/circuits/active/intensity',
      body: { intensity: 1.5, reapply: true } });
  });

  it("shows miServer's out-of-range refusal under the dial", async () => {
    refuseIntensity = true;
    const user = userEvent.setup();
    renderPage();
    fireEvent.change(await screen.findByLabelText('Intensity of serving-one'), { target: { value: '1.9' } });
    await user.click(screen.getByRole('button', { name: 'Apply intensity' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('outside the authored range');
  });

  it('Release claims sends ONE release naming that circuit, after the confirmation only', async () => {
    const user = userEvent.setup();
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    renderPage();
    const release = await screen.findByRole('button', { name: 'Release claims of idle-one' });
    await user.click(release);
    expect(writes()).toHaveLength(0);
    await user.click(release);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/circuits/claims/release?circuit_id=circ_off',
      body: undefined });
    expect(confirm).toHaveBeenLastCalledWith(releaseConfirm('idle-one'));
    expect(screen.queryByRole('button', { name: /release all/i })).toBeNull();
  });
});
