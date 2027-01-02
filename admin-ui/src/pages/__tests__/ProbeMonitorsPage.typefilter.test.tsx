/**
 * Operator request 2026-12-29: the Probe Monitors list filters by head type — All (the default), Linear, Non-linear,
 * then each nonlinear type — and by model and layer. Non-linear is every type but linear; the types come from the
 * server's registry (`status.architectures`) and the probes listed, so a type the server adds gets its own chip.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import type { Probe, ProbeStatus } from '@/types/probe';
import { STORE_KEYS } from '@/utils/browserStore';

const state = { probes: [] as Probe[], status: undefined as ProbeStatus | undefined };

vi.mock('@/hooks/useProbes', () => ({
  useProbes: () => ({
    probes: state.probes, probesLoading: false, probesLoaded: true, status: state.status, statusLoading: false,
    events: [], eventsLoading: false, importProbe: vi.fn(), importing: false, arm: vi.fn(), arming: false,
    armingId: null, checkingParityId: null, pendingAck: undefined, dismissAck: vi.fn(), checkParity: vi.fn(),
    checkingParity: false, disarm: vi.fn(), remove: vi.fn(), clearEvents: vi.fn(),
  }),
  useProbeHistory: () => ({
    events: [], loaded: true, loading: false, failed: false, hasOlder: false,
    loadingOlder: false, loadOlder: vi.fn(), held: 0, reload: vi.fn(),
  }),
  MAX_LIVE_PER_PROBE: 1000,
  useProbeEventDetail: () => ({ data: undefined, isLoading: false, isError: false }),
}));
vi.mock('@/components/probes/BehaviourSets', () => ({ BehaviourSets: () => <div /> }));

const { ProbeMonitorsPage } = await import('../ProbeMonitorsPage');

function probe(id: string, architecture_type: string | undefined, over: Partial<Probe> = {}): Probe {
  return {
    id, name: `name-${id}`, hf_id: 'org/a', layer: 4, rule: 'mean', scope: 'all', basis: 'residual',
    streamable: true, threshold: 1, target_fpr: 0.01, rung: 2, rung_language: 'r', next_step: 'n', armed: false,
    paused_reason: null, parity: null, created_at: '2026-12-29T00:00:00Z', head_state: 'ready',
    ...(architecture_type === undefined ? {} : { architecture_type }),
    ...over,
  } as Probe;
}

function renderPage() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <ProbeMonitorsPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

function shown(): string[] {
  return screen.getAllByTestId('probe-row').map((row) => row.textContent ?? '')
    .map((text) => /name-([a-z]+)/.exec(text)?.[1] ?? '?').sort();
}

let store: Map<string, string>;
const storage = window.localStorage as unknown as {
  getItem: ReturnType<typeof vi.fn>;
  setItem: ReturnType<typeof vi.fn>;
};

const BASE = { armed: [], armed_count: 0, max_armed: 8, imported_count: 0, paused_reasons: [],
  last_request_overhead_ms: null, overhead_warn_threshold_ms: 50, events_recorded: 0,
  socket_events_dropped: 0, force_serial: false };

const REGISTRY = [
  { type: 'barrier_mlp', capabilities: {}, armable: true },
  { type: 'linear', capabilities: {}, armable: true },
  { type: 'mlp', capabilities: {}, armable: true },
];

describe('ProbeMonitorsPage — type, model and layer filters (operator 2026-12-29)', () => {
  beforeEach(() => {
    // tests/setup.ts replaces localStorage with vi.fn() stubs: back them with a map.
    store = new Map();
    storage.getItem.mockImplementation((key: string) => store.get(key) ?? null);
    storage.setItem.mockImplementation((key: string, value: string) => void store.set(key, value));
    // `old` has no architecture_type on the wire (a server before 055): it reads as linear.
    state.probes = [probe('lin', 'linear'), probe('old', undefined), probe('mlp', 'mlp', { layer: 6 }),
      probe('bar', 'barrier_mlp', { hf_id: 'org/b', armed: true })];
    state.status = { ...BASE, architectures: REGISTRY } as unknown as ProbeStatus;
  });

  it('defaults to All and offers Linear, Non-linear and each nonlinear type, with counts', () => {
    renderPage();
    expect(screen.getByTestId('probe-type-all')).toHaveAttribute('aria-pressed', 'true');
    const labels = screen.getAllByRole('button').filter((b) => b.dataset.testid?.startsWith('probe-type-'))
      .map((b) => b.textContent);
    expect(labels).toEqual(['All (4)', 'Linear (2)', 'Non-linear (2)', 'Barrier MLP (1)', 'MLP (1)']);
    expect(shown()).toEqual(['bar', 'lin', 'mlp', 'old']);
  });

  it.each([
    ['linear', ['lin', 'old']],
    ['nonlinear', ['bar', 'mlp']],
    ['mlp', ['mlp']],
    ['barrier_mlp', ['bar']],
  ])('%s shows only those probes and is remembered', (value, expected) => {
    renderPage();
    fireEvent.click(screen.getByTestId(`probe-type-${value}`));
    expect(shown()).toEqual(expected);
    expect(JSON.parse(store.get(STORE_KEYS.probeArchitectureFilter) ?? 'null')).toBe(value);
  });

  it('a type the server registers later gets its own chip and counts as non-linear', () => {
    state.status = { ...BASE, architectures: [...REGISTRY, { type: 'zz_new', capabilities: {}, armable: true }] } as unknown as ProbeStatus;
    state.probes = [...state.probes, probe('new', 'zz_new')];
    renderPage();
    expect(screen.getByTestId('probe-type-nonlinear')).toHaveTextContent('Non-linear (3)');
    fireEvent.click(screen.getByTestId('probe-type-zz_new'));
    expect(shown()).toEqual(['new']);
  });

  it('model and layer narrow with the type, and the armed chips count within them', () => {
    renderPage();
    fireEvent.change(screen.getByTestId('probe-model-filter'), { target: { value: 'org/a' } });
    expect(shown()).toEqual(['lin', 'mlp', 'old']);
    fireEvent.change(screen.getByTestId('probe-layer-filter'), { target: { value: '6' } });
    expect(shown()).toEqual(['mlp']);
    fireEvent.change(screen.getByTestId('probe-layer-filter'), { target: { value: '' } });
    fireEvent.change(screen.getByTestId('probe-model-filter'), { target: { value: '' } });
    fireEvent.click(screen.getByTestId('probe-type-nonlinear'));
    expect(screen.getByTestId('probe-filter-armed')).toHaveTextContent('Armed (1)');
    expect(screen.getByTestId('probe-filter-all')).toHaveTextContent('All (2)');
  });

  it('a remembered type with no probe says so', () => {
    store.set(STORE_KEYS.probeArchitectureFilter, JSON.stringify('mlp'));
    state.probes = [probe('lin', 'linear')];
    renderPage();
    expect(screen.getByTestId('probe-type-mlp')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.queryAllByTestId('probe-row')).toHaveLength(0);
    expect(screen.getByTestId('probe-filter-empty')).toHaveTextContent('No probe matches the type, model and layer');
  });
});
