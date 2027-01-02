/**
 * 055 (ENH-019): nonlinear probes on the Probe Monitors page — the MLP row, the awaiting-weights
 * row, a v1 row left as it was, and the import that is followed by the weights upload.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { Probe, ProbeStatus } from '@/types/probe';
import { FakeUpload, fileOfSize, installFakeUpload } from '@/test/fakeUpload';

const state = { probes: [] as Probe[], status: undefined as ProbeStatus | undefined };
const importProbe = vi.fn();

vi.mock('@/hooks/useProbes', () => ({
  useProbes: () => ({
    probes: state.probes,
    probesLoading: false,
    probesLoaded: true,
    status: state.status,
    statusLoading: false,
    events: [],
    eventsLoading: false,
    importProbe,
    importing: false,
    arm: vi.fn(),
    arming: false,
    armingId: null,
    checkingParityId: null,
    pendingAck: undefined,
    dismissAck: vi.fn(),
    checkParity: vi.fn(),
    checkingParity: false,
    disarm: vi.fn(),
    remove: vi.fn(),
    clearEvents: vi.fn(),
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

function probe(over: Partial<Probe> = {}): Probe {
  return {
    id: 'pr_1', name: 'high-stakes', hf_id: 'org/model', layer: 11, rule: 'mean', scope: 'all',
    basis: 'residual', streamable: true, threshold: 1.07, target_fpr: 0.01, rung: 2,
    rung_language: 'detects on unseen tasks', next_step: 'n', armed: false, paused_reason: null,
    parity: null, created_at: '2026-09-27T00:00:00Z',
    ...over,
  } as Probe;
}

const MLP = {
  definition_kind: 'mistudio.probe-definition/v2',
  architecture_type: 'mlp',
  capabilities: { streamable: true, differentiable: true, steerable: false },
  parameter_count: 1050625,
  head_sha256: 'a'.repeat(64),
  head_bytes: 4202620,
} as const;

function renderPage() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <ProbeMonitorsPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('ProbeMonitorsPage — nonlinear probes (055)', () => {
  beforeEach(() => {
    state.probes = [];
    state.status = undefined;
    importProbe.mockReset();
    installFakeUpload();
  });

  it('an MLP row shows its type, capabilities and parameter count, and arms', () => {
    state.probes = [probe({ ...MLP, head_state: 'ready' })];
    renderPage();
    const row = screen.getByTestId('probe-row');
    expect(within(row).getByTestId('probe-architecture-type')).toHaveTextContent('MLP');
    expect(within(row).getByTestId('probe-capability-streamable')).toBeInTheDocument();
    expect(within(row).getByTestId('probe-parameter-count')).toHaveTextContent('1,050,625 parameters');
    expect(within(row).queryByTestId('probe-awaiting-weights')).toBeNull();
    expect(within(row).getByRole('button', { name: 'Arm' })).toBeEnabled();
  });

  it('056: a barrier probe row links "Steer…" to the Steering page dialog; an MLP row does not', () => {
    state.probes = [probe({ ...MLP, id: 'pb 1', architecture_type: 'barrier_mlp', head_state: 'ready' })];
    renderPage();
    const link = within(screen.getByTestId('probe-row')).getByTestId('probe-steer-link');
    expect(link).toHaveTextContent('Steer…');
    expect(link).toHaveAttribute('href', '/steering?barrier=pb%201');
    document.body.innerHTML = '';
    state.probes = [probe({ ...MLP, head_state: 'ready' })];
    renderPage();
    expect(screen.queryByTestId('probe-steer-link')).toBeNull();
  });

  it('an awaiting_weights row says the weights are not uploaded, offers the upload and cannot be armed', () => {
    state.probes = [probe({ ...MLP, head_state: 'awaiting_weights' })];
    renderPage();
    const row = screen.getByTestId('probe-row');
    expect(within(row).getByTestId('probe-awaiting-weights')).toHaveTextContent('Weights not uploaded');
    expect(within(row).getByTestId('probe-weights-input')).toHaveAttribute('accept', '.safetensors');
    expect(within(row).getByRole('button', { name: 'Arm' })).toBeDisabled();
  });

  it('an awaiting row from a refused Hub fetch says why; one without a refusal says nothing more', () => {
    state.probes = [probe({ ...MLP, head_state: 'awaiting_weights', head_refusal: {
      code: 'PROBE_HEAD_SHA_MISMATCH', message: 'the Hub file is not the declared one', details: {} } })];
    renderPage();
    const hub = within(screen.getByTestId('probe-awaiting-weights')).getByTestId('probe-hub-refusal');
    const refusal = within(hub).getByTestId('probe-head-refusal');
    expect(refusal).toHaveAttribute('data-code', 'PROBE_HEAD_SHA_MISMATCH');
    expect(refusal).toHaveTextContent('the Hub file is not the declared one');
    expect(within(hub).getByTestId('probe-head-refusal-sentence')).toBeInTheDocument();
    document.body.innerHTML = '';
    state.probes = [probe({ ...MLP, head_state: 'awaiting_weights', head_refusal: null })];
    renderPage();
    expect(screen.queryByTestId('probe-hub-refusal')).toBeNull();
  });

  it('a v1 row renders exactly as it did before 055 (no chip, no upload)', () => {
    state.probes = [probe()];
    renderPage();
    const before = screen.getByTestId('probe-row').innerHTML;
    expect(screen.queryByTestId('probe-architecture')).toBeNull();
    expect(screen.queryByTestId('probe-awaiting-weights')).toBeNull();
    // The same probe with 055's fields as a 055 server sends them for a v1 row.
    state.probes = [probe({ definition_kind: 'mistudio.probe-definition/v1', architecture_type: 'linear',
      capabilities: { streamable: true, differentiable: true, steerable: false }, parameter_count: 2049,
      head_sha256: null, head_bytes: null, head_state: 'ready' })];
    document.body.innerHTML = '';
    renderPage();
    expect(screen.getByTestId('probe-row').innerHTML).toBe(before);
  });

  it('import then upload: the definition is imported once, then the selected file is PUT once as the body', async () => {
    const imported = probe({ ...MLP, id: 'pr_new', name: 'new-mlp', head_state: 'awaiting_weights' });
    importProbe.mockImplementation((_vars, opts) => opts?.onSuccess?.(imported));
    FakeUpload.answer = { status: 200, body: { success: true, data: { ...imported, head_state: 'ready' } } };
    renderPage();
    const definition = { kind: 'mistudio.probe-definition/v2', name: 'new-mlp' };
    const json = new File([JSON.stringify(definition)], 'def.json', { type: 'application/json' });
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [json] } });
    const panel = await screen.findByTestId('import-awaiting-weights');
    expect(importProbe).toHaveBeenCalledTimes(1);
    expect(importProbe.mock.calls[0][0]).toEqual({ definition });
    expect(FakeUpload.requests).toHaveLength(0);

    const weights = fileOfSize(MLP.head_bytes);
    fireEvent.change(within(panel).getByTestId('probe-weights-input'), { target: { files: [weights] } });
    await waitFor(() => expect(screen.queryByTestId('import-awaiting-weights')).toBeNull());
    expect(FakeUpload.requests).toHaveLength(1);
    expect(FakeUpload.requests[0]).toMatchObject({ method: 'PUT', url: '/api/probes/pr_new/weights' });
    expect(FakeUpload.requests[0].body).toBe(weights);
    expect(importProbe).toHaveBeenCalledTimes(1);
  });

  it('import of a weights-file definition with the wrong-size file sends nothing', async () => {
    const imported = probe({ ...MLP, id: 'pr_new', name: 'new-mlp', head_state: 'awaiting_weights' });
    importProbe.mockImplementation((_vars, opts) => opts?.onSuccess?.(imported));
    renderPage();
    const json = new File(['{}'], 'def.json', { type: 'application/json' });
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [json] } });
    const panel = await screen.findByTestId('import-awaiting-weights');
    fireEvent.change(within(panel).getByTestId('probe-weights-input'), { target: { files: [fileOfSize(10)] } });
    expect(await within(panel).findByTestId('probe-head-refusal')).toHaveAttribute('data-code', 'PROBE_HEAD_SIZE_MISMATCH');
    expect(FakeUpload.requests).toHaveLength(0);
  });

  it('a linear v2 import answer (ready) offers no upload', async () => {
    importProbe.mockImplementation((_vars, opts) => opts?.onSuccess?.(probe({ head_state: 'ready' })));
    renderPage();
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [new File(['{}'], 'd.json')] } });
    await waitFor(() => expect(importProbe).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId('import-awaiting-weights')).toBeNull();
  });

  it('an import refused as too large shows its sentence and the Settings link', async () => {
    const { ApiError } = await import('@/services/api');
    importProbe.mockImplementation((_vars, opts) =>
      opts?.onError?.(new ApiError('PROBE_HEAD_TOO_LARGE', 'declared 9 bytes; ceiling 8')));
    renderPage();
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [new File(['{}'], 'd.json')] } });
    expect(await screen.findByTestId('probe-head-setting-link')).toHaveAttribute('href', '/settings#env-row-PROBE_HEAD_MAX_BYTES');
    expect(screen.getByTestId('probe-head-refusal')).toHaveTextContent('declared 9 bytes; ceiling 8');
  });

  it('an import over the definition size limit names PROBE_DEFINITION_MAX_BYTES, read from details.code (review F2)', async () => {
    const { ApiError } = await import('@/services/api');
    importProbe.mockImplementation((_vars, opts) =>
      opts?.onError?.(new ApiError('VALIDATION_ERROR', 'Request body exceeds the 67108864 byte bound',
        { code: 'PAYLOAD_TOO_LARGE', max_bytes: 67108864, setting: 'PROBE_DEFINITION_MAX_BYTES' })));
    renderPage();
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [new File(['{}'], 'd.json')] } });
    expect(await screen.findByTestId('probe-definition-setting-link'))
      .toHaveAttribute('href', '/settings#env-row-PROBE_DEFINITION_MAX_BYTES');
    expect(screen.getByTestId('probe-head-refusal')).toHaveAttribute('data-code', 'PAYLOAD_TOO_LARGE');
    expect(screen.queryByTestId('probe-head-setting-link')).toBeNull();
  });

  // ── 056 amendment 2026-12-28: the steer-parity sidecar ─────────────────────────────────────────────────────

  const BARRIER = {
    ...MLP,
    architecture_type: 'barrier_mlp',
    capabilities: { streamable: true, differentiable: true, steerable: true },
    steer_parity_sha256: 'c'.repeat(64),
    steer_parity_bytes: 600,
  } as const;

  const STEER = {
    passed: true, reason: null, error: null, rule: 'mi.barrier-steer/1', sha256: 'c'.repeat(64), cases: 8,
    steered: 5, mismatched: [] as number[], max_abs_err: 2e-7, worst_case: 3, rtol: 1e-5, atol: 1e-6, alpha: 0.1,
    kappa: 100, delta: 0, merge_rule: 'lse', qp_iters: 200, device: 'cpu', device_note: null,
  };

  const PARITY = {
    passed: true, tolerance: 0.05, max_abs_diff: 0.001, score_tolerance: 0.1, max_gated_diff: 0.002,
    vector_index: null, vectors: [], tokenization_drift: {}, error: null, base_epoch: 0,
  };

  it('056: an awaiting_sidecar barrier says the steer-parity file is missing and PUTs it with ?file=steer_parity', async () => {
    FakeUpload.answer = { status: 200, body: { success: true, data: probe({ ...BARRIER, head_state: 'ready',
      steer_parity_state: 'ready' }) } };
    state.probes = [probe({ ...BARRIER, head_state: 'ready', steer_parity_state: 'awaiting_sidecar' })];
    renderPage();
    const block = within(screen.getByTestId('probe-row')).getByTestId('probe-awaiting-steer-parity');
    expect(block).toHaveTextContent('Steer-parity file not uploaded');
    expect(within(block).getByTestId('probe-steer-parity-expected')).toHaveTextContent(
      'Expects a .steer-parity.safetensors file of exactly 600 bytes.');
    // The wrong size: refused here, nothing sent.
    fireEvent.change(within(block).getByTestId('probe-steer-parity-input'), { target: { files: [fileOfSize(10)] } });
    expect(await within(block).findByTestId('probe-head-refusal')).toHaveAttribute('data-code', 'PROBE_HEAD_SIZE_MISMATCH');
    expect(FakeUpload.requests).toHaveLength(0);
    const sidecar = fileOfSize(600);
    fireEvent.change(within(block).getByTestId('probe-steer-parity-input'), { target: { files: [sidecar] } });
    await waitFor(() => expect(FakeUpload.requests).toHaveLength(1));
    expect(FakeUpload.requests[0]).toMatchObject({ method: 'PUT', url: '/api/probes/pr_1/weights?file=steer_parity' });
    expect(FakeUpload.requests[0].body).toBe(sidecar);
    // A ready sidecar (or none named) shows no block.
    document.body.innerHTML = '';
    state.probes = [probe({ ...BARRIER, head_state: 'ready', steer_parity_state: 'ready' })];
    renderPage();
    expect(screen.queryByTestId('probe-awaiting-steer-parity')).toBeNull();
  });

  it('056: a refused Hub sidecar fetch says why', () => {
    state.probes = [probe({ ...BARRIER, head_state: 'ready', steer_parity_state: 'awaiting_sidecar',
      steer_parity_refusal: { code: 'PROBE_HEAD_SHA_MISMATCH', message: 'the Hub sidecar is not the declared one',
        details: { file: 'steer_parity' } } })];
    renderPage();
    const refusal = within(screen.getByTestId('probe-steer-parity-refusal')).getByTestId('probe-head-refusal');
    expect(refusal).toHaveAttribute('data-code', 'PROBE_HEAD_SHA_MISMATCH');
    expect(refusal).toHaveTextContent('the Hub sidecar is not the declared one');
  });

  it('056: the parity summary shows the steering cases beside the scoring parity', () => {
    state.probes = [probe({ ...BARRIER, head_state: 'ready', steer_parity_state: 'ready',
      parity: { ...PARITY, steer_parity: STEER } })];
    renderPage();
    const steer = screen.getByTestId('steer-parity');
    expect(steer).toHaveAttribute('data-passed', 'true');
    expect(steer).toHaveTextContent('steering cases 8/8 within tolerance · max Δ 2.00e-7');
    for (const [over, text] of [
      [{ passed: false, mismatched: [3], max_abs_err: 0.25 }, 'steering cases FAILED: 1 of 8 outside tolerance · max Δ 0.250'],
      [{ passed: false, reason: 'awaiting_sidecar', cases: 0, max_abs_err: null },
        'steering cases not run: the steer-parity file has not been uploaded'],
      [{ passed: false, reason: 'steer_failed', error: 'RuntimeError', cases: 0, max_abs_err: null },
        'steering cases could not run (RuntimeError)'],
    ] as const) {
      document.body.innerHTML = '';
      state.probes = [probe({ ...BARRIER, head_state: 'ready', steer_parity_state: 'ready',
        parity: { ...PARITY, steer_parity: { ...STEER, ...over } } })];
      renderPage();
      expect(screen.getByTestId('steer-parity')).toHaveAttribute('data-passed', 'false');
      expect(screen.getByTestId('steer-parity')).toHaveTextContent(text);
    }
    // A monitor's parity (no steering block): no steering line.
    document.body.innerHTML = '';
    state.probes = [probe({ ...MLP, head_state: 'ready', parity: PARITY })];
    renderPage();
    expect(screen.getByTestId('parity')).toBeInTheDocument();
    expect(screen.queryByTestId('steer-parity')).toBeNull();
  });

  it('056: import of a steerable barrier uploads the weights file, then its steer-parity file', async () => {
    const imported = probe({ ...BARRIER, id: 'pr_new', name: 'new-barrier', head_state: 'awaiting_weights',
      steer_parity_state: 'awaiting_sidecar' });
    importProbe.mockImplementation((_vars, opts) => opts?.onSuccess?.(imported));
    FakeUpload.answer = { status: 200, body: { success: true, data: { ...imported, head_state: 'ready' } } };
    renderPage();
    fireEvent.change(screen.getByTestId('import-input'), { target: { files: [new File(['{}'], 'd.json')] } });
    const panel = await screen.findByTestId('import-awaiting-weights');
    const weights = fileOfSize(BARRIER.head_bytes);
    fireEvent.change(within(panel).getByTestId('probe-weights-input'), { target: { files: [weights] } });
    // The weights stored, the sidecar still awaited: the panel now asks for the sidecar.
    expect(await within(panel).findByTestId('import-awaiting-steer-parity')).toHaveTextContent('steer-parity file');
    FakeUpload.answer = { status: 200, body: { success: true, data: { ...imported, head_state: 'ready',
      steer_parity_state: 'ready' } } };
    const sidecar = fileOfSize(600);
    fireEvent.change(within(panel).getByTestId('probe-steer-parity-input'), { target: { files: [sidecar] } });
    await waitFor(() => expect(screen.queryByTestId('import-awaiting-weights')).toBeNull());
    expect(FakeUpload.requests.map((r) => r.url)).toEqual(
      ['/api/probes/pr_new/weights', '/api/probes/pr_new/weights?file=steer_parity']);
    expect(FakeUpload.requests[1].body).toBe(sidecar);
  });

  it('states the head ceiling for the served model and its source, or that it is unknown', () => {
    const base = { armed: [], armed_count: 0, max_armed: 8, imported_count: 0, paused_reasons: [],
      last_request_overhead_ms: null, overhead_warn_threshold_ms: 50, events_recorded: 0,
      socket_events_dropped: 0, force_serial: false } as unknown as ProbeStatus;
    state.status = { ...base, head_ceiling: { bytes: 2468000000, source: 'checkpoint' } };
    renderPage();
    expect(screen.getByTestId('probe-head-ceiling')).toHaveTextContent(
      "2,468,000,000 bytes (the model checkpoint's stored size)");
    document.body.innerHTML = '';
    state.status = { ...base, head_ceiling: null };
    renderPage();
    expect(screen.getByTestId('probe-head-ceiling')).toHaveTextContent(/unknown/);
  });
});
