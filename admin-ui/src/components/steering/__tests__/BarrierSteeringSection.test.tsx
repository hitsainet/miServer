/**
 * 056 (ENH-019) FR-056.47, FR-056.62, 5.7: the Steering barriers section and its Captured steered text panel.
 *
 * MUTATION CONTROLS (scratch controls.md): the capture banner's `until > now` check; the 24 h client refusal.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';

import { installBarrierFake, status } from '@/test/barrierFake';

import { BarrierSteeringSection } from '../BarrierSteeringSection';
import { BARRIER_WORDS, formatET } from '../barrierWords';
import { BARRIER_REFETCH_MS } from '@/hooks/useBarrierSteering';

function renderSection(path = '/steering') {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[path]}>
        <BarrierSteeringSection />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('Steering barriers section', () => {
  it('shows the setting, the scope, a layer composition and each armed member with counters and costs', async () => {
    installBarrierFake();
    renderSection();
    expect(await screen.findByTestId('barrier-setting')).toHaveTextContent(BARRIER_WORDS.settingOn);
    expect(screen.getByTestId('barrier-scope')).toHaveTextContent('“acceptance”');
    const layer = screen.getByTestId('barrier-layer-12');
    expect(layer).toHaveTextContent('Layer 12 · LSE · κ 100 · δ 0 · α 0.05 (smallest armed)');
    const member = within(layer).getByTestId('barrier-member-pb_armed');
    expect(member).toHaveTextContent('evaluated 40, violated 3, steered 3, failures 0');
    expect(member).toHaveTextContent('0.420 ms at batch 1');
    expect(screen.getByTestId('barrier-disarms')).toHaveTextContent('model_unloaded');
    // TD-056-2: the durable events the status answer reads back
    expect(screen.getByTestId('barrier-events')).toHaveTextContent('breaker_tripped');
    expect(screen.getByTestId('barrier-events')).toHaveTextContent('layer 12');
  });

  it('says the setting is off', async () => {
    installBarrierFake({ status: status({ enabled: false, layers: [] }) });
    renderSection();
    expect(await screen.findByTestId('barrier-setting')).toHaveTextContent(BARRIER_WORDS.settingOff);
  });

  it('lists only steerable barrier probes not armed, each with Arm to steer…', async () => {
    installBarrierFake();
    renderSection();
    expect(await screen.findByTestId('barrier-candidate-pb_1')).toBeInTheDocument();
    expect(screen.queryByTestId('barrier-candidate-pb_armed')).toBeNull();
    expect(screen.queryByTestId('barrier-candidate-pb_lin')).toBeNull();
  });

  it('Arm to steer… opens the dialog, which previews once on open', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.click(await screen.findByTestId('barrier-arm-pb_1'));
    expect(await screen.findByTestId('barrier-facts')).toBeInTheDocument();
    expect(calls.filter((c) => c.path.startsWith('/api/probes/pb_1/steer/preview'))).toHaveLength(1);
  });

  it('the Probe Monitors link (?barrier=) opens the dialog for that probe', async () => {
    installBarrierFake();
    renderSection('/steering?barrier=pb_1');
    expect(await screen.findByTestId('arm-barrier-confirm')).toBeInTheDocument();
  });

  it('Disarm asks one confirm, then posts the disarm once', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.click(await screen.findByTestId('barrier-disarm-pb_armed'));
    expect(calls.filter((c) => c.path.endsWith('/steer/disarm'))).toHaveLength(0);
    expect(screen.getByText(BARRIER_WORDS.disarmConfirm)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('barrier-disarm-confirm-pb_armed'));
    await waitFor(() =>
      expect(calls.filter((c) => c.method === 'POST' && c.path === '/api/probes/pb_armed/steer/disarm')).toHaveLength(1));
  });

  it('shows a comparison window with its end time in ET (5.7)', async () => {
    installBarrierFake({ status: status({
        scope: { ...status().scope, comparison: { label: 'eval-7', until: '2026-12-28T23:00:00Z' } },
      }) });
    renderSection();
    const banner = await screen.findByTestId('barrier-comparison');
    expect(banner).toHaveTextContent('“eval-7”');
    expect(banner).toHaveTextContent(formatET('2026-12-28T23:00:00Z'));
    expect(banner).toHaveTextContent(/ET\.$/);
  });

  it('refetches the status every 5 s', async () => {
    expect(BARRIER_REFETCH_MS).toBe(5000);
  });
});

describe('Captured steered text (FR-056.62)', () => {
  it('the toggle writes BARRIER_STEER_CAPTURE_PROBE_IDS with the barrier added', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.click(await screen.findByTestId('capture-toggle-pb_1'));
    await waitFor(() => {
      const puts = calls.filter((c) => c.method === 'PUT' && c.path === '/api/environment/BARRIER_STEER_CAPTURE_PROBE_IDS');
      expect(puts).toHaveLength(1);
      expect(puts[0].body).toEqual({ value: ['pb_1'] });
    });
  });

  it('a time box over 24 h is refused in the browser and writes nothing', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.change(await screen.findByTestId('capture-hours'), { target: { value: '25' } });
    fireEvent.click(screen.getByTestId('capture-start'));
    expect(screen.getByTestId('capture-problem')).toHaveTextContent(BARRIER_WORDS.captureTooLong);
    expect(calls.filter((c) => c.method === 'PUT')).toHaveLength(0);
  });

  it('a time box of 2 h writes UNTIL two hours ahead', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.change(await screen.findByTestId('capture-hours'), { target: { value: '2' } });
    const before = Date.now();
    fireEvent.click(screen.getByTestId('capture-start'));
    await waitFor(() => expect(calls.filter((c) => c.method === 'PUT')).toHaveLength(1));
    const put = calls.find((c) => c.method === 'PUT')!;
    expect(put.path).toBe('/api/environment/BARRIER_STEER_CAPTURE_UNTIL');
    const until = Date.parse((put.body as { value: string }).value);
    expect(until - before).toBeGreaterThanOrEqual(2 * 3600_000 - 1000);
    expect(until - before).toBeLessThanOrEqual(2 * 3600_000 + 5000);
  });

  it('shows the banner "Capturing user text until …" in ET while the time box is live, and not after', async () => {
    const future = new Date(Date.now() + 3600_000).toISOString();
    installBarrierFake({ captures: { captures: [], retention_days: 7, capture_active: { probe_ids: [], until: future } } });
    renderSection();
    expect(await screen.findByTestId('capture-banner')).toHaveTextContent(BARRIER_WORDS.captureBanner(formatET(future)));
  });

  it('no banner for an expired time box', async () => {
    const past = new Date(Date.now() - 3600_000).toISOString();
    installBarrierFake({ captures: { captures: [], retention_days: 7, capture_active: { probe_ids: [], until: past } } });
    renderSection();
    await screen.findByTestId('captured-steered-text');
    await screen.findByText(BARRIER_WORDS.noCaptures);
    expect(screen.queryByTestId('capture-banner')).toBeNull();
  });

  it('lists a capture with its violated positions marked', async () => {
    installBarrierFake({
      captures: {
        retention_days: 7,
        capture_active: { probe_ids: ['pb_armed'], until: null },
        captures: [{
          id: 9, probe_id: 'pb_armed', request_id: 'req_1', created_at: '2026-12-28T15:00:00Z', captured_under: 'barrier',
          layer: 12, alpha: 0.05, prompt: 'PROMPT-SENTINEL', reply: 'REPLY-SENTINEL', violated_positions: [-1, 2, 4],
          evaluated: 5, steered: 2,
        }],
      },
    });
    renderSection();
    const row = await screen.findByTestId('capture-row-9');
    expect(row).toHaveTextContent('PROMPT-SENTINEL');
    expect(row).toHaveTextContent('REPLY-SENTINEL');
    const marks = within(row).getAllByTestId('capture-position').map((m) => m.textContent);
    expect(marks).toEqual([BARRIER_WORDS.lastPromptPosition, '2', '4']);
    expect(within(row).getAllByTestId('capture-position')[1].tagName).toBe('MARK');
    expect(screen.getByTestId('capture-toggle-pb_armed')).toBeChecked();
  });

  it('the retention field writes the days', async () => {
    const { calls } = installBarrierFake();
    renderSection();
    fireEvent.change(await screen.findByTestId('capture-retention'), { target: { value: '3' } });
    fireEvent.click(screen.getByTestId('capture-retention-save'));
    await waitFor(() => {
      const put = calls.find((c) => c.method === 'PUT');
      expect(put?.path).toBe('/api/environment/BARRIER_STEER_CAPTURE_RETENTION_DAYS');
      expect(put?.body).toEqual({ value: 3 });
    });
  });
});
