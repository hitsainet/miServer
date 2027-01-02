/**
 * 055: the weights upload. The file is the PUT body, unread and unwrapped; a file of the wrong size
 * sends nothing; every refusal code reads as its sentence; a head too large links to Settings.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ProbeWeightsUpload } from '../ProbeWeightsUpload';
import { FakeUpload, fileOfSize, installFakeUpload, refusal } from '@/test/fakeUpload';
import { PROBE_HEAD_REFUSALS } from '@/utils/probeHeadRefusals';

function renderUpload(onUploaded = vi.fn(), headBytes = 1234) {
  const client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ProbeWeightsUpload probe={{ id: 'pr_m', name: 'mlp-probe', head_bytes: headBytes }} onUploaded={onUploaded} />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return onUploaded;
}

function choose(file: File) {
  fireEvent.change(screen.getByTestId('probe-weights-input'), { target: { files: [file] } });
}

describe('ProbeWeightsUpload', () => {
  beforeEach(() => installFakeUpload());

  it('PUTs the selected file itself as the body, once, to the probe weights route', async () => {
    FakeUpload.answer = { status: 200, body: { success: true, data: { id: 'pr_m', head_state: 'ready' } } };
    const onUploaded = renderUpload();
    const file = fileOfSize(1234);
    choose(file);
    await waitFor(() => expect(onUploaded).toHaveBeenCalledTimes(1));
    expect(FakeUpload.requests).toHaveLength(1);
    const [req] = FakeUpload.requests;
    expect(req.method).toBe('PUT');
    expect(req.url).toBe('/api/probes/pr_m/weights');
    expect(req.headers['Content-Type']).toBe('application/octet-stream');
    expect(req.body).toBe(file);
    expect(onUploaded).toHaveBeenCalledWith(expect.objectContaining({ head_state: 'ready' }));
  });

  it('055 debt: shows the share of bytes sent as the browser reports it, and clears it when done', async () => {
    FakeUpload.hold = true;
    FakeUpload.answer = { status: 200, body: { success: true, data: { id: 'pr_m', head_state: 'ready' } } };
    const onUploaded = renderUpload();
    choose(fileOfSize(1234));
    await waitFor(() => expect(FakeUpload.requests).toHaveLength(1));
    // Before the first report the bar is indeterminate and no share is shown.
    expect(screen.getByTestId('probe-weights-progress')).not.toHaveAttribute('value');
    expect(screen.queryByTestId('probe-weights-percent')).toBeNull();
    act(() => FakeUpload.progress(617));
    expect(screen.getByTestId('probe-weights-percent')).toHaveTextContent('50% — 617 of 1,234 bytes sent');
    expect(screen.getByTestId('probe-weights-progress')).toHaveAttribute('value', '617');
    expect(screen.getByTestId('probe-weights-progress')).toHaveAttribute('max', '1234');
    act(() => FakeUpload.finish());
    await waitFor(() => expect(onUploaded).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId('probe-weights-progress')).toBeNull();
    expect(screen.queryByTestId('probe-weights-percent')).toBeNull();
    // The upload went through XMLHttpRequest (the only way to see progress), never fetch.
    expect(FakeUpload.requests.map((r) => r.method)).toEqual(['PUT']);
  });

  it('055 debt: a connection lost part way says so and does not call the upload done', async () => {
    FakeUpload.hold = true;
    const onUploaded = renderUpload();
    choose(fileOfSize(1234));
    await waitFor(() => expect(FakeUpload.requests).toHaveLength(1));
    act(() => FakeUpload.progress(100));
    act(() => FakeUpload.fail());
    expect(await screen.findByTestId('probe-head-refusal')).toHaveAttribute('data-code', 'NETWORK_ERROR');
    expect(screen.getByTestId('probe-head-refusal')).toHaveTextContent(/connection to miServer was lost/);
    expect(screen.queryByTestId('probe-weights-progress')).toBeNull();
    expect(onUploaded).not.toHaveBeenCalled();
    // Trying again starts with no share shown: the last attempt's 100 bytes are not carried over.
    choose(fileOfSize(1234));
    await waitFor(() => expect(FakeUpload.requests).toHaveLength(2));
    expect(screen.getByTestId('probe-weights-progress')).not.toHaveAttribute('value');
    expect(screen.queryByTestId('probe-weights-percent')).toBeNull();
  });

  it('sends nothing when the file is not the declared size, and says so', async () => {
    const onUploaded = renderUpload();
    choose(fileOfSize(1233));
    expect(await screen.findByTestId('probe-head-refusal')).toHaveAttribute('data-code', 'PROBE_HEAD_SIZE_MISMATCH');
    expect(screen.getByTestId('probe-head-refusal')).toHaveTextContent(/1,233 bytes.*1,234.*Nothing was sent/);
    expect(FakeUpload.requests).toHaveLength(0);
    expect(onUploaded).not.toHaveBeenCalled();
  });

  // The codes 055's FTDD names for import and upload. Iterating the map alone would pass with an
  // entry dropped; this list is the spec's, so a missing sentence fails here.
  const CODES = [
    'PROBE_ARCHITECTURE_UNSUPPORTED', 'PROBE_ARCHITECTURE_CAPABILITY_MISMATCH', 'PROBE_HEAD_TENSOR_MISMATCH',
    'PROBE_HEAD_SIZE_MISMATCH', 'PROBE_HEAD_TOO_LARGE', 'PROBE_HEAD_SHA_MISMATCH', 'PROBE_HEAD_NOT_READY',
    'PROBE_HEAD_NOT_EXPECTED', 'PROBE_HEAD_CEILING_UNKNOWN', 'INSUFFICIENT_STORAGE', 'PAYLOAD_TOO_LARGE',
  ];
  it('has a sentence for every refusal code 055 names', () => {
    expect(Object.keys(PROBE_HEAD_REFUSALS).sort()).toEqual([...CODES].sort());
  });

  it.each(Object.entries(PROBE_HEAD_REFUSALS))('reads refusal %s as its sentence', async (code, sentence) => {
    FakeUpload.answer = refusal(code);
    renderUpload();
    choose(fileOfSize(1234));
    const shown = await screen.findByTestId('probe-head-refusal-sentence');
    expect(shown).toHaveTextContent(sentence);
    expect(screen.getByTestId('probe-head-refusal')).toHaveTextContent(`refused: ${code}`);
  });

  it('links a head too large to the PROBE_HEAD_MAX_BYTES Settings row, saying agents ask through an approval', async () => {
    FakeUpload.answer = refusal('PROBE_HEAD_TOO_LARGE');
    renderUpload();
    choose(fileOfSize(1234));
    const link = await screen.findByTestId('probe-head-setting-link');
    expect(link).toHaveAttribute('href', '/settings#env-row-PROBE_HEAD_MAX_BYTES');
    expect(screen.getByTestId('probe-head-refusal')).toHaveTextContent(/agents request a change through an approval/);
  });

  it('shows no Settings link for a refusal the setting does not fix', async () => {
    FakeUpload.answer = refusal('PROBE_HEAD_SHA_MISMATCH');
    renderUpload();
    choose(fileOfSize(1234));
    await screen.findByTestId('probe-head-refusal');
    expect(screen.queryByTestId('probe-head-setting-link')).toBeNull();
  });
});
