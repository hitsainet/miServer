/**
 * ENH-014 PW1 FR-11: each behaviour's card MOUNTS its verdict panel, which reads that behaviour's verdict
 * (`GET /api/probes/behaviours/{key}/verdict`, one read per behaviour). The behaviours list is mocked at the API
 * module; the panel runs over the real `services/api` and a mocked `fetch`. Control U21 (the build record): the
 * panel removed from `BehaviourSets` left every other test green.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';

const api = { behaviours: vi.fn() };
vi.mock('@/services/api', async (importOriginal) => {
  const real = await importOriginal<typeof import('@/services/api')>();
  return { ...real, probesApi: { ...real.probesApi, ...api } };
});
const { BehaviourSets } = await import('../BehaviourSets');

const reads: string[] = [];
beforeEach(() => {
  reads.length = 0;
  api.behaviours.mockResolvedValue({ data: ['pii', 'stakes'].map((key) => ({
    key, imported: 1, armed: 1, armed_probe_ids: ['p'], versions: [{ version: 1, probe_ids: ['p'], imported: 1,
      armed: 1, missing_probe_ids: [] }], set: null, armed_before_unload: null, attached_rule_sets: [] })), next: null });
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    reads.push(url);
    return new Response(JSON.stringify({ success: true, error: null, data: { behaviour: 'x', attached: false,
      definition_sha256: null, serving: false, attach_report: null, attached_at: null, attached_by: null,
      history: [] } }), { status: 200, headers: { 'content-type': 'application/json' } });
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe('BehaviourSets mounts a verdict panel per behaviour', () => {
  it('each card has its panel, and each panel reads its own behaviour once', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><BehaviourSets /></QueryClientProvider>);
    expect(await screen.findByTestId('verdict-pii')).toBeInTheDocument();
    expect(screen.getByTestId('verdict-stakes')).toBeInTheDocument();
    await waitFor(() => expect(reads.sort()).toEqual([
      '/api/probes/behaviours/pii/verdict', '/api/probes/behaviours/stakes/verdict']));
  });
});
