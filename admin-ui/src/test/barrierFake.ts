/**
 * 056 (ENH-019): a fake miServer behind `fetch` for the barrier steering UI tests. It answers the barrier
 * routes, `GET /api/probes` and `PUT|DELETE /api/environment/{key}` from in-memory state and records every
 * call (method, path, body) so a test asserts the payload and the call count. The answers come from
 * `fixtures/barrierSteering.json`, which the server's own tests check against its schemas.
 */
import { vi } from 'vitest';

import fixture from './fixtures/barrierSteering.json';

import type {
  BarrierSteerCaptures,
  BarrierSteeringStatus,
  BarrierSteerPreview,
} from '@/types/barrierSteering';
import type { Probe } from '@/types/probe';

export interface Call {
  method: string;
  path: string;
  body: unknown;
}

export const ARM_FACTS: Record<string, unknown> = fixture.preview.facts;

export function status(over: Partial<BarrierSteeringStatus> = {}): BarrierSteeringStatus {
  return { ...structuredClone(fixture.status), ...over };
}

export function probe(id: string, name: string, arch = 'barrier_mlp'): Probe {
  return { id, name, layer: 12, architecture_type: arch } as unknown as Probe;
}

function json(data: unknown, status = 200, error: unknown = null): Response {
  return new Response(JSON.stringify({ success: error === null, data, error }), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

export interface BarrierFakeState {
  status: BarrierSteeringStatus;
  probes: Probe[];
  preview: (alpha: string | null) => { status: number; data?: BarrierSteerPreview; error?: unknown };
  captures: BarrierSteerCaptures;
}

export function installBarrierFake(over: Partial<BarrierFakeState> = {}) {
  const state: BarrierFakeState = {
    status: status(),
    probes: [probe('pb_armed', 'armed-barrier'), probe('pb_1', 'harm-barrier'), probe('pb_lin', 'linear-probe', 'linear')],
    preview: () => ({ status: 200, data: { probe_id: 'pb_1', facts: ARM_FACTS, refusal: null, confirm_token: 'ct_1' } }),
    captures: { captures: [], retention_days: 7, capture_active: { probe_ids: [], until: null } },
    ...over,
  };
  const calls: Call[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    const method = (init.method ?? 'GET').toUpperCase();
    const body = typeof init.body === 'string' ? JSON.parse(init.body) : init.body;
    calls.push({ method, path: url.pathname + url.search, body });
    const p = url.pathname;
    if (p === '/api/probes/steering' && method === 'GET') return json(state.status);
    if (p === '/api/probes/steering/captures' && method === 'GET') return json(state.captures);
    if (p === '/api/probes' && method === 'GET') return json(state.probes);
    const pv = p.match(/^\/api\/probes\/([^/]+)\/steer\/preview$/);
    if (pv && method === 'GET') {
      const r = state.preview(url.searchParams.get('alpha'));
      return r.error ? json(null, r.status, r.error) : json(r.data, r.status);
    }
    if (/^\/api\/probes\/[^/]+\/steer$/.test(p) && method === 'POST') return json({ probe_id: 'pb_1', changed: true, state: 'armed' });
    const dis = p.match(/^\/api\/probes\/([^/]+)\/steer\/disarm$/);
    if (dis && method === 'POST') return json({ probe_id: dis[1], changed: true, state: 'disarmed' });
    const env = p.match(/^\/api\/environment\/([^/]+)$/);
    if (env && (method === 'PUT' || method === 'DELETE')) return json({ key: env[1] });
    return new Promise<Response>(() => {});
  });
  vi.stubGlobal('fetch', fetchMock);
  return { state, calls, fetchMock };
}
