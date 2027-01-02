/**
 * `probesApi.list` reads EVERY page of `GET /api/probes` (pre-existing defect found 2026-12-29 with the probe type
 * filter: it read the first page only, so past 200 probes the Probe Monitors filters counted a part of the catalogue).
 */

import { afterEach, describe, expect, it, vi } from 'vitest';

import { probesApi } from '../api';

afterEach(() => vi.unstubAllGlobals());

describe('probesApi.list', () => {
  it('follows meta.next until it is null, keeping the armed filter', async () => {
    const pages: Record<string, { data: unknown[]; next: string | null }> = {
      '': { data: [{ id: 'a' }, { id: 'b' }], next: 'c1' },
      c1: { data: [{ id: 'c' }], next: null },
    };
    const urls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: string) => {
      urls.push(input);
      const url = new URL(input, 'http://test');
      const page = pages[url.searchParams.get('cursor') ?? ''];
      return new Response(JSON.stringify({ success: true, data: page.data, meta: { next: page.next } }), {
        status: 200, headers: { 'content-type': 'application/json' },
      });
    }));
    const probes = await probesApi.list({ armed: true });
    expect(probes.map((p) => p.id)).toEqual(['a', 'b', 'c']);
    expect(urls).toEqual(['/api/probes?armed=true', '/api/probes?armed=true&cursor=c1']);
  });
});
