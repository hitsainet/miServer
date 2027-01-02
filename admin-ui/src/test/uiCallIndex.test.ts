/**
 * The admin UI call index (ENH-014 PW0 FR-6, FR-7; Q-A1 (a), Q-A3 (a); train PW1-S-b).
 *
 * `parity/ui-call-index.json` lists every HTTP call the MOUNTED admin UI makes. The backend parity guard
 * (the backend's `test_ui_mcp_parity*` files) reads the committed file and needs no Node. This test,
 * and the frontend job's drift step, keep it current: it regenerates the index from source and requires the committed
 * bytes (FR-7). Regenerate with `node scripts/parity/ui-call-index.mjs` from `admin-ui/`.
 *
 * The fixtures under `scripts/parity/fixtures/` hold one case per call style this app uses: the `request` wrapper
 * through an api table, a hook's returned actions (only the one a page names counts; a mutation named only by its
 * `isPending` or `error` does not), a finite-union path part (`circuitSensingApi.setEnabled`'s shape), `requestPage`,
 * `requestJson` with a full `/v1` path, a direct `fetch` with a body, socket.io's connection and a literal `emit`, a
 * dead component, an api member nothing calls, and a free-string URL (unresolved).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildIndex, INDEX_PATH, serialise, FRONTEND_ROOT } from '../../scripts/parity/ui-call-index.mjs';

const FIXTURES = path.join(FRONTEND_ROOT, 'scripts', 'parity', 'fixtures');
const BASIC = ['main.tsx', 'App.tsx', 'services/api.ts', 'services/socket.ts', 'hooks/useThings.ts',
  'components/Mounted.tsx', 'components/Dead.tsx'].map((f) => `src/${f}`);

describe('the admin UI call index', () => {
  it('is the generator output, byte for byte (FR-7)', () => {
    const committed = readFileSync(INDEX_PATH, 'utf8');
    const fresh = serialise(buildIndex());
    expect(fresh === committed, 'parity/ui-call-index.json is stale: run node scripts/parity/ui-call-index.mjs').toBe(true);
  }, 180_000);

  it('is the same bytes twice (deterministic)', () => {
    expect(serialise(buildIndex())).toBe(serialise(buildIndex()));
  }, 180_000);

  describe('on the call-style fixtures', () => {
    const index = buildIndex({ root: path.join(FIXTURES, 'basic'), files: BASIC });
    const mounted = index.entries.map((e) => `${e.method} ${e.path}`);
    const unmounted = index.unmounted.map((e) => `${e.method} ${e.path}`);

    it('reads the three wrappers, a finite union, a direct fetch, with their bodies', () => {
      expect(mounted.sort()).toEqual([
        'DELETE /v1/files/{}',
        'GET /api/things',
        'POST /api/things/{}/archive',
        'POST /api/things/{}/disable',
        'POST /api/things/{}/enable',
        'POST /api/things/{}/label',
        'POST /api/widgets/{}/save',
      ]);
      expect(index.entries.find((e) => e.path.endsWith('/archive'))?.body_keys).toEqual(['reason']);
      expect(index.entries.find((e) => e.path.endsWith('/save'))?.body_keys).toEqual(['colour']);
      expect(index.unresolved).toEqual([]);
    });

    it('does not count a dead component, an api member nothing calls, or a hook action no page names', () => {
      // `POST /api/things/{}/purge` is defined by `useThings` and named by nothing (train PW1-S-b, control G1: the hook
      // was the container, so every action it defined counted once any page called it).
      // ENH-016 046 P8 debt 1: naming only a mutation's `isPending` or `error` sends nothing. `purge` is reached only
      // through `isPurging: purge.isPending`, and `useRemoveThing()`'s result only through `remove.isPending` and
      // `remove.error`; both stay unmounted, while `label`, reached through `label.mutate`, is mounted.
      expect(unmounted.sort()).toEqual([
        'DELETE /api/things/{}', 'POST /api/dead/preview', 'POST /api/things/{}/purge', 'POST /api/things/{}/remove',
      ]);
    });

    it('lists the socket.io connection and a literal event', () => {
      expect(index.sockets.map((s) => `${s.event} ${s.mounted}`)).toEqual(['(connect) true', 'system:join true']);
    });

    it('gives the chain from the entry module to the call site', () => {
      const archive = index.entries.find((e) => e.path.endsWith('/archive'));
      expect(archive?.chain).toEqual(['src/main.tsx', 'src/App.tsx#App', 'src/services/api.ts#thingsApi.archive']);
    });
  });

  it('reports a free-string URL as unresolved, never as a call (fail closed)', () => {
    const index = buildIndex({ root: path.join(FIXTURES, 'unresolved'), files: ['src/main.tsx'], wrappers: {} });
    expect(index.entries).toEqual([]);
    expect(index.unresolved.map((u) => u.reason)).toEqual(['the base of the URL is not a literal']);
  });
});
