/**
 * ENH-016 046 FR-046.28 (P8): the J-Lens page through the REAL page, hook (`useJLens`) and `services/jlens` over a
 * mocked `fetch`. Each of the seven write routes is asserted by method, path, body and call count, so removing a
 * caller, re-pointing it or changing what it sends goes red here (and in the backend parity guard through the
 * regenerated `ui-call-index.json`):
 *   POST   /api/jlens/lenses/import            the import dialog, one source per request
 *   POST   /api/jlens/lenses/{id}/mount        Mount, `{place_all}`
 *   POST   /api/jlens/lenses/{id}/unmount      Unmount, after the confirmation
 *   DELETE /api/jlens/lenses/{id}              Delete, after the confirmation
 *   POST   /api/jlens/lenses/{id}/override     Grant override, `{use_class, reason}`
 *   DELETE /api/jlens/lenses/{id}/override/{u} Revoke, after the confirmation
 *   POST   /api/jlens/readout                  Read
 * and the `jlens:changed` subscription refetches the list and the status.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

const handlers = new Map<string, Set<(data: unknown) => void>>();
vi.mock('@/services/socket', () => {
  const socketClient = {
    connect: vi.fn(),
    disconnect: vi.fn(),
    emit: vi.fn(),
    on: vi.fn((event: string, h: (data: unknown) => void) => {
      if (!handlers.has(event)) handlers.set(event, new Set());
      handlers.get(event)!.add(h);
    }),
    off: vi.fn((event: string, h: (data: unknown) => void) => handlers.get(event)?.delete(h)),
  };
  return { socketClient, default: socketClient };
});

import { CARD_UUID, OVERRIDE, lens, profile, readoutAnswer, statusLens } from '@/test/fixtures/jlens';
import type { JLensDetail, JLensProfileDetail, JLensStatusLens } from '@/types/jlens';

const { JLensPage } = await import('../JLensPage');

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let lenses: JLensDetail[] = [];
let statuses: JLensStatusLens[] = [];
let profiles: JLensProfileDetail[] = [];
let refusal: { status: number; code: string; message: string; details?: Record<string, unknown> } | null = null;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refusal = null;
  handlers.clear();
  const idle = lens();
  const mounted = lens({
    id: 'jl_mmmmmmmmmmmm', slug: 'llama-mounted', mounted: true,
    placed: { [CARD_UUID]: { layers: [26, 27, 28, 29], mb: 128.0 } },
  });
  lenses = [idle, mounted];
  profiles = [profile(), profile({ id: 'jp_bbbbbbbbbbbb', name: 'ablate-two', primitive: 'projective_ablation', layers: [2], active: true })];
  statuses = [statusLens(idle), statusLens(mounted, { overrides: { watch: OVERRIDE, intervene: null }, uses: ['watch:wl_1'] })];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (method !== 'GET' && refusal) {
      return json(refusal.status, { success: false, data: null,
        error: { code: refusal.code, message: refusal.message, details: refusal.details ?? {} } });
    }
    if (url.startsWith('/api/jlens/profiles')) {
      if (method === 'GET' && url === '/api/jlens/profiles') return ok(profiles);
      if (method === 'GET') return ok(profiles.find((p) => url.endsWith(p.id)));
      if (method === 'POST' && url === '/api/jlens/profiles/import') return ok(profile({ id: 'jp_new000000000' }));
      if (method === 'POST' && url.endsWith('/activate')) {
        return ok({ profile_id: profiles[0].id, active: true, layers: profiles[0].layers, primitive: 'coordinate_swap',
          lens_gate: 'go', ungated_override: false, override_approval_id: null, identity_check: 'pass',
          budget: { requested: 8, budget: 8, acknowledged: false }, claims: profiles[0].layers,
          direction_check: 'pass', applied_epoch: 3 });
      }
      if (method === 'POST' && url.endsWith('/deactivate')) {
        return ok({ profile_id: 'jp_bbbbbbbbbbbb', active: false, deactivated_reason: 'operator', released_layers: [2] });
      }
      if (method === 'DELETE') return ok({ deleted: 'jp_aaaaaaaaaaaa', deactivated: false });
      if (method === 'PATCH') return ok({ ...profiles[1], name: 'Cisco to Juniper' });
    }
    if (method === 'GET' && url === '/api/jlens/lenses') return ok({ lenses });
    if (method === 'GET' && url === '/api/jlens/status') {
      return ok({ served_identity: null, weights_may_change: false, lenses: statuses, watchlists: [], profiles: [] });
    }
    if (method === 'POST' && url === '/api/jlens/lenses/import') return ok(lens({ id: 'jl_new000000000', import_status: 'importing', slug: null }));
    if (method === 'POST' && url.endsWith('/mount')) return ok({ ...lenses[0], mounted: true });
    if (method === 'POST' && url.endsWith('/unmount')) return ok({ lens_id: 'jl_mmmmmmmmmmmm', uses_stopped: ['watch:wl_1'] });
    if (method === 'DELETE' && url.includes('/override/')) {
      return ok({ override: { ...OVERRIDE, ended_at: '2026-12-09T22:00:00Z', ended_reason: 'revoked' }, uses_stopped: ['watch:wl_1'], failures: [] });
    }
    if (method === 'POST' && url.endsWith('/override')) return ok({ ...OVERRIDE, use_class: 'intervene' });
    if (method === 'DELETE') return ok({ lens_id: 'jl_aaaaaaaaaaaa', lens_sha256: 'a'.repeat(64) });
    if (method === 'POST' && url === '/api/jlens/readout') return ok(readoutAnswer());
    return ok(null);
  }));
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <JLensPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const writes = () => sent.filter((s) => s.method !== 'GET');
const gets = (url: string) => sent.filter((s) => s.method === 'GET' && s.url === url).length;

describe('J-Lens page: each write route has its caller', () => {
  it('lists every lens, mounted with its placement and the help link', async () => {
    renderPage();
    expect(await screen.findByTestId('jlens-row-jl_aaaaaaaaaaaa')).toHaveTextContent('llama-ungated');
    expect(screen.getByTestId('jlens-mounted-jl_mmmmmmmmmmmm')).toHaveTextContent('mounted · 4 layers on 1 card');
    expect(screen.getByTestId('jlens-mounted-jl_aaaaaaaaaaaa')).toHaveTextContent('not mounted');
    expect(screen.getByTestId('help-link-jlens')).toHaveAttribute('href', '/help/jlens');
  });

  it('mounts the Hub documents panel (profiles and watchlists from the Hub)', async () => {
    renderPage();
    expect(await screen.findByTestId('jlens-hub-documents')).toBeTruthy();
  });

  it('Mount posts {place_all} once, with the toggle as set', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-place-all'));
    await user.click(screen.getByTestId('jlens-mount-jl_aaaaaaaaaaaa'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/lenses/jl_aaaaaaaaaaaa/mount', body: { place_all: true } });
  });

  it('a mount refusal stays with its code, its details and the next step', async () => {
    refusal = { status: 507, code: 'INSUFFICIENT_MEMORY', message: 'The card has no room for the lens layers.',
      details: { gpu_uuid: CARD_UUID, needed_mb: 128 } };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-mount-jl_aaaaaaaaaaaa'));
    const notice = await screen.findByTestId('jlens-refusal');
    expect(within(notice).getByTestId('jlens-refusal-code')).toHaveTextContent('INSUFFICIENT_MEMORY');
    expect(within(notice).getByTestId('jlens-refusal-details')).toHaveTextContent(CARD_UUID);
    expect(within(notice).getByTestId('jlens-refusal-next')).toHaveTextContent('Unmount another lens');
    expect(writes()).toHaveLength(1);
  });

  it('Unmount posts once after the confirmation, which names the uses it stops; cancelled sends nothing', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    const user = userEvent.setup();
    renderPage();
    const button = await screen.findByTestId('jlens-unmount-jl_mmmmmmmmmmmm');
    await user.click(button);
    expect(writes()).toHaveLength(0);
    expect(confirm.mock.calls[0][0]).toContain('watch:wl_1');
    await user.click(button);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/lenses/jl_mmmmmmmmmmmm/unmount', body: undefined });
  });

  it('Delete sends one DELETE after the confirmation; a mounted lens cannot be deleted from here', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByTestId('jlens-delete-jl_mmmmmmmmmmmm')).toBeDisabled();
    await user.click(screen.getByTestId('jlens-delete-jl_aaaaaaaaaaaa'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'DELETE', url: '/api/jlens/lenses/jl_aaaaaaaaaaaa', body: undefined });
  });

  it('the import dialog posts exactly one source: the Hub', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-import-open'));
    await user.type(screen.getByTestId('jlens-import-repo'), 'hitsainet/lenses');
    await user.type(screen.getByTestId('jlens-import-path-in-repo'), 'llama/ungated');
    await user.click(screen.getByTestId('jlens-import-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/lenses/import',
      body: { hub: { repo_id: 'hitsainet/lenses', path_in_repo: 'llama/ungated' } } });
  });

  it('the import dialog posts a server path, or a handoff document as parsed', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-import-open'));
    await user.click(screen.getByTestId('jlens-import-tab-local'));
    await user.type(screen.getByTestId('jlens-import-local-path'), '/data/jlens/x');
    await user.click(screen.getByTestId('jlens-import-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({ local_path: '/data/jlens/x' });

    await user.click(await screen.findByTestId('jlens-import-open'));
    await user.click(screen.getByTestId('jlens-import-tab-handoff'));
    await user.click(screen.getByTestId('jlens-import-handoff'));
    await user.paste('{"kind": "miworkbench.jlens-handoff/v1", "lens": {"slug": "x"}}');
    await user.click(screen.getByTestId('jlens-import-submit'));
    await waitFor(() => expect(writes()).toHaveLength(2));
    expect(writes()[1]).toEqual({ method: 'POST', url: '/api/jlens/lenses/import',
      body: { handoff: { kind: 'miworkbench.jlens-handoff/v1', lens: { slug: 'x' } } } });
  });

  it('an import refusal stays in the dialog with the input kept', async () => {
    refusal = { status: 400, code: 'JLENS_PATH_OUTSIDE_ROOT', message: 'The path is outside the J-Lens root.' };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-import-open'));
    await user.click(screen.getByTestId('jlens-import-tab-local'));
    await user.type(screen.getByTestId('jlens-import-local-path'), '/etc');
    await user.click(screen.getByTestId('jlens-import-submit'));
    expect(await screen.findByTestId('jlens-import-refusal-code')).toHaveTextContent('JLENS_PATH_OUTSIDE_ROOT');
    expect(screen.getByTestId('jlens-import-refusal-next')).toHaveTextContent('JLENS_ROOT');
    expect(screen.getByTestId('jlens-import-local-path')).toHaveValue('/etc');
  });

  it('Grant override posts {use_class, reason} once; Revoke sends one DELETE for that use class after the confirmation', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-details-jl_mmmmmmmmmmmm'));
    const drawer = await screen.findByTestId('jlens-detail');
    // watch has a standing override (Revoke); intervene is blocked (Grant).
    expect(within(drawer).getByTestId('jlens-override-watch')).toHaveAttribute('data-state', 'override');
    expect(within(drawer).getByTestId('jlens-override-watch-approval')).toHaveTextContent('apr_cccccccccccc');
    await user.type(within(drawer).getByTestId('jlens-override-intervene-reason-input'), 'bench test');
    await user.click(within(drawer).getByTestId('jlens-override-intervene-grant'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/lenses/jl_mmmmmmmmmmmm/override',
      body: { use_class: 'intervene', reason: 'bench test' } });
    await user.click(within(drawer).getByTestId('jlens-override-watch-revoke'));
    await waitFor(() => expect(writes()).toHaveLength(2));
    expect(writes()[1]).toEqual({ method: 'DELETE', url: '/api/jlens/lenses/jl_mmmmmmmmmmmm/override/watch', body: undefined });
  });

  it('Revoke names the use class it ends in the path (intervene, not only watch)', async () => {
    statuses[1] = { ...statuses[1], overrides: { watch: null, intervene: { ...OVERRIDE, use_class: 'intervene' } } };
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-details-jl_mmmmmmmmmmmm'));
    const drawer = await screen.findByTestId('jlens-detail');
    expect(within(drawer).getByTestId('jlens-override-watch')).toHaveAttribute('data-state', 'blocked');
    await user.click(within(drawer).getByTestId('jlens-override-intervene-revoke'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'DELETE', url: '/api/jlens/lenses/jl_mmmmmmmmmmmm/override/intervene', body: undefined });
  });

  it('Read posts the readout request once and draws the position × layer grid', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.type(await screen.findByTestId('jlens-readout-text'), 'Paris');
    await user.clear(screen.getByTestId('jlens-readout-layers'));
    await user.type(screen.getByTestId('jlens-readout-layers'), '26, 27');
    await user.click(screen.getByTestId('jlens-readout-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/readout', body: {
      lens_id: 'jl_mmmmmmmmmmmm', top_n: 8, types: ['jacobian', 'logit'], text: 'Paris', add_special_tokens: true,
      layers: [26, 27] } });
    const cell = await screen.findByTestId('jlens-cell-jacobian-1-26');
    expect(cell).toHaveTextContent('"France"');
    expect(cell).toHaveAttribute('title', '"France" 0.610\n"city" 0.100');
    expect(screen.getByTestId('jlens-cell-logit-1-27')).toHaveTextContent('" is"');
  });
});

describe('J-Lens page: the jlens:changed subscription', () => {
  it('subscribes while mounted, refetches the list and the status on the event, and unsubscribes', async () => {
    const { unmount } = renderPage();
    await screen.findByTestId('jlens-row-jl_aaaaaaaaaaaa');
    await waitFor(() => expect(gets('/api/jlens/status')).toBe(1));
    expect(handlers.get('jlens:changed')?.size).toBe(1);
    const before = gets('/api/jlens/lenses');
    await act(async () => {
      for (const h of handlers.get('jlens:changed') ?? []) h({ lens_id: 'jl_aaaaaaaaaaaa', mounted: true, stale: false });
    });
    await waitFor(() => expect(gets('/api/jlens/lenses')).toBe(before + 1));
    await waitFor(() => expect(gets('/api/jlens/status')).toBe(2));
    unmount();
    expect(handlers.get('jlens:changed')?.size ?? 0).toBe(0);
  });
});

describe('J-Lens page: each intervention-profile write route has its caller (048 FR-048.20, FR-048.23)', () => {
  const profileWrites = () => writes().filter((w) => w.url.startsWith('/api/jlens/profiles'));

  it('lists the profiles from GET /api/jlens/profiles', async () => {
    renderPage();
    expect(await screen.findByTestId('jlens-profile-row-jp_aaaaaaaaaaaa')).toHaveTextContent('swap-paris-rome');
    expect(screen.getByTestId('jlens-profile-row-jp_bbbbbbbbbbbb')).toHaveTextContent('projective ablation');
    expect(gets('/api/jlens/profiles')).toBeGreaterThanOrEqual(1);
  });

  it('Import posts the pasted document as the body, once', async () => {
    const doc = { kind: 'miworkbench.jlens-intervention-profile/v1', profile_id: 'swap-x' };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-profile-import-open'));
    await user.click(screen.getByTestId('jlens-profile-import-text'));
    await user.paste(JSON.stringify(doc));
    await user.click(screen.getByTestId('jlens-profile-import-submit'));
    await waitFor(() => expect(profileWrites()).toHaveLength(1));
    expect(profileWrites()[0]).toEqual({ method: 'POST', url: '/api/jlens/profiles/import', body: doc });
  });

  it('Activate posts {acknowledge_layer_budget, reason} once, through the dialog', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-profile-activate-jp_aaaaaaaaaaaa'));
    await user.type(await screen.findByTestId('jlens-activate-reason'), 'swap demo');
    await user.click(screen.getByTestId('jlens-activate-submit'));
    await waitFor(() => expect(profileWrites()).toHaveLength(1));
    expect(profileWrites()[0]).toEqual({
      method: 'POST', url: '/api/jlens/profiles/jp_aaaaaaaaaaaa/activate',
      body: { acknowledge_layer_budget: false, reason: 'swap demo' },
    });
  });

  it('Deactivate posts once with no body', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-profile-deactivate-jp_bbbbbbbbbbbb'));
    await waitFor(() => expect(profileWrites()).toHaveLength(1));
    expect(profileWrites()[0]).toEqual({ method: 'POST', url: '/api/jlens/profiles/jp_bbbbbbbbbbbb/deactivate', body: undefined });
  });

  it('Rename sends PATCH {name} once, trimmed (G1, 2026-12-19)', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-profile-details-jp_bbbbbbbbbbbb'));
    await user.click(await screen.findByTestId('jlens-profile-rename'));
    const input = screen.getByTestId('jlens-profile-rename-input');
    await user.clear(input);
    await user.type(input, '  Cisco to Juniper  ');
    await user.click(screen.getByTestId('jlens-profile-rename-save'));
    await waitFor(() => expect(profileWrites()).toHaveLength(1));
    expect(profileWrites()[0]).toEqual({ method: 'PATCH', url: '/api/jlens/profiles/jp_bbbbbbbbbbbb', body: { name: 'Cisco to Juniper' } });
  });

  it('Delete sends DELETE once after the confirmation; cancelled sends nothing', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    const user = userEvent.setup();
    renderPage();
    const button = await screen.findByTestId('jlens-profile-delete-jp_aaaaaaaaaaaa');
    await user.click(button);
    expect(profileWrites()).toHaveLength(0);
    await user.click(button);
    await waitFor(() => expect(profileWrites()).toHaveLength(1));
    expect(profileWrites()[0]).toEqual({ method: 'DELETE', url: '/api/jlens/profiles/jp_aaaaaaaaaaaa', body: undefined });
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it('an activation contention refusal names the incumbent in the dialog', async () => {
    refusal = { status: 409, code: 'JLENS_LAYER_CONTENTION', message: 'Layers [24] are already held.',
      details: { contended_layers: [24], incumbent: { kind: 'circuit', id: 'c_7', name: 'refusal-circuit' },
        all_incumbents: [{ kind: 'circuit', id: 'c_7', name: 'refusal-circuit', layers: [24] }], overridable: false } };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('jlens-profile-activate-jp_aaaaaaaaaaaa'));
    await user.click(await screen.findByTestId('jlens-activate-submit'));
    expect(await screen.findByTestId('jlens-incumbent-c_7')).toHaveTextContent('circuit refusal-circuit (c_7)');
    expect(profileWrites()).toHaveLength(1);
  });
});
