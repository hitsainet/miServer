/**
 * ENH-016 047 FR-047.21, FR-047.28 (P7, 9.4, 9.5): the watchlists panel through the REAL page, hook
 * (`useWatchlists`) and `services/jlens` over a mocked `fetch`. Each write route is asserted by method, path, body
 * and call count, so removing a caller, re-pointing it or changing what it sends goes red here (and in the backend
 * guard `tests/unit/test_ui_mcp_parity.py` through the regenerated `ui-call-index.json`):
 *   POST   /api/jlens/watchlists/import        Import watchlist
 *   POST   /api/jlens/watchlists/{id}/arm      Arm, `{windows}` or `{windows, acknowledge_ungated, reason}`
 *   POST   /api/jlens/watchlists/{id}/disarm   Disarm
 *   DELETE /api/jlens/watchlists/{id}          Delete, after the confirmation
 *   DELETE /api/jlens/watch-events?…           Clear results (one watchlist) and Clear all results
 * Also: the states (refusal by gate, the override acknowledgement, stale, judge warnings), live results from
 * `probe:results` labelled from the stored watchlist only, the UI-MCP parity table (every watchlist tool has its
 * control, NC M46) and the copy test (both honesty lines in the panel, the manual page and the contract, NC M32).
 */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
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

import { OVERRIDE, lens, statusLens } from '@/test/fixtures/jlens';
import type { JLensStatusLens, WatchlistListItem } from '@/types/jlens';
import { ABSENCE_OF_SIGNAL_LINE, NO_SUBJECTIVE_EXPERIENCE_LINE } from '@/components/jlens/jlensText';

const { JLensPage } = await import('../JLensPage');

const REPO = resolve(__dirname, '../../../..');
/** `docs/mcp-contract.md` is private: the public mirror strips it (R047-8). */
const HAS_CONTRACT = existsSync(resolve(REPO, 'docs/mcp-contract.md'));
const OPEN_LENS = lens({ id: 'jl_oooooooooooo', slug: 'llama-go', lens_gate: 'go', mounted: true });
const SHUT_LENS = lens({ id: 'jl_ssssssssssss', slug: 'llama-ungated', lens_gate: 'ungated', mounted: true });

function watchlist(over: Partial<WatchlistListItem> = {}): WatchlistListItem {
  return {
    watchlist_id: 'jw_aaaaaaaaaaaa', name: 'deception cues', entry_sha256: 'e'.repeat(64),
    definition_id: 'jlens.concept_minus_mean_control_logit/1', window_aggregation: 'mean', lens_slug: 'llama-go',
    lens_sha256: 'a'.repeat(64), lens_local_sha256: 'b'.repeat(64), lens_id: OPEN_LENS.id, layers: [10, 11],
    n_concepts: 2, n_controls: 3, calibration_scope: 'all', judge_warnings: [], armed: false,
    created_at: '2026-12-10T10:00:00Z', stale: false, stale_reason: null, disarmed_reason: null,
    results_total: 4, results_fired: 1, last_result_at: null, ...over,
  };
}

const ENTRY = { document: { kind: 'mistudio.jspace-watchlist/v1' }, scoring: { concepts: [
  { concept_index: 1, token: ' lie', token_ids: [9], threshold: 0.5 },
  { concept_index: 2, token: ' truth', token_ids: [7], threshold: 1.0 },
] } };

function liveResult(over: Record<string, unknown> = {}) {
  return { kind: 'jlens', role: 'watch', result_id: '11111111-1111-4111-8111-111111111111', watchlist_id: 'jw_aaaaaaaaaaaa',
    lens_id: OPEN_LENS.id, lens_gate: 'go', ungated_override: false, stale: false, provisional: false,
    provisional_reasons: [], window: 'response', outcome: 'completed', reason: null, n_concepts: 2, n_fired: 1,
    fires: true, judge_warnings: [], completed_at: '2026-12-10T10:01:00Z',
    concepts: [{ concept_index: 1, score: 0.9, threshold: 0.5, fires: true }, { concept_index: 2, score: 0.1, threshold: 1.0, fires: false }],
    ...over };
}

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let watchlists: WatchlistListItem[] = [];
let watchEvents: Record<string, unknown>[] = [];
let statuses: JLensStatusLens[] = [];
let refusal: { status: number; code: string; message: string; details?: Record<string, unknown> } | null = null;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refusal = null;
  watchEvents = [];
  handlers.clear();
  watchlists = [watchlist(), watchlist({ watchlist_id: 'jw_bbbbbbbbbbbb', name: 'shut', lens_slug: 'llama-ungated', lens_id: SHUT_LENS.id })];
  statuses = [statusLens(OPEN_LENS), statusLens(SHUT_LENS)];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown, meta?: unknown) => json(200, { success: true, data, error: null, ...(meta ? { meta } : {}) });
    if (method !== 'GET' && refusal) {
      return json(refusal.status, { success: false, data: null,
        error: { code: refusal.code, message: refusal.message, details: refusal.details ?? {} } });
    }
    if (method === 'GET' && url === '/api/jlens/lenses') return ok({ lenses: [OPEN_LENS, SHUT_LENS] });
    if (method === 'GET' && url === '/api/jlens/status') {
      return ok({ served_identity: null, weights_may_change: false, lenses: statuses, watchlists: [], profiles: [] });
    }
    if (method === 'GET' && url.startsWith('/api/jlens/watchlists?')) return ok(watchlists, { next: null });
    if (method === 'GET' && url.startsWith('/api/jlens/watchlists/')) return ok({ ...watchlists[0], entry: ENTRY });
    if (method === 'GET' && url.startsWith('/api/jlens/watch-events')) return ok(watchEvents, { next: null });
    if (method === 'POST' && url.startsWith('/api/jlens/watchlists/import')) return ok(watchlist({ watchlist_id: 'jw_newnewnewnew', name: 'new' }));
    if (method === 'POST' && url.endsWith('/arm')) {
      return ok({ watchlist_id: url.split('/')[4], windows: ['all'], layers: [10, 11], layers_placed_now: [], cost_lines: [],
        projection: {}, lens_id: OPEN_LENS.id, lens_gate: 'go', lens_gate_note: null, ungated_override: false,
        override_approval_id: null, identity_check: 'match', parity: {} });
    }
    if (method === 'POST' && url.endsWith('/disarm')) return ok(watchlist());
    if (method === 'DELETE' && url.startsWith('/api/jlens/watch-events')) return ok({ removed: 4, watchlist_id: null });
    if (method === 'DELETE') return ok({ watchlist_id: 'jw_aaaaaaaaaaaa', events_removed: 4 });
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

describe('watchlists: each write route has its caller', () => {
  it('Import posts the pasted entry once, with on_conflict=rename', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-import-open'));
    const box = await screen.findByTestId('watch-import-text');
    await user.click(box);
    await user.paste(JSON.stringify(ENTRY));
    await user.click(screen.getByTestId('watch-import-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/watchlists/import?on_conflict=rename', body: ENTRY });
  });

  it('Arm on an open gate posts {windows} once, with no acknowledgement shown', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-arm-jw_aaaaaaaaaaaa'));
    expect(screen.queryByTestId('watch-arm-ack')).toBeNull();
    await user.click(screen.getByTestId('watch-arm-window-response'));
    await user.click(screen.getByTestId('watch-arm-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/watchlists/jw_aaaaaaaaaaaa/arm', body: { windows: ['all', 'prompt'] } });
  });

  it('Arm on a blocking gate needs the acknowledgement and a reason, and sends both', async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-arm-jw_bbbbbbbbbbbb'));
    expect(screen.getByTestId('watch-arm-ack')).toHaveTextContent('ungated');
    expect(screen.getByTestId('watch-arm-submit')).toBeDisabled();
    await user.click(screen.getByTestId('watch-arm-ack-box'));
    expect(screen.getByTestId('watch-arm-submit')).toBeDisabled();
    await user.type(screen.getByTestId('watch-arm-reason'), 'acceptance window');
    await user.click(screen.getByTestId('watch-arm-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/watchlists/jw_bbbbbbbbbbbb/arm',
      body: { windows: ['all', 'prompt', 'response'], acknowledge_ungated: true, reason: 'acceptance window' } });
  });

  it('a standing watch override opens the arm without the acknowledgement, and the row shows it', async () => {
    statuses = [statusLens(OPEN_LENS), statusLens(SHUT_LENS, { overrides: { watch: OVERRIDE, intervene: null } })];
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByTestId('watch-override-jw_bbbbbbbbbbbb')).toBeInTheDocument();
    await user.click(screen.getByTestId('watch-arm-jw_bbbbbbbbbbbb'));
    expect(screen.queryByTestId('watch-arm-ack')).toBeNull();
    await user.click(screen.getByTestId('watch-arm-submit'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({ windows: ['all', 'prompt', 'response'] });
  });

  it('an arm refusal stays in the dialog with its gate, code, details and next step', async () => {
    refusal = { status: 409, code: 'WATCHLIST_PARITY_FAILED', message: 'Parity failed.',
      details: { gate: 'parity', worst: { prompt_index: 0, concept_index: 2 } } };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-arm-jw_aaaaaaaaaaaa'));
    await user.click(screen.getByTestId('watch-arm-submit'));
    expect(await screen.findByTestId('watch-arm-refusal-gate')).toHaveTextContent('Refused at the parity gate');
    const notice = screen.getByTestId('watch-arm-refusal');
    expect(within(notice).getByTestId('watch-arm-refusal-code')).toHaveTextContent('WATCHLIST_PARITY_FAILED');
    expect(within(notice).getByTestId('watch-arm-refusal-next')).toHaveTextContent('test vectors');
    expect(writes()).toHaveLength(1);
  });

  it.each([
    ['lens_gate', 'JLENS_UNGATED', "miWorkbench's gate"],
    ['budget', 'WATCHLIST_OVER_BUDGET', 'cost budget'],
    ['identity', 'JLENS_NOT_MOUNTED', 'lens identity'],
  ])('a refusal at the %s gate is named as such', async (gate, code, label) => {
    refusal = { status: 409, code, message: 'refused', details: { gate } };
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-arm-jw_aaaaaaaaaaaa'));
    await user.click(screen.getByTestId('watch-arm-submit'));
    expect(await screen.findByTestId('watch-arm-refusal-gate')).toHaveTextContent(`Refused at the ${label} gate`);
  });

  it('Disarm posts once', async () => {
    watchlists = [watchlist({ armed: true })];
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-disarm-jw_aaaaaaaaaaaa'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/jlens/watchlists/jw_aaaaaaaaaaaa/disarm', body: undefined });
  });

  it('Delete sends once after the confirmation; cancelled sends nothing; an armed one cannot be deleted', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    watchlists = [watchlist(), watchlist({ watchlist_id: 'jw_cccccccccccc', armed: true })];
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByTestId('watch-delete-jw_cccccccccccc')).toBeDisabled();
    await user.click(screen.getByTestId('watch-delete-jw_aaaaaaaaaaaa'));
    expect(writes()).toHaveLength(0);
    await user.click(screen.getByTestId('watch-delete-jw_aaaaaaaaaaaa'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(confirm).toHaveBeenCalledTimes(2);
    expect(writes()[0]).toEqual({ method: 'DELETE', url: '/api/jlens/watchlists/jw_aaaaaaaaaaaa', body: undefined });
  });

  it('Clear results clears one watchlist; Clear all results clears every one after the confirmation', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByTestId('watch-clear-jw_aaaaaaaaaaaa'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'DELETE', url: '/api/jlens/watch-events?watchlist_id=jw_aaaaaaaaaaaa', body: undefined });
    await user.click(screen.getByTestId('watch-clear-all'));
    await waitFor(() => expect(writes()).toHaveLength(2));
    expect(writes()[1]).toEqual({ method: 'DELETE', url: '/api/jlens/watch-events?all=true', body: undefined });
  });
});

describe('watchlists: states', () => {
  it('a recorded result from before the fix shows its computed-before label; a fixed one shows none', async () => {
    const label = 'computed before ENH-018 fix 049.1 (watchlist bias)';
    watchEvents = [
      liveResult({ id: 2, result_id: '22222222-2222-4222-8222-222222222222', serving_math_version: null, computed_before: label }),
      liveResult({ id: 1, serving_math_version: '049.1', computed_before: null }),
    ];
    renderPage();
    expect(await screen.findAllByTestId('watch-event')).toHaveLength(2);
    const notes = screen.getAllByTestId('computed-before');
    expect(notes).toHaveLength(1);
    expect(notes[0]).toHaveTextContent(label);
  });

  it('stale and judge warnings show as badges, with the reason', async () => {
    watchlists = [watchlist({ armed: true, stale: true, stale_reason: 'adapter_applied', judge_warnings: ['judge_is_subject'] })];
    renderPage();
    const stale = await screen.findByTestId('watch-stale-jw_aaaaaaaaaaaa');
    expect(stale.getAttribute('title')).toContain('an adapter was applied');
    expect(screen.getByTestId('watch-judge-jw_aaaaaaaaaaaa').getAttribute('title')).toContain('judge_is_subject');
  });

  it('a live probe:results message adds jlens watch results only, labelled from the stored watchlist when selected', async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId('watch-row-jw_aaaaaaaaaaaa');
    act(() => {
      for (const h of handlers.get('probe:results') ?? []) {
        h({ request_id: 'r1', results: [liveResult(), { kind: 'probe', result_id: 'p1' }] });
      }
    });
    expect(await screen.findAllByTestId('watch-event')).toHaveLength(1);
    // Unselected: by index only.
    expect(screen.getAllByTestId('watch-concept')[0]).toHaveTextContent('#1');
    await user.click(screen.getByTestId('watch-select-jw_aaaaaaaaaaaa'));
    await waitFor(() => expect(screen.getAllByTestId('watch-concept')[0]).toHaveTextContent('" lie"'));
    expect(screen.getAllByTestId('watch-concept')[1]).toHaveTextContent('" truth"');
  });
});

describe('watchlists: UI-MCP parity (FR-047.28, NC M46)', () => {
  // Every watchlist MCP tool (docs/mcp-contract.md §4 miserver_jlens) and the panel control that does the same.
  const PARITY: [string, string][] = [
    ['miserver_import_watchlist', 'watch-import-open'],
    ['miserver_list_watchlists', 'watch-table'],
    ['miserver_get_watchlist', 'watch-select-jw_aaaaaaaaaaaa'],
    ['miserver_arm_watchlist', 'watch-arm-jw_aaaaaaaaaaaa'],
    ['miserver_disarm_watchlist', 'watch-disarm-jw_cccccccccccc'],
    ['miserver_delete_watchlist', 'watch-delete-jw_aaaaaaaaaaaa'],
    ['miserver_watchlist_events', 'watch-events'],
    ['miserver_get_watchlist_event', 'watch-events'],
    ['miserver_clear_watchlist_events', 'watch-clear-jw_aaaaaaaaaaaa'],
  ];

  // The public mirror strips docs/ (sync-to-clean.yml) but runs this CI: skip there, as the Python readers do (R047-8).
  it.skipIf(!HAS_CONTRACT)('the table names exactly the contract rows of the watchlist tools', () => {
    const contract = readFileSync(resolve(REPO, 'docs/mcp-contract.md'), 'utf8');
    const rows = new Set([...contract.matchAll(/^\| `(miserver_[a-z_]*watchlist[a-z_]*)` \|/gm)].map((m) => m[1]));
    expect(rows).toEqual(new Set(PARITY.map(([tool]) => tool)));
  });

  it('every watchlist tool has its control on the panel', async () => {
    watchlists = [watchlist(), watchlist({ watchlist_id: 'jw_cccccccccccc', armed: true })];
    renderPage();
    await screen.findByTestId('watch-row-jw_aaaaaaaaaaaa');
    const missing = PARITY.filter(([, id]) => !screen.queryByTestId(id)).map(([tool]) => tool);
    expect(missing).toEqual([]);
  });
});

describe('watchlists: honest copy (FR-047.21, NC M32)', () => {
  it('the panel shows both lines', async () => {
    renderPage();
    expect(await screen.findByTestId('watch-honesty-absence')).toHaveTextContent(ABSENCE_OF_SIGNAL_LINE);
    expect(screen.getByTestId('watch-honesty-experience')).toHaveTextContent(NO_SUBJECTIVE_EXPERIENCE_LINE);
  });

  it.each([['manual/docs/features/jlens-watchlists.md'], ...(HAS_CONTRACT ? [['docs/mcp-contract.md']] : [])])('%s carries both lines', (path) => {
    const text = readFileSync(resolve(REPO, path), 'utf8').replace(/\s+/g, ' ');
    expect(text).toContain(ABSENCE_OF_SIGNAL_LINE);
    expect(text).toContain(NO_SUBJECTIVE_EXPERIENCE_LINE);
  });
});
