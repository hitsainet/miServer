/**
 * Hub profiles (2026-12-18): the panel through the REAL `services/jlens` over a mocked `fetch`. Its two routes are
 * asserted by method, URL, body and call count, so removing a caller or changing what it sends goes red here (and in
 * the backend parity guard through the regenerated `ui-call-index.json`):
 *   GET  /api/jlens/hub-documents?repo_id&path_in_repo[&revision]   Read index
 *   POST /api/jlens/hub-documents/import                           Import, pinned to the commit the index was read at
 * A refusal is shown in place with its code.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { HubDocumentsPanel } from '../HubDocumentsPanel';

const COMMIT = 'c'.repeat(40);
type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let refuseImport: { status: number; code: string } | null = null;

const INDEX = {
  repo_id: 'owner/lenses', path_in_repo: 'llama/jlens/set', revision: COMMIT, lens_sha256: 'a'.repeat(64),
  lens_held: false, lens_id: null,
  documents: [{ file: 'profiles/pr_1.json', kind: 'profile', id: 'pr_1', name: null, sha256: 'b'.repeat(64),
    lens_sha256: 'a'.repeat(64), handoff_id: 'ho_1' }],
};

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refuseImport = null;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    if (method === 'GET') return json(200, { success: true, data: INDEX, error: null });
    if (refuseImport) {
      return json(refuseImport.status, { success: false, data: null,
        error: { code: refuseImport.code, message: 'refused', details: {} } });
    }
    return json(200, { success: true, error: null, data: { kind: 'profile', file: 'profiles/pr_1.json',
      sha256: 'b'.repeat(64), revision: COMMIT, lens_id: 'jl_1', profile_id: 'jp_new', watchlist_id: null } });
  }));
});

function renderPanel() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><HubDocumentsPanel /></QueryClientProvider>);
}

async function readIndex() {
  const user = userEvent.setup();
  renderPanel();
  await user.type(screen.getByTestId('jlens-hub-repo'), 'owner/lenses');
  await user.type(screen.getByTestId('jlens-hub-path'), 'llama/jlens/set');
  await user.type(screen.getByTestId('jlens-hub-revision'), 'v1');
  await user.click(screen.getByTestId('jlens-hub-read'));
  await screen.findByTestId('jlens-hub-index');
  return user;
}

describe('HubDocumentsPanel', () => {
  it('reads the index, then imports one file pinned to the commit read', async () => {
    const user = await readIndex();
    expect(screen.getByTestId('jlens-hub-lens-missing')).toBeTruthy();
    await user.click(screen.getByTestId('jlens-hub-import-profiles/pr_1.json'));
    await screen.findByTestId('jlens-hub-imported-profiles/pr_1.json');
    expect(sent).toEqual([
      { method: 'GET', url: '/api/jlens/hub-documents?repo_id=owner%2Flenses&path_in_repo=llama%2Fjlens%2Fset&revision=v1',
        body: undefined },
      { method: 'POST', url: '/api/jlens/hub-documents/import',
        body: { repo_id: 'owner/lenses', path_in_repo: 'llama/jlens/set', revision: COMMIT,
          file: 'profiles/pr_1.json' } },
    ]);
  });

  it('shows a refusal in place with its code', async () => {
    refuseImport = { status: 409, code: 'JLENS_HUB_LENS_NOT_HELD' };
    const user = await readIndex();
    await user.click(screen.getByTestId('jlens-hub-import-profiles/pr_1.json'));
    await waitFor(() => expect(screen.getByTestId('jlens-hub-refusal-code').textContent).toBe(
      'JLENS_HUB_LENS_NOT_HELD'));
    expect(sent.filter((s) => s.method === 'POST')).toHaveLength(1);
  });
});
