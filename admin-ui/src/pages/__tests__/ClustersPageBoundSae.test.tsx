/**
 * The Clusters page's Edit control (name, description, bound SAE), wired end to end (train S-5, operator decision UI-MCP-PARITY).
 *
 * Real page, real hooks, real `services/api` over a mocked `fetch`: the card's Edit button opens the
 * Edit dialog, an edit is saved as exactly ONE `PATCH /api/profiles/{id}` with only the changed keys (payload and count),
 * and the refused activation that follows (the late-bind 422, decision LATE-BIND-SWAP-READING) stays on the card.
 *
 * MUTATION CONTROLS (miServer 0xcc/reviews/train_s5_2026-11-30.md): `onEdit` removed from the page; `update` back to
 * PUT; every field always sent; `name` dropped from the body; the refusal capture removed.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { sae } from '@/test/fixtures/sae';

vi.mock('@components/clusters/sensing', () => ({ SensingPanel: () => null }));

const { ClustersPage } = await import('../ClustersPage');

const X_HASH = '9c5fc68747daa509cc183f6908b16ca5d36980b50995f5a4a69dec468ccea02a';
const Y_HASH = 'd593076a7f1e4c2b9a8d7e6f5a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b';

const CLUSTER = {
  id: 'prof_c1', name: 'GPU3 016 L13 supernode A', description: null, model_id: 'm', sae_id: 'sae_x', layer: 13,
  is_active: false, intensity: 1, sensing_enabled: false, member_count: 2, members: [], display_token: null,
  bound: true, warnings: [], hub_ref: null, intensity_range: [0, 2], budget_b: null, formula_id: null,
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
};

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
/** S-5 review: the next activations' answers, in order (`refuse` is the late-bind 422; default: refuse), and whether
 *  the cluster list reports the cluster active. */
let activations: ('refuse' | 'ok')[] = [];
let listedActive = false;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

function handler(url: string, init?: RequestInit): Response {
  const method = init?.method ?? 'GET';
  sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
  const ok = (data: unknown) => json(200, { success: true, data, error: null });
  if (method === 'GET' && url === '/api/clusters') {
    return ok({ clusters: [{ ...CLUSTER, is_active: listedActive }], active_cluster_id: listedActive ? CLUSTER.id : null });
  }
  if (method === 'GET' && url === '/api/saes') {
    return ok({ saes: [sae('sae_x', 13), sae('sae_y', 12)], total: 2,
      attachment: { is_attached: true, sae_id: 'sae_y', layer: 12, memory_usage_mb: 64, steering_enabled: false,
        monitoring_enabled: false } });
  }
  if (method === 'GET' && url === '/api/saes/attachments') {
    return ok({ is_attached: true, count: 1, entries: [{ sae_id: 'sae_y', layer: 12, memory_usage_mb: 64,
      steering_enabled: false, monitoring_enabled: false, steering_apply_count: 0 }],
      total_memory_usage_mb: 64, vram_envelope_mb: 2048, vram_warning: false });
  }
  if (method === 'PATCH' && url === '/api/profiles/prof_c1') {
    return ok({ id: 'prof_c1', name: CLUSTER.name, sae_id: 'sae_y', layer: 12, steering: {}, is_active: false,
      source_kind: 'cluster', intensity: 1, sensing_enabled: false, created_at: CLUSTER.created_at,
      updated_at: CLUSTER.updated_at });
  }
  if (method === 'POST' && url === '/api/clusters/prof_c1/activate' && (activations.shift() ?? 'refuse') === 'ok') {
    return ok({ profile_id: 'prof_c1', applied_steering: true, feature_count: 2 });
  }
  if (method === 'POST' && url === '/api/clusters/prof_c1/activate') {
    return json(422, { success: false, data: null, error: {
      code: 'VALIDATION_ERROR',
      message: `Cluster '${CLUSTER.name}' was built on SAE weights sha256 ${X_HASH.slice(0, 12)}…; the attached SAE's `
        + `weights are ${Y_HASH.slice(0, 12)}…: a different SAE of the same shape.`,
      details: { declared_weights_sha256: X_HASH, attached_weights_sha256: Y_HASH, attached_sae_id: 'sae_y',
        import_sae_id: 'sae_x', import_weights_sha256: X_HASH },
    } });
  }
  return json(404, { success: false, data: null, error: { code: 'NOT_FOUND', message: `${method} ${url}` } });
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ClustersPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  sent = [];
  activations = [];
  listedActive = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => handler(url, init)));
});
afterEach(() => vi.unstubAllGlobals());

const writes = () => sent.filter((s) => s.method !== 'GET');

async function openEdit(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole('button', { name: `Edit cluster ${CLUSTER.name}` }));
  const dialog = within(screen.getByTestId('bound-sae-picker'));
  await waitFor(() =>
    expect((dialog.getByTestId('bound-sae-select') as HTMLSelectElement).options.length).toBe(3));
  return dialog;
}

describe('Clusters page: edit a cluster (name, description, bound SAE)', () => {
  it('a changed name and SAE send ONE PATCH with exactly those keys; the refused activation stays on the card', async () => {
    const user = userEvent.setup();
    renderPage();
    const dialog = await openEdit(user);
    expect(dialog.getByTestId('bound-sae-current')).toHaveTextContent('Bound to SAE sae_x at layer 13');
    expect(dialog.getByTestId('bound-sae-notice')).toHaveTextContent(/judges that activation against the weights/);
    expect(screen.getByTestId('cluster-edit-steering-note')).toHaveTextContent(/cannot be edited here/);

    const name = screen.getByTestId('cluster-edit-name');
    await user.clear(name);
    await user.type(name, 'supernode A, on L12');
    await user.selectOptions(dialog.getByTestId('bound-sae-select'), 'sae_y');
    expect(dialog.getByTestId('bound-sae-layer')).toHaveValue(12); // where Y is attached
    await user.click(screen.getByTestId('cluster-edit-save'));

    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()).toEqual([{ method: 'PATCH', url: '/api/profiles/prof_c1',
      body: { name: 'supernode A, on L12', sae_id: 'sae_y', layer: 12 } }]);
    await waitFor(() => expect(screen.queryByTestId('bound-sae-picker')).not.toBeInTheDocument());

    await user.click(screen.getByRole('button', { name: /Activate/ }));
    const alert = await screen.findByTestId('activation-refusal');
    expect(alert).toHaveTextContent('Activation refused (VALIDATION_ERROR)');
    expect(alert).toHaveTextContent(`${X_HASH.slice(0, 12)}…`);
    expect(alert).toHaveTextContent(`${Y_HASH.slice(0, 12)}…`);
    // S-5 review: the message carries both short hashes, so the two lines above passed with the details panel gone.
    // The previous bind is in the details only. MUTATION CONTROL (M-CP4): the page's capture of `details` removed.
    expect(alert).toHaveTextContent('Bound before');
    expect(alert).toHaveTextContent('sae_x');
    expect(writes().map((w) => `${w.method} ${w.url}`)).toEqual([
      'PATCH /api/profiles/prof_c1', 'POST /api/clusters/prof_c1/activate']);
  });

  it('a changed name alone sends only the name', async () => {
    const user = userEvent.setup();
    renderPage();
    await openEdit(user);
    await user.type(screen.getByTestId('cluster-edit-name'), ' (2)');
    await user.click(screen.getByTestId('cluster-edit-save'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({ name: `${CLUSTER.name} (2)` });
  });

  it('an unchanged edit cannot be saved, and nothing is sent', async () => {
    const user = userEvent.setup();
    renderPage();
    await openEdit(user);
    expect(screen.getByTestId('cluster-edit-save')).toBeDisabled();
    await user.click(screen.getByTestId('cluster-edit-save'));
    expect(writes()).toEqual([]);
  });

  // ── S-5 review: the refusal panel must not go stale ──────────────────────────────────────────────────────────

  async function refuseOnce(user: ReturnType<typeof userEvent.setup>) {
    await user.click(await screen.findByRole('button', { name: /Activate/ }));
    return screen.findByTestId('activation-refusal');
  }

  // MUTATION CONTROL (M-CP1): `clearRefusal(id)` after a successful activation removed.
  it('a later successful activation clears the refusal', async () => {
    activations = ['refuse', 'ok'];
    const user = userEvent.setup();
    renderPage();
    await refuseOnce(user);
    await user.click(screen.getByRole('button', { name: /Activate/ }));
    await waitFor(() => expect(screen.queryByTestId('activation-refusal')).not.toBeInTheDocument());
    expect(writes().map((w) => w.url)).toEqual(['/api/clusters/prof_c1/activate', '/api/clusters/prof_c1/activate']);
  });

  // MUTATION CONTROL (M-CP2): `clearRefusal(editing.id)` after a re-bind removed.
  it('re-binding the SAE clears the refusal; a name-only edit keeps it', async () => {
    const user = userEvent.setup();
    renderPage();
    await refuseOnce(user);
    await openEdit(user);
    await user.type(screen.getByTestId('cluster-edit-name'), ' (2)');
    await user.click(screen.getByTestId('cluster-edit-save'));
    await waitFor(() => expect(screen.queryByTestId('bound-sae-picker')).not.toBeInTheDocument());
    expect(screen.getByTestId('activation-refusal')).toBeInTheDocument();
    const dialog = await openEdit(user);
    await user.selectOptions(dialog.getByTestId('bound-sae-select'), 'sae_y');
    await user.click(screen.getByTestId('cluster-edit-save'));
    await waitFor(() => expect(screen.queryByTestId('bound-sae-picker')).not.toBeInTheDocument());
    expect(screen.queryByTestId('activation-refusal')).not.toBeInTheDocument();
  });

  // The cluster activated elsewhere (the MCP server, the profiles route, another tab): once the list says it is
  // active, the old refusal is not shown. A name-only edit refetches the list without clearing the refusal itself.
  // MUTATION CONTROL (M-CP3): the page's `c.is_active ? null :` guard removed.
  it('an active cluster shows no refusal, even one this page recorded', async () => {
    const user = userEvent.setup();
    renderPage();
    await refuseOnce(user);
    listedActive = true;
    await openEdit(user);
    await user.type(screen.getByTestId('cluster-edit-name'), ' (2)');
    await user.click(screen.getByTestId('cluster-edit-save'));
    await waitFor(() => expect(screen.queryByTestId('activation-refusal')).not.toBeInTheDocument());
    await waitFor(() => expect(sent.filter((s) => s.method === 'GET' && s.url === '/api/clusters').length).toBeGreaterThan(1));
  });

  // MUTATION CONTROL (M-CE1): the description diff line removed from the dialog.
  it('a changed description is sent, alone', async () => {
    const user = userEvent.setup();
    renderPage();
    await openEdit(user);
    await user.type(screen.getByTestId('cluster-edit-description'), 'fear, layer 13');
    await user.click(screen.getByTestId('cluster-edit-save'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({ description: 'fear, layer 13' });
  });
});
