/**
 * ENH-014 PW1 FR-2 and FR-3 (train PW1-S): the profile edit form's steering editor and model select, on the real
 * Profiles page, hooks and `services/api` over a mocked `fetch`. Exactly ONE PATCH per save; `steering` is sent only
 * when it changed and then as the WHOLE map; `model_id` only when it changed, as the HF repository id, and "" for
 * None (miServer stores an empty model id as none). A cluster row shows no steering editor.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useServerStore } from '@/stores/serverStore';
import { ProfileForm } from '@components/profiles/ProfileForm';

const { ProfilesPage } = await import('../ProfilesPage');

let profile: Record<string, unknown> = {};
const BASE = {
  id: 'prof_m1', name: 'formal', description: null, model_id: null, sae_id: 'sae_x', layer: 13,
  steering: { '5': 2.0, '9': -1.0 }, is_active: false, source_kind: 'manual', intensity: 1, sensing_enabled: false,
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
};
const MODELS = [{ id: 1, name: 'Llama', repo_id: 'meta-llama/Llama-3.1-8B-Instruct', status: 'ready' }];
type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  profile = { ...BASE };
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (method === 'GET' && url === '/api/profiles') return ok({ profiles: [profile], total: 1, active_profile_id: null });
    if (method === 'GET' && url === '/api/models') return ok(MODELS);
    if (method === 'GET' && url === '/api/saes') {
      return ok({ saes: [], total: 0, attachment: { is_attached: false, sae_id: null, layer: null } });
    }
    if (method === 'GET' && url === '/api/saes/attachments') return ok({ is_attached: false, count: 0, entries: [] });
    if (method === 'PATCH') return ok({ ...profile, ...(sent.at(-1)?.body as object) });
    return json(404, { success: false, data: null, error: { code: 'NOT_FOUND', message: url } });
  }));
});
afterEach(() => vi.unstubAllGlobals());

async function openEdit() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ProfilesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  const user = userEvent.setup();
  await user.click(await screen.findByRole('button', { name: 'Edit profile formal' }));
  await screen.findByTestId('steering-editor');
  return user;
}

const patches = () => sent.filter((s) => s.method === 'PATCH');

async function save(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: /Save Changes/ }));
  await waitFor(() => expect(patches()).toHaveLength(1));
  return patches()[0];
}

describe('Profile edit: steering', () => {
  it('a changed value sends ONE PATCH whose steering is the whole edited map', async () => {
    const user = await openEdit();
    const value = screen.getByLabelText('Value of feature 5');
    await user.clear(value);
    await user.type(value, '3.5');
    const sentPatch = await save(user);
    expect(sentPatch).toEqual({ method: 'PATCH', url: '/api/profiles/prof_m1',
      body: { name: 'formal', steering: { '5': 3.5, '9': -1 } } });
  });

  it('an unchanged form sends no steering and no model_id', async () => {
    const user = await openEdit();
    expect((await save(user)).body).toEqual({ name: 'formal' });
  });

  it('removing and adding features sends the new map', async () => {
    const user = await openEdit();
    await user.click(screen.getByLabelText('Remove feature 9'));
    await user.type(screen.getByLabelText('New feature number'), '42');
    await user.type(screen.getByLabelText('New feature value'), '-7');
    await user.click(screen.getByRole('button', { name: 'Add' }));
    expect((await save(user)).body).toEqual({ name: 'formal', steering: { '5': 2, '42': -7 } });
  });

  it('"Replace with the current steering" copies the live values; nothing is sent until Save', async () => {
    const before = useServerStore.getState().steering;
    useServerStore.setState({ steering: { ...before, enabled: true, features: [{ index: 12, strength: 4 }] } });
    try {
      const user = await openEdit();
      await user.click(screen.getByRole('button', { name: 'Replace with the current steering' }));
      expect(patches()).toHaveLength(0);
      expect((await save(user)).body).toEqual({ name: 'formal', steering: { '12': 4 } });
    } finally {
      useServerStore.setState({ steering: before });
    }
  });

  it('a value outside [-300, 300] is refused before sending (ENH-018 049)', async () => {
    const user = await openEdit();
    const value = screen.getByLabelText('Value of feature 5');
    await user.clear(value);
    await user.type(value, '301');
    await user.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(await screen.findByText('Each value must be between -300 and 300')).toBeInTheDocument();
    expect(patches()).toHaveLength(0);
  });
});

describe('Profile edit: model', () => {
  it("choosing a model sends its HF repository id once", async () => {
    const user = await openEdit();
    await user.selectOptions(screen.getByLabelText('Model it was made for'), 'meta-llama/Llama-3.1-8B-Instruct');
    expect((await save(user)).body).toEqual({ name: 'formal', model_id: 'meta-llama/Llama-3.1-8B-Instruct' });
  });

  it('choosing None sends "" (the clear form)', async () => {
    profile = { ...BASE, model_id: 'meta-llama/Llama-3.1-8B-Instruct' };
    const user = await openEdit();
    await user.selectOptions(screen.getByLabelText('Model it was made for'), '');
    expect((await save(user)).body).toEqual({ name: 'formal', model_id: '' });
  });
});

describe('Profile edit: a cluster', () => {
  it('shows no steering editor and says why', () => {
    render(<ProfileForm isOpen onClose={() => {}} onSubmit={() => {}}
      profile={{ ...BASE, source_kind: 'cluster', features: [] } as never} />);
    expect(screen.queryByTestId('steering-editor')).toBeNull();
    expect(screen.getByTestId('cluster-steering-note')).toBeInTheDocument();
  });
});
