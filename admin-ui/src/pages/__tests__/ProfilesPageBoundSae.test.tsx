/**
 * The Profiles page: a manual profile's bound SAE is edited end to end (train S-5).
 *
 * Real page, hooks and `services/api` over a mocked `fetch`. Before S-5 the page read `GET /api/profiles`'s list
 * object as the array (it showed no profile), and the edit was a PUT the route answers 405, so this journey could
 * not happen at all. Payload and count of the PATCH are asserted.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { sae } from '@/test/fixtures/sae';
import { useServerStore } from '@/stores/serverStore';

const { ProfilesPage } = await import('../ProfilesPage');

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ProfilesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const PROFILE = {
  id: 'prof_m1', name: 'formal', description: null, model_id: null, sae_id: 'sae_x', layer: 13,
  steering: { '5': 2.0 }, is_active: false, source_kind: 'manual', intensity: 1, sensing_enabled: false,
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
};

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
/** Where `GET /api/saes/attachments` says SAEs are attached (a test may set it). */
let attachedEntries: { sae_id: string; layer: number }[] = [];

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

function handler(url: string, init?: RequestInit): Response {
  const method = init?.method ?? 'GET';
  sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
  const ok = (data: unknown) => json(200, { success: true, data, error: null });
  if (method === 'GET' && url === '/api/profiles') return ok({ profiles: [PROFILE], total: 1, active_profile_id: null });
  if (method === 'GET' && url === '/api/saes') {
    return ok({ saes: [sae('sae_x', 13), sae('sae_y', 12)], total: 2,
      attachment: { is_attached: false, sae_id: null, layer: null, memory_usage_mb: null, steering_enabled: false,
        monitoring_enabled: false } });
  }
  if (method === 'GET' && url === '/api/saes/attachments') {
    return ok({ is_attached: attachedEntries.length > 0, count: attachedEntries.length,
      entries: attachedEntries.map((e) => ({ ...e, memory_usage_mb: 64, steering_enabled: false, monitoring_enabled: false,
        steering_apply_count: 0 })),
      total_memory_usage_mb: null, vram_envelope_mb: null, vram_warning: false });
  }
  if (method === 'PATCH' && url === '/api/profiles/prof_m1') return ok({ ...PROFILE, sae_id: 'sae_y', layer: 12 });
  if (method === 'POST' && url === '/api/profiles') return ok({ ...PROFILE, id: 'prof_new', name: 'new one' });
  if (method === 'POST' && url === '/api/profiles/save-current') {
    return ok({ ...PROFILE, id: 'prof_new', name: 'new one', sae_id: 'sae_y', layer: 12 });
  }
  return json(404, { success: false, data: null, error: { code: 'NOT_FOUND', message: `${method} ${url}` } });
}

beforeEach(() => {
  sent = [];
  attachedEntries = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => handler(url, init)));
});
afterEach(() => vi.unstubAllGlobals());

describe('Profiles page: edit the bound SAE', () => {
  it('lists the profile with its SAE, and an edit sends ONE PATCH with sae_id and layer', async () => {
    const user = userEvent.setup();
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <ProfilesPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(await screen.findByTestId('profile-bound-sae')).toHaveTextContent('SAE sae_x · L13');
    await user.click(screen.getByRole('button', { name: 'Edit profile formal' }));
    const form = within(screen.getByTestId('bound-sae-picker'));
    await waitFor(() => expect((form.getByTestId('bound-sae-select') as HTMLSelectElement).options.length).toBe(3));
    await user.selectOptions(form.getByTestId('bound-sae-select'), 'sae_y');
    await user.click(screen.getByRole('button', { name: /Save Changes/ }));
    await waitFor(() => expect(sent.filter((s) => s.method !== 'GET')).toHaveLength(1));
    expect(sent.filter((s) => s.method !== 'GET')).toEqual([
      { method: 'PATCH', url: '/api/profiles/prof_m1', body: { name: 'formal', sae_id: 'sae_y', layer: 12 } }]);
  });

  // S-5 review (the builder's debt 2): "Save current steering configuration" sent the page's features as `steering` to
  // `POST /api/profiles`, which records no SAE and no layer, so the profile bound nothing. It goes to save-current now,
  // which copies the live values and records the attached SAE and its layer. MUTATION CONTROL (M-PP1): the page's
  // `onSaveCurrent` prop removed (back to the create).
  it('New Profile with the current steering is ONE POST to save-current, with the name', async () => {
    const user = userEvent.setup();
    const before = useServerStore.getState().steering;
    useServerStore.setState({ steering: { ...before, enabled: true,
      features: [{ index: 5, strength: 2 }, { index: 12, strength: -1.5 }] } });
    try {
      renderPage();
      await screen.findByTestId('profile-bound-sae');
      await user.click(screen.getByRole('button', { name: /New Profile/ }));
      await user.type(screen.getByPlaceholderText('e.g., Formal Writing'), 'new one');
      await user.click(screen.getByRole('button', { name: /Create Profile/ }));
      await waitFor(() => expect(sent.filter((s) => s.method !== 'GET')).toHaveLength(1));
      expect(sent.filter((s) => s.method !== 'GET')).toEqual([
        { method: 'POST', url: '/api/profiles/save-current', body: { name: 'new one' } }]);
    } finally {
      useServerStore.setState({ steering: before });
    }
  });

  // S-5 review (the builder's debt 1): the list read `profile.features`, which miServer never sends (it sends
  // `steering`), so every profile showed 0 features. MUTATION CONTROL (M-PL1): the count read from `features` again.
  it('counts and shows the features from the steering miServer sends', async () => {
    renderPage();
    await screen.findByTestId('profile-bound-sae');
    expect(screen.getByText('1 feature')).toBeInTheDocument();
    expect(screen.getByText('#5: +2')).toBeInTheDocument();
  });

  // S-5 review: the page's `attachedSaes` prop survived removal (the fixture attached nothing, and the trained layer
  // gave the same answer). Y attached at 7, trained for 12: the layer must default to where it is attached.
  // MUTATION CONTROL (M-PP2): `attachedSaes={attached}` removed from the page.
  it('the layer defaults to where the chosen SAE is attached, read from miServer', async () => {
    attachedEntries = [{ sae_id: 'sae_y', layer: 7 }];
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId('profile-bound-sae');
    await user.click(screen.getByRole('button', { name: 'Edit profile formal' }));
    const form = within(screen.getByTestId('bound-sae-picker'));
    await waitFor(() => expect((form.getByTestId('bound-sae-select') as HTMLSelectElement).options.length).toBe(3));
    await waitFor(() => expect(sent.some((s) => s.url === '/api/saes/attachments')).toBe(true));
    await user.selectOptions(form.getByTestId('bound-sae-select'), 'sae_y');
    expect(form.getByTestId('bound-sae-layer')).toHaveValue(7);
    await user.click(screen.getByRole('button', { name: /Save Changes/ }));
    await waitFor(() => expect(sent.filter((s) => s.method !== 'GET')).toHaveLength(1));
    expect(sent.filter((s) => s.method !== 'GET')[0].body).toEqual({ name: 'formal', sae_id: 'sae_y', layer: 7 });
  });
});
