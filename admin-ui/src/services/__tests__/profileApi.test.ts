/**
 * `profileApi` (train S-5): the requests the Profiles and Clusters pages send.
 *
 * Three pre-existing defects, fixed with the bound-SAE control that needs them:
 * - `update` sent PUT, and the route is `@router.patch`: every edit was answered 405;
 * - `list` returned the `{profiles, total, active_profile_id}` object as if it were the array, so the page
 *   read nothing;
 * - `activate` sent no body, and the route declares one (`ActivateProfileRequest`): refused 422;
 * - `create` sent `features` (and the Steering page `save_current`), fields the create route does not take, so every
 *   profile saved with no steering. It sends `steering` now; "Save as Profile" uses `POST /api/profiles/save-current`.
 *
 * MUTATION CONTROLS (train_s5_2026-11-30.md): update back to PUT; the list unwrap reverted.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';

import { profileApi } from '../api';

function stubFetch(data: unknown) {
  const fetchMock = vi.fn(async () =>
    new Response(JSON.stringify({ success: true, data, error: null }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    }),
  );
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function sent(fetchMock: ReturnType<typeof stubFetch>, i = 0) {
  const [url, init] = fetchMock.mock.calls[i] as unknown as [string, RequestInit];
  return { url, method: init?.method ?? 'GET', body: init?.body ? JSON.parse(init.body as string) : undefined };
}

const PROFILE = {
  id: 'prof_1', name: 'p', sae_id: 'sae_y', layer: 12, steering: {}, is_active: false,
  source_kind: 'cluster', intensity: 1, sensing_enabled: false,
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
};

describe('profileApi', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('update is ONE PATCH to the profile with exactly the body', async () => {
    const fetchMock = stubFetch(PROFILE);
    await profileApi.update('prof_1', { sae_id: 'sae_y', layer: 12 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(sent(fetchMock)).toEqual({ url: '/api/profiles/prof_1', method: 'PATCH', body: { sae_id: 'sae_y', layer: 12 } });
  });

  it('list unwraps the profiles out of the list object', async () => {
    stubFetch({ profiles: [PROFILE], total: 1, active_profile_id: null });
    const profiles = await profileApi.list();
    expect(Array.isArray(profiles)).toBe(true);
    expect(profiles.map((p) => p.id)).toEqual(['prof_1']);
  });

  it('activate sends the body the route declares', async () => {
    const fetchMock = stubFetch({ profile_id: 'prof_1', applied_steering: true, feature_count: 3 });
    const out = await profileApi.activate('prof_1');
    expect(sent(fetchMock)).toEqual({ url: '/api/profiles/prof_1/activate', method: 'POST', body: { apply_steering: true } });
    expect(out.feature_count).toBe(3);
  });

  it('create sends the steering map the route takes, and no features', async () => {
    const fetchMock = stubFetch(PROFILE);
    await profileApi.create({ name: 'p', steering: { 5: 2, 12: -1.5 } });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const { url, method, body } = sent(fetchMock);
    expect({ url, method }).toEqual({ url: '/api/profiles', method: 'POST' });
    expect(body).toEqual({ name: 'p', steering: { '5': 2, '12': -1.5 } });
    expect(body).not.toHaveProperty('features');
  });

  it('saveCurrent posts the name and description to save-current', async () => {
    const fetchMock = stubFetch(PROFILE);
    await profileApi.saveCurrent({ name: 'p', description: 'd' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(sent(fetchMock)).toEqual({ url: '/api/profiles/save-current', method: 'POST', body: { name: 'p', description: 'd' } });
  });
});
