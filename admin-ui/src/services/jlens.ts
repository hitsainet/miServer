/**
 * J-Lens API client (ENH-016 046, FR-046.28): every `/api/jlens` route, through the shared `request` helper (the
 * envelope and `ApiError` semantics of `services/circuits.ts`). 047 and 048 add their routes here.
 *
 * The admin UI is the operator's own console, so the gated routes (mount, override, revoke) run at once here; an AI
 * agent's call to the same route waits on the Approvals page.
 */

import { request, requestPage } from './api';
import type {
  JLensDeleted,
  JLensDetail,
  JLensHubDocumentImported,
  JLensHubDocumentImportRequest,
  JLensHubDocumentIndex,
  JLensImportRequest,
  JLensList,
  JLensOverride,
  JLensOverrideRevoked,
  JLensProfileActivateRequest,
  JLensProfileActivation,
  JLensProfileDeactivation,
  JLensProfileDeleted,
  JLensProfileDetail,
  JLensProfileScope,
  JLensProfileSummary,
  JLensReadout,
  JLensReadoutRequest,
  JLensStatus,
  JLensUnmounted,
  JLensUseClass,
  WatchEvent,
  WatchEventsCleared,
  WatchlistArmed,
  WatchlistArmRequest,
  WatchlistDeleted,
  WatchlistDetail,
  WatchlistListItem,
  WatchlistSummary,
} from '@/types/jlens';

const watchlistPath = (watchlistId: string) => `/jlens/watchlists/${encodeURIComponent(watchlistId)}`;

const lensPath = (lensId: string) => `/jlens/lenses/${encodeURIComponent(lensId)}`;

export const jlensApi = {
  /** Every imported lens, newest first. */
  list: () => request<JLensList>('/jlens/lenses'),

  /** The served identity, `weights_may_change` and every lens with its overrides, identity check and uses. */
  status: () => request<JLensStatus>('/jlens/status'),

  /** Import from exactly one source: the Hub, a path under `JLENS_ROOT`, or a miWorkbench handoff document. */
  importLens: (body: JLensImportRequest) =>
    request<JLensDetail>('/jlens/lenses/import', { method: 'POST', body: JSON.stringify(body) }),

  /** Mount on the resident model; `placeAll` places every fitted layer on its card now. */
  mount: (lensId: string, placeAll: boolean) =>
    request<JLensDetail>(`${lensPath(lensId)}/mount`, {
      method: 'POST',
      body: JSON.stringify({ place_all: placeAll }),
    }),

  /** Unmount: every use of the lens stops, its layers and host copy are released. */
  unmount: (lensId: string) =>
    request<JLensUnmounted>(`${lensPath(lensId)}/unmount`, { method: 'POST' }),

  /** Delete an unmounted lens (its row, validation and managed file; the override history stays). */
  remove: (lensId: string) => request<JLensDeleted>(lensPath(lensId), { method: 'DELETE' }),

  /** Allow one use class of a lens whose gate does not open it, with a reason kept beside the override. */
  grantOverride: (lensId: string, useClass: JLensUseClass, reason: string) =>
    request<JLensOverride>(`${lensPath(lensId)}/override`, {
      method: 'POST',
      body: JSON.stringify({ use_class: useClass, reason }),
    }),

  /** End a standing override; every use it allowed stops. */
  revokeOverride: (lensId: string, useClass: JLensUseClass) =>
    request<JLensOverrideRevoked>(`${lensPath(lensId)}/override/${encodeURIComponent(useClass)}`, {
      method: 'DELETE',
    }),

  /** Read what the served model is poised to say at each layer and position. Stored nowhere. */
  readout: (body: JLensReadoutRequest) =>
    request<JLensReadout>('/jlens/readout', { method: 'POST', body: JSON.stringify(body) }),

  // --- 047: watchlists (FR-047.28) ---

  /** One page of imported watchlists, by id, with arm and stale state and results' counts. No concept text. */
  listWatchlists: (cursor?: string | null) => {
    const params = new URLSearchParams({ limit: '500' });
    if (cursor) params.set('cursor', cursor);
    return requestPage<WatchlistListItem>(`/jlens/watchlists?${params.toString()}`);
  },

  /** One watchlist as stored: the entry (the one place its concept tokens live), gate, cost and parity. */
  getWatchlist: (watchlistId: string) => request<WatchlistDetail>(watchlistPath(watchlistId)),

  /** Import one watchlist entry of a miWorkbench J-Lens handoff (document and scoring block). Arms nothing. */
  importWatchlist: (entry: Record<string, unknown>, onConflict: 'rename' | 'fail' = 'rename') =>
    request<WatchlistSummary>(`/jlens/watchlists/import?on_conflict=${onConflict}`, {
      method: 'POST',
      body: JSON.stringify(entry),
    }),

  /** Arm on live traffic. On a blocking lens with no standing watch override, `acknowledge_ungated` and a reason. */
  armWatchlist: (watchlistId: string, body: WatchlistArmRequest) =>
    request<WatchlistArmed>(`${watchlistPath(watchlistId)}/arm`, { method: 'POST', body: JSON.stringify(body) }),

  /** Disarm: its hooks go, and lens layers nothing else needs are released. */
  disarmWatchlist: (watchlistId: string) =>
    request<WatchlistSummary>(`${watchlistPath(watchlistId)}/disarm`, { method: 'POST' }),

  /** Delete a disarmed watchlist and its recorded results. */
  deleteWatchlist: (watchlistId: string) =>
    request<WatchlistDeleted>(watchlistPath(watchlistId), { method: 'DELETE' }),

  /** Recorded watch results, newest first; concepts by index only. */
  watchEvents: (watchlistId?: string | null, firedOnly = false) => {
    const params = new URLSearchParams({ limit: '100' });
    if (watchlistId) params.set('watchlist_id', watchlistId);
    if (firedOnly) params.set('fired_only', 'true');
    return requestPage<WatchEvent>(`/jlens/watch-events?${params.toString()}`);
  },

  /** One recorded watch result, exactly as stored. */
  watchEvent: (eventId: number) => request<WatchEvent>(`/jlens/watch-events/${eventId}`),

  /** Clear one watchlist's recorded results, or every watchlist's (`watchlistId` null). */
  clearWatchEvents: (watchlistId: string | null) =>
    request<WatchEventsCleared>(
      watchlistId ? `/jlens/watch-events?watchlist_id=${encodeURIComponent(watchlistId)}` : '/jlens/watch-events?all=true',
      { method: 'DELETE' },
    ),
};

// --- Intervention profiles (ENH-016 048, FR-048.20) --------------------------------------------------------------
// The operator's own console: activate applies at once here; an AI agent's activation waits on the Approvals page.

const profilePath = (profileId: string) => `/jlens/profiles/${encodeURIComponent(profileId)}`;

export const jlensProfilesApi = {
  /** Every imported profile. */
  list: () => request<JLensProfileSummary[]>('/jlens/profiles'),

  /** One profile in full. */
  get: (profileId: string) => request<JLensProfileDetail>(profilePath(profileId)),

  /** Import one `miworkbench.jlens-intervention-profile/v1` document, sent as the body as given. */
  importProfile: (document: Record<string, unknown>) =>
    request<JLensProfileDetail>('/jlens/profiles/import', { method: 'POST', body: JSON.stringify(document) }),

  /** Rename a profile (G1, 2026-12-19): trimmed, 1 to 128 characters; the document and its state are unchanged. */
  rename: (profileId: string, name: string) =>
    request<JLensProfileDetail>(profilePath(profileId), { method: 'PATCH', body: JSON.stringify({ name }) }),

  /** Set where an inactive profile acts (`block_output` or `write`). */
  setScope: (profileId: string, scope: JLensProfileScope) =>
    request<JLensProfileDetail>(`${profilePath(profileId)}/scope`, { method: 'POST', body: JSON.stringify({ scope }) }),

  /** Activate: claims the layers, installs the write hooks; the budget acknowledgement and a reason travel along. */
  activate: (profileId: string, body: JLensProfileActivateRequest) =>
    request<JLensProfileActivation>(`${profilePath(profileId)}/activate`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  /** Deactivate: never gated; the hooks stop and the claims are released. */
  deactivate: (profileId: string) =>
    request<JLensProfileDeactivation>(`${profilePath(profileId)}/deactivate`, { method: 'POST' }),

  /** Delete the imported document; an active profile is deactivated first. */
  remove: (profileId: string) => request<JLensProfileDeleted>(profilePath(profileId), { method: 'DELETE' }),
};

// --- Hub documents (2026-12-18): profiles and watchlists miWorkbench published beside a lens ----------------------

export const jlensHubDocumentsApi = {
  /** The lens directory's documents index, read at the commit `revision` resolves to (default `main`). */
  list: (repoId: string, pathInRepo: string, revision?: string) => {
    const q = new URLSearchParams({ repo_id: repoId, path_in_repo: pathInRepo });
    if (revision) q.set('revision', revision);
    return request<JLensHubDocumentIndex>(`/jlens/hub-documents?${q.toString()}`);
  },

  /** Import one listed file; it stays inactive (a profile is not activated, a watchlist is not armed). */
  importDocument: (body: JLensHubDocumentImportRequest) =>
    request<JLensHubDocumentImported>('/jlens/hub-documents/import', { method: 'POST', body: JSON.stringify(body) }),
};
