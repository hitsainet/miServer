/**
 * React Query hooks for J-Lens watchlists (ENH-016 047, FR-047.28, FTDD §6.9).
 *
 * The list (`GET /api/jlens/watchlists`) carries each watchlist's arm and stale state and its results' counts; the
 * recorded results come from `GET /api/jlens/watch-events`, and live ones from the existing `probe:results` socket
 * message, filtered to `kind: "jlens"`. Neither carries text: concepts are named by index, and the panel maps an index
 * to its token from the stored watchlist (`GET /api/jlens/watchlists/{id}`), never from an event.
 *
 * Both sit under the `['jlens']` key, so `useJLens`'s one `jlens:changed` subscription refetches them too (a lens
 * unmounted or gone stale disarms or marks its watchlists). Refusals are not toasted: the panel shows them in place,
 * by gate.
 */

import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { jlensApi } from '@/services/jlens';
import { socketClient } from '@/services/socket';
import type { WatchEvent, WatchlistArmRequest } from '@/types/jlens';
import type { ProbeResultsMessage } from '@/types/probe';
import { JLENS_KEY } from './useJLens';
import { useToast } from './useToast';

export const WATCHLISTS_KEY = ['jlens', 'watchlists'] as const;
export const WATCH_EVENTS_KEY = ['jlens', 'watch-events'] as const;

/** How many live results the panel keeps (newest first). */
export const LIVE_EVENT_CAP = 50;

/** The `jlens` watch results of one `probe:results` message; every other kind is dropped. */
export function watchResultsOf(message: ProbeResultsMessage): WatchEvent[] {
  return (message.results as unknown as { kind?: string; role?: string }[])
    .filter((r) => r.kind === 'jlens' && r.role === 'watch') as unknown as WatchEvent[];
}

export function useWatchlists(selectedId: string | null = null) {
  const queryClient = useQueryClient();
  const toast = useToast();
  const [live, setLive] = useState<WatchEvent[]>([]);

  const listQuery = useQuery({
    queryKey: WATCHLISTS_KEY,
    queryFn: () => jlensApi.listWatchlists(),
  });

  const detailQuery = useQuery({
    queryKey: [...WATCHLISTS_KEY, 'detail', selectedId],
    queryFn: () => jlensApi.getWatchlist(selectedId as string),
    enabled: !!selectedId,
  });

  const eventsQuery = useQuery({
    queryKey: [...WATCH_EVENTS_KEY, selectedId],
    queryFn: () => jlensApi.watchEvents(selectedId),
  });

  const invalidate = () => queryClient.invalidateQueries({ queryKey: JLENS_KEY });

  useEffect(() => {
    // Only this handler is removed: an unscoped off() silences every other subscriber.
    const results = (message: ProbeResultsMessage) => {
      const watch = watchResultsOf(message);
      if (!watch.length) return;
      setLive((prev) => [...watch.reverse(), ...prev].slice(0, LIVE_EVENT_CAP));
    };
    socketClient.on('probe:results', results);
    return () => {
      socketClient.off('probe:results', results);
    };
  }, []);

  const importMutation = useMutation({
    mutationFn: ({ entry, onConflict }: { entry: Record<string, unknown>; onConflict?: 'rename' | 'fail' }) =>
      jlensApi.importWatchlist(entry, onConflict ?? 'rename'),
    onSuccess: (w) => {
      invalidate();
      toast.success(`Imported watchlist ${w.name}`);
    },
  });

  const armMutation = useMutation({
    mutationFn: ({ watchlistId, body }: { watchlistId: string; body: WatchlistArmRequest }) =>
      jlensApi.armWatchlist(watchlistId, body),
    onSuccess: (armed) => {
      invalidate();
      toast.success(`Armed ${armed.watchlist_id} on ${armed.windows.join(', ')}`);
    },
  });

  const disarmMutation = useMutation({
    mutationFn: (watchlistId: string) => jlensApi.disarmWatchlist(watchlistId),
    onSuccess: (w) => {
      invalidate();
      toast.success(`Disarmed ${w.name}`);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (watchlistId: string) => jlensApi.deleteWatchlist(watchlistId),
    onSuccess: (d) => {
      invalidate();
      toast.success(`Deleted ${d.watchlist_id} and ${d.events_removed} recorded result(s)`);
    },
  });

  const clearMutation = useMutation({
    mutationFn: (watchlistId: string | null) => jlensApi.clearWatchEvents(watchlistId),
    onSuccess: (c) => {
      invalidate();
      setLive((prev) => (c.watchlist_id ? prev.filter((e) => e.watchlist_id !== c.watchlist_id) : []));
      toast.success(`Cleared ${c.removed} recorded result(s)`);
    },
  });

  return {
    watchlists: listQuery.data?.data ?? [],
    isLoading: listQuery.isLoading,
    detail: detailQuery.data,
    events: eventsQuery.data?.data ?? [],
    liveEvents: live,
    importWatchlist: importMutation.mutateAsync,
    isImporting: importMutation.isPending,
    armWatchlist: armMutation.mutateAsync,
    isArming: armMutation.isPending,
    disarmWatchlist: disarmMutation.mutateAsync,
    deleteWatchlist: deleteMutation.mutateAsync,
    clearWatchEvents: clearMutation.mutateAsync,
    busy: disarmMutation.isPending || deleteMutation.isPending || clearMutation.isPending,
  };
}
