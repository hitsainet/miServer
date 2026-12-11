import { request, thingsApi } from '../services/api';

/** The shape of TanStack Query's mutation result: only `mutate` and `mutateAsync` send the request. */
function useMutation<T>(options: { mutationFn: (value: T) => Promise<unknown> }) {
  return {
    mutate: (value: T) => void options.mutationFn(value),
    mutateAsync: options.mutationFn,
    isPending: false,
    error: null as Error | null,
  };
}

/** A hook that DEFINES three actions; a page names one, and one other only by its pending flag. Neither the unnamed
 *  action's call nor the one whose pending flag alone is named may count as mounted (the second: P8 debt 1). */
export function useThings() {
  const archive = useMutation({ mutationFn: (id: string) => thingsApi.archive(id) });
  const purge = useMutation({ mutationFn: (id: string) => request(`/things/${id}/purge`, { method: 'POST' }) });
  const label = useMutation({ mutationFn: (id: string) => request(`/things/${id}/label`, { method: 'POST' }) });
  return {
    archive: archive.mutateAsync,
    purge: purge.mutateAsync,
    isPurging: purge.isPending,
    label: label.mutate,
  };
}

/** A hook that returns the mutation itself: a page reading only its `isPending` or `error` sends nothing. */
export function useRemoveThing() {
  return useMutation({ mutationFn: (id: string) => request(`/things/${id}/remove`, { method: 'POST' }) });
}
