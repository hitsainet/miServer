import { request, thingsApi } from '../services/api';

function useMutation<T>(options: { mutationFn: (value: T) => Promise<unknown> }) {
  return { mutateAsync: options.mutationFn };
}

/** A hook that DEFINES two actions; a page names one. The other's call must not count as mounted. */
export function useThings() {
  const archive = useMutation({ mutationFn: (id: string) => thingsApi.archive(id) });
  const purge = useMutation({ mutationFn: (id: string) => request(`/things/${id}/purge`, { method: 'POST' }) });
  return { archive: archive.mutateAsync, purge: purge.mutateAsync };
}
