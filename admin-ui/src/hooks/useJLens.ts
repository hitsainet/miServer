/**
 * React Query hooks for J-Lens lenses (ENH-016 046, FR-046.28).
 *
 * The list (`GET /api/jlens/lenses`) carries each lens's source, validation and mount; the status
 * (`GET /api/jlens/status`) adds what only it reads now: the standing overrides per use class, the identity check
 * at mount and the uses of a mounted lens. Both refetch on `jlens:changed` (a mount, an unmount, a lens going stale
 * or its file changing), so a change made by an AI agent, or by the server itself, shows without a reload.
 *
 * Mutations do not toast their refusals: the panels show a refusal in place, with its code, its details and what
 * to do next (`RefusalNotice`), because a mount refusal is the operator's next decision, not a passing message.
 */

import { useEffect } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { jlensApi } from '@/services/jlens';
import { socketClient } from '@/services/socket';
import type { JLensImportRequest, JLensReadoutRequest, JLensUseClass } from '@/types/jlens';
import { useToast } from './useToast';

export const JLENS_KEY = ['jlens'] as const;
export const JLENS_LENSES_KEY = ['jlens', 'lenses'] as const;
export const JLENS_STATUS_KEY = ['jlens', 'status'] as const;

export function useJLens() {
  const queryClient = useQueryClient();
  const toast = useToast();

  const lensesQuery = useQuery({
    queryKey: JLENS_LENSES_KEY,
    queryFn: () => jlensApi.list(),
    // A Hub or handoff import runs in the background: poll while one is importing.
    refetchInterval: (query) =>
      query.state.data?.lenses.some((l) => l.import_status === 'importing') ? 3000 : false,
  });

  const statusQuery = useQuery({
    queryKey: JLENS_STATUS_KEY,
    queryFn: () => jlensApi.status(),
  });

  const invalidate = () => queryClient.invalidateQueries({ queryKey: JLENS_KEY });

  useEffect(() => {
    const handler = () => {
      void queryClient.invalidateQueries({ queryKey: JLENS_KEY });
    };
    socketClient.on('jlens:changed', handler);
    return () => {
      socketClient.off('jlens:changed', handler);
    };
  }, [queryClient]);

  const importMutation = useMutation({
    mutationFn: (body: JLensImportRequest) => jlensApi.importLens(body),
    onSuccess: (lens) => {
      invalidate();
      toast.success(
        lens.import_status === 'importing'
          ? 'Import started: the lens is downloading in the background'
          : `Imported ${lens.slug ?? lens.id}`,
      );
    },
  });

  const mountMutation = useMutation({
    mutationFn: ({ lensId, placeAll }: { lensId: string; placeAll: boolean }) => jlensApi.mount(lensId, placeAll),
    onSuccess: (lens) => {
      invalidate();
      toast.success(`Mounted ${lens.slug ?? lens.id}`);
    },
  });

  const unmountMutation = useMutation({
    mutationFn: (lensId: string) => jlensApi.unmount(lensId),
    onSuccess: (result) => {
      invalidate();
      toast.success(
        result.uses_stopped.length
          ? `Unmounted; stopped ${result.uses_stopped.join(', ')}`
          : 'Unmounted',
      );
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (lensId: string) => jlensApi.remove(lensId),
    onSuccess: () => {
      invalidate();
      toast.success('Lens deleted');
    },
  });

  const grantMutation = useMutation({
    mutationFn: ({ lensId, useClass, reason }: { lensId: string; useClass: JLensUseClass; reason: string }) =>
      jlensApi.grantOverride(lensId, useClass, reason),
    onSuccess: (override) => {
      invalidate();
      toast.success(`Override granted for ${override.use_class}`);
    },
  });

  const revokeMutation = useMutation({
    mutationFn: ({ lensId, useClass }: { lensId: string; useClass: JLensUseClass }) =>
      jlensApi.revokeOverride(lensId, useClass),
    onSuccess: (result) => {
      invalidate();
      if (result.failures.length) {
        toast.warning(
          `Override revoked; ${result.failures.length} callback(s) failed (the revocation stands)`,
        );
      } else {
        toast.success('Override revoked');
      }
    },
  });

  const readoutMutation = useMutation({
    mutationFn: (body: JLensReadoutRequest) => jlensApi.readout(body),
  });

  return {
    lenses: lensesQuery.data?.lenses ?? [],
    isLoading: lensesQuery.isLoading,
    listError: lensesQuery.error,
    status: statusQuery.data,
    importLens: importMutation.mutateAsync,
    isImporting: importMutation.isPending,
    mountLens: mountMutation.mutateAsync,
    isMounting: mountMutation.isPending,
    unmountLens: unmountMutation.mutateAsync,
    isUnmounting: unmountMutation.isPending,
    deleteLens: deleteMutation.mutateAsync,
    isDeleting: deleteMutation.isPending,
    grantOverride: grantMutation.mutateAsync,
    isGranting: grantMutation.isPending,
    revokeOverride: revokeMutation.mutateAsync,
    isRevoking: revokeMutation.isPending,
    readout: readoutMutation.mutateAsync,
    isReading: readoutMutation.isPending,
  };
}
