/**
 * React Query hooks for J-Lens intervention profiles (ENH-016 048, FR-048.20, FR-048.23).
 *
 * The list (`GET /api/jlens/profiles`) shares the `['jlens']` key with the lenses and the status, so the
 * `jlens:changed` subscription in `useJLens` refetches it too: a profile an agent activated (once approved), or one
 * the server deactivated (stale weights, a revoked override, an unmount), shows without a reload.
 *
 * Mutations do not toast their refusals: the panel and the dialog show a refusal in place (`RefusalNotice`), because
 * a contention or budget refusal is the operator's next decision.
 */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { jlensProfilesApi } from '@/services/jlens';
import type { JLensProfileActivateRequest, JLensProfileScope } from '@/types/jlens';
import { JLENS_KEY } from './useJLens';
import { useToast } from './useToast';

export const JLENS_PROFILES_KEY = ['jlens', 'profiles'] as const;

export function useJLensProfiles() {
  const queryClient = useQueryClient();
  const toast = useToast();
  const invalidate = () => queryClient.invalidateQueries({ queryKey: JLENS_KEY });

  const listQuery = useQuery({
    queryKey: JLENS_PROFILES_KEY,
    queryFn: () => jlensProfilesApi.list(),
  });

  const importMutation = useMutation({
    mutationFn: (document: Record<string, unknown>) => jlensProfilesApi.importProfile(document),
    onSuccess: (p) => {
      invalidate();
      toast.success(`Imported profile ${p.name}`);
    },
  });

  const activateMutation = useMutation({
    mutationFn: ({ profileId, body }: { profileId: string; body: JLensProfileActivateRequest }) =>
      jlensProfilesApi.activate(profileId, body),
    onSuccess: (a) => {
      invalidate();
      toast.success(`Activated on layers ${a.layers.join(', ')}`);
    },
  });

  const scopeMutation = useMutation({
    mutationFn: ({ profileId, scope }: { profileId: string; scope: JLensProfileScope }) =>
      jlensProfilesApi.setScope(profileId, scope),
    onSuccess: (p) => {
      invalidate();
      toast.success(`Scope set to ${p.scope ?? 'block_output'}`);
    },
  });

  const renameMutation = useMutation({
    mutationFn: ({ profileId, name }: { profileId: string; name: string }) =>
      jlensProfilesApi.rename(profileId, name),
    onSuccess: (p) => {
      invalidate();
      toast.success(`Renamed to ${p.name}`);
    },
  });

  const deactivateMutation = useMutation({
    mutationFn: (profileId: string) => jlensProfilesApi.deactivate(profileId),
    onSuccess: () => {
      invalidate();
      toast.success('Profile deactivated');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (profileId: string) => jlensProfilesApi.remove(profileId),
    onSuccess: (r) => {
      invalidate();
      toast.success(r.deactivated ? 'Profile deactivated and deleted' : 'Profile deleted');
    },
  });

  return {
    profiles: listQuery.data ?? [],
    isLoading: listQuery.isLoading,
    getProfile: jlensProfilesApi.get,
    importProfile: importMutation.mutateAsync,
    isImporting: importMutation.isPending,
    activateProfile: activateMutation.mutateAsync,
    isActivating: activateMutation.isPending,
    renameProfile: renameMutation.mutateAsync,
    isRenaming: renameMutation.isPending,
    setProfileScope: scopeMutation.mutateAsync,
    isSettingScope: scopeMutation.isPending,
    deactivateProfile: deactivateMutation.mutateAsync,
    isDeactivating: deactivateMutation.isPending,
    deleteProfile: deleteMutation.mutateAsync,
    isDeleting: deleteMutation.isPending,
  };
}
