import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { profileApi } from '@/services/api';
import { useServerStore } from '@/stores/serverStore';
import { useToast } from './useToast';
import type { CreateProfileRequest, SaveCurrentProfileRequest, UpdateProfileRequest, ProfileExport } from '@/types';

export function useProfiles() {
  const queryClient = useQueryClient();
  const toast = useToast();
  const { setProfiles, setActiveProfile } = useServerStore();

  const profilesQuery = useQuery({
    queryKey: ['profiles'],
    queryFn: async () => {
      const profiles = await profileApi.list();
      setProfiles(profiles);
      const active = profiles.find((p) => p.is_active);
      if (active) setActiveProfile(active);
      return profiles;
    },
  });

  const createMutation = useMutation({
    mutationFn: (req: CreateProfileRequest) => profileApi.create(req),
    onSuccess: (profile) => {
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.success(`Profile "${profile.name}" created`);
    },
    onError: (error: Error) => {
      toast.error(`Create failed: ${error.message}`);
    },
  });

  // Save the attached SAE's live steering (`POST /api/profiles/save-current`): the server copies the values and
  // records the SAE and layer. The Steering page's "Save as Profile" used `create` with `save_current`, a field the
  // create route does not take, so it saved an empty profile (S-5).
  const saveCurrentMutation = useMutation({
    mutationFn: (req: SaveCurrentProfileRequest) => profileApi.saveCurrent(req),
    onSuccess: (profile) => {
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.success(`Profile "${profile.name}" saved`);
    },
    onError: (error: Error) => {
      toast.error(`Save failed: ${error.message}`);
    },
  });

  const updateMutation = useMutation({
    mutationFn: ({ id, data }: { id: string; data: UpdateProfileRequest }) =>
      profileApi.update(id, data),
    onSuccess: (profile) => {
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.success(`Profile "${profile.name}" updated`);
    },
    onError: (error: Error) => {
      toast.error(`Update failed: ${error.message}`);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => profileApi.delete(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.success('Profile deleted');
    },
    onError: (error: Error) => {
      toast.error(`Delete failed: ${error.message}`);
    },
  });

  const activateMutation = useMutation({
    mutationFn: (id: string) => profileApi.activate(id),
    onSuccess: (result) => {
      // The route answers {profile_id, applied_steering, feature_count}, not the profile: the list refetch sets
      // the active profile (S-5; this set the outcome as the profile and toasted "undefined").
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      queryClient.invalidateQueries({ queryKey: ['steering'] });
      const name = profilesQuery.data?.find((p) => p.id === result.profile_id)?.name;
      toast.success(`Profile${name ? ` "${name}"` : ''} activated (${result.feature_count} feature${result.feature_count === 1 ? '' : 's'})`);
    },
    onError: (error: Error) => {
      toast.error(`Activate failed: ${error.message}`);
    },
  });

  const deactivateMutation = useMutation({
    mutationFn: (id: string) => profileApi.deactivate(id),
    onSuccess: () => {
      setActiveProfile(null);
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.info('Profile deactivated');
    },
    onError: (error: Error) => {
      toast.error(`Deactivate failed: ${error.message}`);
    },
  });

  const exportProfile = async (id: string): Promise<ProfileExport | null> => {
    try {
      const data = await profileApi.export(id);
      return data;
    } catch (error) {
      toast.error(`Export failed: ${(error as Error).message}`);
      return null;
    }
  };

  const importMutation = useMutation({
    mutationFn: (data: ProfileExport) => profileApi.import(data),
    onSuccess: (profile) => {
      queryClient.invalidateQueries({ queryKey: ['profiles'] });
      toast.success(`Profile "${profile.name}" imported`);
    },
    onError: (error: Error) => {
      toast.error(`Import failed: ${error.message}`);
    },
  });

  return {
    profiles: profilesQuery.data ?? [],
    isLoading: profilesQuery.isLoading,
    error: profilesQuery.error?.message,
    refetch: profilesQuery.refetch,
    create: createMutation.mutate,
    createProfile: createMutation.mutateAsync,
    saveCurrentProfile: saveCurrentMutation.mutateAsync,
    isSavingCurrent: saveCurrentMutation.isPending,
    update: updateMutation.mutate,
    updateProfile: (id: string, data: UpdateProfileRequest) =>
      updateMutation.mutateAsync({ id, data }),
    delete: deleteMutation.mutate,
    deleteProfile: deleteMutation.mutateAsync,
    activate: activateMutation.mutate,
    activateProfile: activateMutation.mutateAsync,
    deactivate: deactivateMutation.mutate,
    deactivateProfile: deactivateMutation.mutateAsync,
    exportProfile,
    importProfile: importMutation.mutate,
    isCreating: createMutation.isPending,
    isUpdating: updateMutation.isPending,
    isDeleting: deleteMutation.isPending,
    isActivating: activateMutation.isPending,
    isDeactivating: deactivateMutation.isPending,
    isExporting: false, // Export is sync
    isImporting: importMutation.isPending,
  };
}

export default useProfiles;
