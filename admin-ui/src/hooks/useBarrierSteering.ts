/**
 * 056 (ENH-019) FTID §6: the Steering barriers section's data. The status refetches every 5 s while the
 * page is visible (React Query pauses an interval in a hidden tab: `refetchIntervalInBackground` false);
 * arm and disarm invalidate the status and the captures.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { barrierSteeringApi } from '@/services/barrierSteering';
import type { BarrierSteerArmBody } from '@/types/barrierSteering';

export const BARRIER_STATUS_KEY = ['barrierSteering', 'status'] as const;
export const BARRIER_CAPTURES_KEY = ['barrierSteering', 'captures'] as const;
export const BARRIER_REFETCH_MS = 5000;

export function useBarrierSteering() {
  const queryClient = useQueryClient();
  const status = useQuery({
    queryKey: BARRIER_STATUS_KEY,
    queryFn: () => barrierSteeringApi.status(),
    refetchInterval: BARRIER_REFETCH_MS,
    refetchIntervalInBackground: false,
  });

  const invalidate = async () => {
    await queryClient.invalidateQueries({ queryKey: ['barrierSteering'] });
  };

  const armMutation = useMutation({
    mutationFn: ({ probeId, body }: { probeId: string; body: BarrierSteerArmBody }) =>
      barrierSteeringApi.arm(probeId, body),
    onSuccess: invalidate,
  });
  const disarmMutation = useMutation({
    mutationFn: (probeId: string) => barrierSteeringApi.disarm(probeId),
    onSuccess: invalidate,
  });

  return {
    status: status.data,
    isLoading: status.isLoading,
    error: status.error,
    arm: armMutation.mutateAsync,
    isArming: armMutation.isPending,
    disarm: disarmMutation.mutateAsync,
    isDisarming: disarmMutation.isPending,
  };
}

/** The captured steered text (FR-056.59). ⚠ User text: fetched only while the panel is open. */
export function useBarrierCaptures(enabled: boolean, probeId?: string) {
  return useQuery({
    queryKey: [...BARRIER_CAPTURES_KEY, probeId ?? null],
    queryFn: () => barrierSteeringApi.captures({ probeId }),
    enabled,
    refetchInterval: enabled ? BARRIER_REFETCH_MS : false,
    refetchIntervalInBackground: false,
  });
}
