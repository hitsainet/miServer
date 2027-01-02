/** 057 (FR-057.30): polls what coding agents asked for. A server without the route answers 404: "not available". */

import { useQuery } from '@tanstack/react-query';
import { agentEndpointsApi } from '@/services/api';
import type { AgentEndpointsStatus } from '@/types/agentEndpoints';
import { readOptional } from './useWeightsStatus';
import type { Availability } from './useWeightsStatus';

export const AGENT_ENDPOINTS_POLL_MS = 15000;

export function useAgentEndpoints(): { status: Availability<AgentEndpointsStatus> | undefined; error: Error | null } {
  const query = useQuery({
    queryKey: ['agent-endpoints', 'status'],
    queryFn: () => readOptional(agentEndpointsApi.status),
    refetchInterval: AGENT_ENDPOINTS_POLL_MS,
  });
  return { status: query.data, error: query.error };
}
