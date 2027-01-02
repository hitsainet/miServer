/**
 * 056 (ENH-019): barrier steering routes. Every call goes through `request` (the parity index's wrapper).
 */
import { request } from './api';
import type {
  BarrierSteerArmBody,
  BarrierSteerCaptures,
  BarrierSteerChange,
  BarrierSteeringStatus,
  BarrierSteerPreview,
} from '@/types/barrierSteering';

export const barrierSteeringApi = {
  /** `GET /api/probes/steering` (FR-056.43). */
  status: () => request<BarrierSteeringStatus>('/probes/steering'),

  /** `GET /api/probes/{id}/steer/preview?alpha=` (FR-056.7): read-only, runs the gates and the describer. */
  preview: (probeId: string, alpha?: number) =>
    request<BarrierSteerPreview>(
      `/probes/${encodeURIComponent(probeId)}/steer/preview${alpha === undefined ? '' : `?alpha=${alpha}`}`,
    ),

  /** `POST /api/probes/{id}/steer` (FR-056.4): the operator's arm, with the confirm token (D35). */
  arm: (probeId: string, body: BarrierSteerArmBody) =>
    request<BarrierSteerChange>(`/probes/${encodeURIComponent(probeId)}/steer`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  /** `POST /api/probes/{id}/steer/disarm`. */
  disarm: (probeId: string) =>
    request<BarrierSteerChange>(`/probes/${encodeURIComponent(probeId)}/steer/disarm`, { method: 'POST' }),

  /** `GET /api/probes/steering/captures` (FR-056.59). ⚠ Returns user text. */
  captures: (opts?: { probeId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.probeId) params.set('probe_id', opts.probeId);
    params.set('limit', String(Math.min(opts?.limit ?? 50, 200)));
    return request<BarrierSteerCaptures>(`/probes/steering/captures?${params.toString()}`);
  },
};
