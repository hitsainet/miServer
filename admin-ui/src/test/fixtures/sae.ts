/** An `SAEInfo` row for UI tests (train S-5). */
import type { SAEInfo } from '@/types';

export function sae(id: string, trained_layer: number | null, over: Partial<SAEInfo> = {}): SAEInfo {
  return {
    id, repository_id: `org/${id}`, revision: 'main', name: `name-${id}`, format: 'saelens', d_in: 16, d_sae: 8,
    trained_on: null, trained_layer, width: null, average_l0: null, file_size_bytes: null, status: 'cached',
    error_message: null, created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z', ...over,
  };
}
