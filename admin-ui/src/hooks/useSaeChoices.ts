/**
 * The SAEs miServer holds and where each is attached, for the bound-SAE choice (train S-5).
 *
 * Read-only: one `GET /api/saes` (the list with its attachment) and one `GET /api/saes/attachments` (every
 * attached `(sae_id, layer)`, since several can be attached at once). Its own query keys, so it does not touch the
 * SAE page's store-syncing query.
 */

import { useQuery } from '@tanstack/react-query';
import { saeApi } from '@/services/api';
import type { AttachedSae } from '@components/profiles/BoundSaePicker';

export function useSaeChoices(enabled = true) {
  const list = useQuery({
    queryKey: ['saes', 'choices'],
    queryFn: () => saeApi.listWithAttachment(),
    enabled,
  });
  const attachments = useQuery({
    queryKey: ['saes', 'attachments'],
    queryFn: () => saeApi.attachments(),
    enabled,
  });
  const attached: AttachedSae[] = (attachments.data?.entries ?? []).map((e) => ({ sae_id: e.sae_id, layer: e.layer }));
  return { saes: list.data?.saes ?? [], attached, isLoading: list.isLoading };
}
