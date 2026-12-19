/** The bound-SAE choice's types, texts and rules (train S-5), apart from the component for fast refresh. */
import type { SAEInfo } from '@/types';

export type BoundSaeKind = 'profile' | 'cluster';

export interface BoundSaeChoice {
  saeId: string;
  layer: number | null;
}

export interface AttachedSae {
  sae_id: string;
  layer: number;
}

export const CLUSTER_NOTICE =
  "Changing the bound SAE takes effect at the next activation. miServer judges that activation against the " +
  "weights the cluster's definition was built on: if this SAE's weights differ, the activation is refused and " +
  'nothing is steered. Attach the SAE the cluster was built on if that happens.';

export const PROFILE_NOTICE =
  'Changing the bound SAE takes effect at the next activation, which steers the chosen SAE at this layer. The ' +
  "profile's feature numbers are not remapped, so they must mean the same features in that SAE.";

/** The layer a newly chosen SAE defaults to: where it is attached, else the layer it was trained for, else `fallback`. */
export function defaultLayer(
  saeId: string,
  saes: SAEInfo[],
  attached: AttachedSae[],
  fallback: number | null,
): number | null {
  const at = attached.find((a) => a.sae_id === saeId);
  if (at) return at.layer;
  const trained = saes.find((s) => s.id === saeId)?.trained_layer;
  if (trained != null) return trained;
  return fallback;
}

export function currentBindingText(saeId: string | null | undefined, layer: number | null | undefined): string {
  if (!saeId) return 'Not bound to an SAE';
  return layer != null ? `Bound to SAE ${saeId} at layer ${layer}` : `Bound to SAE ${saeId}`;
}

