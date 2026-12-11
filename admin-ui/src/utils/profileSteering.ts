/** The form's feature list as the steering map miServer's profile routes take (train S-5). */
import type { FeatureSteering, Profile, SteeringMap } from '@/types';

export function toSteering(features: FeatureSteering[]): SteeringMap {
  const out: SteeringMap = {};
  for (const f of features) out[f.index] = f.strength;
  return out;
}

/** A profile's features as the list the UI shows. miServer's `ProfileResponse` sends `steering` (feature index, a
 *  string key on the wire, -> value) and no `features`, so reading `features` showed every profile with 0 features
 *  (S-5 review). `features` is kept as the fallback for an older shape. */
export function profileFeatures(profile: Pick<Profile, 'steering' | 'features'>): FeatureSteering[] {
  if (profile.steering && typeof profile.steering === 'object') {
    return Object.entries(profile.steering)
      .map(([index, strength]) => ({ index: Number(index), strength: Number(strength) }))
      .filter((f) => Number.isInteger(f.index) && Number.isFinite(f.strength))
      .sort((a, b) => a.index - b.index);
  }
  return profile.features ?? [];
}
