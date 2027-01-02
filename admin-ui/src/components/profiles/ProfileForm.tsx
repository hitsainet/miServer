import { useState } from 'react';
import { Plus, Save, X } from 'lucide-react';
import { Modal, Button, Input, Select } from '@components/common';
import type {
  Profile, CreateProfileRequest, UpdateProfileRequest, SaveCurrentProfileRequest, FeatureSteering, SAEInfo,
} from '@/types';
import { profileFeatures, toSteering } from '@/utils/profileSteering';
import { BoundSaePicker, type AttachedSae, type BoundSaeChoice } from './BoundSaePicker';

interface ProfileFormProps {
  isOpen: boolean;
  onClose: () => void;
  onSubmit: (data: CreateProfileRequest | UpdateProfileRequest) => void;
  isSubmitting?: boolean;
  profile?: Profile;
  currentFeatures?: FeatureSteering[];
  /** The SAEs miServer holds, for the edit form's bound-SAE choice (S-5). */
  saes?: SAEInfo[];
  attachedSaes?: AttachedSae[];
  /** S-5 review: "Save current steering configuration" goes to `POST /api/profiles/save-current`, which copies the
   *  attached SAE's live values AND records that SAE and its layer. Without it the create sent only the values, so
   *  the profile bound no SAE and no layer. */
  onSaveCurrent?: (req: SaveCurrentProfileRequest) => void;
  /** ENH-014 PW1 FR-3: the models miServer holds, for the edit form's model select (their HF repository ids). */
  models?: { repo_id: string | null; name: string }[];
}

/** miServer's steering range (`SteeringRequest.value`, [-300, 300]; ENH-018 049: outside it is refused, never clamped). */
export const STEERING_LIMIT = 300;

/** Two steering lists hold the same map (order does not matter). */
function sameSteering(a: FeatureSteering[], b: FeatureSteering[]): boolean {
  const left = toSteering(a);
  const right = toSteering(b);
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((k) => right[Number(k)] === left[Number(k)]);
}

/** 056 D28: "a, b ,, c" → ["a", "b", "c"] (duplicates dropped, order kept). */
export function parseBarrierIds(text: string): string[] {
  return [...new Set(text.split(',').map((t) => t.trim()).filter(Boolean))];
}

// Inner form component that resets when key changes
function ProfileFormContent({
  profile,
  currentFeatures,
  onSubmit,
  onClose,
  isSubmitting,
  saes = [],
  attachedSaes = [],
  onSaveCurrent,
  models = [],
}: Omit<ProfileFormProps, 'isOpen'>) {
  const isEditing = !!profile;
  // ENH-014 PW1 FR-2: a manual profile's stored steering, edited as a list. A cluster's strengths are not editable
  // (miServer refuses them): no editor for it.
  const isCluster = profile?.source_kind === 'cluster';
  const storedSteering = profile ? profileFeatures(profile) : [];
  const [steeringRows, setSteeringRows] = useState<FeatureSteering[]>(storedSteering);
  const [newIndex, setNewIndex] = useState('');
  const [newValue, setNewValue] = useState('');
  // ENH-014 PW1 FR-3: the model the profile was made for, as its HF repository id; "" is "None".
  const [modelId, setModelId] = useState<string>(profile?.model_id ?? '');
  // 056 D28: the steering barriers this profile names, edited as comma-separated probe ids.
  const storedBarriers = (profile?.barrier_ids ?? []).join(', ');
  const [barrierText, setBarrierText] = useState<string>(storedBarriers);

  // Initial values computed from props (no useEffect needed)
  const [name, setName] = useState(profile?.name ?? '');
  const [description, setDescription] = useState(profile?.description ?? '');
  const [useCurrentFeatures, setUseCurrentFeatures] = useState(!isEditing);
  const [binding, setBinding] = useState<BoundSaeChoice>({
    saeId: profile?.sae_id ?? '',
    layer: profile?.layer ?? null,
  });
  const [errors, setErrors] = useState<Record<string, string>>({});

  const validate = (): boolean => {
    const newErrors: Record<string, string> = {};

    if (!name.trim()) {
      newErrors.name = 'Profile name is required';
    } else if (name.length > 100) {
      newErrors.name = 'Profile name must be less than 100 characters';
    }

    if (description.length > 500) {
      newErrors.description = 'Description must be less than 500 characters';
    }

    if (isEditing && bindingChanged() && binding.layer == null) {
      newErrors.binding = 'Give the layer the SAE is attached at';
    }

    if (isEditing && steeringRows.some((r) => !Number.isFinite(r.strength) || Math.abs(r.strength) > STEERING_LIMIT)) {
      newErrors.steering = `Each value must be between -${STEERING_LIMIT} and ${STEERING_LIMIT}`;
    }

    if (!isEditing && useCurrentFeatures && (!currentFeatures || currentFeatures.length === 0)) {
      newErrors.features = 'No features configured to save';
    }

    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  // Sent only when it changed: an unchanged binding is left out of the PATCH.
  function bindingChanged(): boolean {
    return binding.saeId !== '' && (
      binding.saeId !== (profile?.sae_id ?? '') || binding.layer !== (profile?.layer ?? null));
  }

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();

    if (!validate()) return;

    if (isEditing) {
      const update: UpdateProfileRequest = { name: name.trim() };
      // S-5 review: sent when it changed, so a cleared description is sent as "" (miServer's PATCH treats an absent
      // field as unchanged). It sent `trim() || undefined`, so clearing a description saved nothing.
      if (description.trim() !== (profile?.description ?? '')) update.description = description.trim();
      if (bindingChanged()) {
        update.sae_id = binding.saeId;
        update.layer = binding.layer ?? undefined;
      }
      // ENH-014 PW1 FR-2: the WHOLE map, and only when it changed (the PATCH replaces `steering`).
      if (!isCluster && !sameSteering(steeringRows, storedSteering)) update.steering = toSteering(steeringRows);
      // ENH-014 PW1 FR-3: only when it changed; "" (None) clears it (miServer stores an empty model id as none).
      if (modelId !== (profile?.model_id ?? '')) update.model_id = modelId;
      // 056 D28: only when it changed (the PATCH replaces the list).
      if (barrierText !== storedBarriers) update.barrier_ids = parseBarrierIds(barrierText);
      onSubmit(update);
    } else if (useCurrentFeatures && onSaveCurrent) {
      onSaveCurrent({ name: name.trim(), description: description.trim() || undefined });
    } else {
      onSubmit({
        name: name.trim(),
        description: description.trim() || undefined,
        // The server takes `steering` (feature index -> value); `features` was ignored, so profiles saved empty.
        steering: useCurrentFeatures && currentFeatures ? toSteering(currentFeatures) : undefined,
      });
    }
  };

  const currentFeatureCount = currentFeatures?.length ?? 0;

  return (
    <>
      <form onSubmit={handleSubmit} className="stack-y-4">
        <Input
          label="Profile Name"
          placeholder="e.g., Formal Writing"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
            setErrors({ ...errors, name: '' });
          }}
          error={errors.name}
          autoFocus
        />

        <Input
          label="Description (Optional)"
          placeholder="Brief description of this profile's purpose"
          value={description}
          onChange={(e) => {
            setDescription(e.target.value);
            setErrors({ ...errors, description: '' });
          }}
          error={errors.description}
        />

        {isEditing && (
          <Input
            label="Steering barriers in scope (barrier probe ids, comma-separated)"
            placeholder="none: no steering barrier acts while this profile is active"
            value={barrierText}
            onChange={(e) => setBarrierText(e.target.value)}
            data-testid="profile-barrier-ids"
          />
        )}

        {isEditing && (
          <BoundSaePicker
            kind="profile"
            currentSaeId={profile?.sae_id}
            currentLayer={profile?.layer}
            saes={saes}
            attached={attachedSaes}
            value={binding}
            onChange={(choice) => {
              setBinding(choice);
              setErrors({ ...errors, binding: '' });
            }}
            error={errors.binding}
          />
        )}

        {isEditing && (
          <Select
            label="Model it was made for"
            aria-label="Model it was made for"
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            options={[
              { value: '', label: 'None' },
              ...models.filter((m) => m.repo_id).map((m) => ({ value: m.repo_id as string, label: `${m.name} (${m.repo_id})` })),
              ...(profile?.model_id && !models.some((m) => m.repo_id === profile.model_id)
                ? [{ value: profile.model_id, label: profile.model_id }]
                : []),
            ]}
          />
        )}

        {isEditing && isCluster && (
          <p className="text-xs text-slate-400" data-testid="cluster-steering-note">
            A cluster's strengths come from its definition and cannot be edited here: use its intensity dial or
            import an updated definition.
          </p>
        )}

        {isEditing && !isCluster && (
          <fieldset className="stack-y-2" data-testid="steering-editor">
            <legend className="text-sm text-slate-300">Steering</legend>
            {steeringRows.length === 0 && <p className="text-xs text-slate-500">No features.</p>}
            {steeringRows.map((row, i) => (
              <div key={row.index} className="flex items-center gap-2">
                <span className="font-mono text-xs text-slate-300 w-16">#{row.index}</span>
                <Input inputSize="sm" type="number" step="any" min={-STEERING_LIMIT} max={STEERING_LIMIT}
                  aria-label={`Value of feature ${row.index}`} value={String(row.strength)}
                  onChange={(e) => {
                    const next = [...steeringRows];
                    next[i] = { ...row, strength: Number(e.target.value) };
                    setSteeringRows(next);
                  }} />
                <button type="button" aria-label={`Remove feature ${row.index}`}
                  onClick={() => setSteeringRows(steeringRows.filter((r) => r.index !== row.index))}
                  className="p-1 text-slate-400 hover:text-red-400">
                  <X className="w-4 h-4" />
                </button>
              </div>
            ))}
            <div className="flex items-center gap-2">
              <Input inputSize="sm" type="number" min={0} aria-label="New feature number" placeholder="feature"
                value={newIndex} onChange={(e) => setNewIndex(e.target.value)} />
              <Input inputSize="sm" type="number" step="any" aria-label="New feature value" placeholder="value"
                value={newValue} onChange={(e) => setNewValue(e.target.value)} />
              <Button type="button" size="sm" variant="secondary" leftIcon={<Plus className="w-4 h-4" />}
                disabled={!/^\d+$/.test(newIndex) || newValue.trim() === '' || !Number.isFinite(Number(newValue))}
                onClick={() => {
                  const index = Number(newIndex);
                  setSteeringRows([...steeringRows.filter((r) => r.index !== index), { index, strength: Number(newValue) }]
                    .sort((a, b) => a.index - b.index));
                  setNewIndex('');
                  setNewValue('');
                }}>
                Add
              </Button>
            </div>
            <Button type="button" size="sm" variant="secondary" disabled={!currentFeatures || currentFeatures.length === 0}
              onClick={() => setSteeringRows([...(currentFeatures ?? [])].map((f) => ({ index: f.index, strength: f.strength }))
                .sort((a, b) => a.index - b.index))}>
              Replace with the current steering
            </Button>
            <p className="text-xs text-slate-500">
              Nothing is sent until Save Changes. Values are from -{STEERING_LIMIT} to {STEERING_LIMIT}; live
              steering changes at the next activation.
            </p>
            {errors.steering && <p className="text-sm text-red-400">{errors.steering}</p>}
          </fieldset>
        )}

        {!isEditing && (
          <div className="stack-y-2">
            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                id="useCurrentFeatures"
                checked={useCurrentFeatures}
                onChange={(e) => setUseCurrentFeatures(e.target.checked)}
                className="w-4 h-4 rounded-control border-slate-600 bg-slate-800 text-primary-500 focus:ring-primary-500 focus:ring-offset-0"
              />
              <label htmlFor="useCurrentFeatures" className="text-sm text-slate-300">
                Save current steering configuration
              </label>
            </div>

            {useCurrentFeatures && (
              <div className="pl-6">
                {currentFeatureCount > 0 ? (
                  <p className="text-xs text-slate-500">
                    Will save {currentFeatureCount} feature{currentFeatureCount !== 1 ? 's' : ''}
                  </p>
                ) : (
                  <p className="text-xs text-yellow-400">
                    No features currently configured
                  </p>
                )}
              </div>
            )}

            {errors.features && (
              <p className="text-sm text-red-400 pl-6">{errors.features}</p>
            )}
          </div>
        )}
      </form>
      <div className="flex justify-end gap-3 mt-6">
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant="primary"
          onClick={handleSubmit}
          loading={isSubmitting}
          leftIcon={<Save className="w-4 h-4" />}
        >
          {isEditing ? 'Save Changes' : 'Create Profile'}
        </Button>
      </div>
    </>
  );
}

export function ProfileForm({
  isOpen,
  onClose,
  onSubmit,
  isSubmitting,
  profile,
  currentFeatures,
  saes,
  attachedSaes,
  onSaveCurrent,
  models,
}: ProfileFormProps) {
  const isEditing = !!profile;

  // Key changes when profile changes or modal opens, causing form to reset
  const formKey = `${isOpen}-${profile?.id ?? 'new'}`;

  return (
    <Modal
      id="profile-form"
      title={isEditing ? 'Edit Profile' : 'Create Profile'}
      isOpen={isOpen}
      onClose={onClose}
    >
      {isOpen && (
        <ProfileFormContent
          key={formKey}
          profile={profile}
          currentFeatures={currentFeatures}
          saes={saes}
          attachedSaes={attachedSaes}
          onSaveCurrent={onSaveCurrent}
          models={models}
          onSubmit={onSubmit}
          onClose={onClose}
          isSubmitting={isSubmitting}
        />
      )}
    </Modal>
  );
}
