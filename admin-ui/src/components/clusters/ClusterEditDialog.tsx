/**
 * ClusterEditDialog (train S-5, operator decision UI-MCP-PARITY): edit an imported cluster's name, description and
 * bound SAE.
 *
 * A cluster row is a profile, so this saves through `PATCH /api/profiles/{id}`, sending only the fields that changed.
 * Re-pointing the SAE is exactly the swap miServer judges at the next activation (decision LATE-BIND-SWAP-READING),
 * so the picker's notice says so. A cluster's feature strengths are not editable: the server refuses `steering` for
 * a cluster row, and the dialog says so.
 */

import { useState } from 'react';
import { Save } from 'lucide-react';
import { Button, Input, Modal } from '@components/common';
import { BoundSaePicker, type AttachedSae, type BoundSaeChoice } from '@components/profiles/BoundSaePicker';
import type { SAEInfo, UpdateProfileRequest } from '@/types';
import type { ClusterSummary } from '@/types/clusters';

const STEERING_NOT_EDITABLE =
  "A cluster's feature strengths cannot be edited here (miServer refuses it): use the intensity dial, or import an " +
  'updated definition.';

interface ClusterEditDialogProps {
  cluster: ClusterSummary | null;
  saes: SAEInfo[];
  attached: AttachedSae[];
  onClose: () => void;
  /** Called with the changed fields only. */
  onSave: (changes: UpdateProfileRequest) => Promise<unknown> | void;
  isSaving?: boolean;
}

function DialogBody({ cluster, saes, attached, onClose, onSave, isSaving }:
  Omit<ClusterEditDialogProps, 'cluster'> & { cluster: ClusterSummary }) {
  const [name, setName] = useState(cluster.name);
  const [description, setDescription] = useState(cluster.description ?? '');
  const [binding, setBinding] = useState<BoundSaeChoice>({ saeId: cluster.sae_id ?? '', layer: cluster.layer ?? null });
  const [errors, setErrors] = useState<Record<string, string>>({});

  const changes = (): UpdateProfileRequest => {
    const out: UpdateProfileRequest = {};
    if (name.trim() !== cluster.name) out.name = name.trim();
    if (description.trim() !== (cluster.description ?? '')) out.description = description.trim();
    const bindingChanged = binding.saeId !== '' && (
      binding.saeId !== (cluster.sae_id ?? '') || binding.layer !== (cluster.layer ?? null));
    if (bindingChanged) {
      out.sae_id = binding.saeId;
      if (binding.layer != null) out.layer = binding.layer;
    }
    return out;
  };
  const changed = changes();
  const nothingChanged = Object.keys(changed).length === 0;

  const save = async () => {
    const next: Record<string, string> = {};
    if (!name.trim()) next.name = 'A name is required';
    else if (name.trim().length > 100) next.name = 'At most 100 characters';
    if (description.trim().length > 500) next.description = 'At most 500 characters';
    if ('sae_id' in changed && (binding.layer == null || Number.isNaN(binding.layer))) {
      next.binding = 'Give the layer the SAE is attached at';
    }
    setErrors(next);
    if (Object.keys(next).length > 0 || nothingChanged) return;
    try {
      await onSave(changed);
      onClose();
    } catch {
      // The mutation's toast reports it; the dialog stays open so the edit can be corrected.
    }
  };

  return (
    <>
      <div className="stack-y-4">
        <Input
          label="Name"
          value={name}
          data-testid="cluster-edit-name"
          onChange={(e) => setName(e.target.value)}
          error={errors.name}
        />
        <Input
          label="Description"
          value={description}
          data-testid="cluster-edit-description"
          onChange={(e) => setDescription(e.target.value)}
          error={errors.description}
        />
        <BoundSaePicker
          kind="cluster"
          currentSaeId={cluster.sae_id}
          currentLayer={cluster.layer}
          saes={saes}
          attached={attached}
          value={binding}
          onChange={(c) => {
            setBinding(c);
            setErrors({ ...errors, binding: '' });
          }}
          error={errors.binding}
        />
        <p className="text-xs text-slate-500" data-testid="cluster-edit-steering-note">{STEERING_NOT_EDITABLE}</p>
      </div>
      <div className="flex justify-end gap-3 mt-6">
        <Button variant="secondary" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant="primary"
          onClick={() => void save()}
          loading={isSaving}
          disabled={nothingChanged}
          leftIcon={<Save className="w-4 h-4" />}
          data-testid="cluster-edit-save"
        >
          Save
        </Button>
      </div>
    </>
  );
}

export function ClusterEditDialog(props: ClusterEditDialogProps) {
  const { cluster, onClose } = props;
  return (
    <Modal
      id="cluster-edit"
      title={cluster ? `Edit cluster: ${cluster.name}` : 'Edit cluster'}
      isOpen={cluster !== null}
      onClose={onClose}
    >
      {cluster && <DialogBody key={cluster.id} {...props} cluster={cluster} />}
    </Modal>
  );
}
