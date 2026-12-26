/**
 * BoundSaePicker (train S-5, operator decision UI-MCP-PARITY): choose the SAE and layer a profile or an imported
 * cluster steers through, saved by `PATCH /api/profiles/{id}` (`sae_id`, `layer`).
 *
 * Shows the current binding, the SAEs miServer holds, and the layer; and, always, what the change means at the next
 * activation. For a cluster that is miServer's late-bind judgement (decision LATE-BIND-SWAP-READING): the
 * activation is judged against the weights the definition was built on, and refused (422) when they differ.
 */

import { AlertTriangle } from 'lucide-react';
import { Input, Select } from '@components/common';
import type { SAEInfo } from '@/types';
import {
  CLUSTER_NOTICE,
  PROFILE_NOTICE,
  currentBindingText,
  defaultLayer,
  type AttachedSae,
  type BoundSaeChoice,
  type BoundSaeKind,
} from './boundSae';

export type { AttachedSae, BoundSaeChoice, BoundSaeKind } from './boundSae';
export { CLUSTER_NOTICE, PROFILE_NOTICE } from './boundSae';

interface BoundSaePickerProps {
  kind: BoundSaeKind;
  currentSaeId?: string | null;
  currentLayer?: number | null;
  saes: SAEInfo[];
  attached?: AttachedSae[];
  value: BoundSaeChoice;
  onChange: (choice: BoundSaeChoice) => void;
  error?: string;
}

export function BoundSaePicker({
  kind,
  currentSaeId,
  currentLayer,
  saes,
  attached = [],
  value,
  onChange,
  error,
}: BoundSaePickerProps) {
  const options = saes.map((s) => {
    const parts = [s.name, s.id];
    if (s.trained_layer != null) parts.push(`trained for layer ${s.trained_layer}`);
    parts.push(s.status);
    return { value: s.id, label: parts.join(' · ') };
  });
  // The current SAE stays selectable even when miServer no longer holds it, so "unchanged" can be expressed.
  if (currentSaeId && !saes.some((s) => s.id === currentSaeId)) {
    options.unshift({ value: currentSaeId, label: `${currentSaeId} · not held by this miServer` });
  }

  return (
    <div className="stack-y-3" data-testid="bound-sae-picker">
      <p className="text-sm text-slate-300" data-testid="bound-sae-current">
        {currentBindingText(currentSaeId, currentLayer)}
      </p>
      <Select
        label="Bound SAE"
        options={options}
        placeholder={saes.length === 0 ? 'miServer holds no SAE' : 'Choose an SAE'}
        value={value.saeId}
        data-testid="bound-sae-select"
        onChange={(e) => {
          const saeId = e.target.value;
          onChange({ saeId, layer: defaultLayer(saeId, saes, attached, currentLayer ?? null) });
        }}
        error={error}
      />
      <Input
        label="Layer"
        type="number"
        min={0}
        value={value.layer ?? ''}
        data-testid="bound-sae-layer"
        onChange={(e) => {
          const raw = e.target.value;
          onChange({ saeId: value.saeId, layer: raw === '' ? null : Number(raw) });
        }}
      />
      <div
        className="flex items-start gap-2 p-3 rounded-control border border-amber-500/30 bg-amber-500/5 text-xs text-amber-300"
        data-testid="bound-sae-notice"
      >
        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
        <span>{kind === 'cluster' ? CLUSTER_NOTICE : PROFILE_NOTICE}</span>
      </div>
    </div>
  );
}
