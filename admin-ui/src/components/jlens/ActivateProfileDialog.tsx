/**
 * Activate a J-Lens intervention profile (ENH-016 048, FR-048.5, FR-048.10, FR-048.23): what will change (primitive,
 * layers, positions, the lens's gate), the layer budget with its acknowledgement, and a reason kept with the
 * activation. A refusal stays in the dialog with its code, its details and the next step; a layer contention names
 * every incumbent (kind, name, id, layers), because the operator's next step is to deactivate one of them.
 *
 * The operator's own click applies at once; an AI agent's activation waits on the Approvals page.
 */

import { useState } from 'react';
import { Zap } from 'lucide-react';

import { Button, Modal } from '@components/common';
import { ApiError } from '@/services/api';
import type { JLensIncumbent, JLensProfileActivateRequest, JLensProfileDetail, JLensProfileSummary } from '@/types/jlens';
import { GateBadge } from './GateBadge';
import { RefusalNotice } from './RefusalNotice';
import { budgetSentence, incumbentKindLabel, primitiveLabel, PRIMITIVE_FORMULA } from './jlensText';

const REASON_MAX = 500;

function incumbentsOf(error: unknown): JLensIncumbent[] {
  if (!(error instanceof ApiError) || error.code !== 'JLENS_LAYER_CONTENTION') return [];
  const d = error.details ?? {};
  const all = Array.isArray(d.all_incumbents) ? (d.all_incumbents as JLensIncumbent[]) : [];
  if (all.length) return all;
  return d.incumbent ? [d.incumbent as JLensIncumbent] : [];
}

function budgetOf(
  profile: JLensProfileSummary | JLensProfileDetail,
  error: unknown,
): { requested: number; budget: number | null; source: string | null } {
  if (error instanceof ApiError && error.code === 'JLENS_LAYER_BUDGET') {
    const d = error.details ?? {};
    return {
      requested: Number(d.requested ?? profile.layers.length),
      budget: d.budget == null ? null : Number(d.budget),
      source: typeof d.source === 'string' ? d.source : null,
    };
  }
  const b = 'budget' in profile ? profile.budget : null;
  return { requested: b?.requested ?? profile.layers.length, budget: b?.budget ?? null, source: b?.source ?? null };
}

export interface ActivateProfileDialogProps {
  open: boolean;
  profile: JLensProfileSummary | JLensProfileDetail;
  onClose: () => void;
  onActivate: (args: { profileId: string; body: JLensProfileActivateRequest }) => Promise<unknown>;
  isActivating?: boolean;
}

export function ActivateProfileDialog({ open, profile, onClose, onActivate, isActivating = false }: ActivateProfileDialogProps) {
  const [acknowledged, setAcknowledged] = useState(false);
  const [reason, setReason] = useState('');
  const [refusal, setRefusal] = useState<unknown>(null);

  const { requested, budget, source } = budgetOf(profile, refusal);
  const overBudget = budget != null && requested > budget;
  const budgetRefused = refusal instanceof ApiError && refusal.code === 'JLENS_LAYER_BUDGET';
  const incumbents = incumbentsOf(refusal);

  const submit = async () => {
    setRefusal(null);
    const body: JLensProfileActivateRequest = { acknowledge_layer_budget: acknowledged };
    if (reason.trim()) body.reason = reason.trim();
    try {
      await onActivate({ profileId: profile.id, body });
      onClose();
    } catch (e) {
      setRefusal(e);
    }
  };

  return (
    <Modal id="jlens-profile-activate" isOpen={open} onClose={onClose} title={`Activate ${profile.name}`} size="lg">
      <div className="stack-y-4 text-sm text-slate-300" data-testid="jlens-activate">
        <p>
          Activating changes what the served model writes on every request: the{' '}
          <strong>{primitiveLabel(profile.primitive)}</strong> primitive on layers{' '}
          <span data-testid="jlens-activate-layers" className="font-mono">{profile.layers.join(', ')}</span>
          {profile.layers_stated ? '' : ' (the default for a swap that states none: the lens\'s workspace band, or the deepest quarter it fitted when it has no band report)'}
          , at {profile.positions} positions. Each request reports it in its steering header; a request can opt out by
          asking to run unsteered.
        </p>
        <p className="font-mono text-xs text-slate-400" title="The primitive's formula">
          {PRIMITIVE_FORMULA[profile.primitive] ?? profile.primitive}
        </p>
        <p className="flex items-center gap-2">
          Lens gate: <GateBadge gate={profile.lens_gate ?? 'ungated'} />
        </p>

        <div data-testid="jlens-activate-budget" data-over={overBudget || budgetRefused ? 'true' : 'false'}>
          <p>This profile {budgetSentence(requested, budget, source)}.</p>
          {(overBudget || budgetRefused) && (
            <label className="mt-2 flex items-start gap-2" title="Recorded on the profile, in the log and in the answer">
              <input
                type="checkbox"
                data-testid="jlens-activate-ack"
                checked={acknowledged}
                onChange={(e) => setAcknowledged(e.target.checked)}
                className="mt-0.5"
              />
              <span>
                I acknowledge this profile intervenes on more layers than the budget. The acknowledgement is stored with
                the activation.
              </span>
            </label>
          )}
        </div>

        <label className="block">
          <span className="text-xs text-slate-400">Reason (optional, kept with the activation)</span>
          <textarea
            data-testid="jlens-activate-reason"
            value={reason}
            maxLength={REASON_MAX}
            onChange={(e) => setReason(e.target.value)}
            rows={2}
            className="mt-1 w-full rounded-control border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-200"
          />
        </label>

        {incumbents.length > 0 && (
          <div data-testid="jlens-activate-incumbents" className="text-xs">
            <p className="font-semibold text-slate-200">Held by:</p>
            <ul className="mt-1 list-disc pl-5">
              {incumbents.map((i, n) => (
                <li key={`${i.kind}-${i.id ?? n}`} data-testid={`jlens-incumbent-${i.id ?? n}`}>
                  {incumbentKindLabel(i.kind)} {i.name ?? i.id ?? ''}
                  {i.id && i.name ? <span className="font-mono text-slate-400"> ({i.id})</span> : null}
                  {i.layers?.length ? <span> on layers {i.layers.join(', ')}</span> : null}
                </li>
              ))}
            </ul>
          </div>
        )}

        {refusal != null && (
          <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="jlens-activate-refusal" />
        )}

        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button
            data-testid="jlens-activate-submit"
            onClick={() => void submit()}
            disabled={isActivating || (budgetRefused && !acknowledged)}
          >
            <Zap className="w-4 h-4" />
            Activate
          </Button>
        </div>
      </div>
    </Modal>
  );
}
