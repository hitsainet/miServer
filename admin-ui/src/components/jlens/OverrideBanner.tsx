/**
 * The override banner for one use class of one lens (ENH-016 046, FR-046.12, FR-046.13, FR-046.28).
 *
 * Three states: miWorkbench's gate opens the use (nothing to override); an override stands (who granted it, when,
 * the approval it is recorded under, the reason, and Revoke); or the gate blocks the use and none stands (a reason
 * and Grant). Revoking stops every use the override allowed, so it asks first. miWorkbench's own override, carried
 * in a handoff, is shown elsewhere and never taken as approval here.
 */

import { useState } from 'react';
import { ShieldAlert, ShieldCheck, ShieldOff } from 'lucide-react';

import { Button } from '@components/common';
import { JLENS_OPEN_GATES, type JLensOverride, type JLensUseClass } from '@/types/jlens';
import { RefusalNotice } from './RefusalNotice';
import { USE_CLASS_HELP, revokeConfirm } from './jlensText';

export interface OverrideBannerProps {
  lensId: string;
  useClass: JLensUseClass;
  gate: string;
  override: JLensOverride | null | undefined;
  onGrant: (args: { lensId: string; useClass: JLensUseClass; reason: string }) => Promise<unknown>;
  onRevoke: (args: { lensId: string; useClass: JLensUseClass }) => Promise<unknown>;
  busy?: boolean;
}

export function OverrideBanner({ lensId, useClass, gate, override, onGrant, onRevoke, busy }: OverrideBannerProps) {
  const [reason, setReason] = useState('');
  const [refusal, setRefusal] = useState<unknown>(null);
  const testId = `jlens-override-${useClass}`;

  if (JLENS_OPEN_GATES.has(gate)) {
    return (
      <div data-testid={testId} data-state="open" className="flex items-start gap-2 text-sm text-slate-300">
        <ShieldCheck className="w-4 h-4 mt-0.5 text-green-400 shrink-0" aria-hidden="true" />
        <p>
          <span className="font-semibold capitalize">{useClass}</span>: miWorkbench&apos;s gate opens this use; no
          override is needed.
        </p>
      </div>
    );
  }

  if (override) {
    return (
      <div
        data-testid={testId}
        data-state="override"
        className="rounded-control border border-yellow-500/40 bg-yellow-500/10 p-3 text-sm text-slate-200 stack-y-2"
      >
        <p className="flex items-start gap-2">
          <ShieldAlert className="w-4 h-4 mt-0.5 text-yellow-400 shrink-0" aria-hidden="true" />
          <span>
            <span className="font-semibold capitalize">{useClass}</span> is allowed by an override although the gate
            reads <code className="font-mono">{gate}</code>. Granted by {override.requested_by} at{' '}
            <time dateTime={override.approved_at}>{override.approved_at}</time>, recorded as approval{' '}
            <code className="font-mono" data-testid={`${testId}-approval`}>{override.approval_id}</code>.
          </span>
        </p>
        <p className="text-xs text-slate-300">
          Reason: <span data-testid={`${testId}-reason`}>{override.reason}</span>
        </p>
        <div className="flex items-center gap-2">
          <Button
            variant="danger"
            size="sm"
            disabled={busy}
            data-testid={`${testId}-revoke`}
            title="End this override. Every watchlist or profile it allowed stops at once."
            onClick={() => {
              if (!window.confirm(revokeConfirm(useClass))) return;
              setRefusal(null);
              onRevoke({ lensId, useClass }).catch(setRefusal);
            }}
          >
            Revoke
          </Button>
        </div>
        {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId={`${testId}-refusal`} />}
      </div>
    );
  }

  return (
    <div data-testid={testId} data-state="blocked" className="rounded-control border border-slate-700 p-3 text-sm stack-y-2">
      <p className="flex items-start gap-2 text-slate-300">
        <ShieldOff className="w-4 h-4 mt-0.5 text-slate-400 shrink-0" aria-hidden="true" />
        <span>
          <span className="font-semibold capitalize">{useClass}</span> is blocked: the gate reads{' '}
          <code className="font-mono">{gate}</code>. {USE_CLASS_HELP[useClass]} An override allows it anyway, and keeps
          your reason beside it.
        </span>
      </p>
      <div className="flex items-center gap-2">
        <input
          type="text"
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          aria-label={`Reason for the ${useClass} override`}
          title="Why this lens may be used without an open gate. Kept with the override and shown on the Approvals page history."
          placeholder="Reason (required)"
          maxLength={1000}
          data-testid={`${testId}-reason-input`}
          className="flex-1 rounded-control border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
        />
        <Button
          variant="secondary"
          size="sm"
          disabled={busy || !reason.trim()}
          data-testid={`${testId}-grant`}
          title="Allow this use of the lens although miWorkbench's gate does not open it. Recorded as your own approval."
          onClick={() => {
            setRefusal(null);
            onGrant({ lensId, useClass, reason: reason.trim() })
              .then(() => setReason(''))
              .catch(setRefusal);
          }}
        >
          Grant override
        </Button>
      </div>
      {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId={`${testId}-refusal`} />}
    </div>
  );
}
