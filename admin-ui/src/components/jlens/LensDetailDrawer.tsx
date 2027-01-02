/**
 * One lens in full (ENH-016 046, FR-046.28): where it came from, validation per class, miWorkbench's gate (with the
 * note a go-at-larger-scale gate carries), the override banner per use class, the identity check at mount, the
 * layers placed per card, the stale state and its reason, a changed file, and the uses of a mounted lens.
 */

import { X } from 'lucide-react';

import { Badge } from '@components/common';
import { HelpLink } from '@/components/help';
import {
  JLENS_USE_CLASSES,
  type JLensDetail,
  type JLensStatusLens,
  type JLensUseClass,
} from '@/types/jlens';
import { OverrideBanner } from './OverrideBanner';
import { GateBadge } from './GateBadge';
import { gateExplanation, staleExplanation } from './jlensText';

const VALIDATION_ORDER = ['STRUCTURAL', 'NAMING', 'ENVELOPE', 'ACCEPTANCE', 'SEMANTIC', 'ROUND_TRIP'];

const VALIDATION_HELP: Record<string, string> = {
  STRUCTURAL: 'The file holds one square matrix per fitted layer, at the width of the model it names, with finite values. Checked at import.',
  NAMING: 'The directory holds exactly one <slug>_jacobian_lens.pt and a config.yaml. Checked at import.',
  ENVELOPE: "The file is no larger than a lens of this width and layer count can be (within miWorkbench's tolerance). Checked at import.",
  ACCEPTANCE:
    "The lens's pass@10 on the reference's multihop prompts is strictly higher than the plain logit lens's, over its fitted layers. Computed here at mount; decides the mount.",
  SEMANTIC:
    "Informational: a known unspoken intermediate appears in the prompt's top tokens at some fitted layer, and in a matched control's at none. Recorded at mount; never refuses it.",
  ROUND_TRIP: "A readout through the lens on the served model answers, on the acceptance set's first prompt. Checked at mount.",
};

function statusVariant(status: string): 'success' | 'danger' | 'warning' | 'neutral' {
  if (status === 'pass') return 'success';
  if (status === 'fail') return 'danger';
  if (status === 'no_verdict') return 'warning';
  return 'neutral';
}

function formatBytes(n: number | null): string {
  if (n == null) return '—';
  if (n >= 2 ** 30) return `${(n / 2 ** 30).toFixed(2)} GiB`;
  if (n >= 2 ** 20) return `${(n / 2 ** 20).toFixed(1)} MiB`;
  return `${n} bytes`;
}

export interface LensDetailDrawerProps {
  lens: JLensDetail;
  status?: JLensStatusLens;
  onClose: () => void;
  onGrant: (args: { lensId: string; useClass: JLensUseClass; reason: string }) => Promise<unknown>;
  onRevoke: (args: { lensId: string; useClass: JLensUseClass }) => Promise<unknown>;
  busy?: boolean;
}

export function LensDetailDrawer({ lens, status, onClose, onGrant, onRevoke, busy }: LensDetailDrawerProps) {
  const validation = lens.validation ?? {};
  const classes = [...VALIDATION_ORDER, ...Object.keys(validation).filter((k) => !VALIDATION_ORDER.includes(k))];
  const placed = Object.entries(lens.placed ?? {});
  const stale = status?.stale ?? lens.stale;
  const staleReason = status?.stale_reason ?? lens.stale_reason;

  return (
    <aside
      role="dialog"
      aria-label={`Lens ${lens.slug ?? lens.id}`}
      data-testid="jlens-detail"
      className="fixed inset-y-0 right-0 z-40 w-full max-w-xl overflow-y-auto border-l border-slate-700 bg-slate-900 p-5 shadow-xl stack-y-4"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-lg font-semibold text-slate-100">{lens.slug ?? lens.id}</h3>
          <p className="font-mono text-xs text-slate-400">{lens.id}</p>
        </div>
        <div className="flex items-center gap-3">
          <HelpLink topic="jlens" />
          <button type="button" onClick={onClose} aria-label="Close" className="text-slate-400 hover:text-slate-200">
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      <section className="stack-y-1 text-sm text-slate-300">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Source</h4>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          <dt className="text-slate-400">From</dt>
          <dd>{lens.source}</dd>
          <dt className="text-slate-400">Model</dt>
          <dd className="font-mono">{lens.model_id ?? '—'}</dd>
          <dt className="text-slate-400" title="The residual width the lens was fitted at">Width</dt>
          <dd>{lens.d_model ?? '—'}</dd>
          <dt className="text-slate-400" title="The 0-based layers the lens has a matrix for">Fitted layers</dt>
          <dd data-testid="jlens-detail-fitted">{lens.fitted_layers?.join(', ') ?? '—'}</dd>
          <dt className="text-slate-400">File</dt>
          <dd>
            {formatBytes(lens.size_bytes)}
            {lens.file_dtype ? `, ${lens.file_dtype}` : ''}
          </dd>
          <dt className="text-slate-400" title="The digest of the file miServer received">Digest</dt>
          <dd className="font-mono break-all">{lens.lens_sha256 ?? 'downloading'}</dd>
          {lens.workbench_lens_sha256 && (
            <>
              <dt className="text-slate-400" title="The digest miWorkbench's gate is bound to (its local copy)">
                miWorkbench digest
              </dt>
              <dd className="font-mono break-all">{lens.workbench_lens_sha256}</dd>
            </>
          )}
        </dl>
        {lens.import_status === 'failed' && (
          <p data-testid="jlens-detail-import-error" className="text-xs text-red-400">
            The import failed: {JSON.stringify(lens.import_error)}
          </p>
        )}
      </section>

      <section className="stack-y-1">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Validation</h4>
        <table className="w-full text-xs" data-testid="jlens-detail-validation">
          <tbody>
            {classes.map((name) => {
              const v = validation[name];
              return (
                <tr key={name} data-testid={`jlens-validation-${name}`} className="border-t border-slate-800">
                  <td className="py-1 pr-2 font-mono text-slate-300" title={VALIDATION_HELP[name]}>
                    {name}
                  </td>
                  <td className="py-1 pr-2">
                    <Badge size="sm" variant={statusVariant(v?.status ?? 'not_run')}>
                      {v?.status ?? 'not_run'}
                    </Badge>
                  </td>
                  <td className="py-1 text-slate-400 break-all">
                    {v?.detail ? JSON.stringify(v.detail) : ''}
                    {v?.case ? ` (case ${v.case})` : ''}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      <section className="stack-y-2">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Gate and overrides</h4>
        <div className="flex items-start gap-2 text-sm text-slate-300">
          <GateBadge gate={lens.lens_gate} />
          <p data-testid="jlens-detail-gate-text">{gateExplanation(lens.lens_gate)}</p>
        </div>
        {lens.workbench_override && (
          <p data-testid="jlens-detail-workbench-override" className="text-xs text-slate-400">
            miWorkbench recorded its own override for this lens. It is shown here and never taken as approval:
            miServer asks for its own.
          </p>
        )}
        {JLENS_USE_CLASSES.map((useClass) => (
          <OverrideBanner
            key={useClass}
            lensId={lens.id}
            useClass={useClass}
            gate={lens.lens_gate}
            override={status?.overrides?.[useClass]}
            onGrant={onGrant}
            onRevoke={onRevoke}
            busy={busy}
          />
        ))}
      </section>

      <section className="stack-y-1 text-sm text-slate-300">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">Mount</h4>
        {lens.mounted ? (
          <>
            <p data-testid="jlens-detail-identity" title="Whether the served weights matched the identity the lens was fitted on, at mount">
              Identity check: {status?.identity_check ?? 'not read'}
              {status?.identity_check === 'not_checked' && (
                <span className="text-slate-400">
                  {' '}
                  (the lens records no weights identity to compare with the served one)
                </span>
              )}
            </p>
            {placed.length === 0 ? (
              <p className="text-xs text-slate-400">No layer is placed yet; a use places the layers it needs.</p>
            ) : (
              <table className="w-full text-xs" data-testid="jlens-detail-placed">
                <thead>
                  <tr className="text-left text-slate-400">
                    <th className="py-1 pr-2 font-normal">Card</th>
                    <th className="py-1 pr-2 font-normal">Layers</th>
                    <th className="py-1 font-normal">Memory</th>
                  </tr>
                </thead>
                <tbody>
                  {placed.map(([card, entry]) => (
                    <tr key={card} className="border-t border-slate-800">
                      <td className="py-1 pr-2 font-mono break-all">{card}</td>
                      <td className="py-1 pr-2">{entry.layers.join(', ')}</td>
                      <td className="py-1">{entry.mb.toFixed(1)} MiB</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {(status?.uses ?? []).length > 0 && (
              <p className="text-xs text-slate-400" data-testid="jlens-detail-uses">
                In use by: {status!.uses.join(', ')}
              </p>
            )}
          </>
        ) : (
          <p className="text-xs text-slate-400">Not mounted.</p>
        )}
        {stale && (
          <p data-testid="jlens-detail-stale" className="text-xs text-yellow-400">
            Stale: {staleExplanation(staleReason)}. Readouts still run and say so; unmount and mount again to read the
            weights now served.
          </p>
        )}
        {lens.file_changed && (
          <p data-testid="jlens-detail-file-changed" className="text-xs text-red-400">
            The file on disk is no longer the imported bytes. The lens was unmounted and its overrides ended; delete
            it and import it again.
          </p>
        )}
      </section>
    </aside>
  );
}
