/**
 * The lens list (ENH-016 046, FR-046.28): each imported lens with its model, source, import state, validation,
 * miWorkbench's gate, mount and placement, stale state and a changed file; Mount, Unmount, Delete and Details.
 * A refusal stays above the table with its code, details and next step until dismissed.
 */

import { useState } from 'react';
import { Info, Plus, Microscope } from 'lucide-react';

import { Badge, Button, EmptyState, Spinner } from '@components/common';
import type { JLensDetail, JLensStatusLens } from '@/types/jlens';
import { GateBadge } from './GateBadge';
import { deleteConfirm, staleExplanation, unmountConfirm } from './jlensText';
import { RefusalNotice } from './RefusalNotice';

function validationSummary(lens: JLensDetail): { text: string; variant: 'success' | 'danger' | 'warning' | 'neutral' } {
  const v = Object.values(lens.validation ?? {});
  if (v.some((c) => c.status === 'fail')) return { text: 'failed', variant: 'danger' };
  if (v.some((c) => c.status === 'no_verdict')) return { text: 'no verdict', variant: 'warning' };
  const passed = v.filter((c) => c.status === 'pass').length;
  return { text: `${passed}/5 passed`, variant: passed === 5 ? 'success' : 'neutral' };
}

export interface LensesPanelProps {
  lenses: JLensDetail[];
  status: Record<string, JLensStatusLens>;
  isLoading: boolean;
  onImport: () => void;
  onDetails: (lensId: string) => void;
  onMount: (args: { lensId: string; placeAll: boolean }) => Promise<unknown>;
  onUnmount: (lensId: string) => Promise<unknown>;
  onDelete: (lensId: string) => Promise<unknown>;
  busy?: boolean;
}

export function LensesPanel({
  lenses,
  status,
  isLoading,
  onImport,
  onDetails,
  onMount,
  onUnmount,
  onDelete,
  busy,
}: LensesPanelProps) {
  const [placeAll, setPlaceAll] = useState(false);
  const [refusal, setRefusal] = useState<{ lensId: string; action: string; error: unknown } | null>(null);

  const run = (lensId: string, action: string, op: () => Promise<unknown>) => {
    setRefusal(null);
    op().catch((error) => setRefusal({ lensId, action, error }));
  };

  return (
    <section className="stack-y-3" data-testid="jlens-lenses">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-200">Lenses</h3>
        <div className="flex items-center gap-3">
          <label
            className="flex items-center gap-1.5 text-xs text-slate-400"
            title="Off: mounting places no layer on a card until a use needs it. On: every fitted layer is placed on its card at mount, each card checked for room first."
          >
            <input
              type="checkbox"
              checked={placeAll}
              onChange={(e) => setPlaceAll(e.target.checked)}
              data-testid="jlens-place-all"
            />
            Place every layer at mount
          </label>
          <Button
            variant="primary"
            size="sm"
            onClick={onImport}
            data-testid="jlens-import-open"
            title="Import a lens from the Hugging Face Hub, a server path, or a miWorkbench handoff document"
          >
            <Plus className="w-4 h-4 mr-1" />
            Import lens
          </Button>
        </div>
      </div>

      {refusal && (
        <div className="stack-y-1">
          <p className="text-xs text-slate-400">
            {refusal.action} of <code className="font-mono">{refusal.lensId}</code> was refused:
          </p>
          <RefusalNotice error={refusal.error} onDismiss={() => setRefusal(null)} />
        </div>
      )}

      {isLoading ? (
        <div className="flex items-center justify-center h-24">
          <Spinner size="lg" />
        </div>
      ) : lenses.length === 0 ? (
        <EmptyState
          icon={<Microscope className="w-6 h-6" />}
          title="No lenses imported"
          description="Import a lens fitted in miWorkbench to read what the served model is poised to say at each layer."
        />
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm" data-testid="jlens-lens-table">
            <thead>
              <tr className="text-left text-xs text-slate-400">
                <th className="py-1.5 pr-3 font-normal">Lens</th>
                <th className="py-1.5 pr-3 font-normal" title="The model the lens was fitted on">Model</th>
                <th className="py-1.5 pr-3 font-normal" title="Five checks: three at import, two at mount">Validation</th>
                <th className="py-1.5 pr-3 font-normal" title="miWorkbench's gate for these bytes">Gate</th>
                <th className="py-1.5 pr-3 font-normal" title="Mounted on the resident model, and the layers placed per card">Mount</th>
                <th className="py-1.5 font-normal" />
              </tr>
            </thead>
            <tbody>
              {lenses.map((lens) => {
                const st = status[lens.id];
                const v = validationSummary(lens);
                const cards = Object.values(lens.placed ?? {});
                const layersPlaced = cards.reduce((n, c) => n + c.layers.length, 0);
                const stale = st?.stale ?? lens.stale;
                const staleReason = st?.stale_reason ?? lens.stale_reason;
                const uses = st?.uses ?? [];
                return (
                  <tr key={lens.id} data-testid={`jlens-row-${lens.id}`} className="border-t border-slate-800 align-top">
                    <td className="py-2 pr-3">
                      <div className="text-slate-100">{lens.slug ?? '(downloading)'}</div>
                      <div className="font-mono text-xs text-slate-500">{lens.id}</div>
                      <div className="text-xs text-slate-400">
                        {lens.source}
                        {lens.import_status !== 'imported' && (
                          <span data-testid={`jlens-import-status-${lens.id}`} className={lens.import_status === 'failed' ? ' text-red-400' : ' text-yellow-400'}>
                            {' '}
                            · {lens.import_status}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2 pr-3 font-mono text-xs text-slate-300">{lens.model_id ?? '—'}</td>
                    <td className="py-2 pr-3">
                      <Badge size="sm" variant={v.variant}>
                        {v.text}
                      </Badge>
                    </td>
                    <td className="py-2 pr-3">
                      <GateBadge gate={lens.lens_gate} />
                    </td>
                    <td className="py-2 pr-3 text-xs text-slate-300 stack-y-1">
                      <div data-testid={`jlens-mounted-${lens.id}`}>
                        {lens.mounted
                          ? `mounted · ${layersPlaced} layer${layersPlaced === 1 ? '' : 's'} on ${cards.length} card${cards.length === 1 ? '' : 's'}`
                          : 'not mounted'}
                      </div>
                      {stale && (
                        <div data-testid={`jlens-stale-${lens.id}`} className="text-yellow-400" title={staleExplanation(staleReason)}>
                          stale: {staleReason ?? 'weights changed'}
                        </div>
                      )}
                      {lens.file_changed && (
                        <div data-testid={`jlens-file-changed-${lens.id}`} className="text-red-400" title="The file on disk is no longer the imported bytes; delete the lens and import it again">
                          file changed on disk
                        </div>
                      )}
                    </td>
                    <td className="py-2">
                      <div className="flex flex-wrap justify-end gap-1.5">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => onDetails(lens.id)}
                          data-testid={`jlens-details-${lens.id}`}
                          title="Validation per class, the gate and overrides, the identity check, placement per card"
                        >
                          <Info className="w-4 h-4" />
                          <span className="sr-only">Details of {lens.slug ?? lens.id}</span>
                        </Button>
                        {lens.mounted ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={busy}
                            data-testid={`jlens-unmount-${lens.id}`}
                            title="Stop every use of the lens and release its layers and host copy"
                            onClick={() => {
                              if (!window.confirm(unmountConfirm(lens, uses))) return;
                              run(lens.id, 'Unmount', () => onUnmount(lens.id));
                            }}
                          >
                            Unmount
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={busy || lens.import_status !== 'imported' || lens.file_changed}
                            data-testid={`jlens-mount-${lens.id}`}
                            title="Mount on the resident model: checks the file, the weights it was fitted on, then runs the semantic and round-trip checks. Needs the lens's model loaded."
                            onClick={() => run(lens.id, 'Mount', () => onMount({ lensId: lens.id, placeAll }))}
                          >
                            Mount
                          </Button>
                        )}
                        <Button
                          variant="danger"
                          size="sm"
                          disabled={busy || lens.mounted}
                          data-testid={`jlens-delete-${lens.id}`}
                          title={lens.mounted ? 'Unmount the lens before deleting it' : 'Delete the lens, its validation results and its managed file'}
                          onClick={() => {
                            if (!window.confirm(deleteConfirm(lens))) return;
                            run(lens.id, 'Delete', () => onDelete(lens.id));
                          }}
                        >
                          Delete
                        </Button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
