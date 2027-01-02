/**
 * ClusterCard (Feature 8) — one imported cluster: identity, members, bound
 * state, warnings, narrative (collapsible markdown-ish text), the lambda
 * intensity slider, and activate/export actions.
 */

import { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Download,
  Pencil,
  Play,
  Square,
  Trash2,
} from 'lucide-react';
import { Badge, Button, SteeringConventions } from '@components/common';
import type { ClusterSummary } from '@/types/clusters';

/** The last activation refusal for this cluster (train S-5): the message, and the details miServer sent with it
 *  (`declared_weights_sha256`, `attached_weights_sha256`, `attached_sae_id`, `import_sae_id`, ...). */
export interface ActivationRefusal {
  code?: string;
  message: string;
  details?: Record<string, unknown>;
}

function shortHash(value: unknown): string | null {
  return typeof value === 'string' && value ? `${value.slice(0, 12)}…` : null;
}

interface ClusterCardProps {
  cluster: ClusterSummary;
  onActivate: () => void;
  onDeactivate: () => void;
  onSetIntensity: (intensity: number) => void;
  onExport: () => void;
  onDelete?: () => void;
  /** S-5: opens the Edit dialog (name, description, bound SAE). */
  onEdit?: () => void;
  activationRefusal?: ActivationRefusal | null;
  onToggleSensing?: (enabled: boolean) => void;
  isActivating?: boolean;
  isDeactivating?: boolean;
  isDeleting?: boolean;
}

export function ClusterCard({
  cluster,
  onActivate,
  onDeactivate,
  onSetIntensity,
  onExport,
  onDelete,
  onEdit,
  activationRefusal,
  onToggleSensing,
  isActivating,
  isDeactivating,
  isDeleting,
}: ClusterCardProps) {
  const [showNarrative, setShowNarrative] = useState(false);
  const [pendingIntensity, setPendingIntensity] = useState<number | null>(null);

  const intensity = pendingIntensity ?? cluster.intensity;
  // Authored safe envelope (server-enforced); dial-off (0) is always allowed.
  const [rangeLo, rangeHi] =
    cluster.intensity_range?.length === 2 ? cluster.intensity_range : [0, 2];
  const sliderMin = Math.min(0, rangeLo);
  const sliderMax = Math.max(rangeHi, 0);

  return (
    <div
      className={`p-4 rounded-card border transition-colors ${
        cluster.is_active
          ? 'bg-green-500/5 border-green-500/30'
          : 'bg-slate-800/30 border-slate-700/50 hover:border-slate-600/50'
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-medium text-slate-100 truncate">{cluster.name}</span>
            {cluster.display_token && (
              <Badge variant="primary">{cluster.display_token}</Badge>
            )}
            {cluster.is_active && <Badge variant="success">active</Badge>}
            {!cluster.bound && <Badge variant="warning">unbound</Badge>}
            {cluster.hub_ref && <Badge variant="default">hub</Badge>}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {cluster.member_count} member{cluster.member_count === 1 ? '' : 's'}
            {cluster.sae_id && <span className="font-mono"> · SAE {cluster.sae_id}</span>}
            {cluster.layer != null && ` · L${cluster.layer}`}
            {cluster.model_id && ` · ${cluster.model_id}`}
            {cluster.hub_ref && ` · ${cluster.hub_ref.repo_id}@${cluster.hub_ref.revision}`}
            {cluster.budget_b != null && (
              <span className="font-mono"> · B {cluster.budget_b.toFixed(2)}</span>
            )}
            {cluster.formula_id && (
              <span className="font-mono text-slate-500"> · {cluster.formula_id}</span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {onToggleSensing && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => onToggleSensing(!cluster.sensing_enabled)}
              title={
                cluster.sensing_enabled
                  ? 'Sensing enabled — co-activation events are recorded while this cluster is active. Click to disable.'
                  : 'Enable co-activation sensing (arms while this cluster is active with an SAE attached)'
              }
              data-testid="sensing-toggle"
            >
              <Activity
                className={`w-4 h-4 ${
                  cluster.sensing_enabled ? 'text-emerald-400' : 'text-slate-500'
                }`}
              />
            </Button>
          )}
          {onEdit && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onEdit}
              title="Edit the name, description or bound SAE (the next activation is judged against the definition's weights)"
              aria-label={`Edit cluster ${cluster.name}`}
              data-testid="edit-cluster"
            >
              <Pencil className="w-4 h-4" />
            </Button>
          )}
          <Button
            variant="ghost"
            size="sm"
            onClick={onExport}
            title="Export portable definition (.cluster.json)"
          >
            <Download className="w-4 h-4" />
          </Button>
          {onDelete && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onDelete}
              disabled={isDeleting}
              title={
                cluster.is_active
                  ? 'Delete cluster (deactivates and clears live steering first)'
                  : 'Delete cluster'
              }
              aria-label={`Delete cluster ${cluster.name}`}
            >
              <Trash2 className="w-4 h-4 text-red-400/80" />
            </Button>
          )}
          {cluster.is_active ? (
            <Button
              variant="secondary"
              size="sm"
              onClick={onDeactivate}
              disabled={isDeactivating}
            >
              <Square className="w-4 h-4 mr-1" />
              Deactivate
            </Button>
          ) : (
            <Button
              variant="primary"
              size="sm"
              onClick={onActivate}
              disabled={isActivating}
              title={
                cluster.bound
                  ? 'Apply all members at their tuned strengths'
                  : 'Unbound — activating binds this cluster against the attached SAE (blocked server-side if incompatible)'
              }
            >
              <Play className="w-4 h-4 mr-1" />
              Activate
            </Button>
          )}
        </div>
      </div>

      {(cluster.members?.length ?? 0) > 0 && (
        <div className="mt-2 flex flex-wrap gap-1">
          {cluster.members!.map(([idx, label, strength]) => (
            <span
              key={idx}
              title={`#${idx} · strength ${strength}`}
              className="inline-flex items-center gap-1 rounded-full bg-slate-800/80 px-1.5 py-0.5 text-[10px] text-slate-300"
            >
              <span className="font-mono text-slate-500">#{idx}</span>
              {label && <span className="max-w-[140px] truncate">{label}</span>}
            </span>
          ))}
          {cluster.member_count > cluster.members!.length && (
            <span className="px-1.5 py-0.5 text-[10px] text-slate-500">
              +{cluster.member_count - cluster.members!.length} more
            </span>
          )}
        </div>
      )}

      {cluster.warnings.length > 0 && (
        <div className="mt-2 stack-y-1">
          {cluster.warnings.map((w) => (
            <div key={w} className="flex items-start gap-1.5 text-xs text-amber-400/90">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {activationRefusal && (
        <div
          role="alert"
          data-testid="activation-refusal"
          className="mt-2 p-2 rounded-control border border-red-500/30 bg-red-500/5 text-xs text-red-300 stack-y-1"
        >
          <div className="flex items-start gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Activation refused{activationRefusal.code ? ` (${activationRefusal.code})` : ''}: {activationRefusal.message}
            </span>
          </div>
          {(() => {
            const d = activationRefusal.details ?? {};
            const rows: [string, string | null][] = [
              ['Definition built on weights', shortHash(d.declared_weights_sha256)],
              ['Attached SAE weights', shortHash(d.attached_weights_sha256)],
              ['Attached SAE', typeof d.attached_sae_id === 'string' ? d.attached_sae_id : null],
              ['Bound before', 'import_sae_id' in d ? (typeof d.import_sae_id === 'string' ? d.import_sae_id : 'by an edit (no import compared)') : null],
            ];
            const shown = rows.filter(([, v]) => v !== null);
            return shown.length > 0 ? (
              <dl className="pl-5 grid grid-cols-[auto_1fr] gap-x-2 font-mono text-[10px] text-red-200/80">
                {shown.map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt>{k}</dt>
                    <dd>{v}</dd>
                  </div>
                ))}
              </dl>
            ) : null;
          })()}
        </div>
      )}

      {/* Intensity dial — values are stored at λ=1; the server scales them and REFUSES a value beyond ±300
          or outside the authored range (ENH-018 049: it used to clamp) */}
      <div className="mt-2">
        <SteeringConventions maxServable={cluster.max_servable_intensity} />
      </div>
      <div className="mt-3 flex items-center gap-3">
        <span className="text-xs text-slate-400 font-mono w-16">λ {intensity.toFixed(2)}</span>
        <input
          type="range"
          min={sliderMin}
          max={sliderMax}
          step={0.05}
          value={intensity}
          aria-label={`Intensity for ${cluster.name}`}
          className="flex-1 accent-cyan-500"
          onChange={(e) => setPendingIntensity(parseFloat(e.target.value))}
          onMouseUp={() => {
            if (pendingIntensity !== null && pendingIntensity !== cluster.intensity) {
              onSetIntensity(pendingIntensity);
            }
            setPendingIntensity(null);
          }}
          onTouchEnd={() => {
            if (pendingIntensity !== null && pendingIntensity !== cluster.intensity) {
              onSetIntensity(pendingIntensity);
            }
            setPendingIntensity(null);
          }}
          onBlur={() => {
            // Keyboard users adjust with arrows then Tab away — commit on blur.
            if (pendingIntensity !== null && pendingIntensity !== cluster.intensity) {
              onSetIntensity(pendingIntensity);
            }
            setPendingIntensity(null);
          }}
        />
      </div>

      {cluster.description && (
        <div className="mt-2">
          <button
            className="flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
            onClick={() => setShowNarrative(!showNarrative)}
          >
            {showNarrative ? (
              <ChevronDown className="w-3 h-3" />
            ) : (
              <ChevronRight className="w-3 h-3" />
            )}
            Narrative
          </button>
          {showNarrative && (
            <p className="mt-1 text-xs text-slate-300 whitespace-pre-wrap max-h-48 overflow-y-auto border-l-2 border-slate-700 pl-3">
              {cluster.description}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
