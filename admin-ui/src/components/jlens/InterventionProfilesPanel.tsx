/**
 * Intervention profiles (ENH-016 048, FR-048.23): J-Lens profiles exported from miWorkbench and served here. Each
 * row shows the name, primitive, lens, layers, the lens's gate, whether the profile is active and how many requests
 * it has served. Import takes one `miworkbench.jlens-intervention-profile/v1` document; Activate opens the dialog
 * (budget acknowledgement, reason); Deactivate is one click; Delete asks first. A refusal stays on screen with its
 * code, details and next step.
 *
 * An active profile changes what the served model writes on the layers it holds. It is steering: the panel reports
 * what is changed and where, never why the model answers as it does (BR-020).
 */

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Upload } from 'lucide-react';

import { Badge, Button } from '@components/common';
import { HelpLink } from '@/components/help';
import {
  JLENS_OPEN_GATES,
  type JLensProfileActivateRequest,
  type JLensProfileDetail,
  type JLensProfileScope,
  type JLensProfileSummary,
} from '@/types/jlens';
import { ActivateProfileDialog } from './ActivateProfileDialog';
import { GateBadge } from './GateBadge';
import { ProfileDetailDrawer } from './ProfileDetailDrawer';
import { RefusalNotice } from './RefusalNotice';
import { deactivatedExplanation, deleteProfileConfirm, primitiveLabel } from './jlensText';

export interface InterventionProfilesPanelProps {
  profiles: JLensProfileSummary[];
  isLoading?: boolean;
  /** lens id → whether a standing `intervene` override exists for it (from `GET /api/jlens/status`). */
  interveneOverride?: Record<string, boolean>;
  getProfile: (profileId: string) => Promise<JLensProfileDetail>;
  onImport: (document: Record<string, unknown>) => Promise<unknown>;
  onActivate: (args: { profileId: string; body: JLensProfileActivateRequest }) => Promise<unknown>;
  onDeactivate: (profileId: string) => Promise<unknown>;
  /** Set an inactive profile's scope (`block_output` or `write`). */
  onSetScope?: (args: { profileId: string; scope: JLensProfileScope }) => Promise<unknown>;
  /** Rename a profile, active or not (G1, 2026-12-19). */
  onRename?: (args: { profileId: string; name: string }) => Promise<unknown>;
  onDelete: (profileId: string) => Promise<unknown>;
  busy?: boolean;
  isImporting?: boolean;
  isActivating?: boolean;
}

export function InterventionProfilesPanel({
  profiles,
  isLoading = false,
  interveneOverride = {},
  getProfile,
  onImport,
  onActivate,
  onDeactivate,
  onSetScope,
  onRename,
  onDelete,
  busy = false,
  isImporting = false,
  isActivating = false,
}: InterventionProfilesPanelProps) {
  const [showImport, setShowImport] = useState(false);
  const [docText, setDocText] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<unknown>(null);
  const [detailId, setDetailId] = useState<string | null>(null);
  const [activateId, setActivateId] = useState<string | null>(null);

  const openId = detailId ?? activateId;
  const detailQuery = useQuery({
    queryKey: ['jlens', 'profiles', 'detail', openId],
    queryFn: () => getProfile(openId as string),
    enabled: openId != null,
  });
  const detail = detailQuery.data && detailQuery.data.id === openId ? detailQuery.data : undefined;
  const activating = activateId ? (detail ?? profiles.find((p) => p.id === activateId)) : undefined;

  const run = async (call: () => Promise<unknown>) => {
    setRefusal(null);
    try {
      await call();
    } catch (e) {
      setRefusal(e);
    }
  };

  const submitImport = async () => {
    setProblem(null);
    let doc: unknown;
    try {
      doc = JSON.parse(docText);
    } catch (e) {
      setProblem(`That is not valid JSON: ${e instanceof Error ? e.message : 'parse error'}`);
      return;
    }
    if (typeof doc !== 'object' || doc === null || Array.isArray(doc)) {
      setProblem('A profile document is a JSON object.');
      return;
    }
    setRefusal(null);
    try {
      await onImport(doc as Record<string, unknown>);
      setDocText('');
      setShowImport(false);
    } catch (e) {
      setRefusal(e);
    }
  };

  return (
    <div className="stack-y-3" data-testid="jlens-profiles">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-base font-semibold text-slate-100">Intervention profiles</h3>
          <p className="text-xs text-slate-400 max-w-3xl">
            A profile changes what the served model writes on the layers it names, through a lens fitted in
            miWorkbench. While active it holds those layers: no circuit, SAE profile, cluster or manual steer may use
            them. Activating needs the lens mounted and its gate open, or an intervene override.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <HelpLink topic="jlens-profiles" label="How profiles work" />
          <Button size="sm" data-testid="jlens-profile-import-open" onClick={() => setShowImport((v) => !v)}
            title="Paste a profile document exported from miWorkbench">
            <Upload className="w-4 h-4" />
            Import profile
          </Button>
        </div>
      </div>

      {showImport && (
        <div className="stack-y-2" data-testid="jlens-profile-import">
          <label className="block text-xs text-slate-400">
            Profile document (kind miworkbench.jlens-intervention-profile/v1). Its lens must be imported here first; the
            directions are checked against the served model when one is resident.
            <textarea
              data-testid="jlens-profile-import-text"
              value={docText}
              onChange={(e) => setDocText(e.target.value)}
              rows={6}
              className="mt-1 w-full rounded-control border border-slate-700 bg-slate-900 px-2 py-1.5 font-mono text-xs text-slate-200"
            />
          </label>
          {problem && <p role="alert" className="text-xs text-red-300">{problem}</p>}
          <div className="flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => setShowImport(false)}>Cancel</Button>
            <Button size="sm" data-testid="jlens-profile-import-submit" disabled={!docText.trim() || isImporting}
              onClick={() => void submitImport()}>
              Import
            </Button>
          </div>
        </div>
      )}

      {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="jlens-profile-refusal" />}

      {isLoading ? (
        <p className="text-sm text-slate-400">Loading profiles…</p>
      ) : profiles.length === 0 ? (
        <p data-testid="jlens-profiles-empty" className="text-sm text-slate-400">
          No intervention profiles. Export one from miWorkbench&apos;s J-Lens intervention panel and import it here.
        </p>
      ) : (
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-slate-400">
            <tr>
              <th className="py-1">Name</th>
              <th>Primitive</th>
              <th>Lens</th>
              <th title="0-based block indices">Layers</th>
              <th>Gate</th>
              <th>State</th>
              <th title="Requests this profile changed">Served</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {profiles.map((p) => {
              const why = p.active ? null : deactivatedExplanation(p.deactivated_reason);
              const stale = !!p.deactivated_reason?.startsWith('stale:');
              const needsOverride = !JLENS_OPEN_GATES.has(p.lens_gate ?? 'ungated') && !interveneOverride[p.lens_id];
              return (
                <tr key={p.id} data-testid={`jlens-profile-row-${p.id}`} className="border-t border-slate-800 align-top">
                  <td className="py-1.5">
                    {p.name}
                    <span className="block font-mono text-xs text-slate-500">{p.id}</span>
                  </td>
                  <td>{primitiveLabel(p.primitive)}</td>
                  <td className="font-mono text-xs">{p.lens_id}</td>
                  <td className="font-mono text-xs">{p.layers.join(', ')}</td>
                  <td>
                    <GateBadge gate={p.lens_gate ?? 'ungated'} />
                    {needsOverride && !p.active && (
                      <span data-testid={`jlens-profile-needs-override-${p.id}`} className="block text-xs text-amber-300">
                        needs an intervene override (lens details)
                      </span>
                    )}
                  </td>
                  <td data-testid={`jlens-profile-state-${p.id}`}>
                    <Badge size="sm" variant={p.active ? 'success' : stale ? 'warning' : 'neutral'}>
                      {p.active ? 'active' : stale ? 'stale' : 'inactive'}
                    </Badge>
                    {why && <span className="block text-xs text-slate-400">{why}</span>}
                  </td>
                  <td data-testid={`jlens-profile-served-${p.id}`}>{p.requests_served}</td>
                  <td className="whitespace-nowrap text-right">
                    <Button size="sm" variant="ghost" data-testid={`jlens-profile-details-${p.id}`}
                      onClick={() => setDetailId(p.id)} title="The document's facts, the checks and miWorkbench's record">
                      Details
                    </Button>
                    {p.active ? (
                      <Button size="sm" variant="secondary" disabled={busy} data-testid={`jlens-profile-deactivate-${p.id}`}
                        title="Stop the profile now and release its layers"
                        onClick={() => void run(() => onDeactivate(p.id))}>
                        Deactivate
                      </Button>
                    ) : (
                      <Button size="sm" disabled={busy} data-testid={`jlens-profile-activate-${p.id}`}
                        title="Start changing what the served model writes on these layers"
                        onClick={() => { setRefusal(null); setActivateId(p.id); }}>
                        Activate
                      </Button>
                    )}
                    <Button size="sm" variant="danger" disabled={busy} data-testid={`jlens-profile-delete-${p.id}`}
                      title="Remove the imported document (an active profile is deactivated first)"
                      onClick={() => {
                        if (!window.confirm(deleteProfileConfirm(p.name, p.active))) return;
                        void run(() => onDelete(p.id));
                      }}>
                      Delete
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      {detailId && detail && <ProfileDetailDrawer
          profile={detail}
          onClose={() => setDetailId(null)}
          onSetScope={onSetScope ? async (scope) => {
            await onSetScope({ profileId: detail.id, scope });
            await detailQuery.refetch();
          } : undefined}
          onRename={onRename ? async (name) => {
            await onRename({ profileId: detail.id, name });
            await detailQuery.refetch();
          } : undefined}
        />}

      {activating && (
        <ActivateProfileDialog
          key={activating.id}
          open
          profile={activating}
          onClose={() => setActivateId(null)}
          onActivate={onActivate}
          isActivating={isActivating}
        />
      )}
    </div>
  );
}
