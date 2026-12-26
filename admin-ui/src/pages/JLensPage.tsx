/**
 * JLensPage (ENH-016 046, FR-046.28): J-Lens lenses on the served model. Import a lens fitted in miWorkbench, see its
 * validation and miWorkbench's gate, grant or revoke an override per use class, mount and unmount it, and read what
 * the model is poised to say at each layer through it. The page refetches on `jlens:changed`, so a change an AI agent
 * made (once approved on the Approvals page) or the server made (a lens gone stale, a file changed) shows at once.
 *
 * 047 (watchlists) and 048 (intervention profiles, `InterventionProfilesPanel`) add their panels below the readout.
 */

import { useMemo, useState } from 'react';
import { Microscope } from 'lucide-react';

import { Card } from '@components/common';
import { HelpLink } from '@/components/help';
import {
  ImportLensDialog,
  HubDocumentsPanel,
  InterventionProfilesPanel,
  LensDetailDrawer,
  LensesPanel,
  ReadoutPanel,
  WatchlistsPanel,
} from '@components/jlens';
import { useJLens } from '@hooks/useJLens';
import { useJLensProfiles } from '@hooks/useJLensProfiles';
import { useWatchlists } from '@hooks/useWatchlists';
import type { JLensStatusLens } from '@/types/jlens';

export function JLensPage() {
  const {
    lenses,
    isLoading,
    status,
    importLens,
    isImporting,
    mountLens,
    isMounting,
    unmountLens,
    isUnmounting,
    deleteLens,
    isDeleting,
    grantOverride,
    isGranting,
    revokeOverride,
    isRevoking,
    readout,
    isReading,
  } = useJLens();
  const profiles = useJLensProfiles();
  const [showImport, setShowImport] = useState(false);
  const [detailId, setDetailId] = useState<string | null>(null);
  const [watchlistId, setWatchlistId] = useState<string | null>(null);
  const watch = useWatchlists(watchlistId);

  const statusById = useMemo(() => {
    const out: Record<string, JLensStatusLens> = {};
    for (const s of status?.lenses ?? []) out[s.lens_id] = s;
    return out;
  }, [status]);

  // A standing `intervene` override per lens, for the profiles panel's gate column.
  const interveneOverride = useMemo(() => {
    const out: Record<string, boolean> = {};
    for (const s of status?.lenses ?? []) out[s.lens_id] = !!s.overrides?.intervene;
    return out;
  }, [status]);

  const detail = detailId ? lenses.find((l) => l.id === detailId) : undefined;

  return (
    <div className="stack-y-6" data-testid="jlens-page">
      <div className="flex items-start justify-between gap-4">
        <div>
          {/* <h2>: the header's <h1> titles this page (ENH-004). */}
          <h2 className="text-xl font-semibold text-slate-100 flex items-center gap-2">
            <Microscope className="w-5 h-5 text-cyan-400" />
            J-Lens
          </h2>
          <p className="text-sm text-slate-400 mt-1 max-w-3xl">
            A J-Lens lens, fitted in miWorkbench, reads what the served model is poised to say at each layer. Import a
            lens, mount it on the resident model, and read through it. Watching and intervening with a lens need
            miWorkbench&apos;s gate to open, or your override.
          </p>
        </div>
        <HelpLink topic="jlens" label="How lenses work" />
      </div>

      {status?.weights_may_change && (
        <p data-testid="jlens-weights-may-change" className="text-xs text-yellow-400">
          A trainer is attached to the served weights: a commit will make every mounted lens stale.
        </p>
      )}

      <Card>
        <LensesPanel
          lenses={lenses}
          status={statusById}
          isLoading={isLoading}
          onImport={() => setShowImport(true)}
          onDetails={setDetailId}
          onMount={mountLens}
          onUnmount={unmountLens}
          onDelete={deleteLens}
          busy={isMounting || isUnmounting || isDeleting}
        />
      </Card>

      <Card>
        <ReadoutPanel lenses={lenses} onReadout={readout} isReading={isReading} />
      </Card>

      <Card>
        <WatchlistsPanel
          watchlists={watch.watchlists}
          lensStatus={statusById}
          detail={watch.detail}
          selectedId={watchlistId}
          onSelect={setWatchlistId}
          events={watch.events}
          liveEvents={watch.liveEvents}
          isLoading={watch.isLoading}
          onImport={watch.importWatchlist}
          onArm={watch.armWatchlist}
          onDisarm={watch.disarmWatchlist}
          onDelete={watch.deleteWatchlist}
          onClearEvents={watch.clearWatchEvents}
          busy={watch.busy}
          isArming={watch.isArming}
          isImporting={watch.isImporting}
        />
      </Card>

      <Card>
        <InterventionProfilesPanel
          profiles={profiles.profiles}
          isLoading={profiles.isLoading}
          interveneOverride={interveneOverride}
          getProfile={profiles.getProfile}
          onImport={profiles.importProfile}
          onActivate={profiles.activateProfile}
          onDeactivate={profiles.deactivateProfile}
          onSetScope={profiles.setProfileScope}
          onRename={profiles.renameProfile}
          onDelete={profiles.deleteProfile}
          busy={profiles.isDeactivating || profiles.isDeleting || profiles.isActivating}
          isImporting={profiles.isImporting}
          isActivating={profiles.isActivating}
        />
      </Card>

      <Card>
        <HubDocumentsPanel />
      </Card>

      {detail && (
        <LensDetailDrawer
          lens={detail}
          status={statusById[detail.id]}
          onClose={() => setDetailId(null)}
          onGrant={grantOverride}
          onRevoke={revokeOverride}
          busy={isGranting || isRevoking}
        />
      )}

      <ImportLensDialog
        open={showImport}
        onClose={() => setShowImport(false)}
        onImport={importLens}
        isImporting={isImporting}
      />
    </div>
  );
}

export default JLensPage;
