/**
 * ClustersPage (Feature 8) — imported mistudio.cluster-definition/v1
 * documents as one-click steering profiles: list, import (paste/file/HF),
 * activate with the hard compatibility gate, dial lambda, export.
 */

import { useState } from 'react';
import { Boxes, Plus } from 'lucide-react';
import { useClusters } from '@hooks/useClusters';
import { ClusterCard, ClusterEditDialog, ClusterImportDialog } from '@components/clusters';
import type { ActivationRefusal } from '@components/clusters';
import { useSaeChoices } from '@hooks/useSaeChoices';
import { ApiError } from '@/services/api';
import type { ClusterSummary } from '@/types/clusters';
import { SensingPanel } from '@components/clusters/sensing';
import { useSensingToggle } from '@hooks/useSensing';
import { Button, Card, EmptyState, Spinner } from '@components/common';

export function ClustersPage() {
  const {
    clusters,
    isLoading,
    importClusters,
    isImporting,
    hubImport,
    activateCluster,
    isActivating,
    deactivateCluster,
    isDeactivating,
    deleteCluster,
    isDeleting,
    setIntensity,
    exportCluster,
    updateCluster,
    isUpdating,
  } = useClusters();
  const { setEnabled: setSensingEnabled } = useSensingToggle();

  const [showImport, setShowImport] = useState(false);
  // S-5: the cluster being edited, and the last activation refusal per cluster. A toast fades; the refusal (e.g. the
  // late-bind 422 naming both weights hashes) stays on the card until the next success or a new binding.
  const [editing, setEditing] = useState<ClusterSummary | null>(null);
  const [refusals, setRefusals] = useState<Record<string, ActivationRefusal>>({});
  const { saes, attached } = useSaeChoices(editing !== null || clusters.length > 0);

  const clearRefusal = (id: string) =>
    setRefusals((r) => {
      if (!(id in r)) return r;
      const next = { ...r };
      delete next[id];
      return next;
    });

  const activate = async (id: string) => {
    try {
      await activateCluster(id);
      clearRefusal(id);
    } catch (error) {
      const e = error as Error;
      setRefusals((r) => ({
        ...r,
        [id]: {
          message: e.message,
          code: e instanceof ApiError ? e.code : undefined,
          details: e instanceof ApiError ? e.details : undefined,
        },
      }));
    }
  };

  return (
    <div className="stack-y-6">
      <div className="flex items-center justify-between">
        <div>
          {/* <h2>: the header's <h1> titles this page (ENH-004). */}
          <h2 className="text-xl font-semibold text-slate-100 flex items-center gap-2">
            <Boxes className="w-5 h-5 text-cyan-400" />
            Clusters
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Imported cluster definitions — tuned in miWorkbench or shared on Hugging Face —
            steer all members together at their authored strengths.
          </p>
        </div>
        <Button variant="primary" onClick={() => setShowImport(true)}>
          <Plus className="w-4 h-4 mr-1" />
          Import
        </Button>
      </div>

      <Card>
        {isLoading ? (
          <div className="flex justify-center py-12">
            <Spinner />
          </div>
        ) : clusters.length === 0 ? (
          <EmptyState
            icon={<Boxes className="w-8 h-8" />}
            title="No clusters imported"
            description="Import a .cluster.json exported from miWorkbench, or browse public cluster packs on Hugging Face."
            action={
              <Button variant="primary" onClick={() => setShowImport(true)}>
                Import a cluster
              </Button>
            }
          />
        ) : (
          <div className="stack-y-3">
            {clusters.map((c) => (
              <ClusterCard
                key={c.id}
                cluster={c}
                onActivate={() => void activate(c.id)}
                onEdit={() => setEditing(c)}
                // S-5 review: a refusal is stale once the cluster is active (activated from the MCP server, the
                // Profiles API or another tab), so an active card never shows one.
                activationRefusal={c.is_active ? null : refusals[c.id] ?? null}
                onDeactivate={() => deactivateCluster(c.id).catch(() => {})}
                onSetIntensity={(intensity) => setIntensity({ id: c.id, intensity }).catch(() => {})}
                onExport={() => void exportCluster(c.id, c.name)}
                onDelete={() => {
                  const detail = c.is_active
                    ? ' It is currently ACTIVE — steering will be cleared.'
                    : '';
                  if (window.confirm(`Delete cluster "${c.name}"? This also removes its sensing events.${detail}`)) {
                    deleteCluster(c.id).catch(() => {});
                  }
                }}
                onToggleSensing={(enabled) => setSensingEnabled(c.id, enabled)}
                isActivating={isActivating}
                isDeactivating={isDeactivating}
                isDeleting={isDeleting}
              />
            ))}
          </div>
        )}
      </Card>

      <Card>
        <SensingPanel />
      </Card>

      <ClusterEditDialog
        cluster={editing}
        saes={saes}
        attached={attached}
        onClose={() => setEditing(null)}
        onSave={async (changes) => {
          if (!editing) return;
          await updateCluster({ id: editing.id, changes });
          if ('sae_id' in changes) clearRefusal(editing.id);
        }}
        isSaving={isUpdating}
      />

      <ClusterImportDialog
        open={showImport}
        onClose={() => setShowImport(false)}
        onImport={importClusters}
        onHubImport={hubImport}
        isImporting={isImporting}
      />
    </div>
  );
}
