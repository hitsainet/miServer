import { useState, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, Sliders, ShipWheel, Info, Save } from 'lucide-react';
import { useSteering } from '@hooks/useSteering';
import { clusterApi, saeApi } from '@/services/api';
import type { SteeringTarget } from '@/types';
import { useSAE } from '@hooks/useSAE';
import { neuronpediaBaseUrl } from '@/utils/neuronpedia';
import { useModels } from '@hooks/useModels';
import { useProfiles } from '@hooks/useProfiles';
import { useServerStore } from '@stores/serverStore';
import {
  SteeringControls,
  FeatureInput,
  BatchAddForm,
  SteeringSlider,
  BarrierSteeringSection,
} from '@components/steering';
import { Card, CardHeader, Spinner, EmptyState, Button, Modal, Input } from '@components/common';
import { HelpLink } from '@/components/help';

/** 056 (ENH-019): the page holds SAE feature steering and, below it, the Steering barriers section. Barrier
 *  steering needs no SAE, so the section renders whatever the SAE view shows (no model, no SAE, loading). */
export function SteeringPage() {
  return (
    <div className="stack-y-6">
      <SaeSteeringView />
      <BarrierSteeringSection />
    </div>
  );
}

function SaeSteeringView() {
  const navigate = useNavigate();
  // Use hooks to keep queries active and store populated
  // This ensures loadedModel and attachedSAE stay in sync with backend state
  useModels();
  useSAE();
  // Use 'steering' directly instead of 'steeringState' getter for proper Zustand reactivity
  const { loadedModel, attachedSAE, steering: storeSteering } = useServerStore();
  // DEF-8 (operator ENH015-DEF8, train S-7): with several SAEs attached, the operator picks the one the steering
  // routes act on; '' is the default, the first attached (miServer's rule when no SAE is named).
  const { data: attachments } = useQuery({
    queryKey: ['saes', 'attachments'],
    queryFn: () => saeApi.attachments(),
    staleTime: 5000,
  });
  const attachedEntries = attachments?.entries ?? [];
  const [targetKey, setTargetKey] = useState('');
  const chosen = attachedEntries.find((e) => `${e.sae_id}@${e.layer}` === targetKey);
  const target: SteeringTarget = chosen ? { sae_id: chosen.sae_id, layer: chosen.layer } : null;
  const {
    steering: targetSteering,
    isLoading,
    setFeature,
    isSetting,
    batchSetFeatures,
    removeFeature,
    isRemoving,
    clearFeatures,
    isClearing,
    enableSteering,
    disableSteering,
    isEnabling,
    isDisabling,
  } = useSteering(target);
  const steering = target ? targetSteering : storeSteering;
  const { saveCurrentProfile, isSavingCurrent: isCreating } = useProfiles();

  const [saveProfileModal, setSaveProfileModal] = useState(false);
  const [profileName, setProfileName] = useState('');
  const [profileDescription, setProfileDescription] = useState('');

  const features = steering?.features || [];
  // Labels for the sliders: the ACTIVE cluster's member labels (contract-rev
  // meta). Manual features have no labels; chips degrade gracefully.
  const { data: clustersData } = useQuery({
    queryKey: ['clusters'],
    queryFn: () => clusterApi.list(),
    staleTime: 30_000,
  });
  const memberLabels: Record<number, string> = {};
  const activeCluster = clustersData?.clusters.find((c) => c.is_active);
  activeCluster?.members?.forEach(([idx, label]) => {
    if (label) memberLabels[idx] = label;
  });

  const featureCount = features.length;

  // Generate suggested profile name and description
  const suggestedName = useMemo(() => {
    const modelName = loadedModel?.name?.split('/').pop() || 'model';
    const date = new Date().toISOString().slice(0, 10);
    return `${modelName}-steering-${date}`;
  }, [loadedModel]);

  const suggestedDescription = useMemo(() => {
    if (featureCount === 0) return 'Empty steering configuration';
    const featureList = features
      .slice(0, 5)
      .map((f) => `#${f.index} (${f.strength > 0 ? '+' : ''}${f.strength})`)
      .join(', ');
    const suffix = featureCount > 5 ? `, and ${featureCount - 5} more` : '';
    return `Steering configuration with ${featureCount} feature${featureCount !== 1 ? 's' : ''}: ${featureList}${suffix}`;
  }, [features, featureCount]);
  const isEnabled = steering?.enabled || false;

  const handleAddFeature = async (featureIndex: number, strength: number = 1.0) => {
    await setFeature({ index: featureIndex, strength });
  };

  const handleBatchAdd = async (featureList: Array<{ index: number; strength: number }>) => {
    await batchSetFeatures(featureList);
  };

  const handleStrengthChange = async (featureIndex: number, strength: number) => {
    await setFeature({ index: featureIndex, strength });
  };

  const handleRemove = async (featureIndex: number) => {
    await removeFeature(featureIndex);
  };

  const handleToggle = async () => {
    if (isEnabled) {
      await disableSteering();
    } else {
      await enableSteering();
    }
  };

  const handleClear = async () => {
    await clearFeatures();
  };

  const openSaveModal = () => {
    // Pre-fill with suggested values when opening modal
    setProfileName(suggestedName);
    setProfileDescription(suggestedDescription);
    setSaveProfileModal(true);
  };

  const handleSaveProfile = async () => {
    const name = profileName.trim() || suggestedName;
    const description = profileDescription.trim() || suggestedDescription;

    // The server's save-current route copies the live steering and records the SAE and layer (S-5).
    await saveCurrentProfile({ name, description });

    setSaveProfileModal(false);
    setProfileName('');
    setProfileDescription('');
  };

  // No model loaded
  if (!loadedModel) {
    return (
      <Card className="border-yellow-500/30 bg-yellow-500/5">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-yellow-400 shrink-0 mt-0.5" />
          <div>
            <h3 className="text-sm font-medium text-yellow-400">No Model Loaded</h3>
            <p className="text-sm text-slate-400 mt-1">
              You need to load a model and attach an SAE before you can configure steering.
            </p>
            <Button
              variant="primary"
              size="sm"
              className="mt-3"
              onClick={() => navigate('/models')}
            >
              Go to Models
            </Button>
          </div>
        </div>
      </Card>
    );
  }

  // No SAE attached
  if (!attachedSAE) {
    return (
      <Card className="border-yellow-500/30 bg-yellow-500/5">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-yellow-400 shrink-0 mt-0.5" />
          <div>
            <h3 className="text-sm font-medium text-yellow-400">No SAE Attached</h3>
            <p className="text-sm text-slate-400 mt-1">
              You need to attach an SAE to the loaded model before you can configure steering.
            </p>
            <Button
              variant="primary"
              size="sm"
              className="mt-3"
              onClick={() => navigate('/sae')}
            >
              Go to SAE
            </Button>
          </div>
        </div>
      </Card>
    );
  }

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-64">
        <Spinner size="lg" />
      </div>
    );
  }

  return (
    <div className="stack-y-6">
      {/* DEF-8: which attached SAE this page steers (a choice only when several are attached). */}
      {(attachedEntries.length > 1 || steering?.sae_id) && (
        <div className="flex flex-wrap items-center gap-3 text-sm text-slate-300" data-testid="steering-target">
          {attachedEntries.length > 1 && (
            <label className="flex items-center gap-2">
              Steer through
              <select aria-label="Steer through" value={targetKey} onChange={(e) => setTargetKey(e.target.value)}
                className="bg-slate-800 text-slate-200 rounded-control px-2 py-1">
                <option value="">The first attached SAE</option>
                {attachedEntries.map((e) => (
                  <option key={`${e.sae_id}@${e.layer}`} value={`${e.sae_id}@${e.layer}`}>
                    {e.sae_id} (layer {e.layer})
                  </option>
                ))}
              </select>
            </label>
          )}
          {steering?.sae_id && (
            <span>Steering is on {steering.sae_id}, layer {steering.layer ?? '?'}</span>
          )}
        </div>
      )}

      {/* ENH-018 049: the unit strengths are in and the range, with its source; beyond it is refused, never clamped */}
      {steering?.range && (
        <p data-testid="steering-range" className="text-xs text-slate-400">
          Strengths are in <span className="font-mono">{steering.strength_unit ?? 'raw_decoder_absolute'}</span>{' '}
          (a multiple of the feature's decoder row). Largest served value ±
          <span className="font-mono">{steering.range.value}</span>; a larger one is refused, never clamped
          {steering.range.source?.kind ? ` (source: ${steering.range.source.kind})` : ''}.
        </p>
      )}

      {/* Steering Controls */}
      <SteeringControls
        isEnabled={isEnabled}
        featureCount={featureCount}
        onToggle={handleToggle}
        onClear={handleClear}
        onSaveProfile={openSaveModal}
        isToggling={isEnabling || isDisabling}
        isClearing={isClearing}
      />

      {/* Add Features */}
      <Card>
        <CardHeader
          title="Add Features"
          subtitle="Add feature indices to configure steering"
          icon={<Sliders className="w-5 h-5 text-primary-400" />}
          action={
            <BatchAddForm
              onBatchAdd={handleBatchAdd}
              maxFeatureIndex={attachedSAE.d_sae}
            />
          }
        />
        <FeatureInput
          onAdd={handleAddFeature}
          maxFeatureIndex={attachedSAE.d_sae}
        />
      </Card>

      {/* Feature Sliders */}
      <Card>
        <CardHeader
          title="Active Features"
          subtitle={
            featureCount > 0
              ? activeCluster
                ? `${featureCount} feature${featureCount !== 1 ? 's' : ''} from cluster "${activeCluster.name}"`
                : `${featureCount} feature${featureCount !== 1 ? 's' : ''} configured`
              : 'No features added yet'
          }
        />
        {/* ENH-004: what a strength value means is the question this card raises most. */}
        <div className="-mt-2 mb-3">
          <HelpLink topic="steering" label="How strong should a strength be?" />
        </div>

        {featureCount > 0 ? (
          /* Compact grid: tiles stay elastic INSIDE small cells so many
             features lay out side-by-side instead of full-width rows */
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4 gap-2 items-start">
            {[...features]
              .sort((a, b) => a.index - b.index)
              .map((feature, order) => (
                  <SteeringSlider
                    key={feature.index}
                    featureIndex={feature.index}
                    label={memberLabels[feature.index] ?? undefined}
                    colorOrder={order}
                    layer={attachedSAE?.trained_layer}
                    neuronpediaBase={neuronpediaBaseUrl(attachedSAE)}
                    strength={feature.strength}
                    onStrengthChange={(newStrength) => handleStrengthChange(feature.index, newStrength)}
                    onRemove={() => handleRemove(feature.index)}
                    disabled={isSetting || isRemoving}
                  />
                ))}
          </div>
        ) : (
          <EmptyState
            icon={<ShipWheel className="w-8 h-8" />}
            title="No active steering"
            description="These sliders show whatever steering is currently applied. Activate an imported cluster or a saved profile to populate them, or add feature indices manually above."
            action={
              <div className="flex gap-2">
                <Button variant="primary" size="sm" onClick={() => navigate('/clusters')}>
                  Go to Clusters
                </Button>
                <Button variant="secondary" size="sm" onClick={() => navigate('/profiles')}>
                  Go to Profiles
                </Button>
              </div>
            }
          />
        )}
      </Card>

      {/* Info Section */}
      <Card padding="sm">
        <div className="flex items-start gap-3">
          <Info className="w-5 h-5 text-primary-400 shrink-0 mt-0.5" />
          <div className="text-sm text-slate-400">
            <p className="mb-2">
              <strong className="text-slate-300">Positive values:</strong> Amplify the feature (e.g., +50 to +100 for strong effect)
            </p>
            <p className="mb-2">
              <strong className="text-slate-300">Negative values:</strong> Suppress the feature (e.g., -50 to -100 to reduce behavior)
            </p>
            <p>
              <strong className="text-slate-300">Tip:</strong> Use Neuronpedia to find feature indices and their meanings. Values around ±50-100 typically produce noticeable effects.
            </p>
          </div>
        </div>
      </Card>

      {/* Save Profile Modal */}
      <Modal
        id="save-profile"
        title="Save as Profile"
        isOpen={saveProfileModal}
        onClose={() => setSaveProfileModal(false)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setSaveProfileModal(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={handleSaveProfile}
              disabled={isCreating || featureCount === 0}
              leftIcon={<Save className="w-4 h-4" />}
            >
              {isCreating ? 'Saving...' : 'Save Profile'}
            </Button>
          </>
        }
      >
        <div className="stack-y-4">
          <Input
            label="Profile Name"
            value={profileName}
            onChange={(e) => setProfileName(e.target.value)}
            placeholder={suggestedName}
          />
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1.5">
              Description
            </label>
            <textarea
              className="w-full px-3.5 py-2.5 text-sm bg-slate-800/50 border border-slate-600/50 rounded-control text-slate-200 placeholder-slate-500 focus:outline-hidden focus:border-primary-400/50 transition-colors duration-200 resize-none"
              rows={3}
              value={profileDescription}
              onChange={(e) => setProfileDescription(e.target.value)}
              placeholder={suggestedDescription}
            />
          </div>
          <p className="text-xs text-slate-500">
            This will save your current {featureCount} feature{featureCount !== 1 ? 's' : ''} as a
            reusable profile.
          </p>
        </div>
      </Modal>
    </div>
  );
}

export default SteeringPage;
