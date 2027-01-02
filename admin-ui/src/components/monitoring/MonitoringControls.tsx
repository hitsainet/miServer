import { useEffect, useState } from 'react';
import { Power, Pause, Play, Settings } from 'lucide-react';
import { Card, Button, Select, Badge, Input } from '@components/common';
import { useUIStore } from '@stores/uiStore';

interface MonitoringControlsProps {
  isEnabled: boolean;
  topK: number;
  onToggle: () => void;
  onTopKChange: (topK: number) => void;
  isToggling?: boolean;
  disabled?: boolean;
  /** ENH-014 PW1 FR-9: the monitored features (`null` = every feature) and the history size, each saved alone. */
  monitoredFeatures?: number[] | null;
  historySize?: number;
  onFeaturesSave?: (features: number[] | null) => void;
  onHistorySizeSave?: (historySize: number) => void;
}

/** "12, 40 512" -> [12, 40, 512]; null when any part is not a non-negative whole number. */
export function parseFeatureList(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean);
  if (parts.length === 0) return null;
  const out: number[] = [];
  for (const part of parts) {
    if (!/^\d+$/.test(part)) return null;
    out.push(Number(part));
  }
  return out;
}

const topKOptions = [
  { value: '5', label: 'Top 5' },
  { value: '10', label: 'Top 10' },
  { value: '20', label: 'Top 20' },
  { value: '50', label: 'Top 50' },
  { value: '100', label: 'Top 100' },
];

export function MonitoringControls({
  isEnabled,
  topK,
  onToggle,
  onTopKChange,
  isToggling,
  disabled,
  monitoredFeatures = null,
  historySize,
  onFeaturesSave,
  onHistorySizeSave,
}: MonitoringControlsProps) {
  const { isMonitoringPaused, toggleMonitoringPause } = useUIStore();
  const [allFeatures, setAllFeatures] = useState(monitoredFeatures === null);
  const [featureText, setFeatureText] = useState((monitoredFeatures ?? []).join(', '));
  const [historyText, setHistoryText] = useState(historySize !== undefined ? String(historySize) : '');
  useEffect(() => {
    setAllFeatures(monitoredFeatures === null);
    setFeatureText((monitoredFeatures ?? []).join(', '));
  }, [monitoredFeatures]);
  useEffect(() => {
    if (historySize !== undefined) setHistoryText(String(historySize));
  }, [historySize]);
  const parsed = allFeatures ? null : parseFeatureList(featureText);
  const featuresInvalid = !allFeatures && parsed === null;
  const historyValue = Number(historyText);
  const historyInvalid = !/^\d+$/.test(historyText) || historyValue < 1 || historyValue > 1000;

  return (
    <Card>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-3">
            <div
              className={`
                w-3 h-3 rounded-full
                ${isEnabled && !isMonitoringPaused
                  ? 'bg-green-500 animate-pulse'
                  : isEnabled
                    ? 'bg-yellow-500'
                    : 'bg-slate-600'
                }
              `}
            />
            <div>
              <h3 className="text-sm font-medium text-slate-200">
                Feature Monitor
              </h3>
              <p className="text-xs text-slate-500">
                {isEnabled
                  ? isMonitoringPaused
                    ? 'Paused'
                    : 'Capturing activations'
                  : 'Disabled'
                }
              </p>
            </div>
          </div>

          <Badge variant={isEnabled ? (isMonitoringPaused ? 'warning' : 'success') : 'neutral'}>
            {isEnabled ? (isMonitoringPaused ? 'PAUSED' : 'LIVE') : 'OFF'}
          </Badge>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-slate-500" />
            <Select
              value={topK.toString()}
              onChange={(e) => onTopKChange(parseInt(e.target.value, 10))}
              options={topKOptions}
              className="w-28"
              disabled={disabled}
            />
          </div>

          {isEnabled && (
            <Button
              variant="secondary"
              size="sm"
              onClick={toggleMonitoringPause}
              leftIcon={isMonitoringPaused ? <Play className="w-4 h-4" /> : <Pause className="w-4 h-4" />}
            >
              {isMonitoringPaused ? 'Resume' : 'Pause'}
            </Button>
          )}

          <Button
            variant={isEnabled ? 'danger' : 'primary'}
            size="sm"
            onClick={onToggle}
            loading={isToggling}
            disabled={disabled}
            leftIcon={<Power className="w-4 h-4" />}
          >
            {isEnabled ? 'Disable' : 'Enable'}
          </Button>
        </div>
      </div>

      {(onFeaturesSave || onHistorySizeSave) && (
        <div className="mt-4 pt-4 border-t border-slate-800 grid grid-cols-1 md:grid-cols-2 gap-4">
          {onFeaturesSave && (
            <fieldset className="stack-y-2" aria-label="Monitored features">
              <legend className="text-xs font-medium text-slate-300">Monitored features</legend>
              <label className="flex items-center gap-2 text-xs text-slate-400">
                <input type="checkbox" checked={allFeatures} onChange={(e) => setAllFeatures(e.target.checked)}
                  disabled={disabled} aria-label="Every feature" />
                Every feature
              </label>
              {!allFeatures && (
                <Input inputSize="sm" aria-label="Feature numbers" placeholder="12, 40, 512" value={featureText}
                  onChange={(e) => setFeatureText(e.target.value)} disabled={disabled}
                  error={featuresInvalid ? 'Whole numbers, separated by commas or spaces' : undefined} />
              )}
              <Button size="sm" variant="secondary" disabled={disabled || featuresInvalid}
                onClick={() => onFeaturesSave(parsed)}>
                Save features
              </Button>
            </fieldset>
          )}
          {onHistorySizeSave && (
            <div className="stack-y-2">
              <Input inputSize="sm" type="number" min={1} max={1000} label="History size (1 to 1,000 entries)"
                aria-label="History size" value={historyText} onChange={(e) => setHistoryText(e.target.value)}
                disabled={disabled} error={historyInvalid ? 'A whole number from 1 to 1,000' : undefined} />
              <Button size="sm" variant="secondary" disabled={disabled || historyInvalid}
                onClick={() => onHistorySizeSave(historyValue)}>
                Save history size
              </Button>
            </div>
          )}
          <p className="md:col-span-2 text-xs text-slate-500">
            Each control changes only its own setting: top-K, the features and the history size are saved one at a
            time, and none of them turns monitoring on or off.
          </p>
        </div>
      )}
    </Card>
  );
}
