import { TrendingUp, TrendingDown, Activity, RotateCcw } from 'lucide-react';
import { featureColor } from '@/utils/featureColors';
import { Button, Card, CardHeader, EmptyState } from '@components/common';
import type { FeatureStatistics } from '@/types';

interface StatisticsPanelProps {
  statistics: FeatureStatistics[];
  title?: string;
  topK?: number;
  /** ENH-014 PW1 FR-9: reset the running statistics (after a confirmation). */
  onReset?: () => void;
  isResetting?: boolean;
}

/** The confirmation the Reset button asks (exported for its test). */
export const RESET_CONFIRM =
  'Reset the feature statistics? The running counts, means and ranges start again from zero. This cannot be undone.';

function ResetButton({ onReset, isResetting }: { onReset?: () => void; isResetting?: boolean }) {
  if (!onReset) return null;
  return (
    <Button size="sm" variant="secondary" loading={isResetting} leftIcon={<RotateCcw className="w-4 h-4" />}
      onClick={() => { if (window.confirm(RESET_CONFIRM)) onReset(); }}>
      Reset statistics
    </Button>
  );
}

export function StatisticsPanel({
  statistics,
  title = 'Feature Statistics',
  topK,
  onReset,
  isResetting,
}: StatisticsPanelProps) {
  if (statistics.length === 0) {
    return (
      <Card>
        <CardHeader
          title={title}
          icon={<Activity className="w-5 h-5 text-slate-400" />}
          action={<ResetButton onReset={onReset} isResetting={isResetting} />}
        />
        <EmptyState
          icon={<Activity className="w-8 h-8" />}
          title="No statistics available"
          description="Statistics will appear after processing some requests"
        />
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader
        title={title}
        subtitle={
          topK
            ? `Top ${statistics.length} by mean activation`
            : `${statistics.length} feature${statistics.length !== 1 ? 's' : ''} tracked`
        }
        icon={<Activity className="w-5 h-5 text-slate-400" />}
        action={<ResetButton onReset={onReset} isResetting={isResetting} />}
      />

      <div className="stack-y-3 max-h-80 overflow-y-auto pr-1">
        {statistics.map((stat) => {
          const c = featureColor(stat.feature_idx);
          return (
          <div
            key={stat.feature_idx}
            className={`p-2 rounded-card border ${c.border} ${c.bg}`}
          >
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-1.5">
                <span className={`w-2 h-2 rounded-full ${c.dot}`} />
                <span className={`font-mono text-sm font-semibold ${c.text}`}>
                  #{stat.feature_idx}
                </span>
              </div>
              <span className="text-xs text-slate-500 font-mono">
                n {stat.count}
              </span>
            </div>

            <div className="grid grid-cols-4 gap-3">
              <StatValue
                label="Mean"
                value={stat.mean}
                icon={<Activity className="w-3 h-3" />}
              />
              <StatValue
                label="Std Dev"
                value={stat.std}
                icon={<Activity className="w-3 h-3" />}
              />
              <StatValue
                label="Min"
                value={stat.min}
                icon={<TrendingDown className="w-3 h-3" />}
                colorClass="text-red-400"
              />
              <StatValue
                label="Max"
                value={stat.max}
                icon={<TrendingUp className="w-3 h-3" />}
                colorClass="text-green-400"
              />
            </div>
          </div>
          );
        })}
      </div>
    </Card>
  );
}

interface StatValueProps {
  label: string;
  value: number;
  icon?: React.ReactNode;
  colorClass?: string;
}

function StatValue({ label, value, icon, colorClass = 'text-slate-300' }: StatValueProps) {
  return (
    <div className="text-center">
      <div className="flex items-center justify-center gap-1 text-slate-500 mb-1">
        {icon}
        <span className="text-xs">{label}</span>
      </div>
      <span className={`font-mono text-sm font-semibold ${colorClass}`}>
        {value.toFixed(3)}
      </span>
    </div>
  );
}

interface CompactStatsProps {
  mean: number;
  std: number;
  min: number;
  max: number;
}

export function CompactStats({ mean, std, min, max }: CompactStatsProps) {
  return (
    <div className="flex items-center gap-4 text-xs">
      <span className="text-slate-500">
        Mean: <span className="text-slate-300 font-mono">{mean.toFixed(3)}</span>
      </span>
      <span className="text-slate-500">
        Std: <span className="text-slate-300 font-mono">{std.toFixed(3)}</span>
      </span>
      <span className="text-slate-500">
        Range: <span className="text-red-400 font-mono">{min.toFixed(3)}</span>
        {' - '}
        <span className="text-green-400 font-mono">{max.toFixed(3)}</span>
      </span>
    </div>
  );
}
