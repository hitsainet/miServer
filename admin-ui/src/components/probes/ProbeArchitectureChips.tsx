/**
 * 055 (ENH-019): what kind of head a probe has, in chips.
 *
 * A linear probe shows nothing by default: every probe before 055 is linear, and a chip on every
 * one of them would say nothing. A nonlinear one shows its type, one chip per capability it has
 * (each with a `title` saying what it means), and its parameter count.
 */

import type { Probe } from '@/types/probe';

export const TYPE_LABELS: Record<string, string> = {
  linear: 'Linear',
  mlp: 'MLP',
  barrier_mlp: 'Barrier MLP',
};

const CAPABILITY_HELP: Record<string, { label: string; title: string }> = {
  streamable: {
    label: 'streamable',
    title: 'Scored on each token as it is generated, not only once generation ends.',
  },
  differentiable: {
    label: 'differentiable',
    title: 'Its score has a gradient with respect to the activations it reads.',
  },
  steerable: {
    label: 'steerable',
    title: 'Can guide generation. Steering is armed separately from monitoring.',
  },
};

export function architectureType(probe: Pick<Probe, 'architecture_type'>): string {
  return probe.architecture_type ?? 'linear';
}

export function ProbeArchitectureChips({
  probe,
  showLinear = false,
}: {
  probe: Pick<Probe, 'architecture_type' | 'capabilities' | 'parameter_count'>;
  showLinear?: boolean;
}) {
  const type = architectureType(probe);
  if (type === 'linear' && !showLinear) return null;
  const capabilities = Object.entries(probe.capabilities ?? {}).filter(([, on]) => on === true);
  return (
    <span className="flex flex-wrap items-center gap-1" data-testid="probe-architecture">
      <span
        data-testid="probe-architecture-type"
        className="px-2 py-0.5 rounded-full text-[10px] bg-violet-900/50 text-violet-200"
        title={`Probe head architecture: ${type}`}
      >
        {TYPE_LABELS[type] ?? type}
      </span>
      {capabilities.map(([name]) => (
        <span
          key={name}
          data-testid={`probe-capability-${name}`}
          className="px-2 py-0.5 rounded-full text-[10px] border border-slate-600 text-slate-300"
          title={CAPABILITY_HELP[name]?.title ?? name}
        >
          {CAPABILITY_HELP[name]?.label ?? name}
        </span>
      ))}
      {typeof probe.parameter_count === 'number' && (
        <span data-testid="probe-parameter-count" className="text-[10px] text-slate-400">
          {probe.parameter_count.toLocaleString('en-US')} parameters
        </span>
      )}
    </span>
  );
}
