/**
 * The probe list's type, model and layer filters (operator request 2026-12-29: "Everywhere there are combined lists
 * of linear and non-linear probes, we need to add ways to filter between the types").
 *
 * Type: All (the default), Linear, Non-linear, then each nonlinear type. "Non-linear" is every type but `linear`; the
 * types are read from the server's live registry (`GET /api/probes/status` `architectures`) and from the probes
 * listed, never from a list kept here, so a type the server registers later gets its own chip with no change here.
 * The same filters are on `GET /api/probes` (`architecture`, `hf_id`, `layer`) for the MCP tools.
 *
 * Model and layer appear only when the list holds more than one of them: a single value filters nothing.
 */

import { architectureType, TYPE_LABELS } from '@/components/probes/ProbeArchitectureChips';
import type { Probe, ProbeArchitectureInfo } from '@/types/probe';

export const ARCHITECTURE_ALL = 'all';
export const ARCHITECTURE_LINEAR = 'linear';
export const ARCHITECTURE_NONLINEAR = 'nonlinear';

export interface ProbeListFilterState {
  /** `all`, `linear`, `nonlinear` or one architecture type. */
  architecture: string;
  /** `null` = every model. */
  hfId: string | null;
  /** `null` = every layer. */
  layer: number | null;
}

export const NO_PROBE_FILTERS: ProbeListFilterState = { architecture: ARCHITECTURE_ALL, hfId: null, layer: null };

/** Every nonlinear type known: the server's registry, plus any type a listed probe has, sorted. */
export function nonlinearTypes(
  probes: ReadonlyArray<Pick<Probe, 'architecture_type'>>,
  registry: ReadonlyArray<ProbeArchitectureInfo> | undefined,
): string[] {
  const types = new Set<string>();
  for (const info of registry ?? []) types.add(info.type);
  for (const probe of probes) types.add(architectureType(probe));
  types.delete(ARCHITECTURE_LINEAR);
  return [...types].sort();
}

/** Whether a probe's head type passes the type filter. */
export function matchesArchitecture(probe: Pick<Probe, 'architecture_type'>, filter: string): boolean {
  const type = architectureType(probe);
  if (filter === ARCHITECTURE_ALL) return true;
  if (filter === ARCHITECTURE_NONLINEAR) return type !== ARCHITECTURE_LINEAR;
  return type === filter;
}

/** Whether a probe passes every filter. */
export function matchesProbeFilters(
  probe: Pick<Probe, 'architecture_type' | 'hf_id' | 'layer'>,
  filters: ProbeListFilterState,
): boolean {
  return (
    matchesArchitecture(probe, filters.architecture) &&
    (filters.hfId === null || probe.hf_id === filters.hfId) &&
    (filters.layer === null || probe.layer === filters.layer)
  );
}

function chipClass(active: boolean): string {
  return `text-xs px-2 py-0.5 rounded-full border ${
    active ? 'border-violet-600 bg-violet-900/40 text-violet-200' : 'border-slate-700 text-slate-400'
  }`;
}

export function ProbeListFilters({
  probes,
  registry,
  value,
  onChange,
}: {
  probes: ReadonlyArray<Probe>;
  registry: ReadonlyArray<ProbeArchitectureInfo> | undefined;
  value: ProbeListFilterState;
  onChange: (next: ProbeListFilterState) => void;
}) {
  const nonlinear = nonlinearTypes(probes, registry);
  const options: Array<{ value: string; label: string }> = [
    { value: ARCHITECTURE_ALL, label: 'All' },
    { value: ARCHITECTURE_LINEAR, label: 'Linear' },
    { value: ARCHITECTURE_NONLINEAR, label: 'Non-linear' },
    ...nonlinear.map((type) => ({ value: type, label: TYPE_LABELS[type] ?? type })),
  ];
  // A remembered type this server no longer lists still shows as selected, so the empty list is explained.
  if (!options.some((o) => o.value === value.architecture)) {
    options.push({ value: value.architecture, label: TYPE_LABELS[value.architecture] ?? value.architecture });
  }
  const models = [...new Set(probes.map((p) => p.hf_id))].sort();
  const layers = [...new Set(probes.map((p) => p.layer))].sort((a, b) => a - b);
  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="probe-type-filter">
      <span className="text-xs text-slate-500">Type</span>
      {options.map(({ value: option, label }) => (
        <button
          key={option}
          type="button"
          aria-pressed={value.architecture === option}
          data-testid={`probe-type-${option}`}
          onClick={() => onChange({ ...value, architecture: option })}
          className={chipClass(value.architecture === option)}
        >
          {label} ({probes.filter((p) => matchesArchitecture(p, option)).length})
        </button>
      ))}
      {models.length > 1 && (
        <select
          aria-label="Model"
          data-testid="probe-model-filter"
          value={value.hfId ?? ''}
          onChange={(e) => onChange({ ...value, hfId: e.target.value === '' ? null : e.target.value })}
          className="text-xs bg-slate-800 border border-slate-700 rounded-control px-2 py-0.5 text-slate-300"
        >
          <option value="">Every model</option>
          {models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
      )}
      {layers.length > 1 && (
        <select
          aria-label="Layer"
          data-testid="probe-layer-filter"
          value={value.layer === null ? '' : String(value.layer)}
          onChange={(e) => onChange({ ...value, layer: e.target.value === '' ? null : Number(e.target.value) })}
          className="text-xs bg-slate-800 border border-slate-700 rounded-control px-2 py-0.5 text-slate-300"
        >
          <option value="">Every layer</option>
          {layers.map((l) => (
            <option key={l} value={String(l)}>
              Layer {l}
            </option>
          ))}
        </select>
      )}
    </div>
  );
}
