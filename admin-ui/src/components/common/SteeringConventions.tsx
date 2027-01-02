/**
 * ENH-018 049 (FR-049.11, .14, .15): what miServer serves a steering document as. miServer serves only scope `all`
 * (every position) and unit `raw_decoder_absolute`; a document stating anything else is refused at import, so every
 * stored cluster, circuit and profile is served this way. `maxServable` is the import answer's information-only
 * `max_servable_intensity`: a serve above it is refused, never clamped.
 */

export const SERVED_SCOPE = 'all';
export const SERVED_UNIT = 'raw_decoder_absolute';

export function SteeringConventions({ maxServable }: { maxServable?: number | null }) {
  return (
    <div data-testid="steering-conventions" className="text-[11px] text-slate-500">
      Scope <span className="font-mono text-slate-400">{SERVED_SCOPE}</span> (every position) · unit{' '}
      <span className="font-mono text-slate-400">{SERVED_UNIT}</span>
      {maxServable != null && (
        <>
          {' '}· largest servable intensity{' '}
          <span data-testid="max-servable" className="font-mono text-slate-400">
            {maxServable.toFixed(2)}
          </span>{' '}
          (above it is refused, never clamped)
        </>
      )}
    </div>
  );
}
