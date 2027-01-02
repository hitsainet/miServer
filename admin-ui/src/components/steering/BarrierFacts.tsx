/**
 * 056 (ENH-019) FR-056.6/.7/.48: the describer's facts (IC-056-8 keys) in the dialog's three groups. One
 * component for the Arm to steer dialog and the Approvals card, so an approver reads what the operator reads.
 * Every value is a React text node (objects through `factText`).
 */

export const FACT_GROUPS: ReadonlyArray<{ id: string; title: string; keys: readonly string[] }> = [
  { id: 'guards', title: 'What it guards', keys: ['probe', 'architecture', 'acceptance', 'lineage', 'parity', 'model'] },
  {
    id: 'steers',
    title: 'How it steers',
    keys: [
      'layer', 'merge_rule', 'kappa', 'delta', 'alpha', 'alpha_range', 'alpha_recommended', 'incumbents',
      'alpha_composed', 'scope', 'throughput', 'failure',
    ],
  },
  { id: 'costs', title: 'What it costs', keys: ['cost'] },
];

export const FACT_LABELS: Record<string, string> = {
  probe: 'Barrier probe',
  architecture: 'Architecture',
  acceptance: 'Acceptance figures',
  lineage: 'Lineage',
  parity: 'Parity',
  model: 'Model',
  layer: 'Layer (0-based)',
  merge_rule: 'Merge rule',
  kappa: 'κ',
  delta: 'δ',
  alpha: 'α requested',
  alpha_range: 'α range',
  alpha_recommended: 'α recommended',
  incumbents: 'Also armed to steer at this layer',
  alpha_composed: 'Composed α',
  scope: 'Scope',
  throughput: 'Throughput',
  failure: 'If steering fails',
  cost: 'Measured cost',
};

/** One value in words: `name (id)` for a named object, `key value · key value` for another, a line per listed object. */
export function factText(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(4)));
  if (typeof value !== 'object') return String(value);
  if (Array.isArray(value)) {
    if (value.length === 0) return 'none';
    return value.map(factText).join(value.some((v) => typeof v === 'object' && v !== null) ? '\n' : ', ');
  }
  const { name, id, ...rest } = value as Record<string, unknown>;
  if (name !== undefined && id !== undefined && Object.keys(rest).length === 0) return `${factText(name)} (${factText(id)})`;
  return Object.entries(value as Record<string, unknown>)
    .map(([k, v]) => {
      const listed = Array.isArray(v) && v.some((x) => typeof x === 'object' && x !== null);
      return `${k.replace(/_/g, ' ')}${listed ? ':\n' : ' '}${factText(v)}`;
    })
    .join(' · ');
}

export function BarrierFacts({ facts }: { facts: Record<string, unknown> }) {
  const known = new Set(FACT_GROUPS.flatMap((g) => g.keys));
  const other = Object.keys(facts).filter((k) => !known.has(k));
  const groups = [
    ...FACT_GROUPS.map((g) => ({ ...g, keys: g.keys.filter((k) => k in facts) })),
    { id: 'other', title: 'Other facts', keys: other },
  ].filter((g) => g.keys.length > 0);

  return (
    <div className="stack-y-3" data-testid="barrier-facts">
      {groups.map((g) => (
        <section key={g.id} data-testid={`barrier-facts-${g.id}`}>
          <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{g.title}</h4>
          <dl className="mt-1 grid grid-cols-1 gap-x-4 gap-y-1 sm:grid-cols-[minmax(8rem,auto)_1fr]">
            {g.keys.map((key) => (
              <div key={key} className="contents" data-testid={`barrier-fact-${key}`}>
                <dt className="text-slate-500">{FACT_LABELS[key] ?? key}</dt>
                <dd className="whitespace-pre-wrap break-words text-slate-200">{factText(facts[key])}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
    </div>
  );
}

export default BarrierFacts;
