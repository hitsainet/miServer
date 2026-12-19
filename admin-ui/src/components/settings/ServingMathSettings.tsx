/**
 * ENH-018 049 (FR-049.25, .26): the Settings page's "Serving math" card. It shows the fix version, the served
 * conventions, every threshold with its source, and what was computed before the fix with where to re-run it.
 * The MCP tools `miserver_get_serving_math` and `miserver_list_rerun_items` are planned (miWorkbench 057-D), not
 * registered yet.
 */

import { useEffect, useState } from 'react';
import { Calculator } from 'lucide-react';
import { Card, CardHeader } from '@components/common';
import { servingMathApi } from '@/services/servingMath';
import type { RerunList, ServingMath } from '@/types/servingMath';

function text(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value);
}

export function ServingMathSettings() {
  const [math, setMath] = useState<ServingMath | null>(null);
  const [rerun, setRerun] = useState<RerunList | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([servingMathApi.get(), servingMathApi.rerun()])
      .then(([m, r]) => {
        if (!cancelled) {
          setMath(m);
          setRerun(r);
        }
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <Card>
      <CardHeader
        title="Serving math"
        subtitle={math ? `Fix version ${math.fix_version}` : 'The conventions this server serves under'}
        icon={<Calculator className="w-5 h-5 text-slate-400" />}
      />
      {error && <p className="text-sm text-red-400">Could not read the serving math: {error}</p>}
      {math && (
        <div className="stack-y-3 text-sm">
          <table className="w-full text-xs" aria-label="Served conventions">
            <tbody>
              {Object.entries(math.conventions).map(([name, value]) => (
                <tr key={name}>
                  <td className="text-slate-400 pr-2">{name}</td>
                  <td className="text-slate-200 font-mono">{text(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table className="w-full text-xs" aria-label="Thresholds and their sources">
            <tbody>
              {math.thresholds.map((t) => (
                <tr key={t.name}>
                  <td className="text-slate-400 pr-2 font-mono">{t.name}</td>
                  <td className="text-slate-200">{t.value}</td>
                  <td className="text-slate-500">
                    {t.source.kind === 'to_be_measured' ? `to be measured (${t.source.ref})` : `${t.source.kind}: ${t.source.ref}`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {rerun && (
        <div className="stack-y-2 text-sm mt-3" aria-label="Re-run list">
          <p className="text-slate-300">Stored numbers computed before fix {rerun.fix_version}</p>
          <ul className="text-xs">
            {rerun.kinds.map((k) => (
              <li key={k.kind}>
                <span className="font-mono">{k.kind}</span>: {k.count}
                {k.count > 0 && (
                  <span className="text-slate-500">
                    {' '}({k.label}; {k.next.ui}, MCP <code>{k.next.tool}</code>)
                  </span>
                )}
              </li>
            ))}
          </ul>
          {rerun.steering_changed.length > 0 && (
            <ul className="text-xs" aria-label="Steering changed">
              {rerun.steering_changed.map((s) => (
                <li key={`${s.kind}-${s.id}`}>
                  {s.kind} {s.id}: {s.outcome === 'now_refused' ? 'now refused' : 'served differently (was clamped at 200)'}
                  {s.max_servable_intensity !== null && ` (largest servable dial ${s.max_servable_intensity})`}
                </li>
              ))}
            </ul>
          )}
          {rerun.refused_saes.length > 0 && (
            <ul className="text-xs" aria-label="SAEs that now refuse">
              {rerun.refused_saes.map((s) => (
                <li key={s.sae_id}>
                  SAE {s.sae_id}: refused ({s.reason})
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Card>
  );
}
