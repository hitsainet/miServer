import { useState } from 'react';
import { Layers } from 'lucide-react';
import { Button, Card, CardHeader, Input } from '@components/common';
import { ApiError, weightsApi } from '@/services/api';

/**
 * Migration 050 (2026-12-23): apply a LoRA adapter to the served model, or remove it, with no token.
 *
 * The path is relative to a checkpoint root (a miForge adapter directory, e.g. `<run>/adapters/step-000050`). miServer
 * refuses an adapter trained on another base. While one is applied the served identity is the adapter's, so a J-Lens
 * lens fitted on the base reads stale; the Weights card shows which adapter is applied.
 */

type Action = 'apply' | 'remove';

const LABELS: Record<Action, string> = { apply: 'Apply adapter', remove: 'Remove adapter' };

export function OperatorAdapterActions() {
  const [path, setPath] = useState('');
  const [busy, setBusy] = useState<Action | null>(null);
  const [outcome, setOutcome] = useState<{ ok: boolean; text: string } | null>(null);

  const run = async (action: Action) => {
    setBusy(action);
    setOutcome(null);
    try {
      if (action === 'apply') await weightsApi.applyAdapter(path.trim());
      else await weightsApi.removeAdapter();
      setOutcome({ ok: true, text: `${LABELS[action]}: done.` });
    } catch (e) {
      const text = e instanceof ApiError ? `${e.code}: ${e.message}` : (e as Error).message;
      setOutcome({ ok: false, text: `${LABELS[action]} was refused. ${text}` });
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card data-testid="operator-adapter-actions">
      <CardHeader title="LoRA adapter" icon={<Layers className="w-5 h-5 text-slate-400" />} />
      <div className="stack-y-3 text-xs">
        <p className="text-slate-400">
          Applies an adapter to the served model until it is removed. It must have been trained on the served model.
          Mounted J-Lens lenses read stale while it is applied.
        </p>
        <Input inputSize="sm" label="Adapter path (relative to a checkpoint root)" aria-label="Operator adapter path"
          value={path} onChange={(e) => setPath(e.target.value)} placeholder="run-42/adapters/step-000050" />
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="secondary" disabled={!path.trim() || busy !== null}
            loading={busy === 'apply'} onClick={() => void run('apply')}>
            {LABELS.apply}
          </Button>
          <Button size="sm" variant="secondary" disabled={busy !== null} loading={busy === 'remove'}
            onClick={() => void run('remove')}>
            {LABELS.remove}
          </Button>
        </div>
        {outcome && (
          <p role={outcome.ok ? 'status' : 'alert'} className={outcome.ok ? 'text-emerald-300' : 'text-red-300'}>
            {outcome.text}
          </p>
        )}
      </div>
    </Card>
  );
}
