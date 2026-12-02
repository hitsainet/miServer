import { useState } from 'react';
import { KeyRound } from 'lucide-react';
import { Button, Card, CardHeader, Input } from '@components/common';
import { ApiError, weightsApi } from '@/services/api';

/**
 * ENH-014 PW1 FR-22 (BRD D9): the three weights actions that need the operator token: apply an adapter, remove it,
 * and clear a stale attachment. Agents have no tool for these (they hold no operator token).
 *
 * THE TOKEN IS NEVER STORED. It lives in this component's state only while it is typed, is sent once as
 * `Authorization: Bearer <token>` with the one request an action makes, and the field is emptied after the
 * request whatever the answer. Nothing here writes to localStorage, sessionStorage, a store or the query cache.
 *
 * Shown beside the read-only Weights card, which stays without buttons (Feature 31, FR-31.16.2).
 */

type Action = 'load' | 'unload' | 'clear';

const LABELS: Record<Action, string> = {
  load: 'Apply adapter',
  unload: 'Remove adapter',
  clear: 'Clear stale attachment',
};

export function WeightsOperatorActions() {
  const [token, setToken] = useState('');
  const [path, setPath] = useState('');
  const [busy, setBusy] = useState<Action | null>(null);
  const [outcome, setOutcome] = useState<{ ok: boolean; text: string } | null>(null);

  const run = async (action: Action) => {
    const sending = token;
    setBusy(action);
    setOutcome(null);
    try {
      if (action === 'load') await weightsApi.loadAdapter(sending, path.trim());
      else if (action === 'unload') await weightsApi.unloadAdapter(sending);
      else await weightsApi.clearStale(sending);
      setOutcome({ ok: true, text: `${LABELS[action]}: done.` });
    } catch (e) {
      const text = e instanceof ApiError ? `${e.code}: ${e.message}` : (e as Error).message;
      setOutcome({ ok: false, text: `${LABELS[action]} was refused. ${text}` });
    } finally {
      // Whatever the answer: the token does not outlive the request.
      setToken('');
      setBusy(null);
    }
  };

  const noToken = token.trim() === '';
  return (
    <Card data-testid="weights-operator-actions">
      <CardHeader title="Weights: operator token actions" icon={<KeyRound className="w-5 h-5 text-slate-400" />} />
      <div className="stack-y-3 text-xs">
        <p className="text-slate-400">
          These need the operator token. It is sent once with the action and is not kept: type it again for each
          action. A model lease held by another holder refuses the adapter actions.
        </p>
        <Input inputSize="sm" type="password" autoComplete="off" label="Operator token" aria-label="Operator token"
          value={token} onChange={(e) => setToken(e.target.value)} />
        <Input inputSize="sm" label="Adapter path (relative to a checkpoint root)" aria-label="Adapter path"
          value={path} onChange={(e) => setPath(e.target.value)} placeholder="run-42/adapter" />
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="secondary" disabled={noToken || !path.trim() || busy !== null}
            loading={busy === 'load'} onClick={() => void run('load')}>
            {LABELS.load}
          </Button>
          <Button size="sm" variant="secondary" disabled={noToken || busy !== null} loading={busy === 'unload'}
            onClick={() => void run('unload')}>
            {LABELS.unload}
          </Button>
          <Button size="sm" variant="secondary" disabled={noToken || busy !== null} loading={busy === 'clear'}
            onClick={() => void run('clear')}>
            {LABELS.clear}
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
