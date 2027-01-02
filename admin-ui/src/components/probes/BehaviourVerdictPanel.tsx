import { useEffect, useState } from 'react';
import { ApiError, probeActionsApi, type BehaviourVerdictView } from '@/services/api';

/**
 * ENH-014 PW1 FR-11: a behaviour's verdict definition (`mistudio.behaviour-verdict/v1`): whether one is attached and
 * serving, what the attach found, and the history; Attach (paste or upload, with a reason) and Detach (with a
 * reason). An attach serves at once on live traffic. miServer's refusal is shown with its code and message.
 */
function refusalText(e: unknown): string {
  return e instanceof ApiError ? `${e.code}: ${e.message}` : (e as Error).message;
}

export function BehaviourVerdictPanel({ behaviourKey }: { behaviourKey: string }) {
  const [view, setView] = useState<BehaviourVerdictView | null>(null);
  const [text, setText] = useState('');
  const [reason, setReason] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    probeActionsApi.verdict(behaviourKey).then(setView).catch((e) => setProblem(refusalText(e)));
  }, [behaviourKey]);

  const act = async (fn: () => Promise<BehaviourVerdictView>) => {
    setBusy(true);
    setProblem(null);
    try {
      setView(await fn());
      setText('');
      setReason('');
    } catch (e) {
      setProblem(refusalText(e));
    } finally {
      setBusy(false);
    }
  };

  const attach = () => {
    let definition: unknown;
    try {
      definition = JSON.parse(text);
    } catch {
      setProblem('The definition is not valid JSON.');
      return;
    }
    void act(() => probeActionsApi.setVerdict(behaviourKey, definition, reason.trim() || undefined));
  };

  return (
    <div className="stack-y-1 border-t border-slate-700 pt-2 text-xs" data-testid={`verdict-${behaviourKey}`}>
      <p className="text-slate-300">
        Verdict definition:{' '}
        {view === null ? '…' : view.attached
          ? `attached${view.serving ? ', serving' : ', not serving'} (${view.definition_sha256?.slice(0, 12) ?? '?'}${view.attached_by ? `, by ${view.attached_by}` : ''})`
          : 'none'}
      </p>
      <p className="text-amber-300">An attach serves at once on live traffic: one behaviour verdict per window.</p>
      <textarea aria-label={`Verdict definition for ${behaviourKey}`} value={text} onChange={(e) => setText(e.target.value)}
        placeholder="Paste a mistudio.behaviour-verdict/v1 document" disabled={busy}
        className="w-full h-16 bg-slate-900 border border-slate-700 rounded-control font-mono p-2" />
      <input type="file" accept="application/json,.json" aria-label={`Upload a verdict definition for ${behaviourKey}`}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) void f.text().then(setText); }} />
      <input aria-label={`Reason for ${behaviourKey}`} value={reason} onChange={(e) => setReason(e.target.value)}
        placeholder="Reason (kept in the history)" maxLength={500} disabled={busy}
        className="w-full bg-slate-900 border border-slate-700 rounded-control px-2 py-1" />
      <div className="flex gap-2">
        <button type="button" disabled={busy || !text.trim()} onClick={attach}
                className="px-2 py-1 rounded-control bg-emerald-800 text-emerald-100">Attach verdict</button>
        <button type="button" disabled={busy || !view?.attached}
                onClick={() => void act(() => probeActionsApi.clearVerdict(behaviourKey, reason.trim() || undefined))}
                className="px-2 py-1 rounded-control bg-slate-700">Detach verdict</button>
      </div>
      {problem && <p role="alert" className="text-red-300">{problem}</p>}
      {view && view.history.length > 0 && (
        <ul className="text-slate-500">
          {view.history.slice(0, 5).map((h, i) => (
            <li key={i}>{h.at}: {h.action}{h.by ? ` by ${h.by}` : ''}{h.reason ? `: ${h.reason}` : ''}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
