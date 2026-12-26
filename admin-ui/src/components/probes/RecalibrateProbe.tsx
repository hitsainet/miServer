import { useState } from 'react';
import { ApiError, probeActionsApi } from '@/services/api';

/**
 * ENH-014 PW1 FR-13: move a probe's bar from a recalibration document (paste or upload), sent AS GIVEN to
 * `POST /api/probes/{id}/recalibrate`. miServer refuses any key outside its request model, and the refusal is
 * shown. The result shows the moved bar.
 */
export function RecalibrateProbe({ probeId, probeName }: { probeId: string; probeName: string }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);

  const send = async () => {
    let document: unknown;
    try {
      document = JSON.parse(text);
    } catch {
      setProblem('The recalibration document is not valid JSON.');
      return;
    }
    setBusy(true);
    setProblem(null);
    try {
      setResult(await probeActionsApi.recalibrate(probeId, document));
      setText('');
    } catch (e) {
      setProblem(e instanceof ApiError ? `${e.code}: ${e.message}` : (e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (!open) {
    return (
      <button type="button" onClick={() => setOpen(true)} aria-label={`Recalibrate ${probeName}`}
              className="text-xs px-2 py-1 rounded-control border border-slate-600 text-slate-400 hover:bg-slate-700">
        Recalibrate
      </button>
    );
  }
  const threshold = result && (result.threshold ?? (result.decision as Record<string, unknown> | undefined)?.threshold);
  return (
    <div className="w-full stack-y-1 text-xs" data-testid={`recalibrate-${probeId}`}>
      <textarea aria-label={`Recalibration document for ${probeName}`} value={text}
        onChange={(e) => setText(e.target.value)} placeholder="Paste the recalibration document (decision, reason, …)"
        className="w-full h-16 bg-slate-900 border border-slate-700 rounded-control font-mono p-2" />
      <input type="file" accept="application/json,.json" aria-label={`Upload a recalibration document for ${probeName}`}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) void f.text().then(setText); }} />
      <div className="flex gap-2">
        <button type="button" disabled={busy || !text.trim()} onClick={() => void send()}
                className="px-2 py-1 rounded-control bg-slate-700">Move the bar</button>
        <button type="button" onClick={() => { setOpen(false); setProblem(null); }}
                className="px-2 py-1 rounded-control border border-slate-600">Close</button>
      </div>
      {problem && <p role="alert" className="text-red-300">{problem}</p>}
      {result && <p role="status" className="text-emerald-300">The bar moved{threshold !== undefined ? ` to ${String(threshold)}` : ''}.</p>}
    </div>
  );
}
