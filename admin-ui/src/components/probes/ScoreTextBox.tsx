import { useState } from 'react';
import { ApiError, probeActionsApi, type ProbeScoreAnswer } from '@/services/api';

/**
 * ENH-014 PW1 FR-12 (BRD D2): score one text with the loaded model, by probe ids or by behaviours (exactly one), and
 * show each probe's result and every skipped probe with its reason. It runs the loaded model once and stores nothing.
 */
function list(text: string): string[] {
  return text.split(/[\s,]+/).filter(Boolean);
}

export function ScoreTextBox() {
  const [text, setText] = useState('');
  const [by, setBy] = useState<'probes' | 'behaviours'>('behaviours');
  const [names, setNames] = useState('');
  const [answer, setAnswer] = useState<ProbeScoreAnswer | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setProblem(null);
    setAnswer(null);
    try {
      const target = by === 'probes' ? { probeIds: list(names) } : { behaviours: list(names) };
      setAnswer(await probeActionsApi.scoreText(text, target));
    } catch (e) {
      setProblem(e instanceof ApiError ? `${e.code}: ${e.message}` : (e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="stack-y-2 text-xs" data-testid="score-text">
      <h2 className="text-slate-200 font-medium text-sm">Score text</h2>
      <p className="text-slate-500">Runs the loaded model once on your text. Nothing is stored.</p>
      <textarea aria-label="Text to score" value={text} onChange={(e) => setText(e.target.value)}
        className="w-full h-16 bg-slate-900 border border-slate-700 rounded-control font-mono p-2" />
      <div className="flex flex-wrap items-center gap-2">
        <select aria-label="Score by" value={by} onChange={(e) => setBy(e.target.value as 'probes' | 'behaviours')}
          className="bg-slate-900 border border-slate-700 rounded-control px-2 py-1">
          <option value="behaviours">Behaviours</option>
          <option value="probes">Probe ids</option>
        </select>
        <input aria-label={by === 'probes' ? 'Probe ids' : 'Behaviour keys'} value={names}
          onChange={(e) => setNames(e.target.value)} placeholder={by === 'probes' ? 'probe ids' : 'behaviour keys'}
          className="flex-1 bg-slate-900 border border-slate-700 rounded-control px-2 py-1" />
        <button type="button" disabled={busy || !text.trim() || list(names).length === 0} onClick={() => void run()}
                className="px-2 py-1 rounded-control bg-slate-700">Score</button>
      </div>
      {problem && <p role="alert" className="text-red-300">{problem}</p>}
      {answer && (
        <div data-testid="score-results" className="stack-y-1">
          {answer.results.flatMap((r) => r.verdicts).map((v, i) => (
            <p key={i} className="text-slate-200">
              {v.probe_name ?? v.probe_id} ({v.window}):{' '}
              {v.outcome === 'completed'
                ? `${typeof v.score === 'number' ? v.score.toFixed(3) : '?'}${(v.fired ?? v.verdict) ? ', fires' : ''}`
                : `${v.outcome}${v.reason ? `: ${v.reason}` : ''}`}
            </p>
          ))}
          {answer.skipped.map((s) => (
            <p key={s.probe_id} className="text-amber-300">Skipped {s.probe_id}: {s.code} ({s.reason})</p>
          ))}
        </div>
      )}
    </section>
  );
}
