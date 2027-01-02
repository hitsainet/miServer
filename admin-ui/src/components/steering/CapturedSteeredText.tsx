/**
 * 056 (ENH-019) D38, FR-056.62: the Captured steered text panel. Per steering barrier a "Capture text"
 * toggle (writes BARRIER_STEER_CAPTURE_PROBE_IDS), a time box of at most 24 h (writes
 * BARRIER_STEER_CAPTURE_UNTIL; the end time is shown in ET with a live banner), the retention field
 * (BARRIER_STEER_CAPTURE_RETENTION_DAYS) and the captures with the violated positions marked.
 *
 * ⚠ USER TEXT. The panel is the operator's own reader; every value is a React text node.
 */
import { useState } from 'react';

import { Button } from '@components/common';
import { useBarrierCaptures } from '@/hooks/useBarrierSteering';
import { environmentApi } from '@/services/api';
import type { BarrierSteerCapture } from '@/types/barrierSteering';

import { BARRIER_WORDS, formatET } from './barrierWords';

export const MAX_TIME_BOX_HOURS = 24;

export interface CaptureBarrier {
  probe_id: string;
  name?: string | null;
}

function Positions({ positions }: { positions: number[] }) {
  return (
    <p className="text-xs text-slate-400" data-testid="capture-positions">
      {BARRIER_WORDS.violatedAt}:{' '}
      {positions.map((p) => (
        <mark
          key={p}
          data-testid="capture-position"
          className="mx-0.5 rounded-control bg-amber-500/20 px-1 font-mono text-amber-200"
          title={p === -1 ? BARRIER_WORDS.lastPromptPosition : `generated position ${p}`}
        >
          {p === -1 ? BARRIER_WORDS.lastPromptPosition : p}
        </mark>
      ))}
    </p>
  );
}

function CaptureRow({ capture, name }: { capture: BarrierSteerCapture; name: string }) {
  return (
    <li className="py-2 stack-y-1" data-testid={`capture-row-${capture.id}`}>
      <p className="text-xs text-slate-500">
        {name} · layer {capture.layer} · α {capture.alpha} · {formatET(capture.created_at)} ·{' '}
        {capture.captured_under === 'time_box' ? 'time box' : 'per steering barrier'} · steered {capture.steered} of{' '}
        {capture.evaluated}
      </p>
      <Positions positions={capture.violated_positions ?? []} />
      <p className="whitespace-pre-wrap break-words text-slate-300"><span className="text-slate-500">Prompt: </span>{capture.prompt}</p>
      <p className="whitespace-pre-wrap break-words text-slate-200"><span className="text-slate-500">Steered reply: </span>{capture.reply}</p>
    </li>
  );
}

export function CapturedSteeredText({ barriers, now = () => new Date() }: { barriers: CaptureBarrier[]; now?: () => Date }) {
  const captures = useBarrierCaptures(true);
  const [hours, setHours] = useState('1');
  const [retention, setRetention] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const data = captures.data;
  const active = data?.capture_active ?? { probe_ids: [], until: null };
  const ids = active.probe_ids ?? [];
  const until = active.until ? new Date(active.until) : null;
  const boxLive = until !== null && !Number.isNaN(until.getTime()) && until.getTime() > now().getTime();
  const names = new Map(barriers.map((b) => [b.probe_id, b.name ?? b.probe_id]));

  const write = async (key: string, value: unknown, clear = false) => {
    setBusy(true);
    setProblem(null);
    try {
      if (clear) await environmentApi.reset(key);
      else await environmentApi.set(key, value);
      await captures.refetch();
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggle = (probeId: string) => {
    const next = ids.includes(probeId) ? ids.filter((id) => id !== probeId) : [...ids, probeId];
    void write('BARRIER_STEER_CAPTURE_PROBE_IDS', next);
  };

  const startBox = () => {
    const h = Number(hours);
    if (!Number.isFinite(h) || h <= 0 || h > MAX_TIME_BOX_HOURS) {
      setProblem(BARRIER_WORDS.captureTooLong);
      return;
    }
    const end = new Date(now().getTime() + h * 3600_000);
    void write('BARRIER_STEER_CAPTURE_UNTIL', end.toISOString());
  };

  const saveRetention = () => {
    const days = Number(retention);
    if (!Number.isInteger(days) || days < 1) {
      setProblem('Retention is a whole number of days, at least 1.');
      return;
    }
    void write('BARRIER_STEER_CAPTURE_RETENTION_DAYS', days);
  };

  return (
    <section className="stack-y-3 rounded-card border border-slate-700/50 p-3" data-testid="captured-steered-text">
      <h3 className="text-sm font-semibold text-slate-100">{BARRIER_WORDS.captureTitle}</h3>
      <p className="text-xs text-slate-400">{BARRIER_WORDS.captureIntro}</p>
      {boxLive && (
        <p role="status" className="rounded-control border border-amber-500/40 bg-amber-500/10 p-2 text-amber-200"
          data-testid="capture-banner">
          {BARRIER_WORDS.captureBanner(formatET(until))}
        </p>
      )}
      <ul className="stack-y-1">
        {barriers.map((b) => (
          <li key={b.probe_id} className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              id={`capture-toggle-${b.probe_id}`}
              data-testid={`capture-toggle-${b.probe_id}`}
              checked={ids.includes(b.probe_id)}
              disabled={busy}
              onChange={() => toggle(b.probe_id)}
            />
            <label htmlFor={`capture-toggle-${b.probe_id}`}>
              {BARRIER_WORDS.captureToggle}: {b.name ?? b.probe_id}
            </label>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-slate-400">
          {BARRIER_WORDS.captureAllFor}
          <input
            type="number"
            min={0.25}
            max={MAX_TIME_BOX_HOURS}
            step="any"
            value={hours}
            onChange={(e) => setHours(e.target.value)}
            data-testid="capture-hours"
            className="ml-2 w-24 rounded-control border border-slate-600/50 bg-slate-800 px-2 py-1 text-slate-100"
          />
        </label>
        <Button size="sm" disabled={busy} onClick={startBox} data-testid="capture-start">
          {BARRIER_WORDS.captureStart}
        </Button>
        {boxLive && (
          <Button size="sm" variant="secondary" disabled={busy}
            onClick={() => void write('BARRIER_STEER_CAPTURE_UNTIL', null, true)} data-testid="capture-stop">
            {BARRIER_WORDS.captureStop}
          </Button>
        )}
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-slate-400">
          {BARRIER_WORDS.retention}
          <input
            type="number"
            min={1}
            step={1}
            value={retention ?? String(data?.retention_days ?? 7)}
            onChange={(e) => setRetention(e.target.value)}
            data-testid="capture-retention"
            className="ml-2 w-20 rounded-control border border-slate-600/50 bg-slate-800 px-2 py-1 text-slate-100"
          />
        </label>
        <Button size="sm" variant="secondary" disabled={busy || retention === null} onClick={saveRetention}
          data-testid="capture-retention-save">
          {BARRIER_WORDS.retentionSave}
        </Button>
      </div>
      {problem && <p role="alert" className="text-xs text-red-400" data-testid="capture-problem">{problem}</p>}
      {data && data.captures.length === 0 && <p className="text-xs text-slate-500">{BARRIER_WORDS.noCaptures}</p>}
      {data && data.captures.length > 0 && (
        <ul className="divide-y divide-slate-800" data-testid="capture-list">
          {data.captures.map((c) => (
            <CaptureRow key={c.id} capture={c} name={names.get(c.probe_id) ?? c.probe_id} />
          ))}
        </ul>
      )}
    </section>
  );
}

export default CapturedSteeredText;
