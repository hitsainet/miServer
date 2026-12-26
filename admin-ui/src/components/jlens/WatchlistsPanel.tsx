/**
 * J-Lens watchlists on the served model (ENH-016 047, FR-047.21, FR-047.28, FTDD §6.9).
 *
 * Import a watchlist entry from a miWorkbench J-Lens handoff, arm it on live requests (windows; on a lens whose gate
 * does not open watching and with no standing watch override, an acknowledgement with a reason), disarm and delete it,
 * and read its results: recorded ones from the events route, live ones from `probe:results`. No result carries text:
 * concepts are named by index and mapped here to the tokens of the stored watchlist.
 *
 * A refusal stays on screen with the gate that refused it (`details.gate`), its code, details and next step.
 */

import { useMemo, useState } from 'react';
import { Eye, Upload } from 'lucide-react';

import { Badge, Button, ComputedBeforeNote, Modal } from '@components/common';
import { HelpLink } from '@/components/help';
import { ApiError } from '@/services/api';
import type {
  JLensStatusLens,
  WatchEvent,
  WatchlistArmRequest,
  WatchlistDetail,
  WatchlistListItem,
  WatchWindow,
} from '@/types/jlens';
import { DEFAULT_WATCH_WINDOWS, WATCH_WINDOWS } from '@/types/jlens';
import { GateBadge } from './GateBadge';
import { RefusalNotice } from './RefusalNotice';
import {
  ABSENCE_OF_SIGNAL_LINE,
  NO_SUBJECTIVE_EXPERIENCE_LINE,
  WATCH_HELP,
  armGateLabel,
  conceptNames,
  deleteWatchlistConfirm,
  needsAcknowledgement,
  staleExplanation,
} from './jlensText';

const fieldClass =
  'w-full rounded-control border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-200';

export interface WatchlistsPanelProps {
  watchlists: WatchlistListItem[];
  /** The lens status by lens id (gate and standing overrides). */
  lensStatus: Record<string, JLensStatusLens>;
  detail?: WatchlistDetail;
  selectedId: string | null;
  onSelect: (watchlistId: string | null) => void;
  events: WatchEvent[];
  liveEvents: WatchEvent[];
  isLoading?: boolean;
  onImport: (args: { entry: Record<string, unknown>; onConflict?: 'rename' | 'fail' }) => Promise<unknown>;
  onArm: (args: { watchlistId: string; body: WatchlistArmRequest }) => Promise<unknown>;
  onDisarm: (watchlistId: string) => Promise<unknown>;
  onDelete: (watchlistId: string) => Promise<unknown>;
  onClearEvents: (watchlistId: string | null) => Promise<unknown>;
  busy?: boolean;
  isArming?: boolean;
  isImporting?: boolean;
}

export function WatchlistsPanel(props: WatchlistsPanelProps) {
  const { watchlists, lensStatus, detail, selectedId, onSelect, events, liveEvents, isLoading, busy } = props;
  const [showImport, setShowImport] = useState(false);
  const [arming, setArming] = useState<WatchlistListItem | null>(null);
  const [refusal, setRefusal] = useState<unknown>(null);
  const [firedOnly, setFiredOnly] = useState(false);

  const names = useMemo(() => conceptNames(detail?.entry?.scoring?.concepts), [detail]);

  const act = async (fn: () => Promise<unknown>) => {
    setRefusal(null);
    try {
      await fn();
    } catch (e) {
      setRefusal(e);
    }
  };

  const shown = useMemo(() => {
    const seen = new Set<string>();
    const out: WatchEvent[] = [];
    for (const e of [...liveEvents, ...events]) {
      if (seen.has(e.result_id)) continue;
      seen.add(e.result_id);
      if (selectedId && e.watchlist_id !== selectedId) continue;
      if (firedOnly && !e.fires) continue;
      out.push(e);
    }
    return out;
  }, [liveEvents, events, selectedId, firedOnly]);

  return (
    <div className="stack-y-4" data-testid="jlens-watchlists">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
            <Eye className="w-4 h-4 text-cyan-400" />
            Watchlists
          </h3>
          <p className="text-sm text-slate-400 mt-1 max-w-3xl">
            A watchlist reads a mounted lens on live requests and records, per window, whether each of its concepts is
            over the threshold miWorkbench calibrated.
          </p>
          <p data-testid="watch-honesty-absence" className="text-xs text-slate-300 mt-1">
            {ABSENCE_OF_SIGNAL_LINE}
          </p>
          <p data-testid="watch-honesty-experience" className="text-xs text-slate-300">
            {NO_SUBJECTIVE_EXPERIENCE_LINE}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <HelpLink topic="jlens-watchlists" label="How watchlists work" />
          <Button
            size="sm"
            variant="primary"
            onClick={() => setShowImport(true)}
            title={WATCH_HELP.import}
            data-testid="watch-import-open"
          >
            <Upload className="w-4 h-4 mr-1" />
            Import watchlist
          </Button>
        </div>
      </div>

      {refusal != null && (
        <div data-testid="watch-refusal-wrap">
          <p data-testid="watch-refusal-gate" className="text-xs text-red-300 mb-1">
            Refused at the {armGateLabel(refusal instanceof ApiError ? refusal.details?.gate : undefined)} gate
          </p>
          <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="watch-refusal" />
        </div>
      )}

      {isLoading ? (
        <p className="text-sm text-slate-400">Loading watchlists…</p>
      ) : watchlists.length === 0 ? (
        <p data-testid="watch-empty" className="text-sm text-slate-400">
          No watchlist imported. Export one from a J-Lens handoff in miWorkbench, then import it here.
        </p>
      ) : (
        <table className="w-full text-sm" data-testid="watch-table">
          <thead className="text-xs text-slate-400 text-left">
            <tr>
              <th>Name</th>
              <th>Lens</th>
              <th>Gate</th>
              <th>Layers</th>
              <th>Concepts</th>
              <th>State</th>
              <th>Results</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {watchlists.map((w) => {
              const lens = w.lens_id ? lensStatus[w.lens_id] : undefined;
              const override = lens?.overrides?.watch;
              return (
                <tr
                  key={w.watchlist_id}
                  data-testid={`watch-row-${w.watchlist_id}`}
                  className={`border-t border-slate-800 ${selectedId === w.watchlist_id ? 'bg-slate-800/50' : ''}`}
                >
                  <td>
                    <button
                      type="button"
                      className="text-left text-slate-100 hover:underline"
                      onClick={() => onSelect(selectedId === w.watchlist_id ? null : w.watchlist_id)}
                      title="Show this watchlist's details and only its results"
                      data-testid={`watch-select-${w.watchlist_id}`}
                    >
                      {w.name}
                    </button>
                  </td>
                  <td className="font-mono text-xs text-slate-300">
                    {w.lens_slug}
                    {!w.lens_id && <span className="text-yellow-400"> (not imported)</span>}
                  </td>
                  <td>
                    {lens ? <GateBadge gate={lens.lens_gate} /> : '—'}
                    {override && (
                      <span
                        data-testid={`watch-override-${w.watchlist_id}`}
                        title={`A standing watch override: ${override.reason ?? ''}`}
                        className="ml-1"
                      >
                        <Badge size="sm" variant="warning">
                          override
                        </Badge>
                      </span>
                    )}
                  </td>
                  <td className="font-mono text-xs">{w.layers.join(', ')}</td>
                  <td>{w.n_concepts}</td>
                  <td className="[&>*+*]:ml-1">
                    <Badge size="sm" variant={w.armed ? 'success' : 'neutral'}>
                      {w.armed ? 'armed' : 'not armed'}
                    </Badge>
                    {w.stale && (
                      <span data-testid={`watch-stale-${w.watchlist_id}`} title={`Stale: ${staleExplanation(w.stale_reason)}. Results are provisional.`}>
                        <Badge size="sm" variant="warning">
                          stale
                        </Badge>
                      </span>
                    )}
                    {w.judge_warnings.length > 0 && (
                      <span
                        data-testid={`watch-judge-${w.watchlist_id}`}
                        title={`Judge-independence warnings from the calibration record: ${w.judge_warnings.join(', ')}`}
                      >
                        <Badge size="sm" variant="warning">
                          judge warning
                        </Badge>
                      </span>
                    )}
                    {!w.armed && w.disarmed_reason && w.disarmed_reason !== 'operator' && (
                      <span className="text-xs text-slate-400">stopped: {w.disarmed_reason}</span>
                    )}
                  </td>
                  <td className="text-xs">
                    {w.results_fired} fired / {w.results_total}
                  </td>
                  <td className="whitespace-nowrap text-right [&>*+*]:ml-1">
                    {w.armed ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={busy}
                        title={WATCH_HELP.disarm}
                        data-testid={`watch-disarm-${w.watchlist_id}`}
                        onClick={() => void act(() => props.onDisarm(w.watchlist_id))}
                      >
                        Disarm
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        variant="primary"
                        disabled={busy}
                        title={WATCH_HELP.arm}
                        data-testid={`watch-arm-${w.watchlist_id}`}
                        onClick={() => {
                          setRefusal(null);
                          setArming(w);
                        }}
                      >
                        Arm
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={busy}
                      title={WATCH_HELP.clear}
                      data-testid={`watch-clear-${w.watchlist_id}`}
                      onClick={() => void act(() => props.onClearEvents(w.watchlist_id))}
                    >
                      Clear results
                    </Button>
                    <Button
                      size="sm"
                      variant="danger"
                      disabled={busy || w.armed}
                      title={WATCH_HELP.delete}
                      data-testid={`watch-delete-${w.watchlist_id}`}
                      onClick={() => {
                        if (window.confirm(deleteWatchlistConfirm(w.name))) void act(() => props.onDelete(w.watchlist_id));
                      }}
                    >
                      Delete
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      {detail && selectedId === detail.watchlist_id && <WatchlistDetailView detail={detail} />}

      <div className="stack-y-2" data-testid="watch-events">
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-sm font-semibold text-slate-200">
            Results {selectedId ? `of ${selectedId}` : 'of every watchlist'}
          </h4>
          <div className="flex items-center gap-2">
            <label className="text-xs text-slate-400 flex items-center gap-1" title={WATCH_HELP.firedOnly}>
              <input
                type="checkbox"
                checked={firedOnly}
                onChange={(e) => setFiredOnly(e.target.checked)}
                data-testid="watch-fired-only"
              />
              Fired only
            </label>
            {!selectedId && (
              <Button
                size="sm"
                variant="secondary"
                disabled={busy}
                title={WATCH_HELP.clearAll}
                data-testid="watch-clear-all"
                onClick={() => {
                  if (window.confirm("Clear every watchlist's recorded results?")) void act(() => props.onClearEvents(null));
                }}
              >
                Clear all results
              </Button>
            )}
          </div>
        </div>
        {shown.length === 0 ? (
          <p className="text-xs text-slate-400" data-testid="watch-events-empty">
            No results yet. {ABSENCE_OF_SIGNAL_LINE}
          </p>
        ) : (
          <ul className="stack-y-1">
            {shown.map((e) => (
              <li key={e.result_id} data-testid="watch-event" className="text-xs text-slate-300 border-t border-slate-800 pt-1">
                <span className="font-mono">{e.watchlist_id}</span> · {e.window} · {e.outcome}
                {e.reason ? ` (${e.reason})` : ''} · {e.n_fired}/{e.n_concepts} fired
                {e.provisional && <span className="text-yellow-400"> · provisional ({e.provisional_reasons.join(', ')})</span>}
                {e.stale && <span className="text-yellow-400"> · stale</span>}
                {e.judge_warnings.length > 0 && <span className="text-yellow-400"> · {e.judge_warnings.join(', ')}</span>}
                <span className="ml-2">
                  {e.concepts.map((c) => (
                    <span
                      key={c.concept_index}
                      data-testid="watch-concept"
                      className={`mr-2 font-mono ${c.fires ? 'text-cyan-300' : 'text-slate-400'}`}
                    >
                      {selectedId === e.watchlist_id && names[c.concept_index] !== undefined
                        ? JSON.stringify(names[c.concept_index])
                        : `#${c.concept_index}`}
                      ={c.score == null ? '—' : c.score.toFixed(3)}/{c.threshold}
                    </span>
                  ))}
                </span>
                <ComputedBeforeNote computedBefore={e.computed_before} />
              </li>
            ))}
          </ul>
        )}
      </div>

      <ImportWatchlistDialog
        open={showImport}
        onClose={() => setShowImport(false)}
        onImport={props.onImport}
        isImporting={props.isImporting}
      />
      {arming && (
        <ArmWatchlistDialog
          watchlist={arming}
          lens={arming.lens_id ? lensStatus[arming.lens_id] : undefined}
          onClose={() => setArming(null)}
          onArm={props.onArm}
          isArming={props.isArming}
        />
      )}
    </div>
  );
}

function WatchlistDetailView({ detail }: { detail: WatchlistDetail }) {
  return (
    <dl data-testid="watch-detail" className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs text-slate-300">
      <dt className="text-slate-400">Scoring</dt>
      <dd className="font-mono">
        {detail.definition_id} ({detail.window_aggregation} over a window; calibrated on {detail.calibration_scope})
      </dd>
      <dt className="text-slate-400">Armed</dt>
      <dd>
        {detail.armed
          ? `on ${(detail.armed_windows ?? []).join(', ')} by ${detail.armed_by ?? 'operator'}${detail.ungated_override ? ', under a watch override' : ''}`
          : 'no'}
      </dd>
      {detail.lens_gate_note && (
        <>
          <dt className="text-slate-400">Gate note</dt>
          <dd>{detail.lens_gate_note}</dd>
        </>
      )}
      {detail.arm_reason && (
        <>
          <dt className="text-slate-400">Override reason</dt>
          <dd>{detail.arm_reason}</dd>
        </>
      )}
      <dt className="text-slate-400">Last cost</dt>
      <dd className="font-mono break-all">{detail.last_cost ? JSON.stringify(detail.last_cost) : '—'}</dd>
      <dt className="text-slate-400">Identity check</dt>
      <dd>{detail.identity_check ?? '—'}</dd>
    </dl>
  );
}

function ImportWatchlistDialog({
  open,
  onClose,
  onImport,
  isImporting = false,
}: {
  open: boolean;
  onClose: () => void;
  onImport: WatchlistsPanelProps['onImport'];
  isImporting?: boolean;
}) {
  const [text, setText] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<unknown>(null);

  const submit = async () => {
    setProblem(null);
    setRefusal(null);
    let entry: unknown;
    try {
      entry = JSON.parse(text);
    } catch (e) {
      setProblem(`That is not valid JSON: ${e instanceof Error ? e.message : 'parse error'}`);
      return;
    }
    if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) {
      setProblem('A watchlist entry is a JSON object (its document and scoring block).');
      return;
    }
    try {
      await onImport({ entry: entry as Record<string, unknown> });
      setText('');
      onClose();
    } catch (e) {
      setRefusal(e);
    }
  };

  return (
    <Modal id="jlens-watch-import" isOpen={open} onClose={onClose} title="Import a watchlist" size="lg">
      <div className="stack-y-3" data-testid="watch-import">
        <p className="text-xs text-slate-400">{WATCH_HELP.import}</p>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={10}
          spellCheck={false}
          aria-label="Watchlist entry"
          title="Paste one watchlist entry of a miWorkbench J-Lens handoff, or choose its file below"
          placeholder='{"document": {"kind": "mistudio.jspace-watchlist/v1", ...}, "scoring": {...}}'
          data-testid="watch-import-text"
          className="w-full rounded-control border border-slate-700 bg-slate-900 p-2 font-mono text-xs text-slate-200"
        />
        <input
          type="file"
          accept=".json,application/json"
          aria-label="Watchlist file"
          title="A watchlist entry saved from miWorkbench"
          data-testid="watch-import-file"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void f.text().then(setText);
          }}
          className={fieldClass}
        />
        {problem && (
          <p data-testid="watch-import-problem" className="text-xs text-red-400">
            {problem}
          </p>
        )}
        {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="watch-import-refusal" />}
        <div className="flex justify-end gap-2">
          <Button variant="secondary" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!text.trim() || isImporting}
            onClick={() => void submit()}
            data-testid="watch-import-submit"
            title={WATCH_HELP.import}
          >
            Import
          </Button>
        </div>
      </div>
    </Modal>
  );
}

function ArmWatchlistDialog({
  watchlist,
  lens,
  onClose,
  onArm,
  isArming = false,
}: {
  watchlist: WatchlistListItem;
  lens: JLensStatusLens | undefined;
  onClose: () => void;
  onArm: WatchlistsPanelProps['onArm'];
  isArming?: boolean;
}) {
  const [windows, setWindows] = useState<WatchWindow[]>(DEFAULT_WATCH_WINDOWS);
  const [acknowledge, setAcknowledge] = useState(false);
  const [reason, setReason] = useState('');
  const [refusal, setRefusal] = useState<unknown>(null);
  const blocking = needsAcknowledgement(lens);
  const ready = windows.length > 0 && (!blocking || (acknowledge && reason.trim().length > 0));

  const submit = async () => {
    setRefusal(null);
    const body: WatchlistArmRequest = { windows };
    if (blocking) {
      body.acknowledge_ungated = true;
      body.reason = reason.trim();
    }
    try {
      await onArm({ watchlistId: watchlist.watchlist_id, body });
      onClose();
    } catch (e) {
      setRefusal(e);
    }
  };

  return (
    <Modal id="jlens-watch-arm" isOpen onClose={onClose} title={`Arm ${watchlist.name}`} size="md">
      <div className="stack-y-3" data-testid="watch-arm">
        <p className="text-xs text-slate-400">{WATCH_HELP.arm}</p>
        <fieldset title={WATCH_HELP.windows}>
          <legend className="text-xs text-slate-400">Windows</legend>
          {WATCH_WINDOWS.map((w) => (
            <label key={w} className="mr-3 text-sm text-slate-200">
              <input
                type="checkbox"
                checked={windows.includes(w)}
                data-testid={`watch-arm-window-${w}`}
                onChange={(e) =>
                  setWindows((prev) => (e.target.checked ? [...prev, w] : prev.filter((x) => x !== w)))
                }
              />{' '}
              {w}
            </label>
          ))}
        </fieldset>
        {blocking && (
          <div data-testid="watch-arm-ack" className="rounded-control border border-yellow-500/40 bg-yellow-500/10 p-2 stack-y-2">
            <label className="text-sm text-slate-200 flex items-start gap-2" title={WATCH_HELP.acknowledge}>
              <input
                type="checkbox"
                checked={acknowledge}
                onChange={(e) => setAcknowledge(e.target.checked)}
                data-testid="watch-arm-ack-box"
              />
              <span>
                The lens&apos;s gate is <strong>{lens?.lens_gate}</strong>. I arm it anyway and record a standing watch
                override.
              </span>
            </label>
            <label className="block text-xs text-slate-400">
              Reason (kept with the override)
              <input
                className={fieldClass}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                data-testid="watch-arm-reason"
                title="Why this lens may be watched without miWorkbench's gate"
              />
            </label>
          </div>
        )}
        {refusal != null && (
          <div>
            <p data-testid="watch-arm-refusal-gate" className="text-xs text-red-300 mb-1">
              Refused at the {armGateLabel(refusal instanceof ApiError ? refusal.details?.gate : undefined)} gate
            </p>
            <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="watch-arm-refusal" />
          </div>
        )}
        <div className="flex justify-end gap-2">
          <Button variant="secondary" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!ready || isArming}
            onClick={() => void submit()}
            data-testid="watch-arm-submit"
            title={WATCH_HELP.arm}
          >
            Arm
          </Button>
        </div>
      </div>
    </Modal>
  );
}
