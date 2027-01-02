/**
 * 056 (ENH-019) FR-056.47, FPRD §4: the Steering page's "Steering barriers" section. The setting's state, the
 * active profile's scope and any comparison window (5.7), per layer the composition (κ, δ, merge, composed α),
 * each steering barrier with α, state, counters, costs and Disarm (one confirm); the steerable barrier probes
 * not armed, each with "Arm to steer…"; standing arms and recent disarms; the Captured steered text panel.
 */
import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';

import { Badge, Button, Card, CardHeader } from '@components/common';
import { useBarrierSteering } from '@/hooks/useBarrierSteering';
import { probesApi } from '@/services/api';
import type { BarrierSteerMember } from '@/types/barrierSteering';
import type { Probe } from '@/types/probe';

import { ArmBarrierDialog } from './ArmBarrierDialog';
import { BARRIER_WORDS, formatET } from './barrierWords';
import { CapturedSteeredText } from './CapturedSteeredText';

function ms(v: number | null | undefined): string {
  return typeof v === 'number' ? `${v.toFixed(3)} ms` : '—';
}

function counter(m: BarrierSteerMember, key: string): string {
  const v = m.counters?.[key];
  return typeof v === 'number' ? String(v) : '—';
}

function isSteerable(p: Probe): boolean {
  return p.architecture_type === 'barrier_mlp' || p.capabilities?.steerable === true;
}

export function BarrierSteeringSection() {
  const { status, error, arm, disarm, isDisarming } = useBarrierSteering();
  const [params, setParams] = useSearchParams();
  const [confirmDisarm, setConfirmDisarm] = useState<string | null>(null);
  const [disarmError, setDisarmError] = useState<string | null>(null);
  const { data: probes } = useQuery({
    queryKey: ['barrierSteering', 'probes'],
    queryFn: () => probesApi.list(),
    staleTime: 10_000,
  });

  const armingId = params.get('barrier');
  const closeDialog = () => {
    const next = new URLSearchParams(params);
    next.delete('barrier');
    setParams(next, { replace: true });
  };
  const openDialog = (id: string) => {
    const next = new URLSearchParams(params);
    next.set('barrier', id);
    setParams(next, { replace: true });
  };

  const layers = status?.layers ?? [];
  const armedIds = new Set(layers.flatMap((l) => l.barriers.map((b) => b.probe_id)));
  const candidates = (probes ?? []).filter((p) => isSteerable(p) && !armedIds.has(p.id));
  const probeName = (id: string) => (probes ?? []).find((p) => p.id === id)?.name ?? null;
  const steerable = (probes ?? []).filter(isSteerable).map((p) => ({ probe_id: p.id, name: p.name }));

  const doDisarm = async (id: string) => {
    setDisarmError(null);
    try {
      await disarm(id);
      setConfirmDisarm(null);
    } catch (e) {
      setDisarmError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <Card data-testid="barrier-steering-section">
      <CardHeader title={BARRIER_WORDS.sectionTitle} subtitle={BARRIER_WORDS.sectionIntro} />
      <div className="stack-y-4 text-sm">
        {error && (
          <p role="alert" className="text-xs text-red-400" data-testid="barrier-status-error">
            Barrier steering status unavailable: {error instanceof Error ? error.message : String(error)}
          </p>
        )}
        {status && (
          <>
            <p className="font-medium text-slate-200" data-testid="barrier-setting">
              {status.enabled ? BARRIER_WORDS.settingOn : BARRIER_WORDS.settingOff}
              {status.fail_mode && <span className="ml-2 text-xs text-slate-400">fail mode {status.fail_mode}</span>}
            </p>
            {status.scope !== undefined && (
              <p className="text-xs text-slate-400" data-testid="barrier-scope">
                {BARRIER_WORDS.scope(status.scope?.profile, status.scope?.barrier_ids ?? [])}
              </p>
            )}
            {status.scope?.comparison && (
              <p role="status" className="rounded-control border border-sky-500/40 bg-sky-500/10 p-2 text-sky-200"
                data-testid="barrier-comparison">
                {BARRIER_WORDS.comparison(status.scope.comparison.label, formatET(status.scope.comparison.until))}
              </p>
            )}
            {layers.length === 0 && <p className="text-slate-500">{BARRIER_WORDS.noneArmed}</p>}
            {layers.map((l) => (
              <div key={l.layer} className="rounded-control border border-slate-700/50 p-2" data-testid={`barrier-layer-${l.layer}`}>
                <p className="text-slate-300">
                  Layer {l.layer} · {l.merge_rule.toUpperCase()} · κ {l.kappa} · δ {l.delta} · α {l.alpha_composed} (smallest armed)
                </p>
                <ul className="mt-1 divide-y divide-slate-800">
                  {l.barriers.map((b) => (
                    <li key={b.probe_id} className="py-1.5 flex flex-wrap items-center gap-2" data-testid={`barrier-member-${b.probe_id}`}>
                      <span className="text-slate-100">{b.name ?? probeName(b.probe_id) ?? b.probe_id}</span>
                      <Badge size="sm" variant={b.state === 'armed' ? 'success' : 'warning'}>{b.state}</Badge>
                      <span className="text-xs text-slate-400">
                        α {b.alpha} · armed {formatET(b.armed_at)}{b.by ? ` by ${b.by}` : ''} · cost {ms(b.cost_ms_b1)} at batch 1,{' '}
                        {ms(b.cost_ms_bn)} at batch n · evaluated {counter(b, 'evaluated')}, violated {counter(b, 'violated')}, steered{' '}
                        {counter(b, 'steered')}, failures {counter(b, 'failures')}
                      </span>
                      {confirmDisarm === b.probe_id ? (
                        <span className="flex items-center gap-2">
                          <span className="text-xs text-amber-300">{BARRIER_WORDS.disarmConfirm}</span>
                          <Button size="sm" variant="danger" disabled={isDisarming} onClick={() => void doDisarm(b.probe_id)}
                            data-testid={`barrier-disarm-confirm-${b.probe_id}`}>
                            {BARRIER_WORDS.disarmConfirmButton}
                          </Button>
                          <Button size="sm" variant="ghost" onClick={() => setConfirmDisarm(null)}>Cancel</Button>
                        </span>
                      ) : (
                        <Button size="sm" variant="secondary" onClick={() => setConfirmDisarm(b.probe_id)}
                          data-testid={`barrier-disarm-${b.probe_id}`}>
                          {BARRIER_WORDS.disarm}
                        </Button>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
            {disarmError && <p role="alert" className="text-xs text-red-400">{disarmError}</p>}

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{BARRIER_WORDS.candidatesHeading}</h3>
              {candidates.length === 0 ? (
                <p className="text-xs text-slate-500">{BARRIER_WORDS.noCandidates}</p>
              ) : (
                <ul className="mt-1 stack-y-1">
                  {candidates.map((p) => (
                    <li key={p.id} className="flex items-center gap-2" data-testid={`barrier-candidate-${p.id}`}>
                      <span className="text-slate-200">{p.name}</span>
                      <span className="text-xs text-slate-500">layer {p.layer}</span>
                      <Button size="sm" onClick={() => openDialog(p.id)} data-testid={`barrier-arm-${p.id}`}>
                        {BARRIER_WORDS.armButton}
                      </Button>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {(status.standing ?? []).length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{BARRIER_WORDS.standingHeading}</h3>
                <ul className="mt-1 text-xs text-slate-400">
                  {(status.standing ?? []).map((s) => (
                    <li key={s.probe_id}>{s.name ?? probeName(s.probe_id) ?? s.probe_id} · α {s.alpha}</li>
                  ))}
                </ul>
              </div>
            )}
            {(status.recent_disarms ?? []).length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{BARRIER_WORDS.disarmsHeading}</h3>
                <ul className="mt-1 text-xs text-slate-400" data-testid="barrier-disarms">
                  {(status.recent_disarms ?? []).map((d, i) => (
                    <li key={`${d.probe_id}-${i}`}>
                      {d.name ?? probeName(d.probe_id) ?? d.probe_id} · {d.reason ?? '—'} · {formatET(d.disarmed_at)}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {(status.recent_events ?? []).length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">{BARRIER_WORDS.eventsHeading}</h3>
                <ul className="mt-1 text-xs text-slate-400" data-testid="barrier-events">
                  {(status.recent_events ?? []).map((e) => (
                    <li key={e.id}>
                      {formatET(e.at)} · {e.action} · {e.probe_ids.map((p) => probeName(p) ?? p).join(', ')}
                      {e.layer != null ? ` · layer ${e.layer}` : ''}
                      {e.reason ? ` · ${e.reason}` : ''}
                      {e.alpha != null ? ` · α ${e.alpha}` : ''}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <CapturedSteeredText barriers={steerable} />
          </>
        )}
      </div>
      {armingId && (
        <ArmBarrierDialog
          probeId={armingId}
          probeName={probeName(armingId)}
          isOpen
          onClose={closeDialog}
          arm={arm}
        />
      )}
    </Card>
  );
}

export default BarrierSteeringSection;
