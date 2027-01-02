/**
 * 056 (ENH-019) FR-056.7: the operator's Arm to steer dialog. It calls the read-only preview on open and
 * again (debounced) when α changes, renders the describer's facts by group, and disables Confirm on any
 * refusal (shown with its code and `fix`), on an α outside (0, 1] or the definition's range, and while no
 * confirm token is held. D35: the confirm IS the approval, so the arm sends the preview's confirm token.
 */
import { useEffect, useRef, useState } from 'react';

import { Button, Modal } from '@components/common';
import { ApiError } from '@/services/api';
import { barrierSteeringApi } from '@/services/barrierSteering';
import type { BarrierRefusal, BarrierSteerArmBody, BarrierSteerPreview } from '@/types/barrierSteering';

import { BarrierFacts } from './BarrierFacts';
import { BARRIER_WORDS, alphaAllowed, readRange } from './barrierWords';

export const PREVIEW_DEBOUNCE_MS = 300;

function toRefusal(e: unknown): BarrierRefusal {
  if (e instanceof ApiError) return { code: e.code, message: e.message, details: e.details };
  return { code: 'request_failed', message: e instanceof Error ? e.message : String(e) };
}

export interface ArmBarrierDialogProps {
  probeId: string;
  probeName?: string | null;
  isOpen: boolean;
  onClose: () => void;
  arm: (args: { probeId: string; body: BarrierSteerArmBody }) => Promise<unknown>;
}

export function ArmBarrierDialog({ probeId, probeName, isOpen, onClose, arm }: ArmBarrierDialogProps) {
  const [alphaText, setAlphaText] = useState('');
  const [preview, setPreview] = useState<BarrierSteerPreview | null>(null);
  const [refusal, setRefusal] = useState<BarrierRefusal | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [armError, setArmError] = useState<string | null>(null);
  const seq = useRef(0);

  const alpha = alphaText === '' ? undefined : Number(alphaText);
  const range = readRange(preview?.facts?.alpha_range);

  // Preview on open (no α: the server uses the recommended one) and on every α change, debounced.
  useEffect(() => {
    if (!isOpen) return;
    const mine = ++seq.current;
    const run = async () => {
      setLoading(true);
      try {
        const answer = await barrierSteeringApi.preview(probeId, alpha);
        if (mine !== seq.current) return;
        setPreview(answer);
        setRefusal(answer.refusal ?? null);
        if (alphaText === '' && typeof answer.facts?.alpha === 'number') setAlphaText(String(answer.facts.alpha));
      } catch (e) {
        if (mine !== seq.current) return;
        setPreview(null);
        setRefusal(toRefusal(e));
      } finally {
        if (mine === seq.current) setLoading(false);
      }
    };
    const timer = setTimeout(() => void run(), alphaText === '' ? 0 : PREVIEW_DEBOUNCE_MS);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, probeId, alphaText]);

  const alphaOk = alpha === undefined || alphaAllowed(alpha, range);
  const token = preview?.confirm_token ?? null;
  const canConfirm = !loading && !busy && refusal === null && alphaOk && !!token && preview !== null;

  const confirm = async () => {
    if (!canConfirm || !token) return;
    setBusy(true);
    setArmError(null);
    try {
      await arm({ probeId, body: alpha === undefined ? { confirm_token: token } : { alpha, confirm_token: token } });
      onClose();
    } catch (e) {
      const r = toRefusal(e);
      setArmError(`${r.code}: ${r.message}`);
    } finally {
      setBusy(false);
    }
  };

  const fix = refusal?.details?.fix;
  return (
    <Modal
      id={`arm-barrier-${probeId}`}
      title={`${BARRIER_WORDS.dialogTitle}: ${probeName ?? probeId}`}
      size="2xl"
      isOpen={isOpen}
      onClose={onClose}
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            disabled={!canConfirm}
            onClick={() => void confirm()}
            data-testid="arm-barrier-confirm"
          >
            {BARRIER_WORDS.confirm}
          </Button>
        </>
      }
    >
      <div className="stack-y-4 text-sm">
        <label className="block">
          <span className="block text-xs font-medium text-slate-400 mb-1">{BARRIER_WORDS.alphaLabel}</span>
          <input
            type="number"
            aria-label={BARRIER_WORDS.alphaLabel}
            data-testid="arm-barrier-alpha"
            step="any"
            min={Math.max(range?.lo ?? 0, 0)}
            max={Math.min(range?.hi ?? 1, 1)}
            value={alphaText}
            onChange={(e) => setAlphaText(e.target.value)}
            className="w-40 rounded-control border border-slate-600/50 bg-slate-800 px-2 py-1 text-slate-100"
          />
        </label>
        {!alphaOk && (
          <p role="alert" className="text-red-300" data-testid="arm-barrier-alpha-error">
            {BARRIER_WORDS.alphaOutOfBounds(Math.max(range?.lo ?? 0, 0), Math.min(range?.hi ?? 1, 1))}
          </p>
        )}
        {refusal && (
          <div role="alert" className="rounded-control border border-red-500/30 bg-red-500/10 p-2 text-red-300"
            data-testid="arm-barrier-refusal">
            <p className="font-medium">{BARRIER_WORDS.refused}: <span className="font-mono">{refusal.code}</span></p>
            <p>{refusal.message}</p>
            {typeof fix === 'string' && <p data-testid="arm-barrier-fix">{fix}</p>}
          </div>
        )}
        {loading && <p className="text-slate-500">Checking…</p>}
        {preview?.facts && <BarrierFacts facts={preview.facts} />}
        <p className="text-xs text-slate-400">{BARRIER_WORDS.throughput}</p>
        {armError && <p role="alert" className="text-red-300" data-testid="arm-barrier-error">{armError}</p>}
      </div>
    </Modal>
  );
}

export default ArmBarrierDialog;
