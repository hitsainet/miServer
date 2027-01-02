/**
 * ENH-018 049 (FTDD 5 and 6, FTASKS 10.4): the encode rule miServer serves an SAE with, from the SAE answer's
 * `encode` (activation, normalisation, centring and its source, hook point), or the refusal it draws
 * (`encode_refusal`, SAE_ENCODE_UNSUPPORTED and its reason). Renders nothing when the answer has neither.
 */
import type { SAEEncodeFacts as Facts, SAEEncodeRefusal } from '@/types';

const CENTRING_SOURCE: Record<string, string> = {
  encode_marker: 'stated by the export',
  inferred_pre057_export: 'inferred: older miWorkbench export',
  gemma_scope_npz: 'Gemma Scope npz',
  cfg_field: 'cfg apply_b_dec_to_input',
  unchecked: 'unchecked',
};

export function SAEEncodeFacts({
  encode,
  refusal,
}: {
  encode?: Facts | null;
  refusal?: SAEEncodeRefusal | null;
}) {
  if (refusal) {
    return (
      <div data-testid="sae-encode-refusal" className="mt-1 text-xs text-red-400">
        Refused: {refusal.code} ({refusal.reason})
        {refusal.field ? ` on ${refusal.field}` : ''}
        {refusal.next ? `. ${refusal.next}` : ''}
      </div>
    );
  }
  if (!encode) return null;
  return (
    <div data-testid="sae-encode" className="mt-1 text-[11px] text-slate-500">
      Encode <span className="font-mono text-slate-400">{encode.activation}</span>
      {encode.k != null && <> (k={encode.k})</>} · normalisation{' '}
      <span className="font-mono text-slate-400">{encode.normalization}</span> · centring{' '}
      <span className="font-mono text-slate-400">{encode.centring ? 'on' : 'off'}</span> (
      {CENTRING_SOURCE[encode.centring_source] ?? encode.centring_source}) · hook{' '}
      <span className="font-mono text-slate-400">{encode.hook_kind}</span>
    </div>
  );
}
