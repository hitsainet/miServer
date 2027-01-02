/** 055 (ENH-019): one probe-head refusal: the sentence for its code, the server's message, and the fix. */

import { AlertTriangle } from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  PROBE_DEFINITION_MAX_BYTES_HREF,
  PROBE_HEAD_MAX_BYTES_HREF,
  SETTING_FIX_CODES,
  probeHeadSentence,
} from '@/utils/probeHeadRefusals';

export function ProbeHeadRefusal({ code, message }: { code?: string; message: string }) {
  const sentence = probeHeadSentence(code);
  return (
    <div role="alert" className="text-xs text-amber-300 stack-y-1" data-testid="probe-head-refusal" data-code={code}>
      <p className="flex items-start gap-1">
        <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
        <span>
          {sentence ? <span data-testid="probe-head-refusal-sentence">{sentence}. </span> : null}
          <span className="text-amber-200/80">{message}</span>
        </span>
      </p>
      {code && SETTING_FIX_CODES.has(code) && (
        <p>
          <Link to={PROBE_HEAD_MAX_BYTES_HREF} className="underline" data-testid="probe-head-setting-link">
            Change the head size limit (PROBE_HEAD_MAX_BYTES) in Settings
          </Link>
          {' '}— agents request a change through an approval.
        </p>
      )}
      {code === 'PAYLOAD_TOO_LARGE' && (
        <p>
          <Link to={PROBE_DEFINITION_MAX_BYTES_HREF} className="underline" data-testid="probe-definition-setting-link">
            Change the definition size limit (PROBE_DEFINITION_MAX_BYTES) in Settings
          </Link>
          {' '}— agents request a change through an approval.
        </p>
      )}
    </div>
  );
}
