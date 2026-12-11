/**
 * A J-Lens refusal shown in place (ENH-016 046, FR-046.28): the server's code and message, its details, and what
 * the operator can do next. A mount refusal is a decision point (grant an override, load the model, free a card),
 * so it stays on screen until dismissed instead of passing as a toast.
 */

import { AlertTriangle, X } from 'lucide-react';

import { ApiError } from '@/services/api';
import { nextActionFor } from './jlensText';

function formatValue(value: unknown): string {
  if (value == null) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return JSON.stringify(value);
}

export function RefusalNotice({
  error,
  onDismiss,
  testId = 'jlens-refusal',
}: {
  error: unknown;
  onDismiss?: () => void;
  testId?: string;
}) {
  const code = error instanceof ApiError ? error.code : 'UNKNOWN_ERROR';
  const message = error instanceof Error ? error.message : String(error);
  const details = error instanceof ApiError && error.details ? Object.entries(error.details) : [];
  return (
    <div
      role="alert"
      data-testid={testId}
      className="rounded-control border border-red-500/40 bg-red-500/10 p-3 text-sm text-slate-200"
    >
      <div className="flex items-start justify-between gap-2">
        <p className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" aria-hidden="true" />
          <code data-testid={`${testId}-code`} className="font-mono text-xs text-red-300">
            {code}
          </code>
          <span data-testid={`${testId}-message`}>{message}</span>
        </p>
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss"
            className="text-slate-400 hover:text-slate-200"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>
      {details.length > 0 && (
        <dl data-testid={`${testId}-details`} className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          {details.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-slate-400">{k}</dt>
              <dd className="font-mono text-slate-300 break-all">{formatValue(v)}</dd>
            </div>
          ))}
        </dl>
      )}
      <p data-testid={`${testId}-next`} className="mt-2 text-xs text-slate-300">
        <span className="font-semibold">Next: </span>
        {nextActionFor(code)}
      </p>
    </div>
  );
}
