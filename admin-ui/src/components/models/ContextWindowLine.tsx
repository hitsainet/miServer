import { useQuery } from '@tanstack/react-query';
import { inferenceApi } from '@/services/api';

export const CONTEXT_WINDOW_KEY = ['health', 'inference'];

/**
 * D2 (2026-12-13): what `GET /api/health/inference` says about the context window. "No model" and "no stated window"
 * are distinct answers: before D2 both were the same omitted `context_length`.
 */
export function contextWindowText(state: string | undefined, length: number | undefined): string {
  switch (state) {
    case 'stated':
      return length ? `Context window: ${length.toLocaleString('en-US')} tokens` : 'Context window: the model\'s full declared length';
    case 'no_model':
      return 'Context window: no model is resident, so there is no window to read';
    case 'not_stated':
      return 'Context window: not stated (the resident model\'s config gives none)';
    default:
      return 'Context window: this server does not report its state';
  }
}

export function ContextWindowLine() {
  const { data, error } = useQuery({ queryKey: CONTEXT_WINDOW_KEY, queryFn: () => inferenceApi.backendInfo() });
  if (error) return <p className="text-xs text-slate-500">The context window could not be read.</p>;
  if (!data) return null;
  return (
    <p data-testid="context-window-state" data-state={data.context_window ?? ''} className="text-xs text-slate-400">
      {contextWindowText(data.context_window, data.context_length)}
    </p>
  );
}
