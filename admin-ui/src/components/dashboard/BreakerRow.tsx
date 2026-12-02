import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { ShieldAlert } from 'lucide-react';
import { Button } from '@components/common';
import { breakerApi, type CircuitBreakerStatus } from '@/services/api';

/**
 * ENH-014 PW1 FR-24: the Hugging Face circuit breaker on the Dashboard (`GET /api/health/circuits`), with Reset when
 * it is open or half-open (`POST /api/health/circuits/{name}/reset`, after a confirmation). Resetting resumes Hub
 * calls; it deletes nothing and spends nothing.
 */
export const BREAKER_KEY = ['health', 'circuits'];

export function breakerConfirm(name: string): string {
  return `Reset the ${name} circuit breaker? Hub calls resume at once. Do this only once the problem that opened it is fixed.`;
}

function words(b: CircuitBreakerStatus): string {
  if (b.state === 'closed') return 'closed (calls go through)';
  if (b.state === 'half_open') return `half-open (testing; ${b.failure_count} failures)`;
  return `open (calls are refused; ${b.failure_count} failures)`;
}

export function BreakerRow() {
  const queryClient = useQueryClient();
  const { data: breakers = [], error } = useQuery({
    queryKey: BREAKER_KEY,
    queryFn: () => breakerApi.list(),
    refetchInterval: 15000,
  });
  const reset = useMutation({
    mutationFn: (name: string) => breakerApi.reset(name),
    onSettled: () => queryClient.invalidateQueries({ queryKey: BREAKER_KEY }),
  });
  if (error) return null;
  return (
    <div className="stack-y-2" data-testid="breaker-row">
      {breakers.map((b) => (
        <div key={b.name} className="flex items-center justify-between gap-3 rounded-card border border-slate-700 p-3 text-sm">
          <div className="flex items-center gap-2">
            <ShieldAlert className={`w-4 h-4 ${b.state === 'closed' ? 'text-slate-500' : 'text-amber-400'}`} />
            <span className="text-slate-200">Circuit breaker: {b.name}</span>
            <span className="text-slate-400">{words(b)}</span>
          </div>
          {b.state !== 'closed' && (
            <Button size="sm" variant="secondary" loading={reset.isPending}
              onClick={() => { if (window.confirm(breakerConfirm(b.name))) reset.mutate(b.name); }}>
              Reset {b.name}
            </Button>
          )}
        </div>
      ))}
      {reset.error && (
        <p role="alert" className="text-xs text-red-300">The reset was refused: {(reset.error as Error).message}</p>
      )}
    </div>
  );
}
