import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { leaseApi, type LeaseGrant } from '@/services/api';

/**
 * UI7 (ENH015-MISERVER-UI7, rows 30-32): the operator takes, renews and releases a lease on the resident model.
 * A lease pins the model for its holder until the TTL; loads and unloads by anyone else are refused while it lives.
 * The grant is the ONLY answer carrying the lease ID: it is shown once here and kept in this page's memory only.
 * Renew and release send it as `X-miLLM-Lease`; a lease taken elsewhere is renewed or released by pasting its ID.
 */
export const MAX_LEASE_TTL = 7200;

export function LeaseControls({ modelId }: { modelId: number }) {
  const queryClient = useQueryClient();
  const [holder, setHolder] = useState('operator');
  const [reason, setReason] = useState('');
  const [ttl, setTtl] = useState(MAX_LEASE_TTL);
  const [leaseId, setLeaseId] = useState('');
  const [grant, setGrant] = useState<LeaseGrant | null>(null);
  const refresh = () => void queryClient.invalidateQueries({ queryKey: ['models'] });
  const acquire = useMutation({
    mutationFn: () => leaseApi.acquire(modelId, holder, reason, ttl),
    onSuccess: (g) => { setGrant(g); setLeaseId(g.lease_id); },
    onSettled: refresh,
  });
  const renew = useMutation({ mutationFn: () => leaseApi.renew(modelId, leaseId, ttl), onSettled: refresh });
  const release = useMutation({
    mutationFn: () => leaseApi.release(modelId, leaseId),
    onSuccess: () => { setGrant(null); setLeaseId(''); },
    onSettled: refresh,
  });
  const refusal = (acquire.error ?? renew.error ?? release.error) as Error | null;
  const input = 'bg-slate-800 text-slate-200 rounded-control px-2 py-1';
  const button = 'px-2 py-1 rounded-control bg-primary-600 text-white disabled:opacity-50';
  return (
    <div data-testid="lease-controls" className="bg-slate-800/30 rounded-card p-3 text-xs stack-y-2">
      <p className="text-slate-400">Lease: pin this model so no one else can unload or replace it until the lease ends.</p>
      <form className="flex flex-wrap items-end gap-2"
        onSubmit={(e) => { e.preventDefault(); if (holder.trim() && reason.trim()) acquire.mutate(); }}>
        <label className="flex flex-col gap-1 text-slate-400">Holder
          <input aria-label="Lease holder" className={input} value={holder} onChange={(e) => setHolder(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-slate-400">Reason
          <input aria-label="Lease reason" className={input} value={reason} onChange={(e) => setReason(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-slate-400">Seconds
          <input aria-label="Lease seconds" type="number" min={1} max={MAX_LEASE_TTL} className={`${input} w-24`}
            value={ttl} onChange={(e) => setTtl(Number(e.target.value))} />
        </label>
        <button type="submit" className={button} disabled={!holder.trim() || !reason.trim() || acquire.isPending}>
          Take lease
        </button>
      </form>
      {grant && (
        <p role="status" className="text-amber-300">
          Lease ID (shown once, kept only while this page is open): <span className="font-mono">{grant.lease_id}</span>
        </p>
      )}
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-1 text-slate-400">Lease ID
          <input aria-label="Lease ID" className={`${input} font-mono`} value={leaseId}
            onChange={(e) => setLeaseId(e.target.value)} />
        </label>
        <button type="button" className={button} disabled={!leaseId.trim() || renew.isPending}
          onClick={() => renew.mutate()}>Renew</button>
        <button type="button" className="px-2 py-1 rounded-control bg-red-600 text-white disabled:opacity-50"
          disabled={!leaseId.trim() || release.isPending}
          onClick={() => { if (window.confirm('Release this lease? The model can then be unloaded or replaced.')) release.mutate(); }}>
          Release
        </button>
      </div>
      {refusal && <p role="alert" className="text-red-300">miServer refused: {refusal.message}</p>}
    </div>
  );
}
