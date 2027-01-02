import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { KeyRound, Layers, XCircle } from 'lucide-react';
import { Card, CardHeader, EmptyState } from '@components/common';
import {
  BATCH_ENDPOINTS,
  CANCELLABLE_BATCH,
  batchesApi,
  batchFilesApi,
  leaseApi,
  type Batch,
} from '@/services/api';
import { BATCH_FILES_KEY } from './BatchFilesCard';

/**
 * Train S-7 (decision ENH014-PW0-R1, baseline rows 112 and 113): the Batch API's batches (`GET /v1/batches`).
 * - Start: one `POST /v1/batches` `{input_file_id, endpoint, completion_window: "24h"}` naming an uploaded input file
 *   (purpose `batch`) and the endpoint its lines call. miServer validates the file and refuses by name; a batch never
 *   loads a model, and a live model lease refuses the start (its holder is named in the refusal).
 * - Cancel: one `POST /v1/batches/{id}/cancel` after a confirmation, offered only for a batch miServer can still move
 *   to `cancelling` (validating, in progress). Cancelling the confirmation sends nothing.
 */
export const BATCHES_KEY = ['v1', 'batches'];

export function cancelConfirm(batch: Batch): string {
  return `Cancel batch ${batch.id}? Requests already answered keep their results; the rest are not run.`;
}

/** The states miServer accepts a lease hand-over in (anything not terminal). */
export const LEASABLE_BATCH = new Set(['validating', 'in_progress']);

export function handOverPrompt(batch: Batch): string {
  return `Run batch ${batch.id} under your lease: paste the lease ID from the lease's grant.`;
}

export function BatchesCard() {
  const queryClient = useQueryClient();
  const { data, error } = useQuery({ queryKey: BATCHES_KEY, queryFn: () => batchesApi.list() });
  const files = useQuery({ queryKey: BATCH_FILES_KEY, queryFn: () => batchFilesApi.list() });
  const inputs = (files.data?.data ?? []).filter((f) => f.purpose === 'batch' && f.status === 'processed');
  const [fileId, setFileId] = useState('');
  const [endpoint, setEndpoint] = useState<string>(BATCH_ENDPOINTS[0]);
  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: BATCHES_KEY });
    void queryClient.invalidateQueries({ queryKey: BATCH_FILES_KEY });
  };
  const start = useMutation({
    mutationFn: () => batchesApi.create(fileId, endpoint),
    onSettled: refresh,
  });
  const cancel = useMutation({ mutationFn: (id: string) => batchesApi.cancel(id), onSettled: refresh });
  // UI7 (row 114): run a waiting batch under a live lease the operator holds (its ID, from the lease's grant).
  const handOver = useMutation({
    mutationFn: ({ id, leaseId }: { id: string; leaseId: string }) => leaseApi.handOverBatch(id, leaseId),
    onSettled: refresh,
  });
  const batches = data?.data ?? [];
  const chosen = inputs.some((f) => f.id === fileId) ? fileId : '';
  const refusal = (start.error ?? cancel.error ?? handOver.error) as Error | null;
  return (
    <Card data-testid="batches-card">
      <CardHeader title="Batches" subtitle="Batch API jobs: start one from an uploaded file, or cancel one"
        icon={<Layers className="w-5 h-5 text-slate-400" />} />
      <form className="flex flex-wrap items-end gap-2 mb-3 text-xs"
        onSubmit={(e) => { e.preventDefault(); if (chosen) start.mutate(); }}>
        <label className="flex flex-col gap-1 text-slate-400">
          Input file
          <select value={chosen} onChange={(e) => setFileId(e.target.value)} aria-label="Input file"
            className="bg-slate-800 text-slate-200 rounded-control px-2 py-1">
            <option value="">Choose an uploaded file</option>
            {inputs.map((f) => <option key={f.id} value={f.id}>{f.filename}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-slate-400">
          Endpoint
          <select value={endpoint} onChange={(e) => setEndpoint(e.target.value)} aria-label="Endpoint"
            className="bg-slate-800 text-slate-200 rounded-control px-2 py-1">
            {BATCH_ENDPOINTS.map((ep) => <option key={ep} value={ep}>{ep}</option>)}
          </select>
        </label>
        <button type="submit" disabled={!chosen || start.isPending}
          className="px-2 py-1 rounded-control bg-primary-600 text-white disabled:opacity-50">
          Start batch
        </button>
      </form>
      {error ? (
        <p className="text-xs text-slate-500">The batch list could not be read.</p>
      ) : batches.length === 0 ? (
        <EmptyState icon={<Layers className="w-8 h-8" />} title="No batches" description="Nothing has been started." />
      ) : (
        <table className="w-full text-xs">
          <thead>
            <tr className="text-left text-slate-400"><th>Batch</th><th>Endpoint</th><th>Status</th><th>Done</th><th /></tr>
          </thead>
          <tbody>
            {batches.map((b) => (
              <tr key={b.id} className="text-slate-200">
                <td className="font-mono">{b.id}</td>
                <td className="font-mono">{b.endpoint}</td>
                <td>{b.status}</td>
                <td>{b.request_counts.completed + b.request_counts.failed}/{b.request_counts.total}</td>
                <td className="text-right">
                  {LEASABLE_BATCH.has(b.status) && (
                    <button type="button" aria-label={`Hand lease to ${b.id}`} disabled={handOver.isPending}
                      className="p-1 rounded-control text-slate-300 hover:bg-slate-700"
                      onClick={() => {
                        const leaseId = window.prompt(handOverPrompt(b))?.trim();
                        if (leaseId) handOver.mutate({ id: b.id, leaseId });
                      }}>
                      <KeyRound className="w-3.5 h-3.5" />
                    </button>
                  )}
                  {CANCELLABLE_BATCH.has(b.status) && (
                    <button type="button" aria-label={`Cancel ${b.id}`} disabled={cancel.isPending}
                      className="p-1 rounded-control text-red-400 hover:bg-red-500/10"
                      onClick={() => { if (window.confirm(cancelConfirm(b))) cancel.mutate(b.id); }}>
                      <XCircle className="w-3.5 h-3.5" />
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {refusal && <p role="alert" className="mt-2 text-xs text-red-300">miServer refused: {refusal.message}</p>}
    </Card>
  );
}
