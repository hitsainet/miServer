import { useRef } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { FileText, Trash2, Upload } from 'lucide-react';
import { Card, CardHeader, EmptyState } from '@components/common';
import { ApiError, batchFilesApi, type BatchFile } from '@/services/api';

/**
 * ENH-014 PW1 FR-25 (decision PW1-D16): the Batch API's stored files (`GET /v1/files`) with Delete
 * (`DELETE /v1/files/{id}`, after a confirmation). A result file holds generated text that may exist nowhere else;
 * an uploaded input file can be uploaded again. A file a live batch still needs is refused by miServer, and the
 * refusal (with the batch) is shown.
 *
 * Train S-7 (decision ENH014-PW0-R1, baseline row 118): Upload sends one `POST /v1/files` (multipart, purpose
 * `batch`) for the chosen JSON Lines file; miServer's refusal (a bad line, a size cap) is shown.
 */
export const BATCH_FILES_KEY = ['v1', 'files'];

export function deleteConfirm(file: BatchFile): string {
  return file.purpose === 'batch_output'
    ? `Delete the result file "${file.filename}"? Its generated text is gone for good unless a client downloaded it.`
    : `Delete the uploaded file "${file.filename}"? Upload it again to use it.`;
}

function size(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : bytes < 1048576 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1048576).toFixed(1)} MB`;
}

export function BatchFilesCard() {
  const queryClient = useQueryClient();
  const { data, error } = useQuery({ queryKey: BATCH_FILES_KEY, queryFn: () => batchFilesApi.list() });
  const remove = useMutation({
    mutationFn: (id: string) => batchFilesApi.remove(id),
    onSettled: () => queryClient.invalidateQueries({ queryKey: BATCH_FILES_KEY }),
  });
  const picker = useRef<HTMLInputElement>(null);
  const upload = useMutation({
    mutationFn: (file: File) => batchFilesApi.upload(file),
    onSettled: () => queryClient.invalidateQueries({ queryKey: BATCH_FILES_KEY }),
  });
  const files = (data?.data ?? []).filter((f) => f.status !== 'deleted');
  const refusal = remove.error
    ? remove.error instanceof ApiError
      ? `${remove.error.message}${remove.error.details?.batch_id ? ` (batch ${String(remove.error.details.batch_id)})` : ''}`
      : (remove.error as Error).message
    : null;
  return (
    <Card data-testid="batch-files-card">
      <CardHeader title="Batch files" subtitle="Files the Batch API holds (uploads and results)"
        icon={<FileText className="w-5 h-5 text-slate-400" />}
        action={
          <>
            <input ref={picker} type="file" accept=".jsonl,application/jsonl" className="hidden"
              aria-label="Batch input file" data-testid="batch-file-input"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) upload.mutate(file);
                e.target.value = '';
              }} />
            <button type="button" disabled={upload.isPending} onClick={() => picker.current?.click()}
              className="flex items-center gap-1 px-2 py-1 text-xs rounded-control text-slate-200 hover:bg-slate-700">
              <Upload className="w-3.5 h-3.5" /> Upload
            </button>
          </>
        } />
      {error ? (
        <p className="text-xs text-slate-500">The file list could not be read.</p>
      ) : files.length === 0 ? (
        <EmptyState icon={<FileText className="w-8 h-8" />} title="No batch files" description="Nothing is stored." />
      ) : (
        <table className="w-full text-xs">
          <thead>
            <tr className="text-left text-slate-400"><th>File</th><th>Kind</th><th>Size</th><th>Status</th><th /></tr>
          </thead>
          <tbody>
            {files.map((f) => (
              <tr key={f.id} className="text-slate-200">
                <td className="font-mono">{f.filename}</td>
                <td>{f.purpose === 'batch_output' ? 'result' : 'upload'}</td>
                <td>{size(f.bytes)}</td>
                <td>{f.status}</td>
                <td className="text-right">
                  <button type="button" aria-label={`Delete ${f.filename}`} disabled={remove.isPending}
                    className="p-1 rounded-control text-red-400 hover:bg-red-500/10"
                    onClick={() => { if (window.confirm(deleteConfirm(f))) remove.mutate(f.id); }}>
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {refusal && <p role="alert" className="mt-2 text-xs text-red-300">The delete was refused: {refusal}</p>}
      {upload.error && (
        <p role="alert" className="mt-2 text-xs text-red-300">The upload was refused: {(upload.error as Error).message}</p>
      )}
      {upload.data && !upload.isPending && (
        <p className="mt-2 text-xs text-slate-400">Uploaded {upload.data.filename} ({upload.data.id}).</p>
      )}
    </Card>
  );
}
