/**
 * 055 (ENH-019): upload a probe's `.safetensors` weights file.
 *
 * Used by an `awaiting_weights` row and by the import, after a definition that declares a weights
 * file is accepted. The file's size is compared with the definition's `head_bytes` BEFORE anything
 * is sent: a file of the wrong size is refused here and no byte leaves the browser (the server
 * would refuse it too, after reading it all).
 *
 * 056 amendment 2026-12-28: with `file="steer_parity"` it sends a steerable barrier's steer-parity sidecar
 * (`steering.parity_file`) to the same route (`?file=steer_parity`), against its own declared size
 * (`steer_parity_bytes`).
 */

import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Upload } from 'lucide-react';
import { ApiError, probesApi } from '@/services/api';
import type { Probe } from '@/types/probe';
import { ProbeHeadRefusal } from './ProbeHeadRefusal';

function fileLabel(bytes: number | null | undefined): string {
  return typeof bytes === 'number' ? `${bytes.toLocaleString('en-US')} bytes` : 'the file';
}

export function ProbeWeightsUpload({
  probe,
  onUploaded,
  file: which = 'weights',
}: {
  probe: Pick<Probe, 'id' | 'name' | 'head_bytes' | 'steer_parity_bytes'>;
  onUploaded?: (probe: Probe) => void;
  file?: 'weights' | 'steer_parity';
}) {
  const sidecar = which === 'steer_parity';
  const expectedBytes = sidecar ? probe.steer_parity_bytes : probe.head_bytes;
  const tid = sidecar ? 'probe-steer-parity' : 'probe-weights';
  const what = sidecar ? 'steer-parity file' : 'weights';
  const queryClient = useQueryClient();
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<{ code?: string; message: string } | null>(null);
  // 055 debt (2026-12-28): bytes sent so far, as the browser reports them; null until the first report.
  const [progress, setProgress] = useState<{ sent: number; total: number } | null>(null);

  const onFile = async (file: File) => {
    setError(null);
    const expected = expectedBytes;
    if (typeof expected === 'number' && file.size !== expected) {
      setError({
        code: 'PROBE_HEAD_SIZE_MISMATCH',
        message: `This file is ${file.size.toLocaleString('en-US')} bytes; the definition declares ${expected.toLocaleString('en-US')}. Nothing was sent.`,
      });
      return;
    }
    setUploading(true);
    setProgress(null); // a new upload starts with no share shown, not the last one's
    try {
      const updated = await probesApi.uploadWeights(
        probe.id, file, (sent, total) => setProgress({ sent, total }), which);
      void queryClient.invalidateQueries({ queryKey: ['probes'] });
      onUploaded?.(updated);
    } catch (e) {
      setError(
        e instanceof ApiError ? { code: e.code, message: e.message } : { message: String(e) },
      );
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="stack-y-1" data-testid={`${tid}-upload`}>
      <label className="text-xs px-2 py-1 rounded-control bg-slate-700 text-slate-100 hover:bg-slate-600 cursor-pointer inline-flex items-center gap-1">
        <Upload className="w-3 h-3" />
        {uploading ? `Uploading ${fileLabel(expectedBytes)}…` : `Upload ${what}`}
        <input
          type="file"
          accept=".safetensors"
          className="hidden"
          aria-label={sidecar ? `Steer-parity file for ${probe.name}` : `Weights file for ${probe.name}`}
          data-testid={`${tid}-input`}
          disabled={uploading}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) void onFile(file);
          }}
        />
      </label>
      {typeof expectedBytes === 'number' && (
        <p className="text-[10px] text-slate-500" data-testid={`${tid}-expected`}>
          Expects a {sidecar ? '.steer-parity.safetensors' : '.safetensors'} file of exactly{' '}
          {expectedBytes.toLocaleString('en-US')} bytes.
        </p>
      )}
      {uploading && (
        <div className="stack-y-1">
          {/* Indeterminate until the browser's first report, then the share of bytes sent. */}
          <progress
            className="w-full h-1"
            aria-label="Upload progress"
            data-testid={`${tid}-progress`}
            {...(progress && progress.total > 0 ? { value: progress.sent, max: progress.total } : {})}
          />
          {progress && progress.total > 0 && (
            <p className="text-[10px] text-slate-400" data-testid={`${tid}-percent`}>
              {Math.floor((progress.sent * 100) / progress.total)}% — {progress.sent.toLocaleString('en-US')} of{' '}
              {progress.total.toLocaleString('en-US')} bytes sent
            </p>
          )}
        </div>
      )}
      {error && <ProbeHeadRefusal code={error.code} message={error.message} />}
    </div>
  );
}
