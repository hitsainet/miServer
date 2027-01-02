/**
 * Import a J-Lens lens (ENH-016 046, FR-046.3, FR-046.28) from exactly one source: the Hugging Face Hub, a directory
 * under the server's J-Lens root, or a miWorkbench handoff document. The Hub and a handoff download in the
 * background; the list shows the lens as importing until it is ready. A refusal stays in the dialog with its code,
 * details and next step, and the operator's input is kept.
 */

import { useState } from 'react';
import { Download } from 'lucide-react';

import { Button, Modal } from '@components/common';
import type { JLensImportRequest } from '@/types/jlens';
import { RefusalNotice } from './RefusalNotice';

type Source = 'hub' | 'local' | 'handoff';

const SOURCE_LABEL: Record<Source, string> = { hub: 'Hugging Face Hub', local: 'Server path', handoff: 'miWorkbench handoff' };

const SOURCE_HELP: Record<Source, string> = {
  hub: 'Downloads the lens directory from a Hugging Face repository, in the background. The commit the revision resolves to is recorded.',
  local:
    "A directory under the server's J-Lens root holding <slug>_jacobian_lens.pt and config.yaml. Imported at once.",
  handoff:
    "The handoff document miWorkbench exports for a lens (kind miworkbench.jlens-handoff/v1). It names the file's digest and carries miWorkbench's gate.",
};

const fieldClass =
  'w-full rounded-control border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-200';

export interface ImportLensDialogProps {
  open: boolean;
  onClose: () => void;
  onImport: (body: JLensImportRequest) => Promise<unknown>;
  isImporting?: boolean;
}

export function ImportLensDialog({ open, onClose, onImport, isImporting = false }: ImportLensDialogProps) {
  const [source, setSource] = useState<Source>('hub');
  const [repoId, setRepoId] = useState('');
  const [revision, setRevision] = useState('');
  const [pathInRepo, setPathInRepo] = useState('');
  const [localPath, setLocalPath] = useState('');
  const [handoffText, setHandoffText] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<unknown>(null);

  const body = (): JLensImportRequest | null => {
    if (source === 'hub') {
      if (!repoId.trim() || !pathInRepo.trim()) return null;
      return {
        hub: { repo_id: repoId.trim(), path_in_repo: pathInRepo.trim(), ...(revision.trim() ? { revision: revision.trim() } : {}) },
      };
    }
    if (source === 'local') return localPath.trim() ? { local_path: localPath.trim() } : null;
    if (!handoffText.trim()) return null;
    try {
      const doc = JSON.parse(handoffText);
      if (typeof doc !== 'object' || doc === null || Array.isArray(doc)) {
        setProblem('A handoff document is a JSON object.');
        return null;
      }
      return { handoff: doc as Record<string, unknown> };
    } catch (e) {
      setProblem(`That is not valid JSON: ${e instanceof Error ? e.message : 'parse error'}`);
      return null;
    }
  };

  const submit = async () => {
    setProblem(null);
    setRefusal(null);
    const request = body();
    if (!request) return;
    try {
      await onImport(request);
      onClose();
    } catch (e) {
      setRefusal(e);
    }
  };

  const ready =
    source === 'hub' ? !!repoId.trim() && !!pathInRepo.trim() : source === 'local' ? !!localPath.trim() : !!handoffText.trim();

  return (
    <Modal id="jlens-import" isOpen={open} onClose={onClose} title="Import a J-Lens lens" size="lg">
      <div className="stack-y-4" data-testid="jlens-import">
        <div className="flex gap-2 border-b border-slate-700" role="tablist">
          {(['hub', 'local', 'handoff'] as Source[]).map((s) => (
            <button
              key={s}
              type="button"
              role="tab"
              aria-selected={source === s}
              onClick={() => setSource(s)}
              data-testid={`jlens-import-tab-${s}`}
              title={SOURCE_HELP[s]}
              className={`px-3 py-1.5 text-sm border-b-2 -mb-px ${
                source === s ? 'border-cyan-400 text-slate-100' : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              {SOURCE_LABEL[s]}
            </button>
          ))}
        </div>
        <p className="text-xs text-slate-400" data-testid="jlens-import-help">
          {SOURCE_HELP[source]}
        </p>

        {source === 'hub' && (
          <div className="stack-y-2">
            <label className="block text-xs text-slate-400">
              Repository
              <input
                className={fieldClass}
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                placeholder="owner/repository"
                title="The Hugging Face repository holding the lens"
                data-testid="jlens-import-repo"
              />
            </label>
            <label className="block text-xs text-slate-400">
              Path in the repository
              <input
                className={fieldClass}
                value={pathInRepo}
                onChange={(e) => setPathInRepo(e.target.value)}
                placeholder="lenses/my-lens"
                title="The lens directory (or file) inside the repository"
                data-testid="jlens-import-path-in-repo"
              />
            </label>
            <label className="block text-xs text-slate-400">
              Revision (optional)
              <input
                className={fieldClass}
                value={revision}
                onChange={(e) => setRevision(e.target.value)}
                placeholder="main"
                title="A branch, tag or commit. Default main; the commit it resolves to is recorded."
                data-testid="jlens-import-revision"
              />
            </label>
          </div>
        )}

        {source === 'local' && (
          <label className="block text-xs text-slate-400">
            Directory
            <input
              className={fieldClass}
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              placeholder="/data/jlens/my-lens"
              title="A directory under the server's J-Lens root (the JLENS_ROOT setting); a path outside it is refused"
              data-testid="jlens-import-local-path"
            />
          </label>
        )}

        {source === 'handoff' && (
          <div className="stack-y-2">
            <textarea
              value={handoffText}
              onChange={(e) => setHandoffText(e.target.value)}
              rows={8}
              spellCheck={false}
              aria-label="Handoff document"
              title="Paste the handoff document miWorkbench exported, or choose its file below"
              placeholder='{"kind": "miworkbench.jlens-handoff/v1", ...}'
              data-testid="jlens-import-handoff"
              className="w-full rounded-control border border-slate-700 bg-slate-900 p-2 font-mono text-xs text-slate-200"
            />
            <input
              type="file"
              accept=".json,application/json"
              aria-label="Handoff file"
              title="A handoff document saved from miWorkbench"
              data-testid="jlens-import-handoff-file"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void f.text().then(setHandoffText);
              }}
              className="block w-full text-sm text-slate-300 file:mr-3 file:rounded-control file:border-0 file:bg-slate-700 file:px-3 file:py-1.5 file:text-slate-100"
            />
          </div>
        )}

        {problem && (
          <p data-testid="jlens-import-problem" className="text-xs text-red-400">
            {problem}
          </p>
        )}
        {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="jlens-import-refusal" />}

        <div className="flex justify-end gap-2">
          <Button variant="secondary" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!ready || isImporting}
            onClick={() => void submit()}
            data-testid="jlens-import-submit"
            title="Import the lens and run the import checks (structural, naming, envelope). Importing places nothing on a card."
          >
            <Download className="w-4 h-4 mr-1" />
            Import
          </Button>
        </div>
      </div>
    </Modal>
  );
}
