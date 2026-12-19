/**
 * Profiles and watchlists from the Hub (2026-12-18). miWorkbench publishes a handoff's intervention profiles and
 * watchlists beside the lens (`<lens directory>/profiles/…`, `/watchlists/…` and `documents-index.json`). Here the
 * operator reads that index and imports one file at a time. The server checks the listed SHA-256 and that the lens is
 * imported here; an import stays inactive (a profile is not activated, a watchlist is not armed).
 */

import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { CloudDownload } from 'lucide-react';

import { Badge, Button, Input } from '@components/common';
import { jlensHubDocumentsApi } from '@/services/jlens';
import type { JLensHubDocumentImported, JLensHubDocumentIndex } from '@/types/jlens';
import { JLENS_KEY } from '@/hooks/useJLens';
import { RefusalNotice } from './RefusalNotice';

export function HubDocumentsPanel() {
  const queryClient = useQueryClient();
  const [repoId, setRepoId] = useState('');
  const [pathInRepo, setPathInRepo] = useState('');
  const [revision, setRevision] = useState('');
  const [index, setIndex] = useState<JLensHubDocumentIndex | null>(null);
  const [imported, setImported] = useState<Record<string, JLensHubDocumentImported>>({});
  const [refusal, setRefusal] = useState<unknown>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const read = async () => {
    setRefusal(null);
    setBusy('index');
    try {
      setIndex(await jlensHubDocumentsApi.list(repoId.trim(), pathInRepo.trim(), revision.trim() || undefined));
      setImported({});
    } catch (e) {
      setIndex(null);
      setRefusal(e);
    } finally {
      setBusy(null);
    }
  };

  const importFile = async (file: string) => {
    if (!index) return;
    setRefusal(null);
    setBusy(file);
    try {
      // Pinned to the commit the index was read at, so the file imported is the one listed.
      const done = await jlensHubDocumentsApi.importDocument({
        repo_id: index.repo_id,
        path_in_repo: index.path_in_repo,
        revision: index.revision,
        file,
      });
      setImported((m) => ({ ...m, [file]: done }));
      await queryClient.invalidateQueries({ queryKey: JLENS_KEY });
    } catch (e) {
      setRefusal(e);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="stack-y-3" data-testid="jlens-hub-documents">
      <div>
        <h3 className="text-base font-semibold text-slate-100">Profiles and watchlists from the Hub</h3>
        <p className="text-sm text-slate-400">
          Read the documents miWorkbench published beside a lens and import them. The lens must be imported here first;
          imports stay inactive.
        </p>
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <Input inputSize="sm" label="Repository" placeholder="owner/repo" value={repoId}
               data-testid="jlens-hub-repo" onChange={(e) => setRepoId(e.target.value)} />
        <Input inputSize="sm" label="Lens directory" placeholder="<model>/jlens/<dataset>" value={pathInRepo}
               data-testid="jlens-hub-path" onChange={(e) => setPathInRepo(e.target.value)} />
        <Input inputSize="sm" label="Revision (optional)" placeholder="main" value={revision}
               data-testid="jlens-hub-revision" onChange={(e) => setRevision(e.target.value)} />
      </div>
      <div>
        <Button size="sm" data-testid="jlens-hub-read" disabled={!repoId.trim() || !pathInRepo.trim() || busy != null}
                onClick={read}>
          <CloudDownload className="w-4 h-4 mr-1" aria-hidden="true" />
          Read index
        </Button>
      </div>
      {refusal != null && (
        <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="jlens-hub-refusal" />
      )}
      {index && (
        <div className="stack-y-2" data-testid="jlens-hub-index">
          <p className="text-xs text-slate-400">
            Commit <code className="font-mono">{index.revision.slice(0, 12)}</code> · lens{' '}
            <code className="font-mono">{index.lens_sha256.slice(0, 12)}</code>{' '}
            {index.lens_held ? (
              <Badge variant="success">lens imported</Badge>
            ) : (
              <span data-testid="jlens-hub-lens-missing"><Badge variant="warning">lens not imported here</Badge></span>
            )}
          </p>
          {index.documents.length === 0 ? (
            <p className="text-sm text-slate-400">The index lists no documents.</p>
          ) : (
            <ul className="stack-y-1">
              {index.documents.map((d) => (
                <li key={d.file} className="flex items-center justify-between gap-2 text-sm text-slate-200">
                  <span>
                    <Badge>{d.kind}</Badge> <code className="font-mono">{d.file}</code>
                  </span>
                  {imported[d.file] ? (
                    <span className="text-xs text-emerald-300" data-testid={`jlens-hub-imported-${d.file}`}>
                      imported as {imported[d.file].profile_id ?? imported[d.file].watchlist_id}
                    </span>
                  ) : (
                    <Button size="sm" variant="secondary" data-testid={`jlens-hub-import-${d.file}`}
                            disabled={busy != null} onClick={() => importFile(d.file)}>
                      Import
                    </Button>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
