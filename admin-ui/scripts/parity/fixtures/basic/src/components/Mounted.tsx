import { useThings } from '../hooks/useThings';
import { requestJson, thingsApi } from '../services/api';

export function Mounted({ onArchive }: { onArchive: (id: string) => void }) {
  const { archive } = useThings();
  const save = (id: string, colour: string) =>
    fetch(`/api/widgets/${id}/save`, { method: 'POST', body: JSON.stringify({ colour }) });
  const removeFile = (id: string) => requestJson(`/v1/files/${id}`, { method: 'DELETE' });
  return (
    <div>
      <button onClick={() => onArchive('a')}>Archive</button>
      <button onClick={() => void archive('b')}>Archive through the hook</button>
      <button onClick={() => thingsApi.setEnabled('a', 'enable')}>On</button>
      <button onClick={() => thingsApi.page()}>List</button>
      <button onClick={() => removeFile('f')}>Delete file</button>
      <button onClick={() => save('w', 'red')}>Save</button>
    </div>
  );
}
