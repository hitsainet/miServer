import { request } from '../services/api';

export function Dead() {
  return <button onClick={() => request('/dead/preview', { method: 'POST' })}>Preview</button>;
}
