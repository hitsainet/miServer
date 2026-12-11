const API_BASE = '/api';

export async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE}${endpoint}`, { ...options });
  return (await response.json()) as T;
}

export async function requestJson<T>(url: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(url, { ...init });
  return (await response.json()) as T;
}

export async function requestPage<T>(endpoint: string): Promise<T[]> {
  const response = await fetch(`${API_BASE}${endpoint}`);
  return (await response.json()) as T[];
}

export const thingsApi = {
  archive: (id: string) => request(`/things/${id}/archive`, { method: 'POST', body: JSON.stringify({ reason: 'x' }) }),
  remove: (id: string) => request(`/things/${id}`, { method: 'DELETE' }),
  setEnabled: (id: string, action: 'enable' | 'disable') => request(`/things/${id}/${action}`, { method: 'POST' }),
  page: () => requestPage('/things'),
};
