/**
 * Migration 050: the operator applies and removes a LoRA adapter with no token.
 *
 * Asserts the WIRE: the apply sends `POST /api/adapter/apply` with the typed path and NO Authorization header, the
 * remove sends `POST /api/adapter/remove`, each once; a refusal is shown with its code.
 *
 * MUTATION CONTROLS: point the apply at `/weights/adapter/load` -> red; drop the path from the body -> red; render
 * the refusal without its code -> red.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { OperatorAdapterActions } from '../OperatorAdapterActions';

function stubFetch(answer: { status: number; body: unknown }) {
  const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) =>
    new Response(JSON.stringify(answer.body), { status: answer.status, headers: { 'Content-Type': 'application/json' } }));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe('OperatorAdapterActions', () => {
  it('applies the typed path with no token, once', async () => {
    const fetchMock = stubFetch({ status: 200, body: { success: true, data: {}, error: null } });
    render(<OperatorAdapterActions />);
    fireEvent.change(screen.getByLabelText('Operator adapter path'), { target: { value: ' run/adapters/step-000050 ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Apply adapter' }));
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('Apply adapter: done.'));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/adapter\/apply$/);
    expect(init?.method).toBe('POST');
    expect(JSON.parse(String(init?.body))).toEqual({ path: 'run/adapters/step-000050' });
    expect(JSON.stringify(init?.headers ?? {})).not.toMatch(/Authorization/i);
  });

  it('removes with one POST and shows a refusal with its code', async () => {
    const fetchMock = stubFetch({
      status: 409,
      body: { success: false, data: null, error: { code: 'NO_ADAPTER_LOADED', message: 'No adapter is applied.' } },
    });
    render(<OperatorAdapterActions />);
    fireEvent.click(screen.getByRole('button', { name: 'Remove adapter' }));
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('NO_ADAPTER_LOADED'));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/adapter\/remove$/);
  });

  it('cannot apply without a path', () => {
    stubFetch({ status: 200, body: {} });
    render(<OperatorAdapterActions />);
    expect(screen.getByRole('button', { name: 'Apply adapter' })).toBeDisabled();
  });
});
