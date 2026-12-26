import type { ReactElement } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render } from '@testing-library/react';

/**
 * Renders inside a QueryClientProvider, as App.tsx does in production. Queries are disabled so a page
 * test never reaches the network; mutations still run against whatever the test mocks.
 */
export function renderWithQueryClient(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, enabled: false } } });
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>);
}
