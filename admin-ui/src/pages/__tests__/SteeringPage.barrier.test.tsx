/**
 * 056 (ENH-019) FR-056.47 wiring: the Steering page mounts the Steering barriers section, with or without an SAE
 * (barrier steering needs none). Removing `<BarrierSteeringSection />` from the page turns this red.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen } from '@testing-library/react';

import { installBarrierFake } from '@/test/barrierFake';

const serverState = {
  loadedModel: { id: 1, name: 'org/tiny-model' } as { id: number; name: string } | null,
  attachedSAE: null as unknown,
  steering: { enabled: false, features: [] },
};
vi.mock('@stores/serverStore', () => ({ useServerStore: () => serverState }));
vi.mock('@hooks/useModels', () => ({ useModels: () => ({}) }));
vi.mock('@hooks/useSAE', () => ({ useSAE: () => ({}) }));
vi.mock('@hooks/useProfiles', () => ({ useProfiles: () => ({ saveCurrentProfile: vi.fn(), isSavingCurrent: false }) }));
vi.mock('@hooks/useSteering', () => ({ useSteering: () => ({ isLoading: false }) }));

import { SteeringPage } from '../SteeringPage';

afterEach(() => vi.unstubAllGlobals());

function renderPage() {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><SteeringPage /></MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('Steering page → Steering barriers', () => {
  it('mounts the section and reads the status when no SAE is attached', async () => {
    const { calls } = installBarrierFake();
    renderPage();
    expect(screen.getByText('No SAE Attached')).toBeInTheDocument();
    expect(await screen.findByTestId('barrier-setting')).toBeInTheDocument();
    expect(calls.filter((c) => c.path === '/api/probes/steering')).toHaveLength(1);
  });

  it('mounts the section when no model is loaded', async () => {
    serverState.loadedModel = null;
    installBarrierFake();
    renderPage();
    expect(await screen.findByTestId('barrier-steering-section')).toBeInTheDocument();
  });
});
