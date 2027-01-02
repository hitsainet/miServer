/**
 * SteeringPage orientation UX: the page is a VIEW of currently-applied
 * steering — the empty state must say how to populate it (activate a
 * cluster/profile), and populated sliders attribute the active cluster.
 */

import { describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

const listMock = vi.fn();
const saveCurrentMock = vi.fn();

vi.mock('@/services/api', () => ({
  clusterApi: { list: (...args: unknown[]) => listMock(...args) },
  // DEF-8 (train S-7): the page reads the attached set for its "Steer through" choice.
  saeApi: { attachments: async () => ({ entries: [] }) },
}));

const serverState = {
  loadedModel: { id: 1, name: 'org/tiny-model' },
  attachedSAE: { id: 2, d_sae: 16384, trained_layer: 6 },
  steering: { enabled: false, features: [] as { index: number; strength: number }[] } as {
    enabled: boolean;
    features: { index: number; strength: number }[];
    strength_unit?: string;
    range?: { value: number; source: Record<string, string> } | null;
  },
};

vi.mock('@stores/serverStore', () => ({
  useServerStore: () => serverState,
}));
vi.mock('@hooks/useModels', () => ({ useModels: () => ({}) }));
vi.mock('@hooks/useSAE', () => ({ useSAE: () => ({}) }));
vi.mock('@hooks/useProfiles', () => ({
  useProfiles: () => ({ saveCurrentProfile: saveCurrentMock, isSavingCurrent: false }),
}));
vi.mock('@hooks/useSteering', () => ({
  useSteering: () => ({
    isLoading: false,
    setFeature: vi.fn(),
    isSetting: false,
    batchSetFeatures: vi.fn(),
    removeFeature: vi.fn(),
    isRemoving: false,
    clearFeatures: vi.fn(),
    isClearing: false,
    enableSteering: vi.fn(),
    disableSteering: vi.fn(),
    isEnabling: false,
    isDisabling: false,
  }),
}));

import { SteeringPage } from '../SteeringPage';

function renderPage() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <SteeringPage />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe('SteeringPage orientation', () => {
  it('shows the strength unit and the steering range with its source (ENH-018 049)', async () => {
    serverState.steering = {
      enabled: false,
      features: [],
      strength_unit: 'raw_decoder_absolute',
      range: { value: 300, source: { kind: 'to_be_measured', ref: 'relative-strength-study' } },
    };
    listMock.mockResolvedValue({ clusters: [] });
    renderPage();
    const line = await screen.findByTestId('steering-range');
    expect(line).toHaveTextContent('raw_decoder_absolute');
    expect(line).toHaveTextContent('300');
    expect(line).toHaveTextContent('to_be_measured');
  });

  it('empty state explains activation and links to Clusters/Profiles', async () => {
    serverState.steering = { enabled: false, features: [] };
    listMock.mockResolvedValue({ clusters: [] });
    renderPage();
    expect(await screen.findByText('No active steering')).toBeInTheDocument();
    expect(screen.getByText(/Activate an imported cluster or a saved profile/)).toBeInTheDocument();
    expect(screen.getByText('Go to Clusters')).toBeInTheDocument();
    expect(screen.getByText('Go to Profiles')).toBeInTheDocument();
  });

  it('attributes populated sliders to the active cluster by name', async () => {
    serverState.steering = { enabled: true, features: [{ index: 100, strength: 1.2 }] };
    listMock.mockResolvedValue({
      clusters: [
        {
          id: 'prof_c1',
          name: 'fear cluster',
          is_active: true,
          member_count: 1,
          members: [[100, 'fear_of_water', 1.2]],
        },
      ],
    });
    renderPage();
    expect(
      await screen.findByText(/1 feature from cluster "fear cluster"/)
    ).toBeInTheDocument();
  });

  it('the strength card links to what a strength value means (ENH-004)', async () => {
    serverState.steering = { enabled: false, features: [] };
    listMock.mockResolvedValue({ clusters: [] });
    renderPage();
    await screen.findByText('No active steering');
    const help = screen.getByRole('link', { name: 'How strong should a strength be?' });
    expect(help).toHaveAttribute('href', '/help/steering');
    expect(screen.getByTestId('manual-link-steering').getAttribute('href')).toMatch(/#strength-values$/);
  });
});

// S-5 review: "Save as Profile" calls the save-current route (through useProfiles' `saveCurrentProfile`), which records
// the SAE and layer; it called `createProfile` with `save_current`, a field the create route ignores. Nothing pinned
// the page's call. MUTATION CONTROLS (train_s5_review_2026-11-30.md, M-SP1, M-SP2): the description dropped from the
// call; `createProfile` destructured in its place.
describe('SteeringPage Save as Profile (S-5)', () => {
  it('saves the live steering through saveCurrentProfile, once, with the name and description', async () => {
    saveCurrentMock.mockReset();
    saveCurrentMock.mockResolvedValue({ id: 'prof_n', name: 'mine' });
    serverState.steering = { enabled: true, features: [{ index: 100, strength: 1.2 }] };
    listMock.mockResolvedValue({ clusters: [] });
    renderPage();
    fireEvent.click(await screen.findByRole('button', { name: /Save as Profile/ }));
    fireEvent.change(screen.getByLabelText('Profile Name'), { target: { value: 'mine' } });
    fireEvent.change(document.querySelector('textarea') as HTMLTextAreaElement, { target: { value: 'my words' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Profile/ }));
    await waitFor(() => expect(saveCurrentMock).toHaveBeenCalledTimes(1));
    expect(saveCurrentMock).toHaveBeenCalledWith({ name: 'mine', description: 'my words' });
  });
});
