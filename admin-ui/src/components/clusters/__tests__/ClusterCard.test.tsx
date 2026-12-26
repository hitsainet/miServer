/**
 * Tests for ClusterCard (Feature 8): badges, unbound gating, warnings,
 * intensity dial commit semantics, narrative toggle.
 */

import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { ClusterCard } from '../ClusterCard';
import type { ClusterSummary } from '@/types/clusters';

function makeCluster(overrides: Partial<ClusterSummary> = {}): ClusterSummary {
  return {
    id: 'prof_c1',
    name: 'fear cluster',
    description: 'Steers toward fear.',
    is_active: false,
    intensity: 1.0,
    sensing_enabled: false,
    member_count: 3,
    display_token: 'fear',
    bound: true,
    warnings: [],
    created_at: '2026-07-16T00:00:00Z',
    updated_at: '2026-07-16T00:00:00Z',
    ...overrides,
  };
}

const noop = () => {};

function renderCard(cluster: ClusterSummary, handlers: Partial<Record<string, () => void>> = {}) {
  const onSetIntensity = vi.fn();
  render(
    <ClusterCard
      cluster={cluster}
      onActivate={handlers.onActivate ?? noop}
      onDeactivate={handlers.onDeactivate ?? noop}
      onSetIntensity={onSetIntensity}
      onExport={handlers.onExport ?? noop}
    />
  );
  return { onSetIntensity };
}

describe('ClusterCard', () => {
  it('renders identity, token badge, and member count', () => {
    renderCard(makeCluster());
    expect(screen.getByText('fear cluster')).toBeInTheDocument();
    expect(screen.getByText('fear')).toBeInTheDocument();
    expect(screen.getByText(/3 members/)).toBeInTheDocument();
  });

  it('keeps Activate ENABLED for unbound clusters (activation is the binding mechanism)', () => {
    // Review find: disabling it made unbound imports permanently stuck —
    // the server-side gate refuses incompatible activations anyway.
    renderCard(makeCluster({ bound: false }));
    const btn = screen.getByRole('button', { name: /Activate/ });
    expect(btn).toBeEnabled();
    expect(btn).toHaveAttribute('title', expect.stringContaining('binds'));
    expect(screen.getByText('unbound')).toBeInTheDocument();
  });

  it('honors the authored intensity_range for the slider bounds', () => {
    renderCard(makeCluster({ intensity_range: [0.5, 1.5] }));
    const slider = screen.getByLabelText('Intensity for fear cluster');
    expect(slider).toHaveAttribute('min', '0');   // dial-off always allowed
    expect(slider).toHaveAttribute('max', '1.5'); // authored ceiling enforced
  });

  it('shows Deactivate for the active cluster', () => {
    renderCard(makeCluster({ is_active: true }));
    expect(screen.getByRole('button', { name: /Deactivate/ })).toBeInTheDocument();
    expect(screen.getByText('active')).toBeInTheDocument();
  });

  it('surfaces import warnings', () => {
    renderCard(makeCluster({ warnings: ['Layer mismatch: definition L12, attached L6'] }));
    expect(screen.getByText(/Layer mismatch/)).toBeInTheDocument();
  });

  it('commits the intensity only on release (not every drag tick)', () => {
    const { onSetIntensity } = renderCard(makeCluster());
    const slider = screen.getByLabelText('Intensity for fear cluster');
    fireEvent.change(slider, { target: { value: '1.5' } });
    expect(onSetIntensity).not.toHaveBeenCalled();
    fireEvent.mouseUp(slider);
    expect(onSetIntensity).toHaveBeenCalledWith(1.5);
  });

  it('does not commit when released at the original value', () => {
    const { onSetIntensity } = renderCard(makeCluster({ intensity: 1.0 }));
    const slider = screen.getByLabelText('Intensity for fear cluster');
    fireEvent.mouseUp(slider);
    expect(onSetIntensity).not.toHaveBeenCalled();
  });

  it('toggles the narrative', () => {
    renderCard(makeCluster());
    expect(screen.queryByText('Steers toward fear.')).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('Narrative'));
    expect(screen.getByText('Steers toward fear.')).toBeInTheDocument();
  });

  it('shows hub provenance badge and repo ref', () => {
    renderCard(makeCluster({
      hub_ref: { repo_id: 'org/pack', revision: 'main', path: 'fear.cluster.json' },
    }));
    expect(screen.getByText('hub')).toBeInTheDocument();
    expect(screen.getByText(/org\/pack@main/)).toBeInTheDocument();
  });
});

// ── train S-5: the bound-SAE control and the activation refusal ──────────────────────────────────────────

describe('ClusterCard edit and refusal (S-5)', () => {
  it('offers Edit when the page wires it, naming the cluster, and calls the handler once', () => {
    const onEdit = vi.fn();
    render(
      <ClusterCard cluster={makeCluster({ sae_id: 'sae_x', layer: 13 })} onActivate={noop} onDeactivate={noop}
        onSetIntensity={noop} onExport={noop} onEdit={onEdit} />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit cluster fear cluster' }));
    expect(onEdit).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/SAE sae_x/)).toBeInTheDocument();
  });

  it('has no such button when the page does not wire it', () => {
    renderCard(makeCluster());
    expect(screen.queryByTestId('edit-cluster')).not.toBeInTheDocument();
  });

  it('keeps the activation refusal on the card, with both hashes and the previous bind', () => {
    render(
      <ClusterCard cluster={makeCluster()} onActivate={noop} onDeactivate={noop} onSetIntensity={noop}
        onExport={noop}
        activationRefusal={{
          code: 'VALIDATION_ERROR',
          message: "Cluster 'fear cluster' was built on SAE weights sha256 9c5fc68747da…",
          details: {
            declared_weights_sha256: '9c5fc68747daa509cc183f6908b16ca5d36980b50995f5a4a69dec468ccea02a',
            attached_weights_sha256: 'd593076a0000000000000000000000000000000000000000000000000000beef',
            attached_sae_id: 'sae_y',
            import_sae_id: null,
          },
        }} />,
    );
    const alert = screen.getByRole('alert');
    expect(alert).toHaveTextContent('Activation refused (VALIDATION_ERROR)');
    // S-5 review: the message above also carries the declared hash, so the next line passed with the details row
    // gone. Each row is read by its label. MUTATION CONTROL (M-CC1): the 'Definition built on weights' row removed.
    const row = (label: string) => within(alert).getByText(label).nextElementSibling?.textContent;
    expect(row('Definition built on weights')).toBe('9c5fc68747da…');
    expect(row('Attached SAE weights')).toBe('d593076a0000…');
    expect(row('Attached SAE')).toBe('sae_y');
    expect(row('Bound before')).toBe('by an edit (no import compared)');
    expect(alert).toHaveTextContent('9c5fc68747da…');
    expect(alert).toHaveTextContent('d593076a0000…');
    expect(alert).toHaveTextContent('sae_y');
    expect(alert).toHaveTextContent('by an edit');
  });

  // ENH-018 049 (FR-049.11): the list answer's max_servable_intensity shows on the card, not only after an import.
  it('shows the largest servable intensity from the cluster answer', () => {
    renderCard(makeCluster({ max_servable_intensity: 12.5 }));
    expect(screen.getByTestId('max-servable')).toHaveTextContent('12.50');
  });

  it('shows no largest servable intensity when the answer has none', () => {
    renderCard(makeCluster({ max_servable_intensity: null }));
    expect(screen.queryByTestId('max-servable')).toBeNull();
  });
});
