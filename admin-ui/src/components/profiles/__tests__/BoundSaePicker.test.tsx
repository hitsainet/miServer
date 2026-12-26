/**
 * BoundSaePicker (train S-5): the current binding, the SAEs miServer holds, the layer default and the notice that is
 * always shown.
 */

import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { BoundSaePicker } from '../BoundSaePicker';
import { CLUSTER_NOTICE, PROFILE_NOTICE, defaultLayer } from '../boundSae';
import { sae } from '@/test/fixtures/sae';


const SAES = [sae('sae_x', 13), sae('sae_y', 12), sae('sae_z', null)];

describe('BoundSaePicker', () => {
  it('shows the current binding, or that there is none', () => {
    const { unmount } = render(
      <BoundSaePicker kind="cluster" currentSaeId="sae_x" currentLayer={13} saes={SAES}
        value={{ saeId: 'sae_x', layer: 13 }} onChange={() => {}} />,
    );
    expect(screen.getByTestId('bound-sae-current')).toHaveTextContent('Bound to SAE sae_x at layer 13');
    unmount();
    render(<BoundSaePicker kind="cluster" saes={SAES} value={{ saeId: '', layer: null }} onChange={() => {}} />);
    expect(screen.getByTestId('bound-sae-current')).toHaveTextContent('Not bound to an SAE');
  });

  it('always shows the late-bind notice for a cluster, and the remapping notice for a profile', () => {
    const { unmount } = render(
      <BoundSaePicker kind="cluster" saes={SAES} value={{ saeId: '', layer: null }} onChange={() => {}} />,
    );
    expect(screen.getByTestId('bound-sae-notice')).toHaveTextContent(CLUSTER_NOTICE);
    expect(CLUSTER_NOTICE).toMatch(/next activation/);
    expect(CLUSTER_NOTICE).toMatch(/refused/);
    unmount();
    render(<BoundSaePicker kind="profile" saes={SAES} value={{ saeId: '', layer: null }} onChange={() => {}} />);
    expect(screen.getByTestId('bound-sae-notice')).toHaveTextContent(PROFILE_NOTICE);
    expect(PROFILE_NOTICE).toMatch(/not remapped/);
  });

  it('lists every SAE miServer holds, and picking one defaults the layer', () => {
    const onChange = vi.fn();
    render(
      <BoundSaePicker kind="cluster" currentSaeId="sae_x" currentLayer={13} saes={SAES}
        attached={[{ sae_id: 'sae_z', layer: 4 }]} value={{ saeId: 'sae_x', layer: 13 }} onChange={onChange} />,
    );
    const select = screen.getByTestId('bound-sae-select') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.value)).toEqual(['', 'sae_x', 'sae_y', 'sae_z']);
    fireEvent.change(select, { target: { value: 'sae_y' } });
    expect(onChange).toHaveBeenLastCalledWith({ saeId: 'sae_y', layer: 12 }); // its trained layer
    fireEvent.change(select, { target: { value: 'sae_z' } });
    expect(onChange).toHaveBeenLastCalledWith({ saeId: 'sae_z', layer: 4 }); // where it is attached
  });

  it('defaults to the attached layer, then the trained layer, then the current one', () => {
    expect(defaultLayer('sae_y', SAES, [{ sae_id: 'sae_y', layer: 3 }], 13)).toBe(3);
    expect(defaultLayer('sae_y', SAES, [], 13)).toBe(12);
    expect(defaultLayer('sae_z', SAES, [], 13)).toBe(13);
  });
});
