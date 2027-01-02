/**
 * ProfileForm's edit mode (train S-5): the bound SAE is part of the edit, and sent only when it changed.
 */

import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { ProfileForm } from '../ProfileForm';
import { PROFILE_NOTICE } from '../BoundSaePicker';
import { sae } from '@/test/fixtures/sae';
import type { Profile } from '@/types';

const PROFILE: Profile = {
  id: 'prof_1', name: 'formal', description: 'd', features: [], sae_id: 'sae_x', layer: 13,
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
};

function renderForm() {
  const onSubmit = vi.fn();
  render(<ProfileForm isOpen onClose={() => {}} onSubmit={onSubmit} profile={PROFILE}
    saes={[sae('sae_x', 13), sae('sae_y', 12)]} />);
  return onSubmit;
}

describe('ProfileForm (edit)', () => {
  it('shows the binding and the notice', () => {
    renderForm();
    expect(screen.getByTestId('bound-sae-current')).toHaveTextContent('Bound to SAE sae_x at layer 13');
    expect(screen.getByTestId('bound-sae-notice')).toHaveTextContent(PROFILE_NOTICE);
  });

  it('a changed SAE sends sae_id and layer', () => {
    const onSubmit = renderForm();
    fireEvent.change(screen.getByTestId('bound-sae-select'), { target: { value: 'sae_y' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit).toHaveBeenCalledWith({ name: 'formal', sae_id: 'sae_y', layer: 12 });
  });

  it('an unchanged binding is left out', () => {
    const onSubmit = renderForm();
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenCalledWith({ name: 'formal' });
  });

  it('a changed layer alone is sent with the SAE', () => {
    const onSubmit = renderForm();
    fireEvent.change(screen.getByTestId('bound-sae-layer'), { target: { value: '7' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenCalledWith({ name: 'formal', sae_id: 'sae_x', layer: 7 });
  });

  // S-5 review: the edit sent `description.trim() || undefined`, so clearing a description sent nothing and the old
  // one stayed. MUTATION CONTROL (train_s5_review_2026-11-30.md, M-PF1): the changed-description line removed.
  it('a cleared description is sent as an empty string, and a changed one as itself', () => {
    const onSubmit = renderForm();
    const description = screen.getByPlaceholderText("Brief description of this profile's purpose");
    fireEvent.change(description, { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenLastCalledWith({ name: 'formal', description: '' });
    fireEvent.change(description, { target: { value: '  newer  ' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenLastCalledWith({ name: 'formal', description: 'newer' });
    expect(onSubmit).toHaveBeenCalledTimes(2);
  });
});

describe('ProfileForm (create)', () => {
  it('sends the current features as the steering map, never as features', () => {
    const onSubmit = vi.fn();
    render(<ProfileForm isOpen onClose={() => {}} onSubmit={onSubmit}
      currentFeatures={[{ index: 5, strength: 2 }, { index: 12, strength: -1.5 }]} />);
    fireEvent.change(screen.getByPlaceholderText('e.g., Formal Writing'), { target: { value: 'formal' } });
    fireEvent.click(screen.getByRole('button', { name: /Create Profile/ }));
    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit).toHaveBeenCalledWith({ name: 'formal', description: undefined, steering: { 5: 2, 12: -1.5 } });
    expect(onSubmit.mock.calls[0][0]).not.toHaveProperty('features');
  });

  // S-5 review (the builder's debt 2): with the page's save-current handler, "Save current steering configuration"
  // goes to save-current, which records the SAE and layer; the create sent only the values, so no SAE was bound.
  // MUTATION CONTROL (M-PF2): the save-current branch removed.
  it('saving the current steering goes to onSaveCurrent, not to the create', () => {
    const onSubmit = vi.fn();
    const onSaveCurrent = vi.fn();
    render(<ProfileForm isOpen onClose={() => {}} onSubmit={onSubmit} onSaveCurrent={onSaveCurrent}
      currentFeatures={[{ index: 5, strength: 2 }]} />);
    fireEvent.change(screen.getByPlaceholderText('e.g., Formal Writing'), { target: { value: ' formal ' } });
    fireEvent.click(screen.getByRole('button', { name: /Create Profile/ }));
    expect(onSaveCurrent).toHaveBeenCalledTimes(1);
    expect(onSaveCurrent).toHaveBeenCalledWith({ name: 'formal', description: undefined });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('an empty profile (box unticked) is still a create, with no steering', () => {
    const onSubmit = vi.fn();
    const onSaveCurrent = vi.fn();
    render(<ProfileForm isOpen onClose={() => {}} onSubmit={onSubmit} onSaveCurrent={onSaveCurrent}
      currentFeatures={[{ index: 5, strength: 2 }]} />);
    fireEvent.change(screen.getByPlaceholderText('e.g., Formal Writing'), { target: { value: 'empty' } });
    fireEvent.click(screen.getByLabelText('Save current steering configuration'));
    fireEvent.click(screen.getByRole('button', { name: /Create Profile/ }));
    expect(onSaveCurrent).not.toHaveBeenCalled();
    expect(onSubmit).toHaveBeenCalledWith({ name: 'empty', description: undefined, steering: undefined });
  });
});

describe('ProfileForm steering barriers (056 D28)', () => {
  it('shows the stored barrier ids and sends the changed list only', async () => {
    const { parseBarrierIds } = await import('../ProfileForm');
    expect(parseBarrierIds(' a, b ,, a ,c')).toEqual(['a', 'b', 'c']);
    const onSubmit = vi.fn();
    render(<ProfileForm isOpen onClose={() => {}} onSubmit={onSubmit}
      profile={{ ...PROFILE, barrier_ids: ['pb_1'] }} saes={[sae('sae_x', 13)]} />);
    const input = screen.getByTestId('profile-barrier-ids');
    expect(input).toHaveValue('pb_1');
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenLastCalledWith({ name: 'formal' });
    fireEvent.change(input, { target: { value: 'pb_1, pb_2' } });
    fireEvent.click(screen.getByRole('button', { name: /Save Changes/ }));
    expect(onSubmit).toHaveBeenLastCalledWith({ name: 'formal', barrier_ids: ['pb_1', 'pb_2'] });
  });
});
