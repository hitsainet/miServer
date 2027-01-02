/**
 * 056 (ENH-019) FR-056.7, 3.3a: the Arm to steer dialog. Every describer fact key renders; a refusal shows its
 * code and fix and disables Confirm; α is bounded by alpha_range and (0, 1]; Confirm sends the confirm token.
 *
 * MUTATION CONTROLS (scratch controls.md): `refusal === null` dropped from canConfirm → the refusal case red.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { ARM_FACTS, installBarrierFake } from '@/test/barrierFake';

import { ArmBarrierDialog } from '../ArmBarrierDialog';
import { FACT_GROUPS } from '../BarrierFacts';

afterEach(() => vi.unstubAllGlobals());

function renderDialog() {
  const arm = vi.fn(async () => ({}));
  const onClose = vi.fn();
  render(<ArmBarrierDialog probeId="pb_1" probeName="harm-barrier" isOpen onClose={onClose} arm={arm} />);
  return { arm, onClose };
}

describe('ArmBarrierDialog', () => {
  it('renders every IC-056-8 fact key the describer returns, in the three groups', async () => {
    installBarrierFake();
    renderDialog();
    await screen.findByTestId('barrier-facts');
    for (const key of Object.keys(ARM_FACTS)) expect(screen.getByTestId(`barrier-fact-${key}`)).toBeInTheDocument();
    expect(FACT_GROUPS.map((g) => g.title)).toEqual(['What it guards', 'How it steers', 'What it costs']);
    expect(screen.getByTestId('barrier-facts-costs')).toHaveTextContent('Measured cost');
    // every fact the server sends has a home, in words: no 'Other facts', no raw JSON
    expect(screen.queryByTestId('barrier-facts-other')).toBeNull();
    expect(screen.getByTestId('barrier-facts')).not.toHaveTextContent(/[{}"]/);
    expect(screen.getByTestId('barrier-fact-parity')).toHaveTextContent('passed yes');
    await waitFor(() => expect(screen.getByTestId('arm-barrier-confirm')).toBeEnabled());
  });

  it('a refusing preview shows the code and the fix and disables Confirm', async () => {
    installBarrierFake({
      preview: () => ({
        status: 200,
        data: {
          probe_id: 'pb_1', facts: ARM_FACTS, confirm_token: 'ct_1',
          refusal: { code: 'BARRIER_STEER_PARITY_REQUIRED', message: 'Parity has not passed.', details: { fix: 'Run the parity check.', next: 'miserver_probe_parity' } },
        },
      }),
    });
    renderDialog();
    expect(await screen.findByTestId('arm-barrier-refusal')).toHaveTextContent('BARRIER_STEER_PARITY_REQUIRED');
    expect(screen.getByTestId('arm-barrier-fix')).toHaveTextContent('Run the parity check.');
    expect(screen.getByTestId('arm-barrier-confirm')).toBeDisabled();
  });

  it('a preview answering 409 shows the refusal and disables Confirm', async () => {
    installBarrierFake({
      preview: () => ({ status: 409, error: { code: 'BARRIER_STEER_DISABLED', message: 'Barrier steering is off.', details: { fix: 'Turn on BARRIER_STEERING_ENABLED.' } } }),
    });
    renderDialog();
    expect(await screen.findByTestId('arm-barrier-refusal')).toHaveTextContent('BARRIER_STEER_DISABLED');
    expect(screen.getByTestId('arm-barrier-fix')).toHaveTextContent('Turn on BARRIER_STEERING_ENABLED.');
    expect(screen.getByTestId('arm-barrier-confirm')).toBeDisabled();
  });

  it('α outside alpha_range or (0, 1] disables Confirm; the input is bounded', async () => {
    installBarrierFake();
    renderDialog();
    await waitFor(() => expect(screen.getByTestId('arm-barrier-confirm')).toBeEnabled());
    const input = screen.getByTestId('arm-barrier-alpha');
    expect(input).toHaveAttribute('min', '0.01');
    expect(input).toHaveAttribute('max', '0.2');
    fireEvent.change(input, { target: { value: '0.5' } });
    expect(screen.getByTestId('arm-barrier-alpha-error')).toBeInTheDocument();
    expect(screen.getByTestId('arm-barrier-confirm')).toBeDisabled();
    fireEvent.change(input, { target: { value: '0' } });
    expect(screen.getByTestId('arm-barrier-confirm')).toBeDisabled();
  });

  it('an α change previews again (debounced) with the new α', async () => {
    const { calls } = installBarrierFake();
    renderDialog();
    await waitFor(() => expect(screen.getByTestId('arm-barrier-confirm')).toBeEnabled());
    fireEvent.change(screen.getByTestId('arm-barrier-alpha'), { target: { value: '0.1' } });
    fireEvent.change(screen.getByTestId('arm-barrier-alpha'), { target: { value: '0.12' } });
    await waitFor(() => expect(calls.some((c) => c.path === '/api/probes/pb_1/steer/preview?alpha=0.12')).toBe(true));
    expect(calls.some((c) => c.path === '/api/probes/pb_1/steer/preview?alpha=0.1')).toBe(false);
  });

  it('Confirm arms once with α and the confirm token (D35)', async () => {
    installBarrierFake();
    const { arm, onClose } = renderDialog();
    await waitFor(() => expect(screen.getByTestId('arm-barrier-confirm')).toBeEnabled());
    fireEvent.click(screen.getByTestId('arm-barrier-confirm'));
    await waitFor(() => expect(arm).toHaveBeenCalledTimes(1));
    expect(arm).toHaveBeenCalledWith({ probeId: 'pb_1', body: { alpha: 0.05, confirm_token: 'ct_1' } });
    await waitFor(() => expect(onClose).toHaveBeenCalled());
  });

  it('no confirm token, no Confirm', async () => {
    installBarrierFake({ preview: () => ({ status: 200, data: { probe_id: 'pb_1', facts: ARM_FACTS, refusal: null, confirm_token: null } }) });
    renderDialog();
    await screen.findByTestId('barrier-facts');
    expect(screen.getByTestId('arm-barrier-confirm')).toBeDisabled();
  });
});
