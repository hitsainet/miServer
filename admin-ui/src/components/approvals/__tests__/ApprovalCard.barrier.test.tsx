/**
 * 056 (ENH-019) FR-056.48, 8.15: the Approvals card for `barrier_steer_arm` and `barrier_steer_disarm` renders the
 * IC-056-8 facts in the Arm to steer dialog's groups (one `BarrierFacts`), and a `guard_setting_write` naming a
 * capture key says "Turns on recording of user text".
 *
 * MUTATION CONTROLS (scratch controls.md): `namesCaptureKey` returns false → the capture-words case red.
 */
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import { approval } from '@/test/approvalsFake';
import { ARM_FACTS } from '@/test/barrierFake';

import { ApprovalCard } from '../ApprovalCard';
import { BARRIER_ACTIONS, CAPTURE_WORDS } from '../approvalWords';

const arm = approval({
  approval_id: `apr_${'b'.repeat(32)}`,
  action: 'barrier_steer_arm',
  action_label: BARRIER_ACTIONS.barrier_steer_arm,
  summary: ARM_FACTS,
  payload: { probe_id: 'pb_1', alpha: 0.05 },
});

const disarm = approval({
  approval_id: `apr_${'d'.repeat(32)}`,
  action: 'barrier_steer_disarm',
  action_label: BARRIER_ACTIONS.barrier_steer_disarm,
  summary: { probe: 'harm-barrier (pb_1)', layer: 12, alpha: 0.05, scope: 'requests served while the active profile "acceptance" names this barrier probe' },
  payload: { probe_id: 'pb_1' },
});

function guardWrite(key: string, value: unknown) {
  return approval({
    approval_id: `apr_${'e'.repeat(32)}`,
    action: 'guard_setting_write',
    action_label: 'Change a guard setting in miServer',
    summary: { Setting: key, 'After approval': JSON.stringify(value) },
    payload: { key, value },
  });
}

describe('barrier steering approval cards', () => {
  it('an arm card shows every fact key in the dialog groups', () => {
    render(<MemoryRouter><ApprovalCard approval={arm} /></MemoryRouter>);
    const card = screen.getByTestId(`approval-card-${arm.approval_id}`);
    expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent(BARRIER_ACTIONS.barrier_steer_arm);
    for (const key of Object.keys(ARM_FACTS)) expect(within(card).getByTestId(`barrier-fact-${key}`)).toBeInTheDocument();
    expect(within(card).getByTestId('barrier-facts-guards')).toHaveTextContent('What it guards');
    expect(within(card).getByTestId('barrier-facts-steers')).toHaveTextContent('How it steers');
    expect(within(card).getByTestId('barrier-facts-costs')).toHaveTextContent('What it costs');
    expect(within(card).queryByTestId('approval-capture-words')).toBeNull();
  });

  it('a disarm card shows its facts', () => {
    render(<MemoryRouter><ApprovalCard approval={disarm} /></MemoryRouter>);
    const card = screen.getByTestId(`approval-card-${disarm.approval_id}`);
    expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent(BARRIER_ACTIONS.barrier_steer_disarm);
    expect(within(card).getByTestId('barrier-fact-probe')).toHaveTextContent('harm-barrier (pb_1)');
    expect(within(card).getByTestId('barrier-fact-layer')).toHaveTextContent('12');
  });

  it.each([
    ['BARRIER_STEER_CAPTURE_PROBE_IDS', ['pb_1']],
    ['BARRIER_STEER_CAPTURE_UNTIL', '2026-12-29T03:00:00Z'],
    ['BARRIER_STEER_CAPTURE_RETENTION_DAYS', 10],
  ])('a guard_setting_write naming %s says "%s"', (key, value) => {
    const a = guardWrite(key, value);
    render(<MemoryRouter><ApprovalCard approval={a} /></MemoryRouter>);
    expect(screen.getByTestId('approval-capture-words')).toHaveTextContent(CAPTURE_WORDS);
  });

  it('a guard_setting_write for another key does not', () => {
    render(<MemoryRouter><ApprovalCard approval={guardWrite('BARRIER_STEER_MAX_ARMED', 8)} /></MemoryRouter>);
    expect(screen.queryByTestId('approval-capture-words')).toBeNull();
  });
});
