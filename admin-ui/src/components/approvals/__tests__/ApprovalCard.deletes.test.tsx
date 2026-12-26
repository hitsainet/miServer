/**
 * ENH-014 PW1 (migration 044): the two new actions, `probe_session_delete` and `batch_output_delete`, render through
 * the generic card: the server's label as the heading and its facts in order (FPRD O-5: no per-action words are
 * needed). The facts are the shape `approval_facts.probe_session_delete` and `batch_output_delete` return; counts and
 * ids only, never the users' text.
 */
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import { approval } from '@/test/approvalsFake';
import { ApprovalCard } from '../ApprovalCard';

const session = approval({
  action: 'probe_session_delete',
  action_label: 'Delete a probe session in miServer',
  requested_by: 'agent:cleaner',
  summary: { Session: 'ps_1', 'Turns it deletes': 2, 'Recorded texts it deletes': 1,
    Verdicts: '4 kept, detached from the session', 'Can it be undone': "No: the users' text is gone for good" },
  payload: { session_id: 'ps_1', events: 'keep' },
});

const output = approval({
  action: 'batch_output_delete',
  action_label: 'Delete a batch result file in miServer',
  requested_by: 'agent:cleaner',
  summary: { File: 'file-out1', 'File name': 'results.jsonl', Kind: 'a batch result file (generated text)' },
  payload: { file_id: 'file-out1' },
});

describe('the two delete cards', () => {
  it.each([
    [session, 'Delete a probe session in miServer', 'Recorded texts it deletes'],
    [output, 'Delete a batch result file in miServer', 'a batch result file (generated text)'],
  ])('renders the server label and facts', (a, heading, fact) => {
    render(<MemoryRouter><ApprovalCard approval={a} /></MemoryRouter>);
    const card = screen.getByTestId(`approval-card-${a.approval_id}`);
    expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent(heading);
    expect(within(card).getByText(fact)).toBeInTheDocument();
  });
});
