/**
 * ENH-016 048 FR-048.6 (task 6.5): an AI agent's activation of a J-Lens intervention profile waits as
 * `jlens_intervention_activate`. Its card names the lens, its gate, the override (if any), the primitive, the
 * layers, the budget and its acknowledgement, the incumbents checked and where the evidence comes from, as the
 * server's describer (`approval_facts.jlens_intervention_activate`) wrote them. The summary keys below are ASSUMED
 * (the describer is the lead builder's); the card renders whatever keys the describer sends, so only the text matters.
 */
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';

import { approval } from '@/test/approvalsFake';

import { ApprovalCard } from '../ApprovalCard';
import { approveLabel } from '../approvalWords';

const activation = approval({
  action: 'jlens_intervention_activate',
  action_label: 'Activate a J-Lens intervention profile in miServer',
  requested_by: 'agent:planner',
  summary: {
    Profile: 'swap-paris-rome (jp_aaaaaaaaaaaa)',
    Lens: 'llama-mounted (jl_mmmmmmmmmmmm), gate ungated',
    Override: 'intervene override apr_cccccccccccc',
    Primitive: 'coordinate_swap',
    Layers: '24, 25, 26, 27, 28, 29, 30, 31 (8)',
    Budget: '8 of 8; acknowledgement not needed',
    'Incumbents checked': 'none on these layers',
    Evidence: "miWorkbench's experiment jir_0001 (read-only)",
  },
  payload: { profile_id: 'jp_aaaaaaaaaaaa', body: { acknowledge_layer_budget: false, reason: 'swap demo' } },
});

describe('a jlens_intervention_activate card', () => {
  it("shows the action, every fact the describer sent, the agent's body and Approve", () => {
    render(<MemoryRouter><ApprovalCard approval={activation} /></MemoryRouter>);
    const card = screen.getByTestId(`approval-card-${activation.approval_id}`);
    expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent('Activate a J-Lens intervention profile in miServer');
    for (const [k, v] of Object.entries(activation.summary as Record<string, string>)) {
      expect(within(card).getByText(k)).toBeInTheDocument();
      expect(within(card).getByText(v)).toBeInTheDocument();
    }
    expect(within(card).getByText('{"acknowledge_layer_budget":false,"reason":"swap demo"}')).toBeInTheDocument();
    expect(within(card).getByRole('button', { name: approveLabel(activation.action_label) })).toHaveTextContent(
      'Approve activate a J-Lens intervention profile');
  });
});
