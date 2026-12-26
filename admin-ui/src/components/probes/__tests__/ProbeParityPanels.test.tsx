/**
 * ENH-014 PW1 FR-11, FR-12 and FR-13 (train PW1-S), each panel through the REAL `services/api` over a mocked `fetch`
 * (method, path, body and count asserted; nothing sent on a cancel or an invalid document).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { BehaviourVerdictPanel } from '../BehaviourVerdictPanel';
import { ScoreTextBox } from '../ScoreTextBox';
import { RecalibrateProbe } from '../RecalibrateProbe';

type Sent = { method: string; url: string; body: unknown };
let sent: Sent[] = [];
let refuse: string | null = null;
const VIEW = { behaviour: 'pii', attached: true, definition_sha256: 'c'.repeat(64), serving: true, attach_report: null,
  attached_at: 't', attached_by: 'operator', history: [] };

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refuse = null;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body ? JSON.parse(init.body as string) : undefined });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (refuse && method !== 'GET') {
      return json(422, { success: false, data: null, error: { code: refuse, message: `refused: ${refuse}` } });
    }
    if (url.startsWith('/api/probes/behaviours/pii/verdict')) {
      return ok(method === 'DELETE' ? { ...VIEW, attached: false, serving: false } : VIEW);
    }
    if (url === '/api/probes/score') {
      return ok({ model: {}, probes: [], skipped: [{ probe_id: 'p2', code: 'PROBE_MODEL_MISMATCH', reason: 'other model' }],
        results: [{ index: 0, n_tokens: 4, error: null, verdicts: [{ probe_id: 'p1', probe_name: 'pii-1', window: 'all',
          score: 1.25, fired: true, outcome: 'completed', reason: null }] }] });
    }
    if (url === '/api/probes/p1/recalibrate') return ok({ threshold: 0.75 });
    return ok(null);
  }));
});
afterEach(() => vi.unstubAllGlobals());

const writes = () => sent.filter((s) => s.method !== 'GET');

describe('FR-11: the behaviour verdict panel', () => {
  it('Attach sends ONE PUT with the pasted definition and the reason', async () => {
    const user = userEvent.setup();
    render(<BehaviourVerdictPanel behaviourKey="pii" />);
    await screen.findByText(/attached, serving/);
    await user.click(screen.getByLabelText('Verdict definition for pii'));
    await user.paste('{"kind":"mistudio.behaviour-verdict/v1"}');
    await user.type(screen.getByLabelText('Reason for pii'), 'pilot');
    await user.click(screen.getByRole('button', { name: 'Attach verdict' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'PUT', url: '/api/probes/behaviours/pii/verdict',
      body: { definition: { kind: 'mistudio.behaviour-verdict/v1' }, reason: 'pilot' } });
  });

  it('Detach sends ONE DELETE with the reason', async () => {
    const user = userEvent.setup();
    render(<BehaviourVerdictPanel behaviourKey="pii" />);
    await screen.findByText(/attached, serving/);
    await user.type(screen.getByLabelText('Reason for pii'), 'done');
    await user.click(screen.getByRole('button', { name: 'Detach verdict' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toMatchObject({ method: 'DELETE', url: '/api/probes/behaviours/pii/verdict?reason=done' });
  });

  it("shows miServer's refusal with its code, and invalid JSON sends nothing", async () => {
    const user = userEvent.setup();
    render(<BehaviourVerdictPanel behaviourKey="pii" />);
    await screen.findByText(/attached, serving/);
    await user.click(screen.getByLabelText('Verdict definition for pii'));
    await user.paste('{not json');
    await user.click(screen.getByRole('button', { name: 'Attach verdict' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('not valid JSON');
    expect(writes()).toHaveLength(0);
    refuse = 'VERDICT_MEMBERS_MISMATCH';
    await user.clear(screen.getByLabelText('Verdict definition for pii'));
    await user.click(screen.getByLabelText('Verdict definition for pii'));
    await user.paste('{"kind":"x"}');
    await user.click(screen.getByRole('button', { name: 'Attach verdict' }));
    expect(await screen.findByText(/VERDICT_MEMBERS_MISMATCH: refused/)).toBeInTheDocument();
  });
});

describe('FR-12: Score text', () => {
  it('sends ONE score with the text and the behaviours, and shows results and skipped probes', async () => {
    const user = userEvent.setup();
    render(<ScoreTextBox />);
    await user.type(screen.getByLabelText('Text to score'), 'my card 4111');
    await user.type(screen.getByLabelText('Behaviour keys'), 'pii');
    await user.click(screen.getByRole('button', { name: 'Score' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/probes/score',
      body: { inputs: [{ text: 'my card 4111' }], behaviours: ['pii'] } });
    const results = await screen.findByTestId('score-results');
    expect(results).toHaveTextContent('pii-1 (all): 1.250, fires');
    expect(results).toHaveTextContent('Skipped p2: PROBE_MODEL_MISMATCH');
  });

  it('by probe ids sends probe_ids, never both; a refusal (no model) is shown', async () => {
    refuse = 'PROBE_NO_MODEL_LOADED';
    const user = userEvent.setup();
    render(<ScoreTextBox />);
    await user.type(screen.getByLabelText('Text to score'), 'x');
    await user.selectOptions(screen.getByLabelText('Score by'), 'probes');
    await user.type(screen.getByLabelText('Probe ids'), 'p1 p3');
    await user.click(screen.getByRole('button', { name: 'Score' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({ inputs: [{ text: 'x' }], probe_ids: ['p1', 'p3'] });
    expect(await screen.findByRole('alert')).toHaveTextContent('PROBE_NO_MODEL_LOADED');
  });
});

describe('FR-13: Recalibrate', () => {
  it('sends the document AS GIVEN in ONE POST and shows the moved bar', async () => {
    const user = userEvent.setup();
    const doc = { decision: { threshold: 0.75 }, mistudio_probe_id: 'mp1', reason: 'drift' };
    render(<RecalibrateProbe probeId="p1" probeName="pii-1" />);
    await user.click(screen.getByRole('button', { name: 'Recalibrate pii-1' }));
    await user.click(screen.getByLabelText('Recalibration document for pii-1'));
    await user.paste(JSON.stringify(doc));
    await user.click(screen.getByRole('button', { name: 'Move the bar' }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({ method: 'POST', url: '/api/probes/p1/recalibrate', body: doc });
    expect(await screen.findByRole('status')).toHaveTextContent('The bar moved to 0.75');
  });

  it("a document with an unknown key shows miServer's refusal", async () => {
    refuse = 'VALIDATION_ERROR';
    const user = userEvent.setup();
    render(<RecalibrateProbe probeId="p1" probeName="pii-1" />);
    await user.click(screen.getByRole('button', { name: 'Recalibrate pii-1' }));
    await user.click(screen.getByLabelText('Recalibration document for pii-1'));
    await user.paste('{"decision": {}, "mistudio_probe_id": "m", "extra": 1}');
    await user.click(screen.getByRole('button', { name: 'Move the bar' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('VALIDATION_ERROR');
  });
});
