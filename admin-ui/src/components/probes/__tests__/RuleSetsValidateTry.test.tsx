/**
 * ENH-014 PW1 FR-15 and FR-16 (train PW1-S): rule-set Validate and "Try on text", through the REAL `services/api`
 * over a mocked `fetch` (method, path, body and count asserted).
 * - Validate posts the document AS PASTED to `POST /api/rule-sets/validate` once and shows what passed; a failing
 *   document shows the refusal import would give; Import stays available either way.
 * - Try on text posts `{text}` (and `response` when given) to `POST /api/rule-sets/{id}/evaluate` once and shows each
 *   expression's result; a code rule without the runner reads "pending".
 * Before PW1 `ruleSetsApi.validate` had no caller and the evaluate route had no UI.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

const { RuleSets } = await import('../RuleSets');

const SET = { id: 'rs_000000000001', name: 'pii-rules', version: 2, behaviour_key: 'pii', origin: 'authored',
  digest: 'a'.repeat(64), vector_status: 'passed', signals: 2, expressions: ['card'], imported_at: null,
  checked_at: null };
const DOC = '{"kind": "midataworks.rule-set/v1",  "behaviour_key": "pii"}';
type Sent = { method: string; url: string; body: string | undefined };
let sent: Sent[] = [];
let refuse = false;

function json(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

beforeEach(() => {
  sent = [];
  refuse = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    sent.push({ method, url, body: init?.body as string | undefined });
    const ok = (data: unknown) => json(200, { success: true, data, error: null });
    if (method === 'GET' && url.startsWith('/api/rule-sets')) {
      return json(200, { success: true, data: [SET], meta: { next: null, limit: 50 }, error: null });
    }
    if (method === 'POST' && url === '/api/rule-sets/validate') {
      if (refuse) {
        return json(422, { success: false, data: null,
          error: { code: 'RULE_SET_INVALID', message: 'case c1 disagrees: expected true, got false' } });
      }
      return ok({ valid: true, digest: 'b'.repeat(64), origin: 'authored', behaviour_key: 'pii', cases_passed: 3,
        cases_unverified: 1, pending_signals: ['luhn_code'], code_modules: ['cm_luhn'] });
    }
    if (method === 'POST' && url === `/api/rule-sets/${SET.id}/evaluate`) {
      return ok({ rule_set_id: SET.id, rule_set_digest: SET.digest, rule_set_version: 2, results: [
        { kind: 'rule', signal: 'card', form: 'regex', window: 'all', fires: true, count: 1, outcome: 'completed',
          reason: null, status: 'final' },
        { kind: 'rule', signal: 'luhn_code', form: 'code_rule', window: 'all', fires: null, count: 0,
          outcome: 'skipped', reason: 'rule_worker_unavailable', status: 'unavailable' },
      ] });
    }
    return ok(null);
  }));
});
afterEach(() => vi.unstubAllGlobals());

const posts = () => sent.filter((s) => s.method === 'POST');

describe('Rule sets: Validate and Try on text', () => {
  it('Validate posts the document as pasted, once, and Import stays available', async () => {
    const user = userEvent.setup();
    render(<RuleSets />);
    await user.click(screen.getByTestId('rule-set-document'));
    await user.paste(DOC);
    await user.click(screen.getByTestId('rule-set-validate'));
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual({ method: 'POST', url: '/api/rule-sets/validate', body: DOC });
    const shown = await screen.findByTestId('rule-set-validation');
    expect(shown).toHaveTextContent('3 cases passed, 1 unverified');
    expect(shown).toHaveTextContent('luhn_code');
    expect(screen.getByTestId('rule-set-import')).toBeEnabled();
  });

  it('a failing document shows the refusal import would give', async () => {
    refuse = true;
    const user = userEvent.setup();
    render(<RuleSets />);
    await user.click(screen.getByTestId('rule-set-document'));
    await user.paste(DOC);
    await user.click(screen.getByTestId('rule-set-validate'));
    expect(await screen.findByTestId('rule-set-problem')).toHaveTextContent('case c1 disagrees');
    expect(screen.queryByTestId('rule-set-validation')).toBeNull();
  });

  it('Try on text posts {text, response} once and shows each result, a code rule as pending', async () => {
    const user = userEvent.setup();
    render(<RuleSets />);
    await user.click(await screen.findByTestId(`rule-set-try-open-${SET.id}`));
    await user.type(screen.getByLabelText('Text to try pii-rules on'), 'card 4111');
    await user.type(screen.getByLabelText('Reply to try pii-rules on'), 'ok');
    await user.click(screen.getByRole('button', { name: 'Run' }));
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0].url).toBe(`/api/rule-sets/${SET.id}/evaluate`);
    expect(JSON.parse(posts()[0].body as string)).toEqual({ text: 'card 4111', response: 'ok' });
    const table = await screen.findByTestId(`rule-set-results-${SET.id}`);
    expect(table).toHaveTextContent('fires (1)');
    expect(table).toHaveTextContent('pending: the operator-code runner is not available');
  });
});
