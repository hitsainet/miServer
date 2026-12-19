/**
 * ENH-016 046 FR-046.28 (P8, 8.5): the states each J-Lens panel draws, rendered directly with the server's answer
 * shapes: the gate (go, go at larger scale with its note, no go, ungated), the override banner (open, standing,
 * blocked), validation per class, placement per card UUID, the identity check, stale with its reason, a changed
 * file, an importing or failed lens, a refusal (code, details, next step) and the readout grid with a stale answer.
 * The wiring (method, path, body, count) is asserted through the real page in `pages/__tests__/JLensPage.test.tsx`.
 */
import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';

import { ApiError } from '@/services/api';
import { CARD_UUID, OVERRIDE, lens, readoutAnswer, statusLens } from '@/test/fixtures/jlens';
import { LensDetailDrawer } from '../LensDetailDrawer';
import { LensesPanel } from '../LensesPanel';
import { OverrideBanner } from '../OverrideBanner';
import { ReadoutGrid } from '../ReadoutPanel';
import { RefusalNotice } from '../RefusalNotice';
import { DEFAULT_NEXT_ACTION, LARGER_SCALE_NOTE, nextActionFor, parseIntList } from '../jlensText';

const noop = () => Promise.resolve();

function drawer(l = lens(), status = statusLens(l)) {
  return render(
    <MemoryRouter>
      <LensDetailDrawer lens={l} status={status} onClose={() => {}} onGrant={noop} onRevoke={noop} />
    </MemoryRouter>,
  );
}

describe('the gate and the override banner', () => {
  it.each([
    ['go', 'open', 'opens this use'],
    ['go_at_larger_scale', 'open', 'opens this use'],
    ['no_go', 'blocked', 'Grant override'],
    ['ungated', 'blocked', 'Grant override'],
  ])('gate %s reads %s for each use class', (gate, state, text) => {
    drawer(lens({ lens_gate: gate }));
    for (const use of ['watch', 'intervene']) {
      const banner = screen.getByTestId(`jlens-override-${use}`);
      expect(banner).toHaveAttribute('data-state', state);
      expect(banner).toHaveTextContent(text);
    }
    expect(screen.getByTestId('jlens-gate')).toHaveAttribute('data-gate', gate);
  });

  it('go at larger scale carries the note, verbatim', () => {
    drawer(lens({ lens_gate: 'go_at_larger_scale' }));
    expect(screen.getByTestId('jlens-detail-gate-text')).toHaveTextContent(LARGER_SCALE_NOTE);
    expect(LARGER_SCALE_NOTE).toBe('the claim set did not replicate at this scale');
  });

  it('a standing override shows who, when, the approval, the reason and Revoke; no grant form', () => {
    render(<OverrideBanner lensId="jl_a" useClass="watch" gate="ungated" override={OVERRIDE} onGrant={noop} onRevoke={noop} />);
    const banner = screen.getByTestId('jlens-override-watch');
    expect(banner).toHaveAttribute('data-state', 'override');
    expect(banner).toHaveTextContent('operator');
    expect(screen.getByTestId('jlens-override-watch-approval')).toHaveTextContent('apr_cccccccccccc');
    expect(screen.getByTestId('jlens-override-watch-reason')).toHaveTextContent('acceptance window');
    expect(screen.getByTestId('jlens-override-watch-revoke')).toBeEnabled();
    expect(screen.queryByTestId('jlens-override-watch-grant')).toBeNull();
  });

  it('Grant needs a reason', () => {
    render(<OverrideBanner lensId="jl_a" useClass="intervene" gate="no_go" override={null} onGrant={noop} onRevoke={noop} />);
    expect(screen.getByTestId('jlens-override-intervene-grant')).toBeDisabled();
  });

  it("miWorkbench's own override is shown and said not to count", () => {
    drawer(lens({ workbench_override: { reason: 'theirs' } }));
    expect(screen.getByTestId('jlens-detail-workbench-override')).toHaveTextContent('never taken as approval');
  });
});

describe('the lens details', () => {
  it('validation per class, in order, with the status of each', () => {
    drawer();
    const rows = within(screen.getByTestId('jlens-detail-validation')).getAllByRole('row');
    expect(rows.map((r) => r.textContent?.split(/pass|not_run/)[0])).toEqual(['STRUCTURAL', 'NAMING', 'ENVELOPE', 'ACCEPTANCE', 'SEMANTIC', 'ROUND_TRIP']);
    expect(screen.getByTestId('jlens-validation-SEMANTIC')).toHaveTextContent('not_run');
    expect(screen.getByTestId('jlens-validation-SEMANTIC')).toHaveTextContent('no_semantic_case');
  });

  it('a mounted lens: the identity check and the layers and memory per card UUID', () => {
    const l = lens({ mounted: true, placed: { [CARD_UUID]: { layers: [26, 27], mb: 64 }, cpu: { layers: [28], mb: 32 } } });
    drawer(l, statusLens(l, { identity_check: 'match', uses: ['watch:wl_1'] }));
    expect(screen.getByTestId('jlens-detail-identity')).toHaveTextContent('Identity check: match');
    const placed = screen.getByTestId('jlens-detail-placed');
    expect(placed).toHaveTextContent(CARD_UUID);
    expect(placed).toHaveTextContent('26, 27');
    expect(placed).toHaveTextContent('64.0 MiB');
    expect(screen.getByTestId('jlens-detail-uses')).toHaveTextContent('watch:wl_1');
  });

  it('stale with its reason, read from the status (the rule read now)', () => {
    const l = lens({ mounted: true });
    drawer(l, statusLens(l, { stale: true, stale_reason: 'adapter_applied' }));
    expect(screen.getByTestId('jlens-detail-stale')).toHaveTextContent('an adapter was applied');
  });

  it('a changed file says the lens was unmounted and what to do', () => {
    drawer(lens({ file_changed: true }));
    expect(screen.getByTestId('jlens-detail-file-changed')).toHaveTextContent('import it again');
  });
});

describe('the lens list', () => {
  function panel(lenses = [lens()], status = {}) {
    return render(
      <LensesPanel lenses={lenses} status={status} isLoading={false} onImport={() => {}} onDetails={() => {}}
        onMount={noop} onUnmount={noop} onDelete={noop} />,
    );
  }

  it('stale, file changed, importing and failed are each shown; Mount is off until the lens can mount', () => {
    const stale = lens({ id: 'jl_s', mounted: true, stale: true, stale_reason: 'weights_committed' });
    const changed = lens({ id: 'jl_c', file_changed: true });
    const importing = lens({ id: 'jl_i', import_status: 'importing', slug: null });
    const failed = lens({ id: 'jl_f', import_status: 'failed' });
    panel([stale, changed, importing, failed]);
    expect(screen.getByTestId('jlens-stale-jl_s')).toHaveTextContent('weights_committed');
    expect(screen.getByTestId('jlens-file-changed-jl_c')).toBeInTheDocument();
    expect(screen.getByTestId('jlens-mount-jl_c')).toBeDisabled();
    expect(screen.getByTestId('jlens-import-status-jl_i')).toHaveTextContent('importing');
    expect(screen.getByTestId('jlens-mount-jl_i')).toBeDisabled();
    expect(screen.getByTestId('jlens-import-status-jl_f')).toHaveTextContent('failed');
  });

  it('the status overrides the row for stale (the rule read now)', () => {
    const l = lens({ id: 'jl_s', mounted: true, stale: false });
    panel([l], { jl_s: statusLens(l, { stale: true, stale_reason: 'base_replaced' }) });
    expect(screen.getByTestId('jlens-stale-jl_s')).toHaveTextContent('base_replaced');
  });

  it('no lenses: an empty state that says what to do', () => {
    panel([]);
    expect(screen.getByText('No lenses imported')).toBeInTheDocument();
  });
});

describe('a refusal', () => {
  it('shows the code, every detail and the next step for the code', () => {
    render(<RefusalNotice error={new ApiError('MODEL_NOT_RESIDENT', "The lens's model is not the resident model; load it first.",
      { lens_model: 'meta-llama/Llama-3.1-8B-Instruct', resident: null }, 409)} />);
    expect(screen.getByTestId('jlens-refusal-code')).toHaveTextContent('MODEL_NOT_RESIDENT');
    expect(screen.getByTestId('jlens-refusal-details')).toHaveTextContent('meta-llama/Llama-3.1-8B-Instruct');
    expect(screen.getByTestId('jlens-refusal-next')).toHaveTextContent('Models page');
  });

  it('an unknown code still gives a next step', () => {
    render(<RefusalNotice error={new ApiError('SOMETHING_NEW', 'no')} />);
    expect(screen.getByTestId('jlens-refusal-next')).toHaveTextContent(DEFAULT_NEXT_ACTION);
  });
});

describe('the readout grid', () => {
  it('one grid per type, positions by layers, the top token per cell and the top-n with probabilities on hover', () => {
    render(<ReadoutGrid answer={readoutAnswer()} />);
    const grid = screen.getByTestId('jlens-grid-jacobian');
    expect(within(grid).getAllByRole('columnheader').map((h) => h.textContent)).toEqual(['Position', 'L26', 'L27']);
    expect(within(grid).getAllByRole('rowheader')).toHaveLength(2);
    expect(screen.getByTestId('jlens-cell-jacobian-0-27')).toHaveTextContent('"In"');
    expect(screen.getByTestId('jlens-cell-jacobian-0-27')).toHaveAttribute('title', '"In" 0.400\n"The" 0.300');
    expect(screen.getByTestId('jlens-grid-logit')).toBeInTheDocument();
    expect(screen.queryByTestId('jlens-readout-stale')).toBeNull();
  });

  it('a stale readout says so, with the reason; go at larger scale carries its note', () => {
    render(<ReadoutGrid answer={readoutAnswer({ stale: true, stale_reason: 'checkpoint_loaded', lens_gate: 'go_at_larger_scale' })} />);
    expect(screen.getByTestId('jlens-readout-stale')).toHaveTextContent('a saved checkpoint');
    expect(screen.getByTestId('jlens-readout-gate-note')).toHaveTextContent(LARGER_SCALE_NOTE);
  });

  it('parses layers and token ids, refusing anything but whole numbers', () => {
    expect(parseIntList('1, 2 3')).toEqual([1, 2, 3]);
    expect(parseIntList('1, -2')).toBeNull();
    expect(parseIntList('1.5')).toBeNull();
  });
});



describe('ENH-018 049 refusal next steps', () => {
  it('JLENS_RECIPE_UNSUPPORTED has its own next step, not the default', () => {
    const text = nextActionFor('JLENS_RECIPE_UNSUPPORTED');
    expect(text).not.toBe(DEFAULT_NEXT_ACTION);
    expect(text).toMatch(/aggregation/);
  });
});
