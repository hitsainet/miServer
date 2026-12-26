/**
 * ENH-016 048 FR-048.23 (task 6.6): the states the intervention-profile panel, drawer and dialog draw, rendered with
 * the (assumed, see `types/jlens.ts`) answer shapes: inactive, active, refused with the incumbent named, over budget,
 * stale with its reason, ungated with and without an override; `clamp_basis` read "authored value"; miWorkbench's
 * record read-only. The wiring (method, path, body, count) is asserted through the real page in
 * `pages/__tests__/JLensPage.test.tsx`.
 */
import { describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { ApiError } from '@/services/api';
import { profile } from '@/test/fixtures/jlens';
import type { JLensProfileDetail } from '@/types/jlens';
import { ActivateProfileDialog } from '../ActivateProfileDialog';
import { InterventionProfilesPanel } from '../InterventionProfilesPanel';
import { ProfileDetailDrawer } from '../ProfileDetailDrawer';
import { CLAMP_BASIS_LABEL, PRIMITIVE_FORMULA, SCOPE_HELP } from '../jlensText';

const noop = () => Promise.resolve();

function wrap(node: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

function panel(profiles: JLensProfileDetail[], over: Partial<React.ComponentProps<typeof InterventionProfilesPanel>> = {}) {
  return wrap(
    <InterventionProfilesPanel
      profiles={profiles}
      getProfile={async (id) => profiles.find((p) => p.id === id)!}
      onImport={noop}
      onActivate={noop}
      onDeactivate={noop}
      onDelete={noop}
      {...over}
    />,
  );
}

function contention() {
  return new ApiError('JLENS_LAYER_CONTENTION', 'Layers [24] are already held by circuit ...', {
    profile_id: 'jp_aaaaaaaaaaaa',
    contended_layers: [24],
    incumbent: { kind: 'circuit', id: 'c_7', name: 'refusal-circuit' },
    all_incumbents: [
      { kind: 'circuit', id: 'c_7', name: 'refusal-circuit', layers: [24] },
      { kind: 'jlens_profile', id: 'jp_bbbbbbbbbbbb', name: 'other-swap', layers: [25] },
    ],
    requested: { kind: 'jlens_profile', id: 'jp_aaaaaaaaaaaa', name: 'swap-paris-rome' },
    overridable: false,
  }, 409);
}

describe('the panel', () => {
  it('an inactive profile: Activate, no Deactivate, its counters and layers', () => {
    panel([profile()]);
    const row = screen.getByTestId('jlens-profile-row-jp_aaaaaaaaaaaa');
    expect(row).toHaveTextContent('swap-paris-rome');
    expect(row).toHaveTextContent('coordinate swap');
    expect(row).toHaveTextContent('24, 25, 26, 27, 28, 29, 30, 31');
    expect(screen.getByTestId('jlens-profile-state-jp_aaaaaaaaaaaa')).toHaveTextContent('inactive');
    expect(screen.getByTestId('jlens-profile-activate-jp_aaaaaaaaaaaa')).toBeEnabled();
    expect(screen.queryByTestId('jlens-profile-deactivate-jp_aaaaaaaaaaaa')).toBeNull();
  });

  it('an active profile: Deactivate, no Activate, requests served', () => {
    panel([profile({ active: true, requests_served: 17, claims: [24, 25] })]);
    expect(screen.getByTestId('jlens-profile-state-jp_aaaaaaaaaaaa')).toHaveTextContent('active');
    expect(screen.getByTestId('jlens-profile-served-jp_aaaaaaaaaaaa')).toHaveTextContent('17');
    expect(screen.getByTestId('jlens-profile-deactivate-jp_aaaaaaaaaaaa')).toBeEnabled();
    expect(screen.queryByTestId('jlens-profile-activate-jp_aaaaaaaaaaaa')).toBeNull();
  });

  it('stale: the state and the lens stale reason in words', () => {
    panel([profile({ deactivated_reason: 'stale:weights_committed' })]);
    const state = screen.getByTestId('jlens-profile-state-jp_aaaaaaaaaaaa');
    expect(state).toHaveTextContent('stale');
    expect(state).toHaveTextContent('a trainer committed new weights');
  });

  it('ungated without an override says it needs one; with a standing override it does not', () => {
    const p = profile({ lens_gate: 'ungated' });
    const { unmount } = panel([p]);
    expect(screen.getByTestId('jlens-profile-needs-override-jp_aaaaaaaaaaaa')).toHaveTextContent('intervene override');
    unmount();
    panel([p], { interveneOverride: { [p.lens_id]: true } });
    expect(screen.queryByTestId('jlens-profile-needs-override-jp_aaaaaaaaaaaa')).toBeNull();
  });

  it('a deactivate refusal stays with its code, details and next step', async () => {
    const onDeactivate = vi.fn().mockRejectedValue(
      new ApiError('JLENS_PROFILE_NOT_FOUND', 'No J-Lens intervention profile has this id.', { profile_id: 'jp_aaaaaaaaaaaa' }, 404));
    const user = userEvent.setup();
    panel([profile({ active: true })], { onDeactivate });
    await user.click(screen.getByTestId('jlens-profile-deactivate-jp_aaaaaaaaaaaa'));
    const notice = await screen.findByTestId('jlens-profile-refusal');
    expect(within(notice).getByTestId('jlens-profile-refusal-code')).toHaveTextContent('JLENS_PROFILE_NOT_FOUND');
    expect(within(notice).getByTestId('jlens-profile-refusal-details')).toHaveTextContent('jp_aaaaaaaaaaaa');
    expect(within(notice).getByTestId('jlens-profile-refusal-next')).toHaveTextContent('no longer exists');
    expect(onDeactivate).toHaveBeenCalledTimes(1);
  });

  it('invalid JSON in the import box is caught before anything is sent', async () => {
    const onImport = vi.fn();
    const user = userEvent.setup();
    panel([], { onImport });
    expect(screen.getByTestId('jlens-profiles-empty')).toBeInTheDocument();
    await user.click(screen.getByTestId('jlens-profile-import-open'));
    await user.type(screen.getByTestId('jlens-profile-import-text'), 'not json');
    await user.click(screen.getByTestId('jlens-profile-import-submit'));
    expect(await screen.findByRole('alert')).toHaveTextContent('not valid JSON');
    expect(onImport).not.toHaveBeenCalled();
  });
});

describe('the drawer', () => {
  it('shows the formula, the direction check, the swap default and the record under "From miWorkbench"', () => {
    wrap(<ProfileDetailDrawer profile={profile()} onClose={() => {}} />);
    expect(screen.getByTestId('jlens-profile-primitive')).toHaveTextContent(PRIMITIVE_FORMULA.coordinate_swap);
    expect(screen.getByTestId('jlens-profile-direction-check')).toHaveTextContent('pass');
    expect(screen.getByTestId('jlens-profile-layers')).toHaveTextContent('the swap default');
    const ev = screen.getByTestId('jlens-profile-evidence');
    expect(ev).toHaveTextContent('From miWorkbench');
    expect(ev).toHaveTextContent('jir_0001');
    expect(within(ev).queryByRole('button')).toBeNull();
    expect(within(ev).queryByRole('textbox')).toBeNull();
  });

  it('a clamp reads its basis as "authored value"', () => {
    wrap(<ProfileDetailDrawer profile={profile({ primitive: 'clamp', clamp_basis: 'authored_value' })} onClose={() => {}} />);
    expect(screen.getByTestId('jlens-profile-clamp-basis')).toHaveTextContent(CLAMP_BASIS_LABEL);
    expect(CLAMP_BASIS_LABEL).toBe('authored value');
  });

  it('an active profile under an override shows the override, its approval and the claims', () => {
    wrap(
      <ProfileDetailDrawer
        profile={profile({ active: true, lens_gate: 'ungated', ungated_override: true, override_approval_id: 'apr_x', claims: [24, 25] })}
        onClose={() => {}}
      />,
    );
    expect(screen.getByTestId('jlens-profile-override')).toHaveTextContent('apr_x');
    expect(screen.getByTestId('jlens-profile-claims')).toHaveTextContent('24, 25');
  });

  it('an active profile shows its counters since activation; an inactive one does not (G-G)', () => {
    const { unmount } = wrap(
      <ProfileDetailDrawer
        profile={profile({ active: true, counters: { requests_steered: 3, positions_changed: 41 } })}
        onClose={() => {}}
      />,
    );
    expect(screen.getByTestId('jlens-profile-counters')).toHaveTextContent('3 requests steered, 41 positions changed');
    unmount();
    wrap(<ProfileDetailDrawer profile={profile({ active: false, counters: null })} onClose={() => {}} />);
    expect(screen.queryByTestId('jlens-profile-counters')).toBeNull();
  });

  it('stale: the state badge and the reason', () => {
    wrap(<ProfileDetailDrawer profile={profile({ deactivated_reason: 'stale:adapter_applied' })} onClose={() => {}} />);
    expect(screen.getByTestId('jlens-profile-state')).toHaveAttribute('data-stale', 'true');
    expect(screen.getByTestId('jlens-profile-why')).toHaveTextContent('an adapter was applied');
  });
});

describe('the scope (2026-12-19)', () => {
  it('an inactive profile offers the scope; choosing write sends it once', async () => {
    const onSetScope = vi.fn().mockResolvedValue(undefined);
    wrap(<ProfileDetailDrawer profile={profile()} onClose={() => {}} onSetScope={onSetScope} />);
    expect(screen.getByTestId('jlens-profile-scope')).toHaveTextContent(SCOPE_HELP.block_output);
    await userEvent.selectOptions(screen.getByTestId('jlens-profile-scope-select'), 'write');
    expect(onSetScope).toHaveBeenCalledTimes(1);
    expect(onSetScope).toHaveBeenCalledWith('write');
  });

  it('an active profile shows its scope and offers no change', () => {
    wrap(<ProfileDetailDrawer profile={profile({ active: true, scope: 'write' })} onClose={() => {}} onSetScope={vi.fn()} />);
    expect(screen.getByTestId('jlens-profile-scope')).toHaveTextContent('write');
    expect(screen.queryByTestId('jlens-profile-scope-select')).toBeNull();
  });

  it('write is closed to a primitive that is not linear', () => {
    wrap(<ProfileDetailDrawer profile={profile({ primitive: 'additive' })} onClose={() => {}} onSetScope={vi.fn()} />);
    const write = within(screen.getByTestId('jlens-profile-scope-select')).getByRole('option', { name: 'write' });
    expect(write).toBeDisabled();
  });

  it('the panel passes the profile id and the scope to onSetScope', async () => {
    const p = profile();
    const onSetScope = vi.fn().mockResolvedValue(undefined);
    panel([p], { onSetScope });
    await userEvent.click(screen.getByTitle("The document's facts, the checks and miWorkbench's record"));
    await userEvent.selectOptions(await screen.findByTestId('jlens-profile-scope-select'), 'write');
    expect(onSetScope).toHaveBeenCalledTimes(1);
    expect(onSetScope).toHaveBeenCalledWith({ profileId: p.id, scope: 'write' });
  });
});

describe('rename (G1, 2026-12-19)', () => {
  it('the drawer renames once with the trimmed name, active or not', async () => {
    const onRename = vi.fn().mockResolvedValue(undefined);
    wrap(<ProfileDetailDrawer profile={profile({ active: true })} onClose={() => {}} onRename={onRename} />);
    await userEvent.click(screen.getByTestId('jlens-profile-rename'));
    const input = screen.getByTestId('jlens-profile-rename-input');
    await userEvent.clear(input);
    await userEvent.type(input, '  Cisco to Juniper  ');
    await userEvent.click(screen.getByTestId('jlens-profile-rename-save'));
    expect(onRename).toHaveBeenCalledTimes(1);
    expect(onRename).toHaveBeenCalledWith('Cisco to Juniper');
  });

  it('a blank or over-long name cannot be saved', async () => {
    const onRename = vi.fn();
    wrap(<ProfileDetailDrawer profile={profile()} onClose={() => {}} onRename={onRename} />);
    await userEvent.click(screen.getByTestId('jlens-profile-rename'));
    const input = screen.getByTestId('jlens-profile-rename-input');
    await userEvent.clear(input);
    await userEvent.type(input, '   ');
    expect(screen.getByTestId('jlens-profile-rename-save')).toBeDisabled();
    await userEvent.clear(input);
    await userEvent.type(input, 'x'.repeat(129));
    expect(screen.getByTestId('jlens-profile-rename-save')).toBeDisabled();
    expect(onRename).not.toHaveBeenCalled();
  });

  it('no rename control without a handler', () => {
    wrap(<ProfileDetailDrawer profile={profile()} onClose={() => {}} />);
    expect(screen.queryByTestId('jlens-profile-rename')).toBeNull();
  });

  it('the panel passes the profile id and the name to onRename', async () => {
    const p = profile();
    const onRename = vi.fn().mockResolvedValue(undefined);
    panel([p], { onRename });
    await userEvent.click(screen.getByTitle("The document's facts, the checks and miWorkbench's record"));
    await userEvent.click(await screen.findByTestId('jlens-profile-rename'));
    const input = screen.getByTestId('jlens-profile-rename-input');
    await userEvent.clear(input);
    await userEvent.type(input, 'renamed');
    await userEvent.click(screen.getByTestId('jlens-profile-rename-save'));
    expect(onRename).toHaveBeenCalledTimes(1);
    expect(onRename).toHaveBeenCalledWith({ profileId: p.id, name: 'renamed' });
  });
});

describe('the activate dialog', () => {
  it('a band-derived budget names the workspace band, not a quarter (ENH-016 B2)', () => {
    const p = profile();
    wrap(<ActivateProfileDialog open profile={{ ...p, budget: { requested: 2, budget: 5, acknowledged: false, source: 'workspace_band' } } as typeof p}
      onClose={() => {}} onActivate={vi.fn()} />);
    expect(screen.getByTestId('jlens-activate-budget')).toHaveTextContent("the budget for this model is 5 (the fitted layers in the lens's workspace band)");
  });

  it('within budget: no acknowledgement; sends {acknowledge_layer_budget:false, reason} once', async () => {
    const onActivate = vi.fn().mockResolvedValue({});
    const onClose = vi.fn();
    const user = userEvent.setup();
    wrap(<ActivateProfileDialog open profile={profile()} onClose={onClose} onActivate={onActivate} />);
    expect(screen.getByTestId('jlens-activate-budget')).toHaveAttribute('data-over', 'false');
    expect(screen.getByTestId('jlens-activate-budget')).toHaveTextContent('the budget for this model is 8 (a quarter of its layers)');
    expect(screen.queryByTestId('jlens-activate-ack')).toBeNull();
    await user.type(screen.getByTestId('jlens-activate-reason'), 'demo');
    await user.click(screen.getByTestId('jlens-activate-submit'));
    expect(onActivate).toHaveBeenCalledTimes(1);
    expect(onActivate).toHaveBeenCalledWith({ profileId: 'jp_aaaaaaaaaaaa', body: { acknowledge_layer_budget: false, reason: 'demo' } });
    await waitFor(() => expect(onClose).toHaveBeenCalled());
  });

  it('over budget: the sentence and the acknowledgement, which travels in the body', async () => {
    const onActivate = vi.fn().mockResolvedValue({});
    const user = userEvent.setup();
    wrap(
      <ActivateProfileDialog
        open
        profile={profile({ layers: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19], budget: { requested: 10, budget: 6, acknowledged: false } })}
        onClose={() => {}}
        onActivate={onActivate}
      />,
    );
    expect(screen.getByTestId('jlens-activate-budget')).toHaveTextContent('intervenes on 10 layers; the budget for this model is 6');
    await user.click(screen.getByTestId('jlens-activate-ack'));
    await user.click(screen.getByTestId('jlens-activate-submit'));
    expect(onActivate).toHaveBeenCalledWith({ profileId: 'jp_aaaaaaaaaaaa', body: { acknowledge_layer_budget: true } });
  });

  it('a budget refusal brings the acknowledgement up and blocks Activate until it is ticked', async () => {
    const onActivate = vi.fn().mockRejectedValueOnce(
      new ApiError('JLENS_LAYER_BUDGET', 'over budget', { profile_id: 'jp_aaaaaaaaaaaa', requested: 8, budget: 6 }, 422));
    const user = userEvent.setup();
    wrap(<ActivateProfileDialog open profile={profile({ budget: null })} onClose={() => {}} onActivate={onActivate} />);
    await user.click(screen.getByTestId('jlens-activate-submit'));
    expect(await screen.findByTestId('jlens-activate-refusal-code')).toHaveTextContent('JLENS_LAYER_BUDGET');
    expect(screen.getByTestId('jlens-activate-budget')).toHaveTextContent('intervenes on 8 layers; the budget for this model is 6');
    expect(screen.getByTestId('jlens-activate-submit')).toBeDisabled();
    await user.click(screen.getByTestId('jlens-activate-ack'));
    expect(screen.getByTestId('jlens-activate-submit')).toBeEnabled();
  });

  it('a contention refusal names every incumbent, kind, name, id and layers, and is not overridable', async () => {
    const onActivate = vi.fn().mockRejectedValue(contention());
    const user = userEvent.setup();
    wrap(<ActivateProfileDialog open profile={profile()} onClose={() => {}} onActivate={onActivate} />);
    await user.click(screen.getByTestId('jlens-activate-submit'));
    const held = await screen.findByTestId('jlens-activate-incumbents');
    expect(within(held).getByTestId('jlens-incumbent-c_7')).toHaveTextContent('circuit refusal-circuit (c_7) on layers 24');
    expect(within(held).getByTestId('jlens-incumbent-jp_bbbbbbbbbbbb')).toHaveTextContent('J-Lens profile other-swap');
    expect(screen.getByTestId('jlens-activate-refusal-code')).toHaveTextContent('JLENS_LAYER_CONTENTION');
    expect(screen.getByTestId('jlens-activate-refusal-details')).toHaveTextContent('overridable');
    expect(screen.getByTestId('jlens-activate-refusal-next')).toHaveTextContent('Deactivate the holder');
  });
});
