/**
 * One J-Lens intervention profile in full (ENH-016 048, FR-048.23): the document's facts (primitive with its
 * formula, `clamp_basis` "authored value", positions, layers and whether the profile stated them, tokens and their
 * direction basis), the direction check, the lens's gate and any override in use, the budget and its
 * acknowledgement, the claims an active profile holds, the live counters, why an inactive profile stopped (stale
 * with its reason), and miWorkbench's experiment record, read-only under "From miWorkbench".
 *
 * A served profile is steering: the drawer reports what it changes and where, never why the model answers as it does.
 */

import { useState } from 'react';
import { Pencil, X } from 'lucide-react';

import { Badge } from '@components/common';
import { HelpLink } from '@/components/help';
import type { JLensProfileDetail, JLensProfileScope } from '@/types/jlens';
import { GateBadge } from './GateBadge';
import {
  budgetSentence,
  CLAMP_BASIS_LABEL,
  deactivatedExplanation,
  DIRECTION_CHECK_HELP,
  POSITIONS_HELP,
  primitiveLabel,
  PRIMITIVE_FORMULA,
  SCOPE_HELP,
  WRITE_SCOPE_PRIMITIVES,
} from './jlensText';

function text(value: unknown): string {
  if (value == null) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return JSON.stringify(value);
}

function Row({ label, help, testId, children }: { label: string; help?: string; testId?: string; children: React.ReactNode }) {
  return (
    <div className="contents">
      <dt className="text-slate-400" title={help}>{label}</dt>
      <dd data-testid={testId} className="text-slate-200 break-words">{children}</dd>
    </div>
  );
}

export interface ProfileDetailDrawerProps {
  profile: JLensProfileDetail;
  onClose: () => void;
  /** Set the scope; offered only while the profile is inactive. */
  onSetScope?: (scope: JLensProfileScope) => Promise<unknown>;
  /** Rename the profile (G1, 2026-12-19), active or not; the document and its state are unchanged. */
  onRename?: (name: string) => Promise<unknown>;
}

/** The longest profile name miServer accepts (`PATCH /api/jlens/profiles/{id}`). */
export const PROFILE_NAME_MAX = 128;

function RenameForm({ current, onRename, onDone }: {
  current: string; onRename: (name: string) => Promise<unknown>; onDone: () => void;
}) {
  const [value, setValue] = useState(current);
  const [busy, setBusy] = useState(false);
  const name = value.trim();
  const valid = name.length >= 1 && name.length <= PROFILE_NAME_MAX;
  return (
    <form
      data-testid="jlens-profile-rename-form"
      className="flex items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (!valid || busy) return;
        setBusy(true);
        onRename(name).then(onDone, () => undefined).finally(() => setBusy(false));
      }}
    >
      <input
        aria-label="Profile name"
        data-testid="jlens-profile-rename-input"
        className="rounded-control border border-slate-600 bg-slate-800 px-2 py-1 text-slate-100"
        value={value}
        maxLength={PROFILE_NAME_MAX + 32}
        onChange={(e) => setValue(e.target.value)}
        autoFocus
      />
      <button type="submit" disabled={!valid || busy} data-testid="jlens-profile-rename-save"
        className="rounded-control bg-sky-700 px-2 py-1 text-sm text-white disabled:opacity-50">Save</button>
      <button type="button" onClick={onDone} className="text-sm text-slate-400 hover:text-slate-200">Cancel</button>
      {!valid && <span className="text-xs text-amber-400">1 to {PROFILE_NAME_MAX} characters</span>}
    </form>
  );
}

export function ProfileDetailDrawer({ profile, onClose, onSetScope, onRename }: ProfileDetailDrawerProps) {
  const [renaming, setRenaming] = useState(false);
  const scope = profile.scope ?? 'block_output';
  const writeOpen = WRITE_SCOPE_PRIMITIVES.includes(profile.primitive);
  const why = profile.active ? null : deactivatedExplanation(profile.deactivated_reason);
  const stale = !!profile.deactivated_reason?.startsWith('stale:');
  const record = Object.entries(profile.evidence ?? {});

  return (
    <aside
      role="dialog"
      aria-label={`Profile ${profile.name}`}
      data-testid="jlens-profile-detail"
      className="fixed inset-y-0 right-0 z-40 w-full max-w-xl overflow-y-auto border-l border-slate-700 bg-slate-900 p-5 shadow-xl stack-y-4"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          {renaming && onRename ? (
            <RenameForm current={profile.name} onRename={onRename} onDone={() => setRenaming(false)} />
          ) : (
            <h3 className="flex items-center gap-2 text-lg font-semibold text-slate-100">
              {profile.name}
              {onRename && (
                <button type="button" aria-label="Rename profile" data-testid="jlens-profile-rename"
                  onClick={() => setRenaming(true)} className="text-slate-400 hover:text-slate-200">
                  <Pencil className="w-4 h-4" />
                </button>
              )}
            </h3>
          )}
          <p className="font-mono text-xs text-slate-400">{profile.id}</p>
        </div>
        <div className="flex items-center gap-3">
          <HelpLink topic="jlens-profiles" />
          <button type="button" onClick={onClose} aria-label="Close" className="text-slate-400 hover:text-slate-200">
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      <p data-testid="jlens-profile-state" data-active={profile.active ? 'true' : 'false'} data-stale={stale ? 'true' : 'false'}>
        <Badge size="sm" variant={profile.active ? 'success' : stale ? 'warning' : 'neutral'}>
          {profile.active ? 'active' : stale ? 'stale' : 'inactive'}
        </Badge>
        {why && <span data-testid="jlens-profile-why" className="ml-2 text-sm text-slate-300">{why}</span>}
      </p>

      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        <Row label="Primitive" testId="jlens-profile-primitive" help="What the write hook does to each selected position">
          {primitiveLabel(profile.primitive)}
          <span className="block font-mono text-xs text-slate-400">{PRIMITIVE_FORMULA[profile.primitive] ?? ''}</span>
        </Row>
        {profile.primitive === 'additive' && <Row label="Strength">{text(profile.strength)}</Row>}
        {profile.clamp_basis && (
          <Row label="Clamp basis" testId="jlens-profile-clamp-basis" help="The clamp sets each direction's coordinate to the value authored in miWorkbench">
            {profile.clamp_basis === 'authored_value' ? CLAMP_BASIS_LABEL : profile.clamp_basis}
          </Row>
        )}
        <Row label="Positions" help={POSITIONS_HELP[profile.positions]}>{profile.positions}</Row>
        <Row label="Scope" testId="jlens-profile-scope" help={SCOPE_HELP[scope]}>
          {onSetScope && !profile.active ? (
            <select
              aria-label="Scope"
              data-testid="jlens-profile-scope-select"
              className="rounded-control border border-slate-600 bg-slate-800 px-1 text-slate-100"
              value={scope}
              onChange={(e) => void onSetScope(e.target.value as JLensProfileScope).catch(() => undefined)}
            >
              <option value="block_output">block_output</option>
              <option value="write" disabled={!writeOpen}>write</option>
            </select>
          ) : (
            scope
          )}
          <span className="block text-xs text-slate-400">{SCOPE_HELP[scope]}</span>
        </Row>
        <Row label="Layers" testId="jlens-profile-layers" help="0-based block indices">
          {profile.layers.join(', ')}
          {!profile.layers_stated && <span className="text-slate-400"> (the swap default: the deepest quarter the lens fitted)</span>}
        </Row>
        <Row label="Budget" testId="jlens-profile-budget">
          {profile.budget ? budgetSentence(profile.budget.requested, profile.budget.budget, profile.budget.source) : '—'}
          {profile.budget_acknowledged && <span className="block text-amber-300">over budget, acknowledged at activation</span>}
        </Row>
        <Row label="Direction check" testId="jlens-profile-direction-check" help={DIRECTION_CHECK_HELP[profile.direction_check]}>
          {profile.direction_check}
          {profile.direction_checked_at ? ` (${profile.direction_checked_at})` : ''}
        </Row>
        <Row label="Lens">
          <span className="font-mono text-xs">{profile.lens_id}</span>
        </Row>
        <Row label="Gate">
          <GateBadge gate={profile.lens_gate ?? 'ungated'} />
          {profile.ungated_override && (
            <span data-testid="jlens-profile-override" className="block text-amber-300">
              runs under an intervene override{profile.override_approval_id ? ` (${profile.override_approval_id})` : ''}
            </span>
          )}
        </Row>
        {profile.identity_check && <Row label="Identity check">{profile.identity_check}</Row>}
        {profile.active && (
          <Row label="Claims" testId="jlens-profile-claims" help="Layers this profile holds; no other steering may use them while it is active">
            {profile.claims.length ? profile.claims.join(', ') : '—'}
          </Row>
        )}
        <Row label="Requests served" testId="jlens-profile-served">
          {profile.requests_served}
          {profile.last_served_at ? ` (last ${profile.last_served_at})` : ''}
        </Row>
        {profile.active && profile.counters && (
          <Row label="Since activation" testId="jlens-profile-counters"
            help="Counted in miServer's memory since this activation; a restart or a deactivation starts again">
            {profile.counters.requests_steered} requests steered, {profile.counters.positions_changed} positions changed
          </Row>
        )}
        {profile.activated_at && (
          <Row label="Activated">
            {profile.activated_at} by {profile.activated_by ?? '—'}
            {profile.approval_id ? ` (approval ${profile.approval_id})` : ''}
          </Row>
        )}
      </dl>

      <div>
        <h4 className="text-sm font-semibold text-slate-200">Tokens</h4>
        <ul className="mt-1 text-xs text-slate-300" data-testid="jlens-profile-tokens">
          {profile.tokens.map((t, n) => (
            <li key={`${t.text}-${n}`}>
              <span className="font-mono">{JSON.stringify(t.text)}</span> ({t.role}) ids {t.token_ids.join(', ')}
              {t.direction_basis ? `, basis ${t.direction_basis}` : ''}
            </li>
          ))}
        </ul>
      </div>

      <section data-testid="jlens-profile-evidence" className="rounded-control border border-slate-700 p-3">
        <h4 className="text-sm font-semibold text-slate-200">From miWorkbench</h4>
        <p className="mt-1 text-xs text-slate-400">
          miWorkbench&apos;s experiment record for these directions, shown as it was exported. miServer does not run or
          re-check this experiment; serving the profile is steering.
        </p>
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          {record.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-slate-400">{k}</dt>
              <dd className="font-mono text-slate-300 break-all">{text(v)}</dd>
            </div>
          ))}
        </dl>
        {profile.acknowledgement && (
          <p data-testid="jlens-profile-acknowledgement" className="mt-2 text-xs text-amber-300">
            Exported with an acknowledgement by {profile.acknowledgement.by} at {profile.acknowledgement.at}:{' '}
            {profile.acknowledgement.reason}
          </p>
        )}
      </section>
    </aside>
  );
}
