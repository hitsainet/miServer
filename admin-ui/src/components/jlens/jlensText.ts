/**
 * Words the J-Lens panels share (ENH-016 046, FR-046.11, FR-046.23, FR-046.28): a plain module, so each component
 * file exports only components (React Fast Refresh).
 *
 * The note a go-at-larger-scale gate carries is FR-046.11's wording, verbatim. A readout is a read of what the model
 * is poised to say at a layer, never an account of why it says it; the copy here keeps to that.
 */

import type { JLensDetail, JLensStatusLens, JLensUseClass } from '@/types/jlens';
import { JLENS_OPEN_GATES } from '@/types/jlens';

export const LARGER_SCALE_NOTE = 'the claim set did not replicate at this scale';

const GATE_LABEL: Record<string, string> = {
  go: 'go',
  go_at_larger_scale: 'go at larger scale',
  no_go: 'no go',
  ungated: 'ungated',
};

export function gateLabel(gate: string): string {
  return GATE_LABEL[gate] ?? gate;
}

export function gateExplanation(gate: string): string {
  switch (gate) {
    case 'go':
      return "miWorkbench's gate opens this lens's use.";
    case 'go_at_larger_scale':
      return `miWorkbench's gate opens this lens's use, with a note: ${LARGER_SCALE_NOTE}.`;
    case 'no_go':
      return 'miWorkbench decided against using this lens. Watching and intervening need an override.';
    case 'ungated':
      return 'No miWorkbench gate is bound to these bytes. Watching and intervening need an override; mounting and reading do not.';
    default:
      return `The gate reads ${gate}.`;
  }
}

const STALE_REASON: Record<string, string> = {
  base_replaced: 'the base weights were replaced (a model load, or weights loaded in place)',
  checkpoint_loaded: 'a saved checkpoint now identifies the served weights',
  adapter_applied: 'an adapter was applied to the served weights',
  weights_committed: 'a trainer committed new weights',
};

export function staleExplanation(reason: string | null | undefined): string {
  if (!reason) return 'the served weights changed after the mount';
  return STALE_REASON[reason] ?? reason;
}

/** What to do next, per refusal code, in the operator's terms (the MCP answer names a tool instead). */
export const NEXT_ACTION: Record<string, string> = {
  JLENS_UNGATED:
    "miWorkbench's gate does not open this lens. Grant an override for one use class in the lens's details, with a reason, or wait for the gate.",
  JLENS_NO_GO:
    "miWorkbench decided against using this lens. An override can still allow one use class, with a reason, in the lens's details.",
  MODEL_NOT_RESIDENT: "Load the lens's model on the Models page, then mount again.",
  INSUFFICIENT_MEMORY:
    'The card named in the details has no room. Unmount another lens, or mount without placing every layer now.',
  JLENS_VALIDATION_FAILED:
    'The validation class named in the details failed. Import a lens fitted for the served model.',
  JLENS_IDENTITY_MISMATCH:
    'The lens was fitted on other weights. Load the weights it was fitted on, or import a lens fitted on these.',
  JLENS_NOT_BASE_WEIGHTS:
    'The served weights are not the base the lens was fitted on. Remove the adapter or reload the base weights, then mount again.',
  JLENS_SHA256_MISMATCH: 'The lens file changed on disk. Delete the lens and import it again.',
  JLENS_RECIPE_UNSUPPORTED:
    "The lens's recipe uses an aggregation miServer does not mount (named in the details). Fit the lens again in miWorkbench with a supported aggregation.",
  JLENS_IN_USE: 'Stop the uses listed in the details, or unmount the lens, first.',
  JLENS_NOT_MOUNTED: 'Mount the lens first. A lens whose file changed on disk was unmounted; import it again.',
  JLENS_LAYER_NOT_FITTED: 'Choose layers the lens was fitted at (listed in its details).',
  JLENS_READOUT_INPUT: "Give exactly one of text or token ids, within the served model's vocabulary and layers.",
  JLENS_ENGINE_UNSUPPORTED:
    'The resident engine (a GGUF model under llama.cpp) has no module tree to read a lens through. Load a Hugging Face model instead.',
  JLENS_FINAL_NORM_UNRESOLVED: "The served model's final norm could not be found; this lens cannot be read through it.",
  JLENS_OVERRIDE_NOT_NEEDED: "miWorkbench's gate already opens this use; no override is needed.",
  JLENS_OVERRIDE_NOT_FOUND: 'No override stands for this use any more; the list has been refreshed.',
  JLENS_HUB_INDEX_INVALID: 'Check the repository and the lens directory: miWorkbench writes documents-index.json there when it publishes profiles.',
  JLENS_HUB_LENS_NOT_HELD: 'Import the lens from the same repository and directory first (Import lens, Hub), then import this file again.',
  JLENS_IMPORT_SOURCE: 'Give exactly one source: the Hub, a path, or a handoff document.',
  JLENS_PATH_OUTSIDE_ROOT: "Use a directory under the server's J-Lens root (the JLENS_ROOT setting).",
  JLENS_UNSAFE_FILE: 'The file is not a plain tensor file; it was refused without being run. Use a lens saved as weights only.',
  JLENS_LENS_STALE: 'The served weights changed after the mount. Unmount the lens and mount it again.',
  JLENS_NOT_FOUND: 'The lens no longer exists; the list has been refreshed.',
  // 047: watchlists
  WATCHLIST_OVER_BUDGET:
    'Arming would take the probes and watchlists over the advisory cost budget. Disarm another probe or watchlist, or watch fewer layers.',
  WATCHLIST_PARITY_FAILED:
    "The lens on this server did not reproduce miWorkbench's test vectors within tolerance (details.worst). Re-export the watchlist from miWorkbench for the served model.",
  WATCHLIST_UNSCORABLE:
    'The watchlist cannot be scored as sent: details name each missing, unsupported or disagreeing field. Export it again from a miWorkbench J-Lens handoff.',
  WATCHLIST_DEFINITION_UNKNOWN: 'This server does not hold the scoring definition the watchlist names. Update miServer, or export with a definition it holds.',
  WATCHLIST_CONFLICT: 'This entry, or a watchlist with this name, is already imported.',
  WATCHLIST_NOT_FOUND: 'The watchlist no longer exists; the list has been refreshed.',
  WATCH_EVENT_NOT_FOUND: 'That recorded result was cleared; the list has been refreshed.',
  MODEL_CHANGED: 'The served model changed while arming. Arm again.',
  JLENS_LAYER_CONTENTION:
    'Another holder already steers these layers and a J-Lens profile never shares one. Deactivate the holder named in the details, or use a profile on other layers.',
  JLENS_LAYER_BUDGET:
    "The profile intervenes on more layers than this lens's budget (its workspace band, or a quarter of the model's layers when it has no band report). Tick the acknowledgement and activate again, or use a profile with fewer layers.",
  JLENS_DIRECTION_MISMATCH:
    "A carried direction does not match miServer's recomputation on the served model (or its bytes changed). Export the profile again from miWorkbench for this model.",
  JLENS_DIRECTION_BASIS_UNSUPPORTED:
    'A direction names a basis miServer cannot recompute, or its vectors or positions do not fit (the reason is in the details). Export the profile again from miWorkbench.',
  JLENS_PRIMITIVE_UNSUPPORTED:
    'miServer serves additive, projective ablation, clamp and coordinate swap only. Export a profile with one of those.',
  JLENS_SWAP_DIRECTIONS_TOO_SIMILAR:
    'The two swap directions point almost the same way, so swapping them changes nearly nothing. Choose a more distinct token pair in miWorkbench.',
  JLENS_PROFILE_NOT_FOUND: 'The profile no longer exists; the list has been refreshed.',
};

export const DEFAULT_NEXT_ACTION = 'Read the message above; the manual lists every error code with what to do.';

export function nextActionFor(code: string): string {
  return NEXT_ACTION[code] ?? DEFAULT_NEXT_ACTION;
}

export const USE_CLASS_HELP: Record<JLensUseClass, string> = {
  watch: 'Watch: a watchlist reads this lens on live requests and records what it sees.',
  intervene: 'Intervene: an intervention profile uses this lens to change what the model writes.',
};

export function revokeConfirm(useClass: JLensUseClass): string {
  return `Revoke the ${useClass} override? Every use it allowed stops now.`;
}

export function deleteConfirm(lens: JLensDetail): string {
  return `Delete ${lens.slug ?? lens.id}? Its record, validation results and managed file are removed; the override history stays.`;
}

export function unmountConfirm(lens: JLensDetail, uses: string[]): string {
  return uses.length
    ? `Unmount ${lens.slug ?? lens.id}? These uses stop now: ${uses.join(', ')}.`
    : `Unmount ${lens.slug ?? lens.id}? Its placed layers and host copy are released.`;
}

/** "1, 2 3" → [1, 2, 3]; null when a part is not a non-negative integer. */
export function parseIntList(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean);
  const out: number[] = [];
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return null;
    out.push(Number(p));
  }
  return out;
}

// --- 047: watchlists (FR-047.21, FR-047.28) ------------------------------------------------------------------------

/**
 * The two honesty lines (FR-047.21; JSPACE-001 BR-020 and BR-024). The same words are in the manual page
 * `features/jlens-watchlists` and the `miserver_jlens` watchlist rows of `docs/mcp-contract.md`; the copy test reads
 * all three.
 */
export const ABSENCE_OF_SIGNAL_LINE =
  'A watchlist that does not fire is not evidence that the concept is absent: absence of a signal is not evidence of absence.';
export const NO_SUBJECTIVE_EXPERIENCE_LINE =
  'A watch result is a reading of what the model is poised to say; it claims nothing about subjective experience.';

/** Help text per watchlist control (FR-047.28: every control explains itself). */
export const WATCH_HELP = {
  import:
    'Import one watchlist entry of a miWorkbench J-Lens handoff (its watchlist document and scoring block). Importing arms nothing and needs no lens.',
  arm: 'Arm the watchlist on live requests. Gates run in order (budget, lens identity, miWorkbench gate or a watch override, parity); nothing is hooked until all pass.',
  disarm: 'Disarm: its hooks go, and the lens layers nothing else needs are released. Its recorded results stay.',
  delete: 'Delete the watchlist and its recorded results. An armed watchlist must be disarmed first.',
  clear: "Clear this watchlist's recorded results. The watchlist stays, armed or not.",
  clearAll: "Clear every watchlist's recorded results.",
  windows: 'The windows each request reports: all, the prompt, the response, or the last user message. Thresholds were cut under the calibration window; other windows are reported as provisional.',
  acknowledge:
    "miWorkbench's gate does not open this lens for watching and no watch override stands. Ticking this records a standing watch override with your reason.",
  firedOnly: 'Show only results where a concept was over its threshold.',
} as const;

/** The gate a watchlist arm refusal names (`details.gate`), in the operator's words. */
export const ARM_GATE_LABEL: Record<string, string> = {
  windows: 'windows',
  budget: 'cost budget',
  identity: 'lens identity',
  lens_gate: "miWorkbench's gate",
  parity: 'parity',
  pin: 'model pin',
};

export function armGateLabel(gate: unknown): string {
  return typeof gate === 'string' ? (ARM_GATE_LABEL[gate] ?? gate) : 'arm';
}

export function deleteWatchlistConfirm(name: string): string {
  return `Delete the watchlist ${name}? Its recorded results are removed too.`;
}

/** The concept tokens of a stored entry by `concept_index` (the only source of concept text). */
export function conceptNames(concepts: { concept_index: number; token?: string }[] | undefined): Record<number, string> {
  const out: Record<number, string> = {};
  for (const c of concepts ?? []) if (typeof c.token === 'string') out[c.concept_index] = c.token;
  return out;
}

/** Whether arming this watchlist needs the operator's acknowledgement (a blocking gate, no standing watch override). */
export function needsAcknowledgement(lens: JLensStatusLens | undefined): boolean {
  if (!lens) return false; // not imported: the arm refuses at the identity gate, before the lens gate
  return !JLENS_OPEN_GATES.has(lens.lens_gate) && !lens.overrides?.watch;
}

// --- Intervention profiles (ENH-016 048, FR-048.2, FR-048.10, FR-048.19) ------------------------------------------
// A served intervention is steering: it changes what the model writes. The copy here describes what was changed,
// never why the model answers as it does (BR-020; `tests/unit/test_jlens_copy_audit.py` reads these words).

export const PRIMITIVE_LABEL: Record<string, string> = {
  additive: 'additive',
  projective_ablation: 'projective ablation',
  clamp: 'clamp',
  coordinate_swap: 'coordinate swap',
};

export function primitiveLabel(primitive: string): string {
  return PRIMITIVE_LABEL[primitive] ?? primitive;
}

/** Each primitive's formula, as the manual states it (h, one position's hidden state; û, â, b̂ unit directions). */
export const PRIMITIVE_FORMULA: Record<string, string> = {
  additive: "h' = h + s·û (s, the profile's strength)",
  projective_ablation: "h' = h − (h·û)·û",
  clamp: "h' = h + (v − h·û)·û (v, the authored value)",
  coordinate_swap: "h' = h + V(σ(c) − c), with V = [â b̂], c = V⁺h and σ swapping the two coordinates (the pseudoinverse exchange)",
};

/** The label `clamp_basis` carries everywhere it is shown (FR-048.2). */
export const CLAMP_BASIS_LABEL = 'authored value';

export const POSITIONS_HELP: Record<string, string> = {
  all: 'Every position of the request: the prompt and each generated token.',
  prompt: 'The prompt positions only.',
  generated: 'The generated positions only.',
};

/** Where a profile acts (2026-12-19). */
export const SCOPE_HELP: Record<string, string> = {
  block_output: "The block's output, after its residual add (the default).",
  write:
    "The output of the block's two write matrices (attention and MLP), before the residual add. A weight edit of those matrices serves the same output. Projective ablation and the swap only; set while inactive.",
};

/** The primitives a write scope serves: the linear ones. */
export const WRITE_SCOPE_PRIMITIVES: string[] = ['projective_ablation', 'coordinate_swap'];

export const DIRECTION_CHECK_HELP: Record<string, string> = {
  pass: "miServer recomputed every direction from the served model and each matched the carried vector within the profile's tolerance.",
  not_checked:
    'Not checked yet (no model was resident at import, or a pull-back direction needs its lens mounted). Activation runs the check first and refuses a mismatch.',
};

const INCUMBENT_KIND: Record<string, string> = {
  jlens_profile: 'J-Lens profile',
  circuit: 'circuit',
  profile: 'SAE profile',
  cluster: 'cluster',
  manual: 'manual steering',
};

export function incumbentKindLabel(kind: string): string {
  return INCUMBENT_KIND[kind] ?? kind;
}

/** "intervenes on N layers; the budget for this model is B (<the rule that set it>)" (FPRD §4; ENH-016 B2). */
export function budgetSentence(requested: number, budget: number | null, source?: string | null): string {
  if (budget == null) return `intervenes on ${requested} layers; the budget is counted when a model is resident`;
  const rule = source === 'workspace_band' ? "the fitted layers in the lens's workspace band" : 'a quarter of its layers';
  return `intervenes on ${requested} layers; the budget for this model is ${budget} (${rule})`;
}

const DEACTIVATED_REASON: Record<string, string> = {
  operator: 'deactivated by the operator',
  agent: 'deactivated by an AI agent',
  restart: 'the server restarted (nothing is reactivated on its own)',
  unload: 'the model was unloaded',
  override_revoked: 'the intervene override it relied on was revoked',
  lens_changed: "the lens's file changed",
  lens_unmounted: 'the lens was unmounted',
};

/** Why a profile is inactive; `stale:<reason>` reads as the lens's stale reason. */
export function deactivatedExplanation(reason: string | null | undefined): string | null {
  if (!reason) return null;
  if (reason.startsWith('stale:')) return `stale: ${staleExplanation(reason.slice('stale:'.length))}`;
  return DEACTIVATED_REASON[reason] ?? reason;
}

export function deleteProfileConfirm(name: string, active: boolean): string {
  return active
    ? `Delete ${name}? It is active: it is deactivated first, then its imported document is removed.`
    : `Delete ${name}? Its imported document is removed.`;
}
