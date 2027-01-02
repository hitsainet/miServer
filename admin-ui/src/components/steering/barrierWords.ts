/**
 * 056 (ENH-019) copy for barrier steering (FPRD §4, 8.11 copy rules): "barrier probe", "steering barrier",
 * "arm to steer"; never "barrier" alone, never "guarantees safety", "prevents harm", "safe output" or "proves".
 * Every string a barrier surface shows lives here, so the copy test reads one table.
 */

export const BARRIER_WORDS = {
  sectionTitle: 'Steering barriers',
  sectionIntro:
    'A steering barrier is a barrier probe armed to steer: while a request is in scope, it nudges the hidden state ' +
    'back inside the set the barrier probe was trained to keep, at one layer.',
  settingOn: 'Barrier steering: on',
  settingOff: 'Barrier steering: off (setting)',
  noneArmed: 'No steering barrier is armed.',
  armButton: 'Arm to steer…',
  disarm: 'Disarm',
  disarmConfirm: 'This removes a safety guard from every served reply.',
  disarmConfirmButton: 'Disarm the steering barrier',
  candidatesHeading: 'Barrier probes not armed to steer',
  noCandidates: 'No other steerable barrier probe is imported.',
  standingHeading: 'Standing arms (wait for a matching model)',
  disarmsHeading: 'Recent disarms',
  eventsHeading: 'Steering events (kept across restarts)',
  dialogTitle: 'Arm to steer',
  confirm: 'Confirm: arm to steer',
  refused: 'Refused',
  alphaLabel: 'Step size α',
  alphaOutOfBounds: (lo: number, hi: number) => `α must be greater than 0, at most 1, and within ${lo} to ${hi}.`,
  throughput:
    'While armed, every served request is decoded one at a time: no continuous batching, no speculative decoding.',
  comparison: (label: string | null, until: string) =>
    `Comparison window${label ? ` “${label}”` : ''}: steering barriers are off for every request until ${until}.`,
  scope: (name: string | null | undefined, ids: string[]) =>
    name
      ? `In scope: requests served while the active profile “${name}” names the steering barrier (${ids.length} named). No client opt-out.`
      : 'In scope: nothing. No active profile names a steering barrier.',
  steerLink: 'Steer…',
  // FR-056.62 capture panel
  captureTitle: 'Captured steered text',
  captureIntro:
    'Off by default. When on, miServer records the prompt, the steered reply and the token positions where the ' +
    'steering barrier was violated. Agents read captures through MCP; they request capture through an approval.',
  captureToggle: 'Capture text',
  captureAllFor: 'Capture all for (hours, at most 24)',
  captureStart: 'Start time box',
  captureStop: 'End time box now',
  captureTooLong: 'A time box is at most 24 hours.',
  captureBanner: (until: string) => `Capturing user text until ${until}`,
  retention: 'Keep captures for (days)',
  retentionSave: 'Save',
  noCaptures: 'No captured steered text.',
  violatedAt: 'Violated at positions',
  lastPromptPosition: 'last prompt position',
  // Settings and approvals (D36, D38)
  agentsRequest: 'agents request through an approval',
  recordsUserText: 'records user text',
  turnsOnRecording: 'Turns on recording of user text',
} as const;

/** The three capture keys (FR-056.53). */
export const CAPTURE_KEYS = [
  'BARRIER_STEER_CAPTURE_PROBE_IDS',
  'BARRIER_STEER_CAPTURE_UNTIL',
  'BARRIER_STEER_CAPTURE_RETENTION_DAYS',
] as const;

/** Every barrier steering key is approval-gated for agents (D36): the setting, the six limits, the
 *  comparison pair and the capture trio all start with this prefix. */
export const BARRIER_KEY_PREFIX = 'BARRIER_STEER';

export function isBarrierKey(key: string): boolean {
  return key.startsWith(BARRIER_KEY_PREFIX);
}

export function isCaptureKey(key: string): boolean {
  return (CAPTURE_KEYS as readonly string[]).includes(key);
}

/** A moment in US Eastern time with "ET" (operator rule: report times in ET). "—" when unreadable. */
export function formatET(value: string | number | Date | null | undefined): string {
  if (value === null || value === undefined || value === '') return '—';
  const d = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(d.getTime())) return '—';
  return `${d.toLocaleString('en-US', {
    timeZone: 'America/New_York',
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  })} ET`;
}

/** `alpha_range` as the describer sends it: `[lo, hi]` or `{lo, hi}`. */
export function readRange(value: unknown): { lo: number; hi: number } | null {
  if (Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === 'number')) {
    return { lo: value[0] as number, hi: value[1] as number };
  }
  if (value && typeof value === 'object') {
    const v = value as Record<string, unknown>;
    if (typeof v.lo === 'number' && typeof v.hi === 'number') return { lo: v.lo, hi: v.hi };
  }
  return null;
}

/** α is allowed iff 0 < α ≤ 1 and inside the definition's range (FTID §6). */
export function alphaAllowed(alpha: number, range: { lo: number; hi: number } | null): boolean {
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha > 1) return false;
  if (range && (alpha < range.lo || alpha > range.hi)) return false;
  return true;
}
