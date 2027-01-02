/** Feature 35: how the Environment section reads and parses values (kept apart from the component
 * so the component file exports components only). */

import { isBarrierKey } from '@/components/steering/barrierWords';
import type { EnvironmentRow } from '@/types/environment';

/** A value as the operator reads it. `null` is "not set", never an empty cell. */
export function showValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'not set';
  if (Array.isArray(value)) return value.length ? value.join(', ') : 'not set';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

/** A value as its control holds it: a list is one entry per line. */
export function editText(value: unknown): string {
  if (value === null || value === undefined) return '';
  return Array.isArray(value) ? value.join('\n') : String(value);
}

/** The typed draft as the value `PUT` sends, or why it cannot be one. */
export function parseDraft(row: EnvironmentRow, draft: string): { value: unknown } | { error: string } {
  const text = draft.trim();
  if (row.type === 'choice') return text ? { value: text } : { error: 'Choose a value' };
  if (row.type === 'bool') {
    if (text === 'true' || text === 'false') return { value: text === 'true' };
    return { error: 'Choose true or false' };
  }
  // ENH-006 D75: text as typed (trimmed); the server checks it and refuses with the rule.
  // 057: a time is checked the same way; empty clears it.
  if (row.type === 'text' || row.type === 'datetime') return { value: text };
  if (row.type === 'list')
    return { value: draft.split('\n').map((line) => line.trim()).filter((line) => line !== '') };
  const number = Number(text);
  if (text === '' || !Number.isFinite(number)) return { error: 'Enter a number' };
  if (row.type === 'int' && !Number.isInteger(number)) return { error: 'Enter a whole number' };
  return { value: number };
}

/** Guard settings outside the barrier group: an agent's change waits for the operator (`GUARD_KEYS` on the server). */
const AGENTS_REQUEST_KEYS = ['AGENT_MODEL_NAMES', 'PROBE_HEAD_MAX_BYTES', 'PROBE_DEFINITION_MAX_BYTES'];

/** Whether an agent's change of this setting is filed as an approval request (056 D36; 057 D9). */
export function agentsRequest(key: string): boolean {
  return isBarrierKey(key) || AGENTS_REQUEST_KEYS.includes(key);
}

/** ENH-006 D78: what the Telemetry group's cards change, and what stays in the environment. */
export const TELEMETRY_NOTE =
  'Saving an export setting drains and restarts the export pipeline; nothing leaves until a ' +
  'switch is on and a receiver endpoint is set. Receiver credentials (TELEMETRY_HEADERS) and ' +
  'certificate files stay in the environment. A change an AI agent asks for waits on the ' +
  'Approvals page.';
