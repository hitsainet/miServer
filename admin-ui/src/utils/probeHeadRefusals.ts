/**
 * 055 (ENH-019): what the server's probe-head refusals mean, in the operator's words.
 *
 * Keyed on the server's codes, never re-derived. Used by the import and the weights upload, so
 * one refusal reads the same wherever it arrives. The server's own message is shown beside it:
 * it carries the numbers (expected and actual bytes, the ceiling).
 */

export const PROBE_HEAD_REFUSALS: Record<string, string> = {
  PROBE_ARCHITECTURE_UNSUPPORTED: 'This server cannot run this probe architecture',
  PROBE_ARCHITECTURE_CAPABILITY_MISMATCH:
    "The definition's stated capabilities differ from what this server derives for its architecture; re-export the probe",
  PROBE_HEAD_TENSOR_MISMATCH:
    "The weights file's tensors are not the names, shapes or types the definition declares",
  PROBE_HEAD_SIZE_MISMATCH: 'The weights file is not the exact size the definition declares',
  PROBE_HEAD_TOO_LARGE:
    'This probe head is larger than this server admits for the model it reads',
  PROBE_HEAD_SHA_MISMATCH: "The weights file's checksum is not the one the definition records",
  PROBE_HEAD_NOT_READY: "This probe's weights have not been uploaded; it cannot be armed yet",
  PROBE_HEAD_NOT_EXPECTED: 'This probe takes no weights file; its weights are in the definition',
  PROBE_HEAD_CEILING_UNKNOWN:
    'The largest head this model admits cannot be worked out here; set the head size limit in Settings',
  INSUFFICIENT_STORAGE: 'There is not enough free disk space to store the weights file',
  PAYLOAD_TOO_LARGE:
    'This probe definition is larger than the definition size limit; it was refused before it was read',
};

/** The Settings row an operator changes when a definition is refused as too large (055 review F2). */
export const PROBE_DEFINITION_MAX_BYTES_HREF = '/settings#env-row-PROBE_DEFINITION_MAX_BYTES';

/** The Settings row an operator changes when a head is refused as too large (D36). */
export const PROBE_HEAD_MAX_BYTES_HREF = '/settings#env-row-PROBE_HEAD_MAX_BYTES';

/** Codes whose fix is the head size setting. */
export const SETTING_FIX_CODES = new Set(['PROBE_HEAD_TOO_LARGE', 'PROBE_HEAD_CEILING_UNKNOWN']);

export function probeHeadSentence(code: string | undefined): string | null {
  return code ? (PROBE_HEAD_REFUSALS[code] ?? null) : null;
}
