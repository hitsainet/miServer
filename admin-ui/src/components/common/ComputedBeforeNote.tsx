/**
 * ENH-018 049 (FR-049.24): the label of a stored number computed before the serving-math fix. The text comes from
 * the server (`computed_before`, e.g. "computed before ENH-018 fix 049.1 (encode, sensing floor)"); nothing renders
 * for a row that carries the fix version.
 */

export function ComputedBeforeNote({ computedBefore }: { computedBefore?: string | null }) {
  if (!computedBefore) return null;
  return (
    <div
      data-testid="computed-before"
      className="mt-1 rounded-control border border-amber-700/60 bg-amber-900/20 px-2 py-1 text-xs text-amber-300"
    >
      {computedBefore}. Re-run it to get the corrected number (Settings, Serving math).
    </div>
  );
}
