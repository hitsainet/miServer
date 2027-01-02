/** miWorkbench's gate for a lens, as a badge whose title explains it (ENH-016 046, FR-046.11). */

import { Badge } from '@components/common';
import { gateExplanation, gateLabel } from './jlensText';

export function GateBadge({ gate }: { gate: string }) {
  const variant = gate === 'go' ? 'success' : gate === 'go_at_larger_scale' ? 'primary' : gate === 'no_go' ? 'danger' : 'neutral';
  return (
    <span data-testid="jlens-gate" data-gate={gate} title={gateExplanation(gate)} className="shrink-0">
      <Badge size="sm" variant={variant}>
        {gateLabel(gate)}
      </Badge>
    </span>
  );
}
