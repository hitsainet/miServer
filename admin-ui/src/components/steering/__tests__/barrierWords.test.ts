/** 056 (ENH-019) 8.11: the copy rules over every barrier steering string. */
import { describe, expect, it } from 'vitest';

import { BARRIER_WORDS, alphaAllowed, formatET } from '../barrierWords';
import { FACT_GROUPS, FACT_LABELS } from '../BarrierFacts';

function strings(): string[] {
  const out: string[] = [];
  for (const v of Object.values(BARRIER_WORDS)) {
    if (typeof v === 'string') out.push(v);
    else out.push((v as (...a: unknown[]) => string)('LABEL', 'UNTIL', ['x']));
  }
  out.push(BARRIER_WORDS.alphaOutOfBounds(0.01, 0.2));
  return [...out, ...Object.values(FACT_LABELS), ...FACT_GROUPS.map((g) => g.title)];
}

describe('barrier steering copy (8.11)', () => {
  it('never claims safety', () => {
    for (const s of strings()) expect(s).not.toMatch(/guarantees safety|prevents harm|safe output|\bproves?\b|guarantee/i);
  });
  it('never says "barrier" alone', () => {
    for (const s of strings()) {
      const bare = s.replace(/barrier probes?|steering barriers?|barrier steering/gi, '');
      expect(bare, s).not.toMatch(/\bbarriers?\b/i);
    }
  });
});

describe('helpers', () => {
  it('α is in (0, 1] and the range', () => {
    expect(alphaAllowed(0.05, { lo: 0.01, hi: 0.2 })).toBe(true);
    expect(alphaAllowed(0, null)).toBe(false);
    expect(alphaAllowed(1.01, null)).toBe(false);
    expect(alphaAllowed(1, null)).toBe(true);
    expect(alphaAllowed(0.3, { lo: 0.01, hi: 0.2 })).toBe(false);
  });
  it('formats in ET', () => {
    expect(formatET('2026-12-28T23:00:00Z')).toBe('Dec 28, 2026, 6:00 PM ET');
    expect(formatET('garbage')).toBe('—');
  });
});
