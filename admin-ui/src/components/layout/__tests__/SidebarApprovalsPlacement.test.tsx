/**
 * Operator 2026-12-29: "I want to standardize on putting the "Approvals" icon just above the help icon in each app."
 *
 * In miServer the sidebar is one vertical list: the Approvals link is the sibling IMMEDIATELY before Help, expanded and
 * collapsed, with its ShieldCheck glyph, its route, its "Approvals" tooltip when collapsed and its waiting badge.
 */
import { afterEach, describe, expect, it } from 'vitest';
import { render } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { Sidebar } from '../Sidebar';
import { useApprovalsStore } from '@/stores/approvalsStore';
import { useUIStore } from '@/stores/uiStore';
import { approval } from '@/test/approvalsFake';

function mount(collapsed: boolean) {
  useUIStore.setState({ sidebar: { collapsed, mobileOpen: false } });
  return render(
    <MemoryRouter initialEntries={['/']}>
      <Sidebar />
    </MemoryRouter>,
  );
}

describe('Sidebar: Approvals sits immediately above Help (operator 2026-12-29)', () => {
  afterEach(() => {
    useUIStore.setState({ sidebar: { collapsed: false, mobileOpen: false } });
    useApprovalsStore.setState({ waiting: [] });
  });

  it.each([false, true])('collapsed=%s: the link before Help is Approvals, with its glyph, tooltip and badge', (collapsed) => {
    useApprovalsStore.setState({ waiting: [approval()] });
    const { container } = mount(collapsed);
    const help = container.querySelector('nav a[href="/help"]')!;
    const approvals = help.previousElementSibling as HTMLAnchorElement;
    expect(approvals).not.toBeNull();
    expect(approvals.getAttribute('href')).toBe('/approvals');
    expect(approvals.querySelector('svg')!.getAttribute('class')).toContain('lucide-shield-check');
    expect(approvals.querySelector('[data-testid="nav-badge-approvals"]')).toHaveTextContent('1');
    if (collapsed) expect(approvals).toHaveAttribute('title', 'Approvals');
    else expect(approvals).toHaveTextContent('Approvals');
  });
});
