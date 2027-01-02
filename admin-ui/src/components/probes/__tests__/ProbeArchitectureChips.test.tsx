/** 055: the architecture chips. A linear (v1) probe shows none; an MLP shows type, capabilities, count. */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ProbeArchitectureChips } from '../ProbeArchitectureChips';

describe('ProbeArchitectureChips', () => {
  it('shows an MLP head: type chip, one chip per true capability with its meaning, and the parameter count', () => {
    render(
      <ProbeArchitectureChips
        probe={{
          architecture_type: 'mlp',
          capabilities: { streamable: true, differentiable: true, steerable: false },
          parameter_count: 1050625,
        }}
      />,
    );
    expect(screen.getByTestId('probe-architecture-type')).toHaveTextContent('MLP');
    expect(screen.getByTestId('probe-capability-streamable')).toHaveAttribute('title', expect.stringMatching(/each token/));
    expect(screen.getByTestId('probe-capability-differentiable')).toBeInTheDocument();
    expect(screen.queryByTestId('probe-capability-steerable')).toBeNull();
    expect(screen.getByTestId('probe-parameter-count')).toHaveTextContent('1,050,625 parameters');
  });

  it('shows a barrier head: its label, the steerable chip saying steering is armed separately, and the count', () => {
    render(
      <ProbeArchitectureChips
        probe={{
          architecture_type: 'barrier_mlp',
          capabilities: { streamable: true, differentiable: true, steerable: true },
          parameter_count: 11546628,
        }}
      />,
    );
    expect(screen.getByTestId('probe-architecture-type')).toHaveTextContent('Barrier MLP');
    expect(screen.getByTestId('probe-capability-steerable')).toHaveAttribute(
      'title',
      expect.stringMatching(/Steering is armed separately from monitoring/),
    );
    expect(screen.getByTestId('probe-capability-streamable')).toBeInTheDocument();
    expect(screen.getByTestId('probe-parameter-count')).toHaveTextContent('11,546,628 parameters');
  });

  it('shows nothing for a linear probe, or one from a server before 055 (no type sent)', () => {
    const { container: a } = render(<ProbeArchitectureChips probe={{ architecture_type: 'linear', parameter_count: 2049 }} />);
    const { container: b } = render(<ProbeArchitectureChips probe={{}} />);
    expect(a).toBeEmptyDOMElement();
    expect(b).toBeEmptyDOMElement();
  });

  it('shows a linear chip when asked', () => {
    render(<ProbeArchitectureChips probe={{ architecture_type: 'linear' }} showLinear />);
    expect(screen.getByTestId('probe-architecture-type')).toHaveTextContent('Linear');
  });
});
