/** ENH-018 049 (FTASKS 10.4): the SAE page's row shows the encode rule from the SAE answer, or its refusal. */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { SAEListItem } from '../SAEListItem';
import type { SAEInfo } from '@/types';

function sae(overrides: Partial<SAEInfo> = {}): SAEInfo {
  return {
    id: 's1', repository_id: 'org/sae', revision: 'main', name: 'res-16k', format: 'saelens', d_in: 8, d_sae: 16,
    trained_on: null, trained_layer: 12, width: null, average_l0: null, file_size_bytes: 1, status: 'cached',
    error_message: null, created_at: '', updated_at: '', ...overrides,
  };
}

const noop = () => {};
const row = (s: SAEInfo) =>
  render(<SAEListItem sae={s} isAttached={false} onAttach={noop} onDetach={noop} onDelete={noop} />);

describe('SAEListItem encode facts', () => {
  it('shows the served encode rule, centring and its source', () => {
    row(sae({ encode: { rule: 'r', activation: 'jumprelu', normalization: 'rescale', centring: true,
      centring_source: 'encode_marker', k: null, hook_kind: 'resid_post', hook_layer: 12 } }));
    const el = screen.getByTestId('sae-encode');
    expect(el).toHaveTextContent('jumprelu');
    expect(el).toHaveTextContent('rescale');
    expect(el).toHaveTextContent('centring on (stated by the export)');
    expect(el).toHaveTextContent('resid_post');
  });

  it('shows the refusal reason on a refused row', () => {
    row(sae({ encode_refusal: { code: 'SAE_ENCODE_UNSUPPORTED', reason: 'threshold_missing', field: 'threshold',
      value: null, next: 're-export from miWorkbench' } }));
    expect(screen.getByTestId('sae-encode-refusal')).toHaveTextContent('SAE_ENCODE_UNSUPPORTED (threshold_missing)');
    expect(screen.queryByTestId('sae-encode')).toBeNull();
  });

  it('shows nothing when the answer has neither', () => {
    row(sae());
    expect(screen.queryByTestId('sae-encode')).toBeNull();
    expect(screen.queryByTestId('sae-encode-refusal')).toBeNull();
  });
});
