/**
 * The readout panel (ENH-016 046, FR-046.19, FR-046.28): read what the served model is poised to say at each layer
 * and position of an input, through a mounted lens. Text (no chat template) or token ids; the layers (default the
 * lens's fitted ones); top-n; the jacobian type (through the lens), the logit type (the residual unembedded
 * directly), or both. The answer is a position × layer grid per type: each cell shows the top token, and its title
 * lists the top-n with their probabilities. The text and the answer are stored nowhere.
 */

import { useMemo, useState } from 'react';
import { ScanText } from 'lucide-react';

import { Button } from '@components/common';
import type { JLensDetail, JLensReadout, JLensReadoutRequest, JLensReadoutType } from '@/types/jlens';
import { GateBadge } from './GateBadge';
import { gateExplanation, parseIntList, staleExplanation } from './jlensText';
import { RefusalNotice } from './RefusalNotice';

const TYPE_HELP: Record<JLensReadoutType, string> = {
  jacobian: "Jacobian: the layer's state read through the lens's fitted map, then unembedded.",
  logit: "Logit: the layer's state unembedded directly, with no lens (the classic logit lens), for comparison.",
};

const fieldClass = 'rounded-control border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-200';

export interface ReadoutPanelProps {
  lenses: JLensDetail[];
  onReadout: (body: JLensReadoutRequest) => Promise<JLensReadout>;
  isReading?: boolean;
}

export function ReadoutPanel({ lenses, onReadout, isReading }: ReadoutPanelProps) {
  const mounted = useMemo(() => lenses.filter((l) => l.mounted), [lenses]);
  const [lensId, setLensId] = useState('');
  const [mode, setMode] = useState<'text' | 'tokens'>('text');
  const [text, setText] = useState('');
  const [tokens, setTokens] = useState('');
  const [layers, setLayers] = useState('');
  const [topN, setTopN] = useState(8);
  const [types, setTypes] = useState<JLensReadoutType[]>(['jacobian', 'logit']);
  const [addSpecial, setAddSpecial] = useState(true);
  const [problem, setProblem] = useState<string | null>(null);
  const [refusal, setRefusal] = useState<unknown>(null);
  const [answer, setAnswer] = useState<JLensReadout | null>(null);

  const chosen = mounted.find((l) => l.id === lensId) ?? mounted[0];

  const submit = async () => {
    setProblem(null);
    setRefusal(null);
    if (!chosen) return;
    const body: JLensReadoutRequest = { lens_id: chosen.id, top_n: topN, types };
    if (mode === 'text') {
      if (!text) return setProblem('Type a text to read.');
      body.text = text;
      body.add_special_tokens = addSpecial;
    } else {
      const ids = parseIntList(tokens);
      if (!ids || ids.length === 0) return setProblem('Token ids are whole numbers separated by commas or spaces.');
      body.token_ids = ids;
    }
    if (layers.trim()) {
      const ls = parseIntList(layers);
      if (!ls) return setProblem('Layers are 0-based whole numbers separated by commas or spaces.');
      body.layers = ls;
    }
    try {
      setAnswer(await onReadout(body));
    } catch (e) {
      setAnswer(null);
      setRefusal(e);
    }
  };

  const toggleType = (t: JLensReadoutType) =>
    setTypes((prev) => (prev.includes(t) ? prev.filter((x) => x !== t) : [...prev, t]));

  return (
    <section className="stack-y-3" data-testid="jlens-readout">
      <div>
        <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
          <ScanText className="w-4 h-4 text-cyan-400" aria-hidden="true" />
          Readout
        </h3>
        <p className="text-xs text-slate-400 mt-1">
          What the served model is poised to say at each layer and position of your input, read through a mounted
          lens. It reads, and says nothing about why. Your text and the answer are not stored or logged.
        </p>
      </div>

      {mounted.length === 0 ? (
        <p className="text-xs text-slate-400" data-testid="jlens-readout-none">
          Mount a lens to read through it.
        </p>
      ) : (
        <div className="stack-y-2">
          <div className="flex flex-wrap items-end gap-3">
            <label className="text-xs text-slate-400 stack-y-1">
              <span className="block">Lens</span>
              <select
                className={fieldClass}
                value={chosen?.id ?? ''}
                onChange={(e) => setLensId(e.target.value)}
                title="The mounted lens to read through"
                data-testid="jlens-readout-lens"
              >
                {mounted.map((l) => (
                  <option key={l.id} value={l.id}>
                    {l.slug ?? l.id}
                  </option>
                ))}
              </select>
            </label>
            <fieldset className="text-xs text-slate-400" title="Text is tokenized without a chat template; token ids are read as given">
              <legend className="mb-1">Input</legend>
              <label className="mr-3">
                <input type="radio" checked={mode === 'text'} onChange={() => setMode('text')} data-testid="jlens-readout-mode-text" /> Text
              </label>
              <label>
                <input type="radio" checked={mode === 'tokens'} onChange={() => setMode('tokens')} data-testid="jlens-readout-mode-tokens" /> Token ids
              </label>
            </fieldset>
            <label className="text-xs text-slate-400 stack-y-1">
              <span className="block">Layers (blank: every fitted layer)</span>
              <input
                className={fieldClass}
                value={layers}
                onChange={(e) => setLayers(e.target.value)}
                placeholder={chosen?.fitted_layers?.join(', ') ?? ''}
                title="0-based layers to read, separated by commas; each must be one the lens was fitted at"
                data-testid="jlens-readout-layers"
              />
            </label>
            <label className="text-xs text-slate-400 stack-y-1">
              <span className="block">Top tokens</span>
              <input
                type="number"
                min={1}
                max={64}
                className={`${fieldClass} w-20`}
                value={topN}
                onChange={(e) => setTopN(Math.max(1, Math.min(64, Number(e.target.value) || 1)))}
                title="How many tokens to keep per layer and position (1 to 64)"
                data-testid="jlens-readout-topn"
              />
            </label>
            <fieldset className="text-xs text-slate-400">
              <legend className="mb-1">Types</legend>
              {(['jacobian', 'logit'] as JLensReadoutType[]).map((t) => (
                <label key={t} className="mr-3" title={TYPE_HELP[t]}>
                  <input
                    type="checkbox"
                    checked={types.includes(t)}
                    onChange={() => toggleType(t)}
                    data-testid={`jlens-readout-type-${t}`}
                  />{' '}
                  {t}
                </label>
              ))}
            </fieldset>
          </div>

          {mode === 'text' ? (
            <div className="stack-y-1">
              <textarea
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={3}
                aria-label="Text to read"
                title="The text to read, tokenized without a chat template"
                data-testid="jlens-readout-text"
                className="w-full rounded-control border border-slate-700 bg-slate-900 p-2 text-sm text-slate-200"
              />
              <label className="text-xs text-slate-400" title="Whether the tokenizer adds its special tokens (such as a beginning-of-text token) to the text">
                <input type="checkbox" checked={addSpecial} onChange={(e) => setAddSpecial(e.target.checked)} data-testid="jlens-readout-special" /> Add
                special tokens
              </label>
            </div>
          ) : (
            <input
              value={tokens}
              onChange={(e) => setTokens(e.target.value)}
              aria-label="Token ids"
              title="Token ids in the served model's vocabulary, separated by commas or spaces"
              placeholder="128000, 791, 6864"
              data-testid="jlens-readout-tokens"
              className={`${fieldClass} w-full font-mono`}
            />
          )}

          <div className="flex justify-end">
            <Button
              variant="primary"
              size="sm"
              disabled={isReading || types.length === 0}
              onClick={() => void submit()}
              data-testid="jlens-readout-submit"
              title="Run the served model once on the input and read each layer through the lens. Takes one request slot; never loads a model."
            >
              Read
            </Button>
          </div>
        </div>
      )}

      {problem && (
        <p data-testid="jlens-readout-problem" className="text-xs text-red-400">
          {problem}
        </p>
      )}
      {refusal != null && <RefusalNotice error={refusal} onDismiss={() => setRefusal(null)} testId="jlens-readout-refusal" />}
      {answer && <ReadoutGrid answer={answer} />}
    </section>
  );
}

export function ReadoutGrid({ answer }: { answer: JLensReadout }) {
  return (
    <div className="stack-y-3" data-testid="jlens-readout-answer">
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
        <span>
          {answer.meta.model} · {answer.meta.prompt_len} position{answer.meta.prompt_len === 1 ? '' : 's'} · top{' '}
          {answer.meta.top_n}
        </span>
        <GateBadge gate={answer.lens_gate} />
        <span className="font-mono text-slate-500">{answer.request_id}</span>
      </div>
      {answer.lens_gate === 'go_at_larger_scale' && (
        <p className="text-xs text-slate-400" data-testid="jlens-readout-gate-note">
          {gateExplanation(answer.lens_gate)}
        </p>
      )}
      {answer.stale && (
        <p className="text-xs text-yellow-400" data-testid="jlens-readout-stale">
          Stale: {staleExplanation(answer.stale_reason)}. This readout went through the lens fitted on the earlier
          weights.
        </p>
      )}
      {answer.meta.types.map((type) => {
        const layers = answer.meta.layers_by_type[type] ?? [];
        return (
          <div key={type} className="overflow-x-auto">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-400 mb-1" title={TYPE_HELP[type]}>
              {type}
            </h4>
            <table className="text-xs border-collapse" data-testid={`jlens-grid-${type}`}>
              <thead>
                <tr>
                  <th className="px-2 py-1 text-left font-normal text-slate-400">Position</th>
                  {layers.map((layer) => (
                    <th key={layer} className="px-2 py-1 text-left font-normal text-slate-400">
                      L{layer}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {answer.positions.map((pos) => {
                  const result = pos.results.find((r) => r.type === type);
                  return (
                    <tr key={pos.position} className="border-t border-slate-800">
                      <th scope="row" className="px-2 py-1 text-left font-mono font-normal text-slate-300">
                        {pos.position} <span className="text-slate-500">{JSON.stringify(pos.token)}</span>
                      </th>
                      {layers.map((layer, i) => {
                        const toks = result?.top_tokens[i] ?? [];
                        const probs = result?.top_probs[i] ?? [];
                        const title = toks.map((t, k) => `${JSON.stringify(t)} ${(probs[k] ?? 0).toFixed(3)}`).join('\n');
                        return (
                          <td
                            key={layer}
                            title={title}
                            data-testid={`jlens-cell-${type}-${pos.position}-${layer}`}
                            className="px-2 py-1 font-mono text-slate-200 whitespace-pre"
                          >
                            {toks.length ? JSON.stringify(toks[0]) : '—'}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}
