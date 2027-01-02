import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { MessageSquare } from 'lucide-react';
import { Card, CardHeader } from '@components/common';
import { playgroundApi, type PlaygroundEndpoint } from '@/services/api';

/**
 * UI7 (ENH015-MISERVER-UI7, rows 115-117): one request to the OpenAI-compatible plane, as a client would send it:
 * `POST /v1/chat/completions` (one user turn), `POST /v1/completions` or `POST /v1/embeddings`. Not streamed. The
 * request names the model; miServer serves only the resident one and refuses the rest by name.
 */
export function playgroundAnswer(endpoint: PlaygroundEndpoint, body: unknown): string {
  const b = body as { choices?: { message?: { content?: string | null }; text?: string }[]; data?: { embedding: number[] }[] };
  if (endpoint === 'embeddings') {
    const v = b.data?.[0]?.embedding ?? [];
    return `${v.length} dimensions: [${v.slice(0, 8).map((x) => x.toFixed(4)).join(', ')}${v.length > 8 ? ', ...' : ''}]`;
  }
  const c = b.choices?.[0];
  return (endpoint === 'chat' ? c?.message?.content : c?.text) ?? '';
}

export function PlaygroundCard({ model }: { model?: string }) {
  const [endpoint, setEndpoint] = useState<PlaygroundEndpoint>('chat');
  // null until the operator edits the field: until then it shows the resident model; after, only what they typed.
  const [modelName, setModelName] = useState<string | null>(null);
  const [prompt, setPrompt] = useState('');
  const [maxTokens, setMaxTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.7);
  const name = modelName ?? model ?? '';
  const send = useMutation({
    mutationFn: async () => {
      const body = endpoint === 'chat'
        ? await playgroundApi.chat(name, prompt, maxTokens, temperature)
        : endpoint === 'completions'
          ? await playgroundApi.completions(name, prompt, maxTokens, temperature)
          : await playgroundApi.embeddings(name, prompt);
      return { endpoint, body };
    },
  });
  const input = 'bg-slate-800 text-slate-200 rounded-control px-2 py-1';
  const usage = (send.data?.body as { usage?: Record<string, number> } | undefined)?.usage;
  return (
    <Card data-testid="playground-card">
      <CardHeader title="Request playground" subtitle="Send one request to the OpenAI-compatible API"
        icon={<MessageSquare className="w-5 h-5 text-slate-400" />} />
      <form className="flex flex-col gap-2 text-xs"
        onSubmit={(e) => { e.preventDefault(); if (name && prompt.trim()) send.mutate(); }}>
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-1 text-slate-400">Endpoint
            <select aria-label="Playground endpoint" className={input} value={endpoint}
              onChange={(e) => setEndpoint(e.target.value as PlaygroundEndpoint)}>
              <option value="chat">/v1/chat/completions</option>
              <option value="completions">/v1/completions</option>
              <option value="embeddings">/v1/embeddings</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-slate-400">Model
            <input aria-label="Playground model" className={input} value={name} placeholder="the resident model"
              onChange={(e) => setModelName(e.target.value)} />
          </label>
          {endpoint !== 'embeddings' && (
            <>
              <label className="flex flex-col gap-1 text-slate-400">Max tokens
                <input aria-label="Max tokens" type="number" min={1} className={`${input} w-20`} value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))} />
              </label>
              <label className="flex flex-col gap-1 text-slate-400">Temperature
                <input aria-label="Temperature" type="number" min={0} max={2} step={0.1} className={`${input} w-20`}
                  value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
              </label>
            </>
          )}
        </div>
        <textarea aria-label="Playground input" className={`${input} min-h-20`} value={prompt}
          placeholder={endpoint === 'embeddings' ? 'Text to embed' : 'Prompt'} onChange={(e) => setPrompt(e.target.value)} />
        <button type="submit" disabled={!name || !prompt.trim() || send.isPending}
          className="self-start px-2 py-1 rounded-control bg-primary-600 text-white disabled:opacity-50">Send</button>
      </form>
      {send.data && (
        <div className="mt-2 text-xs">
          <pre data-testid="playground-answer" className="whitespace-pre-wrap text-slate-200 bg-slate-800/50 rounded-card p-2">
            {playgroundAnswer(send.data.endpoint, send.data.body)}
          </pre>
          {usage && <p className="text-slate-500 mt-1">Usage: {Object.entries(usage).map(([k, v]) => `${k} ${v}`).join(', ')}</p>}
        </div>
      )}
      {send.error && <p role="alert" className="mt-2 text-xs text-red-300">miServer refused: {(send.error as Error).message}</p>}
    </Card>
  );
}
