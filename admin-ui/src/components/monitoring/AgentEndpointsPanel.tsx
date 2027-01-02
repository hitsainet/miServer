/**
 * 057 (FR-057.30, D11): what coding agents asked for since miServer started. It needs no model and no sparse
 * autoencoder, so the Monitoring page always shows it. Names, rules and counts only: never text from a request.
 */

import { Bot } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Card, CardHeader } from '@components/common';
import { HelpLink } from '@/components/help';
import { useAgentEndpoints } from '@/hooks/useAgentEndpoints';
import type { AgentEndpointsStatus } from '@/types/agentEndpoints';

const ENDPOINT_NAMES: Record<string, string> = {
  messages: 'Messages (/v1/messages)',
  responses: 'Responses (/v1/responses)',
};

const count = (n: number) => n.toLocaleString();
const measured = (n: number | null) => (n === null ? 'not measured' : count(n));

function Heading({ children }: { children: string }) {
  return <h4 className="text-xs font-semibold text-slate-400 mb-1">{children}</h4>;
}

function Counts({ data }: { data: AgentEndpointsStatus }) {
  const { total, read, reused } = data.prompt_tokens;
  return (
    <div className="stack-y-4 text-sm text-slate-300">
      <section data-testid="agent-endpoints-requests">
        <Heading>Requests</Heading>
        {data.endpoints.length === 0 ? (
          <p className="text-slate-500">No coding agent has sent a request.</p>
        ) : (
          <ul className="stack-y-1">
            {data.endpoints.map((e) => (
              <li key={e.endpoint} data-testid={`agent-endpoint-${e.endpoint}`}>
                {ENDPOINT_NAMES[e.endpoint] ?? e.endpoint}: {count(e.requests)}
                {Object.entries(e.errors).map(([code, n]) => (
                  <span key={code} className="text-red-400"> · {code}: {count(n)}</span>
                ))}
              </li>
            ))}
          </ul>
        )}
      </section>
      <section data-testid="agent-endpoints-mismatches">
        <Heading>Tool calls that did not fit the tool&apos;s schema</Heading>
        {data.mismatches.length === 0 ? (
          <p className="text-slate-500">None.</p>
        ) : (
          <ul className="stack-y-1">
            {data.mismatches.map((m) => (
              <li key={`${m.tool} ${m.keyword}`}>
                <span className="font-mono">{m.tool}</span>, rule <span className="font-mono">{m.keyword}</span>:{' '}
                {count(m.count)}
              </li>
            ))}
          </ul>
        )}
      </section>
      <section data-testid="agent-endpoints-tokens">
        <Heading>Prompt tokens</Heading>
        <p>
          Sent: {count(total)} · Read by the engine: {measured(read)} · Reused: {measured(reused)}
        </p>
      </section>
      <section data-testid="agent-endpoints-names">
        <Heading>Extra model names</Heading>
        <p>
          {data.model_names.length === 0 ? 'None' : data.model_names.join(', ')}
          {' · '}
          <Link to="/settings" className="text-primary-400 hover:underline">Change in Settings</Link>
        </p>
      </section>
    </div>
  );
}

export function AgentEndpointsPanel() {
  const { status, error } = useAgentEndpoints();
  const data = status?.available ? status.data : null;
  return (
    <Card data-testid="agent-endpoints-panel">
      <CardHeader
        title="Coding agents"
        subtitle={data ? `Counted since ${new Date(data.since).toLocaleString()}, when miServer started` : undefined}
        icon={<Bot className="w-5 h-5 text-slate-400" />}
        action={<HelpLink topic="coding-agents" />}
      />
      {data && <Counts data={data} />}
      {error ? (
        <p role="alert" className="text-sm text-red-400">Could not read the coding-agent counts: {error.message}</p>
      ) : status && !status.available ? (
        <p className="text-sm text-slate-500">Not available on this server.</p>
      ) : !status ? (
        <p className="text-sm text-slate-500">Reading…</p>
      ) : null}
    </Card>
  );
}
