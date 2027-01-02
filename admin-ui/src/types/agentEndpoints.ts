/** 057 (FR-057.30): `GET /api/agent-endpoints/status`, what coding agents asked for since the server started. */

export interface AgentEndpointCounts {
  endpoint: string;
  requests: number;
  /** Answers that ended in an error, by error code. */
  errors: Record<string, number>;
}

export interface AgentCallMismatch {
  tool: string;
  /** The schema rule that was broken, or why the call was not checked. */
  keyword: string;
  count: number;
}

export interface AgentEndpointsStatus {
  since: string;
  model_names: string[];
  endpoints: AgentEndpointCounts[];
  mismatches: AgentCallMismatch[];
  /** `read` and `reused` are null when nothing was measured: never shown as 0. */
  prompt_tokens: { total: number; read: number | null; reused: number | null };
}
