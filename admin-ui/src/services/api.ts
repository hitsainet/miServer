/**
 * @fileoverview API client services for miServer admin UI.
 *
 * This module provides typed API clients for all miServer management endpoints:
 * - Model management (download, load, unload)
 * - SAE management (download, attach, detach)
 * - Feature steering control
 * - Monitoring configuration
 * - Profile management
 * - Server status
 *
 * All API calls use a consistent error handling pattern via the {@link ApiError} class.
 *
 * @module services/api
 */

import type {
  ApiResponse,
  ModelInfo,
  ModelDownloadRequest,
  ModelPreviewResponse,
  GpuSelection,
  ContextCeiling,
  SAEInfo,
  SAEListResponse,
  DownloadSAERequest,
  PreviewSAERequest,
  PreviewSAEResponse,
  AttachSAERequest,
  AttachmentStatusSet,
  AttachSetItem,
  AttachSetResponse,
  SteeringState,
  SteeringTarget,
  SetSteeringRequest,
  BatchSteeringRequest,
  MonitoringConfig,
  ConfigureMonitoringRequest,
  MonitoringHistory,
  StatisticsResponse,
  TopFeaturesResponse,
  Profile,
  CreateProfileRequest,
  UpdateProfileRequest,
  SaveCurrentProfileRequest,
  ProfileListResponse,
  ActivateProfileResponse,
  ProfileExport,
  ServerStatus,
  WeightsStatus,
  AdapterStatus,
} from '@/types';
import type {
  ClusterDefinitionV1,
  ClusterImportItem,
  ClusterImportResult,
  ClusterListResponse,
  HubDefinitionRef,
  HubRepoInfo,
} from '@/types/clusters';
import type { AgentEndpointsStatus } from '@/types/agentEndpoints';
import type { HfTokenStatus, HfTokenTestResult } from '@/types/settings';
import type {
  RuleSetDetail,
  RuleSetEvaluateBody,
  RuleSetEvaluation,
  RuleSetSummary,
  RuleSetValidation,
  RuleSignalAttachment,
} from '@/types/ruleSet';
import type {
  ProbeSessionDetail,
  ProbeSessionRow,
  ProbeTranscriptTurn,
  SessionDeleteResult,
  SessionListFilters,
} from '@/types/probeSession';
import type {
  ProbeCapacity,
  ProbeLimitRecommendation,
  ProbeLimitsBody,
} from '@/types/probeCapacity';
import type { Approval, ApprovalBatchKind, ApprovalBatchResult, ApprovalListing } from '@/types/approvals';
import type {
  EnvironmentHistory,
  EnvironmentListing,
  EnvironmentRow,
} from '@/types/environment';


/** Base URL for all API requests */
const API_BASE = '/api';

/**
 * Custom error class for API-related errors.
 *
 * Provides structured error information including error codes and optional details
 * for better error handling and user feedback.
 *
 * @extends Error
 *
 * @example
 * ```typescript
 * try {
 *   await modelApi.load(123);
 * } catch (error) {
 *   if (error instanceof ApiError) {
 *     console.error(`Error ${error.code}: ${error.message}`);
 *     if (error.details) {
 *       console.error('Details:', error.details);
 *     }
 *   }
 * }
 * ```
 */
export class ApiError extends Error {
  /** Error code from the API (e.g., 'MODEL_NOT_FOUND', 'INSUFFICIENT_MEMORY') */
  code: string;
  /** Additional error details from the API response */
  details?: Record<string, unknown>;
  /** HTTP status of the response, when the error came from one (e.g. 404 for an unserved route) */
  status?: number;

  /**
   * Creates a new ApiError instance.
   *
   * @param code - Error code identifier
   * @param message - Human-readable error message
   * @param details - Optional additional error details
   * @param status - Optional HTTP status of the response
   */
  constructor(code: string, message: string, details?: Record<string, unknown>, status?: number) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.details = details;
    this.status = status;
  }
}

/**
 * Makes an HTTP request to the API and handles the response.
 *
 * This is the core request function used by all API methods. It:
 * - Prepends the API base URL to endpoints
 * - Sets JSON content-type headers
 * - Parses the response and extracts data
 * - Throws {@link ApiError} for unsuccessful responses
 *
 * @template T - The expected type of the response data
 * @param endpoint - API endpoint path (e.g., '/models')
 * @param options - Fetch options (method, body, headers, etc.)
 * @returns Promise resolving to the response data
 * @throws {ApiError} When the API returns an error response
 *
 * Exported so sibling service modules (e.g. services/circuits.ts) reuse the
 * SAME envelope unwrapping and ApiError semantics instead of duplicating them.
 */
export async function request<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const headers: HeadersInit = {
    'Content-Type': 'application/json',
    ...options.headers,
  };

  const response = await fetch(url, { ...options, headers });
  return readEnvelope<T>(
    { status: response.status, statusText: response.statusText, contentType: response.headers.get('content-type') ?? '' },
    () => response.json()
  );
}

/** An answer's status line and type, read the same way from a `fetch` response and from an `XMLHttpRequest`. */
interface AnswerHead {
  status: number;
  statusText: string;
  contentType: string;
}

/**
 * The management envelope's unwrapping, shared by {@link request} and {@link requestUpload}: the data on success,
 * otherwise an {@link ApiError} carrying the code, message, details and status miServer sent.
 */
async function readEnvelope<T>(answer: AnswerHead, readJson: () => Promise<unknown>): Promise<T> {
  // Check content type before attempting JSON parse — nginx error pages are HTML
  if (!answer.contentType.includes('application/json')) {
    throw new ApiError(
      'SERVER_ERROR',
      `Server returned ${answer.status} ${answer.statusText || 'error'}`,
      undefined,
      answer.status
    );
  }
  const response = { status: answer.status };

  let data: ApiResponse<T>;
  try {
    data = (await readJson()) as ApiResponse<T>;
  } catch {
    throw new ApiError(
      'PARSE_ERROR',
      `Invalid response from server (status ${response.status})`,
      undefined,
      response.status
    );
  }

  // 422s come in two shapes: the management envelope ({success:false,
  // error:{...}} — e.g. the cluster activation gate, intensity-range
  // rejections) and FastAPI's request-validation {detail:[...]}. Check the
  // envelope FIRST — assuming the FastAPI shape used to reduce every server
  // gate message to a bare "Validation error" (review find).
  if (response.status === 422) {
    const envelope = data as unknown as {
      success?: boolean;
      error?: { code?: string; message?: string; details?: unknown };
    };
    if (envelope?.error?.message) {
      throw new ApiError(
        envelope.error.code ?? 'VALIDATION_ERROR',
        envelope.error.message,
        envelope.error.details as Record<string, unknown> | undefined,
        response.status
      );
    }
    const detail = (data as unknown as { detail: Array<{ msg: string }> | string })?.detail;
    const message = Array.isArray(detail)
      ? detail.map((d) => d.msg).join('; ')
      : typeof detail === 'string'
        ? detail
        : 'Validation error';
    throw new ApiError('VALIDATION_ERROR', message, undefined, response.status);
  }

  if (!data.success || data.error) {
    throw new ApiError(
      data.error?.code ?? 'UNKNOWN_ERROR',
      data.error?.message ?? 'An unknown error occurred',
      data.error?.details,
      response.status
    );
  }

  return data.data as T;
}

/** Options of {@link requestUpload}: the body is a file, sent as it is. */
export interface UploadOptions {
  method: 'PUT' | 'POST';
  body: Blob;
  headers?: Record<string, string>;
  /** Called as the body leaves the browser: bytes sent so far, and the body's size. */
  onProgress?: (sent: number, total: number) => void;
}

/**
 * 055 debt (2026-12-28): `request` for a file body whose upload progress the caller shows. `fetch` reports no upload
 * progress, so this sends through `XMLHttpRequest`, whose `upload.onprogress` does; the browser still streams the
 * file from disk (it is never read into memory here). The answer is unwrapped exactly as `request` unwraps it. A
 * lost connection is `ApiError('NETWORK_ERROR')`. Registered as a wrapper in the UI call index
 * (`scripts/parity/ui-call-index.mjs`), so each call of it is indexed as a route.
 */
export function requestUpload<T>(endpoint: string, options: UploadOptions): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const xhr = new XMLHttpRequest();
  xhr.open(options.method, url);
  for (const [name, value] of Object.entries(options.headers ?? {})) xhr.setRequestHeader(name, value);
  xhr.upload.onprogress = (event) => {
    options.onProgress?.(event.loaded, event.lengthComputable ? event.total : options.body.size);
  };
  const answered = xhrAnswer(xhr);
  xhr.send(options.body);
  return answered.then(({ head, text }) => readEnvelope<T>(head, async () => JSON.parse(text)));
}

/**
 * The answer of a sent `XMLHttpRequest`, or the refusal for a lost or cancelled one. Kept outside
 * {@link requestUpload}: the call index resolves every call made inside a wrapper's body as a call of that wrapper,
 * and the promise's own `resolve`/`reject` are not routes.
 */
function xhrAnswer(xhr: XMLHttpRequest): Promise<{ head: AnswerHead; text: string }> {
  return new Promise((resolve, reject) => {
    xhr.onload = () =>
      resolve({
        head: { status: xhr.status, statusText: xhr.statusText, contentType: xhr.getResponseHeader('content-type') ?? '' },
        text: xhr.responseText,
      });
    xhr.onerror = () =>
      reject(new ApiError('NETWORK_ERROR', 'The upload stopped: the connection to miServer was lost', undefined, 0));
    xhr.onabort = () => reject(new ApiError('ABORTED', 'The upload was cancelled', undefined, 0));
  });
}

/**
 * ENH-014 PW1: a route whose answer is NOT the envelope (the health routes answer the model itself, the `/v1` plane
 * the OpenAI shape). `url` is the full server-relative path. A non-2xx answer throws `ApiError` with the code and
 * message miServer sent, read from whichever shape it used: the envelope's `error`, OpenAI's `error`, or FastAPI's
 * `detail`.
 */
export async function requestJson<T>(url: string, init: RequestInit = {}): Promise<T> {
  // A multipart body (`FormData`, the batch-file upload) must not be labelled JSON: the browser writes its own
  // `multipart/form-data` type with the boundary.
  const typed: Record<string, string> = init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' };
  const response = await fetch(url, { ...init, headers: { ...typed, ...init.headers } });
  const contentType = response.headers.get('content-type') ?? '';
  const body: unknown = contentType.includes('application/json') ? await response.json() : null;
  if (!response.ok) {
    const b = (body ?? {}) as { error?: { code?: string | null; message?: string; type?: string; details?: Record<string, unknown> }; detail?: unknown };
    const message = b.error?.message ?? (typeof b.detail === 'string' ? b.detail : `Server returned ${response.status}`);
    throw new ApiError(b.error?.code ?? b.error?.type ?? 'SERVER_ERROR', message, b.error?.details, response.status);
  }
  return body as T;
}

/**
 * `request`, keeping the pagination `meta` (039 FR-39.15): a paginated list answers
 * `{success, data, meta: {next, limit}}` and `request` returns `data` alone.
 */
export async function requestPage<T>(endpoint: string): Promise<Page<T>> {
  const url = `${API_BASE}${endpoint}`;
  const response = await fetch(url, { headers: { 'Content-Type': 'application/json' } });
  const contentType = response.headers.get('content-type') ?? '';
  if (!contentType.includes('application/json')) {
    throw new ApiError('SERVER_ERROR', `Server returned ${response.status}`, undefined,
      response.status);
  }
  const body = (await response.json()) as ApiResponse<T[]> & { meta?: { next: string | null } };
  if (!body.success || body.error) {
    throw new ApiError(body.error?.code ?? 'UNKNOWN_ERROR',
      body.error?.message ?? 'An unknown error occurred', body.error?.details, response.status);
  }
  return { data: (body.data ?? []) as T[], next: body.meta?.next ?? null };
}

/**
 * Model management API client.
 *
 * Provides methods for downloading, loading, and managing LLM models
 * from HuggingFace. Supports quantization and memory estimation.
 *
 * @example
 * ```typescript
 * // List all downloaded models
 * const models = await modelApi.list();
 *
 * // Download a new model with quantization
 * const model = await modelApi.download({
 *   repo_id: 'google/gemma-2-2b',
 *   quantization: 'Q4',
 * });
 *
 * // Load a model into GPU memory
 * await modelApi.load(model.id);
 * ```
 */
import type {
  Probe,
  ProbeImportResult,
  ProbeEvent,
  ProbeHubDefinition,
  ProbeHubRepo,
  ProbeParityReport,
  ProbeStatus,
  BehaviourArmResult,
  BehaviourSummary,
  Page,
} from '@/types/probe';
import type {
  SensingConfigResult,
  SensingEvent,
  SensingEventList,
  SensingStatus,
  SensingToggleResult,
} from '@/types/sensing';
import type {
  CircuitSensingEvent,
  CircuitSensingEventList,
  CircuitSensingStatus,
  CircuitSensingToggleResult,
} from '@/types/circuitSensing';

/** A GPU UUID as nvidia-smi prints it (`GPU-...`), which a load sends as `gpu_uuid`. */
export function isGpuUuid(selection: unknown): selection is string {
  return typeof selection === 'string' && /^GPU-/i.test(selection.trim());
}

export const modelApi = {
  /**
   * Lists all downloaded models.
   * @returns Promise resolving to array of model information
   */
  list: () => request<ModelInfo[]>('/models'),

  /**
   * Gets detailed information about a specific model.
   * @param id - Model ID
   * @returns Promise resolving to model information
   */
  get: (id: number) => request<ModelInfo>(`/models/${id}`),

  /** Per-model probe limits: measured capacity, configured, effective and implied limits. */
  probeCapacity: (id: number) => request<ProbeCapacity>(`/models/${id}/probe-capacity`),

  /** Feature 39: the model's explained recommendation and the digest an approval must send. */
  probeLimitRecommendation: (id: number) =>
    request<ProbeLimitRecommendation>(`/models/${id}/probe-limits/recommendation`),

  /** Set this model's probe limits (`null` = the global default). */
  setProbeLimits: (id: number, body: ProbeLimitsBody) =>
    request<ProbeCapacity>(`/models/${id}/probe-limits`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),

  /** ⚠ GPU work: measure the RESIDENT model's step time and dense probe cost on its card(s). */
  measureProbeCapacity: (id: number) =>
    request<ProbeCapacity>(`/models/${id}/probe-capacity/measure`, { method: 'POST' }),

  /**
   * Initiates download of a model from HuggingFace.
   * Progress updates are sent via WebSocket.
   * @param req - Download request with repo_id and quantization options
   * @returns Promise resolving to the created model record
   */
  download: (req: ModelDownloadRequest) =>
    request<ModelInfo>('/models', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /**
   * Previews model information without downloading.
   * Fetches metadata like parameter count and memory requirements.
   * @param repo_id - HuggingFace repository ID (e.g., 'google/gemma-2-2b')
   * @returns Promise resolving to model preview information
   */
  preview: (repo_id: string, hf_token?: string, revision?: string) =>
    request<ModelPreviewResponse>('/models/preview', {
      method: 'POST',
      body: JSON.stringify({
        repo_id,
        ...(hf_token ? { hf_token } : {}),
        ...(revision ? { revision } : {}),
      }),
    }),

  /**
   * Loads a downloaded model into GPU memory.
   * Only one model can be loaded at a time.
   * @param id - Model ID to load
   * @param gpu - 'auto', 'all', a CUDA index, or a GPU UUID (sent as `gpu_uuid`).
   *   A named card without room is refused by the backend, never swapped for another.
   * @param contextCeiling - GGUF, this load only: tokens or 'max'. Omitted, the
   *   model's own ceiling applies, else the server's GGUF_CONTEXT_LENGTH.
   * @returns Promise resolving to updated model information
   */
  load: (id: number, gpu: GpuSelection = 'auto', contextCeiling?: number | 'max') =>
    request<ModelInfo>(`/models/${id}/load`, {
      method: 'POST',
      body: JSON.stringify({
        // G4 (2026-12-19): a card named by UUID goes as `gpu_uuid`, checked by the backend
        // against the live cards (422 GPU_UUID_UNKNOWN); 'auto', 'all' and an index stay `gpu`.
        ...(isGpuUuid(gpu) ? { gpu_uuid: gpu } : { gpu }),
        ...(contextCeiling !== undefined ? { context_ceiling: contextCeiling } : {}),
      }),
    }),

  /**
   * Sets a GGUF model's context ceiling for every later load: tokens, 'max', or
   * null for the server's GGUF_CONTEXT_LENGTH. The loaded window changes at the
   * model's next load.
   */
  setContextCeiling: (id: number, contextCeiling: ContextCeiling) =>
    request<ModelInfo>(`/models/${id}/context-ceiling`, {
      method: 'PUT',
      body: JSON.stringify({ context_ceiling: contextCeiling }),
    }),

  /**
   * Unloads the currently loaded model from GPU memory.
   * @param id - Model ID to unload
   * @returns Promise resolving when unload is complete
   */
  unload: (id: number) =>
    request<void>(`/models/${id}/unload`, {
      method: 'POST',
    }),

  /**
   * Deletes a model from local storage.
   * Model must not be currently loaded.
   * @param id - Model ID to delete
   * @returns Promise resolving when deletion is complete
   */
  delete: (id: number) =>
    request<void>(`/models/${id}`, {
      method: 'DELETE',
    }),

  /**
   * Cancels an in-progress model download.
   * @param id - Model ID with active download
   * @returns Promise resolving when cancellation is processed
   */
  cancelDownload: (id: number) =>
    request<void>(`/models/${id}/cancel`, {
      method: 'POST',
    }),

  /**
   * Locks a loaded model for steering (prevents auto-unload).
   * @param id - Model ID to lock
   * @returns Promise resolving to updated model information
   */
  lock: (id: number) =>
    request<ModelInfo>(`/models/${id}/lock`, {
      method: 'POST',
    }),

  /**
   * Unlocks a model to allow auto-unload by inference requests.
   * @param id - Model ID to unlock
   * @returns Promise resolving to updated model information
   */
  unlock: (id: number) =>
    request<ModelInfo>(`/models/${id}/unlock`, {
      method: 'POST',
    }),
};

/**
 * SAE (Sparse Autoencoder) management API client.
 *
 * Provides methods for downloading SAEs from HuggingFace and
 * attaching them to loaded models for feature steering.
 *
 * @example
 * ```typescript
 * // Download an SAE
 * const sae = await saeApi.download({
 *   repo_id: 'google/gemma-scope-2b-pt-res',
 *   model_id: 1,
 *   layer: 12,
 * });
 *
 * // Attach SAE to enable steering
 * await saeApi.attach({ sae_id: sae.id });
 * ```
 */
export const saeApi = {
  /**
   * Lists all downloaded SAEs with attachment status.
   * @returns Promise resolving to SAE list response with attachment info
   */
  list: async (): Promise<SAEInfo[]> => {
    const response = await request<SAEListResponse>('/saes');
    return response.saes;
  },

  /**
   * Lists all SAEs with full response including attachment status.
   * @returns Promise resolving to full SAE list response
   */
  listWithAttachment: () => request<SAEListResponse>('/saes'),

  /**
   * Gets detailed information about a specific SAE.
   * @param id - SAE ID
   * @returns Promise resolving to SAE information
   */
  get: (id: string) => request<SAEInfo>(`/saes/${id}`),

  /**
   * Initiates download of an SAE from HuggingFace.
   * @param req - Download request with repository_id and optional revision
   * @returns Promise resolving to the download response
   */
  download: (req: DownloadSAERequest) =>
    request<{ sae_id: string; status: string; message: string }>('/saes/download', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /**
   * Previews an SAE repository to list available files without downloading.
   * @param req - Preview request with repository_id and optional revision
   * @returns Promise resolving to repository preview with file listing
   */
  preview: (req: PreviewSAERequest) =>
    request<PreviewSAEResponse>('/saes/preview', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /**
   * Attaches an SAE to the currently loaded model.
   * Enables feature steering and monitoring capabilities.
   * Only one SAE can be attached at a time.
   * @param req - Attach request with SAE ID and layer
   * @returns Promise resolving to attach response
   */
  attach: (req: AttachSAERequest) =>
    request<{ status: string; sae_id: string; layer: number; memory_usage_mb: number; warnings: string[] }>(
      `/saes/${req.sae_id}/attach`,
      {
        method: 'POST',
        body: JSON.stringify({ layer: req.layer }),
      }
    ),

  /**
   * Gets the plural (multi-SAE) attachment status across all attached
   * (sae_id, layer) entries — Feature 12 circuit serving.
   * @returns Promise resolving to the attachment set status
   */
  attachments: () => request<AttachmentStatusSet>('/saes/attachments'),

  /**
   * Attaches a set of SAEs at once for cross-layer circuit serving.
   * Loads only the referenced SAEs (fp16) and installs one hook per
   * (sae_id, layer). Idempotent per key.
   * @param saes - list of {sae_id, layer} pairs (1–16)
   * @returns Promise resolving to the attach-set response
   */
  attachSet: (saes: AttachSetItem[]) =>
    request<AttachSetResponse>('/saes/attach-set', {
      method: 'POST',
      body: JSON.stringify({ saes }),
    }),

  /**
   * Detaches the currently attached SAE.
   * Disables feature steering until another SAE is attached.
   * @param saeId - SAE ID to detach
   * @returns Promise resolving when detachment is complete
   */
  detach: (saeId?: string) =>
    request<{ status: string; sae_id: string; memory_freed_mb: number }>(
      `/saes/${saeId}/detach`,
      {
        method: 'POST',
      }
    ),

  /**
   * Deletes an SAE from local storage.
   * SAE must not be currently attached.
   * @param id - SAE ID to delete
   * @returns Promise resolving when deletion is complete
   */
  delete: (id: string) =>
    request<{ status: string; sae_id: string; freed_disk_mb: number }>(`/saes/${id}`, {
      method: 'DELETE',
    }),

  /**
   * Cancels an in-progress SAE download.
   * @param id - SAE ID with active download
   * @returns Promise resolving when cancellation is processed
   */
  cancelDownload: (id: string) =>
    request<void>(`/saes/${id}/cancel`, {
      method: 'POST',
    }),
};

/**
 * Feature steering API client.
 *
 * Provides methods for controlling SAE feature activation strengths
 * to influence model behavior during inference.
 *
 * @example
 * ```typescript
 * // Set a single feature strength
 * await steeringApi.set({ feature_index: 1234, strength: 5.0 });
 *
 * // Set multiple features at once
 * await steeringApi.batch({
 *   features: [
 *     { feature_index: 1234, strength: 5.0 },
 *     { feature_index: 892, strength: -2.0 },
 *   ],
 * });
 *
 * // Enable steering to apply changes
 * await steeringApi.enable();
 * ```
 */
/**
 * Transforms backend steering response to frontend SteeringState format.
 * Backend returns: { enabled: bool, values: { feature_idx: strength } }
 * Frontend expects: { enabled: bool, sae_id: number|null, features: FeatureSteering[] }
 */
interface BackendSteeringResponse {
  enabled: boolean;
  values: Record<string, number>;
  /** DEF-8 (miServer contract v1.36): the attached SAE the values belong to; absent from an older miServer. */
  sae_id?: string | null;
  layer?: number | null;
}

/** DEF-8: the body fields naming the target SAE (nothing when the target is the default, the first attached). */
function targetBody(target?: SteeringTarget): Record<string, string | number> {
  return target ? { sae_id: target.sae_id, layer: target.layer } : {};
}

/** DEF-8: the query naming the target SAE, '' for the default; the routes' paths keep their own `?`. */
export function targetQuery(target?: SteeringTarget): string {
  return target ? new URLSearchParams({ sae_id: target.sae_id, layer: String(target.layer) }).toString() : '';
}

function transformSteeringResponse(response: BackendSteeringResponse): SteeringState {
  const features = Object.entries(response.values).map(([index, strength]) => ({
    index: parseInt(index, 10),
    strength,
  }));
  return {
    enabled: response.enabled,
    sae_id: response.sae_id ?? null,
    layer: response.layer ?? null,
    features,
  };
}

export const steeringApi = {
  /**
   * Gets the current steering state including all active features.
   * @returns Promise resolving to current steering configuration
   */
  getState: async (target?: SteeringTarget): Promise<SteeringState> => {
    const response = await request<BackendSteeringResponse>(`/saes/steering?${targetQuery(target)}`);
    return transformSteeringResponse(response);
  },

  /**
   * Sets the strength for a single feature.
   * Positive values amplify the feature, negative values suppress it.
   * @param req - Request with feature index and strength value
   * @returns Promise resolving to updated steering state
   */
  set: async (req: SetSteeringRequest, target?: SteeringTarget): Promise<SteeringState> => {
    // Transform frontend format { feature_index, strength }
    // to backend format { feature_idx, value }
    const response = await request<BackendSteeringResponse>('/saes/steering', {
      method: 'POST',
      body: JSON.stringify({
        feature_idx: req.feature_index,
        value: req.strength,
        ...targetBody(target),
      }),
    });
    return transformSteeringResponse(response);
  },

  /**
   * Sets strengths for multiple features in a single request.
   * More efficient than multiple individual set calls.
   * @param req - Request with array of feature/strength pairs
   * @returns Promise resolving to updated steering state
   */
  batch: async (req: BatchSteeringRequest, target?: SteeringTarget): Promise<SteeringState> => {
    // Transform frontend format { features: [{ index, strength }] }
    // to backend format { steering: { index: strength } }
    const steering: Record<number, number> = {};
    for (const feature of req.features) {
      steering[feature.index] = feature.strength;
    }
    const response = await request<BackendSteeringResponse>('/saes/steering/batch', {
      method: 'POST',
      body: JSON.stringify({ steering, ...targetBody(target) }),
    });
    return transformSteeringResponse(response);
  },

  /**
   * Removes a feature from steering (resets to neutral).
   * @param featureIndex - Index of the feature to remove
   * @returns Promise resolving to updated steering state
   */
  remove: async (featureIndex: number, target?: SteeringTarget): Promise<SteeringState> => {
    const response = await request<BackendSteeringResponse>(`/saes/steering/${featureIndex}?${targetQuery(target)}`, {
      method: 'DELETE',
    });
    return transformSteeringResponse(response);
  },

  /**
   * Clears all steering values (resets all features to neutral).
   * @returns Promise resolving to updated steering state
   */
  clear: async (target?: SteeringTarget): Promise<SteeringState> => {
    const response = await request<BackendSteeringResponse>(`/saes/steering?${targetQuery(target)}`, {
      method: 'DELETE',
    });
    return transformSteeringResponse(response);
  },

  /**
   * Enables steering to apply configured feature strengths.
   * Steering is applied to all subsequent inference requests.
   * @returns Promise resolving to updated steering state
   */
  enable: async (target?: SteeringTarget): Promise<SteeringState> => {
    const response = await request<BackendSteeringResponse>(`/saes/steering/enable?${targetQuery(target)}`, {
      method: 'POST',
    });
    return transformSteeringResponse(response);
  },

  /**
   * Disables steering without clearing configuration.
   * Feature strengths are preserved but not applied.
   * @returns Promise resolving to updated steering state
   */
  disable: async (target?: SteeringTarget): Promise<SteeringState> => {
    const response = await request<BackendSteeringResponse>(`/saes/steering/disable?${targetQuery(target)}`, {
      method: 'POST',
    });
    return transformSteeringResponse(response);
  },
};

/**
 * Feature monitoring API client.
 *
 * Provides methods for configuring and controlling real-time
 * observation of feature activations during inference.
 *
 * @example
 * ```typescript
 * // Configure which features to monitor
 * await monitoringApi.configure({
 *   feature_indices: [1234, 892, 2341],
 *   sample_rate: 1.0,
 * });
 *
 * // Enable monitoring
 * await monitoringApi.enable();
 *
 * // Get activation history
 * const history = await monitoringApi.getHistory(100);
 * ```
 */
export const monitoringApi = {
  /** GET /api/monitoring — current state (enabled, top_k, sae_attached, …) */
  getConfig: () => request<MonitoringConfig>('/monitoring'),

  /**
   * POST /api/monitoring/configure
   * Maps frontend ConfigureMonitoringRequest fields to the backend schema:
   *   top_k          → top_k
   *   features       → features   (backend field name; frontend may also pass feature_indices)
   *   history_size   → history_size
   *   enabled        → enabled
   */
  configure: (req: ConfigureMonitoringRequest) =>
    request<MonitoringConfig>('/monitoring/configure', {
      method: 'POST',
      // ENH-014 PW1 DEF-1: ONLY the fields the caller named. This filled every missing field with a default
      // (`enabled: true`, `features: null`, `history_size: 100`), so the top-K control turned monitoring on, dropped
      // the watched features and reset the history size, whatever the route did.
      body: JSON.stringify(Object.fromEntries(
        (['enabled', 'features', 'history_size', 'top_k'] as const)
          .filter((k) => req[k] !== undefined)
          .map((k) => [k, req[k]]),
      )),
    }),

  /** POST /api/monitoring/enable with enabled:true */
  enable: () =>
    request<MonitoringConfig>('/monitoring/enable', {
      method: 'POST',
      body: JSON.stringify({ enabled: true }),
    }),

  /** POST /api/monitoring/enable with enabled:false */
  disable: () =>
    request<MonitoringConfig>('/monitoring/enable', {
      method: 'POST',
      body: JSON.stringify({ enabled: false }),
    }),

  /**
   * GET /api/monitoring/history
   * @param limit   Max records (default 50)
   * @param requestId  Filter to a specific inference request
   */
  getHistory: (limit?: number, requestId?: string) => {
    const params = new URLSearchParams();
    if (limit) params.set('limit', String(limit));
    if (requestId) params.set('request_id', requestId);
    const qs = params.toString();
    return request<MonitoringHistory>(`/monitoring/history${qs ? `?${qs}` : ''}`);
  },

  /** DELETE /api/monitoring/history */
  clearHistory: () =>
    request<{ cleared: number; message: string }>('/monitoring/history', {
      method: 'DELETE',
    }),

  /**
   * GET /api/monitoring/statistics
   * Per-feature running stats (mean, std, min, max, active_ratio, count).
   * @param featureIndices  Comma-separated indices to filter; omit for all.
   */
  getStatistics: (featureIndices?: number[]) => {
    const qs = featureIndices?.length
      ? `?features=${featureIndices.join(',')}`
      : '';
    return request<StatisticsResponse>(`/monitoring/statistics${qs}`);
  },

  /** DELETE /api/monitoring/statistics — reset all running stats */
  resetStatistics: () =>
    request<{ cleared: number; message: string }>('/monitoring/statistics', {
      method: 'DELETE',
    }),

  /**
   * POST /api/monitoring/statistics/top
   * Get top-K features ranked by a metric.
   * @param k       Number of features (1–100, default 10)
   * @param metric  mean | max | active_ratio | count (default mean)
   */
  getTopFeatures: (k = 10, metric: 'mean' | 'max' | 'active_ratio' | 'count' = 'mean') =>
    request<TopFeaturesResponse>('/monitoring/statistics/top', {
      method: 'POST',
      body: JSON.stringify({ k, metric }),
    }),
};

/**
 * Profile management API client.
 *
 * Provides methods for saving, loading, and managing steering
 * configuration profiles. Supports import/export for miWorkbench compatibility.
 *
 * @example
 * ```typescript
 * // Create a new profile from current steering
 * const profile = await profileApi.create({
 *   name: 'yelling-demo',
 *   description: 'Makes model respond in caps',
 * });
 *
 * // Activate a profile (loads its steering config)
 * await profileApi.activate(profile.id);
 *
 * // Export for miWorkbench
 * const exported = await profileApi.export(profile.id);
 * ```
 */
export const profileApi = {
  /**
   * Lists all saved profiles.
   * @returns Promise resolving to array of profiles
   */
  list: async (): Promise<Profile[]> => (await request<ProfileListResponse>('/profiles')).profiles,

  /**
   * Gets detailed information about a specific profile.
   * @param id - Profile ID
   * @returns Promise resolving to profile information
   */
  get: (id: string) => request<Profile>(`/profiles/${id}`),

  /**
   * Creates a profile with an explicit steering map (`POST /api/profiles`).
   * @param req - name, description, and the steering map (feature index -> value)
   * @returns Promise resolving to the created profile
   */
  create: (req: CreateProfileRequest) =>
    request<Profile>('/profiles', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /**
   * Saves the attached SAE's live steering as a new profile (`POST /api/profiles/save-current`); the server
   * records the SAE and layer too.
   */
  saveCurrent: (req: SaveCurrentProfileRequest) =>
    request<Profile>('/profiles/save-current', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /**
   * Updates an existing profile.
   * @param id - Profile ID to update
   * @param req - Updated profile data
   * @returns Promise resolving to updated profile
   */
  update: (id: string, req: UpdateProfileRequest) =>
    // PATCH: the route is `@router.patch` (a PUT answered 405, so no edit ever saved; fixed in S-5).
    request<Profile>(`/profiles/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(req),
    }),

  /**
   * Deletes a profile.
   * @param id - Profile ID to delete
   * @returns Promise resolving when deletion is complete
   */
  delete: (id: string) =>
    request<void>(`/profiles/${id}`, {
      method: 'DELETE',
    }),

  /**
   * Activates a profile, loading its steering configuration.
   * Replaces current steering settings with profile values.
   * @param id - Profile ID to activate
   * @returns Promise resolving to the activation's outcome (not the profile)
   */
  activate: (id: string) =>
    // The route declares a request body (`ActivateProfileRequest`); a body-less POST is refused 422.
    request<ActivateProfileResponse>(`/profiles/${id}/activate`, {
      method: 'POST',
      body: JSON.stringify({ apply_steering: true }),
    }),

  /**
   * Deactivates a profile without clearing steering.
   * @param id - Profile ID to deactivate
   * @returns Promise resolving to deactivated profile
   */
  deactivate: (id: string) =>
    request<Profile>(`/profiles/${id}/deactivate`, {
      method: 'POST',
    }),

  /**
   * Exports a profile in miWorkbench-compatible format.
   * @param id - Profile ID to export
   * @returns Promise resolving to exportable profile data
   */
  export: (id: string) => request<ProfileExport>(`/profiles/${id}/export`),

  /**
   * Imports a profile from miWorkbench export format.
   * @param data - Exported profile data to import
   * @returns Promise resolving to the imported profile
   */
  import: (data: ProfileExport) =>
    request<Profile>('/profiles/import', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
};

/**
 * Server status API client.
 *
 * Provides methods for checking server health and status,
 * including loaded model and SAE information.
 *
 * @example
 * ```typescript
 * // Check server health
 * const health = await serverApi.health();
 * console.log(`Server status: ${health.status}`);
 *
 * // Get detailed status
 * const status = await serverApi.getStatus();
 * console.log(`Loaded model: ${status.loaded_model?.name}`);
 * ```
 */
export const serverApi = {
  /**
   * Gets detailed server status including loaded model and SAE.
   * @returns Promise resolving to server status information
   */
  getStatus: () => request<ServerStatus>('/status'),

  /**
   * Performs a basic health check.
   * @returns Promise resolving to health status
   */
  health: () => request<{ status: string }>('/health'),
};

/**
 * Attachable weights status (Features 31 and 33). Read-only: the browser holds no weights
 * token, so it can watch the weights and never change them.
 */
export const weightsApi = {
  /** `GET /api/weights/status` — attachment, barrier and `weights_state` (FR-31.16). */
  status: () => request<WeightsStatus>('/weights/status'),

  /** `GET /api/weights/adapter` — the applied adapter, if any (Feature 33, D-28). */
  adapter: () => request<AdapterStatus>('/weights/adapter'),

  /**
   * ENH-014 PW1 FR-22 (BRD D9): the three operator-token actions. The token is passed in for ONE request, sent as
   * `Authorization: Bearer <token>`, and never stored by this module (no storage, no store, no query cache).
   */
  loadAdapter: (token: string, path: string) =>
    request<Record<string, unknown>>('/weights/adapter/load', {
      method: 'POST', body: JSON.stringify({ path }), headers: { Authorization: `Bearer ${token}` },
    }),
  unloadAdapter: (token: string) =>
    request<Record<string, unknown>>('/weights/adapter/unload', {
      method: 'POST', headers: { Authorization: `Bearer ${token}` },
    }),
  clearStale: (token: string) =>
    request<Record<string, unknown>>('/weights/clear-stale', {
      method: 'POST', headers: { Authorization: `Bearer ${token}` },
    }),

  /**
   * Migration 050 (2026-12-23): the operator applies or removes a LoRA adapter with NO token. The browser is the
   * operator (no `X-miLLM-Agent`), so the action runs at once; an agent's call of the same route waits for approval.
   */
  applyAdapter: (path: string) =>
    request<Record<string, unknown>>('/adapter/apply', { method: 'POST', body: JSON.stringify({ path }) }),
  removeAdapter: () => request<Record<string, unknown>>('/adapter/remove', { method: 'POST' }),
};

/** ENH-014 PW1 FR-24: the circuit breakers (today the Hugging Face one). The health routes answer without the envelope. */
export interface CircuitBreakerStatus {
  name: string;
  state: 'closed' | 'open' | 'half_open' | string;
  failure_count: number;
  is_open: boolean;
}

export const breakerApi = {
  list: () => requestJson<CircuitBreakerStatus[]>('/api/health/circuits'),
  reset: (name: string) =>
    requestJson<CircuitBreakerStatus>(`/api/health/circuits/${encodeURIComponent(name)}/reset`, { method: 'POST' }),
};

/** ENH-014 PW1 FR-25: the Batch API's stored files (the OpenAI plane, `/v1`, answers in OpenAI's shapes). */
export interface BatchFile {
  id: string;
  object: 'file';
  bytes: number;
  created_at: number;
  expires_at: number;
  filename: string;
  purpose: 'batch' | 'batch_output' | string;
  status: string;
}

export const batchFilesApi = {
  list: () => requestJson<{ data: BatchFile[]; has_more: boolean }>('/v1/files?limit=100'),
  remove: (id: string) =>
    requestJson<{ id: string; object: 'file'; deleted: boolean }>(`/v1/files/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  /** Train S-7 (ENH014-PW0-R1 row 118): upload a JSON Lines batch input file (`POST /v1/files`, multipart, `purpose`
   *  `batch`, the only purpose miServer accepts). */
  upload: (file: File) => {
    const form = new FormData();
    form.append('purpose', 'batch');
    form.append('file', file);
    return requestJson<BatchFile>('/v1/files', { method: 'POST', body: form });
  },
};

/** Train S-7 (ENH014-PW0-R1 rows 112, 113): the Batch API's batches (`/v1/batches`, OpenAI's shapes). */
export interface Batch {
  id: string;
  object: 'batch';
  endpoint: string;
  input_file_id: string;
  completion_window: string;
  status: string;
  output_file_id: string | null;
  error_file_id: string | null;
  created_at: number;
  request_counts: { total: number; completed: number; failed: number };
}

/** The endpoints a batch line may name (miServer `SUPPORTED_ENDPOINTS`; a route not served is refused by name). */
export const BATCH_ENDPOINTS = ['/v1/chat/completions', '/v1/completions', '/v1/embeddings', '/api/probes/score'] as const;
/** The states miServer can move to `cancelling` (its FR-26.3.5 transition table); it refuses the rest. */
export const CANCELLABLE_BATCH = new Set(['validating', 'in_progress']);

export const batchesApi = {
  list: () => requestJson<{ data: Batch[]; has_more: boolean }>('/v1/batches?limit=20'),
  create: (inputFileId: string, endpoint: string) =>
    requestJson<Batch>('/v1/batches', {
      method: 'POST',
      body: JSON.stringify({ input_file_id: inputFileId, endpoint, completion_window: '24h' }),
    }),
  cancel: (id: string) =>
    requestJson<Batch>(`/v1/batches/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
};

/** D2 (2026-12-13): `GET /api/health/inference`'s window state. `no_model` and `not_stated` both omit `context_length`. */
export type ContextWindowState = 'stated' | 'no_model' | 'not_stated';
export interface InferenceBackendInfo {
  backend: string;
  description: string;
  context_length?: number;
  context_window?: ContextWindowState | string;
}
export const inferenceApi = {
  backendInfo: () => requestJson<InferenceBackendInfo>('/api/health/inference'),
};

/** UI7 (ENH015-MISERVER-UI7, rows 30-32): the operator's model lease. Only the grant carries `lease_id`. */
export interface LeaseGrant {
  model_id: number;
  model_name: string;
  holder: string;
  reason: string;
  expires_at: string;
  ttl_seconds: number;
  lease_id: string;
}
const leaseHeader = (leaseId: string) => ({ 'X-miLLM-Lease': leaseId });
export const leaseApi = {
  acquire: (modelId: number, holder: string, reason: string, ttlSeconds: number) =>
    request<LeaseGrant>(`/models/${modelId}/lease`, {
      method: 'POST',
      body: JSON.stringify({ holder, reason, ttl_seconds: ttlSeconds }),
    }),
  renew: (modelId: number, leaseId: string, ttlSeconds: number) =>
    request<Omit<LeaseGrant, 'lease_id'>>(`/models/${modelId}/lease/renew`, {
      method: 'POST',
      headers: leaseHeader(leaseId),
      body: JSON.stringify({ ttl_seconds: ttlSeconds }),
    }),
  release: (modelId: number, leaseId: string) =>
    request<Record<string, unknown>>(`/models/${modelId}/lease`, { method: 'DELETE', headers: leaseHeader(leaseId) }),
  /** Row 114: run a waiting batch under the caller's live lease (`POST /v1/batches/{id}/lease`). */
  handOverBatch: (batchId: string, leaseId: string) =>
    requestJson<Batch>(`/v1/batches/${encodeURIComponent(batchId)}/lease`, {
      method: 'POST',
      headers: leaseHeader(leaseId),
    }),
};

/** UI7 (rows 115-117): the request playground on the OpenAI-compatible plane, non-streaming. */
export type PlaygroundEndpoint = 'chat' | 'completions' | 'embeddings';
export const playgroundApi = {
  chat: (model: string, prompt: string, maxTokens: number, temperature: number) =>
    requestJson<{ choices: { message: { content: string | null } }[]; usage?: Record<string, number> }>(
      '/v1/chat/completions',
      {
        method: 'POST',
        body: JSON.stringify({ model, messages: [{ role: 'user', content: prompt }], max_tokens: maxTokens, temperature }),
      }),
  completions: (model: string, prompt: string, maxTokens: number, temperature: number) =>
    requestJson<{ choices: { text: string }[]; usage?: Record<string, number> }>('/v1/completions', {
      method: 'POST',
      body: JSON.stringify({ model, prompt, max_tokens: maxTokens, temperature }),
    }),
  embeddings: (model: string, input: string) =>
    requestJson<{ data: { embedding: number[] }[]; usage?: Record<string, number> }>('/v1/embeddings', {
      method: 'POST',
      body: JSON.stringify({ model, input }),
    }),
};

/**
 * Combined API client providing access to all miServer management endpoints.
 *
 * This is the main entry point for API interactions. It aggregates
 * all individual API clients into a single namespace.
 *
 * @example
 * ```typescript
 * import api from '@/services/api';
 *
 * // Access different API areas
 * const models = await api.models.list();
 * const status = await api.server.getStatus();
 * await api.steering.enable();
 * ```
 */

// ============================================================
// Cluster API (Feature 8)
// ============================================================

/**
 * API client for imported cluster definitions (Feature 8).
 * Import portable mistudio.cluster-definition/v1 documents, browse public
 * Hugging Face cluster packs (consume-only), activate clusters, and adjust
 * the lambda intensity dial.
 */
export const clusterApi = {
  /** Lists imported cluster profiles. */
  list: () => request<ClusterListResponse>('/clusters'),

  /**
   * Imports a definition or bundle (kind-keyed).
   * @param payload - Parsed definition/bundle JSON
   */
  import: (payload: unknown, opts?: { onConflict?: 'rename' | 'fail'; activate?: boolean }) => {
    const params = new URLSearchParams();
    if (opts?.onConflict) params.set('on_conflict', opts.onConflict);
    if (opts?.activate) params.set('activate', 'true');
    const qs = params.toString();
    return request<ClusterImportResult>(`/clusters/import${qs ? `?${qs}` : ''}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  /** Searches public Hub cluster packs (anonymous, tag-filtered). */
  hubSearch: (opts?: { q?: string; baseModel?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.q) params.set('q', opts.q);
    if (opts?.baseModel) params.set('base_model', opts.baseModel);
    if (opts?.limit) params.set('limit', String(opts.limit));
    const qs = params.toString();
    return request<HubRepoInfo[]>(`/clusters/hub/search${qs ? `?${qs}` : ''}`);
  },

  /** Lists a repo's definitions (manifest preferred). */
  hubDefinitions: (repoId: string) =>
    request<HubDefinitionRef[]>(`/clusters/hub/${repoId}/definitions`),

  /** Imports one definition file from a Hub repo. */
  hubImport: (req: { repo_id: string; filename: string; revision?: string; activate?: boolean }) =>
    request<ClusterImportItem>('/clusters/hub/import', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  /** Activates a cluster (hard compatibility gate server-side). */
  activate: (id: string) =>
    request<{ profile_id: string; applied_steering: boolean; feature_count: number }>(
      `/clusters/${id}/activate`,
      { method: 'POST' }
    ),

  /** Deactivates a cluster. */
  deactivate: (id: string) =>
    request<{ profile_id: string }>(`/clusters/${id}/deactivate`, { method: 'POST' }),

  /** Deletes a cluster (server deactivates + clears steering first if active). */
  delete: (id: string) =>
    request<{ profile_id: string; was_active: boolean }>(`/clusters/${id}`, {
      method: 'DELETE',
    }),

  /** Sets a cluster's lambda intensity (re-applies when active). */
  setIntensity: (id: string, intensity: number, reapply = true) =>
    request<{ profile_id: string; intensity: number; reapplied: boolean }>(
      `/clusters/${id}/intensity`,
      { method: 'PUT', body: JSON.stringify({ intensity, reapply }) }
    ),

  /**
   * Exports the lossless original definition. Raw artifact — served without
   * the ApiResponse envelope, so this bypasses request().
   */
  export: async (id: string): Promise<ClusterDefinitionV1> => {
    const response = await fetch(`${API_BASE}/clusters/${id}/export`);
    if (!response.ok) {
      throw new ApiError('EXPORT_FAILED', `Export failed (${response.status})`);
    }
    return (await response.json()) as ClusterDefinitionV1;
  },
};

export const probesApi = {
  /**
   * Every imported probe, optionally only the armed ones.
   *
   * ⚠ EVERY PAGE. `GET /api/probes` answers one page (200 by default) and `meta.next` (039 FR-39.15); this used to
   * read only the first, so past 200 probes the page's filters counted and showed a part of the catalogue as if it
   * were all of it (found 2026-12-29 with the type filter).
   */
  list: async (opts?: { armed?: boolean }): Promise<Probe[]> => {
    const all: Probe[] = [];
    let cursor: string | null = null;
    do {
      const params = new URLSearchParams();
      if (opts?.armed !== undefined) params.set('armed', String(opts.armed));
      if (cursor) params.set('cursor', cursor);
      const qs = params.toString();
      const page: Page<Probe> = await requestPage<Probe>(`/probes${qs ? `?${qs}` : ''}`);
      all.push(...page.data);
      cursor = page.next;
    } while (cursor);
    return all;
  },

  /** One probe, WITH its full definition. */
  get: (id: string) => request<Probe>(`/probes/${encodeURIComponent(id)}`),

  /** Runtime status: what is armed, and why anything armed is not scoring. */
  status: () => request<ProbeStatus>('/probes/status'),

  /** Import a definition. `on_conflict` is rename|fail — there is no `replace`. */
  import: (definition: Record<string, unknown>, onConflict: 'rename' | 'fail' = 'rename') =>
    request<ProbeImportResult>(`/probes/import?on_conflict=${onConflict}`, {
      method: 'POST',
      body: JSON.stringify(definition),
    }),

  /** Newest-first verdicts. ⚠ WITHOUT context text — use `eventDetail` for one. */
  events: (opts?: { probeId?: string; requestId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.probeId) params.set('probe_id', opts.probeId);
    if (opts?.requestId) params.set('request_id', opts.requestId);
    if (opts?.limit) params.set('limit', String(opts.limit));
    const qs = params.toString();
    return request<ProbeEvent[]>(`/probes/events${qs ? `?${qs}` : ''}`);
  },

  /**
   * One page of ONE probe's verdicts, newest first, with the cursor of the next (older) page.
   *
   * ⚠ `probeId` is required: this is the per-probe history (2026-10-29). A shared list of every
   * probe's newest results let nine armed probes push each other's history off the screen.
   */
  eventsPage: (opts: { probeId: string; limit?: number; cursor?: string | null }) => {
    const params = new URLSearchParams();
    params.set('probe_id', opts.probeId);
    if (opts.limit) params.set('limit', String(opts.limit));
    if (opts.cursor) params.set('cursor', opts.cursor);
    return requestPage<ProbeEvent>(`/probes/events?${params.toString()}`);
  },

  /** Event detail — the only path that carries context text. */
  eventDetail: (id: number) => request<ProbeEvent>(`/probes/events/${id}`),

  clearEvents: (probeId?: string) => {
    const qs = probeId ? `?probe_id=${encodeURIComponent(probeId)}` : '';
    return request<{ removed: number }>(`/probes/events${qs}`, { method: 'DELETE' });
  },

  /**
   * Arm a probe. Runs four gates server-side: limit → identity → evidence rung → parity.
   *
   * ⚠ `acknowledgeBelowRung2` is the OPERATOR's acknowledgement, not the one inside the
   * definition. A refusal comes back as an error whose `code` names the gate
   * (`PROBE_MODEL_MISMATCH`, `UNVALIDATED_PROBE`, `PROBE_PARITY_FAILED`, `PROBE_LIMIT`), so the UI
   * can tell "wrong model" from "needs your say-so".
   */
  arm: (
    id: string,
    opts?: { acknowledgeBelowRung2?: boolean; reason?: string; windows?: string[] }
  ) =>
    request<Probe>(`/probes/${encodeURIComponent(id)}/arm`, {
      method: 'POST',
      body: JSON.stringify({
        acknowledge_below_rung2: opts?.acknowledgeBelowRung2 ?? false,
        reason: opts?.reason ?? '',
        // ⚠ OMITTED, NOT `[]`, when the caller says nothing. The server reads `null` as "the
        // default set" and an explicit empty list as "the probe's own scope alone" — sending
        // `[]` here would silently arm every probe on one window.
        ...(opts?.windows ? { windows: opts.windows } : {}),
      }),
    }),

  /** Re-run parity WITHOUT arming — the case after a model reload. */
  checkParity: (id: string) =>
    request<ProbeParityReport>(`/probes/${encodeURIComponent(id)}/parity`, { method: 'POST' }),

  /** Repos tagged `mistudio-probe-definition` or `miworkbench-probe-definition`. Anonymous and read-only. */
  hubSearch: (opts?: { q?: string; baseModel?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.q) params.set('q', opts.q);
    if (opts?.baseModel) params.set('base_model', opts.baseModel);
    params.set('limit', String(opts?.limit ?? 30));
    return request<ProbeHubRepo[]>(`/probes/hub/search?${params.toString()}`);
  },

  /** One repo's definitions. `repoId` carries a slash, which the route's `:path` keeps whole. */
  hubDefinitions: (repoId: string, revision?: string) => {
    const qs = revision ? `?revision=${encodeURIComponent(revision)}` : '';
    return request<ProbeHubDefinition[]>(`/probes/hub/${repoId}/definitions${qs}`);
  },

  hubImport: (body: {
    repo_id: string;
    filename: string;
    revision?: string;
    on_conflict?: 'rename' | 'fail';
  }) =>
    request<Probe>('/probes/hub/import', {
      method: 'POST',
      body: JSON.stringify({ on_conflict: 'rename', ...body }),
    }),

  disarm: (id: string) =>
    request<Probe>(`/probes/${encodeURIComponent(id)}/disarm`, { method: 'POST' }),

  /** Feature 39: one page of behaviours (`key` is a prefix filter). */
  behaviours: (opts?: { key?: string; cursor?: string | null; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.key) params.set('key', opts.key);
    if (opts?.cursor) params.set('cursor', opts.cursor);
    if (opts?.limit) params.set('limit', String(opts.limit));
    const qs = params.toString();
    return requestPage<BehaviourSummary>(`/probes/behaviours${qs ? `?${qs}` : ''}`);
  },

  /** Feature 39: arm a behaviour's set ALL OR NOTHING, or dry-run it (arms nothing). */
  armBehaviour: (
    key: string,
    opts?: { dryRun?: boolean; acknowledgeBelowRung2?: boolean; reason?: string;
             version?: number | null; probeIds?: string[] }
  ) =>
    request<BehaviourArmResult>(`/probes/behaviours/${encodeURIComponent(key)}/arm`, {
      method: 'POST',
      body: JSON.stringify({
        acknowledge_below_rung2: opts?.acknowledgeBelowRung2 ?? false,
        reason: opts?.reason ?? '',
        dry_run: opts?.dryRun ?? false,
        // ⚠ ABSENT and `null` differ: `null` is the uncatalogued version.
        ...(opts && 'version' in opts ? { version: opts.version } : {}),
        ...(opts?.probeIds ? { probe_ids: opts.probeIds } : {}),
      }),
    }),

  /** Feature 39: disarm every armed probe of a behaviour. */
  disarmBehaviour: (key: string) =>
    request<{ disarmed: string[] }>(`/probes/behaviours/${encodeURIComponent(key)}/disarm`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  /** Delete a probe and its events. Refused by the server while armed. */
  remove: (id: string) =>
    request<{ deleted: string }>(`/probes/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  /**
   * 055 (ENH-019): upload a probe's `.safetensors` head (`PUT /api/probes/{id}/weights`).
   *
   * ⚠ THE FILE IS THE BODY, streamed by the browser from disk: never read into memory, never
   * base64, never multipart. `onProgress` reports the bytes sent (055 debt, 2026-12-28: through
   * {@link requestUpload}, since `fetch` reports no upload progress).
   */
  uploadWeights: (
    id: string,
    file: File,
    onProgress?: (sent: number, total: number) => void,
    /** 056 amendment 2026-12-28: `steer_parity` sends a steerable barrier's steer-parity sidecar instead. */
    which: 'weights' | 'steer_parity' = 'weights',
  ) =>
    requestUpload<Probe>(`/probes/${encodeURIComponent(id)}/weights${which === 'steer_parity' ? '?file=steer_parity' : ''}`, {
      method: 'PUT',
      body: file,
      headers: { 'Content-Type': 'application/octet-stream' },
      onProgress,
    }),

  /** Feature 36: sessions, most recently seen first. No text. */
  sessions: (filters?: SessionListFilters) => {
    const params = new URLSearchParams();
    if (filters?.since) params.set('since', filters.since);
    if (filters?.servedModel) params.set('served_model', filters.servedModel);
    if (filters?.behaviour) params.set('behaviour', filters.behaviour);
    if (filters?.firedOnly) params.set('fired_only', 'true');
    if (filters?.source) params.set('source', filters.source);
    params.set('limit', String(filters?.limit ?? 50));
    return request<ProbeSessionRow[]>(`/probes/sessions?${params.toString()}`);
  },

  /** One session and its timeline (turns × behaviours). No text. */
  session: (id: string) =>
    request<ProbeSessionDetail>(`/probes/sessions/${encodeURIComponent(id)}`),

  /** ⚠ The ONLY call that returns user text. Fetch on an explicit click, never on render. */
  sessionTranscript: (id: string) =>
    request<ProbeTranscriptTurn[]>(`/probes/sessions/${encodeURIComponent(id)}/transcript`),

  /** Delete a session, its turns and its text; its verdicts are kept unless `events=delete`. */
  deleteSession: (id: string, events: 'keep' | 'delete') =>
    request<SessionDeleteResult>(
      `/probes/sessions/${encodeURIComponent(id)}?events=${events}`,
      { method: 'DELETE' }
    ),
};

/**
 * Feature 39 S2: rule sets as data. Import and validate send the producer's document AS GIVEN
 * (the body is the document), so a published set imports byte for byte.
 */
export const ruleSetsApi = {
  list: (opts?: { behaviour?: string; cursor?: string | null; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.behaviour) params.set('behaviour', opts.behaviour);
    if (opts?.cursor) params.set('cursor', opts.cursor);
    if (opts?.limit) params.set('limit', String(opts.limit));
    const qs = params.toString();
    return requestPage<RuleSetSummary>(`/rule-sets${qs ? `?${qs}` : ''}`);
  },
  get: (id: string) => request<RuleSetDetail>(`/rule-sets/${encodeURIComponent(id)}`),
  importDocument: (documentText: string) =>
    request<RuleSetSummary>('/rule-sets/import', { method: 'POST', body: documentText }),
  /** ENH-014 PW1 FR-15: every import check, nothing written. `digest` and `origin` are sent when known. */
  validate: (documentText: string, opts?: { digest?: string; origin?: 'authored' | 'derived' }) => {
    const params = new URLSearchParams();
    if (opts?.digest) params.set('digest', opts.digest);
    if (opts?.origin) params.set('origin', opts.origin);
    const qs = params.toString();
    return request<RuleSetValidation>(`/rule-sets/validate${qs ? `?${qs}` : ''}`, {
      method: 'POST', body: documentText,
    });
  },
  /** ENH-014 PW1 FR-16: run a stored set on the caller's own text; nothing is written. */
  evaluate: (id: string, body: RuleSetEvaluateBody) =>
    request<RuleSetEvaluation>(`/rule-sets/${encodeURIComponent(id)}/evaluate`, {
      method: 'POST', body: JSON.stringify(body),
    }),
  remove: (id: string) =>
    request<{ id: string; deleted: boolean }>(`/rule-sets/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  attachment: (key: string) =>
    request<RuleSignalAttachment>(`/probes/behaviours/${encodeURIComponent(key)}/rule-signals`),
  setAttachment: (key: string, ruleSetIds: string[]) =>
    request<RuleSignalAttachment>(`/probes/behaviours/${encodeURIComponent(key)}/rule-signals`, {
      method: 'PUT', body: JSON.stringify({ rule_set_ids: ruleSetIds }),
    }),
  clearAttachment: (key: string) =>
    request<RuleSignalAttachment>(`/probes/behaviours/${encodeURIComponent(key)}/rule-signals`, {
      method: 'DELETE',
    }),
};

/**
 * ENH-014 PW1 FR-11, FR-12, FR-13: a behaviour's verdict definition, "Score text", and a probe's recalibration.
 * Shapes are kept loose (`Record<string, unknown>`) where the panel only shows what miServer sent.
 */
export interface BehaviourVerdictView {
  behaviour: string;
  attached: boolean;
  definition_sha256: string | null;
  serving: boolean;
  attach_report: Record<string, unknown> | null;
  attached_at: string | null;
  attached_by: string | null;
  history: { action: string; by: string | null; reason: string | null; at: string }[];
}

export interface ProbeScoreAnswer {
  model: Record<string, unknown>;
  probes: { probe_id: string; name: string; layer: number }[];
  skipped: { probe_id: string; code: string; reason: string }[];
  results: {
    index: number;
    n_tokens: number;
    verdicts: { probe_id: string; probe_name: string | null; window: string; score?: number | null;
      fired?: boolean | null; verdict?: boolean | null; outcome: string; reason: string | null }[];
    error: { code: string; message: string } | null;
  }[];
}

export const probeActionsApi = {
  verdict: (key: string) =>
    request<BehaviourVerdictView>(`/probes/behaviours/${encodeURIComponent(key)}/verdict`),
  setVerdict: (key: string, definition: unknown, reason?: string) =>
    request<BehaviourVerdictView>(`/probes/behaviours/${encodeURIComponent(key)}/verdict`, {
      method: 'PUT', body: JSON.stringify({ definition, ...(reason ? { reason } : {}) }),
    }),
  clearVerdict: (key: string, reason?: string) =>
    request<BehaviourVerdictView>(
      `/probes/behaviours/${encodeURIComponent(key)}/verdict${reason ? `?reason=${encodeURIComponent(reason)}` : ''}`,
      { method: 'DELETE' },
    ),
  /** Score ONE text with the loaded model; nothing is stored. Exactly one of `probeIds` or `behaviours`. */
  scoreText: (text: string, target: { probeIds?: string[]; behaviours?: string[] }) =>
    request<ProbeScoreAnswer>('/probes/score', {
      method: 'POST',
      body: JSON.stringify({
        inputs: [{ text }],
        ...(target.probeIds ? { probe_ids: target.probeIds } : { behaviours: target.behaviours }),
      }),
    }),
  /** Move a probe's bar from a recalibration document, as given (miServer refuses unknown keys). */
  recalibrate: (probeId: string, document: unknown) =>
    request<Record<string, unknown>>(`/probes/${encodeURIComponent(probeId)}/recalibrate`, {
      method: 'POST', body: JSON.stringify(document),
    }),
};

export const sensingApi = {
  /** Runtime status: armed cluster, threshold mode, overhead. */
  status: () => request<SensingStatus>('/sensing/status'),

  /** Newest-first events, optionally scoped to a cluster. */
  events: (opts?: { profileId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.profileId) params.set('profile_id', opts.profileId);
    if (opts?.limit) params.set('limit', String(opts.limit));
    const qs = params.toString();
    return request<SensingEventList>(`/sensing/events${qs ? `?${qs}` : ''}`);
  },

  /** Event detail — the only path that carries context text. */
  eventDetail: (id: number) => request<SensingEvent>(`/sensing/events/${id}`),

  /** Clears events (all, or one cluster's). */
  clearEvents: (profileId?: string) => {
    const qs = profileId ? `?profile_id=${encodeURIComponent(profileId)}` : '';
    return request<{ deleted: number }>(`/sensing/events${qs}`, { method: 'DELETE' });
  },

  /** Persists the per-cluster toggle and live-arms/disarms when active. */
  setEnabled: (profileId: string, enabled: boolean) =>
    request<SensingToggleResult>(
      `/sensing/${profileId}/${enabled ? 'enable' : 'disable'}`,
      { method: 'POST' }
    ),

  /** Runtime overrides (min_k quorum); null clears back to the default. */
  setConfig: (profileId: string, minK: number | null) =>
    request<SensingConfigResult>(`/sensing/${profileId}/config`, {
      method: 'PUT',
      body: JSON.stringify({ min_k: minK }),
    }),
};

/**
 * Circuit edge sensing (Feature 15) — observed up→down edge firings.
 *
 * Evidence phrasing (`edge_rung_language`) always arrives from the server;
 * this client never derives or re-phrases it.
 */
export const circuitSensingApi = {
  /** Runtime status: armed circuit, sensable/unsensable edges, overhead. */
  status: () => request<CircuitSensingStatus>('/circuit-sensing/status'),

  /** Newest-first events, optionally scoped to a circuit or a single edge. */
  events: (opts?: {
    circuitId?: string;
    edgeKey?: string;
    limit?: number;
    since?: string;
  }) => {
    const params = new URLSearchParams();
    if (opts?.circuitId) params.set('circuit_id', opts.circuitId);
    if (opts?.edgeKey) params.set('edge_key', opts.edgeKey);
    if (opts?.limit) params.set('limit', String(opts.limit));
    if (opts?.since) params.set('since', opts.since);
    const qs = params.toString();
    return request<CircuitSensingEventList>(
      `/circuit-sensing/events${qs ? `?${qs}` : ''}`
    );
  },

  /** Event detail — the only path that carries context text. */
  eventDetail: (id: number) =>
    request<CircuitSensingEvent>(`/circuit-sensing/events/${id}`),

  /** Clears events (all, or one circuit's). */
  clearEvents: (circuitId?: string) => {
    const qs = circuitId ? `?circuit_id=${encodeURIComponent(circuitId)}` : '';
    return request<{ deleted: number }>(`/circuit-sensing/events${qs}`, {
      method: 'DELETE',
    });
  },

  /** Persists the per-circuit toggle and live-arms/disarms when active. */
  setEnabled: (circuitId: string, enabled: boolean) =>
    request<CircuitSensingToggleResult>(
      `/circuit-sensing/${circuitId}/${enabled ? 'enable' : 'disable'}`,
      { method: 'POST' }
    ),
};

/**
 * Operator settings (Feature 34): the saved Hugging Face token. No call returns the token; the
 * status carries a masked form only.
 */
export const settingsApi = {
  /** `GET /api/settings/hf-token` */
  getHfToken: () => request<HfTokenStatus>('/settings/hf-token'),
  /** `PUT /api/settings/hf-token` — 409 `SETTINGS_KEY_MISSING` when the server has no key. */
  saveHfToken: (token: string) =>
    request<HfTokenStatus>('/settings/hf-token', {
      method: 'PUT',
      body: JSON.stringify({ token }),
    }),
  /** `DELETE /api/settings/hf-token` */
  clearHfToken: () => request<HfTokenStatus>('/settings/hf-token', { method: 'DELETE' }),
  /** `POST /api/settings/hf-token/test` — a typed token, or the active one when omitted. */
  testHfToken: (token?: string) =>
    request<HfTokenTestResult>('/settings/hf-token/test', {
      method: 'POST',
      body: JSON.stringify(token ? { token } : {}),
    }),
};

/**
 * Environment settings (Feature 35). Only the 30 runtime keys can be written; the server refuses
 * any other with 422 `SETTING_NOT_RUNTIME` and a bad value with 422 `SETTING_INVALID`. Secrets are
 * never returned.
 */
export const environmentApi = {
  /** `GET /api/environment` */
  list: () => request<EnvironmentListing>('/environment'),
  /** `PUT /api/environment/{key}` — save an override, with an optional reason for the history. */
  set: (key: string, value: unknown, reason?: string) =>
    request<EnvironmentRow>(`/environment/${encodeURIComponent(key)}`, {
      method: 'PUT',
      body: JSON.stringify(reason ? { value, reason } : { value }),
    }),
  /** `DELETE /api/environment/{key}` — use the environment's value again. */
  reset: (key: string, reason?: string) =>
    request<EnvironmentRow>(
      `/environment/${encodeURIComponent(key)}${reason ? `?reason=${encodeURIComponent(reason)}` : ''}`,
      { method: 'DELETE' }
    ),
  /** `GET /api/environment/history` — newest first. */
  history: (limit = 50) => request<EnvironmentHistory>(`/environment/history?limit=${limit}`),
};

/** What coding agents asked for since the server started (057). Read only. */
export const agentEndpointsApi = {
  /** `GET /api/agent-endpoints/status` */
  status: () => request<AgentEndpointsStatus>('/agent-endpoints/status'),
};

/**
 * The approval queue (ENH-008). ⚠ The admin UI is the OPERATOR: it never sends `X-miLLM-Agent`
 * (an agent header on approve or reject is refused 403 `approval_operator_only`).
 */
export const approvalsApi = {
  /** `GET /api/approvals?status=pending` — every waiting request. */
  waiting: () => request<ApprovalListing>('/approvals?status=pending&limit=500'),
  /** `GET /api/approvals?status=decided` — History, newest decision first. */
  history: (limit = 200, offset = 0) =>
    request<ApprovalListing>(`/approvals?status=decided&limit=${limit}&offset=${offset}`),
  /** `POST /api/approvals/{id}/approve` — runs the stored request once (202). */
  approve: (id: string) =>
    request<Approval>(`/approvals/${encodeURIComponent(id)}/approve`, { method: 'POST' }),
  /**
   * `POST /api/approvals/approve-batch` (ENH-006 D79/D81): every waiting request of ONE kind in
   * one request. The server refuses the whole batch (409 `approval_batch_refused`) if any id is
   * not a waiting request of that kind; otherwise each runs once and is reported in `results`.
   */
  approveBatch: (ids: string[], kind: ApprovalBatchKind) =>
    request<ApprovalBatchResult>('/approvals/approve-batch', {
      method: 'POST',
      body: JSON.stringify({ approval_ids: ids, kind }),
    }),
  /** `POST /api/approvals/{id}/reject` with the operator's reason. */
  reject: (id: string, reason: string) =>
    request<Approval>(`/approvals/${encodeURIComponent(id)}/reject`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    }),
};

export const api = {
  /** Model management operations */
  models: modelApi,
  /** SAE management operations */
  saes: saeApi,
  /** Feature steering operations */
  steering: steeringApi,
  /** Monitoring configuration operations */
  monitoring: monitoringApi,
  /** Profile management operations */
  profiles: profileApi,
  /** Imported cluster operations (Feature 8) */
  clusters: clusterApi,
  sensing: sensingApi,
  /** Circuit edge sensing operations (Feature 15) */
  circuitSensing: circuitSensingApi,
  /** Server status operations */
  server: serverApi,
  /** Operator settings (Feature 34) */
  settings: settingsApi,
  /** Environment settings (Feature 35) */
  environment: environmentApi,
  /** The approval queue (ENH-008) */
  approvals: approvalsApi,
};

export default api;
