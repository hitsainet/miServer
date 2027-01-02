// API Response wrapper
export interface ApiResponse<T> {
  success: boolean;
  data: T | null;
  error: ErrorDetails | null;
}

export interface ErrorDetails {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

// Model types
export type ModelStatus = 'ready' | 'loaded' | 'downloading' | 'loading' | 'error';
export type QuantizationType = 'FP32' | 'FP16' | 'Q8' | 'Q4' | 'Q2';
export type ModelSource = 'huggingface' | 'local';

export interface ModelInfo {
  id: number;
  name: string;
  repo_id: string;
  source: ModelSource;
  quantization: QuantizationType;
  params: string;
  disk_size_mb: number | null;
  estimated_memory_mb: number | null;
  local_path: string;
  status: ModelStatus;
  created_at: string;
  updated_at: string;
  locked?: boolean;
  // Extended properties (injected for loaded model)
  num_parameters?: number;
  memory_footprint?: number;
  device?: string;
  dtype?: string;
  architecture?: string;
  download_progress?: number;
  /** The exact GGUF quantization (Q5_K_M), when this model is a GGUF file. */
  gguf_label?: string | null;
  /** The pinned commit this model was downloaded from. */
  revision?: string | null;
  /** Card(s) the loaded model is on and what it used on each. Loaded model only. */
  placement?: ModelPlacement | null;
  /**
   * The live lease on this model (Feature 29): who pinned it, why, and until when.
   * Display only — the Admin UI takes no lease action (T-86), and no frontend type carries
   * the lease ID, which only the holder ever sees.
   */
  lease?: LeaseSummary | null;
  /**
   * GGUF: the most context this model is loaded with, in tokens. 0 = "max" (as large as fits,
   * up to what the model declares); null = the server's GGUF_CONTEXT_LENGTH.
   */
  context_ceiling?: number | null;
  /** The window the loaded model was actually created with. Loaded model only. */
  context_length?: number | null;
  /** GGUF: the key-value cache type the loaded context was created with (q8_0, f16). */
  kv_cache_type?: string | null;
  /** Whether the loaded instance answers /v1/embeddings. Loaded model only. */
  supports_embeddings?: boolean | null;
  /** GGUF: why the load got its cache type, embeddings and window. Loaded model only. */
  gguf_load?: GgufLoadDecisions | null;
}

/** A context ceiling as the API takes it: tokens, "max", or null for the server default. */
export type ContextCeiling = number | 'max' | null;

/** `gguf_load` on a loaded GGUF model's record. */
export interface GgufLoadDecisions {
  kv_cache_type: string;
  kv_cache_reason: string;
  embeddings: boolean;
  embeddings_reason: string;
  context: {
    ceiling: number | 'max';
    ceiling_source: 'request' | 'model' | 'server';
    declared: number | null;
    predicted_fit: number | null;
    started_at: number;
    loaded: number;
  };
}

/** A live model lease as every read reports it (`GET /api/models`, `/api/health/detailed`). */
export interface LeaseSummary {
  model_id: number;
  model_name: string;
  holder: string;
  reason: string;
  acquired_at: string;
  renewed_at: string | null;
  expires_at: string;
  ttl_seconds: number;
  seconds_remaining: number;
}

/**
 * Which GPU a load goes on: 'auto' (the card with the most free memory that
 * fits, split across the fewest cards when none does), 'all' (split across
 * every card), a CUDA index as a string ("1"), or a GPU UUID as nvidia-smi
 * prints it. A named card or 'all' without room is refused by the backend,
 * never swapped.
 */
export type GpuSelection = string;

export interface LoadModelRequest {
  gpu?: GpuSelection | null;
  /** GGUF, this load only: tokens or "max". Absent: the model's ceiling, else the server's. */
  context_ceiling?: number | 'max';
}

/** Where the loaded model lives, as the backend decided and measured it. */
export interface ModelPlacement {
  /**
   * 'single' = one card, 'shard' = split across GPUs (never the CPU for a
   * transformers model), 'cpu' = GGUF on the CPU. 'all' is what a server from
   * before 2026-09-14 reports for a split.
   */
  mode: 'single' | 'shard' | 'cpu' | 'all';
  reason: string;
  requested: number | string | null;
  required_mb: number;
  capacity_mb: number;
  devices: string[];
  gpu_indices: number[];
  memory_by_device_mb: Record<string, number>;
  /** A split's planned share on each card, in MB. Empty or absent for one card. */
  planned_mb_by_device?: Record<string, number>;
  /** What each card of a split could hold after its runtime reserve, in MB. */
  budget_mb_by_device?: Record<string, number>;
}

/** One card from the system:metrics event (nvidia-smi, one line per GPU). */
export interface GpuMetrics {
  index: number;
  uuid: string;
  name: string;
  utilization: number;
  memory_used_mb: number;
  memory_total_mb: number;
  temperature: number;
}

export interface ModelDownloadRequest {
  source: ModelSource;
  repo_id?: string;
  local_path?: string;
  quantization: QuantizationType;
  trust_remote_code?: boolean;
  hf_token?: string;
  revision?: string;
  /** Every file of the ONE chosen quantization. Omit to download the whole repo. */
  gguf_files?: string[];
  /** The exact quantization (Q4_K_M), which the coarse `quantization` cannot express. */
  gguf_label?: string;
}

export interface SizeEstimate {
  disk_mb: number;
  memory_mb: number;
}

export interface GGUFFileInfo {
  path: string;
  size_bytes: number;
}

/**
 * One selectable GGUF quantization.
 *
 * The unit is a QUANTIZATION, not a file. On large models a quant is split
 * across numbered parts, and downloading one part gives a model that cannot
 * load — so `files` is a list and `total_size_bytes` covers all of them.
 */
export interface GGUFQuantInfo {
  label: string;
  files: GGUFFileInfo[];
  total_size_bytes: number;
  is_split: boolean;
  quant_parsed: boolean;
}

export interface ModelPreviewResponse {
  name: string;
  params: string | null;
  architecture: string | null;
  requires_trust_remote_code: boolean;
  is_gated: boolean;
  estimated_sizes: Record<string, SizeEstimate> | null;
  downloads: number;
  likes: number;
  tags: string[] | null;
  pipeline_tag: string | null;
  model_type: string | null;
  architectures: string[] | null;
  license: string | null;
  language: string | string[] | null;
  revision: string | null;
  /** Present and non-empty only for a GGUF repo. This is the branch signal. */
  gguf_quants: GGUFQuantInfo[] | null;
  gguf_architecture: string | null;
  gguf_context_length: number | null;
  gguf_total_params: number | null;
}

// SAE types
export type SAEStatus = 'cached' | 'attached' | 'downloading' | 'error';

export interface SAEInfo {
  id: string;
  repository_id: string;
  revision: string;
  name: string;
  format: string;
  d_in: number;
  d_sae: number;
  trained_on: string | null;
  trained_layer: number | null;
  width: string | null;
  average_l0: number | null;
  file_size_bytes: number | null;
  status: SAEStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  /** ENH-018 049 (FTDD 5): the encode rule miServer serves this SAE with; absent or null when not served. */
  encode?: SAEEncodeFacts | null;
  /** ENH-018 049: why miServer refuses to encode with this SAE (SAE_ENCODE_UNSUPPORTED). */
  encode_refusal?: SAEEncodeRefusal | null;
}

export interface SAEEncodeFacts {
  rule: string;
  activation: string;
  normalization: string;
  centring: boolean;
  centring_source: string;
  k: number | null;
  hook_kind: string;
  hook_layer: number | null;
}

export interface SAEEncodeRefusal {
  code: string;
  reason: string;
  field: string | null;
  value: unknown;
  next: string | null;
}

export interface AttachmentStatus {
  is_attached: boolean;
  sae_id: string | null;
  layer: number | null;
  memory_usage_mb: number | null;
  steering_enabled: boolean;
  monitoring_enabled: boolean;
}

export interface SAEListResponse {
  saes: SAEInfo[];
  total: number;
  attachment: AttachmentStatus;
}

// Multi-SAE attachment (Feature 12: circuit serving)
export interface AttachedEntry {
  sae_id: string;
  layer: number;
  memory_usage_mb: number | null;
  steering_enabled: boolean;
  monitoring_enabled: boolean;
  steering_apply_count: number;
}

export interface AttachmentStatusSet {
  is_attached: boolean;
  count: number;
  entries: AttachedEntry[];
  total_memory_usage_mb: number | null;
  vram_envelope_mb: number | null;
  vram_warning: boolean;
}

export interface AttachSetItem {
  sae_id: string;
  layer: number;
}

export interface AttachSetResponse {
  status: string;
  entries: Array<Record<string, unknown>>;
  attached_count: number;
  total_memory_usage_mb: number;
  vram_envelope_mb: number;
  vram_warning: boolean;
}

export interface DownloadSAERequest {
  repository_id: string;
  revision?: string;
  file_path?: string;
}

export interface PreviewSAERequest {
  repository_id: string;
  revision?: string;
  hf_token?: string;
}

export interface SAEFileInfo {
  path: string;
  size_bytes: number;
  layer: number | null;
  width: string | null;
}

export interface PreviewSAEResponse {
  repository_id: string;
  revision: string;
  model_id: string | null;
  files: SAEFileInfo[];
  total_files: number;
}

export interface AttachSAERequest {
  sae_id: string;
  layer: number;
}

// Steering types
export interface FeatureSteering {
  index: number;
  strength: number;
  label?: string;
}

export interface SteeringState {
  enabled: boolean;
  /** DEF-8 (train S-7): the attached SAE these values belong to, as miServer names it; null when unknown or none. */
  sae_id: string | null;
  layer?: number | null;
  features: FeatureSteering[];
  /** ENH-018 049 (FR-049.15): the unit every strength is in (`raw_decoder_absolute`). Optional on the wire. */
  strength_unit?: string;
  /** ENH-018 049 (FR-049.11, .23): the largest |strength x intensity| served, and where the value comes from. */
  range?: { value: number; source: Record<string, string> } | null;
}

/** DEF-8 (train S-7): the attached SAE the global steering routes act on; null = the first attached (the default). */
export type SteeringTarget = { sae_id: string; layer: number } | null;

export interface SetSteeringRequest {
  feature_index: number;
  strength: number;
}

export interface BatchSteeringRequest {
  features: FeatureSteering[];
}

// Monitoring types

/**
 * Monitoring configuration state returned by GET /api/monitoring and all configure calls.
 * Mirrors backend MonitoringState schema.
 */
export interface MonitoringConfig {
  enabled: boolean;
  sae_attached: boolean;
  sae_id: string | null;
  monitored_features: number[] | null;
  history_size: number;
  history_count: number;
  top_k: number;
}

export interface FeatureActivation {
  feature_index: number;
  activation: number;
  label?: string;
}

/**
 * A single captured activation record from history.
 * activations: all non-zero features for this forward pass (could be large).
 * top_k: the top-K features by activation strength (use this for display).
 */
export interface ActivationRecord {
  timestamp: string;
  request_id: string | null;
  token_position: number;
  activations: FeatureActivation[];
  top_k: FeatureActivation[];
}

/**
 * Per-feature running statistics from GET /api/monitoring/statistics.
 * Mirrors backend FeatureStatistics schema (uses feature_idx not feature_index).
 */
export interface FeatureStatistics {
  feature_idx: number;
  label?: string;
  min: number;
  max: number;
  mean: number;
  std: number;
  count: number;
  active_ratio: number;
}

/** Response from GET /api/monitoring/history */
export interface MonitoringHistory {
  records: ActivationRecord[];
  total: number;
}

/** Response from GET /api/monitoring/statistics */
export interface StatisticsResponse {
  features: FeatureStatistics[];
  total_activations: number;
  since: string | null;
}

/**
 * Request to POST /api/monitoring/configure.
 * Field names match backend ConfigureMonitoringRequest schema.
 */
export interface ConfigureMonitoringRequest {
  enabled?: boolean;
  features?: number[] | null; // backend field name: "features" (not feature_indices); null = every feature
  history_size?: number;
  top_k?: number;
}

/** Request to POST /api/monitoring/statistics/top */
export interface TopFeaturesRequest {
  k?: number;
  metric?: 'mean' | 'max' | 'active_ratio' | 'count';
}

/** Response from POST /api/monitoring/statistics/top */
export interface TopFeaturesResponse {
  features: FeatureStatistics[];
  metric: string;
  k: number;
}

// Profile types
export interface Profile {
  // Backend ids are strings ("prof_<hex>") — was mistyped as number.
  id: string;
  /** 'manual' | 'cluster' — imported clusters render on the Clusters page. */
  source_kind?: string;
  intensity?: number;
  sensing_enabled?: boolean;
  name: string;
  description?: string;
  model_repo_id?: string;
  sae_repo_id?: string;
  sae_layer?: number;
  /** The model, SAE and layer the row targets, as `ProfileResponse` sends them (S-5). */
  model_id?: string | null;
  sae_id?: string | null;
  layer?: number | null;
  /** What miServer sends: feature index (a string key on the wire) -> value. Read it with `profileFeatures`. */
  steering?: Record<string, number>;
  /** Not sent by miServer's `ProfileResponse` (S-5 review); kept optional for older shapes. */
  features?: FeatureSteering[];
  is_active?: boolean;
  /** 056 (ENH-019) D28, FR-056.40b: the barrier probe ids this profile puts in scope for steering while it is
   *  the active profile. Optional on the wire (a server before 056 omits it). */
  barrier_ids?: string[];
  created_at: string;
  updated_at: string;
}

/** `GET /api/profiles` answers this object, not a bare list (S-5: the page read it as an array and showed nothing). */
export interface ProfileListResponse {
  profiles: Profile[];
  total: number;
  active_profile_id: string | null;
}

/** `POST /api/profiles/{id}/activate` answers this, not the profile (S-5). */
export interface ActivateProfileResponse {
  profile_id: string;
  applied_steering: boolean;
  feature_count: number;
}

/** Feature index -> steering value, as miServer's profile schemas take it (`steering: dict[int, float]`). JSON
 *  object keys are strings on the wire; the server reads them back as integers. */
export type SteeringMap = Record<number, number>;

/** `POST /api/profiles` (`CreateProfileRequest` in `miserver/api/schemas/profile.py`), field for field. Until S-5
 *  the UI sent `features` and `save_current`, which the server ignores, so every profile was saved empty. */
export interface CreateProfileRequest {
  name: string;
  description?: string;
  steering?: SteeringMap;
  model_id?: string;
  sae_id?: string;
  layer?: number;
  /** 056 D28: replaces the profile's steering barrier list (probe ids; an id not armed to steer is allowed). */
  barrier_ids?: string[];
}

/** `POST /api/profiles/save-current` (`SaveCurrentRequest`): the server copies the attached SAE's live steering
 *  values, and records that SAE and its layer. */
export interface SaveCurrentProfileRequest {
  name: string;
  description?: string;
}

/** `PATCH /api/profiles/{id}` (`UpdateProfileRequest`), field for field; only the fields sent change. */
export interface UpdateProfileRequest {
  name?: string;
  description?: string;
  /** Replaces the steering map. The server refuses it for an imported cluster. */
  steering?: SteeringMap;
  /** The model's HF repository id; "" clears it (ENH-014 PW1 FR-3). */
  model_id?: string;
  /** Re-points the row at another SAE; for a cluster, its next activation is judged against the definition's
   *  weights (miServer decision LATE-BIND-SWAP-READING). */
  sae_id?: string;
  layer?: number;
  /** 056 D28: replaces the profile's steering barrier list (probe ids; an id not armed to steer is allowed). */
  barrier_ids?: string[];
}

export interface ProfileExport {
  version: string;
  name: string;
  description?: string;
  model: {
    repo_id: string;
    quantization: QuantizationType;
  };
  sae: {
    repo_id: string;
    layer: number;
  };
  features: FeatureSteering[];
  exported_at: string;
}

// Server status
export interface ServerStatus {
  status: 'running' | 'error';
  model_loaded: boolean;
  loaded_model: ModelInfo | null;
  sae_attached: boolean;
  attached_sae: SAEInfo | null;
  steering_enabled: boolean;
  monitoring_enabled: boolean;
  active_profile: Profile | null;
  gpu_memory_used_mb: number;
  gpu_memory_total_mb: number;
  gpu_utilization: number;
}

// WebSocket event types
export interface DownloadProgressEvent {
  model_id?: number;
  sae_id?: string;
  progress: number;
  downloaded_mb: number;
  total_mb: number;
  speed_mbps: number;
}

export interface LoadProgressEvent {
  model_id: number;
  stage: 'loading_weights' | 'loading_tokenizer' | 'moving_to_device' | 'complete';
  progress: number;
}

/**
 * WebSocket monitoring:activation event payload.
 * Mirrors the data dict in progress.py emit_activation_update.
 * Contains only the top-K features (pre-filtered by the backend).
 */
export interface ActivationEvent {
  timestamp: string;
  request_id: string | null;
  position: number;
  activations: FeatureActivation[];  // top-K features only
}

export interface SystemMetricsEvent {
  cpu_percent: number;
  ram_used_mb: number;
  ram_total_mb: number;
  /** Aggregates across every card: mean utilization, summed memory, hottest temperature. */
  gpu_utilization: number;
  gpu_memory_used_mb: number;
  gpu_memory_total_mb: number;
  gpu_temperature: number;
  gpu_count?: number;
  /** One entry per card. Absent from backends older than multi-GPU Phase 0. */
  gpus?: GpuMetrics[];
}

// ============================================================
// Attachable weights (Features 31 and 33)
// ============================================================

/** Whether the resident tensors are a complete set (FR-31.16.1). `torn` refuses serving. */
export type WeightsState = 'clean' | 'writing' | 'torn';

/**
 * The attachment block of `GET /api/weights/status`. Never carries the attachment ID or a
 * token (FR-31.16.2), so neither can reach the DOM.
 */
export interface WeightsAttachment {
  state: 'active' | 'stale';
  role: string;
  label: string;
  attached_at: string;
  last_heartbeat_at: string | null;
  stale_since: string | null;
}

/** The open commit bracket in `GET /api/weights/status` (FR-31.16.1). */
export interface WeightsCommitStatus {
  began_at: string | null;
  open_ms: number | null;
  watchdog_ms: number;
  overran: boolean;
}

/**
 * `GET /api/weights/status` (Feature 31, FR-31.16.1; field names as `WeightsStatus` in
 * `miserver/api/schemas/weights.py`, which forbids extra fields).
 */
export interface WeightsStatus {
  attached: boolean;
  attachment: WeightsAttachment | null;
  barrier: 'serving' | 'quiesced';
  /** When the barrier was quiesced; `null` while serving. */
  quiesced_at: string | null;
  /** Interactive requests waiting while quiesced; `null` while serving. */
  held_requests: number | null;
  weights_state: WeightsState;
  resident_model: { model_id: number; name: string | null; manifest_hash: string | null } | null;
  /** `null` means not recorded, never 0. */
  steps_since_load: number | null;
  /** `null` until a checkpoint has been saved (Feature 32). */
  last_save: { checkpoint_sha256: string; path: string; at: string } | null;
  /** The open commit bracket; `null` when none is open. */
  commit: WeightsCommitStatus | null;
  commit_overran: boolean;
  last_hold_timeout_at: string | null;
  last_overrun: { at: string; commit_ms: number } | null;
  /**
   * The adapter block, the same model `GET /api/weights/adapter` returns (addendum D-28);
   * `null` when it could not be read (the status never fails over it).
   */
  /** Why the barrier cannot pause serving now (`cbm`, `concurrency`), or null. */
  pause_unavailable: 'cbm' | 'concurrency' | null;
  adapter: AdapterStatus | null;
  /**
   * Allocated and reserved MiB per card in miServer's process (addendum D-47). With nothing
   * resident, allocated memory well above zero was never released by a trainer; only a restart
   * returns it. `null` when CUDA is not available.
   */
  cuda_memory: { device_index: number; allocated_mb: number; reserved_mb: number }[] | null;
  /** Handle exports (attaches) since miServer started. */
  exports_since_start: number;
  /** The resident weights' identity (ENH-016 046); `null` when nothing is resident. */
  served_identity: ServedWeightsIdentity | null;
}

/** `WeightsStatus.served_identity` (ENH-016 046): the identity J-Lens compares a lens's record with. */
export interface ServedWeightsIdentity {
  repo_id: string | null;
  /** The resolved commit; `null` with `unrecorded.revision` when unknown. */
  revision: string | null;
  quantization: string | null;
  /** `bfloat16`, `float16` or `float32`; `null` when not recorded. */
  dtype: string | null;
  origin: string | null;
  weights_sha256: string | null;
  base: { repo_id: string | null; revision: string | null; manifest_sha256: string | null } | null;
  commits_since_load: number | null;
  /** UTC time (ISO 8601, `Z`) the served weights were loaded or attached; `null` when not recorded (miForge 026). */
  loaded_at?: string | null;
  /** Why a field is null, by field name. */
  unrecorded: Record<string, string>;
}

/** `GET /api/weights/adapter` (Feature 33, addendum D-28, FR-33.4.5). */
export interface AdapterStatus {
  applied: boolean;
  name: string | null;
  /** The RESIDENT base's served name, not the base the manifest names (`manifest_base_name`). */
  base_name: string | null;
  /** SHA-256 of the applied adapter's `adapter_manifest.json`. */
  manifest_sha256: string | null;
  /** The base the adapter's manifest names (`base.name`). */
  manifest_base_name: string | null;
  /** The manifest's `base.manifest_sha256`; `null` when it names the base by name only. */
  manifest_base_sha256: string | null;
  weights_sha256: string | null;
  rank: number | null;
  target_count: number | null;
  loaded_at: string | null;
  /** Commits made while the adapter was applied; `null` means not recorded, never 0 (D-16). */
  base_steps_since_load: number | null;
}
