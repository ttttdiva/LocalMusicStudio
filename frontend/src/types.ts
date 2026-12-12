/** Shared API and domain types. Backend wire differences are adapted in api.ts. */

export type ConnectionState = 'connecting' | 'connected' | 'disconnected'
export type ModelSource = 'local' | 'hub'
export type CaptionMode = 'simple' | 'structured'
export type HistoryRetention = 'keep_all' | 'last_50' | 'last_10'
/** Canonical backend values; labels are presented by the UI. */
export type MemoryMode = 'auto' | 'full' | 'cpu_offload' | 'aggressive'
export type ModelState = 'not_downloaded' | 'downloading' | 'downloaded' | 'loading' | 'ready' | 'generating' | 'unloading' | 'error'
export type JobState = 'queued' | 'loading' | 'generating' | 'decoding' | 'saving' | 'completed' | 'failed' | 'cancelled'
export type JobPhase = JobState | string

export const MEMORY_MODE_LABELS: Record<MemoryMode, string> = {
  auto: 'Auto',
  full: 'Full GPU',
  cpu_offload: 'CPU Offload',
  aggressive: 'Aggressive Low VRAM',
}

/** Pinned MiniMax-Music3 model revision used by the backend contract. */
export const MINIMAX_MODEL_REVISION = 'bd348f9c49ea3c1b39f33ace3436f8fad435f24e'
export const MINIMAX_ENGINE_ID = 'minimax-music3'

export interface SystemInfo {
  /** ``null`` means diagnostics are deferred to an isolated runtime worker. */
  cuda_available: boolean | null
  /** Backend name/version reported by /api/system. */
  backend?: string | null
  version?: string | null
  torch_version?: string | null
  cuda_version?: string | null
  gpu_name?: string | null
  gpu_count?: number
  total_vram_gb?: number | null
  free_vram_gb?: number | null
  bf16_available?: boolean
  selected_device?: string | null
  [key: string]: unknown
}

/** Normalized model status preserving the backend's canonical field names. */
export interface BackendStatus {
  backend?: string | null
  loaded?: boolean
  device?: string | null
  dtype?: string | null
  sampling_rate?: number | null
  diffusers_version_or_commit?: string | null
  [key: string]: unknown
}

export interface AutoMemorySelection {
  mode?: MemoryMode | string | null
  reason?: string | null
  total_vram_bytes?: number | null
  free_vram_bytes?: number | null
  [key: string]: unknown
}

export interface ModelStatus {
  state: ModelState
  model_id: string
  model_revision?: string | null
  diffusers_version_or_commit?: string | null
  backend?: BackendStatus | string | null
  model_path?: string | null
  hf_cache_path?: string | null
  device?: string | null
  dtype?: string | null
  memory_mode?: MemoryMode | string | null
  requested_memory_mode?: MemoryMode | string | null
  auto_memory_selection?: AutoMemorySelection | null
  message?: string | null
  error?: string | null
  [key: string]: unknown
}

export interface ModelDownloadStatus {
  state?: ModelState | 'idle' | string
  destination?: string | null
  cache_path?: string | null
  hf_cache_path?: string | null
  progress?: number | null
  message?: string | null
  error?: StructuredApiError | string | null
  [key: string]: unknown
}

export interface StructuredCaption {
  globalMetadata: string
  vocalDetails: string
  arrangement: string
}

/** Exact GenerateRequest contract accepted by FastAPI. */
export interface GenerationRequest {
  caption: string
  lyrics: string
  duration: number
  seed: number
  memory_mode: MemoryMode
  instrumental: boolean
  type: 'full' | 'preview'
}

export interface TaskLimits {
  min_duration_seconds?: number | null
  max_duration_seconds?: number | null
  preview_duration_seconds?: number | null
}

/**
 * A task is intentionally data-only in the browser.  The backend owns the
 * executable schema; the UI uses these hints to show only controls the
 * selected engine advertises.
 */
export interface TaskDefinition {
  id: string
  display_name: string
  schema_version?: number
  task_schema_version?: number | null
  limits: TaskLimits
  capabilities?: Record<string, unknown>
  input_schema?: Record<string, unknown> | null
  [key: string]: unknown
}

export interface EngineDefinition {
  id: string
  display_name: string
  task_type: string
  task_schema_version: number
  limits: TaskLimits
  tasks?: TaskDefinition[]
  [key: string]: unknown
}

export interface ModelIdentity {
  model_id: string
  pinned_revision?: string | null
  observed_revision?: string | null
}

export interface ModelInstallation {
  id: string
  engine_id: string
  source: string
  location?: string | null
  identity: ModelIdentity
  model_id?: string | null
  pinned_revision?: string | null
  observed_revision?: string | null
  enabled?: boolean
  usable?: boolean
  is_default?: boolean
  /** Immutable model/adapter assets attached to this installation. */
  assets?: ModelInstallationAsset[]
  adapter_assets?: ModelInstallationAsset[]
  created_at?: string | null
  updated_at?: string | null
  [key: string]: unknown
}

/**
 * An immutable, server-managed model asset.  Adapter assets currently use
 * the ``adapter``/``peft-lora`` pair, but the string fields intentionally
 * remain extensible so a newer backend can add another managed format
 * without making older clients discard the asset row.
 */
export interface ModelInstallationAsset {
  id: string
  installation_id: string
  asset_id?: string | null
  asset_kind: 'adapter' | string
  /** Canonical backend format for the W7 adapter importer. */
  format: 'peft-lora' | string
  base_installation_id: string
  content_sha256: string
  manifest_sha256?: string | null
  digest?: string | null
  size_bytes: number
  managed_relpath?: string | null
  source_kind?: string
  source_locator?: string | null
  license?: string | Record<string, unknown> | null
  origin?: Record<string, unknown> | string | null
  license_status?: string | null
  license_spdx_id?: string | null
  license_name?: string | null
  license_url?: string | null
  license_provenance?: Record<string, unknown>
  manifest: Record<string, unknown>
  producer: Record<string, unknown>
  immutable_identity?: Record<string, unknown>
  identity_sha256?: string | null
  created_at?: string | null
  engine_id?: string | null
  model_id?: string | null
  pinned_revision?: string | null
  observed_revision?: string | null
  files?: Array<Record<string, unknown>>
  /** Additive aliases emitted by older importer implementations. */
  kind?: string
  sha256?: string | null
  [key: string]: unknown
}

/** Friendly domain spelling used by the Lab and adapter-management clients. */
export type ModelAsset = ModelInstallationAsset
export type AdapterAsset = ModelInstallationAsset
export type ModelInstallationAssetResponse = ModelInstallationAsset

/**
 * Adapter selection is an opaque durable reference.  The server resolves the
 * selected installation/asset and returns the authoritative snapshot on the
 * Run; the browser must not infer identity from a local path or localStorage.
 */
export interface AdapterSelection {
  installation_id?: string | null
  asset_id?: string | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_scale?: number | null
  adapter_id?: string | null
  scale?: number | null
  [key: string]: unknown
}

export type RunAdapterSelection = AdapterSelection
export type AdapterSelectionRequest = AdapterSelection
export type RunAdapterSelectionRequest = AdapterSelection
export interface RunAdapterBinding extends AdapterSelection {
  snapshot?: Record<string, unknown> | null
}
export type AdapterBinding = RunAdapterBinding
/** ``Adapter`` is retained as a broad alias for integrations using that name. */
export type Adapter = Partial<ModelAsset> & AdapterSelection & {
  /** Adapter selection aliases are optional when no asset has been chosen. */
  content_sha256?: string | null
  format?: string | null
  asset_kind?: string | null
}

export interface RuntimeProfile {
  id: string
  engine_id: string
  adapter_id: string
  device_family: string
  device: string
  dtype: string
  memory_mode: string
  execution_mode?: 'in_process' | 'subprocess' | string
  runtime_kind?: string
  environment?: string | null
  python_executable?: string | null
  resource_class?: string
  max_concurrency?: number
  reserved_vram_gb?: number | null
  vram_headroom_gb?: number | null
  exclusive_device?: boolean
  capabilities?: Record<string, unknown>
  enabled?: boolean
  is_default?: boolean
  created_at?: string | null
  updated_at?: string | null
  [key: string]: unknown
}

export interface RuntimeCapabilities {
  max_concurrency: number
  streaming: boolean
  interruptible: boolean
  requires_explicit_load: boolean
  device_families: string[]
  output_media_types: string[]
  [key: string]: unknown
}

export interface EngineDiscoveryItem {
  definition: EngineDefinition
  installation: ModelInstallation
  runtime_profile: RuntimeProfile
  capabilities: RuntimeCapabilities
  tasks?: TaskDefinition[]
  installations?: ModelInstallation[]
  runtime_profiles?: RuntimeProfile[]
  components?: EngineComponent[]
}

export interface EngineComponent {
  role: string
  installation_id: string
  [key: string]: unknown
}

export interface EngineDiscoveryResponse {
  schema_version: number
  /** Engine of the legacy MiniMax compatibility facade. */
  default_engine_id: string
  engines: EngineDiscoveryItem[]
  /** Engine the Studio preselects when the user has not chosen one. */
  studio_default_engine_id?: string | null
}

export const FLASH_ENGINE_ID = 'ace-music-v1-flash'
export const FLASH_GENERATE_TASK_ID = `${FLASH_ENGINE_ID}.generate`
export const FLASH_RETAKE_TASK_ID = `${FLASH_ENGINE_ID}.retake`
export const FLASH_MAX_SEED = 4294967295

export interface AceMusicStatus {
  engine_id: string
  runtime: { installed: boolean; version: string; program: string; python?: string | null }
  models: { models: string; revision: string; loadable: boolean; complete: boolean; missing: string[]; present_bytes: number; expected_bytes: number; downloads_in_progress: string[] }
  model_revision: string
  service: { running: boolean; url?: string; readiness?: string; busy?: boolean; lm_backend?: string; flash_precision?: string; audio_backend?: string; version?: string; error?: string }
  official_ui_url: string | null
  port: number | null
  port_range: [number, number]
}

export interface AceMusicLiveEvents {
  status: string
  since?: number
  events: Array<{ seq: number; event: string; start?: number; end?: number; sample_rate?: number; status?: string; elapsed?: number }>
}

export interface EngineCapabilitiesResponse {
  schema_version: number
  engine_id: string
  runtime_profile_id: string
  capabilities: RuntimeCapabilities
}

export interface RuntimeRevision {
  package_name: string
  pinned_revision?: string | null
  observed_revision?: string | null
  observed_version?: string | null
}

export interface ProvenanceRecord {
  engine_id: string
  installation_id: string
  runtime_profile_id: string
  adapter_id: string
  model: ModelIdentity
  runtime: RuntimeRevision
  app_source_revision?: string | null
  requested_seed?: number | null
  resolved_seed?: number | null
  requested_memory_mode?: string | null
  effective_memory_mode?: string | null
  device?: string | null
  dtype?: string | null
  model_components?: Record<string, Record<string, unknown>>
  /** Optional model-adapter identity selected for this run. */
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_snapshot?: Record<string, unknown> | null
  [key: string]: unknown
}

export interface ArtifactRecord {
  id: string
  kind: string
  media_type: string
  path: string
  sha256: string
  size_bytes: number
  audio?: {
    sample_rate: number
    channels: number
    subtype: string
    bit_depth: number
    frames: number
    duration: number
  } | null
  run_id?: string
  take_id?: string
  key?: string
  parent_artifact_id?: string | null
  lineage?: Record<string, unknown>
  created_at?: string
  download_url?: string
  audio_url?: string
  [key: string]: unknown
}

export interface Project {
  id: string
  name: string
  description?: string | null
  created_at: string
  updated_at: string
  [key: string]: unknown
}

export interface CompositionVersion {
  id: string
  project_id: string
  version_number: number
  caption: string
  lyrics: string
  caption_sha256: string
  lyrics_sha256: string
  references: Array<Record<string, unknown>>
  creative_snapshot: Record<string, unknown>
  created_at: string
  [key: string]: unknown
}

export type DomainRunStatus = 'queued' | 'loading' | 'generating' | 'decoding' | 'saving' | 'completed' | 'failed' | 'cancelled' | string

export interface RunResponse {
  schema_version?: number
  id: string
  project_id?: string | null
  composition_id?: string | null
  composition_version_id?: string | null
  engine_id: string
  installation_id: string
  task_type: string
  requested_payload: Record<string, unknown>
  effective_payload?: Record<string, unknown> | null
  runtime_profile_id: string
  requested_compute: Record<string, unknown>
  effective_compute?: Record<string, unknown> | null
  requested_seed?: number | null
  resolved_seed?: number | null
  derivation?: Record<string, unknown> | null
  status: DomainRunStatus
  timing: Record<string, string | null | number | unknown>
  history_id?: string | null
  error?: Record<string, unknown> | null
  warnings?: unknown[]
  provenance?: ProvenanceRecord | Record<string, unknown> | null
  catalog_snapshot?: Record<string, unknown> | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_scale?: number | null
  /** Server-authoritative adapter selection/snapshot, when one was used. */
  adapter?: AdapterSelection | Record<string, unknown> | null
  adapter_binding?: RunAdapterBinding | Record<string, unknown> | null
  adapter_snapshot?: Record<string, unknown> | null
  created_at?: string
  updated_at?: string
  [key: string]: unknown
}

export interface RunEventResponse {
  id: number
  run_id: string
  sequence_number: number
  status: DomainRunStatus
  phase: string
  elapsed_seconds: number
  message?: string | null
  data?: Record<string, unknown>
  created_at: string
  [key: string]: unknown
}

export interface TakeResponse {
  id: string
  run_id: string
  ordinal: number
  label?: string | null
  metadata: Record<string, unknown>
  artifacts: ArtifactRecord[]
  created_at: string
  [key: string]: unknown
}

export interface SelectionResponse {
  id: number
  run_id: string
  take_id: string
  artifact_id?: string | null
  note?: string | null
  created_at: string
  [key: string]: unknown
}

export interface LineageResponse {
  run_id: string
  parent_run_id?: string | null
  parent_artifact_id?: string | null
  derivation_kind?: string | null
  derivation: Record<string, unknown>
  child_run_ids: string[]
  [key: string]: unknown
}

export interface PersistedRun {
  schema_version: number
  id: string
  engine_id: string
  installation_id: string
  task_type: string
  task: Record<string, unknown>
  runtime: {
    profile_id: string
    requested_memory_mode?: string | null
  }
  created_at: string
  project_id?: string | null
  composition_version_id?: string | null
}

export interface RunRuntimeSelection {
  profile_id: string
  requested_memory_mode?: string | null
}

export interface RunDerivation {
  parent_run_id: string
  parent_artifact_id?: string | null
  kind: string
  parameters?: Record<string, unknown>
}

export interface RunSubmitRequest {
  project_id?: string | null
  composition_id?: string | null
  composition_version_id?: string | null
  engine_id: string
  installation_id?: string | null
  task_type?: string | null
  task_id?: string | null
  runtime_profile_id?: string | null
  runtime?: RunRuntimeSelection | null
  task: Record<string, unknown>
  derivation?: RunDerivation | null
  /** Optional durable model adapter selected for this run. */
  adapter?: AdapterSelection | null
  adapter_selection?: AdapterSelection | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_scale?: number | null
}

/** Comparison dimensions supported by the Lab control plane. */
export type LabComparisonKind = 'engine' | 'seed' | 'runtime_profile' | 'adapter'

export interface LabCandidateFilters {
  project_id?: string | null
  composition_id?: string | null
  composition_version_id?: string | null
  engine_id?: string | null
  runtime_profile_id?: string | null
  kind?: LabComparisonKind | string | null
  limit?: number | null
  [key: string]: unknown
}

export type LabComparisonFilters = LabCandidateFilters

/**
 * Metrics are observations returned by the backend.  Every field is optional:
 * a runtime may not expose GPU telemetry, and the client must never derive a
 * replacement value or present a fabricated score.
 */
export interface LabMetrics {
  artifact_duration_seconds?: number | null
  run_generation_seconds?: number | null
  run_output_audio_seconds?: number | null
  run_real_time_factor?: number | null
  run_wall_seconds?: number | null
  gpu_peak_allocated_bytes?: number | null
  gpu_peak_reserved_bytes?: number | null
  gpu_measurement_source?: string | null
  generation_seconds?: number | null
  output_audio_seconds?: number | null
  wall_seconds?: number | null
  real_time_factor?: number | null
  rtf?: number | null
  generation_time_seconds?: number | null
  audio_duration_seconds?: number | null
  gpu?: Record<string, unknown> | null
  [key: string]: unknown
}

/** Provenance/snapshot data is opaque beyond its stable identity fields. */
export interface LabProvenance {
  engine_id?: string | null
  installation_id?: string | null
  runtime_profile_id?: string | null
  adapter_id?: string | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  model?: ModelIdentity | Record<string, unknown> | null
  runtime?: RuntimeRevision | Record<string, unknown> | null
  snapshot?: Record<string, unknown> | null
  adapter_snapshot?: Record<string, unknown> | null
  [key: string]: unknown
}

export interface LabReview {
  id?: number
  comparison_id?: string | null
  item_id?: string | null
  /** Backend accepts ratings from 1 through 5; null means not reviewed. */
  rating?: number | null
  note?: string | null
  favorite?: boolean | null
  created_at?: string | null
  updated_at?: string | null
  reviewed_at?: string | null
  [key: string]: unknown
}

export type LabReviewRecord = LabReview

export interface LabDecision {
  id?: number
  comparison_id?: string | null
  decision?: string | null
  item_id?: string | null
  winner_item_id?: string | null
  adopted_item_id?: string | null
  note?: string | null
  created_at?: string | null
  decided_at?: string | null
  [key: string]: unknown
}

export interface LabAdoption {
  id?: number
  comparison_id?: string | null
  item_id?: string | null
  adopted?: boolean | null
  status?: string | null
  note?: string | null
  created_at?: string | null
  adopted_at?: string | null
  [key: string]: unknown
}

/**
 * A candidate is a durable Run/Take/Artifact reference.  Evaluation fields
 * are additive because the candidates endpoint may return either a compact
 * reference or a fully hydrated observation.
 */
export interface LabCandidate {
  id?: string | null
  candidate_id?: string | null
  kind: LabComparisonKind | string
  project_id?: string | null
  composition_id?: string | null
  composition_version_id?: string | null
  run_id?: string | null
  take_id?: string | null
  artifact_id?: string | null
  label?: string | null
  title?: string | null
  engine_id?: string | null
  task_type?: string | null
  seed?: number | null
  requested_seed?: number | null
  resolved_seed?: number | null
  runtime_profile_id?: string | null
  installation_id?: string | null
  adapter_id?: string | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_scale?: number | null
  artifact_sha256?: string | null
  artifact_size_bytes?: number | null
  artifact_duration_seconds?: number | null
  artifact?: ArtifactRecord | Record<string, unknown> | null
  audio?: Record<string, unknown> | null
  audio_url?: string | null
  download_url?: string | null
  metrics?: LabMetrics | null
  generation_time_seconds?: number | null
  audio_duration_seconds?: number | null
  rtf?: number | null
  gpu?: Record<string, unknown> | null
  timing?: LabMetrics | Record<string, unknown> | null
  gpu_metrics?: Record<string, unknown> | null
  provenance?: LabProvenance | Record<string, unknown> | null
  review?: LabReview | null
  snapshot?: Record<string, unknown> | null
  snapshot_sha256?: string | null
  created_at?: string | null
  [key: string]: unknown
}

/** Request candidates intentionally carry IDs only; all observations are server-resolved. */
export interface LabCandidateRequest {
  id?: string | null
  candidate_id?: string | null
  kind?: LabComparisonKind | string
  run_id?: string | null
  take_id?: string | null
  artifact_id?: string | null
  label?: string | null
}

export interface LabComparisonItem {
  id: string
  comparison_id: string
  ordinal: number
  kind: LabComparisonKind | string
  candidate_id?: string | null
  run_id?: string | null
  composition_id?: string | null
  take_id?: string | null
  artifact_id?: string | null
  label?: string | null
  title?: string | null
  engine_id?: string | null
  installation_id?: string | null
  runtime_profile_id?: string | null
  adapter_installation_id?: string | null
  adapter_asset_id?: string | null
  adapter_scale?: number | null
  requested_seed?: number | null
  resolved_seed?: number | null
  artifact_sha256?: string | null
  artifact_size_bytes?: number | null
  snapshot: Record<string, unknown>
  snapshot_sha256: string
  basis: string | Record<string, unknown>
  basis_sha256?: string | null
  provenance: LabProvenance | Record<string, unknown>
  metrics?: LabMetrics | null
  timing: LabMetrics | Record<string, unknown>
  rtf?: number | null
  run_generation_seconds?: number | null
  run_output_audio_seconds?: number | null
  run_real_time_factor?: number | null
  run_wall_seconds?: number | null
  gpu_peak_allocated_bytes?: number | null
  gpu_peak_reserved_bytes?: number | null
  gpu_measurement_source?: string | null
  gpu_metrics?: Record<string, unknown> | null
  artifact?: ArtifactRecord | Record<string, unknown> | null
  audio_url?: string | null
  download_url?: string | null
  review?: LabReview | null
  created_at: string
  [key: string]: unknown
}

export type LabComparisonItemResponse = LabComparisonItem

export interface LabComparison {
  id: string
  project_id: string | null
  composition_id?: string | null
  composition_version_id: string | null
  name: string | null
  title: string | null
  kind: LabComparisonKind | string
  comparison_family?: string | null
  basis: string | Record<string, unknown>
  basis_sha256: string
  items: LabComparisonItem[]
  reviews: LabReview[]
  decision: LabDecision | null
  adoption: LabAdoption | null
  adoptions: LabAdoption[]
  created_at: string
  updated_at: string
  [key: string]: unknown
}

export type LabComparisonResponse = LabComparison

export interface LabComparisonCreateRequest {
  project_id?: string | null
  composition_id?: string | null
  composition_version_id?: string | null
  id?: string | null
  name?: string | null
  title?: string | null
  kind: LabComparisonKind
  /** IDs are canonical; object candidates are accepted for backend compatibility. */
  candidates?: Array<LabCandidateRequest | string>
  candidate_ids?: string[]
  item_ids?: string[]
  basis?: string | Record<string, unknown>
}

export type LabComparisonRequest = LabComparisonCreateRequest

export interface LabReviewRequest {
  item_id?: string
  rating?: number | null
  note?: string | null
  favorite?: boolean | null
}

export type LabReviewResponse = LabReview

export interface LabDecisionRequest {
  comparison_id?: string | null
  item_id?: string | null
  winner_item_id?: string | null
  decision?: string
  note?: string | null
}

export type LabDecisionResponse = LabDecision

export interface LabAdoptionRequest {
  item_id?: string
  candidate_id?: string
  winner_id?: string
  adopted?: boolean
  note?: string | null
}

export type LabAdoptionResponse = LabAdoption

export interface LabEvaluationEvent {
  id: number
  comparison_id: string
  item_id?: string | null
  event_type?: string | null
  event_kind?: string | null
  rating?: number | null
  note?: string | null
  favorite?: boolean | null
  decision?: string | null
  winner_item_id?: string | null
  adopted?: boolean | null
  payload?: Record<string, unknown>
  data?: Record<string, unknown>
  message?: string | null
  created_at: string
  [key: string]: unknown
}

export type LabComparisonEvent = LabEvaluationEvent
export type LabEventRecord = LabEvaluationEvent

/** Import request/response aliases used by adapter-management callers. */
export interface ModelInstallationAssetCreate extends Partial<ModelInstallationAsset> {
  installation_id: string
  base_installation_id: string
  content_sha256: string
  size_bytes: number
  engine_id?: string
  model_id?: string
  source?: string
  location?: string
  source_path?: string
  pinned_revision?: string | null
  expected_sha256?: string
  expected_manifest_sha256?: string
  label?: string
  path?: string
}

export interface ModelInstallationImportRequest extends Partial<ModelInstallationAsset> {
  installation_id?: string
  id?: string
  engine_id?: string
  model_id?: string
  source?: string
  location?: string
  source_path?: string
  pinned_revision?: string | null
  expected_sha256?: string
  expected_manifest_sha256?: string
  base_installation_id?: string
  label?: string
  origin?: Record<string, unknown> | string
  origin_status?: string
  origin_locator?: string
  license?: Record<string, unknown> | string
  license_status?: string
  license_spdx_id?: string
  license_name?: string
  license_url?: string
  path?: string
}
export type AdapterAssetCreate = ModelInstallationAssetCreate
export type AdapterAssetResponse = ModelInstallationAsset
export type ImportAdapterRequest = ModelInstallationImportRequest
export type ImportAdapterResponse = ModelInstallationAsset

export interface RuntimeStatus {
  profile_id: string
  state?: string
  ready?: boolean
  active_run_id?: string | null
  instance_id?: string | null
  message?: string | null
  error?: Record<string, unknown> | string | null
  [key: string]: unknown
}

export interface RuntimeInstance {
  instance_id: string
  engine_id?: string | null
  profile_id?: string | null
  state?: string
  pid?: number | null
  python_executable?: string | null
  created_at?: string | null
  updated_at?: string | null
  [key: string]: unknown
}

export const DEFAULT_ENGINE_DISCOVERY: EngineDiscoveryResponse = {
  schema_version: 1,
  default_engine_id: MINIMAX_ENGINE_ID,
  engines: [],
}

export interface JobEvent {
  job_id?: string
  status?: JobState | string
  phase: JobPhase | string
  message?: string | null
  elapsed_seconds?: number
  created_at?: string
}

export interface Job {
  id: string
  /** Normalized from backend JobResponse.status for view logic. */
  state: JobState
  status?: JobState | string
  phase?: JobPhase | string
  created_at?: string
  updated_at?: string
  started_at?: string | null
  finished_at?: string | null
  elapsed_seconds?: number | null
  history_id?: string | null
  request?: GenerationRequest
  message?: string | null
  error?: string | null
  audio_url?: string | null
  [key: string]: unknown
}

export interface AudioMetadata {
  sample_rate?: number
  channels?: number
  bit_depth?: number | string
  subtype?: string
  duration?: number
  frames?: number
  requested_duration?: number
  actual_duration?: number
  generation_seconds?: number
  model?: string
  model_revision?: string
  backend?: string
  caption?: string
  lyrics?: string
  seed?: number
  memory_mode?: string
  /** User-selected mode; memory_mode records the effective runtime mode. */
  requested_memory_mode?: string
  instrumental?: boolean
  dtype?: string
  gpu?: string
  torch_version?: string
  diffusers_version_or_commit?: string
  caption_sha256?: string
  lyrics_sha256?: string
  [key: string]: unknown
}

export interface HistoryItem {
  id: string
  created_at: string
  caption: string
  lyrics: string
  seed: number
  requested_duration?: number
  actual_duration?: number
  type?: 'preview' | 'full' | string
  engine_id?: string
  /** Explicit persisted mode; heuristic detection is only for legacy records. */
  instrumental?: boolean
  audio_url?: string
  download_url?: string
  metadata?: AudioMetadata
  schema_version?: number
  run?: PersistedRun
  artifacts?: ArtifactRecord[]
  provenance?: ProvenanceRecord
  [key: string]: unknown
}

/** UI settings normalized from the backend SettingsResponse. */
export interface Settings {
  model_id: string
  model_path: string
  hf_cache_path: string
  device: string
  memory_mode: MemoryMode
  dtype: string
  output_dir: string
  /** Backend returns log_dir; retention is client-only until supported by API. */
  log_dir?: string
  history_retention?: HistoryRetention
  /** Backend indicates whether a process restart is needed for server/log/frontend changes. */
  restart_required?: boolean
  model_reload_required?: boolean
  changed_fields?: string[]
  restart_required_fields?: string[]
  model_reload_required_fields?: string[]
  model_source?: ModelSource
  host: string
  port: number
}

export interface StructuredApiError {
  code: string
  message: string
  details?: Record<string, unknown>
  request_id?: string | null
}

export interface ApiError {
  code?: string
  detail?: string
  message?: string
  error?: string
  details?: Record<string, unknown>
  [key: string]: unknown
}

export const DEFAULT_SYSTEM: SystemInfo = {
  cuda_available: false,
  backend: null,
  version: null,
  torch_version: undefined,
  cuda_version: null,
  gpu_name: null,
  gpu_count: 0,
  total_vram_gb: null,
  free_vram_gb: null,
  bf16_available: false,
  selected_device: null,
}

export const DEFAULT_MODEL: ModelStatus = {
  state: 'not_downloaded',
  model_id: 'MiniMaxAI/MiniMax-Music3',
  model_revision: MINIMAX_MODEL_REVISION,
  diffusers_version_or_commit: null,
  backend: null,
  model_path: null,
  hf_cache_path: null,
  device: null,
  dtype: 'bfloat16',
  memory_mode: 'auto',
  requested_memory_mode: null,
  auto_memory_selection: null,
  message: null,
  error: null,
}

export const DEFAULT_SETTINGS: Settings = {
  model_id: 'MiniMaxAI/MiniMax-Music3',
  model_path: '',
  hf_cache_path: '',
  device: 'cuda:0',
  memory_mode: 'auto',
  dtype: 'bfloat16',
  output_dir: 'outputs',
  log_dir: '',
  history_retention: 'keep_all',
  restart_required: false,
  model_reload_required: false,
  changed_fields: [],
  restart_required_fields: [],
  model_reload_required_fields: [],
  model_source: 'hub',
  host: '127.0.0.1',
  port: 8000,
}

export const ACTIVE_JOB_STATES: JobState[] = ['queued', 'loading', 'generating', 'decoding', 'saving']
