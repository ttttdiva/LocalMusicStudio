import type {
  AceMusicLiveEvents,
  AceMusicStatus,
  ApiError,
  EngineCapabilitiesResponse,
  EngineDiscoveryItem,
  EngineDiscoveryResponse,
  ArtifactRecord,
  CompositionVersion,
  EngineComponent,
  GenerationRequest,
  HistoryItem,
  Job,
  JobEvent,
  MemoryMode,
  ModelDownloadStatus,
  ModelInstallation,
  ModelSource,
  ModelStatus,
  Project,
  RunEventResponse,
  RunResponse,
  RunSubmitRequest,
  SelectionResponse,
  Settings,
  SystemInfo,
  TakeResponse,
  TaskDefinition,
  RuntimeProfile,
  RuntimeInstance,
  RuntimeStatus,
  LineageResponse,
  AdapterSelection,
  RunAdapterBinding,
  ModelAsset,
  ModelInstallationAsset,
  ModelInstallationAssetCreate,
  LabCandidate,
  LabCandidateRequest,
  LabComparison,
  LabComparisonItem,
  LabComparisonCreateRequest,
  LabComparisonEvent,
  LabEvaluationEvent,
  LabReview,
  LabReviewRequest,
  LabDecision,
  LabDecisionRequest,
  LabAdoption,
  LabAdoptionRequest,
  LabComparisonKind,
  LabProvenance,
  LabCandidateFilters,
} from './types'
import {
  DEFAULT_ENGINE_DISCOVERY,
  DEFAULT_MODEL,
  DEFAULT_SETTINGS,
  DEFAULT_SYSTEM,
} from './types'

export const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)
  ?? import.meta.env.BASE_URL.replace(/\/$/, '')

export class ApiRequestError extends Error {
  status: number
  payload?: ApiError
  /** Structured code/details are mirrored for callers that do not want to
   * inspect the backend payload shape directly. */
  code?: string
  details?: Record<string, unknown>
  request_id?: string | null
  constructor(message: string, status = 0, payload?: ApiError) {
    super(message)
    this.name = 'ApiRequestError'
    this.status = status
    this.payload = payload
    this.code = payload?.code
    this.details = payload?.details
    this.request_id = payload?.request_id == null ? null : String(payload.request_id)
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { ...(init?.body ? { 'Content-Type': 'application/json' } : {}), ...(init?.headers ?? {}) },
    })
  } catch (error) {
    if (error instanceof ApiRequestError) throw error
    const message = error instanceof Error ? error.message : String(error)
    throw new ApiRequestError(message || 'Request failed', 0, {
      code: 'network_error',
      message: message || 'Request failed',
      details: { cause: String(error) },
    })
  }
  const text = await response.text()
  let payload: unknown
  if (text) {
    try { payload = JSON.parse(text) } catch { payload = text }
  }
  if (!response.ok) {
    const record = payload && typeof payload === 'object' ? (payload as ApiError) : undefined
    const message = record?.message ?? record?.detail ?? record?.error ?? (typeof payload === 'string' ? payload : response.statusText)
    const structured: ApiError = {
      ...(record ?? {}),
      code: record?.code ?? `http_${response.status}`,
      message: message || 'Request failed',
      ...(record?.details ? { details: record.details } : {}),
    }
    throw new ApiRequestError(message || 'Request failed', response.status, structured)
  }
  return payload as T
}

export async function fetchWithRetry<T>(fn: () => Promise<T>, retries = 3, delayMs = 400): Promise<T> {
  let lastError: unknown
  for (let attempt = 0; attempt < retries; attempt += 1) {
    try {
      return await fn()
    } catch (error) {
      lastError = error
      if (attempt < retries - 1) {
        await new Promise((resolve) => window.setTimeout(resolve, delayMs))
      }
    }
  }
  throw lastError
}

export async function checkHealth(): Promise<boolean> {
  try {
    const payload = await request<{ status?: string }>('/api/health')
    return payload?.status === 'ok'
  } catch {
    return false
  }
}

/** Compatibility mapping is kept only at the boundary; canonical values are sent over the wire. */
const toWireMemoryMode = (mode?: string | null): string | undefined => {
  if (!mode) return undefined
  if (mode === 'full_gpu') return 'full'
  if (mode === 'aggressive_low_vram') return 'aggressive'
  return mode
}
const fromWireMemoryMode = (mode?: string | null): MemoryMode | string | null => {
  if (!mode) return null
  if (mode === 'full_gpu') return 'full'
  if (mode === 'aggressive_low_vram') return 'aggressive'
  return mode
}

function normalizeSystem(raw: Record<string, unknown>): SystemInfo {
  const gpu = raw.gpu && typeof raw.gpu === 'object' ? raw.gpu as Record<string, unknown> : raw
  const numberOrNull = (value: unknown) => Number(value ?? 0) || null
  const rawCuda = gpu.cuda_available ?? raw.cuda_available
  return {
    ...DEFAULT_SYSTEM,
    ...raw,
    backend: (raw.backend ?? null) as string | null,
    version: (raw.version ?? null) as string | null,
    cuda_available: rawCuda == null ? null : Boolean(rawCuda),
    torch_version: (gpu.torch_version ?? raw.torch_version ?? null) as string | null,
    cuda_version: (gpu.cuda_version ?? gpu.cuda_runtime_version ?? raw.cuda_version ?? raw.cuda_runtime_version ?? null) as string | null,
    gpu_name: (gpu.gpu_name ?? raw.gpu_name ?? null) as string | null,
    gpu_count: Number(gpu.gpu_count ?? raw.gpu_count ?? 0),
    total_vram_gb: numberOrNull(gpu.total_vram_gb ?? gpu.total_vram ?? raw.total_vram_gb ?? raw.total_vram),
    free_vram_gb: numberOrNull(gpu.free_vram_gb ?? gpu.free_vram ?? raw.free_vram_gb ?? raw.free_vram),
    bf16_available: Boolean(gpu.bf16_available ?? raw.bf16_available),
    selected_device: (gpu.selected_device ?? raw.selected_device ?? null) as string | null,
  }
}

function normalizeModel(raw: Record<string, unknown>): ModelStatus {
  const gpu = raw.gpu && typeof raw.gpu === 'object' ? normalizeSystem(raw.gpu as Record<string, unknown>) : undefined
  const backend = raw.backend && typeof raw.backend === 'object' ? raw.backend as Record<string, unknown> : null
  const diffusersRevision = raw.diffusers_version_or_commit ?? backend?.diffusers_version_or_commit ?? null
  const autoMemory = raw.auto_memory_selection && typeof raw.auto_memory_selection === 'object'
    ? raw.auto_memory_selection as ModelStatus['auto_memory_selection']
    : null
  return {
    ...DEFAULT_MODEL,
    ...raw,
    model_id: String(raw.model_id ?? DEFAULT_MODEL.model_id),
    // The backend contract pins the model revision even before components are
    // loaded. Retain that known revision when an older status endpoint returns
    // null while unloaded/downloaded.
    model_revision: (raw.model_revision ?? DEFAULT_MODEL.model_revision ?? null) as string | null,
    diffusers_version_or_commit: diffusersRevision == null ? null : String(diffusersRevision),
    backend: backend ?? (typeof raw.backend === 'string' ? raw.backend : null),
    model_path: (raw.model_path ?? null) as string | null,
    hf_cache_path: (raw.hf_cache_path ?? null) as string | null,
    device: (raw.device ?? gpu?.selected_device ?? backend?.device ?? null) as string | null,
    dtype: (raw.dtype ?? backend?.dtype ?? DEFAULT_MODEL.dtype) as string,
    memory_mode: fromWireMemoryMode(String(raw.memory_mode ?? 'auto')),
    requested_memory_mode: fromWireMemoryMode(String(raw.requested_memory_mode ?? 'auto')),
    auto_memory_selection: autoMemory,
    error: typeof raw.error === 'string' ? raw.error : null,
  }
}

function normalizeJob(raw: Record<string, unknown>): Job {
  const error = raw.error
  const errorMessage = typeof error === 'string' ? error : error && typeof error === 'object' ? String((error as Record<string, unknown>).message ?? '') : undefined
  const status = String(raw.status ?? raw.state ?? 'queued') as Job['state']
  return {
    ...raw,
    id: String(raw.id),
    state: status,
    status,
    phase: String(raw.phase ?? status),
    request: raw.request as Job['request'],
    message: (raw.message ?? errorMessage ?? null) as string | null,
    error: errorMessage ?? null,
    history_id: raw.history_id as string | null | undefined,
    audio_url: (raw.audio_url ?? null) as string | null,
  }
}

function normalizeHistory(raw: Record<string, unknown>): HistoryItem {
  const id = String(raw.id ?? '')
  const audio = `${API_BASE}/api/history/${encodeURIComponent(id)}/audio`
  // The backend currently flattens history metadata. Accept an equivalent
  // nested metadata object too, while preserving both requested and effective
  // memory modes for exact reuse.
  const nestedMetadata = raw.metadata && typeof raw.metadata === 'object' ? raw.metadata as Record<string, unknown> : null
  const metadata = {
    ...(nestedMetadata ?? raw),
    ...(raw.memory_mode !== undefined && nestedMetadata?.memory_mode === undefined ? { memory_mode: raw.memory_mode } : {}),
    ...(raw.requested_memory_mode !== undefined && nestedMetadata?.requested_memory_mode === undefined ? { requested_memory_mode: raw.requested_memory_mode } : {}),
  } as HistoryItem['metadata']
  return {
    ...raw,
    id,
    created_at: String(raw.created_at ?? new Date().toISOString()),
    caption: String(raw.caption ?? ''),
    lyrics: String(raw.lyrics ?? ''),
    seed: Number(raw.seed ?? 0),
    requested_duration: raw.requested_duration == null ? undefined : Number(raw.requested_duration),
    actual_duration: Number(raw.actual_duration ?? 0) || undefined,
    type: (raw.type ?? 'full') as HistoryItem['type'],
    instrumental: typeof raw.instrumental === 'boolean' ? raw.instrumental : undefined,
    metadata,
    schema_version: Number(raw.schema_version ?? 0),
    run:
      raw.run && typeof raw.run === 'object'
        ? raw.run as HistoryItem['run']
        : undefined,
    artifacts: Array.isArray(raw.artifacts)
      ? raw.artifacts
        .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
        .map(normalizeArtifact)
      : undefined,
    provenance:
      raw.provenance && typeof raw.provenance === 'object'
        ? raw.provenance as HistoryItem['provenance']
        : undefined,
    audio_url: String(raw.audio_url ?? audio),
    download_url: String(raw.download_url ?? audio),
  }
}

function normalizeSettings(raw: Record<string, unknown>): Settings {
  const modelSource = raw.model_source === 'local' || raw.model_source === 'hub' ? raw.model_source : DEFAULT_SETTINGS.model_source
  return {
    ...DEFAULT_SETTINGS,
    ...raw,
    model_path: String(raw.model_path ?? DEFAULT_SETTINGS.model_path),
    hf_cache_path: String(raw.hf_cache_path ?? DEFAULT_SETTINGS.hf_cache_path),
    device: String(raw.device ?? DEFAULT_SETTINGS.device),
    memory_mode: (fromWireMemoryMode(String(raw.memory_mode ?? 'auto')) ?? 'auto') as Settings['memory_mode'],
    output_dir: String(raw.output_dir ?? DEFAULT_SETTINGS.output_dir),
    log_dir: String(raw.log_dir ?? DEFAULT_SETTINGS.log_dir ?? ''),
    history_retention: (raw.history_retention === 'last_50' || raw.history_retention === 'last_10' ? raw.history_retention : 'keep_all') as Settings['history_retention'],
    restart_required: Boolean(raw.restart_required ?? false),
    model_reload_required: Boolean(raw.model_reload_required ?? false),
    changed_fields: Array.isArray(raw.changed_fields) ? raw.changed_fields.map(String) : [],
    restart_required_fields: Array.isArray(raw.restart_required_fields) ? raw.restart_required_fields.map(String) : [],
    model_reload_required_fields: Array.isArray(raw.model_reload_required_fields) ? raw.model_reload_required_fields.map(String) : [],
    model_source: modelSource,
  }
}

function normalizeInstallation(raw: Record<string, unknown>, fallbackEngineId = ''): ModelInstallation {
  const identity = raw.identity && typeof raw.identity === 'object' ? raw.identity as Record<string, unknown> : {}
  const modelId = String(raw.model_id ?? identity.model_id ?? '')
  const pinned = raw.pinned_revision ?? identity.pinned_revision ?? null
  const observed = raw.observed_revision ?? identity.observed_revision ?? null
  return {
    ...raw,
    id: String(raw.id ?? ''),
    engine_id: String(raw.engine_id ?? fallbackEngineId),
    source: String(raw.source ?? ''),
    location: raw.location == null ? null : String(raw.location),
    model_id: modelId,
    pinned_revision: pinned == null ? null : String(pinned),
    observed_revision: observed == null ? null : String(observed),
    identity: {
      model_id: modelId,
      pinned_revision: pinned == null ? null : String(pinned),
      observed_revision: observed == null ? null : String(observed),
    },
    assets: Array.isArray(raw.assets)
      ? raw.assets.filter((value): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)).map((value) => normalizeModelAsset(value, String(raw.id ?? '')))
      : undefined,
    adapter_assets: Array.isArray(raw.adapter_assets)
      ? raw.adapter_assets.filter((value): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)).map((value) => normalizeModelAsset(value, String(raw.id ?? '')))
      : undefined,
    enabled: raw.enabled == null ? true : Boolean(raw.enabled),
    usable: raw.usable == null ? true : Boolean(raw.usable),
    is_default: Boolean(raw.is_default),
  }
}

const objectRecord = (value: unknown): Record<string, unknown> => (
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
)

const nullableString = (value: unknown): string | null => value == null ? null : String(value)
const nullableNumber = (value: unknown): number | null => {
  if (value == null || value === '') return null
  const number = Number(value)
  return Number.isFinite(number) ? number : null
}
const nullableBoolean = (value: unknown): boolean | null => value == null ? null : Boolean(value)
const normalizeBasis = (value: unknown): string | Record<string, unknown> => typeof value === 'string' ? value : objectRecord(value)

function normalizeModelAsset(raw: Record<string, unknown>, fallbackInstallationId = ''): ModelAsset {
  const id = String(raw.id ?? raw.asset_id ?? '')
  const installationId = String(raw.installation_id ?? fallbackInstallationId)
  const assetKind = String(raw.asset_kind ?? raw.kind ?? 'adapter')
  const format = String(raw.format ?? raw.asset_format ?? 'peft-lora')
  const manifest = objectRecord(raw.manifest ?? raw.manifest_json)
  const producer = objectRecord(raw.producer ?? raw.producer_json)
  const immutableIdentity = objectRecord(raw.immutable_identity ?? raw.identity ?? raw.identity_json)
  const origin = objectRecord(raw.origin ?? producer.origin ?? immutableIdentity.origin)
  const licenseProvenance = objectRecord(raw.license_provenance ?? producer.license ?? immutableIdentity.license)
  return {
    ...raw,
    id,
    installation_id: installationId,
    asset_id: nullableString(raw.asset_id ?? raw.id),
    asset_kind: assetKind,
    format,
    base_installation_id: String(raw.base_installation_id ?? raw.base_model_installation_id ?? ''),
    content_sha256: String(raw.content_sha256 ?? raw.sha256 ?? ''),
    manifest_sha256: nullableString(raw.manifest_sha256 ?? raw.digest),
    digest: nullableString(raw.digest ?? raw.manifest_sha256),
    size_bytes: nullableNumber(raw.size_bytes) ?? 0,
    managed_relpath: nullableString(raw.managed_relpath ?? raw.managed_path),
    source_kind: String(raw.source_kind ?? 'managed'),
    source_locator: nullableString(raw.source_locator),
    origin,
    license_provenance: licenseProvenance,
    manifest,
    producer,
    immutable_identity: immutableIdentity,
    identity_sha256: nullableString(raw.identity_sha256),
    created_at: nullableString(raw.created_at),
    engine_id: nullableString(raw.engine_id),
    model_id: nullableString(raw.model_id),
    pinned_revision: nullableString(raw.pinned_revision),
    observed_revision: nullableString(raw.observed_revision),
    files: Array.isArray(raw.files)
      ? raw.files.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
      : [],
    kind: raw.kind == null ? assetKind : String(raw.kind),
    sha256: nullableString(raw.sha256 ?? raw.content_sha256),
  }
}

function normalizeAdapterSelection(raw: unknown): AdapterSelection {
  const record = objectRecord(raw)
  const installationId = nullableString(record.installation_id ?? record.adapter_installation_id)
  const assetId = nullableString(record.asset_id ?? record.adapter_asset_id)
  return {
    ...record,
    installation_id: installationId,
    adapter_installation_id: nullableString(record.adapter_installation_id ?? installationId),
    asset_id: assetId,
    adapter_asset_id: nullableString(record.adapter_asset_id ?? assetId),
    adapter_id: nullableString(record.adapter_id ?? assetId ?? installationId),
    scale: nullableNumber(record.scale) ?? 1,
  }
}

function normalizeLabMetrics(raw: unknown): Record<string, unknown> {
  const record = objectRecord(raw)
  const result: Record<string, unknown> = { ...record }
  // Preserve only values the server supplied.  In particular, do not derive
  // RTF or GPU measurements from other timing fields on the client.
  const aliases: Array<[string, string[]]> = [
    ['artifact_duration_seconds', ['artifact_duration_seconds', 'artifact_duration']],
    ['run_generation_seconds', ['run_generation_seconds', 'generation_seconds']],
    ['run_output_audio_seconds', ['run_output_audio_seconds', 'output_audio_seconds']],
    ['run_real_time_factor', ['run_real_time_factor', 'real_time_factor']],
    ['run_wall_seconds', ['run_wall_seconds', 'wall_seconds']],
    ['gpu_peak_allocated_bytes', ['gpu_peak_allocated_bytes']],
    ['gpu_peak_reserved_bytes', ['gpu_peak_reserved_bytes']],
    ['gpu_measurement_source', ['gpu_measurement_source']],
  ]
  for (const [canonical, candidates] of aliases) {
    const source = candidates.find((key) => record[key] !== undefined)
    if (source) result[canonical] = record[source]
  }
  return result
}

function normalizeLabReview(raw: unknown, comparisonId = '', itemId = ''): LabReview {
  const record = objectRecord(raw)
  return {
    ...record,
    id: nullableNumber(record.id) ?? undefined,
    comparison_id: nullableString(record.comparison_id ?? comparisonId),
    item_id: nullableString(record.item_id ?? itemId),
    rating: nullableNumber(record.rating),
    note: nullableString(record.note),
    favorite: nullableBoolean(record.favorite),
    created_at: nullableString(record.created_at),
    updated_at: nullableString(record.updated_at),
    reviewed_at: nullableString(record.reviewed_at),
  }
}

function normalizeLabDecision(raw: unknown, comparisonId = ''): LabDecision | null {
  if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) return null
  const record = raw as Record<string, unknown>
  return {
    ...record,
    id: nullableNumber(record.id) ?? undefined,
    comparison_id: nullableString(record.comparison_id ?? comparisonId),
    decision: nullableString(record.decision),
    item_id: nullableString(record.item_id),
    winner_item_id: nullableString(record.winner_item_id ?? record.item_id),
    adopted_item_id: nullableString(record.adopted_item_id),
    note: nullableString(record.note),
    created_at: nullableString(record.created_at),
    decided_at: nullableString(record.decided_at),
  }
}

function normalizeLabAdoption(raw: unknown, comparisonId = ''): LabAdoption | null {
  if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) return null
  const record = raw as Record<string, unknown>
  return {
    ...record,
    id: nullableNumber(record.id) ?? undefined,
    comparison_id: nullableString(record.comparison_id ?? comparisonId),
    item_id: nullableString(record.item_id),
    adopted: nullableBoolean(record.adopted),
    status: nullableString(record.status),
    note: nullableString(record.note),
    created_at: nullableString(record.created_at),
    adopted_at: nullableString(record.adopted_at),
  }
}

function normalizeLabCandidate(raw: Record<string, unknown>, index = 0): LabCandidate {
  const id = String(raw.id ?? raw.candidate_id ?? raw.artifact_id ?? raw.take_id ?? `candidate-${index + 1}`)
  const artifact = raw.artifact && typeof raw.artifact === 'object' && !Array.isArray(raw.artifact)
    ? normalizeArtifact(raw.artifact as Record<string, unknown>)
    : null
  const artifactId = nullableString(raw.artifact_id ?? artifact?.id)
  const managedAudioUrl = artifactId == null ? null : `${API_BASE}/api/artifacts/${encodeURIComponent(artifactId)}/download`
  const metrics = raw.metrics == null ? null : normalizeLabMetrics(raw.metrics)
  const timing = raw.timing == null ? null : normalizeLabMetrics(raw.timing)
  return {
    ...raw,
    id,
    candidate_id: nullableString(raw.candidate_id ?? id),
    kind: String(raw.kind ?? 'engine'),
    project_id: nullableString(raw.project_id),
    composition_id: nullableString(raw.composition_id ?? raw.composition_version_id),
    composition_version_id: nullableString(raw.composition_version_id ?? raw.composition_id),
    run_id: nullableString(raw.run_id),
    take_id: nullableString(raw.take_id),
    artifact_id: artifactId,
    label: nullableString(raw.label),
    title: nullableString(raw.title),
    engine_id: nullableString(raw.engine_id),
    task_type: nullableString(raw.task_type),
    seed: nullableNumber(raw.seed),
    requested_seed: nullableNumber(raw.requested_seed),
    resolved_seed: nullableNumber(raw.resolved_seed),
    runtime_profile_id: nullableString(raw.runtime_profile_id),
    installation_id: nullableString(raw.installation_id),
    adapter_id: nullableString(raw.adapter_id),
    adapter_installation_id: nullableString(raw.adapter_installation_id),
    adapter_asset_id: nullableString(raw.adapter_asset_id),
    adapter_scale: nullableNumber(raw.adapter_scale ?? raw.scale),
    artifact_sha256: nullableString(raw.artifact_sha256 ?? artifact?.sha256),
    artifact_size_bytes: nullableNumber(raw.artifact_size_bytes ?? artifact?.size_bytes),
    artifact_duration_seconds: nullableNumber(raw.artifact_duration_seconds ?? artifact?.audio?.duration),
    artifact,
    audio: raw.audio && typeof raw.audio === 'object' && !Array.isArray(raw.audio) ? raw.audio as Record<string, unknown> : null,
    audio_url: managedAudioUrl,
    download_url: managedAudioUrl,
    metrics,
    generation_time_seconds: nullableNumber(raw.generation_time_seconds ?? metrics?.generation_time_seconds),
    audio_duration_seconds: nullableNumber(raw.audio_duration_seconds ?? metrics?.audio_duration_seconds),
    rtf: nullableNumber(raw.rtf ?? metrics?.rtf),
    gpu: raw.gpu && typeof raw.gpu === 'object' && !Array.isArray(raw.gpu) ? raw.gpu as Record<string, unknown> : null,
    timing,
    gpu_metrics: raw.gpu_metrics && typeof raw.gpu_metrics === 'object' && !Array.isArray(raw.gpu_metrics) ? raw.gpu_metrics as Record<string, unknown> : null,
    provenance: raw.provenance && typeof raw.provenance === 'object' && !Array.isArray(raw.provenance) ? raw.provenance as LabProvenance : null,
    review: raw.review == null ? null : normalizeLabReview(raw.review),
    snapshot: raw.snapshot && typeof raw.snapshot === 'object' && !Array.isArray(raw.snapshot) ? raw.snapshot as Record<string, unknown> : null,
    snapshot_sha256: nullableString(raw.snapshot_sha256),
    created_at: nullableString(raw.created_at),
  }
}

function normalizeLabComparisonItem(raw: Record<string, unknown>, comparisonId = '', index = 0): LabComparisonItem {
  const id = String(raw.id ?? raw.item_id ?? raw.candidate_id ?? `item-${index + 1}`)
  const snapshot = objectRecord(raw.snapshot)
  const snapshotRun = objectRecord(snapshot.run)
  const snapshotArtifact = objectRecord(snapshot.artifact)
  const artifactRaw = raw.artifact && typeof raw.artifact === 'object' && !Array.isArray(raw.artifact)
    ? raw.artifact as Record<string, unknown>
    : Object.keys(snapshotArtifact).length ? snapshotArtifact : null
  const artifact = artifactRaw ? normalizeArtifact(artifactRaw) : null
  const timing = normalizeLabMetrics(raw.timing)
  const metrics = raw.metrics == null ? null : normalizeLabMetrics(raw.metrics)
  const gpuMetrics = raw.gpu_metrics && typeof raw.gpu_metrics === 'object' && !Array.isArray(raw.gpu_metrics)
    ? raw.gpu_metrics as Record<string, unknown>
    : null
  const basis = normalizeBasis(raw.basis)
  const artifactId = nullableString(raw.artifact_id ?? artifact?.id ?? snapshotArtifact.id)
  const managedAudioUrl = artifactId == null ? null : `${API_BASE}/api/artifacts/${encodeURIComponent(artifactId)}/download`
  return {
    ...raw,
    id,
    comparison_id: String(raw.comparison_id ?? comparisonId),
    ordinal: nullableNumber(raw.ordinal) ?? index,
    kind: String(raw.kind ?? 'engine'),
    candidate_id: nullableString(raw.candidate_id),
    run_id: nullableString(raw.run_id ?? snapshotRun.id),
    composition_id: nullableString(raw.composition_id ?? raw.composition_version_id ?? snapshotRun.composition_version_id),
    take_id: nullableString(raw.take_id),
    artifact_id: artifactId,
    label: nullableString(raw.label),
    title: nullableString(raw.title),
    engine_id: nullableString(raw.engine_id ?? snapshotRun.engine_id),
    installation_id: nullableString(raw.installation_id ?? snapshotRun.installation_id),
    runtime_profile_id: nullableString(raw.runtime_profile_id ?? snapshotRun.runtime_profile_id),
    adapter_installation_id: nullableString(raw.adapter_installation_id ?? snapshotRun.adapter_installation_id),
    adapter_asset_id: nullableString(raw.adapter_asset_id ?? snapshotRun.adapter_asset_id),
    adapter_scale: nullableNumber(raw.adapter_scale ?? raw.scale ?? snapshotRun.adapter_scale),
    requested_seed: nullableNumber(raw.requested_seed ?? snapshotRun.requested_seed),
    resolved_seed: nullableNumber(raw.resolved_seed ?? snapshotRun.resolved_seed),
    artifact_sha256: nullableString(raw.artifact_sha256 ?? artifact?.sha256 ?? snapshotArtifact.sha256),
    artifact_size_bytes: nullableNumber(raw.artifact_size_bytes ?? artifact?.size_bytes ?? snapshotArtifact.size_bytes),
    snapshot,
    snapshot_sha256: String(raw.snapshot_sha256 ?? ''),
    basis,
    basis_sha256: nullableString(raw.basis_sha256),
    provenance: objectRecord(raw.provenance),
    metrics,
    timing,
    rtf: nullableNumber(raw.rtf ?? raw.run_real_time_factor),
    run_generation_seconds: nullableNumber(raw.run_generation_seconds ?? timing.run_generation_seconds),
    run_output_audio_seconds: nullableNumber(raw.run_output_audio_seconds ?? timing.run_output_audio_seconds),
    run_real_time_factor: nullableNumber(raw.run_real_time_factor ?? timing.run_real_time_factor),
    run_wall_seconds: nullableNumber(raw.run_wall_seconds ?? timing.run_wall_seconds),
    gpu_peak_allocated_bytes: nullableNumber(raw.gpu_peak_allocated_bytes ?? gpuMetrics?.gpu_peak_allocated_bytes),
    gpu_peak_reserved_bytes: nullableNumber(raw.gpu_peak_reserved_bytes ?? gpuMetrics?.gpu_peak_reserved_bytes),
    gpu_measurement_source: nullableString(raw.gpu_measurement_source ?? gpuMetrics?.gpu_measurement_source),
    gpu_metrics: gpuMetrics,
    artifact,
    audio: raw.audio && typeof raw.audio === 'object' && !Array.isArray(raw.audio)
      ? raw.audio as Record<string, unknown>
      : artifact?.audio ?? (snapshotArtifact.audio && typeof snapshotArtifact.audio === 'object' ? snapshotArtifact.audio as Record<string, unknown> : null),
    audio_url: managedAudioUrl,
    download_url: managedAudioUrl,
    review: raw.review == null ? null : normalizeLabReview(raw.review, comparisonId, id),
    created_at: String(raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeLabComparison(raw: Record<string, unknown>, index = 0): LabComparison {
  const id = String(raw.id ?? raw.comparison_id ?? `comparison-${index + 1}`)
  const rawItems = Array.isArray(raw.items)
    ? raw.items
    : Array.isArray(raw.candidates) ? raw.candidates : []
  const items = rawItems
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
    .map((item, itemIndex) => normalizeLabComparisonItem(item, id, itemIndex))
  const rawReviews = Array.isArray(raw.reviews) ? raw.reviews : []
  const reviews = rawReviews
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
    .map((item) => normalizeLabReview(item, id))
  if (!reviews.length) {
    reviews.push(...items.filter((item) => item.review != null).map((item) => normalizeLabReview(item.review, id, item.id)))
  }
  const rawAdoptions = Array.isArray(raw.adoptions)
    ? raw.adoptions
    : Array.isArray(raw.adoption) ? raw.adoption : []
  const adoptions = rawAdoptions
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
    .map((item) => normalizeLabAdoption(item, id))
    .filter((item): item is LabAdoption => item !== null)
  return {
    ...raw,
    id,
    project_id: nullableString(raw.project_id),
    composition_id: nullableString(raw.composition_id ?? raw.composition_version_id),
    composition_version_id: nullableString(raw.composition_version_id ?? raw.composition_id),
    name: nullableString(raw.name),
    title: nullableString(raw.title),
    kind: String(raw.kind ?? 'engine'),
    comparison_family: nullableString(raw.comparison_family),
    basis: normalizeBasis(raw.basis),
    basis_sha256: String(raw.basis_sha256 ?? ''),
    items,
    reviews,
    decision: normalizeLabDecision(raw.decision, id),
    adoption: normalizeLabAdoption(raw.adoption, id),
    adoptions,
    created_at: String(raw.created_at ?? new Date().toISOString()),
    updated_at: String(raw.updated_at ?? raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeLabEvent(raw: Record<string, unknown>, comparisonId = '', index = 0): LabComparisonEvent {
  const payload = objectRecord(raw.payload ?? raw.data)
  return {
    ...raw,
    id: nullableNumber(raw.id) ?? index,
    comparison_id: String(raw.comparison_id ?? comparisonId),
    item_id: nullableString(raw.item_id),
    event_type: nullableString(raw.event_type ?? raw.type),
    event_kind: nullableString(raw.event_kind),
    rating: nullableNumber(raw.rating),
    note: nullableString(raw.note),
    favorite: nullableBoolean(raw.favorite),
    decision: nullableString(raw.decision),
    winner_item_id: nullableString(raw.winner_item_id),
    adopted: nullableBoolean(raw.adopted),
    payload,
    data: payload,
    message: nullableString(raw.message),
    created_at: String(raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeAssetResult(raw: unknown, fallbackInstallationId = ''): ModelAsset {
  return normalizeModelAsset(objectRecord(raw), fallbackInstallationId)
}

function normalizeComparisonResult(raw: unknown): LabComparison {
  return normalizeLabComparison(objectRecord(raw))
}

function normalizeReviewResult(raw: unknown, comparisonId = '', itemId = ''): LabReview | LabComparison {
  const record = objectRecord(raw)
  return Array.isArray(record.items) || Array.isArray(record.candidates) || record.basis_sha256 !== undefined
    ? normalizeLabComparison(record)
    : normalizeLabReview(record, comparisonId, itemId)
}

function normalizeDecisionResult(raw: unknown, comparisonId = ''): LabDecision | LabComparison {
  const record = objectRecord(raw)
  return Array.isArray(record.items) || Array.isArray(record.candidates) || record.basis_sha256 !== undefined
    ? normalizeLabComparison(record)
    : normalizeLabDecision(record, comparisonId) ?? { comparison_id: comparisonId }
}

function normalizeAdoptionResult(raw: unknown, comparisonId = ''): LabAdoption | LabComparison {
  const record = objectRecord(raw)
  return Array.isArray(record.items) || Array.isArray(record.candidates) || record.basis_sha256 !== undefined
    ? normalizeLabComparison(record)
    : normalizeLabAdoption(record, comparisonId) ?? { comparison_id: comparisonId }
}

function buildLabQuery(filters: Record<string, unknown> = {}): string {
  const params = new URLSearchParams()
  const aliases: Record<string, string> = {
    project_id: 'project_id',
    composition_id: 'composition_id',
    composition_version_id: 'composition_version_id',
    engine_id: 'engine_id',
    runtime_profile_id: 'runtime_profile_id',
    kind: 'kind',
    limit: 'limit',
  }
  for (const [key, wireKey] of Object.entries(aliases)) {
    const value = filters[key]
    if (value != null && value !== '') params.set(wireKey, String(value))
  }
  if (filters.limit != null && filters.limit !== '') {
    const limit = Number(filters.limit)
    if (Number.isFinite(limit)) params.set('limit', String(Math.max(1, Math.min(1000, Math.floor(limit)))))
  }
  const suffix = params.toString()
  return suffix ? `?${suffix}` : ''
}

function comparisonCandidateIds(payload: LabComparisonCreateRequest): string[] {
  if (Array.isArray(payload.candidate_ids)) return payload.candidate_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0).map((id) => id.trim())
  if (Array.isArray(payload.item_ids)) return payload.item_ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0).map((id) => id.trim())
  if (Array.isArray(payload.candidates)) {
    return payload.candidates.map((candidate) => typeof candidate === 'string' ? candidate : candidate.id ?? candidate.candidate_id ?? candidate.artifact_id ?? null).filter((id): id is string => typeof id === 'string' && id.trim().length > 0).map((id) => id.trim())
  }
  return []
}

function buildComparisonCreatePayload(payload: LabComparisonCreateRequest): Record<string, unknown> {
  const ids = comparisonCandidateIds(payload)
  const body: Record<string, unknown> = {
    candidate_ids: ids,
    kind: payload.kind,
    basis: payload.basis ?? 'composition',
  }
  if (payload.project_id != null) body.project_id = payload.project_id
  const compositionId = payload.composition_version_id ?? payload.composition_id
  if (compositionId != null) {
    body[payload.composition_version_id != null ? 'composition_version_id' : 'composition_id'] = compositionId
  }
  if (payload.name != null) body.name = payload.name
  if (payload.title != null) body.title = payload.title
  // ``dimension`` is an additive alias supported by the Model Lab route. It
  // is intentionally omitted when absent so strict older servers keep
  // accepting the canonical payload.
  const dimension = (payload as LabComparisonCreateRequest & { dimension?: LabComparisonKind }).dimension
  if (dimension) body.dimension = dimension
  return body
}

function buildImportPayload(payload: Record<string, unknown>): Record<string, unknown> {
  const allowed = [
    'installation_id', 'id', 'engine_id', 'model_id', 'source', 'location',
    'source_path', 'pinned_revision', 'expected_sha256',
    'expected_manifest_sha256', 'base_installation_id', 'label', 'asset_id',
    'origin', 'origin_status', 'origin_locator', 'license', 'license_status',
    'license_spdx_id', 'license_name', 'license_url', 'path', 'asset_kind', 'format', 'content_sha256', 'size_bytes',
    'managed_relpath', 'source_kind', 'source_locator', 'manifest', 'producer',
    'immutable_identity',
  ]
  return Object.fromEntries(allowed.filter((key) => payload[key] !== undefined).map((key) => [key, payload[key]]))
}

function buildWinnerPayload(payload: LabDecisionRequest | string): Record<string, unknown> {
  if (typeof payload === 'string') return { item_id: payload }
  const body: Record<string, unknown> = {}
  if (payload.winner_item_id != null) body.winner_item_id = payload.winner_item_id
  else if (payload.item_id != null) body.item_id = payload.item_id
  else if ((payload as LabDecisionRequest & { candidate_id?: string }).candidate_id != null) body.candidate_id = (payload as LabDecisionRequest & { candidate_id?: string }).candidate_id
  else if ((payload as LabDecisionRequest & { winner_id?: string }).winner_id != null) body.winner_id = (payload as LabDecisionRequest & { winner_id?: string }).winner_id
  if (payload.decision !== undefined) body.decision = payload.decision
  if (payload.note !== undefined) body.note = payload.note
  return body
}

function buildAdoptionPayload(payload?: LabAdoptionRequest | string): Record<string, unknown> {
  if (typeof payload === 'string') return { item_id: payload }
  if (!payload) return {}
  const body: Record<string, unknown> = {}
  if (payload.item_id != null) body.item_id = payload.item_id
  else if (payload.candidate_id != null) body.candidate_id = payload.candidate_id
  else if (payload.winner_id != null) body.winner_id = payload.winner_id
  if (payload.adopted !== undefined) body.adopted = payload.adopted
  if (payload.note !== undefined) body.note = payload.note
  return body
}

function normalizeRuntimeProfile(raw: Record<string, unknown>, fallbackEngineId = ''): RuntimeProfile {
  const capabilities = raw.capabilities && typeof raw.capabilities === 'object' ? raw.capabilities as Record<string, unknown> : {}
  return {
    ...raw,
    id: String(raw.id ?? ''),
    engine_id: String(raw.engine_id ?? fallbackEngineId),
    adapter_id: String(raw.adapter_id ?? ''),
    device_family: String(raw.device_family ?? ''),
    device: String(raw.device ?? ''),
    dtype: String(raw.dtype ?? ''),
    memory_mode: String(raw.memory_mode ?? ''),
    execution_mode: String(raw.execution_mode ?? 'in_process'),
    runtime_kind: String(raw.runtime_kind ?? 'python'),
    environment: raw.environment == null ? null : String(raw.environment),
    python_executable: raw.python_executable == null ? null : String(raw.python_executable),
    resource_class: String(raw.resource_class ?? 'gpu'),
    max_concurrency: Math.max(1, Number(raw.max_concurrency ?? 1)),
    reserved_vram_gb: raw.reserved_vram_gb == null ? null : Number(raw.reserved_vram_gb),
    vram_headroom_gb: raw.vram_headroom_gb == null ? null : Number(raw.vram_headroom_gb),
    exclusive_device: raw.exclusive_device == null ? true : Boolean(raw.exclusive_device),
    capabilities,
    enabled: raw.enabled == null ? true : Boolean(raw.enabled),
    is_default: Boolean(raw.is_default),
  }
}

function normalizeEngineDiscovery(raw: unknown): EngineDiscoveryResponse {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ...DEFAULT_ENGINE_DISCOVERY, engines: [] }
  }

  const record = raw as Record<string, unknown>
  const rawEngines = Array.isArray(record.engines)
    ? record.engines
    : []

  const engines = rawEngines
    .filter((item): item is Record<string, unknown> =>
      Boolean(item) && typeof item === 'object' && !Array.isArray(item))
    .map((item) => {
      const definition =
        item.definition && typeof item.definition === 'object'
          ? item.definition as Record<string, unknown>
          : {}
      const installation =
        item.installation && typeof item.installation === 'object'
          ? item.installation as Record<string, unknown>
          : {}
      const identity =
        installation.identity && typeof installation.identity === 'object'
          ? installation.identity as Record<string, unknown>
          : {}
      const runtime =
        item.runtime_profile && typeof item.runtime_profile === 'object'
          ? item.runtime_profile as Record<string, unknown>
          : {}
      const capabilities =
        item.capabilities && typeof item.capabilities === 'object'
          ? item.capabilities as Record<string, unknown>
          : {}
      const limits =
        definition.limits && typeof definition.limits === 'object'
          ? definition.limits as Record<string, unknown>
          : {}

      const taskSource = Array.isArray(item.tasks) ? item.tasks : Array.isArray(definition.tasks) ? definition.tasks : []
      const normalizedTasks: TaskDefinition[] = taskSource
        ? taskSource.filter((task): task is Record<string, unknown> => Boolean(task) && typeof task === 'object' && !Array.isArray(task)).map((task) => ({
          id: String(task.id ?? task.task_type ?? ''),
          display_name: String(task.display_name ?? task.name ?? task.id ?? ''),
          schema_version: Number(task.schema_version ?? task.task_schema_version ?? 1),
          task_schema_version: task.task_schema_version == null ? null : Number(task.task_schema_version),
          limits: task.limits && typeof task.limits === 'object' ? task.limits as TaskDefinition['limits'] : {},
          capabilities: task.capabilities && typeof task.capabilities === 'object' ? task.capabilities as Record<string, unknown> : undefined,
          input_schema: task.input_schema && typeof task.input_schema === 'object' ? task.input_schema as Record<string, unknown> : null,
          ...task,
        }))
        : []
      const normalizedInstallations: ModelInstallation[] = Array.isArray(item.installations)
        ? item.installations.filter((value): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)).map((value) => normalizeInstallation(value, String(definition.id ?? '')))
        : []
      const normalizedProfiles: RuntimeProfile[] = Array.isArray(item.runtime_profiles)
        ? item.runtime_profiles.filter((value): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)).map((value) => normalizeRuntimeProfile(value, String(definition.id ?? '')))
        : []
      const normalizedComponents: EngineComponent[] = Array.isArray(item.components)
        ? item.components.filter((value): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)).map((value) => ({ ...value, role: String(value.role ?? ''), installation_id: String(value.installation_id ?? '') }))
        : []

      return {
        definition: {
          ...definition,
          id: String(definition.id ?? ''),
          display_name: String(definition.display_name ?? ''),
          task_type: String(definition.task_type ?? ''),
          task_schema_version: Number(
            definition.task_schema_version ?? 1,
          ),
          limits: {
            min_duration_seconds:
              limits.min_duration_seconds == null
                ? null
                : Number(limits.min_duration_seconds),
            max_duration_seconds:
              limits.max_duration_seconds == null
                ? null
                : Number(limits.max_duration_seconds),
            preview_duration_seconds:
              limits.preview_duration_seconds == null
                ? null
                : Number(limits.preview_duration_seconds),
          },
          tasks: normalizedTasks,
        },
        installation: normalizeInstallation(installation, String(definition.id ?? '')),
        runtime_profile: normalizeRuntimeProfile(runtime, String(definition.id ?? '')),
        capabilities: {
          ...capabilities,
          max_concurrency: Math.max(
            1,
            Number(capabilities.max_concurrency ?? 1),
          ),
          streaming: Boolean(capabilities.streaming),
          interruptible: Boolean(capabilities.interruptible),
          requires_explicit_load: Boolean(
            capabilities.requires_explicit_load,
          ),
          device_families: Array.isArray(capabilities.device_families)
            ? capabilities.device_families.map(String)
            : [],
          output_media_types: Array.isArray(capabilities.output_media_types)
            ? capabilities.output_media_types.map(String)
            : [],
        },
        tasks: normalizedTasks,
        installations: normalizedInstallations,
        runtime_profiles: normalizedProfiles,
        components: normalizedComponents,
      } satisfies EngineDiscoveryItem
    })

  return {
    schema_version: Number(record.schema_version ?? 1),
    default_engine_id: String(
      record.default_engine_id
        ?? DEFAULT_ENGINE_DISCOVERY.default_engine_id,
    ),
    engines,
    studio_default_engine_id: typeof record.studio_default_engine_id === 'string' ? record.studio_default_engine_id : null,
  }
}

function normalizeDownloadStatus(raw: Record<string, unknown>): ModelDownloadStatus {
  const error = raw.error
  return {
    ...raw,
    state: (raw.state ?? raw.status ?? 'idle') as ModelDownloadStatus['state'],
    destination: (raw.destination ?? raw.model_path ?? null) as string | null,
    cache_path: (raw.cache_path ?? raw.hf_cache_path ?? null) as string | null,
    hf_cache_path: (raw.hf_cache_path ?? raw.cache_path ?? null) as string | null,
    progress: raw.progress == null ? null : Number(raw.progress),
    message: (raw.message ?? null) as string | null,
    error: typeof error === 'string' ? error : error && typeof error === 'object' ? error as ModelDownloadStatus['error'] : null,
  }
}

const arrayPayload = (value: unknown, keys: string[]): Record<string, unknown>[] => {
  if (Array.isArray(value)) return value.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>
    for (const key of keys) {
      if (Array.isArray(record[key])) return record[key]!.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item))
    }
  }
  return []
}

function normalizeProject(raw: Record<string, unknown>): Project {
  const now = new Date().toISOString()
  return {
    ...raw,
    id: String(raw.id ?? ''),
    name: String(raw.name ?? 'Untitled project'),
    description: raw.description == null ? null : String(raw.description),
    created_at: String(raw.created_at ?? now),
    updated_at: String(raw.updated_at ?? raw.created_at ?? now),
  }
}

function normalizeComposition(raw: Record<string, unknown>): CompositionVersion {
  return {
    ...raw,
    id: String(raw.id ?? ''),
    project_id: String(raw.project_id ?? ''),
    version_number: Number(raw.version_number ?? 1),
    caption: String(raw.caption ?? ''),
    lyrics: String(raw.lyrics ?? ''),
    caption_sha256: String(raw.caption_sha256 ?? ''),
    lyrics_sha256: String(raw.lyrics_sha256 ?? ''),
    references: Array.isArray(raw.references) ? raw.references.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item)) : [],
    creative_snapshot: raw.creative_snapshot && typeof raw.creative_snapshot === 'object' && !Array.isArray(raw.creative_snapshot) ? raw.creative_snapshot as Record<string, unknown> : {},
    created_at: String(raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeRun(raw: Record<string, unknown>): RunResponse {
  const requestedPayload = raw.requested_payload && typeof raw.requested_payload === 'object' ? raw.requested_payload as Record<string, unknown> : (raw.task && typeof raw.task === 'object' ? raw.task as Record<string, unknown> : {})
  const requestedCompute = raw.requested_compute && typeof raw.requested_compute === 'object' ? raw.requested_compute as Record<string, unknown> : {}
  const error = raw.error && typeof raw.error === 'object' ? raw.error as Record<string, unknown> : raw.error == null ? null : { message: String(raw.error) }
  const rawAdapter = raw.adapter ?? raw.adapter_binding
  const adapter = rawAdapter && typeof rawAdapter === 'object' && !Array.isArray(rawAdapter)
    ? normalizeAdapterSelection(rawAdapter)
    : null
  const adapterSnapshot = raw.adapter_snapshot && typeof raw.adapter_snapshot === 'object' && !Array.isArray(raw.adapter_snapshot)
    ? raw.adapter_snapshot as Record<string, unknown>
    : adapter && (adapter as RunAdapterBinding).snapshot && typeof (adapter as RunAdapterBinding).snapshot === 'object' && !Array.isArray((adapter as RunAdapterBinding).snapshot)
      ? (adapter as RunAdapterBinding).snapshot as Record<string, unknown>
      : null
  return {
    ...raw,
    id: String(raw.id ?? ''),
    project_id: raw.project_id == null ? null : String(raw.project_id),
    composition_version_id: raw.composition_version_id == null ? null : String(raw.composition_version_id),
    engine_id: String(raw.engine_id ?? ''),
    installation_id: String(raw.installation_id ?? ''),
    task_type: String(raw.task_type ?? raw.task_id ?? ''),
    requested_payload: requestedPayload,
    effective_payload: raw.effective_payload && typeof raw.effective_payload === 'object' ? raw.effective_payload as Record<string, unknown> : null,
    runtime_profile_id: String(raw.runtime_profile_id ?? (raw.runtime && typeof raw.runtime === 'object' ? (raw.runtime as Record<string, unknown>).profile_id : '')),
    requested_compute: requestedCompute,
    effective_compute: raw.effective_compute && typeof raw.effective_compute === 'object' ? raw.effective_compute as Record<string, unknown> : null,
    requested_seed: raw.requested_seed == null ? null : Number(raw.requested_seed),
    resolved_seed: raw.resolved_seed == null ? null : Number(raw.resolved_seed),
    status: String(raw.status ?? 'queued'),
    timing: raw.timing && typeof raw.timing === 'object' ? raw.timing as RunResponse['timing'] : {},
    error,
    warnings: Array.isArray(raw.warnings) ? raw.warnings : [],
    provenance: raw.provenance && typeof raw.provenance === 'object' ? raw.provenance as RunResponse['provenance'] : null,
    catalog_snapshot: raw.catalog_snapshot && typeof raw.catalog_snapshot === 'object' ? raw.catalog_snapshot as Record<string, unknown> : null,
    adapter_installation_id: nullableString(raw.adapter_installation_id ?? adapter?.adapter_installation_id ?? adapter?.installation_id),
    adapter_asset_id: nullableString(raw.adapter_asset_id ?? adapter?.adapter_asset_id ?? adapter?.asset_id),
    adapter_scale: nullableNumber(raw.adapter_scale ?? adapter?.scale),
    adapter: adapter ?? (raw.adapter == null ? null : objectRecord(raw.adapter)),
    adapter_binding: raw.adapter_binding && typeof raw.adapter_binding === 'object' && !Array.isArray(raw.adapter_binding)
      ? normalizeAdapterSelection(raw.adapter_binding)
      : null,
    adapter_snapshot: adapterSnapshot,
    created_at: raw.created_at == null ? undefined : String(raw.created_at),
  }
}

function normalizeArtifact(raw: Record<string, unknown>): ArtifactRecord {
  const audio = raw.audio && typeof raw.audio === 'object' ? raw.audio as ArtifactRecord['audio'] : null
  const id = String(raw.id ?? '')
  // Playback/download is always routed through the managed artifact endpoint.
  // Never trust a filesystem path or an arbitrary URL echoed by a legacy
  // response; the artifact ID is the sole durable authority for media access.
  const managedDownloadUrl = `${API_BASE}/api/artifacts/${encodeURIComponent(id)}/download`
  return {
    ...raw,
    id,
    run_id: raw.run_id == null ? undefined : String(raw.run_id),
    take_id: raw.take_id == null ? undefined : String(raw.take_id),
    key: raw.key == null ? undefined : String(raw.key),
    kind: String(raw.kind ?? 'audio'),
    media_type: String(raw.media_type ?? 'audio/wav'),
    path: String(raw.path ?? ''),
    sha256: String(raw.sha256 ?? ''),
    size_bytes: Number(raw.size_bytes ?? 0),
    audio,
    parent_artifact_id: raw.parent_artifact_id == null ? null : String(raw.parent_artifact_id),
    lineage: raw.lineage && typeof raw.lineage === 'object' ? raw.lineage as Record<string, unknown> : {},
    download_url: managedDownloadUrl,
    audio_url: managedDownloadUrl,
  }
}

function normalizeTake(raw: Record<string, unknown>): TakeResponse {
  return {
    ...raw,
    id: String(raw.id ?? ''),
    run_id: String(raw.run_id ?? ''),
    ordinal: Number(raw.ordinal ?? raw.take_index ?? 0),
    label: raw.label == null ? null : String(raw.label),
    metadata: raw.metadata && typeof raw.metadata === 'object' ? raw.metadata as Record<string, unknown> : {},
    artifacts: Array.isArray(raw.artifacts) ? raw.artifacts.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item)).map(normalizeArtifact) : [],
    created_at: String(raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeSelection(raw: Record<string, unknown>): SelectionResponse {
  return {
    ...raw,
    id: Number(raw.id ?? 0),
    run_id: String(raw.run_id ?? ''),
    take_id: String(raw.take_id ?? ''),
    artifact_id: raw.artifact_id == null ? null : String(raw.artifact_id),
    note: raw.note == null ? null : String(raw.note),
    created_at: String(raw.created_at ?? new Date().toISOString()),
  }
}

function normalizeLineage(raw: Record<string, unknown>): LineageResponse {
  return {
    ...raw,
    run_id: String(raw.run_id ?? ''),
    parent_run_id: raw.parent_run_id == null ? null : String(raw.parent_run_id),
    parent_artifact_id: raw.parent_artifact_id == null ? null : String(raw.parent_artifact_id),
    derivation_kind: raw.derivation_kind == null ? null : String(raw.derivation_kind),
    derivation: raw.derivation && typeof raw.derivation === 'object' ? raw.derivation as Record<string, unknown> : {},
    child_run_ids: Array.isArray(raw.child_run_ids) ? raw.child_run_ids.map(String) : [],
  }
}

function normalizeRuntimeStatus(raw: Record<string, unknown>, profileId = ''): RuntimeStatus {
  const nested = raw.status && typeof raw.status === 'object' && !Array.isArray(raw.status)
    ? raw.status as Record<string, unknown>
    : {}
  return {
    ...raw,
    ...nested,
    profile_id: String(raw.profile_id ?? profileId),
    state: raw.state == null && nested.state == null && nested.lifecycle_state == null
      ? undefined
      : String(raw.state ?? nested.lifecycle_state ?? nested.state),
    ready: raw.ready == null && nested.ready == null ? undefined : Boolean(raw.ready ?? nested.ready),
    active_run_id: raw.active_run_id == null && nested.active_run_id == null ? null : String(raw.active_run_id ?? nested.active_run_id),
    instance_id: raw.instance_id == null && nested.instance_id == null ? null : String(raw.instance_id ?? nested.instance_id),
    message: raw.message == null && nested.message == null ? null : String(raw.message ?? nested.message),
    error: raw.error == null ? (nested.last_error ?? nested.error ?? null) as RuntimeStatus['error'] : raw.error as RuntimeStatus['error'],
  }
}

function normalizeRuntimeInstance(raw: Record<string, unknown>): RuntimeInstance {
  return {
    ...raw,
    instance_id: String(raw.instance_id ?? raw.id ?? ''),
    engine_id: raw.engine_id == null ? null : String(raw.engine_id),
    profile_id: raw.profile_id == null ? null : String(raw.profile_id),
    state: raw.state == null ? undefined : String(raw.state),
    pid: raw.pid == null ? null : Number(raw.pid),
    python_executable: raw.python_executable == null ? null : String(raw.python_executable),
    created_at: raw.created_at == null ? null : String(raw.created_at),
    updated_at: raw.updated_at == null ? null : String(raw.updated_at),
  }
}

function buildLoadPayload(payload?: Partial<{
  model_id: string
  model_path: string
  hf_cache_path: string
  memory_mode: string
  device: string
  dtype: string
  model_source: ModelSource
}>): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model_id: payload?.model_id,
    hf_cache_path: payload?.hf_cache_path || null,
    memory_mode: toWireMemoryMode(payload?.memory_mode),
    device: payload?.device,
    dtype: payload?.dtype,
  }
  if (payload?.model_source === 'hub') {
    body.local_path = null
  } else if (payload?.model_source === 'local') {
    body.local_path = payload.model_path?.trim() ? payload.model_path : null
  } else if (payload?.model_path?.trim()) {
    body.local_path = payload.model_path
  }
  return body
}

export const api = {
  getEngineDiscovery: (): Promise<EngineDiscoveryResponse> =>
    request<unknown>('/api/engines')
      .then(normalizeEngineDiscovery),
  getEngineCapabilities: (
    engineId: string,
  ): Promise<EngineCapabilitiesResponse> =>
    request<EngineCapabilitiesResponse>(
      `/api/engines/${encodeURIComponent(engineId)}/capabilities`,
    ),
  getEngineTasks: (engineId: string): Promise<{ engine_id: string; tasks: TaskDefinition[] }> =>
    request<Record<string, unknown>>(`/api/engines/${encodeURIComponent(engineId)}/tasks`).then((raw) => ({
      engine_id: String(raw.engine_id ?? engineId),
      tasks: Array.isArray(raw.tasks)
        ? raw.tasks.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object' && !Array.isArray(item)).map((item) => ({
            ...item,
            id: String(item.id ?? item.task_type ?? ''),
            display_name: String(item.display_name ?? item.name ?? item.id ?? ''),
            schema_version: Number(item.schema_version ?? item.task_schema_version ?? 1),
            limits: item.limits && typeof item.limits === 'object' ? item.limits as TaskDefinition['limits'] : {},
          }))
        : [],
    })),
  getSystem: (): Promise<SystemInfo> => request<Record<string, unknown>>('/api/system').then(normalizeSystem),
  getModelStatus: (): Promise<ModelStatus> => request<Record<string, unknown>>('/api/model/status').then(normalizeModel),
  loadModel: (payload?: Partial<{
    model_id: string
    model_path: string
    hf_cache_path: string
    memory_mode: string
    device: string
    dtype: string
    model_source: ModelSource
  }>) => request<Record<string, unknown>>('/api/model/load', {
    method: 'POST',
    body: JSON.stringify(buildLoadPayload(payload)),
  }).then(normalizeModel),
  unloadModel: () => request<Record<string, unknown>>('/api/model/unload', { method: 'POST', body: JSON.stringify({}) }).then(normalizeModel),
  startModelDownload: (payload?: Partial<{ model_id: string; model_path: string; hf_cache_path: string }>) => request<Record<string, unknown>>('/api/model/download', {
    method: 'POST',
    body: JSON.stringify({
      model_id: payload?.model_id,
      local_path: payload?.model_path?.trim() ? payload.model_path : null,
      hf_cache_path: payload?.hf_cache_path || null,
    }),
  }).then(normalizeModel),
  getModelDownloadStatus: (): Promise<ModelDownloadStatus> => request<Record<string, unknown>>('/api/model/download/status').then(normalizeDownloadStatus),
  /** Import an adapter through the server-owned managed handoff. */
  importAdapter: (payload: ModelInstallationAssetCreate | Record<string, unknown>): Promise<ModelAsset> => request<unknown>('/api/model-installations/import', {
    method: 'POST',
    body: JSON.stringify(buildImportPayload(payload as Record<string, unknown>)),
  }).then((raw) => normalizeAssetResult(raw)),
  /** Explicit spelling for callers that treat the imported row as an asset. */
  importModelInstallationAsset: (payload: ModelInstallationAssetCreate | Record<string, unknown>): Promise<ModelAsset> => request<unknown>('/api/model-installations/import', {
    method: 'POST',
    body: JSON.stringify(buildImportPayload(payload as Record<string, unknown>)),
  }).then((raw) => normalizeAssetResult(raw)),
  importModelInstallation: (payload: ModelInstallationAssetCreate | Record<string, unknown>): Promise<ModelAsset> => request<unknown>('/api/model-installations/import', {
    method: 'POST',
    body: JSON.stringify(buildImportPayload(payload as Record<string, unknown>)),
  }).then((raw) => normalizeAssetResult(raw)),
  getModelAsset: (assetId: string): Promise<ModelAsset> => request<unknown>(`/api/lab/assets/${encodeURIComponent(assetId)}`).then((raw) => normalizeAssetResult(raw)),
  getModelInstallationAsset: (installationId: string): Promise<ModelAsset> => request<unknown>(`/api/lab/model-installations/${encodeURIComponent(installationId)}`).then((raw) => normalizeAssetResult(raw, installationId)),
  getAsset: (assetId: string): Promise<ModelAsset> => request<unknown>(`/api/lab/assets/${encodeURIComponent(assetId)}`).then((raw) => normalizeAssetResult(raw)),
  getModelAssetDetail: (assetId: string): Promise<ModelAsset> => request<unknown>(`/api/lab/assets/${encodeURIComponent(assetId)}`).then((raw) => normalizeAssetResult(raw)),
  getAdapterAsset: (assetId: string): Promise<ModelAsset> => request<unknown>(`/api/lab/assets/${encodeURIComponent(assetId)}`).then((raw) => normalizeAssetResult(raw)),
  getModelInstallation: (installationId: string): Promise<ModelInstallation> => request<Record<string, unknown>>(`/api/model-installations/${encodeURIComponent(installationId)}`).then((raw) => normalizeInstallation(raw)),
  getModelInstallationDetail: (installationId: string): Promise<ModelInstallation> => request<Record<string, unknown>>(`/api/model-installations/${encodeURIComponent(installationId)}`).then((raw) => normalizeInstallation(raw)),
  getProjects: async (limit = 100): Promise<Project[]> => {
    const result = await request<unknown>(`/api/projects?limit=${Math.max(1, Math.min(1000, limit))}`)
    return arrayPayload(result, ['projects', 'items']).map(normalizeProject)
  },
  createProject: (payload: { name: string; description?: string | null }): Promise<Project> =>
    request<Record<string, unknown>>('/api/projects', { method: 'POST', body: JSON.stringify(payload) }).then(normalizeProject),
  getProject: (id: string): Promise<Project> => request<Record<string, unknown>>(`/api/projects/${encodeURIComponent(id)}`).then(normalizeProject),
  updateProject: (id: string, payload: { name?: string; description?: string | null }): Promise<Project> =>
    request<Record<string, unknown>>(`/api/projects/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(payload) }).then(normalizeProject),
  deleteProject: (id: string) => request<void>(`/api/projects/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listCompositions: async (projectId: string): Promise<CompositionVersion[]> => {
    const result = await request<unknown>(`/api/projects/${encodeURIComponent(projectId)}/compositions`)
    return arrayPayload(result, ['compositions', 'items', 'versions']).map(normalizeComposition)
  },
  getComposition: (id: string): Promise<CompositionVersion> => request<Record<string, unknown>>(`/api/compositions/${encodeURIComponent(id)}`).then(normalizeComposition),
  createComposition: (projectId: string, payload: { caption: string; lyrics: string; references?: Array<Record<string, unknown>>; creative_snapshot?: Record<string, unknown> }): Promise<CompositionVersion> =>
    request<Record<string, unknown>>(`/api/projects/${encodeURIComponent(projectId)}/compositions`, {
      method: 'POST',
      body: JSON.stringify({ caption: payload.caption, lyrics: payload.lyrics, references: payload.references ?? [], creative_snapshot: payload.creative_snapshot ?? {} }),
    }).then(normalizeComposition),
  /** List server-derived, completed audio candidates available to the Lab. */
  listLabCandidates: async (filters: LabCandidateFilters = {}): Promise<LabCandidate[]> => {
    const result = await request<unknown>(`/api/lab/candidates${buildLabQuery(filters)}`)
    return arrayPayload(result, ['candidates', 'items']).map((raw, index) => normalizeLabCandidate(raw, index))
  },
  getLabCandidates: async (filters: LabCandidateFilters = {}): Promise<LabCandidate[]> => {
    const result = await request<unknown>(`/api/lab/candidates${buildLabQuery(filters)}`)
    return arrayPayload(result, ['candidates', 'items']).map((raw, index) => normalizeLabCandidate(raw, index))
  },
  listCandidates: async (filters: LabCandidateFilters = {}): Promise<LabCandidate[]> => {
    const result = await request<unknown>(`/api/lab/candidates${buildLabQuery(filters)}`)
    return arrayPayload(result, ['candidates', 'items']).map((raw, index) => normalizeLabCandidate(raw, index))
  },
  /** Persist a comparison from candidate IDs; all snapshots remain server-owned. */
  createLabComparison: (payload: LabComparisonCreateRequest): Promise<LabComparison> => request<unknown>('/api/lab/comparisons', {
    method: 'POST',
    body: JSON.stringify(buildComparisonCreatePayload(payload)),
  }).then(normalizeComparisonResult),
  createComparison: (payload: LabComparisonCreateRequest): Promise<LabComparison> => request<unknown>('/api/lab/comparisons', {
    method: 'POST',
    body: JSON.stringify(buildComparisonCreatePayload(payload)),
  }).then(normalizeComparisonResult),
  listLabComparisons: async (filters: LabCandidateFilters = {}): Promise<LabComparison[]> => {
    const result = await request<unknown>(`/api/lab/comparisons${buildLabQuery(filters)}`)
    return arrayPayload(result, ['comparisons', 'items']).map((raw, index) => normalizeLabComparison(raw, index))
  },
  getLabComparisons: async (filters: LabCandidateFilters = {}): Promise<LabComparison[]> => {
    const result = await request<unknown>(`/api/lab/comparisons${buildLabQuery(filters)}`)
    return arrayPayload(result, ['comparisons', 'items']).map((raw, index) => normalizeLabComparison(raw, index))
  },
  listComparisons: async (filters: LabCandidateFilters = {}): Promise<LabComparison[]> => {
    const result = await request<unknown>(`/api/lab/comparisons${buildLabQuery(filters)}`)
    return arrayPayload(result, ['comparisons', 'items']).map((raw, index) => normalizeLabComparison(raw, index))
  },
  getLabComparison: (comparisonId: string): Promise<LabComparison> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}`).then(normalizeComparisonResult),
  getLabComparisonDetail: (comparisonId: string): Promise<LabComparison> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}`).then(normalizeComparisonResult),
  getComparison: (comparisonId: string): Promise<LabComparison> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}`).then(normalizeComparisonResult),
  getComparisonDetail: (comparisonId: string): Promise<LabComparison> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}`).then(normalizeComparisonResult),
  listLabComparisonEvents: async (comparisonId: string): Promise<LabComparisonEvent[]> => {
    const result = await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/events`)
    return arrayPayload(result, ['events', 'items']).map((raw, index) => normalizeLabEvent(raw, comparisonId, index))
  },
  getLabComparisonEvents: async (comparisonId: string): Promise<LabComparisonEvent[]> => {
    const result = await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/events`)
    return arrayPayload(result, ['events', 'items']).map((raw, index) => normalizeLabEvent(raw, comparisonId, index))
  },
  listComparisonEvents: async (comparisonId: string): Promise<LabComparisonEvent[]> => {
    const result = await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/events`)
    return arrayPayload(result, ['events', 'items']).map((raw, index) => normalizeLabEvent(raw, comparisonId, index))
  },
  getLabComparisonItem: (comparisonId: string, itemId: string): Promise<LabComparisonItem> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}`).then((raw) => normalizeLabComparisonItem(objectRecord(raw), comparisonId)),
  getComparisonItem: (comparisonId: string, itemId: string): Promise<LabComparisonItem> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}`).then((raw) => normalizeLabComparisonItem(objectRecord(raw), comparisonId)),
  /** Patch only review fields; the server returns the authoritative projection. */
  updateLabReview: (comparisonId: string, itemId: string, payload: LabReviewRequest): Promise<LabReview | LabComparison> => {
    const body: Record<string, unknown> = {}
    if (payload.rating !== undefined) body.rating = payload.rating
    if (payload.note !== undefined) body.note = payload.note
    if (payload.favorite !== undefined) body.favorite = payload.favorite
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}/review`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }).then((raw) => normalizeReviewResult(raw, comparisonId, itemId))
  },
  patchLabReview: (comparisonId: string, itemId: string, payload: LabReviewRequest): Promise<LabReview | LabComparison> => {
    const body: Record<string, unknown> = {}
    if (payload.rating !== undefined) body.rating = payload.rating
    if (payload.note !== undefined) body.note = payload.note
    if (payload.favorite !== undefined) body.favorite = payload.favorite
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}/review`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }).then((raw) => normalizeReviewResult(raw, comparisonId, itemId))
  },
  reviewLabComparisonItem: (comparisonId: string, itemId: string, payload: LabReviewRequest): Promise<LabReview | LabComparison> => {
    const body: Record<string, unknown> = {}
    if (payload.rating !== undefined) body.rating = payload.rating
    if (payload.note !== undefined) body.note = payload.note
    if (payload.favorite !== undefined) body.favorite = payload.favorite
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}/review`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }).then((raw) => normalizeReviewResult(raw, comparisonId, itemId))
  },
  reviewComparisonItem: (comparisonId: string, itemId: string, payload: LabReviewRequest): Promise<LabReview | LabComparison> => {
    const body: Record<string, unknown> = {}
    if (payload.rating !== undefined) body.rating = payload.rating
    if (payload.note !== undefined) body.note = payload.note
    if (payload.favorite !== undefined) body.favorite = payload.favorite
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}/review`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }).then((raw) => normalizeReviewResult(raw, comparisonId, itemId))
  },
  /** Record a winner decision; item IDs are the only client authority. */
  setLabWinner: (comparisonId: string, payload: LabDecisionRequest | string): Promise<LabDecision | LabComparison> => {
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, {
      method: 'PUT',
      body: JSON.stringify(buildWinnerPayload(payload)),
    }).then((raw) => normalizeDecisionResult(raw, comparisonId))
  },
  updateLabWinner: (comparisonId: string, payload: LabDecisionRequest | string): Promise<LabDecision | LabComparison> => {
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, {
      method: 'PUT',
      body: JSON.stringify(buildWinnerPayload(payload)),
    }).then((raw) => normalizeDecisionResult(raw, comparisonId))
  },
  decideLabWinner: (comparisonId: string, payload: LabDecisionRequest | string): Promise<LabDecision | LabComparison> => {
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, {
      method: 'PUT',
      body: JSON.stringify(buildWinnerPayload(payload)),
    }).then((raw) => normalizeDecisionResult(raw, comparisonId))
  },
  putLabWinner: (comparisonId: string, payload: LabDecisionRequest | string): Promise<LabDecision | LabComparison> => {
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, {
      method: 'PUT',
      body: JSON.stringify(buildWinnerPayload(payload)),
    }).then((raw) => normalizeDecisionResult(raw, comparisonId))
  },
  chooseLabWinner: (comparisonId: string, payload: LabDecisionRequest | string): Promise<LabDecision | LabComparison> => request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, {
    method: 'PUT',
    body: JSON.stringify(buildWinnerPayload(payload)),
  }).then((raw) => normalizeDecisionResult(raw, comparisonId)),
  /** Adopt the server-selected winner.  No localStorage or client score is used. */
  setLabAdoption: (comparisonId: string, payload?: LabAdoptionRequest | string): Promise<LabAdoption | LabComparison> => {
    const body = buildAdoptionPayload(payload)
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/adoption`, {
      method: 'PUT',
      ...(Object.keys(body).length ? { body: JSON.stringify(body) } : {}),
    }).then((raw) => normalizeAdoptionResult(raw, comparisonId))
  },
  updateLabAdoption: (comparisonId: string, payload?: LabAdoptionRequest | string): Promise<LabAdoption | LabComparison> => {
    const body = buildAdoptionPayload(payload)
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/adoption`, {
      method: 'PUT',
      ...(Object.keys(body).length ? { body: JSON.stringify(body) } : {}),
    }).then((raw) => normalizeAdoptionResult(raw, comparisonId))
  },
  putLabAdoption: (comparisonId: string, payload?: LabAdoptionRequest | string): Promise<LabAdoption | LabComparison> => {
    const body = buildAdoptionPayload(payload)
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/adoption`, {
      method: 'PUT',
      ...(Object.keys(body).length ? { body: JSON.stringify(body) } : {}),
    }).then((raw) => normalizeAdoptionResult(raw, comparisonId))
  },
  adoptLabWinner: (comparisonId: string, payload?: LabAdoptionRequest | string): Promise<LabAdoption | LabComparison> => {
    const body = buildAdoptionPayload(payload)
    return request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/adoption`, {
      method: 'PUT',
      ...(Object.keys(body).length ? { body: JSON.stringify(body) } : {}),
    }).then((raw) => normalizeAdoptionResult(raw, comparisonId))
  },
  submitRun: (payload: RunSubmitRequest): Promise<RunResponse> => request<Record<string, unknown>>('/api/runs', {
    method: 'POST',
    body: JSON.stringify({
      engine_id: payload.engine_id,
      task: payload.task,
      project_id: payload.project_id ?? undefined,
      composition_version_id: payload.composition_version_id ?? undefined,
      installation_id: payload.installation_id ?? undefined,
      task_type: payload.task_type ?? payload.task_id ?? undefined,
      task_id: payload.task_id ?? payload.task_type ?? undefined,
      runtime_profile_id: payload.runtime_profile_id ?? payload.runtime?.profile_id ?? undefined,
      runtime: payload.runtime ?? undefined,
      derivation: payload.derivation ?? undefined,
      adapter: payload.adapter ?? payload.adapter_selection ?? undefined,
      adapter_selection: payload.adapter_selection ?? payload.adapter ?? undefined,
      adapter_installation_id: payload.adapter_installation_id ?? payload.adapter?.adapter_installation_id ?? payload.adapter?.installation_id ?? undefined,
      adapter_asset_id: payload.adapter_asset_id ?? payload.adapter?.adapter_asset_id ?? payload.adapter?.asset_id ?? undefined,
      adapter_scale: payload.adapter_scale ?? payload.adapter?.scale ?? undefined,
    }),
  }).then(normalizeRun),
  getRun: (id: string): Promise<RunResponse> => request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(id)}`).then(normalizeRun),
  listRuns: async (filters: { project_id?: string; engine_id?: string; limit?: number } = {}): Promise<RunResponse[]> => {
    const params = new URLSearchParams()
    params.set('limit', String(Math.max(1, Math.min(1000, filters.limit ?? 100))))
    if (filters.project_id) params.set('project_id', filters.project_id)
    if (filters.engine_id) params.set('engine_id', filters.engine_id)
    const result = await request<unknown>(`/api/runs?${params.toString()}`)
    return arrayPayload(result, ['runs', 'items']).map(normalizeRun)
  },
  listRunEvents: async (runId: string): Promise<RunEventResponse[]> => {
    const result = await request<unknown>(`/api/runs/${encodeURIComponent(runId)}/events`)
    return arrayPayload(result, ['events', 'items']).map((raw) => ({
      ...raw,
      id: Number(raw.id ?? 0),
      run_id: String(raw.run_id ?? runId),
      sequence_number: Number(raw.sequence_number ?? 0),
      status: String(raw.status ?? 'queued'),
      phase: String(raw.phase ?? raw.status ?? 'queued'),
      elapsed_seconds: Number(raw.elapsed_seconds ?? 0),
      message: raw.message == null ? null : String(raw.message),
      data: raw.data && typeof raw.data === 'object' ? raw.data as Record<string, unknown> : {},
      created_at: String(raw.created_at ?? new Date().toISOString()),
    }))
  },
  cancelRun: (id: string): Promise<RunResponse> => request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: JSON.stringify({}) }).then(normalizeRun),
  retryRun: (id: string): Promise<RunResponse> => request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(id)}/retry`, { method: 'POST' }).then(normalizeRun),
  listTakes: async (runId: string): Promise<TakeResponse[]> => {
    const result = await request<unknown>(`/api/runs/${encodeURIComponent(runId)}/takes`)
    return arrayPayload(result, ['takes', 'items']).map(normalizeTake)
  },
  selectTake: (runId: string, payload: { take_id: string; artifact_id?: string | null; note?: string | null }): Promise<SelectionResponse> =>
    request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(runId)}/selection`, { method: 'POST', body: JSON.stringify(payload) }).then(normalizeSelection),
  currentSelection: (runId: string): Promise<SelectionResponse | null> => request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(runId)}/selection`).then((value) => normalizeSelection(value)).catch((error) => {
    if (error instanceof ApiRequestError && error.status === 404) return null
    if (error instanceof ApiRequestError && error.status === 409 && (
      error.payload?.details?.reason === 'no_current_selection' || /no current take selection/i.test(error.message)
    )) return null
    throw error
  }),
  getRunLineage: (runId: string): Promise<LineageResponse> => request<Record<string, unknown>>(`/api/runs/${encodeURIComponent(runId)}/lineage`).then(normalizeLineage),
  getArtifact: (artifactId: string): Promise<ArtifactRecord> => request<Record<string, unknown>>(`/api/artifacts/${encodeURIComponent(artifactId)}`).then(normalizeArtifact),
  artifactDownloadUrl: (artifactId: string): string => `${API_BASE}/api/artifacts/${encodeURIComponent(artifactId)}/download`,
  getArtifactText: async (artifactId: string): Promise<string> => {
    const response = await fetch(`${API_BASE}/api/artifacts/${encodeURIComponent(artifactId)}/download`)
    if (!response.ok) throw new ApiRequestError(response.statusText || 'Download failed', response.status)
    return response.text()
  },
  getAceMusicStatus: (): Promise<AceMusicStatus> => request<AceMusicStatus>('/api/acemusic/status'),
  getAceMusicLiveEvents: (sessionId: string, since: number): Promise<AceMusicLiveEvents> =>
    request<AceMusicLiveEvents>(`/api/acemusic/sessions/${encodeURIComponent(sessionId)}/events?since=${Math.max(0, Math.floor(since))}`),
  getAceMusicPcm: async (sessionId: string, start: number, end: number, signal?: AbortSignal): Promise<ArrayBuffer> => {
    const response = await fetch(`${API_BASE}/api/acemusic/sessions/${encodeURIComponent(sessionId)}/pcm?start=${Math.floor(start)}&end=${Math.floor(end)}`, { signal })
    if (!response.ok) throw new ApiRequestError(response.statusText || 'Live audio unavailable', response.status)
    return response.arrayBuffer()
  },
  listModelInstallations: async (engineId?: string): Promise<ModelInstallation[]> => {
    const path = engineId ? `/api/engines/${encodeURIComponent(engineId)}/installations` : '/api/model-installations'
    const result = await request<unknown>(path)
    return arrayPayload(result, ['installations', 'items']).map((raw) => normalizeInstallation(raw, engineId ?? ''))
  },
  listRuntimeProfiles: async (engineId?: string): Promise<RuntimeProfile[]> => {
    const path = engineId ? `/api/engines/${encodeURIComponent(engineId)}/runtime-profiles` : '/api/runtime-profiles'
    const result = await request<unknown>(path)
    return arrayPayload(result, ['profiles', 'runtime_profiles', 'items']).map((raw) => normalizeRuntimeProfile(raw, engineId ?? ''))
  },
  getRuntimeStatus: (): Promise<{ profiles: RuntimeStatus[]; instances: RuntimeInstance[]; scheduler?: Record<string, unknown> }> =>
    request<Record<string, unknown>>('/api/runtime/status').then((raw) => ({
      profiles: arrayPayload(raw.profiles, ['items']).map((item) => normalizeRuntimeStatus(item)),
      instances: arrayPayload(raw.instances, ['items']).map(normalizeRuntimeInstance),
      scheduler: raw.scheduler && typeof raw.scheduler === 'object' ? raw.scheduler as Record<string, unknown> : undefined,
    })),
  getRuntimeProfileStatus: (profileId: string): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/status`).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  startRuntimeProfile: (profileId: string): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/start`, { method: 'POST', body: JSON.stringify({}) }).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  loadRuntimeProfile: (profileId: string, payload: Record<string, unknown> = {}): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/load`, { method: 'POST', body: JSON.stringify({ payload }) }).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  unloadRuntimeProfile: (profileId: string, payload: Record<string, unknown> = {}): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/unload`, { method: 'POST', body: JSON.stringify({ payload }) }).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  stopRuntimeProfile: (profileId: string): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/stop`, { method: 'POST', body: JSON.stringify({}) }).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  restartRuntimeProfile: (profileId: string): Promise<RuntimeStatus> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/restart`, { method: 'POST', body: JSON.stringify({}) }).then((raw) => normalizeRuntimeStatus(raw, profileId)),
  getRuntimeProfileLogs: (profileId: string): Promise<{ profile_id: string; lines: string[] }> => request<Record<string, unknown>>(`/api/runtime/profiles/${encodeURIComponent(profileId)}/logs`).then((raw) => ({ profile_id: String(raw.profile_id ?? profileId), lines: Array.isArray(raw.lines) ? raw.lines.map(String) : [] })),
  listRuntimeInstances: async (filters: { engine_id?: string; profile_id?: string; state?: string; limit?: number } = {}): Promise<RuntimeInstance[]> => {
    const params = new URLSearchParams()
    if (filters.engine_id) params.set('engine_id', filters.engine_id)
    if (filters.profile_id) params.set('profile_id', filters.profile_id)
    if (filters.state) params.set('state', filters.state)
    if (filters.limit != null) params.set('limit', String(Math.max(1, Math.min(1000, filters.limit))))
    const result = await request<Record<string, unknown>>(`/api/runtime/instances${params.toString() ? `?${params.toString()}` : ''}`)
    return arrayPayload(result.instances, ['items']).map(normalizeRuntimeInstance)
  },
  createJob: (payload: GenerationRequest): Promise<Job> => request<Record<string, unknown>>(payload.type === 'preview' ? '/api/jobs/preview' : '/api/jobs', {
    method: 'POST',
    body: JSON.stringify({
      caption: payload.caption,
      lyrics: payload.lyrics,
      duration: payload.type === 'preview' ? 10 : payload.duration,
      seed: payload.seed,
      memory_mode: toWireMemoryMode(payload.memory_mode),
      instrumental: payload.instrumental,
      ...(payload.type === 'full' ? { type: 'full' } : {}),
    }),
  }).then(normalizeJob),
  getJob: (id: string): Promise<Job> => request<Record<string, unknown>>(`/api/jobs/${encodeURIComponent(id)}`).then(normalizeJob),
  listJobs: async (): Promise<Job[]> => {
    const result = await request<Record<string, unknown>[] | { jobs?: Record<string, unknown>[] }>('/api/jobs')
    return (Array.isArray(result) ? result : result.jobs ?? []).map(normalizeJob)
  },
  cancelJob: (id: string) => request<Record<string, unknown>>(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: JSON.stringify({}) }).then(normalizeJob),
  listHistory: async (): Promise<HistoryItem[]> => {
    const result = await request<Record<string, unknown>[] | { items?: Record<string, unknown>[]; history?: Record<string, unknown>[] }>('/api/history')
    return (Array.isArray(result) ? result : result.items ?? result.history ?? []).map(normalizeHistory)
  },
  getHistory: (id: string) => request<Record<string, unknown>>(`/api/history/${encodeURIComponent(id)}`).then(normalizeHistory),
  deleteHistory: (id: string) => request<void>(`/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getSettings: (): Promise<Settings> => request<Record<string, unknown>>('/api/settings').then(normalizeSettings),
  updateSettings: (settings: Settings) => request<Record<string, unknown>>('/api/settings', {
    method: 'PUT',
    body: JSON.stringify({
      model_id: settings.model_id,
      model_path: settings.model_path,
      hf_cache_path: settings.hf_cache_path || null,
      model_source: settings.model_source,
      output_dir: settings.output_dir,
      log_dir: settings.log_dir || null,
      history_retention: settings.history_retention ?? 'keep_all',
      device: settings.device,
      dtype: settings.dtype,
      memory_mode: toWireMemoryMode(settings.memory_mode),
      host: settings.host,
      port: settings.port,
    }),
  }).then(normalizeSettings),
  /** FastAPI sends named `phase` events; retain message as a compatibility listener. */
  subscribeJobEvents: (id: string, onEvent: (event: JobEvent) => void, onError?: () => void): (() => void) => {
    const source = new EventSource(`${API_BASE}/api/jobs/${encodeURIComponent(id)}/events`)
    const handle = (message: MessageEvent<string>) => {
      try {
        const parsed = JSON.parse(message.data) as JobEvent
        onEvent({ ...parsed, phase: parsed.phase ?? parsed.status ?? 'queued' })
      } catch {
        if (message.data) onEvent({ phase: message.data })
      }
    }
    source.addEventListener('phase', handle)
    source.addEventListener('message', handle)
    source.onerror = () => onError?.()
    return () => source.close()
  },
  checkHealth,
  fetchWithRetry,
}

export type Api = typeof api
// Named exports are convenient for lightweight Lab surfaces while the
// existing ``api`` object remains the canonical client used by the Studio.
export const importAdapter = api.importAdapter
export const getModelAsset = api.getModelAsset
export const listLabCandidates = api.listLabCandidates
export const listLabComparisons = api.listLabComparisons
export const createLabComparison = api.createLabComparison
export const getLabComparison = api.getLabComparison
export const listLabComparisonEvents = api.listLabComparisonEvents
export const updateLabReview = api.updateLabReview
export const patchLabReview = api.patchLabReview
export const reviewLabComparisonItem = api.reviewLabComparisonItem
export const setLabWinner = api.setLabWinner
export const updateLabWinner = api.updateLabWinner
export const putLabWinner = api.putLabWinner
export const setLabAdoption = api.setLabAdoption
export const updateLabAdoption = api.updateLabAdoption
export const putLabAdoption = api.putLabAdoption
export { request as apiRequest, buildLoadPayload }
