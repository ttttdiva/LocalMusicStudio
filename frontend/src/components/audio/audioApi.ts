import type { RunResponse, RunEventResponse, TakeResponse } from '../../types'

export type OperationField = { name: string; label: string; kind: 'text' | 'number' | 'select'; options?: (string | number)[]; min?: number; max?: number; step?: number; default?: string | number }
export type Operation = { id: string; label: string; group: string; engine_id: string; chunkable: boolean; description: string; fields: OperationField[] }
export type Region = { name: string; start: number; end: number }
export type AudioAsset = {
  take_index: number; id: string; run_id: string; take_id: string; history_id: string; name: string; key: string;
  engine_id: string; operation: string | null; project_id: string | null; parent_artifact_id: string | null;
  url: string; sha256: string; size_bytes: number; created_at: string; note: string; favorite: boolean; archived: boolean;
  original_available: boolean; regions: Region[]; warnings: string[];
  audio: { sample_rate: number; channels: number; duration: number; subtype: string; bit_depth: number; frames: number }
}
export type WaveformData = { peaks: number[][][]; duration: number; sample_rate: number; channels: number; peak_dbfs: number | null; rms_dbfs: number | null; clipping_ratio: number }
export type EditTask = {
  operation: string; source_artifact_id: string | null; start_seconds: number; end_seconds: number | null;
  output_mode: 'clip' | 'full'; parameters: Record<string, string | number>; target_seconds?: number;
  chunk_seconds: number; overlap_seconds: number; num_takes: number; seed: number | null;
  preview: boolean; auto_extract_vocals: boolean; isolated_vocals: boolean;
}
export type EditPlan = {
  operation: string; engine_id: string; start_seconds: number; end_seconds: number; selected_seconds: number;
  target_seconds: number; output_seconds: number; output_mode: string; instruction: string; warnings: string[];
  calls_per_take: number; chunks: { start: number; end: number; target_seconds: number; output_start: number }[];
}
export type SetupStatus = { worker_python_present: boolean; models: { id: string; enabled: boolean; files_present: boolean; missing: string[] }[]; note: string; setup_command: string; download_command: string }
export type WorkerDiagnostics = { ready: boolean; cuda?: boolean | null; gpu?: string; packages?: Record<string, string>; issues: string[] }
export type EditorDraft = { sourceId?: string; operationId?: string; parameters?: Record<string, string | number>; start?: number; end?: number; outputMode?: 'clip' | 'full'; quality?: string; target?: number; seed?: string; numTakes?: number; chunk?: number; overlap?: number; autoVocals?: boolean; isolatedVocals?: boolean; resultId?: string; zoom?: number; loop?: boolean }
const BASE = (import.meta.env.VITE_API_BASE as string | undefined)
  ?? import.meta.env.BASE_URL.replace(/\/$/, '')
export const mediaUrl = (path: string) => path.startsWith('/api/') ? `${BASE}${path}` : path

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    const details = body?.details?.errors ?? body?.details?.validation_errors ?? body?.detail
    const validation = Array.isArray(details) ? details.map((item: { msg?: string }) => item.msg).filter(Boolean).join('; ') : ''
    throw new Error(validation || body.message || body.error?.message || `Audio request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}
const json = (method: string, body: unknown, signal?: AbortSignal): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
export const audioApi = {
  setup: () => request<SetupStatus>('/api/audio/setup'),
  diagnostics: () => request<WorkerDiagnostics>('/api/audio/diagnostics', json('POST', {})),
  operations: () => request<{ operations: Operation[] }>('/api/audio/operations'),
  assets: (offset = 0) => request<AudioAsset[]>(`/api/audio/assets?limit=500&offset=${Math.max(0, Math.floor(offset))}`),
  assetsForHistory: (id: string) => request<AudioAsset[]>(`/api/audio/assets?limit=500&history_id=${encodeURIComponent(id)}`),
  asset: (id: string, signal?: AbortSignal) => request<AudioAsset>(`/api/audio/assets/${encodeURIComponent(id)}`, { signal }),
  waveform: (id: string, signal?: AbortSignal) => request<WaveformData>(`/api/audio/assets/${encodeURIComponent(id)}/waveform`, { signal }),
  import: (file: File, projectId?: string | null) => {
    const data = new FormData(); data.append('file', file); if (projectId) data.append('project_id', projectId)
    return request<AudioAsset>('/api/audio/assets', { method: 'POST', body: data })
  },
  update: (id: string, patch: Partial<Pick<AudioAsset, 'name' | 'note' | 'favorite' | 'archived' | 'regions'>>) => request<AudioAsset>(`/api/audio/assets/${encodeURIComponent(id)}`, json('PATCH', patch)),
  plan: (task: EditTask, signal?: AbortSignal) => request<EditPlan>('/api/audio/plan', json('POST', task, signal)),
  submit: (task: EditTask, installationId: string, projectId?: string | null) => request<RunResponse>('/api/audio/edits', json('POST', { task, installation_id: installationId, project_id: projectId })),
  runs: () => request<RunResponse[]>('/api/runs?limit=200'),
  engineRuns: (engineId: string, projectId: string | null, signal: AbortSignal) => {
    const params = new URLSearchParams({ limit: '30', engine_id: engineId })
    if (projectId) params.set('project_id', projectId)
    else params.set('unassigned', 'true')
    return request<RunResponse[]>(`/api/runs?${params}`, { signal })
  },
  run: (id: string) => request<RunResponse>(`/api/runs/${encodeURIComponent(id)}`),
  events: (id: string) => request<RunEventResponse[]>(`/api/runs/${encodeURIComponent(id)}/events`),
  takes: (id: string) => request<TakeResponse[]>(`/api/runs/${encodeURIComponent(id)}/takes`),
  cancel: (id: string) => request<RunResponse>(`/api/runs/${encodeURIComponent(id)}/cancel`, json('POST', {})),
  select: (run: string, take: string, artifact: string) => request<unknown>(`/api/runs/${encodeURIComponent(run)}/selection`, json('POST', { take_id: take, artifact_id: artifact })),
  workspace: () => request<EditorDraft>('/api/audio/workspace'),
  saveWorkspace: (draft: EditorDraft) => request<EditorDraft>('/api/audio/workspace', json('PUT', draft)),
}
export const changingDuration = new Set(['speech_replace', 'speech_insert', 'speech_remove', 'nonverbal_add', 'nonverbal_remove', 'custom', 'tts', 'reference_tts'])
export const seconds = (value: number) => Number.isFinite(value) ? `${Math.floor(value / 60)}:${(value % 60).toFixed(2).padStart(5, '0')}` : '—'
