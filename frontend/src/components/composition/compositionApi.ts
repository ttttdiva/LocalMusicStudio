import type { CaptionMode, RunResponse, StructuredCaption } from '../../types'
import { mediaUrl } from '../audio/audioApi'
export type Note = { id: string; pitch: number; start: number; duration: number; voice: 'Vocal' | 'Ins' }
export type Melody = { bpm: number; notes: Note[] }
export type Reference = { source_artifact_id: string; start_seconds: number; end_seconds: number; transcription_run_id?: string | null }
export type CompositionEditor = { caption: string; lyrics: string; caption_mode: CaptionMode; structured: StructuredCaption; instrumental: boolean }
export type Draft = { caption: string; lyrics: string; seed: number; melody: Melody; use_melody: boolean; reference: Reference | null; cot: 'full' | 'melody' | 'off'; cfg_scale: number; max_tokens: number; run_ids: string[]; editor?: CompositionEditor | null }
export const initialYueDraft: Draft = {
  caption: '', lyrics: '', seed: 831001, melody: { bpm: 120, notes: [] }, use_melody: false,
  reference: null, cot: 'melody', cfg_scale: 1, max_tokens: 6000, run_ids: [],
}

export function draftFromYueTask(task: Record<string, unknown>): Draft {
  const value = task as Partial<Draft>
  return {
    ...initialYueDraft,
    caption: value.caption ?? initialYueDraft.caption,
    lyrics: value.lyrics ?? initialYueDraft.lyrics,
    seed: value.seed ?? initialYueDraft.seed,
    melody: value.melody ?? initialYueDraft.melody,
    reference: value.reference ?? null,
    use_melody: value.use_melody ?? false,
    cot: value.cot ?? initialYueDraft.cot,
    cfg_scale: value.cfg_scale ?? initialYueDraft.cfg_scale,
    max_tokens: value.max_tokens ?? initialYueDraft.max_tokens,
  }
}

export async function compositionRequest<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(mediaUrl(path), { method, signal, ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })
  if (!response.ok) {
    const value = await response.json().catch(() => ({}))
    const details = value.details?.errors ?? value.detail
    const validation = Array.isArray(details) ? details.map(item => item.msg).filter(Boolean).join(' / ') : details
    throw new Error(validation || value.message || value.error?.message || `Composition request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}
const query = (project?: string | null) => project ? `?project_id=${encodeURIComponent(project)}` : ''
const writes = new Map<string | null, Promise<Draft>>()
function saveDraft(draft: Draft, project?: string | null) {
  const key = project ?? null
  const write = (writes.get(key) ?? Promise.resolve()).catch(() => undefined).then(() =>
    compositionRequest<Draft>(`/api/composition/draft${query(project)}`, 'PUT', draft))
  writes.set(key, write)
  const clear = () => { if (writes.get(key) === write) writes.delete(key) }
  void write.then(clear, clear)
  return write
}
export const compositionApi = {
  draft: async (project?: string | null, signal?: AbortSignal) => {
    await writes.get(project ?? null)?.catch(() => undefined)
    return compositionRequest<Draft | null>(`/api/composition/draft${query(project)}`, 'GET', undefined, signal)
  },
  save: saveDraft,
  score: (melody: Melody) => compositionRequest<{ abc: string; melody: Melody }>('/api/composition/score', 'POST', melody),
  transcribe: (reference: Reference, project?: string | null) => compositionRequest<RunResponse>(`/api/composition/transcribe${query(project)}`, 'POST', reference),
  generate: (draft: Draft, project?: string | null) => {
    const { run_ids: _, editor: _editor, ...task } = draft
    return compositionRequest<RunResponse>(`/api/composition/generate${query(project)}`, 'POST', task)
  },
}
export function downloadText(filename: string, value: string, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([value], { type })); const anchor = document.createElement('a')
  anchor.href = url; anchor.download = filename; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000)
}
