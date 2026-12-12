import { API_BASE, api } from '../../api'
import {
  asArray,
  asRecord,
  normalizeCandidate,
  normalizeComparison,
  type JsonRecord,
  type LabAdoptionRecord,
  type LabCandidateRecord,
  type LabComparisonRecord,
  type LabDecisionRecord,
  type LabEventRecord,
  type LabReviewRecord,
} from './labTypes'

/**
 * The Lab API is additive to the W6 client.  During a rolling upgrade the
 * typed helpers may not exist yet, so this adapter prefers them when present
 * and falls back to the documented HTTP routes.  No client-side cache is
 * used: every read is sourced from the server.
 */
type DynamicMethod = (...args: any[]) => Promise<unknown>

function dynamicMethod(names: string[]): DynamicMethod | null {
  const source = api as unknown as Record<string, unknown>
  for (const name of names) {
    const value = source[name]
    if (typeof value === 'function') return value.bind(api) as DynamicMethod
  }
  return null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...(init?.body ? { 'Content-Type': 'application/json' } : {}), ...(init?.headers ?? {}) },
  })
  const text = await response.text()
  let payload: unknown
  if (text) {
    try { payload = JSON.parse(text) } catch { payload = text }
  }
  if (!response.ok) {
    const record = asRecord(payload)
    const error = new Error(String((record.message ?? record.detail ?? record.error ?? (typeof payload === 'string' ? payload : response.statusText)) || 'Request failed')) as Error & { status?: number; payload?: JsonRecord }
    error.status = response.status
    error.payload = record
    throw error
  }
  return payload as T
}

function queryPath(path: string, values: Record<string, string | null | undefined>): string {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(values)) if (value != null && value !== '') query.set(key, value)
  const suffix = query.toString()
  return suffix ? `${path}?${suffix}` : path
}

export interface LabCandidateFilters {
  project_id?: string | null
  composition_version_id?: string | null
  kind?: string | null
  engine_id?: string | null
  runtime_profile_id?: string | null
}

export async function listLabCandidates(filters: LabCandidateFilters = {}): Promise<LabCandidateRecord[]> {
  const method = dynamicMethod(['listLabCandidates', 'getLabCandidates', 'listCandidates'])
  if (method) {
    const result = await method(filters)
    return asArray(result, ['candidates', 'items']).map(normalizeCandidate)
  }
  const result = await request<unknown>(queryPath('/api/lab/candidates', filters as Record<string, string | null | undefined>))
  return asArray(result, ['candidates', 'items']).map(normalizeCandidate)
}

export async function listLabComparisons(filters: LabCandidateFilters = {}): Promise<LabComparisonRecord[]> {
  const method = dynamicMethod(['listLabComparisons', 'getLabComparisons', 'listComparisons'])
  if (method) {
    const result = await method(filters)
    return asArray(result, ['comparisons', 'items']).map(normalizeComparison)
  }
  const result = await request<unknown>(queryPath('/api/lab/comparisons', filters as Record<string, string | null | undefined>))
  return asArray(result, ['comparisons', 'items']).map(normalizeComparison)
}

export async function createLabComparison(payload: JsonRecord): Promise<LabComparisonRecord> {
  const method = dynamicMethod(['createLabComparison', 'createComparison'])
  if (method) return normalizeComparison(await method(payload))
  return normalizeComparison(await request<unknown>('/api/lab/comparisons', { method: 'POST', body: JSON.stringify(payload) }))
}

export async function getLabComparison(id: string): Promise<LabComparisonRecord> {
  const method = dynamicMethod(['getLabComparison', 'getComparison'])
  if (method) return normalizeComparison(await method(id))
  return normalizeComparison(await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(id)}`))
}

export async function listLabComparisonEvents(id: string): Promise<LabEventRecord[]> {
  const method = dynamicMethod(['listLabComparisonEvents', 'getLabComparisonEvents', 'listComparisonEvents'])
  if (method) return asArray(await method(id), ['events', 'items']) as LabEventRecord[]
  return asArray(await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(id)}/events`), ['events', 'items']) as LabEventRecord[]
}

export async function updateLabReview(comparisonId: string, itemId: string, payload: LabReviewRecord): Promise<LabReviewRecord> {
  const body = { item_id: itemId, rating: payload.rating ?? null, note: payload.note ?? null, favorite: payload.favorite ?? false }
  const method = dynamicMethod(['updateLabReview', 'patchLabReview', 'reviewLabComparisonItem'])
  if (method) {
    // The canonical helper takes (comparisonId, itemId, payload).  Keep a
    // narrow fallback for clients that expose the endpoint-shaped payload.
    return asRecord(await method(comparisonId, itemId, body)) as LabReviewRecord
  }
  return asRecord(await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/items/${encodeURIComponent(itemId)}/review`, { method: 'PATCH', body: JSON.stringify(body) })) as LabReviewRecord
}

export async function setLabWinner(comparisonId: string, payload: { winner_item_id: string; decision?: string; note?: string | null }): Promise<LabDecisionRecord> {
  const method = dynamicMethod(['setLabWinner', 'updateLabWinner', 'decideLabWinner'])
  if (method) return asRecord(await method(comparisonId, payload)) as LabDecisionRecord
  return asRecord(await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/winner`, { method: 'PUT', body: JSON.stringify(payload) })) as LabDecisionRecord
}

export async function setLabAdoption(comparisonId: string, payload: { item_id: string; adopted: boolean; note?: string | null }): Promise<LabAdoptionRecord> {
  const method = dynamicMethod(['setLabAdoption', 'updateLabAdoption'])
  if (method) return asRecord(await method(comparisonId, payload)) as LabAdoptionRecord
  return asRecord(await request<unknown>(`/api/lab/comparisons/${encodeURIComponent(comparisonId)}/adoption`, { method: 'PUT', body: JSON.stringify(payload) })) as LabAdoptionRecord
}

export interface AdapterImportPayload {
  engine_id: 'ace-step-1.5'
  source_path: string
  base_installation_id: string
  label?: string
  expected_sha256?: string
  origin_locator?: string
  license_name?: string
  license_spdx_id?: string
}

export async function importAceAdapter(payload: AdapterImportPayload): Promise<JsonRecord> {
  const method = dynamicMethod(['importModelInstallation', 'importModelInstallationAsset', 'importAdapter'])
  if (method) return asRecord(await method(payload))
  return asRecord(await request<unknown>('/api/model-installations/import', { method: 'POST', body: JSON.stringify(payload) }))
}
