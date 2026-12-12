/**
 * Frontend-only, permissive views of the Lab wire records.
 *
 * The control-plane API is intentionally additive and can return fields that
 * are specific to an engine.  Keeping this view permissive lets the UI render
 * an exact snapshot without trying to reinterpret (or fabricate) provenance.
 */
export type LabKind = 'engine' | 'seed' | 'runtime_profile' | 'adapter'

export type JsonRecord = Record<string, unknown>

export interface LabCandidateRecord extends JsonRecord {
  id: string
  candidate_id?: string | null
  kind: LabKind | string
  project_id?: string | null
  composition_version_id?: string | null
  run_id?: string | null
  take_id?: string | null
  artifact_id?: string | null
  engine_id?: string | null
  task_type?: string | null
  seed?: number | null
  requested_seed?: number | null
  resolved_seed?: number | null
  runtime_profile_id?: string | null
  adapter_id?: string | null
  adapter_asset_id?: string | null
  label?: string | null
  title?: string | null
  audio_url?: string | null
  download_url?: string | null
  audio?: JsonRecord | null
  timing?: JsonRecord | null
  metrics?: JsonRecord | null
  provenance?: JsonRecord | null
  gpu_metrics?: JsonRecord | null
}

export interface LabReviewRecord {
  id?: number
  item_id?: string
  rating?: number | null
  note?: string | null
  favorite?: boolean | null
  created_at?: string
  [key: string]: unknown
}

export interface LabComparisonItemRecord extends JsonRecord {
  id: string
  comparison_id?: string
  ordinal?: number
  kind?: LabKind | string
  candidate_id?: string | null
  run_id?: string | null
  take_id?: string | null
  artifact_id?: string | null
  label?: string | null
  title?: string | null
  audio_url?: string | null
  download_url?: string | null
  audio?: JsonRecord | null
  snapshot?: JsonRecord
  snapshot_sha256?: string | null
  basis?: JsonRecord
  basis_sha256?: string | null
  provenance?: JsonRecord | null
  timing?: JsonRecord | null
  metrics?: JsonRecord | null
  rtf?: number | null
  gpu_metrics?: JsonRecord | null
  run_generation_seconds?: number | null
  run_output_audio_seconds?: number | null
  run_real_time_factor?: number | null
  run_wall_seconds?: number | null
  gpu_peak_allocated_bytes?: number | null
  gpu_peak_reserved_bytes?: number | null
  gpu_measurement_source?: string | null
  artifact_duration_seconds?: number | null
  review?: LabReviewRecord | null
}

export interface LabDecisionRecord extends JsonRecord {
  id?: number
  comparison_id?: string
  decision?: string
  item_id?: string | null
  winner_item_id?: string | null
  note?: string | null
  created_at?: string
}

export interface LabAdoptionRecord extends JsonRecord {
  id?: number
  comparison_id?: string
  item_id?: string
  adopted?: boolean
  note?: string | null
  created_at?: string
}

export interface LabComparisonRecord extends JsonRecord {
  id: string
  project_id?: string | null
  composition_version_id?: string | null
  name?: string | null
  title?: string | null
  kind?: LabKind | string
  basis?: JsonRecord
  basis_sha256?: string
  items?: LabComparisonItemRecord[]
  decision?: LabDecisionRecord | null
  adoptions?: LabAdoptionRecord[]
  created_at?: string
  updated_at?: string
}

export interface LabEventRecord extends JsonRecord {
  id?: number
  comparison_id?: string
  event_type?: string
  message?: string | null
  created_at?: string
}

export function asRecord(value: unknown): JsonRecord {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as JsonRecord : {}
}

export function asArray(value: unknown, keys: string[] = []): JsonRecord[] {
  if (Array.isArray(value)) return value.filter((entry): entry is JsonRecord => Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry))
  const record = asRecord(value)
  for (const key of keys) {
    if (Array.isArray(record[key])) return record[key]!.filter((entry): entry is JsonRecord => Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry))
  }
  return []
}

export function normalizeCandidate(raw: unknown, index = 0): LabCandidateRecord {
  const record = asRecord(raw)
  const id = String(record.id ?? record.candidate_id ?? record.artifact_id ?? record.take_id ?? `candidate-${index + 1}`)
  return { ...record, id, kind: String(record.kind ?? 'engine') }
}

export function normalizeComparisonItem(raw: unknown, index = 0): LabComparisonItemRecord {
  const record = asRecord(raw)
  const id = String(record.id ?? record.item_id ?? record.candidate_id ?? `item-${index + 1}`)
  const review = record.review && typeof record.review === 'object' ? record.review as LabReviewRecord : null
  return {
    ...record,
    id,
    ordinal: Number.isFinite(Number(record.ordinal)) ? Number(record.ordinal) : index,
    review,
  }
}

export function normalizeComparison(raw: unknown, index = 0): LabComparisonRecord {
  const record = asRecord(raw)
  const id = String(record.id ?? record.comparison_id ?? `comparison-${index + 1}`)
  const rawItems = Array.isArray(record.items) ? record.items : Array.isArray(record.candidates) ? record.candidates : []
  const rawReviews = Array.isArray(record.reviews) ? record.reviews : []
  const reviewsByItem = new Map(rawReviews.map((entry) => {
    const review = asRecord(entry)
    return [String(review.item_id ?? ''), review] as const
  }).filter(([itemId]) => itemId))
  const rawAdoptions = Array.isArray(record.adoptions)
    ? record.adoptions
    : record.adoption && typeof record.adoption === 'object' ? [record.adoption] : []
  return {
    ...record,
    id,
    items: rawItems.map((entry, itemIndex) => {
      const item = normalizeComparisonItem(entry, itemIndex)
      return item.review || !reviewsByItem.has(item.id) ? item : { ...item, review: reviewsByItem.get(item.id) as LabReviewRecord }
    }),
    basis: asRecord(record.basis),
    adoptions: rawAdoptions.map((entry) => asRecord(entry) as LabAdoptionRecord),
  }
}

export function reviewForItem(item: LabComparisonItemRecord): LabReviewRecord {
  const review = item.review && typeof item.review === 'object' ? item.review : {}
  return {
    ...review,
    rating: review.rating == null ? null : Number(review.rating),
    note: review.note == null ? '' : String(review.note),
    favorite: review.favorite == null ? false : Boolean(review.favorite),
  }
}
