import { useCallback, useEffect, useMemo, useState } from 'react'
import type { CompositionVersion, Project } from '../../types'
import { HelpPopover } from '../HelpPopover'
import { AdapterImportPanel } from './AdapterImportPanel'
import { ComparisonBuilder, type ComparisonBasis } from './ComparisonBuilder'
import { ComparisonItem } from './ComparisonItem'
import { ComparisonList } from './ComparisonList'
import { DecisionPanel } from './DecisionPanel'
import { LabFilters } from './LabFilters'
import {
  createLabComparison,
  getLabComparison,
  importAceAdapter,
  listLabCandidates,
  listLabComparisonEvents,
  listLabComparisons,
  setLabAdoption,
  setLabWinner,
  updateLabReview,
} from './labApi'
import {
  normalizeComparison,
  type JsonRecord,
  type LabCandidateRecord,
  type LabComparisonItemRecord,
  type LabComparisonRecord,
  type LabEventRecord,
  type LabKind,
  type LabReviewRecord,
} from './labTypes'

interface Props {
  projects: Project[]
  selectedProjectId?: string | null
  compositions?: CompositionVersion[]
  selectedCompositionId?: string | null
  selectedComparisonId?: string | null
  onProjectChange?: (projectId: string) => void
  onCompositionChange?: (compositionId: string) => void
  onComparisonChange?: (comparisonId: string | null) => void
}

function queryValue(...keys: string[]): string {
  if (typeof window === 'undefined') return ''
  const query = new URLSearchParams(window.location.search)
  for (const key of keys) {
    const value = query.get(key)
    if (value) return value
  }
  return ''
}

function writeLabUrl(values: { projectId?: string; compositionId?: string; comparisonId?: string }): void {
  if (typeof window === 'undefined' || !window.history?.replaceState) return
  const query = new URLSearchParams(window.location.search)
  query.set('view', 'lab')
  if (values.projectId) query.set('project', values.projectId); else query.delete('project')
  if (values.compositionId) query.set('composition', values.compositionId); else query.delete('composition')
  if (values.comparisonId) query.set('comparison', values.comparisonId); else query.delete('comparison')
  // ``comparison`` is the canonical URL key; remove the early alias after a
  // successful load so a refresh has one unambiguous server identifier.
  query.delete('comparison_id')
  window.history.replaceState(null, '', `${window.location.pathname}?${query.toString()}`)
}

function friendlyError(error: unknown): string {
  if (error && typeof error === 'object') {
    const record = error as Record<string, unknown>
    const payload = record.payload && typeof record.payload === 'object' ? record.payload as Record<string, unknown> : null
    const message = typeof record.message === 'string' ? record.message : payload && typeof payload.message === 'string' ? payload.message : null
    const code = typeof record.code === 'string' ? record.code : payload && typeof payload.code === 'string' ? payload.code : null
    if (message) return code ? `${message} (${code})` : message
    if (typeof record.detail === 'string') return record.detail
  }
  if (error instanceof Error && error.message) return error.message
  return 'The Lab request failed. The previous server state was kept.'
}

function candidateMatches(candidate: LabCandidateRecord, filters: { kind: LabKind; engineId: string; runtimeProfileId: string }): boolean {
  return (!filters.kind || candidate.kind === filters.kind)
    && (!filters.engineId || candidate.engine_id === filters.engineId)
    && (!filters.runtimeProfileId || candidate.runtime_profile_id === filters.runtimeProfileId)
}

function adoptedItemIds(comparison: LabComparisonRecord): string[] {
  return (comparison.adoptions ?? []).filter((entry) => entry.adopted !== false && entry.item_id).map((entry) => String(entry.item_id))
}

function itemWithReview(items: LabComparisonItemRecord[], itemId: string, review: LabReviewRecord): LabComparisonItemRecord[] {
  return items.map((item) => item.id === itemId ? { ...item, review: { ...item.review, ...review, item_id: itemId } } : item)
}

function comparisonResult(value: unknown): LabComparisonRecord | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const record = value as Record<string, unknown>
  return Array.isArray(record.items) || Array.isArray(record.candidates) || record.basis_sha256 !== undefined
    ? normalizeComparison(record)
    : null
}

export function LabView({ projects, selectedProjectId, compositions = [], selectedCompositionId, selectedComparisonId, onProjectChange, onCompositionChange, onComparisonChange }: Props) {
  const [projectId, setProjectId] = useState(() => queryValue('project') || selectedProjectId || '')
  const [compositionId, setCompositionId] = useState(() => queryValue('composition', 'composition_version_id') || selectedCompositionId || '')
  const [kind, setKind] = useState<LabKind>('engine')
  const [engineId, setEngineId] = useState('')
  const [runtimeProfileId, setRuntimeProfileId] = useState('')
  const [candidates, setCandidates] = useState<LabCandidateRecord[]>([])
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [comparisons, setComparisons] = useState<LabComparisonRecord[]>([])
  const [comparisonId, setComparisonId] = useState(() => queryValue('comparison', 'comparison_id') || selectedComparisonId || '')
  const [comparison, setComparison] = useState<LabComparisonRecord | null>(null)
  const [events, setEvents] = useState<LabEventRecord[]>([])
  const [basis, setBasis] = useState<ComparisonBasis>({ engine_id: '', seed: '', runtime_profile_id: '', adapter_asset_id: '' })
  const [loadingCandidates, setLoadingCandidates] = useState(false)
  const [loadingComparisons, setLoadingComparisons] = useState(false)
  const [creating, setCreating] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Keep URL-backed scope in sync with the parent workspace selection without
  // overwriting a user-selected Lab project during an asynchronous refresh.
  useEffect(() => {
    if (!projectId && selectedProjectId) setProjectId(selectedProjectId)
  }, [projectId, selectedProjectId])
  useEffect(() => {
    if (!compositionId && selectedCompositionId) setCompositionId(selectedCompositionId)
  }, [compositionId, selectedCompositionId])
  useEffect(() => {
    if (!comparisonId && selectedComparisonId) setComparisonId(selectedComparisonId)
  }, [comparisonId, selectedComparisonId])

  const refreshCandidates = useCallback(async () => {
    setLoadingCandidates(true)
    try {
      const result = await listLabCandidates({ project_id: projectId || undefined, composition_version_id: compositionId || undefined, kind, engine_id: engineId || undefined, runtime_profile_id: runtimeProfileId || undefined })
      setCandidates(result.filter((candidate) => candidateMatches(candidate, { kind, engineId, runtimeProfileId })))
      setSelectedIds((current) => current.filter((id) => result.some((candidate) => candidate.id === id)).slice(0, 8))
      setError(null)
    } catch (caught) { setError(friendlyError(caught)) }
    finally { setLoadingCandidates(false) }
  }, [projectId, compositionId, kind, engineId, runtimeProfileId])

  const refreshComparisons = useCallback(async () => {
    setLoadingComparisons(true)
    try {
      const result = await listLabComparisons({ project_id: projectId || undefined, composition_version_id: compositionId || undefined })
      setComparisons(result)
      setError(null)
    } catch (caught) { setError(friendlyError(caught)) }
    finally { setLoadingComparisons(false) }
  }, [projectId, compositionId])

  useEffect(() => { refreshCandidates() }, [refreshCandidates])
  useEffect(() => { refreshComparisons() }, [refreshComparisons])

  const loadComparison = useCallback(async (id: string) => {
    if (!id) { setComparison(null); setEvents([]); return }
    try {
      const value = await getLabComparison(id)
      setComparison(value)
      setComparisonId(value.id)
      onComparisonChange?.(value.id)
      writeLabUrl({ projectId, compositionId, comparisonId: value.id })
      try { setEvents(await listLabComparisonEvents(value.id)) } catch { setEvents([]) }
      setError(null)
    } catch (caught) { setError(friendlyError(caught)) }
  }, [projectId, compositionId])

  useEffect(() => { if (comparisonId) loadComparison(comparisonId) }, [comparisonId, loadComparison])

  const engineOptions = useMemo(() => Array.from(new Set(candidates.map((candidate) => candidate.engine_id).filter((value): value is string => Boolean(value)))), [candidates])
  const profileOptions = useMemo(() => Array.from(new Set(candidates.map((candidate) => candidate.runtime_profile_id).filter((value): value is string => Boolean(value)))), [candidates])

  const changeProject = (value: string) => {
    setProjectId(value); setCompositionId(''); setComparisonId(''); setComparison(null); setSelectedIds([])
    onComparisonChange?.(null)
    onProjectChange?.(value)
    writeLabUrl({ projectId: value })
  }
  const changeComposition = (value: string) => {
    setCompositionId(value); setComparisonId(''); setComparison(null); setSelectedIds([])
    onComparisonChange?.(null)
    onCompositionChange?.(value)
    writeLabUrl({ projectId, compositionId: value })
  }
  const changeKind = (value: LabKind) => { setKind(value); setEngineId(''); setRuntimeProfileId(''); setSelectedIds([]) }

  const toggleCandidate = (candidate: LabCandidateRecord) => {
    setSelectedIds((current) => current.includes(candidate.id) ? current.filter((id) => id !== candidate.id) : current.length >= 8 ? current : [...current, candidate.id])
  }

  const createComparisonFromCandidates = async (selected: LabCandidateRecord[], comparisonBasis: JsonRecord) => {
    if (selected.length < 2 || selected.length > 8) return
    setCreating(true); setError(null)
    const payload: JsonRecord = {
      project_id: projectId || null,
      composition_version_id: compositionId || null,
      kind,
      candidates: selected.map((candidate) => ({ id: candidate.id, kind, run_id: candidate.run_id ?? null, take_id: candidate.take_id ?? null, artifact_id: candidate.artifact_id ?? null })),
      basis: comparisonBasis,
    }
    try {
      const created = await createLabComparison(payload)
      const value = normalizeComparison(created)
      setComparison(value); setComparisonId(value.id); onComparisonChange?.(value.id)
      setComparisons((current) => [value, ...current.filter((item) => item.id !== value.id)])
      setSelectedIds([])
      writeLabUrl({ projectId, compositionId, comparisonId: value.id })
      try { setEvents(await listLabComparisonEvents(value.id)) } catch { setEvents([]) }
    } catch (caught) { setError(friendlyError(caught)) }
    finally { setCreating(false) }
  }

  const saveReview = async (itemId: string, review: LabReviewRecord, previous: LabReviewRecord): Promise<boolean> => {
    const before = comparison
    if (!before) return false
    setComparison({ ...before, items: itemWithReview(before.items ?? [], itemId, review) })
    try {
      const saved = await updateLabReview(before.id, itemId, review)
      const full = comparisonResult(saved)
      setComparison((current) => full ?? (current ? { ...current, items: itemWithReview(current.items ?? [], itemId, saved) } : current))
      return true
    } catch (caught) {
      setComparison(before)
      setError(friendlyError(caught))
      // Return false so the review control also restores its local draft.
      void previous
      return false
    }
  }

  const chooseWinner = async (itemId: string, note: string): Promise<boolean> => {
    const before = comparison
    if (!before) return false
    setComparison({ ...before, decision: { ...before.decision, item_id: itemId, winner_item_id: itemId, decision: 'keep', note } })
    try {
      const saved = await setLabWinner(before.id, { winner_item_id: itemId, decision: 'keep', note: note || null })
      const full = comparisonResult(saved)
      setComparison((current) => full ?? (current ? { ...current, decision: { ...current.decision, ...saved, item_id: saved.item_id || itemId, winner_item_id: saved.winner_item_id || itemId } } : current))
      return true
    } catch (caught) { setComparison(before); setError(friendlyError(caught)); return false }
  }

  const adoptItem = async (itemId: string, adopted: boolean, note: string): Promise<boolean> => {
    const before = comparison
    if (!before) return false
    const currentAdoptions = (before.adoptions ?? []).filter((entry) => entry.item_id !== itemId)
    const optimistic = { item_id: itemId, adopted, note: note || null }
    setComparison({ ...before, adoptions: [...currentAdoptions, optimistic] })
    try {
      const saved = await setLabAdoption(before.id, { item_id: itemId, adopted, note: note || null })
      const full = comparisonResult(saved)
      setComparison((current) => full ?? (current ? { ...current, adoptions: [...(current.adoptions ?? []).filter((entry) => entry.item_id !== itemId), { ...optimistic, ...saved, item_id: saved.item_id || itemId, adopted: saved.adopted ?? adopted }] } : current))
      return true
    } catch (caught) { setComparison(before); setError(friendlyError(caught)); return false }
  }

  const importAdapter = async (payload: { engine_id: 'ace-step-1.5'; source_path: string; base_installation_id: string; label?: string; expected_sha256?: string; origin_locator?: string; license_name?: string; license_spdx_id?: string }): Promise<JsonRecord | null> => {
    const result = await importAceAdapter(payload)
    await refreshCandidates()
    return result
  }

  const comparisonItems = comparison?.items ?? []
  const winnerId = comparison?.decision?.winner_item_id || comparison?.decision?.item_id || ''
  const adoptions = comparison ? adoptedItemIds(comparison) : []

  return (
    <section className="page-section lab-page">
      <div className="page-heading"><div><span className="eyebrow accent">LAB / CONTROLLED EVALUATION</span><h1>Experiment Lab<HelpPopover label="Experiment Lab">Compare managed candidates side by side, review what you hear, and record a durable winner without changing any Run.</HelpPopover></h1></div><span className="status-badge">No browser cache authority</span></div>
      {error ? <div className="callout danger lab-error" role="alert"><span className="callout-icon">×</span><div><strong>Lab request failed</strong><p>{error}</p><button type="button" className="text-button" onClick={() => { setError(null); refreshCandidates(); refreshComparisons(); if (comparisonId) loadComparison(comparisonId) }}>Retry</button></div></div> : null}
      <LabFilters projects={projects} compositions={compositions} projectId={projectId} compositionId={compositionId} kind={kind} engineId={engineId} runtimeProfileId={runtimeProfileId} onProjectChange={changeProject} onCompositionChange={changeComposition} onKindChange={changeKind} onEngineChange={setEngineId} onRuntimeProfileChange={setRuntimeProfileId} engineOptions={engineOptions} runtimeProfileOptions={profileOptions} candidateCount={candidates.length} loading={loadingCandidates} onRefresh={refreshCandidates} />
      <div className="lab-layout">
        <div className="lab-builder-column"><ComparisonBuilder candidates={candidates} selectedIds={selectedIds} kind={kind} basis={basis} onToggle={toggleCandidate} onBasisChange={setBasis} onCreate={createComparisonFromCandidates} creating={creating} /></div>
        <ComparisonList comparisons={comparisons} selectedId={comparisonId} loading={loadingComparisons} onSelect={(id) => { setComparisonId(id); loadComparison(id) }} />
      </div>
      {comparison ? <section className="lab-detail" aria-label="Comparison detail"><div className="lab-detail-heading"><div><span className="section-kicker">COMPARISON / {comparison.id.slice(0, 12)}</span><h2>{comparison.title || comparison.name || 'Untitled comparison'}</h2><p className="muted" role="status">{comparison.kind || 'engine'} · {comparisonItems.length} managed candidates · updated {comparison.updated_at ? new Date(comparison.updated_at).toLocaleString() : 'not reported'}</p></div><button type="button" className="quiet-button" onClick={() => loadComparison(comparison.id)}>Reload from server</button></div><div className="lab-items-grid">{comparisonItems.map((item, index) => <ComparisonItem key={item.id} item={item} index={index} winner={item.id === winnerId} adopted={adoptions.includes(item.id)} onSaveReview={saveReview} onChooseWinner={(itemId) => { void chooseWinner(itemId, '') }} onAdopt={(itemId, adoptedValue) => { void adoptItem(itemId, adoptedValue, '') }} />)}</div><DecisionPanel items={comparisonItems} decision={comparison.decision} adoptions={adoptions} onWinner={chooseWinner} onAdoption={adoptItem} />{events.length ? <details className="lab-events"><summary>Evaluation events ({events.length})</summary><ul>{events.map((event, index) => <li key={String(event.id ?? index)}><strong>{event.event_type || 'event'}</strong> · {event.message || 'Server recorded'} <time>{event.created_at ? new Date(event.created_at).toLocaleString() : '—'}</time></li>)}</ul></details> : null}</section> : <div className="empty-state lab-empty"><div className="empty-disc">⌁</div><h2>Choose or create a comparison<HelpPopover label="Lab comparisons">The Lab never invents metrics or provenance. Select managed candidates above to build a server-backed comparison.</HelpPopover></h2></div>}
      <AdapterImportPanel onImport={importAdapter} />
    </section>
  )
}
