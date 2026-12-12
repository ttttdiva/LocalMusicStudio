import { describe, expect, it } from 'vitest'
import type { RunResponse } from '../types'
import {
  initialStudioState,
  parseStudioUrl,
  studioReducer,
  studioUrl,
} from '../studioController'

describe('W6 URL-backed Project/Composition/Run/Take state', () => {
  it('round-trips route and every durable selection through encoded query state', () => {
    const state = {
      route: 'projects' as const,
      selectedProjectId: 'project/1',
      selectedCompositionId: 'composition 2',
      selectedRunId: 'run?3',
      selectedTakeId: 'take&4',
    }
    const url = studioUrl(state)
    const parsed = parseStudioUrl(new URL(url, 'https://studio.test'))
    expect(url).toContain('view=projects')
    expect(parsed).toEqual(state)
  })

  it('accepts legacy hash routes while retaining IDs from hash parameters', () => {
    expect(parseStudioUrl({ search: '', hash: '#projects' }).route).toBe('projects')
    expect(parseStudioUrl({ search: '', hash: '#view=projects&project=p-1&run=r-1&take=t-1' })).toEqual({
      route: 'projects',
      selectedProjectId: 'p-1',
      selectedCompositionId: null,
      selectedRunId: 'r-1',
      selectedTakeId: 't-1',
    })
  })

  it('round-trips an explicit unassigned workspace before project discovery', () => {
    const state = initialStudioState({ noProject: true })
    expect(parseStudioUrl(new URL(studioUrl(state), 'https://studio.test'))).toMatchObject({
      selectedProjectId: null, noProject: true,
    })
  })

  it('selecting a project clears stale composition/run/take/selection state', () => {
    const seeded = initialStudioState({
      route: 'projects',
      selectedProjectId: 'old-project',
      selectedCompositionId: 'old-composition',
      selectedRunId: 'old-run',
      selectedTakeId: 'old-take',
      selection: { id: 1, run_id: 'old-run', take_id: 'old-take', artifact_id: 'a-1', note: null, created_at: '' },
      lineage: { run_id: 'old-run', parent_run_id: null, parent_artifact_id: null, derivation_kind: null, derivation: {}, child_run_ids: [] },
    })
    const next = studioReducer(seeded, { type: 'project-selected', projectId: 'new-project' })
    expect(next.selectedProjectId).toBe('new-project')
    expect(next.selectedCompositionId).toBeNull()
    expect(next.selectedRunId).toBeNull()
    expect(next.selectedTakeId).toBeNull()
    expect(next.selection).toBeNull()
    expect(next.lineage).toBeNull()
    expect(next.compositions).toEqual([])
    expect(next.runs).toEqual([])
  })

  it('selecting a run resets take projection, while selecting a take leaves the run intact', () => {
    const seeded = initialStudioState({
      selectedProjectId: 'p-1', selectedCompositionId: 'c-1', selectedRunId: 'run-1', selectedTakeId: 'take-0',
      selection: { id: 1, run_id: 'run-1', take_id: 'take-0', artifact_id: 'a-0', note: null, created_at: '' },
    })
    const nextRun = studioReducer(seeded, { type: 'run-selected', runId: 'run-2' })
    expect(nextRun.selectedProjectId).toBe('p-1')
    expect(nextRun.selectedCompositionId).toBe('c-1')
    expect(nextRun.selectedRunId).toBe('run-2')
    expect(nextRun.selectedTakeId).toBeNull()
    expect(nextRun.selection).toBeNull()
    const nextTake = studioReducer(nextRun, { type: 'take-selected', takeId: 'take-1' })
    expect(nextTake.selectedRunId).toBe('run-2')
    expect(nextTake.selectedTakeId).toBe('take-1')
  })

  it('updates Run details without replacing the newly loaded project list', () => {
    const selected = { id: 'run-1', status: 'generating' } as RunResponse
    const other = { id: 'run-2', status: 'completed' } as RunResponse
    const completed = { ...selected, status: 'completed' } as RunResponse
    const initial = initialStudioState({ selectedProjectId: 'p-1', selectedRunId: selected.id })
    const listed = studioReducer(initial, { type: 'runs', runs: [other, selected] })
    const updated = studioReducer(listed, { type: 'run-updated', run: completed })
    expect(updated.runs).toEqual([other, completed])
  })
})
