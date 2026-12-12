import type {
  CompositionVersion,
  EngineDiscoveryResponse,
  LineageResponse,
  Project,
  RunResponse,
  RunEventResponse,
  SelectionResponse,
  TakeResponse,
} from './types'

/** Browser routes are deliberately small and URL-backed so a refresh never
 * loses the user's place in a project or run. */
export type StudioRoute = 'studio' | 'projects' | 'models' | 'history' | 'settings' | 'lab' | 'edit'

export interface StudioState {
  route: StudioRoute
  projects: Project[]
  selectedProjectId: string | null
  noProject: boolean
  compositions: CompositionVersion[]
  selectedCompositionId: string | null
  /** URL-backed Model Lab comparison selection. */
  selectedComparisonId: string | null
  runs: RunResponse[]
  selectedRunId: string | null
  events: RunEventResponse[]
  takes: TakeResponse[]
  selectedTakeId: string | null
  selection: SelectionResponse | null
  lineage: LineageResponse | null
  discovery: EngineDiscoveryResponse
  busy: boolean
  error: string | null
}

export const initialStudioState = (initial?: Partial<StudioState>): StudioState => ({
  route: 'studio',
  projects: [],
  selectedProjectId: null,
  noProject: false,
  compositions: [],
  selectedCompositionId: null,
  selectedComparisonId: null,
  runs: [],
  selectedRunId: null,
  events: [],
  takes: [],
  selectedTakeId: null,
  selection: null,
  lineage: null,
  discovery: { schema_version: 1, default_engine_id: 'minimax-music3', engines: [] },
  busy: false,
  error: null,
  ...initial,
})

export type StudioAction =
  | { type: 'route'; route: StudioRoute }
  | { type: 'projects'; projects: Project[] }
  | { type: 'project-selected'; projectId: string | null; noProject?: boolean }
  | { type: 'compositions'; compositions: CompositionVersion[] }
  | { type: 'composition-selected'; compositionId: string | null }
  | { type: 'comparison-selected'; comparisonId: string | null }
  | { type: 'runs'; runs: RunResponse[] }
  | { type: 'run-updated'; run: RunResponse }
  | { type: 'events'; events: RunEventResponse[] }
  | { type: 'run-selected'; runId: string | null }
  | { type: 'takes'; takes: TakeResponse[] }
  | { type: 'take-selected'; takeId: string | null }
  | { type: 'selection'; selection: SelectionResponse | null }
  | { type: 'lineage'; lineage: LineageResponse | null }
  | { type: 'discovery'; discovery: EngineDiscoveryResponse }
  | { type: 'busy'; busy: boolean }
  | { type: 'error'; error: string | null }
  | { type: 'reset-run' }

export function studioReducer(state: StudioState, action: StudioAction): StudioState {
  switch (action.type) {
    case 'route': return { ...state, route: action.route }
    case 'projects': return { ...state, projects: action.projects }
    case 'project-selected':
      // Bootstrap validation may dispatch the ID already present in the URL.
      // Do not clear the URL's composition/run/take selection in that case;
      // those IDs are rehydrated from the durable API below.
      if (state.selectedProjectId === action.projectId) {
        return action.noProject === undefined ? state : { ...state, noProject: action.noProject }
      }
      return {
      ...state,
      selectedProjectId: action.projectId,
      noProject: action.noProject ?? false,
      selectedCompositionId: null,
      selectedComparisonId: null,
      compositions: [],
      runs: [],
      selectedRunId: null,
      events: [],
      takes: [],
      selectedTakeId: null,
      selection: null,
      lineage: null,
      }
    case 'compositions': return { ...state, compositions: action.compositions }
    case 'composition-selected':
      if (state.selectedCompositionId === action.compositionId) return state
      return { ...state, selectedCompositionId: action.compositionId, selectedComparisonId: null }
    case 'comparison-selected': return { ...state, selectedComparisonId: action.comparisonId }
    case 'runs': return { ...state, runs: action.runs }
    case 'run-updated': {
      const run = action.run
      const runs = state.runs.some(item => item.id === run.id)
        ? state.runs.map(item => item.id === run.id ? run : item)
        : [run, ...state.runs]
      return { ...state, runs }
    }
    case 'run-selected':
      // A refresh starts with the run ID from the URL. Preserve a URL take
      // until the durable /takes + /selection requests have been applied.
      if (state.selectedRunId === action.runId) return state
      return {
      ...state,
      selectedRunId: action.runId,
      events: [],
      takes: [],
      selectedTakeId: null,
      selection: null,
      lineage: null,
      }
    case 'events': return { ...state, events: action.events }
    case 'takes': return { ...state, takes: action.takes }
    case 'take-selected': return { ...state, selectedTakeId: action.takeId }
    case 'selection': return { ...state, selection: action.selection }
    case 'lineage': return { ...state, lineage: action.lineage }
    case 'discovery': return { ...state, discovery: action.discovery }
    case 'busy': return { ...state, busy: action.busy }
    case 'error': return { ...state, error: action.error }
    case 'reset-run': return { ...state, selectedRunId: null, events: [], takes: [], selectedTakeId: null, selection: null, lineage: null }
    default: return state
  }
}

const routes: StudioRoute[] = ['studio', 'projects', 'models', 'history', 'settings', 'lab', 'edit']

type ParsedStudioUrl = Pick<StudioState, 'route' | 'selectedProjectId' | 'selectedCompositionId' | 'selectedRunId' | 'selectedTakeId'> & Partial<Pick<StudioState, 'selectedComparisonId' | 'noProject'>>

export function parseStudioUrl(location: Pick<Location, 'search' | 'hash'>): ParsedStudioUrl {
  const query = new URLSearchParams(location.search)
  const hash = location.hash.replace(/^#/, '')
  const hashParams = new URLSearchParams(hash.includes('=') ? hash : '')
  const rawRoute = query.get('view') ?? (hash && !hash.includes('=') ? hash : hashParams.get('view'))
  const route = routes.includes(rawRoute as StudioRoute) ? rawRoute as StudioRoute : 'studio'
  const parsed: ParsedStudioUrl = {
    route,
    selectedProjectId: query.get('project') ?? hashParams.get('project'),
    selectedCompositionId: query.get('composition') ?? hashParams.get('composition'),
    selectedRunId: query.get('run') ?? hashParams.get('run'),
    selectedTakeId: query.get('take') ?? hashParams.get('take'),
  }
  const selectedComparisonId = query.get('comparison') ?? hashParams.get('comparison')
  // Keep the legacy parsed object shape when no comparison is encoded; the
  // reducer's initial state still supplies the null value for new clients.
  if (selectedComparisonId !== null) parsed.selectedComparisonId = selectedComparisonId
  if (!parsed.selectedProjectId && query.get('unassigned') === '1') parsed.noProject = true
  return parsed
}

type StudioUrlState = ParsedStudioUrl

export function studioUrl(state: StudioUrlState): string {
  const query = new URLSearchParams()
  if (state.route !== 'studio') query.set('view', state.route)
  if (state.selectedProjectId) query.set('project', state.selectedProjectId)
  else if (state.noProject) query.set('unassigned', '1')
  if (state.selectedCompositionId) query.set('composition', state.selectedCompositionId)
  if (state.selectedComparisonId) query.set('comparison', state.selectedComparisonId)
  if (state.selectedRunId) query.set('run', state.selectedRunId)
  if (state.selectedTakeId) query.set('take', state.selectedTakeId)
  const suffix = query.toString()
  return `${window.location.pathname}${suffix ? `?${suffix}` : ''}`
}

export function syncStudioUrl(state: StudioUrlState): void {
  if (typeof window === 'undefined' || !window.history?.replaceState) return
  window.history.replaceState(null, '', studioUrl(state))
}
