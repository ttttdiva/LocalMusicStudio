import { YueComposer } from './components/composition/YueComposer'
import { draftFromYueTask, type CompositionEditor, type Draft } from './components/composition/compositionApi'
import { HelpPopover, closeAllHelpPopovers } from './components/HelpPopover'
import { useToast } from './components/useToast'
import { FormEvent, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { api } from './api'
import { AudioPlayer, pauseOtherAudio } from './components/AudioPlayer'
import { AudioEditor } from './components/audio/AudioEditor'
import { LabView } from './components/lab/LabView'
import { FlashLivePreview, FlashRuntimeCard } from './components/flash/FlashPanels'
import { DEFAULT_FLASH_OPTIONS, FLASH_TIME_SIGNATURES, buildFlashTask, isFlashTask, randomFlashSeed, validateFlashInput, type FlashOptions } from './components/flash/flashTask'
import {
  buildEffectiveInstrumentalCaption,
  buildInstrumentalLyrics,
  buildStructuredCaption,
  fixInlineTagAtLine,
  findInlineTagIssues,
  friendlyErrorMessage,
  getFriendlyError,
  normalizeDuration,
  randomSeed,
  SECTION_TAGS,
  validateGenerationRequest,
  validateSeed,
  type FriendlyError,
} from './validators'
import {
  ACTIVE_JOB_STATES,
  DEFAULT_ENGINE_DISCOVERY,
  DEFAULT_MODEL,
  DEFAULT_SETTINGS,
  DEFAULT_SYSTEM,
  MEMORY_MODE_LABELS,
  type AudioMetadata,
  type CaptionMode,
  type ConnectionState,
  type EngineDiscoveryResponse,
  type GenerationRequest,
  type HistoryItem,
  type HistoryRetention,
  type Job,
  type JobEvent,
  type MemoryMode,
  type ModelDownloadStatus,
  type ModelSource,
  type ModelStatus,
  type Settings,
  type SystemInfo,
  type CompositionVersion,
  type Project,
  type RunResponse,
  type RunEventResponse,
  type TaskDefinition,
  type TakeResponse,
  type ArtifactRecord,
  type RuntimeInstance,
  type RuntimeStatus,
  FLASH_ENGINE_ID,
  FLASH_GENERATE_TASK_ID,
  FLASH_RETAKE_TASK_ID,
} from './types'
import { initialStudioState, parseStudioUrl, studioReducer, syncStudioUrl, type StudioRoute } from './studioController'
import './styles.css'

type View = StudioRoute
type SourceOperation = 'cover' | 'repaint' | 'flash-retake' | 'flash-score'

type DomainSubmissionSnapshot = {
  projectId: string
  compositions: CompositionVersion[]
  engineId: string
  taskId: string
  installationId: string | null
  runtimeProfileId: string | null
  requestedMemoryMode: string | null
  caption: string
  lyrics: string
  captionMode: CaptionMode
  duration: number
  seed: number
  instrumental: boolean
  aceThinking: boolean
  aceNumTakes: number
  aceBpm: number | ''
  aceKeyScale: string
  aceTimeSignature: string
  aceSteps: number | ''
  aceGuidance: number | ''
  aceLmTemperature: number | ''
  aceLmCfg: number | ''
  aceLmTopK: number | ''
  aceLmTopP: number | ''
  aceLmRepetitionPenalty: number | ''
  aceCoverStrength: number
  aceRepaintStart: number
  aceRepaintEnd: number
  aceSourceArtifactId: string | null
  flash: FlashOptions
  preview: boolean
}

const CAPTION_PRESETS = [
  { label: 'J-pop', value: 'A bright modern J-pop track with energetic female vocals, punchy drums, electric guitar, piano, and a wide uplifting chorus.' },
  { label: 'Acoustic pop', value: 'Warm acoustic pop with intimate vocals, fingerpicked guitar, soft brushed drums, and a hopeful melody.' },
  { label: 'Rock', value: 'Driving alternative rock with gritty guitars, live drums, a memorable bassline, and an expansive final chorus.' },
  { label: 'R&B', value: 'Silky contemporary R&B with expressive vocals, laid-back drums, deep bass, lush keys, and subtle harmony stacks.' },
  { label: 'Synthwave', value: 'Cinematic synthwave instrumental with pulsing analog bass, shimmering arpeggios, gated drums, and neon atmosphere.' },
  { label: 'Cinematic', value: 'Cinematic orchestral score with swelling strings, intimate piano, powerful brass, and a spacious emotional arc.' },
]

type StudioInput = CompositionEditor & { duration: number; seed: number; captionUndo: string | null }
const initialInput: StudioInput = {
  caption_mode: 'simple',
  caption: CAPTION_PRESETS[0].value,
  lyrics: '[Verse]\nCity lights are waking up\nI can feel the rhythm start\n\n[Chorus]\nWe are brighter than the dark\nEvery beat becomes a spark',
  instrumental: false,
  duration: 60,
  seed: 7,
  captionUndo: null,
  structured: {
    globalMetadata: 'J-pop; 118 BPM; D major; bright, hopeful, kinetic; builds from intimate verses into a wide uplifting chorus.',
    vocalDetails: 'Energetic female lead with a clear, youthful timbre, intimate verse delivery, stacked harmonies, and a confident chorus lift.',
    arrangement: 'Intro → Verse → Pre-Chorus → Chorus → Verse → Chorus → Bridge → Final Chorus → Outro. Punchy drums, electric guitar, piano, and a melodic bassline.',
  },
}
const durationPresets = [10, 30, 60, 120, 180, 240, 300]
const minimaxId = 'minimax-music3'
function compositionRestoreEngine(composition: CompositionVersion) {
  const saved = composition.creative_snapshot
  if (saved.melody && typeof saved.cot === 'string') return 'yue2'
  const engine = typeof saved.engine_id === 'string' ? saved.engine_id : minimaxId
  return engine === minimaxId || engine === 'ace-step-1.5' || engine === FLASH_ENGINE_ID ? engine : null
}

function isAceSourceArtifact(artifact: ArtifactRecord) {
  return artifact.media_type === 'audio/wav' && artifact.audio != null
}

const historyEngine = (item: HistoryItem) => item.run?.engine_id ?? item.engine_id ?? item.provenance?.engine_id ?? minimaxId
const isLegacyMiniMaxHistory = (item: HistoryItem) => historyEngine(item) === minimaxId && !item.run?.project_id
const isRetryableMusicRun = (run: RunResponse) => ['minimax-music3', 'ace-step-1.5', FLASH_ENGINE_ID].includes(run.engine_id) &&
  ['completed', 'failed', 'cancelled', 'interrupted'].includes(run.status)

function prettyState(state: string) {
  return state.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export function settingsSaveMessage(settings: Pick<Settings, 'restart_required' | 'model_reload_required'>): string {
  const restartRequired = Boolean(settings.restart_required)
  const modelReloadRequired = Boolean(settings.model_reload_required)
  if (restartRequired && modelReloadRequired) return 'Settings saved. Restart the app and unload/reload the model to apply all changes.'
  if (restartRequired) return 'Settings saved. Restart the app to apply server, log, or frontend changes.'
  if (modelReloadRequired) return 'Settings saved. Unload then load the model again to apply compute/model changes.'
  return 'Settings saved.'
}

/** Memory mode is applied while loading the model, not per generation request. */
export function isMemoryModeLocked(state: ModelStatus['state']): boolean {
  return state === 'ready' || state === 'loading' || state === 'generating' || state === 'unloading'
}

export function memoryModeHint(locked: boolean): string {
  return locked ? 'Unload then select/load to change.' : 'Select a mode before loading the model.'
}

export function normalizeMemoryMode(value: unknown): MemoryMode {
  const mode = String(value ?? 'auto')
  if (mode === 'full' || mode === 'full_gpu') return 'full'
  if (mode === 'cpu_offload') return 'cpu_offload'
  if (mode === 'aggressive' || mode === 'aggressive_low_vram') return 'aggressive'
  return 'auto'
}

export function loadedModelMemoryMode(model: ModelStatus): MemoryMode {
  return normalizeMemoryMode(model.requested_memory_mode ?? model.memory_mode)
}

export function settingsRequireModelReload(settings: Settings, model: ModelStatus): boolean {
  if (model.state !== 'ready') return false
  return settings.model_id !== model.model_id
    || (settings.model_path || '') !== (model.model_path || '')
    || (settings.hf_cache_path || '') !== (model.hf_cache_path || '')
    || settings.device !== (model.device || '')
    || settings.dtype !== (model.dtype || '')
    || normalizeMemoryMode(settings.memory_mode) !== loadedModelMemoryMode(model)
}

export function isHistoryInstrumental(item: HistoryItem): boolean {
  // New records persist the explicit mode. Never reinterpret those payloads.
  if (typeof item.instrumental === 'boolean') return item.instrumental
  if (typeof item.metadata?.instrumental === 'boolean') return item.metadata.instrumental
  // Legacy records predating the explicit flag retain the old heuristic only.
  return /instrumental\s*,?\s*no vocals/i.test(item.caption) && /^\s*\[Intro\]\s*\r?\n\s*\(instrumental\)/i.test(item.lyrics)
}

/** Restore the user-requested mode, falling back to effective mode for legacy history. */
export function historyMemoryMode(item: HistoryItem): MemoryMode {
  return normalizeMemoryMode(item.metadata?.requested_memory_mode ?? item.metadata?.memory_mode)
}

function StatusDot({ tone = 'neutral' }: { tone?: 'good' | 'warn' | 'bad' | 'neutral' }) {
  return <span className={`status-dot ${tone}`} aria-hidden="true" />
}

function StructuredErrorCallout({ title, error }: { title: string; error: FriendlyError | string | null | undefined }) {
  if (!error) return null
  const friendly = typeof error === 'string' ? { message: error } : error
  const detailEntries = friendly.details ? Object.entries(friendly.details) : []
  const hasDetails = Boolean(friendly.code || friendly.action || friendly.missingComponents?.length || detailEntries.length)
  return (
    <div className="callout danger" role="alert">
      <span className="callout-icon">×</span>
      <div>
        <strong>{title}</strong>
        <p>{friendly.message}</p>
        {friendly.missingComponents?.length ? <p className="muted">Missing: {friendly.missingComponents.join(', ')}</p> : null}
        {hasDetails ? (
          <details className="error-details">
            <summary>Details</summary>
            {friendly.code ? <p><code>{friendly.code}</code></p> : null}
            {friendly.action ? <p className="muted">Suggested action: {friendly.action}</p> : null}
            {detailEntries.length ? <pre>{JSON.stringify(friendly.details, null, 2)}</pre> : null}
          </details>
        ) : null}
      </div>
    </div>
  )
}

type RuntimeAction = 'start' | 'load' | 'unload' | 'stop'
type RuntimeActionState = { profileId: string; kind: RuntimeAction } | null
type RuntimeActionError = FriendlyError & {
  operation: RuntimeAction | 'status'
  httpStatus?: number
}

/**
 * Runtime endpoints return the same structured error envelope as the rest of
 * the API, but tests and older workers may reject with a plain object. Keep
 * both forms useful to the operator instead of replacing them with a generic
 * "something went wrong" message.
 */
function toRuntimeActionError(error: unknown, operation: RuntimeAction): RuntimeActionError {
  const friendly = getFriendlyError(error)
  const record = error && typeof error === 'object' ? error as Record<string, unknown> : null
  const payload = record?.payload && typeof record.payload === 'object' ? record.payload as Record<string, unknown> : null
  const source = payload ?? record
  const nestedError = source?.error && typeof source.error === 'object'
    ? source.error as Record<string, unknown>
    : source?.detail && typeof source.detail === 'object'
      ? source.detail as Record<string, unknown>
      : null
  const fallbackMessage = 'Something went wrong. Check the backend logs and try again.'
  const message = friendly.message !== fallbackMessage && friendly.message !== '[object Object]'
    ? friendly.message
    : typeof source?.message === 'string'
      ? source.message
      : typeof source?.detail === 'string'
        ? source.detail
        : typeof source?.error === 'string'
          ? source.error
          : typeof nestedError?.message === 'string'
            ? nestedError.message
          : friendly.message
  const code = friendly.code ?? (typeof source?.code === 'string' ? source.code : typeof nestedError?.code === 'string' ? nestedError.code : undefined)
  const details = friendly.details ?? (source?.details && typeof source.details === 'object' ? source.details as Record<string, unknown> : nestedError?.details && typeof nestedError.details === 'object' ? nestedError.details as Record<string, unknown> : undefined)
  const rawStatus = record?.status
  const httpStatus = typeof rawStatus === 'number' || typeof rawStatus === 'string' ? Number(rawStatus) : undefined
  return { ...friendly, message, code, details, operation, ...(Number.isFinite(httpStatus) ? { httpStatus } : {}) }
}

function toRuntimeStatusError(error: RuntimeStatus['error']): FriendlyError | null {
  if (!error) return null
  if (typeof error === 'string') return { message: error }
  if (typeof error !== 'object') return { message: String(error) }
  const record = error as Record<string, unknown>
  const details = record.details && typeof record.details === 'object' ? record.details as Record<string, unknown> : undefined
  const message = typeof record.message === 'string'
    ? record.message
    : typeof record.detail === 'string'
      ? record.detail
      : typeof record.error === 'string'
        ? record.error
        : 'Runtime reported an error.'
  return {
    message,
    code: typeof record.code === 'string' ? record.code : undefined,
    details,
    action: details && typeof details.action === 'string' ? details.action : undefined,
  }
}

function runtimePendingMessage(engineId: string, kind: RuntimeAction): string {
  if (kind === 'load') {
    return engineId === 'ace-step-1.5'
      ? 'Loading runtime… The first ACE initialization can take several minutes (ACE-Step may need extra setup). Keep this page open; progress is reported by the backend when available.'
      : 'Loading runtime… The first initialization can take several minutes. Keep this page open while the backend prepares the worker.'
  }
  if (kind === 'start') return 'Starting runtime… Waiting for the backend worker to become ready.'
  if (kind === 'unload') return 'Unloading runtime… Waiting for the backend to release model memory.'
  return 'Stopping runtime… Waiting for the backend worker to exit cleanly.'
}

function RuntimeErrorCallout({ error, profileStatus }: { error: RuntimeActionError; profileStatus?: RuntimeStatus }) {
  const backendError = toRuntimeStatusError(profileStatus?.error)
  const detailEntries = error.details ? Object.entries(error.details) : []
  const backendDetailEntries = backendError?.details ? Object.entries(backendError.details) : []
  const hasDetails = Boolean(error.code || error.httpStatus != null || error.action || error.missingComponents?.length || backendError?.code || backendError?.action || detailEntries.length || backendDetailEntries.length || (backendError && backendError.message !== error.message))
  return (
    <div className="callout danger runtime-error-callout" role="alert">
      <span className="callout-icon">×</span>
      <div>
        <strong>Runtime {error.operation} failed</strong>
        <p>{error.message}</p>
        {error.missingComponents?.length ? <p className="muted">Missing: {error.missingComponents.join(', ')}</p> : null}
        {profileStatus?.state ? <p className="muted">Backend status: <code>{prettyState(profileStatus.state)}</code></p> : null}
        {hasDetails ? (
          <details className="error-details">
            <summary>Details</summary>
            {error.code ? <p><span className="muted">Error code:</span> <code>{error.code}</code></p> : null}
            {error.httpStatus != null ? <p><span className="muted">HTTP status:</span> <code>{error.httpStatus}</code></p> : null}
            {error.action ? <p><span className="muted">Suggested action:</span> {error.action}</p> : null}
            {error.missingComponents?.length ? <p><span className="muted">Missing components:</span> {error.missingComponents.join(', ')}</p> : null}
            {backendError && backendError.message !== error.message ? <p><span className="muted">Backend message:</span> {backendError.message}</p> : null}
            {backendError?.action ? <p><span className="muted">Backend action:</span> {backendError.action}</p> : null}
            {detailEntries.length ? <pre>{JSON.stringify(error.details, null, 2)}</pre> : null}
            {backendDetailEntries.length ? <pre>{JSON.stringify(backendError?.details, null, 2)}</pre> : null}
          </details>
        ) : null}
      </div>
    </div>
  )
}

function App() {
  const [editorArtifactId, setEditorArtifactId] = useState<string | null>(null)
  const [editorHistoryId, setEditorHistoryId] = useState<string | null>(null)
  const [view, setView] = useState<View>(() => typeof window === 'undefined' ? 'studio' : parseStudioUrl(window.location).route)
  const [studio, dispatchStudio] = useReducer(studioReducer, undefined, () => initialStudioState(typeof window === 'undefined' ? undefined : parseStudioUrl(window.location)))
  const [selectedEngineId, setSelectedEngineId] = useState(() => { try { return localStorage.getItem('lms.studio.engine') || 'minimax-music3' } catch { return 'minimax-music3' } })
  // An explicit (stored or clicked) engine always wins over the Studio
  // default that discovery advertises for first-time users.
  const engineChosenRef = useRef<boolean>((() => { try { return Boolean(localStorage.getItem('lms.studio.engine')) } catch { return false } })())
  const [engineTasks, setEngineTasks] = useState<Record<string, string>>({})
  const selectEngine = (id: string, task?: string) => {
    engineChosenRef.current = true
    setSelectedEngineId(id)
    setRunError(null)
    if (task) setEngineTasks(current => ({ ...current, [id]: task }))
    try { localStorage.setItem('lms.studio.engine', id) } catch { /* storage may be unavailable */ }
  }
  const [flashOptions, setFlashOptions] = useState<FlashOptions>(DEFAULT_FLASH_OPTIONS)
  const patchFlash = (patch: Partial<FlashOptions>) => setFlashOptions(current => ({ ...current, ...patch }))
  const [aceThinking, setAceThinking] = useState(true)
  const [aceNumTakes, setAceNumTakes] = useState(1)
  const [aceBpm, setAceBpm] = useState<number | ''>('')
  const [aceKeyScale, setAceKeyScale] = useState('')
  const [aceTimeSignature, setAceTimeSignature] = useState('')
  const [aceSteps, setAceSteps] = useState<number | ''>('')
  const [aceGuidance, setAceGuidance] = useState<number | ''>('')
  const [aceLmTemperature, setAceLmTemperature] = useState<number | ''>('')
  const [aceLmCfg, setAceLmCfg] = useState<number | ''>('')
  const [aceLmTopK, setAceLmTopK] = useState<number | ''>('')
  const [aceLmTopP, setAceLmTopP] = useState<number | ''>('')
  const [aceLmRepetitionPenalty, setAceLmRepetitionPenalty] = useState<number | ''>('')
  const [aceCoverStrength, setAceCoverStrength] = useState(0.7)
  const [aceRepaintStart, setAceRepaintStart] = useState(0)
  const [aceRepaintEnd, setAceRepaintEnd] = useState(5)
  const [aceSource, setAceSource] = useState<{ artifact: ArtifactRecord; take: TakeResponse; projectId: string | null } | null>(null)
  const [projectNameDraft, setProjectNameDraft] = useState('')
  const [projectDescriptionDraft, setProjectDescriptionDraft] = useState('')
  const [projectSaving, setProjectSaving] = useState(false)
  const [compositionSaving, setCompositionSaving] = useState(false)
  const [runLoading, setRunLoading] = useState(false)
  const [retryingRun, setRetryingRun] = useState(false)

  useEffect(() => { closeAllHelpPopovers() }, [view])
  const [runError, setRunError] = useState<string | null>(null)
  const inputScope = selectedEngineId === 'yue2' ? JSON.stringify([selectedEngineId, studio.selectedProjectId]) : selectedEngineId
  const [inputs, setInputs] = useState<Record<string, StudioInput>>({})
  const input = inputs[inputScope] ?? initialInput
  const { caption_mode: captionMode, caption, lyrics, instrumental, duration, seed, structured, captionUndo } = input
  const patchInput = (patch: Partial<StudioInput>, scope = inputScope) => {
    setInputs(previous => ({ ...previous, [scope]: { ...(previous[scope] ?? initialInput), ...patch } }))
  }
  const setCaptionMode = (value: CaptionMode) => patchInput({ caption_mode: value })
  const setCaption = (value: string) => patchInput({ caption: value })
  const setLyrics = (value: string) => patchInput({ lyrics: value })
  const setInstrumental = (value: boolean) => patchInput({ instrumental: value })
  const setDuration = (value: number) => patchInput({ duration: value })
  const setSeed = (value: number) => patchInput({ seed: value })
  const setCaptionUndo = (value: string | null) => patchInput({ captionUndo: value })
  const [yueReadyScope, setYueReadyScope] = useState<string | null>(null)
  const [yueReuse, setYueReuse] = useState<{ projectId: string | null; draft: Draft } | null>(null)
  const [memoryMode, setMemoryMode] = useState<MemoryMode>('auto')
  // Generation uses the mode applied to the live pipeline. Settings keeps a
  // separate future default because changing it must not claim to alter a
  // model that is already loaded.
  const [settingsMemoryMode, setSettingsMemoryMode] = useState<MemoryMode>('auto')
  const [system, setSystem] = useState<SystemInfo>(DEFAULT_SYSTEM)
  const [model, setModel] = useState<ModelStatus>(DEFAULT_MODEL)
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS)
  const [engineDiscovery, setEngineDiscovery] = useState<EngineDiscoveryResponse>(DEFAULT_ENGINE_DISCOVERY)
  const [connectionState, setConnectionState] = useState<ConnectionState>('connecting')
  const [modelLoadError, setModelLoadError] = useState<FriendlyError | null>(null)
  const [downloadStatus, setDownloadStatus] = useState<ModelDownloadStatus | null>(null)
  const [downloadingModel, setDownloadingModel] = useState(false)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [currentJob, setCurrentJob] = useState<Job | null>(null)
  const [jobSubmitting, setJobSubmitting] = useState(false)
  const [jobEvent, setJobEvent] = useState<JobEvent | null>(null)
  const [jobStartedAt, setJobStartedAt] = useState<number | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [latestAudio, setLatestAudio] = useState<{ url?: string; metadata?: AudioMetadata; title?: string }>({})
  const { toast, showToast } = useToast()
  const [settingsSaving, setSettingsSaving] = useState(false)
  const [loadingModel, setLoadingModel] = useState(false)
  const lyricsRef = useRef<HTMLTextAreaElement>(null)
  const eventCleanupRef = useRef<(() => void) | null>(null)
  const restoredJobRef = useRef(false)
  const modelLoadErrorRef = useRef<FriendlyError | null>(null)
  const studioRef = useRef(studio)
  studioRef.current = studio

  useEffect(() => {
    dispatchStudio({ type: 'route', route: view })
  }, [view])

  useEffect(() => {
    syncStudioUrl({ ...studio, route: view })
  }, [studio.selectedProjectId, studio.noProject, studio.selectedCompositionId, studio.selectedComparisonId, studio.selectedRunId, studio.selectedTakeId, view])

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await api.listHistory())
    } catch { /* Retain the most recently fetched history during a transient error. */ }
  }, [])
  useEffect(() => { if (view === 'history') void refreshHistory() }, [view, refreshHistory])

  const attachJobStream = useCallback((job: Job) => {
    eventCleanupRef.current?.()
    eventCleanupRef.current = api.subscribeJobEvents(job.id, (event) => {
      setJobEvent(event)
      if (event.elapsed_seconds != null) setElapsed(event.elapsed_seconds)
    }, () => undefined)
  }, [])

  const restoreActiveJob = useCallback(async () => {
    if (restoredJobRef.current) return
    restoredJobRef.current = true
    try {
      const jobs = await api.listJobs()
      const active = jobs.find((job) => ACTIVE_JOB_STATES.includes(job.state))
      if (!active) return
      setCurrentJob(active)
      setJobEvent({ phase: active.phase ?? active.state, message: active.message ?? undefined })
      if (active.started_at) {
        setJobStartedAt(new Date(active.started_at).getTime())
        setElapsed(active.elapsed_seconds ?? Math.max(0, (Date.now() - new Date(active.started_at).getTime()) / 1000))
      } else {
        setJobStartedAt(Date.now())
        setElapsed(active.elapsed_seconds ?? 0)
      }
      attachJobStream(active)
    } catch {
      restoredJobRef.current = false
    }
  }, [attachJobStream])

  const connect = useCallback(async () => {
    setConnectionState('connecting')
    try {
      const healthy = await api.fetchWithRetry(() => api.checkHealth().then((ok) => {
        if (!ok) throw new Error('Backend health check failed')
        return ok
      }), 3, 400)
      if (!healthy) throw new Error('Backend health check failed')
      const [nextSystem, nextModel, nextSettings] = await api.fetchWithRetry(() => Promise.all([
        api.getSystem(),
        api.getModelStatus(),
        api.getSettings(),
      ]), 2, 300)
      setSystem(nextSystem)
      setModel((current) => {
        const merged = { ...DEFAULT_MODEL, ...nextModel }
        const persistedError = modelLoadErrorRef.current
        if (persistedError && merged.state !== 'error' && current.state === 'error') {
          return { ...merged, state: 'error', error: persistedError.message }
        }
        return merged
      })
      const configuredMode = normalizeMemoryMode(nextSettings.memory_mode)
      setMemoryMode(isMemoryModeLocked(nextModel.state) ? loadedModelMemoryMode(nextModel) : configuredMode)
      setSettingsMemoryMode(configuredMode)
      setSettings(nextSettings)
      setConnectionState('connected')
      api.getEngineDiscovery()
        .then((discovery) => {
          setEngineDiscovery(discovery)
          dispatchStudio({ type: 'discovery', discovery })
          const savedEngine = (() => { try { return localStorage.getItem('lms.studio.engine') } catch { return null } })()
          const studioEngines = discovery.engines.filter(item => !['auk', 'audio-tools', 'sheetsage2'].includes(item.definition.id))
          const studioDefault = discovery.studio_default_engine_id ?? discovery.default_engine_id
          const defaultEngine = studioEngines.find(item => item.definition.id === savedEngine) ?? studioEngines.find(item => item.definition.id === studioDefault) ?? studioEngines.find(item => item.definition.id === discovery.default_engine_id) ?? studioEngines[0]
          if (defaultEngine) {
            setSelectedEngineId(current => engineChosenRef.current && studioEngines.some(item => item.definition.id === current) ? current : defaultEngine.definition.id)
          }
        })
        .catch(() => {
          setEngineDiscovery(DEFAULT_ENGINE_DISCOVERY)
          dispatchStudio({ type: 'discovery', discovery: DEFAULT_ENGINE_DISCOVERY })
        })
      api.getProjects()
        .then((projects) => {
          dispatchStudio({ type: 'projects', projects })
          const requested = studioRef.current.selectedProjectId
          if (requested && projects.some((project) => project.id === requested)) dispatchStudio({ type: 'project-selected', projectId: requested })
          else if (!requested && !studioRef.current.noProject && !studioRef.current.selectedRunId && projects.length === 1) dispatchStudio({ type: 'project-selected', projectId: projects[0].id })
        })
        .catch(() => dispatchStudio({ type: 'projects', projects: [] }))
      await restoreActiveJob()
      await refreshHistory()
    } catch {
      setConnectionState('disconnected')
    }
  }, [refreshHistory, restoreActiveJob])

  useEffect(() => {
    connect()
  }, [connect])

  useEffect(() => {
    if (connectionState !== 'disconnected') return
    const timer = window.setInterval(() => { connect() }, 5000)
    return () => window.clearInterval(timer)
  }, [connectionState, connect])

  useEffect(() => {
    if (!jobStartedAt || !currentJob || currentJob.state === 'completed' || currentJob.state === 'failed' || currentJob.state === 'cancelled') return
    const timer = window.setInterval(() => setElapsed((Date.now() - jobStartedAt) / 1000), 250)
    return () => window.clearInterval(timer)
  }, [currentJob, jobStartedAt])

  useEffect(() => () => eventCleanupRef.current?.(), [])

  const effectiveCaption = useMemo(() => {
    const source = captionMode === 'structured' ? buildStructuredCaption(structured) : caption
    return instrumental ? buildEffectiveInstrumentalCaption(source) : source
  }, [caption, captionMode, instrumental, structured])
  // Keep the user's vocal draft untouched in the editor, but never send it in
  // instrumental mode: the model receives and previews the explicit minimum scaffold.
  const effectiveLyrics = instrumental ? buildInstrumentalLyrics() : lyrics
  const inlineIssues = useMemo(() => findInlineTagIssues(lyrics), [lyrics])
  const backendConnected = connectionState === 'connected'
  // The ML-light control plane may defer CUDA diagnostics to the worker.
  // Unknown is not treated as unavailable; a real worker load still gates the
  // model state and reports an actionable error if CUDA is missing.
  const cudaUsable = system.cuda_available !== false
  const canGenerate = backendConnected && cudaUsable && model.state === 'ready' && !jobSubmitting && !loadingModel && !downloadingModel && !currentJob?.state?.match(/queued|loading|generating|decoding|saving/)
  const modelSource = settings.model_source ?? 'hub'
  const canLoadModel = backendConnected && cudaUsable && !loadingModel && !downloadingModel && model.state !== 'not_downloaded' && model.state !== 'downloading'
  const needsDownload = backendConnected && (model.state === 'not_downloaded' || model.state === 'downloading')

  const insertTag = (tag: string) => {
    const element = lyricsRef.current
    if (!element) {
      const lineEnding = lyrics.includes('\r\n') ? '\r\n' : lyrics.includes('\r') ? '\r' : '\n'
      const prefix = lyrics && !lyrics.endsWith('\n') && !lyrics.endsWith('\r') ? lineEnding : ''
      setLyrics(`${lyrics}${prefix}${tag}${lineEnding}`)
      return
    }
    const rawOffset = (offset: number) => {
      let index = 0
      while (offset-- > 0 && index < lyrics.length) index += lyrics.startsWith('\r\n', index) ? 2 : 1
      return index
    }
    const start = rawOffset(element.selectionStart)
    const end = rawOffset(element.selectionEnd)
    const before = lyrics.slice(0, start)
    const after = lyrics.slice(end)
    const lineEnding = lyrics.includes('\r\n') ? '\r\n' : lyrics.includes('\r') ? '\r' : '\n'
    const prefix = before && !before.endsWith('\n') && !before.endsWith('\r') ? `${before}${lineEnding}` : before
    const insertion = `${tag}${lineEnding}`
    const next = `${prefix}${insertion}${after}`
    setLyrics(next)
    requestAnimationFrame(() => {
      element.focus()
      const cursor = (prefix + insertion).replaceAll('\r\n', '\n').length
      element.setSelectionRange(cursor, cursor)
    })
  }

  const fixIssue = (lineNumber: number) => {
    setLyrics(fixInlineTagAtLine(lyrics, lineNumber))
  }

  const setPreset = (value: string) => {
    if (captionMode === 'simple') setCaptionUndo(caption)
    setCaption(value)
    setCaptionMode('simple')
    showToast('Preset loaded into Simple caption. Edit before rendering.', 'success')
  }

  const undoPreset = () => {
    if (captionUndo == null) return
    setCaption(captionUndo)
    setCaptionUndo(null)
    showToast('Previous caption restored.', 'success')
  }

  const loadModel = async () => {
    setLoadingModel(true)
    setModelLoadError(null)
    modelLoadErrorRef.current = null
    setModel((value) => ({ ...value, state: 'loading', error: null, message: 'Loading model components…' }))
    try {
      const next = await api.loadModel({
        model_id: settings.model_id,
        model_path: settings.model_path,
        hf_cache_path: settings.hf_cache_path,
        memory_mode: settingsMemoryMode,
        device: settings.device,
        dtype: settings.dtype,
        model_source: modelSource,
      })
      setModel({ ...DEFAULT_MODEL, ...next })
      setMemoryMode(loadedModelMemoryMode(next))
      showToast('Model is ready.', 'success')
    } catch (error) {
      const friendly = getFriendlyError(error)
      setModelLoadError(friendly)
      modelLoadErrorRef.current = friendly
      setModel((value) => ({ ...value, state: 'error', error: friendly.message }))
      showToast(friendly.message, 'error')
    } finally {
      setLoadingModel(false)
    }
  }

  const downloadModel = async () => {
    setDownloadingModel(true)
    setModelLoadError(null)
    modelLoadErrorRef.current = null
    setModel((value) => ({ ...value, state: 'downloading', error: null, message: 'Downloading model components…' }))
    try {
      const next = await api.startModelDownload({
        model_id: settings.model_id,
        model_path: modelSource === 'local' ? settings.model_path : undefined,
        hf_cache_path: settings.hf_cache_path,
      })
      setModel({ ...DEFAULT_MODEL, ...next })
      showToast('Model download started.', 'info')
    } catch (error) {
      const friendly = getFriendlyError(error)
      setModelLoadError(friendly)
      modelLoadErrorRef.current = friendly
      setModel((value) => ({ ...value, state: 'error', error: friendly.message }))
      showToast(friendly.message, 'error')
    } finally {
      setDownloadingModel(false)
    }
  }

  const unloadModel = async () => {
    setLoadingModel(true)
    setModel((value) => ({ ...value, state: 'unloading', message: 'Releasing model memory…' }))
    try {
      const next = await api.unloadModel()
      setModel({ ...DEFAULT_MODEL, ...next })
      setModelLoadError(null)
      modelLoadErrorRef.current = null
      // Once unloaded, the generation selector is editable again and starts
      // from the saved future default rather than the old live pipeline.
      setMemoryMode(settingsMemoryMode)
      showToast('Model unloaded and GPU memory released.', 'success')
    } catch (error) {
      const friendly = getFriendlyError(error)
      setModelLoadError(friendly)
      modelLoadErrorRef.current = friendly
      setModel((value) => ({ ...value, state: 'error', error: friendly.message }))
      showToast(friendly.message, 'error')
    } finally {
      setLoadingModel(false)
    }
  }

  const submitGeneration = async (request: GenerationRequest, label: string) => {
    if (jobSubmitting) return false
    setJobSubmitting(true)
    try {
      const job = await api.createJob(request)
      setCurrentJob(job)
      setJobEvent({ phase: job.phase ?? (job.state === 'queued' ? 'queued' : job.status ?? job.state), message: job.message ?? undefined })
      const now = Date.now()
      setJobStartedAt(now)
      setElapsed(0)
      attachJobStream(job)
      showToast(label, 'info')
      return true
    } catch (error) {
      showToast(friendlyErrorMessage(error), 'error')
      return false
    } finally {
      setJobSubmitting(false)
    }
  }

  const startJob = async (preview: boolean) => {
    if (selectedEngineId !== 'minimax-music3' && !studio.selectedProjectId) return
    if (studio.selectedProjectId) {
      await submitDomainRun(preview)
      return
    }
    const selectedDuration = preview ? 10 : normalizeDuration(duration, isAceTextTask ? 600 : 300)
    const request: GenerationRequest = {
      caption: effectiveCaption,
      lyrics: effectiveLyrics,
      duration: selectedDuration,
      seed,
      // The generation request must describe the live pipeline. The selector
      // is locked whenever this model state has a load-time mode applied.
      memory_mode: isMemoryModeLocked(model.state) ? loadedModelMemoryMode(model) : memoryMode,
      instrumental,
      type: preview ? 'preview' : 'full',
    }
    const validation = validateGenerationRequest(request, instrumental, isAceTextTask ? 600 : 300)
    if (!validation.valid) {
      showToast(validation.errors[0], 'error')
      return
    }
    if (system.cuda_available === false) {
      showToast('MiniMax Music 3 official inference currently requires CUDA.', 'error')
      return
    }
    if (model.state !== 'ready') {
      showToast('Load the model before starting a render.', 'error')
      return
    }
    await submitGeneration(request, preview ? '10-second preview queued.' : 'Full song queued.')
  }

  useEffect(() => {
    if (!currentJob || !['queued', 'loading', 'generating', 'decoding', 'saving'].includes(currentJob.state)) return
    let active = true
    const timer = window.setInterval(() => {
      api.getJob(currentJob.id).then((job) => { if (active) setCurrentJob(job) }).catch(() => undefined)
    }, 1800)
    return () => { active = false; window.clearInterval(timer) }
  }, [currentJob?.id, currentJob?.state])

  useEffect(() => {
    const projectId = studio.selectedProjectId
    if (!projectId || !backendConnected) return
    let active = true
    Promise.all([api.listCompositions(projectId), api.listRuns({ project_id: projectId })]).then(([compositions, runs]) => {
      if (!active || studioRef.current.selectedProjectId !== projectId) return
      dispatchStudio({ type: 'compositions', compositions })
      dispatchStudio({ type: 'runs', runs })
      const requestedComposition = studioRef.current.selectedCompositionId
      if (requestedComposition && compositions.some((item) => item.id === requestedComposition)) dispatchStudio({ type: 'composition-selected', compositionId: requestedComposition })
      else if (compositions.length) dispatchStudio({ type: 'composition-selected', compositionId: compositions[0].id })
      const requestedRun = studioRef.current.selectedRunId
      if (requestedRun && runs.some((item) => item.id === requestedRun)) dispatchStudio({ type: 'run-selected', runId: requestedRun })
      // Do not fall back to an older run if a just-submitted run is already
      // authoritative in the reducer but absent from this in-flight GET.
      else if (!requestedRun && runs.length) dispatchStudio({ type: 'run-selected', runId: runs[0].id })
    }).catch((error) => { if (active) setRunError(friendlyErrorMessage(error)) })
    return () => { active = false }
  }, [studio.selectedProjectId, backendConnected])

  const selectedDomainRunStatus = studio.runs.find((item) => item.id === studio.selectedRunId)?.status
  useEffect(() => {
    const runId = studio.selectedRunId
    if (!runId || !backendConnected) return
    let active = true
    const loadRunDetails = () => {
      Promise.all([
        api.getRun(runId),
        api.listRunEvents(runId),
        api.listTakes(runId),
        api.currentSelection(runId),
        api.getRunLineage(runId),
      ]).then(([run, events, takes, selection, lineage]) => {
        if (!active || studioRef.current.selectedRunId !== runId) return
        dispatchStudio({ type: 'run-updated', run })
        dispatchStudio({ type: 'events', events })
        dispatchStudio({ type: 'takes', takes })
        dispatchStudio({ type: 'selection', selection })
        dispatchStudio({ type: 'lineage', lineage })
        const requestedTakeId = studioRef.current.selectedTakeId
        if (requestedTakeId && takes.some((take) => take.id === requestedTakeId)) dispatchStudio({ type: 'take-selected', takeId: requestedTakeId })
        else if (selection?.take_id) dispatchStudio({ type: 'take-selected', takeId: selection.take_id })
      }).catch((error) => { if (active) setRunError(friendlyErrorMessage(error)) })
    }
    loadRunDetails()
    const isActive = ['queued', 'loading', 'generating', 'decoding', 'saving'].includes(selectedDomainRunStatus ?? '')
    const timer = isActive ? window.setInterval(loadRunDetails, 1000) : undefined
    return () => { active = false; if (timer) window.clearInterval(timer) }
  }, [studio.selectedRunId, selectedDomainRunStatus, backendConnected])

  useEffect(() => {
    if (!currentJob || !['completed', 'failed', 'cancelled'].includes(currentJob.state)) return
    eventCleanupRef.current?.()
    eventCleanupRef.current = null
    if (currentJob.state === 'completed') {
      const metadata = (currentJob.metadata ?? currentJob.request ?? undefined) as AudioMetadata | undefined
      const title = currentJob.request?.type === 'preview' ? '10-second preview' : 'Latest render'
      if (currentJob.audio_url || !currentJob.history_id) {
        setLatestAudio({ url: currentJob.audio_url ?? undefined, metadata, title })
      } else {
        // JobResponse points to durable history; resolve its audio endpoint after completion.
        api.getHistory(currentJob.history_id).then((item) => setLatestAudio({ url: item.audio_url, metadata: item.metadata, title })).catch(() => setLatestAudio({ metadata, title }))
      }
      refreshHistory()
      showToast('Render complete. Your audio is ready below.', 'success')
    } else if (currentJob.state === 'failed') showToast(currentJob.error ?? currentJob.message ?? 'Generation failed.', 'error')
    else if (currentJob.state === 'cancelled') showToast('Generation cancelled.', 'info')
  }, [currentJob?.state, currentJob?.id, refreshHistory, showToast])

  const cancelQueued = async () => {
    if (!currentJob || currentJob.state !== 'queued') return
    try {
      const job = await api.cancelJob(currentJob.id)
      setCurrentJob(job)
      showToast('Queued job cancelled.', 'info')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }

  useEffect(() => {
    if (!backendConnected || model.state !== 'downloading') return
    let active = true
    const refresh = () => {
      Promise.all([
        api.getModelDownloadStatus().catch(() => null),
        api.getModelStatus().catch(() => null),
      ]).then(([download, status]) => {
        if (!active) return
        if (download) setDownloadStatus(download)
        if (status) {
          setModel((current) => {
            const merged = { ...DEFAULT_MODEL, ...status }
            const persistedError = modelLoadErrorRef.current
            if (persistedError && merged.state !== 'error' && current.state === 'error') {
              return { ...merged, state: 'error', error: persistedError.message }
            }
            return merged
          })
        }
      })
    }
    refresh()
    const timer = window.setInterval(refresh, 2500)
    return () => { active = false; window.clearInterval(timer) }
  }, [backendConnected, model.state])

  const historyDuration = (item: HistoryItem): number => {
    if (item.type === 'preview') return 10
    const value = Number(item.requested_duration)
    return Number.isFinite(value) ? Math.min(300, Math.max(10, value)) : 10
  }

  const reuseHistory = (item: HistoryItem) => {
    const itemIsInstrumental = isHistoryInstrumental(item)
    const itemMemoryMode = historyMemoryMode(item)
    const liveModeLocked = isMemoryModeLocked(model.state)
    const liveMode = loadedModelMemoryMode(model)
    selectEngine(minimaxId)
    dispatchStudio({ type: 'project-selected', projectId: null, noProject: true })
    patchInput({ caption_mode: 'simple', caption: item.caption, lyrics: item.lyrics,
      duration: historyDuration(item), seed: item.seed, instrumental: itemIsInstrumental, captionUndo: null }, minimaxId)
    // Keep the requested mode as the future setting. A live model cannot be
    // changed by merely restoring a history record, so leave the applied
    // generation value untouched until the user unloads/reloads it.
    setSettingsMemoryMode(itemMemoryMode)
    setSettings((value) => ({ ...value, memory_mode: itemMemoryMode }))
    if (!liveModeLocked || liveMode === itemMemoryMode) setMemoryMode(itemMemoryMode)
    setView('studio')
    if (liveModeLocked && liveMode !== itemMemoryMode) {
      showToast('History restored. Unload the model, then load the requested memory mode before rendering.', 'info')
    } else {
      showToast('Generation settings restored exactly.', 'success')
    }
  }

  const regenerateHistory = async (item: HistoryItem, variation = false) => {
    if (system.cuda_available === false) {
      showToast('MiniMax Music 3 official inference currently requires CUDA.', 'error')
      return
    }
    if (model.state !== 'ready') {
      showToast('Load the model before regenerating a history item.', 'error')
      return
    }
    if (currentJob && ['queued', 'loading', 'generating', 'decoding', 'saving'].includes(currentJob.state)) {
      showToast('Wait for the current render to finish before starting another.', 'error')
      return
    }
    const itemIsInstrumental = isHistoryInstrumental(item)
    const itemMemoryMode = historyMemoryMode(item)
    const liveMode = loadedModelMemoryMode(model)
    if (itemMemoryMode !== liveMode) {
      selectEngine(minimaxId)
      dispatchStudio({ type: 'project-selected', projectId: null, noProject: true })
      patchInput({ caption_mode: 'simple', caption: item.caption, lyrics: item.lyrics, duration: historyDuration(item),
        seed: variation ? randomSeed() : item.seed, instrumental: itemIsInstrumental, captionUndo: null }, minimaxId)
      setSettingsMemoryMode(itemMemoryMode)
      setSettings((value) => ({ ...value, memory_mode: itemMemoryMode }))
      setView('studio')
      showToast('History restored, but its memory mode is not loaded. Unload then load the requested mode before rendering.', 'error')
      return
    }
    const itemType = item.type === 'preview' ? 'preview' : 'full'
    const request: GenerationRequest = {
      caption: item.caption,
      lyrics: item.lyrics,
      duration: historyDuration(item),
      seed: variation ? randomSeed() : item.seed,
      memory_mode: itemMemoryMode,
      instrumental: itemIsInstrumental,
      type: itemType,
    }
    const validation = validateGenerationRequest(request, itemIsInstrumental)
    if (!validation.valid) {
      showToast(validation.errors[0], 'error')
      return
    }
    // Also restore the controls so the exact payload remains visible while the job runs.
    selectEngine(minimaxId)
    dispatchStudio({ type: 'project-selected', projectId: null, noProject: true })
    patchInput({ caption_mode: 'simple', caption: item.caption, lyrics: item.lyrics, duration: request.duration,
      seed: request.seed, instrumental: itemIsInstrumental, captionUndo: null }, minimaxId)
    setMemoryMode(itemMemoryMode)
    setView('studio')
    await submitGeneration(request, variation ? 'New seed variation queued.' : 'Same seed regeneration queued.')
  }
  const openHistoryRun = async (item: HistoryItem) => {
    if (!item.run?.id) return
    try {
      const run = await api.getRun(item.run.id)
      dispatchStudio({ type: 'project-selected', projectId: run.project_id ?? null, noProject: !run.project_id })
      dispatchStudio({ type: 'composition-selected', compositionId: run.composition_version_id ?? null })
      dispatchStudio({ type: 'run-selected', runId: run.id })
      if (run.engine_id === 'yue2') {
        setYueReuse({ projectId: run.project_id ?? null, draft: draftFromYueTask(run.requested_payload) })
        selectEngine('yue2', run.task_type)
        setView('studio')
      } else {
        setRunError(null)
        setView('projects')
      }
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }

  const selectedProject = studio.projects.find((project) => project.id === studio.selectedProjectId) ?? null
  const selectedEngine = engineDiscovery.engines.find((item) => item.definition.id === selectedEngineId) ?? null
  const availableTasks: TaskDefinition[] = selectedEngine?.tasks?.length ? selectedEngine.tasks
    : selectedEngine?.definition.tasks?.length ? selectedEngine.definition.tasks
      : [{ id: selectedEngine?.definition.task_type ?? 'minimax-music3.generate', display_name: selectedEngine?.definition.display_name ?? 'Generate', limits: selectedEngine?.definition.limits ?? {} }]
  const selectedTask = availableTasks.find(task => task.id === engineTasks[selectedEngineId]) ?? availableTasks[0]
  const selectedTaskId = selectedTask.id
  const selectedInstallation = selectedEngine?.installation
  const selectedProfile = selectedEngine?.runtime_profile
  const isAceTask = selectedTaskId.startsWith('ace-step-1.5')
  const isAceTextTask = isAceTask && selectedTaskId.endsWith('.text2music')
  const durationMax = isAceTextTask ? 600 : Math.max(10, Number(selectedTask?.limits?.max_duration_seconds ?? 300))
  const requestValidation = validateGenerationRequest({ caption: effectiveCaption, lyrics: effectiveLyrics, duration, seed, memory_mode: memoryMode }, instrumental, durationMax)
  const durationPresetsForTask = Array.from(new Set([...durationPresets.filter((value) => value <= durationMax), durationMax])).sort((a, b) => a - b)
  const sourceOptions = studio.takes.flatMap(take => take.artifacts.filter(isAceSourceArtifact).map(artifact => ({ artifact, take })))
  const retainedSource = aceSource?.projectId === studio.selectedProjectId ? aceSource : null
  if (retainedSource && !sourceOptions.some(option => option.artifact.id === retainedSource.artifact.id)) sourceOptions.push(retainedSource)
  const selectedSourceArtifact = sourceOptions.find(option => option.artifact.id === retainedSource?.artifact.id)?.artifact
  const aceSourceArtifactId = selectedSourceArtifact?.id ?? null
  const sourceDuration = selectedSourceArtifact?.audio?.duration ?? null
  const repaintRangeValid = !selectedTaskId.endsWith('.repaint') || (
    Number.isFinite(sourceDuration) && Number.isFinite(aceRepaintStart) && Number.isFinite(aceRepaintEnd) &&
    aceRepaintStart >= 0 && aceRepaintStart < aceRepaintEnd && aceRepaintEnd <= Number(sourceDuration)
  )
  const canSubmitDomain = backendConnected && cudaUsable && !runLoading && Boolean(
    studio.selectedProjectId && selectedEngine && selectedInstallation && selectedInstallation.usable !== false && selectedProfile && selectedProfile.enabled !== false,
  )
  const isAceDerived = isAceTask && !isAceTextTask
  const isFlash = isFlashTask(selectedTaskId)
  const isFlashRetake = selectedTaskId === FLASH_RETAKE_TASK_ID
  const flashSourceOptions = studio.takes.flatMap(take => take.artifacts.filter(isAceSourceArtifact).map(artifact => ({ artifact, take })))
    .filter(({ take }) => studio.runs.find(run => run.id === take.run_id)?.engine_id === FLASH_ENGINE_ID)
  const flashSourceArtifact = flashSourceOptions.find(option => option.artifact.id === flashOptions.retakeSourceArtifactId)?.artifact ?? null
  const flashIssue = isFlash ? validateFlashInput({ taskId: selectedTaskId, caption: effectiveCaption, lyrics: effectiveLyrics, instrumental, duration, seed, preview: false, options: flashOptions })
    ?? (isFlashRetake && flashSourceArtifact?.audio && flashOptions.keepSeconds >= flashSourceArtifact.audio.duration ? `Keep less than the source length (${flashSourceArtifact.audio.duration.toFixed(1)}s).` : null) : null
  const canSubmitCurrent = studio.selectedProjectId ? canSubmitDomain : selectedEngineId === minimaxId && canGenerate
  const canRenderCurrent = canSubmitCurrent && (isFlash
    ? !flashIssue
    : isAceDerived
      ? !validateSeed(seed) && !inlineIssues.length && Boolean(selectedSourceArtifact && repaintRangeValid)
      : requestValidation.valid)

  const createProject = async (event?: FormEvent) => {
    event?.preventDefault()
    const name = projectNameDraft.trim()
    if (!name) { showToast('Name your project before creating it.', 'error'); return }
    setProjectSaving(true)
    try {
      const project = await api.createProject({ name, description: projectDescriptionDraft.trim() || null })
      dispatchStudio({ type: 'projects', projects: [project, ...studio.projects] })
      dispatchStudio({ type: 'project-selected', projectId: project.id })
      setProjectNameDraft(''); setProjectDescriptionDraft(''); setView('projects')
      showToast('Project created. Save a composition version to begin.', 'success')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
    finally { setProjectSaving(false) }
  }
  const updateProject = async (id: string, payload: { name?: string; description?: string | null }) => {
    try { const project = await api.updateProject(id, payload); dispatchStudio({ type: 'projects', projects: studio.projects.map((item) => item.id === project.id ? project : item) }); showToast('Project details updated.', 'success') }
    catch (error) { showToast(friendlyErrorMessage(error), 'error'); throw error }
  }
  const deleteProject = async (id: string) => {
    try { await api.deleteProject(id); const remaining = studio.projects.filter((item) => item.id !== id); dispatchStudio({ type: 'projects', projects: remaining }); if (studio.selectedProjectId === id) dispatchStudio({ type: 'project-selected', projectId: remaining[0]?.id ?? null }); showToast('Project deleted.', 'info') }
    catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }
  const saveCompositionVersion = async () => {
    if (!studio.selectedProjectId) { showToast('Select or create a project first.', 'error'); setView('projects'); return }
    setCompositionSaving(true)
    try {
      const composition = await api.createComposition(studio.selectedProjectId, { caption: effectiveCaption, lyrics: effectiveLyrics, creative_snapshot: { caption_mode: captionMode, instrumental, duration, seed, engine_id: selectedEngineId, task_id: selectedTaskId } })
      dispatchStudio({ type: 'compositions', compositions: [composition, ...studio.compositions] }); dispatchStudio({ type: 'composition-selected', compositionId: composition.id }); showToast(`Composition v${composition.version_number} saved.`, 'success')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
    finally { setCompositionSaving(false) }
  }
  const restoreComposition = (composition: CompositionVersion) => {
    const engine = compositionRestoreEngine(composition)
    if (!engine || composition.project_id !== studio.selectedProjectId) return
    const saved = composition.creative_snapshot
    if (engine === 'yue2') {
      setYueReuse({
        projectId: composition.project_id,
        draft: draftFromYueTask({ ...saved, caption: composition.caption, lyrics: composition.lyrics }),
      })
    } else {
      patchInput({
        caption: composition.caption, lyrics: composition.lyrics, caption_mode: 'simple',
        instrumental: saved.instrumental === true, captionUndo: null,
        ...(typeof saved.duration === 'number' ? { duration: saved.duration } : {}),
        ...(typeof saved.seed === 'number' && Number.isSafeInteger(saved.seed) ? { seed: saved.seed } : {}),
      }, engine)
    }
    selectEngine(engine, typeof saved.task_id === 'string' ? saved.task_id : undefined)
    setView('studio')
  }
  const ensureCompositionVersion = async (snapshot: DomainSubmissionSnapshot, task: Record<string, unknown>): Promise<CompositionVersion> => {
    const creative = { caption_mode: snapshot.captionMode, instrumental: snapshot.instrumental, duration: task.duration ?? task.duration_seconds ?? null, seed: snapshot.seed, engine_id: snapshot.engineId, task_id: snapshot.taskId }
    const matchingVersion = snapshot.compositions.find(version =>
      version.project_id === snapshot.projectId && version.caption === snapshot.caption && version.lyrics === snapshot.lyrics &&
      Object.entries(creative).every(([key, value]) => version.creative_snapshot[key] === value))
    if (matchingVersion) return matchingVersion
    const composition = await api.createComposition(snapshot.projectId, { caption: snapshot.caption, lyrics: snapshot.lyrics, creative_snapshot: creative })
    if (studioRef.current.selectedProjectId === snapshot.projectId) {
      const currentCompositions = studioRef.current.compositions
      dispatchStudio({ type: 'compositions', compositions: [composition, ...currentCompositions.filter(item => item.id !== composition.id)] })
      dispatchStudio({ type: 'composition-selected', compositionId: composition.id })
    }
    return composition
  }
  const buildDomainTask = (snapshot: DomainSubmissionSnapshot): Record<string, unknown> => {
    if (isFlashTask(snapshot.taskId)) {
      return buildFlashTask({ taskId: snapshot.taskId, caption: snapshot.caption, lyrics: snapshot.lyrics, instrumental: snapshot.instrumental,
        duration: snapshot.duration, seed: snapshot.seed, preview: snapshot.preview, options: snapshot.flash })
    }
    if (snapshot.taskId.startsWith('ace-step-1.5')) {
      // Derived operations intentionally produce one Take in W6.  The
      // text2music take count is not a hidden control that can leak into a
      // Cover/Repaint submission.
      if (snapshot.taskId.endsWith('.cover')) return { source_artifact_id: snapshot.aceSourceArtifactId, caption: snapshot.caption, lyrics: snapshot.lyrics, seed: snapshot.seed, num_takes: 1, audio_cover_strength: snapshot.aceCoverStrength }
      if (snapshot.taskId.endsWith('.repaint')) return { source_artifact_id: snapshot.aceSourceArtifactId, caption: snapshot.caption, lyrics: snapshot.lyrics, seed: snapshot.seed, num_takes: 1, repaint_start_seconds: snapshot.aceRepaintStart, repaint_end_seconds: snapshot.aceRepaintEnd }
      return { caption: snapshot.caption, lyrics: snapshot.lyrics, duration_seconds: normalizeDuration(snapshot.duration, 600), seed: snapshot.seed, instrumental: snapshot.instrumental, thinking: snapshot.aceThinking, num_takes: snapshot.aceNumTakes, ...(snapshot.aceBpm !== '' ? { bpm: snapshot.aceBpm } : {}), ...(snapshot.aceKeyScale.trim() ? { keyscale: snapshot.aceKeyScale.trim() } : {}), ...(snapshot.aceTimeSignature.trim() ? { timesignature: snapshot.aceTimeSignature.trim() } : {}), ...(snapshot.aceSteps !== '' ? { steps: snapshot.aceSteps } : {}), ...(snapshot.aceGuidance !== '' ? { guidance_scale: snapshot.aceGuidance } : {}), ...(snapshot.aceLmTemperature !== '' ? { lm_temperature: snapshot.aceLmTemperature } : {}), ...(snapshot.aceLmCfg !== '' ? { lm_cfg_scale: snapshot.aceLmCfg } : {}), ...(snapshot.aceLmTopK !== '' ? { lm_top_k: snapshot.aceLmTopK } : {}), ...(snapshot.aceLmTopP !== '' ? { lm_top_p: snapshot.aceLmTopP } : {}), ...(snapshot.aceLmRepetitionPenalty !== '' ? { lm_repetition_penalty: snapshot.aceLmRepetitionPenalty } : {}) }
    }
    return { caption: snapshot.caption, lyrics: snapshot.lyrics, duration: normalizeDuration(snapshot.duration), seed: snapshot.seed, instrumental: snapshot.instrumental, type: 'full' }
  }
  const submitDomainRun = async (preview = false) => {
    if (!backendConnected) { showToast('Connect to the backend before rendering.', 'error'); return }
    if (!selectedEngineId || !selectedTaskId) { showToast('Choose an engine task before rendering.', 'error'); return }
    if (preview && selectedTaskId.startsWith('ace-step-1.5') && !selectedTaskId.endsWith('.text2music')) { showToast('Preview is available for ACE text-to-music only; choose Render full song for derived tasks.', 'error'); return }
    if (!studio.selectedProjectId) { showToast('Select a Project before creating a durable Run.', 'error'); setView('projects'); return }
    if (preview && isFlashRetake) { showToast('Preview is not available for Flash retakes; render the retake directly.', 'error'); return }
    if (isFlash && flashIssue) { showToast(flashIssue, 'error'); return }
    if (selectedTaskId.endsWith('.cover') || selectedTaskId.endsWith('.repaint')) {
      if (!aceSourceArtifactId) { showToast('Choose a source audio Take for this derived task.', 'error'); return }
      if (selectedTaskId.endsWith('.repaint') && aceRepaintEnd <= aceRepaintStart) { showToast('Repaint end must be after start.', 'error'); return }
      if (selectedTaskId.endsWith('.repaint') && !repaintRangeValid) {
        showToast(sourceDuration == null ? 'Choose a readable source audio Take before setting the repaint range.' : `Repaint range must satisfy 0 ≤ start < end ≤ ${Number(sourceDuration).toFixed(2)} seconds.`, 'error')
        return
      }
    }
    const snapshot: DomainSubmissionSnapshot = {
      projectId: studio.selectedProjectId,
      compositions: studio.compositions,
      engineId: selectedEngineId,
      taskId: selectedTaskId,
      installationId: selectedInstallation?.id ?? null,
      runtimeProfileId: selectedProfile?.id ?? null,
      requestedMemoryMode: selectedProfile?.memory_mode ?? null,
      caption: effectiveCaption,
      lyrics: effectiveLyrics,
      captionMode,
      duration,
      seed,
      instrumental,
      aceThinking,
      aceNumTakes,
      aceBpm,
      aceKeyScale,
      aceTimeSignature,
      aceSteps,
      aceGuidance,
      aceLmTemperature,
      aceLmCfg,
      aceLmTopK,
      aceLmTopP,
      aceLmRepetitionPenalty,
      aceCoverStrength,
      aceRepaintStart,
      aceRepaintEnd,
      aceSourceArtifactId,
      flash: { ...flashOptions },
      preview,
    }
    setRunLoading(true); setRunError(null)
    try {
      const baseTask = buildDomainTask(snapshot)
      const task = !preview || isFlashTask(snapshot.taskId) ? baseTask : snapshot.taskId.startsWith('ace-step-1.5') ? { ...baseTask, duration_seconds: 10 } : { ...baseTask, duration: 10, type: 'preview' }
      const composition = await ensureCompositionVersion(snapshot, task)
      const run = await api.submitRun({ project_id: snapshot.projectId, composition_version_id: composition.id, engine_id: snapshot.engineId, installation_id: snapshot.installationId, task_type: snapshot.taskId, task_id: snapshot.taskId, runtime_profile_id: snapshot.runtimeProfileId, runtime: snapshot.runtimeProfileId ? { profile_id: snapshot.runtimeProfileId, requested_memory_mode: snapshot.requestedMemoryMode } : null, task })
      if (studioRef.current.selectedProjectId === snapshot.projectId) {
        dispatchStudio({ type: 'run-updated', run })
        dispatchStudio({ type: 'run-selected', runId: run.id })
        if (studioRef.current.route === 'studio') setView('projects')
      }
      showToast(`${selectedEngine?.definition.display_name ?? snapshot.engineId} ${selectedTask?.display_name ?? snapshot.taskId} queued.`, 'info')
    } catch (error) { const message = friendlyErrorMessage(error); setRunError(message); showToast(message, 'error') } finally { setRunLoading(false) }
  }
  const selectTake = async (runId: string, take: TakeResponse, artifact?: ArtifactRecord) => {
    try {
      const selection = await api.selectTake(runId, { take_id: take.id, artifact_id: artifact?.id ?? take.artifacts[0]?.id ?? null })
      if (studioRef.current.selectedRunId === runId) {
        dispatchStudio({ type: 'selection', selection })
        dispatchStudio({ type: 'take-selected', takeId: take.id })
      }
      showToast('Take selected without changing prior runs.', 'success')
    }
    catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }
  const useFlashRetakeSource = (take: TakeResponse, artifact: ArtifactRecord) => {
    if (!isAceSourceArtifact(artifact)) return
    patchFlash({ retakeSourceArtifactId: artifact.id, keepSeconds: Math.max(1, Math.min(flashOptions.keepSeconds, Math.floor((artifact.audio?.duration ?? 2) / 2))) })
    selectEngine(FLASH_ENGINE_ID, FLASH_RETAKE_TASK_ID)
    setView('studio')
    showToast(`Flash retake form ready from Take ${take.ordinal + 1}.`, 'info')
  }
  const useFlashScore = async (artifact: ArtifactRecord) => {
    try {
      const abc = await api.getArtifactText(artifact.id)
      patchFlash({ score: abc, abc: true })
      selectEngine(FLASH_ENGINE_ID, FLASH_GENERATE_TASK_ID)
      setView('studio')
      showToast('ABC score loaded. Flash will follow it (cover); change caption/lyrics as needed.', 'info')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }
  const useSourceTake = (take: TakeResponse, artifact: ArtifactRecord, operation: 'cover' | 'repaint') => {
    if (!isAceSourceArtifact(artifact)) return
    setAceSource({ artifact, take, projectId: studio.selectedProjectId })
    if (aceSourceArtifactId !== artifact.id && artifact.audio) {
      setAceRepaintStart(0)
      setAceRepaintEnd(Math.min(5, artifact.audio.duration))
    }
    selectEngine('ace-step-1.5', `ace-step-1.5.${operation}`)
    setView('studio')
    showToast(`ACE ${operation} form ready from Take ${take.ordinal + 1}.`, 'info')
  }
  const retryMusicRun = async (source: RunResponse) => {
    if (retryingRun || !isRetryableMusicRun(source)) return
    setRetryingRun(true)
    setRunError(null)
    try {
      const run = await api.retryRun(source.id)
      if (studioRef.current.selectedRunId === source.id) {
        dispatchStudio({ type: 'run-updated', run })
        dispatchStudio({ type: 'run-selected', runId: run.id })
      }
      showToast('Render queued with the saved settings.', 'info')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
    finally { setRetryingRun(false) }
  }
  const cancelDomainRun = async (id: string) => {
    try {
      const run = await api.cancelRun(id)
      if (studioRef.current.selectedProjectId === studio.selectedProjectId) {
        dispatchStudio({ type: 'run-updated', run })
      }
      showToast(run.status === 'cancelled' ? 'Run cancelled.' : `Cancellation requested; backend state is ${run.status}.`, run.status === 'cancelled' ? 'info' : 'error')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
  }

  const saveSettings = async (event: FormEvent) => {
    event.preventDefault()
    setSettingsSaving(true)
    try {
      const requestedSettings = { ...settings, memory_mode: settingsMemoryMode }
      const next = await api.updateSettings(requestedSettings)
      setSettings({ ...next, history_retention: settings.history_retention })
      setSettingsMemoryMode(normalizeMemoryMode(next.memory_mode))
      // Do not auto-reload. A live pipeline remains untouched until the user
      // explicitly unloads and loads it with these saved future defaults.
      if (!isMemoryModeLocked(model.state)) setMemoryMode(normalizeMemoryMode(next.memory_mode))
      showToast(settingsSaveMessage(next), 'success')
    } catch (error) { showToast(friendlyErrorMessage(error), 'error') }
    finally { setSettingsSaving(false) }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true"><span /><span /><span /></div>
           <div><strong>LocalMusicStudio</strong><span>Projects · takes · local runtimes</span></div>
        </div>
        <nav className="main-nav" aria-label="Primary">
           <button className={view === 'studio' ? 'active' : ''} onClick={() => setView('studio')} type="button">Studio</button>
           <button className={view === 'edit' ? 'active' : ''} onClick={() => { setEditorHistoryId(null); setEditorArtifactId(null); setView('edit') }} type="button">Audio Edit</button>
           <button className={view === 'projects' ? 'active' : ''} onClick={() => setView('projects')} type="button">Projects <span className="nav-count">{studio.projects.length || ''}</span></button>
           <button className={(view as string) === 'lab' ? 'active' : ''} onClick={() => setView('lab' as View)} type="button">Lab</button>
           <button className={view === 'models' ? 'active' : ''} onClick={() => setView('models')} type="button">Models &amp; Runtimes</button>
          <button className={view === 'history' ? 'active' : ''} onClick={() => setView('history')} type="button">History <span className="nav-count">{history.length || ''}</span></button>
          <button className={view === 'settings' ? 'active' : ''} onClick={() => setView('settings')} type="button">Settings</button>
        </nav>
        <div className="top-status">
          <div className="status-chip">
            <StatusDot tone={connectionState === 'disconnected' ? 'bad' : system.cuda_available === false ? 'bad' : 'good'} />
            <span>{connectionState === 'disconnected' ? 'Backend unreachable' : connectionState === 'connecting' ? 'Connecting…' : system.cuda_available === false ? 'CUDA unavailable' : system.gpu_name ?? (system.cuda_available === null ? 'CUDA diagnostics deferred' : 'CUDA ready')}</span>
          </div>
          <div className={`status-chip model-chip ${model.state === 'ready' ? 'ready' : ''}`}><StatusDot tone={model.state === 'ready' ? 'good' : model.state === 'error' ? 'bad' : 'warn'} /><span>MiniMax · {connectionState === 'connected' ? prettyState(model.state) : 'Unknown'}</span></div>
        </div>
      </header>

      <main className="content">
        {connectionState === 'disconnected' ? (
          <div className="callout danger connection-banner" role="alert">
            <span className="callout-icon">×</span>
            <div>
              <strong>Backend unreachable</strong>
              <p>The local API is not responding. Start the server, then retry the connection. Retrying automatically every 5 seconds.</p>
              <button type="button" className="secondary-button" onClick={() => connect()}>Retry connection</button>
            </div>
          </div>
        ) : null}
        {view === 'studio' ? (
          <>
            <section className="hero-row">
              <div>
                <span className="eyebrow accent">CREATE / LOCAL GPU</span>
                <h1>Turn an idea into<br /><em>a finished track.</em><HelpPopover label="Studio">Shape the musical direction, write a few lines, then render with the model running on your own machine.</HelpPopover></h1>
              </div>
              <div className="hero-stats" aria-label="System status">
                <div className="mini-stat"><span className="eyebrow">GPU</span><strong>{backendConnected ? (system.gpu_name ?? 'Not detected') : 'Backend offline'}</strong><small>{!backendConnected ? 'Connect to the API first' : system.free_vram_gb != null ? `${system.free_vram_gb.toFixed(1)} GB free` : system.cuda_available === null ? 'Diagnostics deferred to worker' : system.cuda_available ? 'CUDA ready' : 'Connect a CUDA device'}</small></div>
                <div className="mini-stat"><span className="eyebrow">MODEL</span><strong>{selectedEngine?.definition.display_name ?? model.model_id.split('/').pop()}</strong><small>{selectedEngineId === minimaxId && !studio.selectedProjectId ? MEMORY_MODE_LABELS[memoryMode] : selectedProfile?.memory_mode}</small></div>
              </div>
            </section>

            {backendConnected && system.cuda_available === false ? <div className="callout warning" role="status"><span className="callout-icon">!</span><div><strong>CUDA is not available</strong><p>MiniMax Music 3 official inference currently requires CUDA. Generation is disabled until a compatible GPU is detected.</p></div></div> : null}
            <StructuredErrorCallout title="Model error" error={modelLoadError ?? (model.state === 'error' ? model.error : null)} />
            {runError ? <StructuredErrorCallout title="Run unavailable" error={runError} /> : null}
            {model.state === 'downloading' ? (
              <div className="callout warning" role="status">
                <span className="callout-icon">!</span>
                <div>
                  <strong>Downloading model</strong>
                  <p>{downloadStatus?.message ?? model.message ?? 'Fetching MiniMax Music 3 components from Hugging Face.'}</p>
                  {downloadStatus?.destination || downloadStatus?.cache_path || model.model_path || model.hf_cache_path ? (
                    <p className="muted">Destination: {downloadStatus?.destination ?? model.model_path ?? 'Hub cache'} · Cache: {downloadStatus?.cache_path ?? downloadStatus?.hf_cache_path ?? model.hf_cache_path ?? 'default'}</p>
                  ) : null}
                </div>
              </div>
             ) : null}

             <section className="panel studio-context-panel" aria-label="Project and engine context">
               <div className="context-row context-row-heading"><span className="section-kicker">CONTEXT</span><HelpPopover label="Project and engine context"><p>Select a project to persist Composition Versions and Runs.</p><p>Engine discovery scopes tasks and runtime identity.</p>{selectedEngineId === 'yue2' ? <p>YuE2の作業はこのStudio内で自動保存されます。参照・メロディー・生成条件は下の作曲パネルで確認できます。</p> : null}</HelpPopover></div>
               <div className="context-row">
                 <div className="context-field"><label htmlFor="studio-project">Project</label><select id="studio-project" value={studio.selectedProjectId ?? ''} onChange={(event) => { const id = event.target.value || null; dispatchStudio({ type: 'project-selected', projectId: id, noProject: !id }); if (id) setView('projects') }}><option value="">No project · compatibility render</option>{studio.projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></div>
                 <div className="context-field"><label htmlFor="studio-engine">Engine</label><select id="studio-engine" value={selectedEngineId} onChange={(event) => {
                   const id = event.target.value
                   const scope = id === 'yue2' ? JSON.stringify([id, studio.selectedProjectId]) : id
                   setInputs(previous => previous[scope] ? previous : { ...previous, [scope]: { ...input, captionUndo: null, duration: id === 'minimax-music3' ? normalizeDuration(input.duration) : input.duration } })
                   selectEngine(id)
                 }}>
                   {engineDiscovery.engines.length === 0 && <option value="minimax-music3">MiniMax Music 3</option>}
                   {engineDiscovery.engines.filter(item => !['auk', 'audio-tools', 'sheetsage2'].includes(item.definition.id)).map(item => <option key={item.definition.id} value={item.definition.id}>{item.definition.display_name}</option>)}
                 </select></div>
                 <div className="context-field"><label htmlFor="studio-task">Task</label><select id="studio-task" value={selectedTaskId} onChange={(event) => setEngineTasks(current => ({ ...current, [selectedEngineId]: event.target.value }))}>{availableTasks.map((task) => <option key={task.id} value={task.id}>{task.display_name}</option>)}</select>{selectedTask?.limits?.min_duration_seconds != null ? <span className="field-hint">{selectedTask.limits.min_duration_seconds}–{selectedTask.limits.max_duration_seconds ?? '∞'} sec</span> : null}</div>
                 <div className="context-summary"><span className="eyebrow">Persisted context</span><strong>{selectedProject?.name ?? 'Compatibility mode'}</strong><span className="muted">{selectedProfile?.execution_mode ?? 'in_process'} · {selectedProfile?.dtype ?? settings.dtype}</span></div>
               </div>
               {selectedTaskId.startsWith('ace-step-1.5') ? <div className="task-options" aria-label="ACE-Step task options">
                 {selectedTaskId.endsWith('.text2music') ? <><label className="inline-toggle"><input type="checkbox" checked={aceThinking} onChange={(event) => setAceThinking(event.target.checked)} /><span>Use ACE chain-of-thought planning</span></label><label>Number of Takes<input type="number" min="1" max="8" value={aceNumTakes} onChange={(event) => setAceNumTakes(Math.max(1, Math.min(8, Number(event.target.value) || 1)))} /></label><label>BPM<input type="number" min="1" max="300" value={aceBpm} onChange={(event) => setAceBpm(event.target.value === '' ? '' : Number(event.target.value))} placeholder="auto" /></label><label>Key / scale<input value={aceKeyScale} onChange={(event) => setAceKeyScale(event.target.value)} placeholder="D major" /></label><label>Time signature<input value={aceTimeSignature} onChange={(event) => setAceTimeSignature(event.target.value)} placeholder="4/4" /></label><label>Steps<input type="number" min="1" max="100" value={aceSteps} onChange={(event) => setAceSteps(event.target.value === '' ? '' : Number(event.target.value))} placeholder="8" /></label><label>Guidance scale<input type="number" min="0" max="20" step="0.1" value={aceGuidance} onChange={(event) => setAceGuidance(event.target.value === '' ? '' : Number(event.target.value))} placeholder="7" /></label><label>LM temperature<input type="number" min="0" max="2" step="0.05" value={aceLmTemperature} onChange={(event) => setAceLmTemperature(event.target.value === '' ? '' : Number(event.target.value))} placeholder="0.85" /></label><label>LM CFG<input type="number" min="0" max="10" step="0.1" value={aceLmCfg} onChange={(event) => setAceLmCfg(event.target.value === '' ? '' : Number(event.target.value))} placeholder="2" /></label><label>LM top-k<input type="number" min="0" max="1000" value={aceLmTopK} onChange={(event) => setAceLmTopK(event.target.value === '' ? '' : Number(event.target.value))} placeholder="50" /></label><label>LM top-p<input type="number" min="0" max="1" step="0.05" value={aceLmTopP} onChange={(event) => setAceLmTopP(event.target.value === '' ? '' : Number(event.target.value))} placeholder="0.95" /></label><label>Repetition penalty<input type="number" min="0.5" max="2" step="0.05" value={aceLmRepetitionPenalty} onChange={(event) => setAceLmRepetitionPenalty(event.target.value === '' ? '' : Number(event.target.value))} placeholder="1" /></label></> : null}
                 {selectedTaskId.endsWith('.cover') ? <label>Cover strength<input aria-label="Cover strength" type="number" min="0" max="1" step="0.05" value={aceCoverStrength} onChange={(event) => setAceCoverStrength(Number(event.target.value))} /></label> : null}
                 {selectedTaskId.endsWith('.repaint') ? <><label>Repaint start (sec)<input type="number" min="0" step="0.1" value={aceRepaintStart} onChange={(event) => setAceRepaintStart(Number(event.target.value))} /></label><label>Repaint end (sec)<input type="number" min="0.1" step="0.1" value={aceRepaintEnd} onChange={(event) => setAceRepaintEnd(Number(event.target.value))} /></label></> : null}
                 {isAceDerived ? <div className="context-field ace-source-field">
                   <div className="field-label-row"><label htmlFor="ace-source-take">Source Take</label><HelpPopover label="Source Take">Choose a managed WAV Take.</HelpPopover></div>
                   <select id="ace-source-take" value={aceSourceArtifactId ?? ''} onChange={(event) => {
                     const option = sourceOptions.find(item => item.artifact.id === event.target.value)
                     if (option) useSourceTake(option.take, option.artifact, selectedTaskId.endsWith('.cover') ? 'cover' : 'repaint')
                     else setAceSource(null)
                   }}>
                     <option value="">Choose source audio…</option>
                     {sourceOptions.map(({ artifact, take }) => <option key={artifact.id} value={artifact.id}>
                       Take {take.ordinal + 1} · {artifact.key ?? artifact.id.slice(0, 8)} · Run {take.run_id.slice(0, 8)}
                     </option>)}
                   </select>
                   {sourceDuration != null ? <span className="field-hint">Source duration {Number(sourceDuration).toFixed(2)}s · managed artifact only</span> : null}
                 </div> : null}
                 {selectedTaskId.endsWith('.repaint') && !repaintRangeValid ? <div className="validation-box" role="alert">Repaint range must satisfy 0 ≤ start &lt; end ≤ {sourceDuration == null ? 'source duration' : `${Number(sourceDuration).toFixed(2)}s`}.</div> : null}
               </div> : null}
               {isFlash ? <div className="task-options flash-options" aria-label="ACE Music v1 Flash options">
                 {!isFlashRetake ? <>
                   <label className="inline-toggle"><input type="checkbox" checked={flashOptions.abc || Boolean(flashOptions.score.trim())} disabled={Boolean(flashOptions.score.trim())} onChange={(event) => patchFlash({ abc: event.target.checked })} /><span>Write an ABC score first</span></label>
                   <label className="inline-toggle"><input type="checkbox" checked={flashOptions.autoDuration} onChange={(event) => patchFlash({ autoDuration: event.target.checked })} /><span>Let the model choose the length</span></label>
                   <label>BPM<input type="number" min="30" max="300" value={flashOptions.bpm} onChange={(event) => patchFlash({ bpm: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="auto" /></label>
                   <label>Key / scale<input value={flashOptions.keyscale} onChange={(event) => patchFlash({ keyscale: event.target.value })} placeholder="auto (e.g. B♭ major)" /></label>
                   <label>Time signature<select value={flashOptions.timesignature} onChange={(event) => patchFlash({ timesignature: event.target.value })}><option value="">auto</option>{FLASH_TIME_SIGNATURES.map((value) => <option key={value} value={value}>{value} beats / bar</option>)}</select></label>
                   <div className="context-field flash-score-field">
                     <div className="field-label-row"><label htmlFor="flash-score">Follow an ABC score (cover)</label><HelpPopover label="Follow an ABC score"><p>ABC記譜（K: ヘッダーと1小節以上）を貼ると、Flashは楽譜を書かずにそのメロディー・和音に沿って歌います。テンポ・調・拍子は楽譜から計画に入ります。</p><p>Flashで生成したTakeの score.abc は Projects の「Use score for Flash cover」で読み込めます。声質や音色のコピーではありません。</p></HelpPopover></div>
                     <textarea id="flash-score" rows={3} value={flashOptions.score} onChange={(event) => patchFlash({ score: event.target.value })} placeholder="X:1&#10;M:4/4&#10;K:C&#10;CDEF GABc|" spellCheck="false" />
                   </div>
                   <details className="flash-advanced"><summary>Advanced (official defaults when empty)</summary>
                     <label>DiT steps<input type="number" min="1" max="100" value={flashOptions.steps} onChange={(event) => patchFlash({ steps: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="15" /></label>
                     <label>DiT guidance<input type="number" min="1" max="20" step="0.1" value={flashOptions.cfgScale} onChange={(event) => patchFlash({ cfgScale: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="1" /></label>
                     <label>Music temperature<input type="number" min="0.05" max="2" step="0.05" value={flashOptions.temperature} onChange={(event) => patchFlash({ temperature: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="1.0" /></label>
                     <label>Music top-k<input type="number" min="1" max="1000" value={flashOptions.topK} onChange={(event) => patchFlash({ topK: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="100" /></label>
                     <label>Music top-p<input type="number" min="0.01" max="1" step="0.01" value={flashOptions.topP} onChange={(event) => patchFlash({ topP: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="0.95" /></label>
                     <label>Repetition penalty<input type="number" min="1" max="2" step="0.01" value={flashOptions.penalty} onChange={(event) => patchFlash({ penalty: event.target.value === '' ? '' : Number(event.target.value) })} placeholder="1.2" /></label>
                     <label className="inline-toggle"><input type="checkbox" checked={flashOptions.streaming} onChange={(event) => patchFlash({ streaming: event.target.checked })} /><span>Stream audio while writing</span></label>
                   </details>
                 </> : <>
                   <div className="context-field ace-source-field">
                     <div className="field-label-row"><label htmlFor="flash-retake-source">Source Flash Take</label><HelpPopover label="Flash retake"><p>選んだFlashのTakeの冒頭を指定秒数だけそのまま残し、以降を新しいseedで書き直します（公式 retake API）。切れ目は80 msの音楽トークン単位に切り下げられます。</p><p>元のTakeは変更されません。元の曲が公式サービスのライブラリに残っている必要があります。</p></HelpPopover></div>
                     <select id="flash-retake-source" value={flashOptions.retakeSourceArtifactId ?? ''} onChange={(event) => patchFlash({ retakeSourceArtifactId: event.target.value || null })}>
                       <option value="">Choose a Flash take…</option>
                       {flashSourceOptions.map(({ artifact, take }) => <option key={artifact.id} value={artifact.id}>Take {take.ordinal + 1} · {artifact.audio?.duration.toFixed(1)}s · Run {take.run_id.slice(0, 8)}</option>)}
                     </select>
                   </div>
                   <label>Seconds to keep<input type="number" min="1" step="0.5" value={flashOptions.keepSeconds} onChange={(event) => patchFlash({ keepSeconds: Number(event.target.value) })} /></label>
                 </>}
                 {flashIssue ? <div className="validation-box" role="alert">{flashIssue}</div> : null}
               </div> : null}
               {selectedEngineId !== 'yue2' ? (studio.selectedProjectId ? <div className="context-actions"><button type="button" className="secondary-button" onClick={saveCompositionVersion} disabled={compositionSaving}>{compositionSaving ? 'Saving version…' : studio.compositions.length ? 'Save new composition version' : 'Save composition version'}</button><button type="button" className="text-button" onClick={() => setView('projects')}>Open project workspace ↗</button></div> : <div className="context-actions"><button type="button" className="text-button" onClick={() => setView('projects')}>Create a project for durable Runs ↗</button></div>) : null}
             </section>

             <div className={`studio-grid ${selectedEngineId === 'yue2' ? 'yue-grid' : ''}`}>
              <div className="editor-column">
                <fieldset className="studio-text-editor" disabled={selectedEngineId === 'yue2' && yueReadyScope !== inputScope}>
                <section className="panel caption-panel">
                  <div className="panel-heading"><div><span className="section-kicker">01 / DIRECTION</span><h2>Caption<HelpPopover label="Caption">Start with a sketch using the preset pills below.</HelpPopover></h2></div><div className="mode-tabs" role="tablist" aria-label="Caption mode"><button type="button" className={captionMode === 'simple' ? 'active' : ''} onClick={() => setCaptionMode('simple')}>Simple</button><button type="button" className={captionMode === 'structured' ? 'active' : ''} onClick={() => setCaptionMode('structured')}>Structured</button></div></div>
                  {captionMode === 'simple' ? <>
                    <label className="sr-only" htmlFor="simple-caption">Caption prompt</label>
                    <textarea id="simple-caption" className="caption-input" value={caption} onChange={(event) => setCaption(event.target.value)} placeholder="Describe genre, energy, instruments, vocal character, and arc…" rows={6} />
                    <div className="preset-row">{CAPTION_PRESETS.map((preset) => <button type="button" key={preset.label} className="pill-button" onClick={() => setPreset(preset.value)}>{preset.label}</button>)}{captionUndo != null ? <button type="button" className="pill-button undo-button" onClick={undoPreset}>Undo preset</button> : null}</div>
                  </> : <div className="structured-fields">
                    {([['globalMetadata', 'Global Metadata', 'Genre, BPM, key, mood, listening scenario…'], ['vocalDetails', 'Vocal Details', 'Timbre, delivery, harmony, effects…'], ['arrangement', 'Arrangement', 'Sections, instruments, dynamics, transitions…']] as const).map(([key, label, placeholder]) => <label key={key}><span>{label}</span><textarea value={structured[key]} onChange={(event) => patchInput({ structured: { ...structured, [key]: event.target.value } })} placeholder={placeholder} rows={3} /></label>)}
                  </div>}
                  <div className="payload-preview"><div className="payload-heading"><span>Final caption payload</span><span className="payload-badge">sent to model</span></div><pre>{effectiveCaption}</pre></div>
                </section>

                <section className="panel lyrics-panel">
                  <div className="panel-heading"><div><span className="section-kicker">02 / WORDS</span><h2>Lyrics<HelpPopover label="Lyrics">Tags are structural — keep each one on its own line.</HelpPopover></h2></div><label className="toggle"><input type="checkbox" checked={instrumental} onChange={(event) => setInstrumental(event.target.checked)} /><span className="toggle-track" /><span>Instrumental</span></label></div>
                  <div className="tag-toolbar" aria-label="Insert section tag">{SECTION_TAGS.map((tag) => <button type="button" key={tag} onClick={() => insertTag(tag)}>{tag}</button>)}</div>
                  <label className="sr-only" htmlFor="lyrics-editor">Lyrics editor</label>
                  <textarea ref={lyricsRef} id="lyrics-editor" className={`lyrics-input ${inlineIssues.length ? 'has-issues' : ''}`} value={lyrics} onChange={(event) => setLyrics(event.target.value)} placeholder="Put each section tag on its own line, then add lyrics below." rows={12} spellCheck="false" />
                  <div className="editor-footer"><span className="char-count">{lyrics.length.toLocaleString()} chars</span></div>
                  {inlineIssues.length > 0 ? <div className="validation-box" role="alert"><div className="validation-title"><span className="warning-icon">!</span><strong>{inlineIssues.length} inline tag {inlineIssues.length === 1 ? 'needs' : 'need'} attention</strong></div>{inlineIssues.map((issue) => <div className="issue-row" key={issue.line}><code>Line {issue.line}</code><span>{issue.message}</span><button type="button" className="text-button" onClick={() => fixIssue(issue.line)}>Fix line</button></div>)}</div> : null}
                  <div className="effective-preview"><div><span className="eyebrow">Effective lyrics</span><span className="muted">This exact text will be sent to the model</span></div><pre>{effectiveLyrics}</pre></div>
                </section>
                </fieldset>
                {selectedEngineId === 'yue2' ? <YueComposer key={inputScope} projectId={studio.selectedProjectId}
                  caption={effectiveCaption} lyrics={effectiveLyrics} seed={seed}
                  editor={{ caption, lyrics, caption_mode: captionMode, structured, instrumental }}
                  reused={yueReuse} onReuseHandled={() => setYueReuse(null)}
                  onReady={ready => setYueReadyScope(ready ? inputScope : null)}
                  onSeedChange={setSeed}
                  onRestore={(value: Draft) => patchInput({
                    ...(value.editor ?? { caption_mode: 'simple', caption: value.caption, lyrics: value.lyrics, instrumental: false }),
                    seed: value.seed, captionUndo: null,
                  })} /> : null}
              </div>

              {selectedEngineId !== 'yue2' ? <aside className="controls-column">
                <section className="panel render-panel">
                  <div className="panel-heading"><div><span className="section-kicker">03 / RENDER</span><h2>Generation<HelpPopover label="Generation">Model source: {modelSource === 'hub' ? 'Hugging Face Hub loads from cache without a Windows default path.' : 'Local snapshot requires a complete local snapshot directory.'}</HelpPopover></h2></div><span className={`ready-label ${canSubmitCurrent ? 'is-ready' : ''}`}><StatusDot tone={canSubmitCurrent ? 'good' : 'warn'} />{canSubmitCurrent ? 'Ready' : (isAceTask || isFlash) && !studio.selectedProjectId ? 'Select a project' : studio.selectedProjectId ? (runLoading ? 'Submitting…' : 'Select a usable runtime') : model.state === 'ready' ? 'Waiting for CUDA' : 'Load model'}</span></div>
                  {!isAceDerived && !isFlashRetake && !(isFlash && flashOptions.autoDuration) && <div className="field-group"><label htmlFor="duration">Duration<HelpPopover label="Duration">Requested max duration · 10–{durationMax} sec</HelpPopover></label><div className="duration-control"><select id="duration" value={duration} onChange={(event) => setDuration(normalizeDuration(event.target.value, durationMax))}>{durationPresetsForTask.map((value) => <option key={value} value={value}>{value} seconds</option>)}</select><input aria-label="Custom duration in seconds" type="number" min="10" max={durationMax} value={duration} onChange={(event) => setDuration(Number(event.target.value))} /></div></div>}
                  <div className="field-group"><label htmlFor="seed">Seed<HelpPopover label="Seed">Keep the seed to reproduce a render.</HelpPopover></label><div className="seed-control"><input id="seed" type="number" min="0" max={Number.MAX_SAFE_INTEGER} value={seed} onChange={(event) => setSeed(Number(event.target.value))} /><button type="button" className="secondary-button" onClick={() => setSeed(isFlash ? randomFlashSeed() : randomSeed())}>Randomize</button></div></div>
                  {studio.selectedProjectId ? (
                    <div className="field-group"><span>Runtime memory mode</span><strong>{selectedProfile?.memory_mode ?? 'Unavailable'}</strong></div>
                  ) : selectedEngineId === minimaxId ? (
                    <div className="field-group"><label htmlFor="memory-mode">Memory mode<HelpPopover label="Memory mode">{isMemoryModeLocked(model.state) ? memoryModeHint(true) : memoryModeHint(false)}</HelpPopover></label><select id="memory-mode" aria-label="Memory mode" value={memoryMode} disabled={isMemoryModeLocked(model.state)} onChange={(event) => { const value = event.target.value as MemoryMode; setMemoryMode(value); setSettingsMemoryMode(value); setSettings((current) => ({ ...current, memory_mode: value })) }}>{Object.entries(MEMORY_MODE_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select>{isMemoryModeLocked(model.state) ? <div className="field-hint" role="status">Loaded effective mode: {model.memory_mode ? MEMORY_MODE_LABELS[model.memory_mode as MemoryMode] ?? model.memory_mode : 'Auto selects from available VRAM'}</div> : null}</div>
                  ) : null}
                  <div className="render-actions"><button type="button" className="primary-button" onClick={() => startJob(false)} disabled={!canRenderCurrent}>Render full song <span>↗</span></button><button type="button" className="preview-button" onClick={() => startJob(true)} disabled={!canRenderCurrent || isAceDerived || isFlashRetake}><span className="preview-icon">◒</span><span><strong>10 sec Preview</strong><small>{isAceTask && !isAceTextTask ? 'Use the full derived task' : 'Quickly audition this idea'}</small></span></button></div>
                  {selectedEngineId !== 'minimax-music3' ? null : needsDownload ? (
                    <button type="button" className="secondary-button full-width" disabled={downloadingModel || !backendConnected || model.state === 'downloading'} onClick={downloadModel}>
                      {downloadingModel || model.state === 'downloading' ? 'Downloading model…' : 'Download model'}
                    </button>
                  ) : model.state !== 'ready' ? (
                    <button type="button" className="secondary-button full-width" disabled={loadingModel || !canLoadModel} onClick={loadModel}>{loadingModel ? 'Loading model…' : 'Load model'}</button>
                  ) : (
                    <button type="button" className="quiet-button full-width" disabled={loadingModel || ['queued', 'loading', 'generating', 'decoding', 'saving'].includes(currentJob?.state ?? '')} onClick={unloadModel}>Unload model</button>
                  )}
                </section>

                {selectedEngineId === FLASH_ENGINE_ID ? <FlashRuntimeCard backendConnected={backendConnected} /> : null}
                {selectedEngineId === minimaxId && <section className="panel job-panel"><div className="panel-heading compact-heading"><div><span className="section-kicker">ACTIVITY</span><h2>Render status<HelpPopover label="Render status">Your render phases will appear here. No synthetic progress or ETA is shown.</HelpPopover></h2></div>{currentJob ? <span className={`state-badge ${currentJob.state}`}>{prettyState(currentJob.state)}</span> : null}</div>{currentJob ? <><div className="job-phase"><span className="phase-pulse" /><strong>{prettyState(jobEvent?.phase ?? currentJob.phase ?? currentJob.state)}</strong><span className="elapsed">{jobEvent?.message ?? 'Elapsed'} · {elapsed.toFixed(1)}s</span></div>{currentJob.state === 'queued' ? <button type="button" className="text-button cancel-button" onClick={cancelQueued}>Cancel queued job</button> : null}</> : null}</section>}
              </aside> : null}
            </div>

            {selectedEngineId === minimaxId ? <AudioPlayer src={latestAudio.url} metadata={latestAudio.metadata} title={latestAudio.title} /> : null}
          </>
        ) : null}

        {view === 'projects' ? <ProjectsView projects={studio.projects} selectedProjectId={studio.selectedProjectId} compositions={studio.compositions} selectedCompositionId={studio.selectedCompositionId} runs={studio.runs} selectedRunId={studio.selectedRunId} events={studio.events} takes={studio.takes} selectedTakeId={studio.selectedTakeId} selection={studio.selection} lineage={studio.lineage} projectNameDraft={projectNameDraft} projectDescriptionDraft={projectDescriptionDraft} projectSaving={projectSaving} runError={runError} onProjectNameChange={setProjectNameDraft} onProjectDescriptionChange={setProjectDescriptionDraft} onCreateProject={createProject} onUpdateProject={updateProject} onDeleteProject={deleteProject} onSelectProject={(id) => dispatchStudio({ type: 'project-selected', projectId: id })} onSelectComposition={(id) => dispatchStudio({ type: 'composition-selected', compositionId: id })} onRestoreComposition={restoreComposition} onSelectRun={(id) => dispatchStudio({ type: 'run-selected', runId: id })} onSelectTake={selectTake} onUseSourceTake={(take, artifact, operation) => operation === 'flash-retake' ? useFlashRetakeSource(take, artifact) : operation === 'flash-score' ? void useFlashScore(artifact) : useSourceTake(take, artifact, operation)} onEditArtifact={(id) => { setEditorHistoryId(null); setEditorArtifactId(id); setView('edit') }} onCancelRun={cancelDomainRun} onRetryRun={retryMusicRun} retryingRun={retryingRun} onNewComposition={() => { setView('studio'); dispatchStudio({ type: 'composition-selected', compositionId: null }) }} onNewRun={() => setView('studio')} /> : null}
        {(view as string) === 'lab' ? <LabView projects={studio.projects} selectedProjectId={studio.selectedProjectId} compositions={studio.compositions} selectedCompositionId={studio.selectedCompositionId} selectedComparisonId={studio.selectedComparisonId} onProjectChange={(id) => dispatchStudio({ type: 'project-selected', projectId: id || null })} onCompositionChange={(id) => dispatchStudio({ type: 'composition-selected', compositionId: id || null })} onComparisonChange={(id) => dispatchStudio({ type: 'comparison-selected', comparisonId: id })} /> : null}
        {view === 'edit' ? <AudioEditor projectId={studio.selectedProjectId} historyId={editorHistoryId} artifactId={editorArtifactId} onModels={() => setView('models')} /> : null}
        {view === 'models' ? <ModelsRuntimesView discovery={engineDiscovery} system={system} model={model} backendConnected={backendConnected} onLoadModel={loadModel} onUnloadModel={unloadModel} onDownloadModel={downloadModel} loadingModel={loadingModel} downloadingModel={downloadingModel} /> : null}
        {view === 'history' ? <HistoryView history={history} onOpenRun={openHistoryRun} onEdit={(id) => { setEditorArtifactId(null); setEditorHistoryId(id); setView('edit') }} onReuse={reuseHistory} onRegenerate={regenerateHistory} onDelete={async (id) => { try { await api.deleteHistory(id); setHistory((items) => items.filter((item) => item.id !== id)); showToast('History item deleted.', 'info') } catch (error) { showToast(friendlyErrorMessage(error), 'error') } }} /> : null}
        {view === 'settings' ? <SettingsView settings={settings} setSettings={setSettings} settingsMemoryMode={settingsMemoryMode} setSettingsMemoryMode={(value) => { setSettingsMemoryMode(value); if (!isMemoryModeLocked(model.state)) setMemoryMode(value) }} system={system} model={model} saving={settingsSaving} backendConnected={backendConnected} downloadStatus={downloadStatus} needsDownload={needsDownload} downloadingModel={downloadingModel} onDownload={downloadModel} onSave={saveSettings} /> : null}
      </main>
      {toast ? <div className={`toast ${toast.tone}`} role={toast.tone === 'error' ? 'alert' : 'status'}><span key={toast.sequence} className="toast-feedback"><span aria-hidden="true" className="toast-icon">{toast.tone === 'success' ? '✓' : toast.tone === 'error' ? '!' : '·'}</span>{toast.message}</span></div> : null}
    </div>
  )
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '—'
  return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function runStatusTone(status: string): 'good' | 'warn' | 'bad' | 'neutral' {
  if (status === 'completed') return 'good'
  if (status === 'failed') return 'bad'
  if (['queued', 'loading', 'generating', 'decoding', 'saving'].includes(status)) return 'warn'
  return 'neutral'
}

function runtimeInstanceTone(state?: string): 'good' | 'warn' | 'bad' | 'neutral' {
  const normalized = String(state ?? '').toLowerCase()
  if (['crashed', 'failed', 'error'].includes(normalized)) return 'bad'
  if (['starting', 'loading', 'unloading', 'executing', 'cancelling'].includes(normalized)) return 'warn'
  if (['ready', 'ready_loaded', 'ready_unloaded'].includes(normalized)) return 'good'
  return 'neutral'
}

const ACTIVE_RUN_STATUSES = ['queued', 'loading', 'generating', 'decoding', 'saving']

function flashSessionId(events: RunEventResponse[]): string | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    // Worker PROGRESS payloads are stored whole: { message, fraction, data: {...} }.
    const data = events[index].data as Record<string, unknown> | undefined
    const nested = data?.data && typeof data.data === 'object' ? data.data as Record<string, unknown> : undefined
    const value = nested?.session_id ?? data?.session_id
    if (typeof value === 'string' && /^[0-9a-f]{32}$/.test(value)) return value
  }
  return null
}

function RunProgressPanel({ events, run }: { events: RunEventResponse[]; run?: RunResponse }) {
  const liveSession = run?.engine_id === FLASH_ENGINE_ID ? flashSessionId(events) : null
  const liveActive = Boolean(run && ACTIVE_RUN_STATUSES.includes(run.status))
  // Keep the live player mounted after completion if it was shown while the
  // song was being written, so an ongoing playback is not cut off.
  const [liveShown, setLiveShown] = useState<string | null>(null)
  useEffect(() => { if (liveSession && liveActive) setLiveShown(liveSession) }, [liveSession, liveActive])
  const latest = events[events.length - 1]
  if (!latest) return null
  const fraction = typeof latest.data?.fraction === 'number' && Number.isFinite(latest.data.fraction) && latest.data.fraction >= 0 && latest.data.fraction <= 1
    ? latest.data.fraction
    : null
  const showLive = liveSession && (liveActive || liveShown === liveSession)
  return <div className="run-progress" aria-live="polite"><span className="eyebrow">LATEST PHASE</span><strong>{latest.phase}</strong><span>{latest.message ?? 'Backend event recorded'}</span>{fraction != null ? <progress value={fraction} max={1} aria-label="Real backend progress" /> : null}{showLive ? <FlashLivePreview sessionId={liveSession} active={liveActive} /> : null}</div>
}

function resolvedSeedForTake(run: RunResponse, take: TakeResponse): number | string | null {
  const fromTake = take.metadata?.resolved_seed
  if (typeof fromTake === 'number' || typeof fromTake === 'string') return fromTake
  const resolvedSeeds = run.effective_compute?.resolved_seeds
  if (Array.isArray(resolvedSeeds) && Number.isSafeInteger(resolvedSeeds[take.ordinal])) return Number(resolvedSeeds[take.ordinal])
  return take.ordinal === 0 ? run.resolved_seed ?? null : null
}

function evidenceValue(value: unknown): string {
  if (value == null || value === '') return '—'
  if (typeof value === 'object') return 'See details'
  return String(value)
}

function RunEvidenceSummary({ run }: { run: RunResponse }) {
  const requested = run.requested_payload ?? {}
  const effective = run.effective_payload ?? {}
  const keys = Array.from(new Set([...Object.keys(requested), ...Object.keys(effective)])).filter((key) => {
    const value = effective[key] ?? requested[key]
    return value == null || ['string', 'number', 'boolean'].includes(typeof value)
  }).slice(0, 10)
  const provenance = run.provenance && typeof run.provenance === 'object' ? run.provenance as Record<string, unknown> : null
  const model = provenance?.model && typeof provenance.model === 'object' ? provenance.model as Record<string, unknown> : {}
  const components = provenance?.model_components && typeof provenance.model_components === 'object' ? provenance.model_components as Record<string, Record<string, unknown>> : {}
  return <div className="evidence-summary"><div className="evidence-summary-heading"><span>Parameter</span><span>Requested</span><span>Effective</span></div>{keys.map((key) => <div className="evidence-summary-row" key={key}><span>{key.replaceAll('_', ' ')}</span><span>{evidenceValue(requested[key])}</span><span className={requested[key] !== undefined && effective[key] !== undefined && requested[key] !== effective[key] ? 'value-diff' : ''}>{evidenceValue(effective[key] ?? requested[key])}</span></div>)}{provenance ? <div className="provenance-summary"><span>Engine <strong>{evidenceValue(provenance.engine_id ?? run.engine_id)}</strong></span><span>Profile <strong>{evidenceValue(provenance.runtime_profile_id ?? run.runtime_profile_id)}</strong></span><span>Adapter <strong>{evidenceValue(provenance.adapter_id ?? provenance.runtime_adapter_id)}</strong></span><span>Model <strong>{evidenceValue(model.model_id ?? provenance.model_id)}</strong></span><span>Pinned <strong>{evidenceValue(model.pinned_revision ?? provenance.model_pinned_revision)}</strong></span><span>Observed <strong>{evidenceValue(model.observed_revision ?? provenance.model_observed_revision ?? 'Not verified')}</strong></span><span>Device <strong>{evidenceValue(provenance.device)}</strong></span><span>Dtype <strong>{evidenceValue(provenance.dtype)}</strong></span>{Object.entries(components).map(([role, component]) => <span key={role}>{role} <strong>{evidenceValue(component.model_id)}</strong><small>pinned {evidenceValue(component.pinned_revision)} · observed {evidenceValue(component.observed_revision ?? 'Not verified')}</small></span>)}</div> : null}</div>
}

function ProjectsView({ projects, selectedProjectId, compositions, selectedCompositionId, runs, selectedRunId, events, takes, selectedTakeId, selection, lineage, projectNameDraft, projectDescriptionDraft, projectSaving, runError, onProjectNameChange, onProjectDescriptionChange, onCreateProject, onUpdateProject, onDeleteProject, onSelectProject, onSelectComposition, onRestoreComposition, onSelectRun, onSelectTake, onUseSourceTake, onEditArtifact, onCancelRun, onRetryRun, retryingRun, onNewComposition, onNewRun }: {
  projects: Project[]
  selectedProjectId: string | null
  compositions: CompositionVersion[]
  selectedCompositionId: string | null
  runs: RunResponse[]
  selectedRunId: string | null
  events: RunEventResponse[]
  takes: TakeResponse[]
  selectedTakeId: string | null
  selection: { take_id: string; artifact_id?: string | null } | null
  lineage: { parent_run_id?: string | null; parent_artifact_id?: string | null; derivation_kind?: string | null; derivation: Record<string, unknown>; child_run_ids: string[] } | null
  projectNameDraft: string
  projectDescriptionDraft: string
  projectSaving: boolean
  runError: string | null
  onProjectNameChange: (value: string) => void
  onProjectDescriptionChange: (value: string) => void
  onCreateProject: (event: FormEvent) => void
  onUpdateProject: (id: string, payload: { name?: string; description?: string | null }) => Promise<void>
  onDeleteProject: (id: string) => Promise<void>
  onSelectProject: (id: string) => void
  onSelectComposition: (id: string) => void
  onRestoreComposition: (composition: CompositionVersion) => void
  onSelectRun: (id: string) => void
  onSelectTake: (runId: string, take: TakeResponse, artifact?: ArtifactRecord) => void
  onEditArtifact: (id: string) => void
  onUseSourceTake: (take: TakeResponse, artifact: ArtifactRecord, operation: SourceOperation) => void
  onCancelRun: (id: string) => void
  onRetryRun: (run: RunResponse) => void
  retryingRun: boolean
  onNewComposition: () => void
  onNewRun: () => void
}) {
  const [editing, setEditing] = useState(false)
  const [editName, setEditName] = useState('')
  const [editDescription, setEditDescription] = useState('')
  const [deleteTarget, setDeleteTarget] = useState<Project | null>(null)
  const project = projects.find((item) => item.id === selectedProjectId)
  const selectedComposition = compositions.find(item => item.id === selectedCompositionId)
  const run = runs.find((item) => item.id === selectedRunId)
  const evidence = run ? <RunEvidencePanel run={run} events={events} takes={takes} selectedTakeId={selectedTakeId}
    selection={selection} lineage={lineage} onSelectTake={onSelectTake} onUseSourceTake={onUseSourceTake}
    onEditArtifact={onEditArtifact} onCancelRun={onCancelRun} onSelectRun={onSelectRun}
    onRetryRun={onRetryRun} retryingRun={retryingRun} /> : null
  return <section className="page-section projects-page">
    <div className="page-heading"><div><span className="eyebrow accent">WORKSPACE / DURABLE</span><h1>Projects &amp; Takes<HelpPopover label="Projects and Takes">Keep immutable composition versions, exact Runs, candidate Takes, and selections together. Nothing is overwritten when you iterate.</HelpPopover></h1></div><button type="button" className="primary-button" onClick={onNewRun}>New render ↗</button></div>
    <div className="projects-layout"><aside className="project-sidebar panel" aria-label="Projects"><div className="panel-heading compact-heading"><div><span className="section-kicker">PROJECTS</span><h2>{projects.length || 'No'} projects</h2></div></div><div className="project-list">{projects.map((item) => <button type="button" key={item.id} className={`project-list-item ${item.id === selectedProjectId ? 'active' : ''}`} onClick={() => onSelectProject(item.id)}><span className="project-avatar">{item.name.slice(0, 1).toUpperCase()}</span><span><strong>{item.name}</strong><small>{item.description || 'No description'}</small></span></button>)}{!projects.length ? <p className="muted project-empty">Create a project to persist your first composition.</p> : null}</div><form className="project-create" onSubmit={onCreateProject}><label htmlFor="project-name">New project name</label><input id="project-name" value={projectNameDraft} onChange={(event) => onProjectNameChange(event.target.value)} placeholder="e.g. Neon sketches" /><label htmlFor="project-description">Description <span className="muted">(optional)</span></label><textarea id="project-description" value={projectDescriptionDraft} onChange={(event) => onProjectDescriptionChange(event.target.value)} rows={2} placeholder="Direction, release, or experiment notes" /><button type="submit" className="secondary-button full-width" disabled={projectSaving}>{projectSaving ? 'Creating…' : 'Create project'}</button></form></aside>
      <div className="project-workspace">{!project ? evidence ?? <div className="empty-state"><div className="empty-disc">＋</div><h2>Select a project</h2><p>Projects give each render a durable home. Use the form to create one, then draft a Composition Version in Studio.</p></div> : <>
        <section className="panel project-header-card">{editing ? <form className="project-edit-form" onSubmit={async (event) => { event.preventDefault(); if (editName.trim()) { await onUpdateProject(project.id, { name: editName.trim(), description: editDescription.trim() || null }); setEditing(false) } }}><label>Project name<input value={editName} onChange={(event) => setEditName(event.target.value)} /></label><label>Description<textarea rows={2} value={editDescription} onChange={(event) => setEditDescription(event.target.value)} /></label><div className="context-actions"><button type="submit" className="primary-button">Save details</button><button type="button" className="quiet-button" onClick={() => setEditing(false)}>Cancel</button></div></form> : <><div><span className="eyebrow accent">PROJECT</span><h2>{project.name}</h2><p className="muted">{project.description || 'No description yet.'}</p></div><div className="project-header-actions"><button type="button" className="secondary-button" onClick={onNewComposition}>Draft composition</button><button type="button" className="quiet-button" onClick={() => { setEditName(project.name); setEditDescription(project.description ?? ''); setEditing(true) }}>Edit project</button><button type="button" className="text-button danger-text" onClick={() => setDeleteTarget(project)}>Delete project</button><span className="field-hint">Updated {new Date(project.updated_at).toLocaleString()}</span></div></>}</section>
        <div className="project-columns">
          <section className="panel composition-panel">
            <div className="panel-heading compact-heading"><div><span className="section-kicker">IMMUTABLE BRIEFS</span><h2>Composition versions</h2></div><span className="history-total">{compositions.length}</span></div>
            {compositions.length ? <div className="composition-list">
              {compositions.map(item => <button type="button" key={item.id} className={`composition-item ${item.id === selectedCompositionId ? 'active' : ''}`} aria-pressed={item.id === selectedCompositionId} onClick={() => onSelectComposition(item.id)}>
                <div><strong>v{item.version_number}</strong><span>{new Date(item.created_at).toLocaleString()}</span></div>
                <p>{item.caption.slice(0, 120) || 'Untitled brief'}</p>
                <small>{item.lyrics.length.toLocaleString()} lyric chars · SHA {item.caption_sha256.slice(0, 8) || '—'}</small>
              </button>)}
            </div> : <div className="compact-empty"><p>No composition versions yet.</p><button type="button" className="text-button" onClick={onNewComposition}>Open Studio to draft one ↗</button></div>}
            {selectedComposition && <div className="context-actions">
              <details className="metadata-details" key={selectedComposition.id}>
                <summary>View v{selectedComposition.version_number} caption and lyrics</summary>
                <h3>Caption</h3><pre>{selectedComposition.caption}</pre>
                <h3>Lyrics</h3><pre>{selectedComposition.lyrics}</pre>
              </details>
              {compositionRestoreEngine(selectedComposition) && <button type="button" className="secondary-button" onClick={() => onRestoreComposition(selectedComposition)}>Restore v{selectedComposition.version_number} to Studio</button>}
            </div>}
          </section>
          <section className="panel runs-panel"><div className="panel-heading compact-heading"><div><span className="section-kicker">EXECUTION HISTORY</span><h2>Runs</h2></div><span className="history-total">{runs.length}</span></div>{runs.length ? <div className="run-list">{runs.map((item) => <button type="button" key={item.id} className={`run-item ${item.id === selectedRunId ? 'active' : ''}`} onClick={() => onSelectRun(item.id)}><div className="run-item-top"><span className={`state-badge ${item.status}`}>{item.status}</span><span className="run-engine">{item.engine_id}</span><time>{item.created_at ? new Date(item.created_at).toLocaleString() : '—'}</time></div><strong>{item.task_type}</strong><small>Seed {item.resolved_seed ?? item.requested_seed ?? '—'} · {item.runtime_profile_id || 'profile pending'}</small></button>)}</div> : <div className="compact-empty"><p>No Runs for this project yet.</p><button type="button" className="text-button" onClick={onNewRun}>Render from Studio ↗</button></div>}</section></div>
        {runError ? <div className="callout danger" role="alert"><span className="callout-icon">×</span><div><strong>Run details unavailable</strong><p>{runError}</p></div></div> : null}
        {evidence}
      </>}</div></div>
    {deleteTarget ? <dialog className="confirm-dialog" open role="dialog" aria-modal="true" aria-labelledby="delete-project-title"><div className="panel"><h2 id="delete-project-title">Delete {deleteTarget.name}?</h2><p>This removes the Project grouping. Existing Runs and immutable Artifacts remain in durable storage and will not be deleted.</p><div className="context-actions"><button type="button" className="quiet-button" onClick={() => setDeleteTarget(null)}>Keep project</button><button type="button" className="danger-button" onClick={async () => { const id = deleteTarget.id; await onDeleteProject(id); setDeleteTarget(null) }}>Delete project</button></div></div></dialog> : null}
  </section>
}

function RunEvidencePanel({ run, events, takes, selectedTakeId, selection, lineage, onSelectTake, onUseSourceTake, onEditArtifact, onCancelRun, onSelectRun, onRetryRun, retryingRun }: { run: RunResponse; events: RunEventResponse[]; takes: TakeResponse[]; selectedTakeId: string | null; selection: { take_id: string; artifact_id?: string | null } | null; lineage: { parent_run_id?: string | null; parent_artifact_id?: string | null; derivation_kind?: string | null; derivation: Record<string, unknown>; child_run_ids: string[] } | null; onSelectTake: (runId: string, take: TakeResponse, artifact?: ArtifactRecord) => void; onEditArtifact: (id: string) => void; onUseSourceTake: (take: TakeResponse, artifact: ArtifactRecord, operation: SourceOperation) => void; onCancelRun: (id: string) => void; onSelectRun: (id: string) => void; onRetryRun: (run: RunResponse) => void; retryingRun: boolean }) {
  const active = ['queued', 'loading', 'generating', 'decoding', 'saving'].includes(run.status)
  const cancelling = events[events.length - 1]?.phase === 'cancelling'
  const canCancel = !cancelling && (run.status === 'queued' || (['ace-step-1.5', 'yue2', FLASH_ENGINE_ID].includes(run.engine_id) && ['loading', 'generating', 'decoding'].includes(run.status)))
  const minimaxActive = active && run.engine_id === 'minimax-music3' && run.status !== 'queued'
  return <section className="panel run-detail-panel" aria-label="Run details"><div className="panel-heading"><div><span className="section-kicker">RUN / {run.id.slice(0, 8)}</span><h2>{run.task_type}</h2><p className="muted">{run.engine_id} · installation {run.installation_id || '—'} · profile {run.runtime_profile_id || '—'}</p></div><div className="run-detail-actions"><span className={`state-badge ${run.status}`}><StatusDot tone={runStatusTone(run.status)} />{prettyState(run.status)}</span>{canCancel ? <button type="button" className="secondary-button" onClick={() => onCancelRun(run.id)}>{run.status === 'queued' ? 'Cancel queued Run' : 'Cancel run'}</button> : cancelling ? <span className="field-hint">Cancelling… waiting for worker cleanup</span> : minimaxActive ? <span className="field-hint">MiniMax active generation cannot be cancelled</span> : null}</div></div>{isRetryableMusicRun(run) && <button type="button" className="secondary-button" disabled={retryingRun} onClick={() => onRetryRun(run)}>
    Render again with saved settings
  </button>}<RunProgressPanel events={events} run={run} /><div className="run-facts"><span>Requested seed <strong>{run.requested_seed ?? '—'}</strong></span><span>Resolved seed <strong>{run.resolved_seed ?? '—'}</strong></span><span>Timing <strong>{String(run.timing?.duration_seconds ?? run.timing?.elapsed_seconds ?? '—')}</strong></span></div><div className="detail-grid"><div><h3>Takes</h3>{takes.length ? <div className="take-grid">{takes.map((take) => <article className={`take-card ${take.id === selectedTakeId || take.id === selection?.take_id ? 'selected' : ''}`} key={take.id}><div className="take-card-heading"><strong>Take {take.ordinal + 1}</strong><span>{take.label ?? 'candidate'}</span></div><div className="take-seed">Resolved seed: <strong>{resolvedSeedForTake(run, take) ?? 'not reported'}</strong></div>{take.artifacts.map((artifact) => <div className="artifact-row" key={artifact.id}><div className="artifact-title"><span className="artifact-kind">{artifact.kind}</span><span>{artifact.key ?? artifact.id.slice(0, 8)}</span></div><span className="artifact-meta">{artifact.audio ? `${artifact.audio.duration.toFixed(1)}s · ${artifact.audio.sample_rate / 1000}kHz` : ''} · {formatBytes(artifact.size_bytes)}</span>{artifact.media_type.startsWith('audio/') && <AudioPlayer src={artifact.audio_url ?? api.artifactDownloadUrl(artifact.id)} title={`Take ${take.ordinal + 1} audio`} metadata={artifact.audio ? { ...artifact.audio, actual_duration: artifact.audio.duration } : undefined} />}<div className="artifact-actions"><button type="button" className="secondary-button compact" onClick={() => onSelectTake(run.id, take, artifact)}>{selection?.artifact_id === artifact.id ? 'Selected' : 'Select take'}</button>{artifact.media_type.startsWith('audio/') ? <><button type="button" className="secondary-button compact" onClick={() => onEditArtifact(artifact.id)}>Audio Edit</button>{isAceSourceArtifact(artifact) && <><button type="button" className="secondary-button compact" onClick={() => onUseSourceTake(take, artifact, 'cover')}>Use for Cover</button><button type="button" className="secondary-button compact" onClick={() => onUseSourceTake(take, artifact, 'repaint')}>Use for Repaint</button></>}{run.engine_id === FLASH_ENGINE_ID && isAceSourceArtifact(artifact) && run.status === 'completed' ? <button type="button" className="secondary-button compact" onClick={() => onUseSourceTake(take, artifact, 'flash-retake')}>Flash retake from here</button> : null}</> : null}{artifact.media_type === 'text/vnd.abc' ? <button type="button" className="secondary-button compact" onClick={() => onUseSourceTake(take, artifact, 'flash-score')}>Use score for Flash cover</button> : null}<a className="secondary-button compact" href={artifact.download_url ?? api.artifactDownloadUrl(artifact.id)} download>Download</a></div>{artifact.parent_artifact_id ? <span className="field-hint">Derived from artifact {artifact.parent_artifact_id.slice(0, 8)}</span> : null}</div>)}</article>)}</div> : <p className="muted">Takes appear when the runtime finalizes this Run.</p>}</div><div className="run-evidence"><RunEvidenceSummary run={run} /><details><summary>Requested payload</summary><pre>{JSON.stringify(run.requested_payload ?? {}, null, 2)}</pre></details>{run.effective_payload ? <details><summary>Effective payload</summary><pre>{JSON.stringify(run.effective_payload, null, 2)}</pre></details> : null}{run.provenance ? <details><summary>Provenance</summary><pre>{JSON.stringify(run.provenance, null, 2)}</pre></details> : null}{run.warnings?.length ? <details open><summary>Warnings ({run.warnings.length})</summary><pre>{JSON.stringify(run.warnings, null, 2)}</pre></details> : null}{run.error ? <div className="callout danger compact-callout" role="alert"><span className="callout-icon">×</span><div><strong>Runtime error</strong><p>{String(run.error.message ?? JSON.stringify(run.error))}</p></div></div> : null}</div></div><details className="lineage-details" open><summary>Lineage</summary>{lineage ? <div className="lineage-content"><span>Parent Run: <code>{lineage.parent_run_id ?? '—'}</code></span><span>Parent Artifact: <code>{lineage.parent_artifact_id ?? '—'}</code></span><span>Derivation: <strong>{lineage.derivation_kind ?? 'root'}</strong></span><span>Child Runs: <strong>{lineage.child_run_ids.length}</strong></span>{lineage.parent_run_id ? <button type="button" className="text-button" onClick={() => onSelectRun(lineage.parent_run_id!)}>Open parent Run</button> : null}{lineage.derivation_kind === 'repaint' ? <><span>Requested range <strong>{String(lineage.derivation.repaint_start_seconds ?? '—')} – {String(lineage.derivation.repaint_end_seconds ?? '—')}s</strong></span><span>Source SHA <code>{String(lineage.derivation.source_artifact_sha256 ?? lineage.derivation.source_sha256 ?? 'not reported')}</code></span></> : null}{lineage.derivation_kind === 'cover' ? <span>Requested strength <strong>{String(lineage.derivation.audio_cover_strength ?? lineage.derivation.cover_strength ?? '—')}</strong></span> : null}{Object.keys(lineage.derivation).length ? <details><summary>Full derivation details</summary><pre>{JSON.stringify(lineage.derivation, null, 2)}</pre></details> : null}</div> : <p className="muted">No parent derivation; this is a root Run.</p>}</details></section>
}

function ModelsRuntimesView({ discovery, system, model, backendConnected, onLoadModel, onUnloadModel, onDownloadModel, loadingModel, downloadingModel }: { discovery: EngineDiscoveryResponse; system: SystemInfo; model: ModelStatus; backendConnected: boolean; onLoadModel: () => void; onUnloadModel: () => void; onDownloadModel: () => void; loadingModel: boolean; downloadingModel: boolean }) {
  const [statuses, setStatuses] = useState<Record<string, RuntimeStatus>>({})
  const [instances, setInstances] = useState<RuntimeInstance[]>([])
  const [action, setAction] = useState<RuntimeActionState>(null)
  const [runtimeError, setRuntimeError] = useState<Record<string, RuntimeActionError | null>>({})
  const [logs, setLogs] = useState<Record<string, string[]>>({})
  const refreshSequenceRef = useRef(0)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  // A refresh is deliberately a single source-of-truth read. Runtime actions
  // are long-running and must not be retried implicitly by the UI.
  const refresh = useCallback(async () => {
    if (!backendConnected) return false
    const requestSequence = ++refreshSequenceRef.current
    try {
      const status = await api.getRuntimeStatus()
      // A slower initial refresh must not overwrite the newer result from an
      // action's reconciliation refresh.
      if (!mountedRef.current || requestSequence !== refreshSequenceRef.current) return false
      setStatuses(Object.fromEntries(status.profiles.map((item) => [item.profile_id, item])))
      setInstances(status.instances)
      return true
    } catch {
      // Keep the last known status when the read itself is unavailable. An
      // action error remains visible rather than being replaced by a stale
      // optimistic state.
      return false
    }
  }, [backendConnected])

  useEffect(() => { refresh() }, [refresh])

  const runAction = async (profileId: string, kind: RuntimeAction) => {
    if (!backendConnected) return
    setAction({ profileId, kind })
    setRuntimeError((current) => ({ ...current, [profileId]: null }))
    try {
      const next = kind === 'start'
        ? await api.startRuntimeProfile(profileId)
        : kind === 'load'
          ? await api.loadRuntimeProfile(profileId)
          : kind === 'unload'
            ? await api.unloadRuntimeProfile(profileId)
            : await api.stopRuntimeProfile(profileId)
      // Show the immediate response, then reconcile with the backend's
      // authoritative aggregate status below.
      setStatuses((current) => ({ ...current, [profileId]: next }))
      setRuntimeError((current) => ({ ...current, [profileId]: null }))
    } catch (error) {
      // Never swallow lifecycle failures: retain structured code/details and
      // make the operation and HTTP status visible to the operator.
      setRuntimeError((current) => ({ ...current, [profileId]: toRuntimeActionError(error, kind) }))
    } finally {
      // A failed request can still have changed the worker (for example, a
      // timeout after process startup), so always perform one safe refresh.
      await refresh()
      if (mountedRef.current) setAction(null)
    }
  }

  const loadLogs = async (profileId: string) => {
    try {
      const result = await api.getRuntimeProfileLogs(profileId)
      setLogs((current) => ({ ...current, [profileId]: result.lines }))
    } catch {
      // Logs are best-effort and have no lifecycle side effects.
    }
  }

  return (
    <section className="page-section models-page">
      <div className="page-heading">
        <div><span className="eyebrow accent">CATALOG / OPERATIONS</span><h1>Models &amp; Runtimes</h1><p>Inspect exact installations, revisions, runtime profiles, capabilities, and process lifecycle before submitting a Run.</p></div>
        <span className={`status-badge ${backendConnected ? 'good' : 'bad'}`}><StatusDot tone={backendConnected ? 'good' : 'bad'} />{backendConnected ? 'Control plane connected' : 'Backend offline'}</span>
      </div>
      <div className="runtime-overview panel">
        <div><span className="section-kicker">HOST</span><h2>{system.gpu_name ?? 'GPU diagnostics pending'}</h2><p className="muted">{system.cuda_available ? `${system.free_vram_gb?.toFixed(1) ?? '—'} GB free · ${system.cuda_version ?? 'CUDA runtime'}` : system.cuda_available === null ? 'CUDA diagnostics deferred to worker.' : 'CUDA unavailable'}</p></div>
        <div className="runtime-overview-facts"><span>Model state <strong>{prettyState(model.state)}</strong></span><span>Device <strong>{model.device ?? system.selected_device ?? '—'}</strong></span><span>Dtype <strong>{model.dtype ?? '—'}</strong></span></div>
      </div>
      {discovery.engines.length ? (
        <>
          <div className="engine-card-grid">
            {discovery.engines.map((item) => {
              const profileId = item.runtime_profile.id
              const profileStatus = statuses[profileId]
              const pending = action?.profileId === profileId ? action.kind : null
              const statusError = toRuntimeStatusError(profileStatus?.error)
              const actionError = runtimeError[profileId]
              const visibleError = actionError ?? (statusError ? { ...statusError, operation: 'status' as const } : null)
              const disabled = !backendConnected || Boolean(pending)
              return (
                <article className="panel engine-card" key={item.definition.id}>
                  <div className="engine-card-heading">
                    <div><span className="eyebrow accent">ENGINE</span><h2>{item.definition.display_name}</h2><p className="muted"><code>{item.definition.id}</code></p></div>
                    <span className={`status-badge ${item.installation.usable === false ? 'bad' : item.installation.identity.observed_revision ? 'good' : 'warn'}`}><StatusDot tone={item.installation.usable === false ? 'bad' : item.installation.identity.observed_revision ? 'good' : 'warn'} />{item.installation.usable === false ? 'Unavailable' : item.installation.identity.observed_revision ? 'Ready' : 'Needs verification'}</span>
                  </div>
                  <div className="engine-card-grid-inner">
                    <div><h3>Tasks</h3><div className="task-chip-list">{(item.tasks?.length ? item.tasks : item.definition.tasks ?? []).map((task) => <span className="task-chip" key={task.id}>{task.display_name}</span>)}</div></div>
                    <div><h3>Installation</h3><dl className="runtime-dl"><div><dt>Model</dt><dd>{item.installation.identity.model_id}</dd></div><div><dt>Pinned</dt><dd><code>{item.installation.identity.pinned_revision ?? '—'}</code></dd></div><div><dt>Observed</dt><dd>{item.installation.identity.observed_revision != null && item.installation.identity.observed_revision === item.installation.identity.pinned_revision ? <span className="muted">same as pinned</span> : <code>{item.installation.identity.observed_revision ?? 'not observed'}</code>}</dd></div><div><dt>Location</dt><dd>{item.installation.location ?? 'Hub/cache'}</dd></div></dl>{item.components?.length ? <div className="component-list" aria-label="Engine components">{item.components.map((component) => <span key={component.role}><strong>{component.role}</strong><code>{component.installation_id}</code></span>)}</div> : null}</div>
                    <div><h3>Runtime profile<HelpPopover label="Runtime profile">In-process lifecycle uses compatibility Model controls in Studio.</HelpPopover></h3><dl className="runtime-dl"><div><dt>Adapter</dt><dd>{item.runtime_profile.adapter_id}</dd></div><div><dt>Execution</dt><dd>{item.runtime_profile.execution_mode ?? 'in_process'}</dd></div><div><dt>Environment</dt><dd>{item.runtime_profile.environment ?? 'default'}</dd></div><div><dt>Compute</dt><dd>{item.runtime_profile.device} · {item.runtime_profile.dtype} · {item.runtime_profile.memory_mode}</dd></div><div><dt>Status</dt><dd>{profileStatus?.state ?? 'not started'}</dd></div></dl></div>
                  </div>
                  <div className="capability-strip"><span>Max concurrency <strong>{item.capabilities.max_concurrency}</strong></span><span>Streaming <strong>{item.capabilities.streaming ? 'yes' : 'no'}</strong></span><span>Interruptible <strong>{item.capabilities.interruptible ? 'yes' : 'no'}</strong></span><span>Outputs <strong>{item.capabilities.output_media_types.join(', ') || '—'}</strong></span></div>
                  {visibleError ? <RuntimeErrorCallout error={visibleError} profileStatus={profileStatus} /> : null}
                  {pending ? <div className="field-hint runtime-pending" role="status" aria-live="polite">{runtimePendingMessage(item.definition.id, pending)}</div> : null}
                  <div className="engine-card-actions">
                    {item.runtime_profile.execution_mode === 'subprocess' ? (
                      <div className="runtime-actions" aria-busy={Boolean(pending)}>
                        <button type="button" className="quiet-button" disabled={disabled} onClick={() => runAction(profileId, 'start')}>{pending === 'start' ? 'Starting…' : 'Start'}</button>
                        <button type="button" className="quiet-button" disabled={disabled} onClick={() => runAction(profileId, 'load')}>{pending === 'load' ? 'Loading…' : 'Load'}</button>
                        <button type="button" className="quiet-button" disabled={disabled} onClick={() => runAction(profileId, 'unload')}>{pending === 'unload' ? 'Unloading…' : 'Unload'}</button>
                        <button type="button" className="quiet-button" disabled={disabled} onClick={() => runAction(profileId, 'stop')}>{pending === 'stop' ? 'Stopping…' : 'Stop'}</button>
                        <button type="button" className="text-button" onClick={() => loadLogs(profileId)}>Logs</button>
                      </div>
                    ) : null}
                    {logs[profileId]?.length ? <details className="runtime-log-details"><summary>Recent logs ({logs[profileId].length})</summary><pre>{logs[profileId].join('\n')}</pre></details> : null}
                    {item.definition.id === 'minimax-music3' ? <>{model.state === 'ready' ? <button type="button" className="quiet-button" disabled={loadingModel} onClick={onUnloadModel}>Unload MiniMax model</button> : model.state === 'not_downloaded' ? <button type="button" className="secondary-button" disabled={downloadingModel} onClick={onDownloadModel}>{downloadingModel ? 'Downloading…' : 'Download MiniMax model'}</button> : <button type="button" className="secondary-button" disabled={loadingModel || !backendConnected} onClick={onLoadModel}>{loadingModel ? 'Loading…' : 'Load MiniMax model'}</button>}</> : null}
                  </div>
                </article>
              )
            })}
          </div>
          <section className="panel instance-panel">
            <div className="panel-heading compact-heading"><div><span className="section-kicker">PROCESS LIFECYCLE</span><h2>Runtime instances</h2></div><span className="history-total">{instances.length}</span></div>
            {instances.length ? <div className="instance-list">{instances.map((instance) => <div className="instance-row" key={instance.instance_id}><StatusDot tone={runtimeInstanceTone(instance.state)} /><strong>{instance.instance_id.slice(0, 12)}</strong><span>{instance.engine_id ?? '—'}</span><span>{instance.profile_id ?? '—'}</span><span>{instance.state ?? '—'}</span><span>{instance.pid ? `PID ${instance.pid}` : ''}</span></div>)}</div> : <p className="muted">No managed runtime instances reported.</p>}
          </section>
        </>
      ) : <div className="empty-state"><div className="empty-disc">◎</div><h2>Engine discovery unavailable</h2><p>Connect to the local API to inspect installed engines and runtime profiles.</p></div>}
    </section>
  )
}

function HistoryView({ history, onEdit, onReuse, onRegenerate, onOpenRun, onDelete }: {
  onEdit: (id: string) => void
  history: HistoryItem[]
  onReuse: (item: HistoryItem) => void
  onOpenRun: (item: HistoryItem) => void
  onRegenerate: (item: HistoryItem, variation?: boolean) => void
  onDelete: (id: string) => void
}) {
  return <section className="page-section">
    <div className="page-heading">
      <div><span className="eyebrow accent">ARCHIVE / LOCAL</span><h1>Your history<HelpPopover label="Your history">Every render keeps the exact caption, lyrics, seed, and metadata for reproducibility.</HelpPopover></h1></div>
      <span className="history-total">{history.length} {history.length === 1 ? 'render' : 'renders'}</span>
    </div>
    {history.length === 0 ? <div className="empty-state"><div className="empty-disc">No audio</div><h2>No renders yet<HelpPopover label="No renders yet">When a preview or full song finishes, it will stay here with its source settings.</HelpPopover></h2></div> : <div className="history-list">
      {history.map((item) => <article className="history-card" key={item.id}>
        <div className="history-art" aria-hidden="true"><span>{item.type === 'preview' ? '10s' : 'WAV'}</span></div>
        <div className="history-main">
          <button type="button" className="secondary-button" onClick={() => onEdit(item.id)}>Audio Editで開く</button>
          <div className="history-meta"><span className="history-type">{historyEngine(item)} · {item.type === 'preview' ? 'Preview' : item.type === 'full' ? 'Full song' : item.run?.task_type ?? item.type}</span><time>{new Date(item.created_at).toLocaleString()}</time></div>
          <h2>{item.caption.split(/[.!?]/)[0] || 'Untitled render'}</h2>
          <p className="history-lyrics">{item.lyrics.slice(0, 180)}{item.lyrics.length > 180 ? '...' : ''}</p>
          <div className="history-facts"><span>Seed <strong>{item.seed}</strong></span>{item.requested_duration != null && item.requested_duration > 0 && historyEngine(item) !== 'yue2' && <span>Requested <strong>{item.requested_duration}s</strong></span>}{item.actual_duration != null ? <span>Actual <strong>{item.actual_duration.toFixed(1)}s</strong></span> : null}</div>
          {item.audio_url ? <audio className="history-audio" controls preload="none" src={item.audio_url} onPlay={event => pauseOtherAudio(event.currentTarget)} aria-label={`Play ${item.caption.split(/[.!?]/)[0] || 'history render'}`} /> : null}
          <div className="history-actions">
            {item.audio_url ? <a className="secondary-button" href={item.download_url ?? item.audio_url} download>Download WAV</a> : null}
            {isLegacyMiniMaxHistory(item) ? <>
              <button type="button" className="secondary-button" onClick={() => onReuse(item)}>Reuse settings</button>
              <button type="button" className="secondary-button" onClick={() => onRegenerate(item, false)}>Same seed: Regenerate</button>
              <button type="button" className="secondary-button" onClick={() => onRegenerate(item, true)}>New seed: Variation</button>
            </> : item.run?.id && <button type="button" className="secondary-button" onClick={() => onOpenRun(item)}>
              {historyEngine(item) === 'yue2' ? 'YuE2の条件を再利用' : 'Open Run'}
            </button>}
            <button type="button" className="text-button danger-text" onClick={() => onDelete(item.id)}>Delete</button>
          </div>
        </div>
        <details className="metadata-details"><summary>Metadata</summary><pre>{JSON.stringify(item.metadata ?? item, null, 2)}</pre></details>
      </article>)}
    </div>}
  </section>
}

function SettingsView({ settings, setSettings, settingsMemoryMode, setSettingsMemoryMode, system, model, saving, backendConnected, downloadStatus, needsDownload, downloadingModel, onDownload, onSave }: {
  settings: Settings
  setSettings: (value: Settings) => void
  settingsMemoryMode: MemoryMode
  setSettingsMemoryMode: (value: MemoryMode) => void
  system: SystemInfo
  model: ModelStatus
  saving: boolean
  backendConnected: boolean
  downloadStatus: ModelDownloadStatus | null
  needsDownload: boolean
  downloadingModel: boolean
  onDownload: () => void
  onSave: (event: FormEvent) => void
}) {
  const update = <K extends keyof Settings>(key: K, value: Settings[K]) => setSettings({ ...settings, [key]: value })
  const modelSource = settings.model_source ?? 'hub'
  return <section className="page-section settings-page"><div className="page-heading"><div><span className="eyebrow accent">PREFERENCES / SYSTEM</span><h1>Settings<HelpPopover label="Settings">Keep paths and compute choices explicit. Nothing here changes generation input silently.</HelpPopover></h1></div></div><form className="settings-grid" onSubmit={onSave}><div className="settings-card"><div className="card-title"><span className="section-kicker">MODEL</span><h2>Model & compute</h2></div><label>Model source<HelpPopover label="Model source">Hub mode never sends a Windows default local path to the load API.</HelpPopover><select value={modelSource} onChange={(event) => update('model_source', event.target.value as ModelSource)}><option value="hub">Hugging Face Hub</option><option value="local">Local snapshot</option></select></label><label>Model ID<input value={settings.model_id} onChange={(event) => update('model_id', event.target.value)} /></label>{modelSource === 'local' ? <label>Local model path<input value={settings.model_path} onChange={(event) => update('model_path', event.target.value)} placeholder="Directory containing modular_model_index.json" /></label> : null}<label>Hugging Face cache path<input value={settings.hf_cache_path} onChange={(event) => update('hf_cache_path', event.target.value)} placeholder="Use default cache when empty" /></label>{downloadStatus?.destination || downloadStatus?.cache_path || model.model_path || model.hf_cache_path ? <p className="field-hint">Destination: {downloadStatus?.destination ?? model.model_path ?? '—'} · Cache: {downloadStatus?.cache_path ?? downloadStatus?.hf_cache_path ?? model.hf_cache_path ?? 'default'}</p> : null}{needsDownload ? <button type="button" className="secondary-button" disabled={!backendConnected || downloadingModel || model.state === 'downloading'} onClick={onDownload}>{downloadingModel || model.state === 'downloading' ? 'Downloading model…' : 'Download model'}</button> : null}<label>CUDA device<input value={settings.device} onChange={(event) => update('device', event.target.value)} /></label><label>Memory mode<HelpPopover label="Settings memory mode">Future default; unload and load the model to apply compute changes.</HelpPopover><select value={settingsMemoryMode} onChange={(event) => { const value = event.target.value as MemoryMode; setSettingsMemoryMode(value); update('memory_mode', value) }}>{Object.entries(MEMORY_MODE_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label><label>Dtype<select value={settings.dtype} onChange={(event) => update('dtype', event.target.value)}><option value="bfloat16">bfloat16</option><option value="float16">float16</option></select></label></div><div className="settings-card"><div className="card-title"><span className="section-kicker">STORAGE / SERVER</span><h2>Paths & server</h2></div><label>Output directory<input value={settings.output_dir} onChange={(event) => update('output_dir', event.target.value)} /></label><label>History retention<select value={settings.history_retention ?? 'keep_all'} onChange={(event) => update('history_retention', event.target.value as HistoryRetention)}><option value="keep_all">Keep all generations</option><option value="last_50">Keep the last 50</option><option value="last_10">Keep the last 10</option></select></label><label>Host<input value={settings.host} onChange={(event) => update('host', event.target.value)} /></label><label>Port<input type="number" value={settings.port} onChange={(event) => update('port', Number(event.target.value))} /></label><button className="primary-button settings-save" type="submit" disabled={saving}>{saving ? 'Saving…' : 'Save settings'}</button></div></form><div className="environment-grid"><div className="settings-card environment-card"><div className="card-title"><span className="section-kicker">ABOUT</span><h2>Runtime</h2></div><dl><div><dt>Connection</dt><dd>{backendConnected ? 'Connected' : 'Unreachable'}</dd></div><div><dt>CUDA</dt><dd>{backendConnected ? (system.cuda_available === null ? 'Diagnostics deferred' : system.cuda_available ? 'Available' : 'Unavailable') : 'Unknown'}</dd></div><div><dt>GPU</dt><dd>{system.gpu_name ?? '—'}</dd></div><div><dt>PyTorch</dt><dd>{system.torch_version ?? '—'}</dd></div><div><dt>CUDA runtime</dt><dd>{system.cuda_version ?? '—'}</dd></div><div><dt>Model state</dt><dd>{prettyState(model.state)}</dd></div><div><dt>Model revision</dt><dd>{model.model_revision ?? 'Not reported'}</dd></div>{model.auto_memory_selection?.mode ? <div><dt>Auto memory</dt><dd>{String(model.auto_memory_selection.mode)}{model.auto_memory_selection.reason ? ` · ${model.auto_memory_selection.reason}` : ''}</dd></div> : null}<div><dt>Backend</dt><dd>{system.backend ?? (typeof model.backend === 'object' ? model.backend?.backend : model.backend) ?? 'Diffusers direct'}</dd></div><div><dt>Backend version</dt><dd>{system.version ?? 'Not reported'}</dd></div><div><dt>Diffusers revision</dt><dd>{model.diffusers_version_or_commit ?? 'Not reported'}</dd></div></dl></div><div className="settings-card license-card"><div className="card-title"><span className="section-kicker">LICENSE</span><h2>MiniMax-Music3 Community License</h2></div><p>MiniMax Music 3 is an open-weight model distributed under the <strong>MiniMax-Music3 COMMUNITY LICENSE</strong>. Review the repository license and third-party notices before commercial use.</p><p className="muted">This interface runs inference locally through the Diffusers direct backend. It does not send your caption, lyrics, or audio to a third-party generation service.</p><a href="https://huggingface.co/MiniMaxAI/MiniMax-Music3" target="_blank" rel="noreferrer">Read the model card ↗</a></div></div></section>
}

export default App
