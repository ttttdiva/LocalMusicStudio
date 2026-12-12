import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { DEFAULT_SETTINGS } from '../types'

const project = {
  id: 'p-1', name: 'Neon Rain', description: 'release brief',
  created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z',
}
const composition = {
  id: 'c-1', project_id: 'p-1', version_number: 1,
  caption: 'bright synth pop', lyrics: '[Verse]\nhello',
  caption_sha256: 'cap-hash', lyrics_sha256: 'lyr-hash', references: [],
  creative_snapshot: { duration: 30, seed: 42 }, created_at: '2026-08-31T00:00:00Z',
}
const rootRun = {
  id: 'run-1', project_id: 'p-1', composition_version_id: 'c-1',
  engine_id: 'ace-step-1.5', installation_id: 'ace.install',
  task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace.profile',
  requested_payload: { caption: 'bright synth pop', duration: 30, num_takes: 2 },
  effective_payload: { caption: 'bright synth pop', duration: 30, num_takes: 2, resolved_seeds: [10, 11] },
  requested_compute: { dtype: 'bfloat16' }, effective_compute: { dtype: 'bfloat16', runtime_kind: 'ace-step-1.5' },
  requested_seed: 10, resolved_seed: 10, status: 'completed', timing: { duration_seconds: 2.1 },
  warnings: [{ code: 'seed_adjusted', message: 'seed list resolved' }],
  provenance: { engine_id: 'ace-step-1.5', model: { model_id: 'ACE-Step/ACE-Step-v1-5' }, model_components: { lm: { pinned_revision: 'lm-pin', observed_revision: 'lm-pin' } } },
}
const take0 = {
  id: 'take-0', run_id: 'run-1', ordinal: 0, metadata: { resolved_seed: 10 }, created_at: '2026-08-31T00:00:00Z',
  artifacts: [{ id: 'a-0', run_id: 'run-1', take_id: 'take-0', key: 'song.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-0', size_bytes: 100, audio: { duration: 10, sample_rate: 48000, channels: 2, bit_depth: 16, frames: 480000 } }],
}
const take1 = {
  id: 'take-1', run_id: 'run-1', ordinal: 1, metadata: { resolved_seed: 11 }, created_at: '2026-08-31T00:00:01Z',
  artifacts: [{ id: 'a-1', run_id: 'run-1', take_id: 'take-1', key: 'song-1.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-1', size_bytes: 101, audio: { duration: 10, sample_rate: 48000, channels: 2, bit_depth: 16, frames: 480000 } }],
}

const aceEngine = {
  definition: {
    id: 'ace-step-1.5', display_name: 'ACE-Step 1.5', task_type: 'ace-step-1.5.text2music', task_schema_version: 1,
    limits: { min_duration_seconds: 10, max_duration_seconds: 600 },
    tasks: [
      { id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
      { id: 'ace-step-1.5.cover', display_name: 'Cover', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
      { id: 'ace-step-1.5.repaint', display_name: 'Repaint', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
    ],
  },
  installation: { id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', usable: true, identity: { model_id: 'ACE-Step/ACE-Step-v1-5', pinned_revision: 'ace-pin', observed_revision: 'ace-pin' } },
  runtime_profile: { id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace-step-1.5.native', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full', execution_mode: 'subprocess', runtime_kind: 'ace-step-1.5' },
  capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
  tasks: [
    { id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
    { id: 'ace-step-1.5.cover', display_name: 'Cover', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
    { id: 'ace-step-1.5.repaint', display_name: 'Repaint', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
  ],
  installations: [], runtime_profiles: [],
}
const miniEngine = {
  definition: { id: 'minimax-music3', display_name: 'MiniMax Music 3', task_type: 'minimax-music3.generate', task_schema_version: 1, limits: { min_duration_seconds: 10, max_duration_seconds: 300 }, tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }] },
  installation: { id: 'mini.install', engine_id: 'minimax-music3', source: 'local', usable: true, identity: { model_id: 'MiniMaxAI/MiniMax-Music3', pinned_revision: 'mini-pin', observed_revision: 'mini-pin' } },
  runtime_profile: { id: 'mini.profile', engine_id: 'minimax-music3', adapter_id: 'minimax-music3.diffusers', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'auto' },
  capabilities: { max_concurrency: 1, streaming: false, interruptible: false, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
  tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }],
  installations: [], runtime_profiles: [],
}

function response(payload: unknown, status = 200) {
  return { ok: status >= 200 && status < 300, status, statusText: status === 200 ? 'OK' : 'Error', text: async () => JSON.stringify(payload) } as Response
}

type BackendOptions = {
  projects?: unknown[]
  compositions?: unknown[]
  runs?: unknown[]
  run?: Record<string, unknown>
  takes?: unknown[]
  selection?: Record<string, unknown> | null
  lineage?: Record<string, unknown>
  createProject?: Record<string, unknown>
  cancelRun?: Record<string, unknown>
  compositionFailure?: boolean
}

function mockBackend(options: BackendOptions = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (url.endsWith('/api/health')) return response({ status: 'ok' })
    if (url.endsWith('/api/system')) return response({ cuda_available: true, gpu_name: 'Mock RTX', free_vram_gb: 20 })
    if (url.endsWith('/api/model/status')) return response({ state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', model_revision: 'mini-pin', memory_mode: 'full', requested_memory_mode: 'auto', device: 'cuda:0', dtype: 'bfloat16' })
    if (url.endsWith('/api/settings')) return response({ ...DEFAULT_SETTINGS })
    if (url.endsWith('/api/engines')) return response({ schema_version: 1, default_engine_id: 'minimax-music3', engines: [miniEngine, aceEngine] })
    if (url.endsWith('/api/jobs')) return response([])
    if (url.endsWith('/api/history')) return response([])
    if (url.startsWith('/api/projects?')) return response(options.projects ?? [project])
    if (url === '/api/projects' && method === 'POST') return response(options.createProject ?? project, 201)
    if (url === '/api/projects' && method === 'GET') return response(options.projects ?? [project])
    if (url.includes('/compositions')) {
      if (method === 'POST') return options.compositionFailure
        ? response({ code: 'composition_write_failed', message: 'Composition version could not be saved', details: { action: 'retry' } }, 500)
        : response(composition, 201)
      return response(options.compositions ?? [composition])
    }
    if (url === '/api/runs' && method === 'POST') return response(options.run ?? rootRun, 202)
    if (url.match(/\/api\/runs\?/) != null) return response(options.runs ?? [rootRun])
    if (url.endsWith('/takes')) return response(options.takes ?? [take0, take1])
    if (url.endsWith('/selection')) {
      if (method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
        return response({ id: 7, run_id: 'run-1', take_id: body.take_id, artifact_id: body.artifact_id ?? null, note: body.note ?? null, created_at: '2026-08-31T00:00:00Z' })
      }
      return options.selection ? response(options.selection) : response({ reason: 'no_current_selection' }, 404)
    }
    if (url.endsWith('/lineage')) return response(options.lineage ?? { run_id: 'run-1', parent_run_id: null, parent_artifact_id: null, derivation_kind: null, derivation: {}, child_run_ids: [] })
    if (url.endsWith('/cancel') && method === 'POST') return response(options.cancelRun ?? { ...rootRun, status: 'cancelled' })
    if (url.match(/\/api\/runs\/[^/]+$/)) return response(options.run ?? rootRun)
    return response([])
  })
  vi.stubGlobal('fetch', fetchMock)
  vi.stubGlobal('EventSource', vi.fn(() => ({ addEventListener: vi.fn(), set onerror(_cb: () => void) {}, close: vi.fn() })))
  return fetchMock
}

beforeEach(() => {
  window.history.replaceState(null, '', '/')
  localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('W6 Studio Project/Take workflow', () => {
  it('creates a project and renders its durable workspace without overwriting versions', async () => {
    const fetchMock = mockBackend({ projects: [], createProject: project })
    render(<App />)
    await waitFor(() => expect(screen.getByRole('button', { name: /Projects/ })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /Projects/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Projects & Takes' })).toBeInTheDocument())
    fireEvent.change(screen.getByLabelText('New project name'), { target: { value: 'Neon Rain' } })
    fireEvent.change(screen.getByLabelText(/Description/), { target: { value: 'release brief' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create project' }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Neon Rain' })).toBeInTheDocument())
    expect(screen.getByText('Composition versions')).toBeInTheDocument()
    expect(screen.getByText('Runs')).toBeInTheDocument()
    const createCall = fetchMock.mock.calls.find((call) => String(call[0]) === '/api/projects' && call[1]?.method === 'POST')
    expect(createCall).toBeDefined()
    expect(JSON.parse(String(createCall?.[1]?.body))).toEqual({ name: 'Neon Rain', description: 'release brief' })
  })

  it('keeps engine tasks isolated and exposes ACE-specific controls only for ACE tasks', async () => {
    const fetchMock = mockBackend({ projects: [] })
    render(<App />)
    await waitFor(() => expect(screen.getByRole('option', { name: 'ACE-Step 1.5' })).toBeInTheDocument())
    const engine = screen.getByLabelText('Engine') as HTMLSelectElement
    fireEvent.change(screen.getByLabelText('Seed', { selector: 'input' }), { target: { value: '123' } })
    fireEvent.change(engine, { target: { value: 'ace-step-1.5' } })
    const task = screen.getByLabelText('Task') as HTMLSelectElement
    expect(Array.from(task.options).map((option) => option.textContent)).toEqual(['Text to music', 'Cover', 'Repaint'])
    fireEvent.change(task, { target: { value: 'ace-step-1.5.cover' } })
    fireEvent.change(screen.getByLabelText('Seed', { selector: 'input' }), { target: { value: '0' } })
    expect(screen.getByRole('button', { name: /Render full song/ })).toBeDisabled()
    expect(screen.getByLabelText('Cover strength')).toBeInTheDocument()
    expect(screen.getByLabelText('Source Take')).toBeInTheDocument()
    expect(screen.queryByText('Use ACE chain-of-thought planning')).not.toBeInTheDocument()
    fireEvent.change(engine, { target: { value: 'minimax-music3' } })
    expect(screen.queryByLabelText('Cover strength')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Source Take')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Seed', { selector: 'input' })).toHaveValue(123)
    fireEvent.change(engine, { target: { value: 'ace-step-1.5' } })
    expect(task).toHaveValue('ace-step-1.5.cover')
    expect(screen.getByLabelText('Seed', { selector: 'input' })).toHaveValue(0)
    expect(fetchMock.mock.calls.some(call => call[1]?.method === 'POST' && String(call[0]).includes('/api/jobs'))).toBe(false)
  })

  it('surfaces installation/profile provenance and capability boundaries in Models & Runtimes', async () => {
    mockBackend({ projects: [] })
    render(<App />)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Models & Runtimes' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'Models & Runtimes' }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Models & Runtimes' })).toBeInTheDocument())
    expect(screen.getByRole('heading', { name: 'ACE-Step 1.5' })).toBeInTheDocument()
    expect(screen.getAllByText('ace-pin').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('subprocess')).toBeInTheDocument()
    expect(screen.getAllByText('Interruptible').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('yes').length).toBeGreaterThanOrEqual(1)
  })

  it('blocks invalid repaint ranges before a Run is submitted', async () => {
    const fetchMock = mockBackend({ projects: [project], runs: [rootRun], takes: [take0] })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&run=run-1')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Projects & Takes' })).toBeInTheDocument())
    await waitFor(() => expect(document.querySelectorAll('.take-card')).toHaveLength(1))
    fireEvent.click(screen.getByRole('button', { name: 'Studio' }))
    fireEvent.change(screen.getByLabelText('Engine'), { target: { value: 'ace-step-1.5' } })
    fireEvent.change(screen.getByLabelText('Task'), { target: { value: 'ace-step-1.5.repaint' } })
    await waitFor(() => expect(screen.getByLabelText('Source Take')).toBeInTheDocument())
    fireEvent.change(screen.getByLabelText('Source Take'), { target: { value: 'a-0' } })
    fireEvent.change(screen.getByLabelText('Repaint start (sec)'), { target: { value: '5' } })
    fireEvent.change(screen.getByLabelText('Repaint end (sec)'), { target: { value: '2' } })
    expect(screen.getByRole('button', { name: /Render full song/ })).toBeDisabled()
    expect(screen.getByRole('alert')).toHaveTextContent(/Repaint range must satisfy/)
    expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs' && call[1]?.method === 'POST')).toBe(false)
  })

  it('renders multiple Takes with provenance/warnings/lineage and changes selection durably', async () => {
    const fetchMock = mockBackend({ projects: [project], runs: [rootRun], takes: [take0, take1] })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&run=run-1')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Projects & Takes' })).toBeInTheDocument())
    await waitFor(() => expect(document.querySelectorAll('.take-card')).toHaveLength(2))
    expect(screen.getAllByText('Take 1').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('Take 2').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('Provenance')).toBeInTheDocument()
    expect(screen.getByText('Warnings (1)')).toBeInTheDocument()
    expect(screen.getByText('Lineage')).toBeInTheDocument()
    const takeTwo = document.querySelectorAll('.take-card')[1] as HTMLElement
    expect(takeTwo).not.toBeNull()
    fireEvent.click(within(takeTwo).getByRole('button', { name: 'Select take' }))
    await waitFor(() => expect(within(takeTwo).getByRole('button', { name: 'Selected' })).toBeInTheDocument())
    expect(screen.getByText('Take selected without changing prior runs.')).toBeInTheDocument()
    expect(window.location.search).toContain('take=take-1')
    expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs/run-1/selection' && call[1]?.method === 'POST')).toBe(true)
  })

  it('restores the selected run on reload without posting a new Run', async () => {
    const fetchMock = mockBackend({ projects: [project], runs: [rootRun], takes: [take0, take1], selection: { id: 7, run_id: 'run-1', take_id: 'take-1', artifact_id: 'a-1', created_at: '2026-08-31T00:00:00Z' } })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&composition=c-1&run=run-1&take=take-1')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Projects & Takes' })).toBeInTheDocument())
    await waitFor(() => expect(screen.getByRole('button', { name: 'Selected' })).toBeInTheDocument())
    expect(fetchMock.mock.calls.filter((call) => call[1]?.method === 'POST' && String(call[0]).includes('/api/runs')).length).toBe(0)
  })

  it('shows a truthful cancellation result and runtime error details', async () => {
    const generating = { ...rootRun, status: 'generating', error: null }
    const fetchMock = mockBackend({ projects: [project], runs: [generating], run: generating, takes: [], cancelRun: { ...generating, status: 'cancelled' } })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&run=run-1')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Cancel run' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'Cancel run' }))
    await waitFor(() => expect(screen.getByText('Run cancelled.')).toBeInTheDocument())
    expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs/run-1/cancel')).toBe(true)

    // A failed Run is rendered as an explicit error, never as a successful
    // selection or a fabricated audio result.
    const failed = { ...rootRun, status: 'failed', error: { code: 'worker_error', message: 'ACE worker unavailable' } }
    cleanup()
    vi.restoreAllMocks()
    const failedFetch = mockBackend({ projects: [project], runs: [failed], run: failed, takes: [] })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&run=run-1')
    render(<App />)
    await waitFor(() => expect(screen.getByText('Runtime error')).toBeInTheDocument())
    expect(screen.getByText(/ACE worker unavailable/)).toBeInTheDocument()
    expect(failedFetch.mock.calls.some((call) => call[1]?.method === 'POST' && String(call[0]).includes('/api/runs'))).toBe(false)
  })

  it('fails closed when creating a required Composition Version fails', async () => {
    const fetchMock = mockBackend({ projects: [project], compositions: [composition], runs: [], compositionFailure: true })
    window.history.replaceState(null, '', '/?view=studio&project=p-1&composition=c-1')
    render(<App />)
    await waitFor(() => expect(screen.getByLabelText('Caption prompt')).toBeInTheDocument())
    fireEvent.change(screen.getByLabelText('Caption prompt'), { target: { value: 'changed draft requiring v2' } })
    const renderButton = screen.getByRole('button', { name: /Render full song/ })
    await waitFor(() => expect(renderButton).toBeEnabled())
    fireEvent.click(renderButton)
    expect(await screen.findAllByText('Composition version could not be saved')).not.toHaveLength(0)
    expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs' && call[1]?.method === 'POST')).toBe(false)
  })

  it('fails closed for an initial Project with no Composition Version', async () => {
    const fetchMock = mockBackend({ projects: [project], compositions: [], runs: [], compositionFailure: true })
    window.history.replaceState(null, '', '/?view=studio&project=p-1')
    render(<App />)
    await waitFor(() => expect(screen.getByLabelText('Caption prompt')).toBeInTheDocument())
    const renderButton = screen.getByRole('button', { name: /Render full song/ })
    await waitFor(() => expect(renderButton).toBeEnabled())
    fireEvent.click(renderButton)
    expect(await screen.findAllByText('Composition version could not be saved')).not.toHaveLength(0)
    expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs' && call[1]?.method === 'POST')).toBe(false)
  })

  it('does not carry text2music take count into a derived repaint submission', async () => {
    const fetchMock = mockBackend({ projects: [project], runs: [rootRun], takes: [take0] })
    window.history.replaceState(null, '', '/?view=projects&project=p-1&composition=c-1&run=run-1')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Projects & Takes' })).toBeInTheDocument())
    await waitFor(() => expect(document.querySelectorAll('.take-card')).toHaveLength(1))
    fireEvent.click(screen.getByRole('button', { name: 'Studio' }))
    fireEvent.change(screen.getByLabelText('Engine'), { target: { value: 'ace-step-1.5' } })
    fireEvent.change(screen.getByLabelText('Task'), { target: { value: 'ace-step-1.5.text2music' } })
    const takesField = screen.getByRole('spinbutton', { name: 'Number of Takes' })
    fireEvent.change(takesField, { target: { value: '8' } })
    fireEvent.change(screen.getByLabelText('Task'), { target: { value: 'ace-step-1.5.repaint' } })
    fireEvent.change(await screen.findByLabelText('Source Take'), { target: { value: 'a-0' } })
    fireEvent.click(screen.getByRole('button', { name: /Render full song/ }))
    await waitFor(() => expect(fetchMock.mock.calls.some((call) => String(call[0]) === '/api/runs' && call[1]?.method === 'POST')).toBe(true))
    const runCall = fetchMock.mock.calls.find((call) => String(call[0]) === '/api/runs' && call[1]?.method === 'POST')
    const payload = JSON.parse(String(runCall?.[1]?.body)) as { task?: Record<string, unknown> }
    expect(payload.task?.num_takes).toBe(1)
  })
})
