import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { DEFAULT_SETTINGS } from '../types'

const aceEngine = {
  definition: {
    id: 'ace-step-1.5', display_name: 'ACE-Step 1.5', task_type: 'ace-step-1.5.text2music', task_schema_version: 1,
    limits: { min_duration_seconds: 10, max_duration_seconds: 600 },
    tasks: [{ id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } }],
  },
  installation: { id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', usable: true, identity: { model_id: 'ACE-Step/ACE-Step-v1-5', pinned_revision: 'ace-pin', observed_revision: 'ace-pin' } },
  runtime_profile: { id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace-step-1.5.native', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full', execution_mode: 'subprocess', runtime_kind: 'ace-step-1.5' },
  capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
  tasks: [{ id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } }],
  installations: [], runtime_profiles: [],
}

function response(payload: unknown, status = 200) {
  return { ok: status >= 200 && status < 300, status, statusText: status === 200 ? 'OK' : 'Error', text: async () => JSON.stringify(payload) } as Response
}

type RuntimeFixtureOptions = {
  loadResponse?: Promise<Response> | Response
  loadFailure?: boolean
  statusAfterLoad?: Record<string, unknown>
}

function mockRuntimeBackend(options: RuntimeFixtureOptions = {}) {
  let loadCalls = 0
  let statusCalls = 0
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (url.endsWith('/api/health')) return response({ status: 'ok' })
    if (url.endsWith('/api/system')) return response({ cuda_available: true, gpu_name: 'Mock RTX', free_vram_gb: 20 })
    if (url.endsWith('/api/model/status')) return response({ state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', model_revision: 'mini-pin', memory_mode: 'full', requested_memory_mode: 'auto', device: 'cuda:0', dtype: 'bfloat16' })
    if (url.endsWith('/api/settings')) return response({ ...DEFAULT_SETTINGS })
    if (url.endsWith('/api/engines')) return response({ schema_version: 1, default_engine_id: 'ace-step-1.5', engines: [aceEngine] })
    if (url.endsWith('/api/jobs')) return response([])
    if (url.endsWith('/api/history')) return response([])
    if (url === '/api/projects' || url.startsWith('/api/projects?')) return response([])
    if (url === '/api/runtime/status') {
      statusCalls += 1
      const profile = statusCalls > 1 && options.statusAfterLoad
        ? options.statusAfterLoad
        : { profile_id: 'ace.profile', engine_id: 'ace-step-1.5', execution_mode: 'subprocess', available: true, status: { state: 'ready_unloaded', message: 'Ready to load', error: null } }
      return response({ profiles: [profile], instances: [] })
    }
    if (url.endsWith('/api/runtime/profiles/ace.profile/load') && method === 'POST') {
      loadCalls += 1
      if (options.loadResponse) return options.loadResponse
      if (options.loadFailure) return response({ code: 'runtime_load_failed', message: 'ACE worker could not initialize', details: { phase: 'load', action: 'inspect logs' } }, 500)
      return response({ profile_id: 'ace.profile', state: 'ready_loaded', message: 'Loaded', error: null })
    }
    return response([])
  })
  vi.stubGlobal('fetch', fetchMock)
  vi.stubGlobal('EventSource', vi.fn(() => ({ addEventListener: vi.fn(), set onerror(_cb: () => void) {}, close: vi.fn() })))
  return { fetchMock, get loadCalls() { return loadCalls }, get statusCalls() { return statusCalls } }
}

beforeEach(() => {
  window.history.replaceState(null, '', '/')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

async function openModels() {
  render(<App />)
  await waitFor(() => expect(screen.getByRole('button', { name: 'Models & Runtimes' })).toBeInTheDocument())
  fireEvent.click(screen.getByRole('button', { name: 'Models & Runtimes' }))
  await waitFor(() => expect(screen.getByRole('heading', { name: 'Models & Runtimes' })).toBeInTheDocument())
}

describe('runtime lifecycle operations', () => {
  it('shows a structured Load failure and reconciles backend status without retrying', async () => {
    const fixture = mockRuntimeBackend({ loadFailure: true, statusAfterLoad: { profile_id: 'ace.profile', engine_id: 'ace-step-1.5', execution_mode: 'subprocess', available: false, status: { state: 'crashed', error: { code: 'worker_crashed', message: 'Worker exited during initialization', details: { phase: 'load' } } } } })
    await openModels()
    fireEvent.click(screen.getByRole('button', { name: /^Load$/ }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Runtime load failed')
    expect(alert).toHaveTextContent('ACE worker could not initialize')
    expect(alert).toHaveTextContent('Backend status: Crashed')
    fireEvent.click(withinDetails(alert, 'Details').querySelector('summary')!)
    expect(alert).toHaveTextContent('runtime_load_failed')
    expect(alert).toHaveTextContent('HTTP status: 500')
    await new Promise((resolve) => setTimeout(resolve, 30))
    expect(fixture.loadCalls).toBe(1)
    expect(fixture.statusCalls).toBeGreaterThanOrEqual(2)
  })

  it('shows truthful pending text while ACE Load is unresolved and disables lifecycle controls', async () => {
    let resolveLoad!: (value: Response) => void
    const pendingLoad = new Promise<Response>((resolve) => { resolveLoad = resolve })
    const fixture = mockRuntimeBackend({ loadResponse: pendingLoad })
    await openModels()
    const loadButton = screen.getByRole('button', { name: /^Load$/ }) as HTMLButtonElement
    fireEvent.click(loadButton)
    expect(await screen.findByText(/first ACE initialization can take several minutes/i)).toBeInTheDocument()
    expect(loadButton.disabled).toBe(true)
    expect(screen.queryByText(/\d+%/)).not.toBeInTheDocument()
    resolveLoad(response({ profile_id: 'ace.profile', state: 'ready_loaded', message: 'Loaded', error: null }))
    await waitFor(() => expect(screen.queryByText(/first ACE initialization can take several minutes/i)).not.toBeInTheDocument())
    expect(fixture.loadCalls).toBe(1)
  })
})

function withinDetails(alert: HTMLElement, summary: string): HTMLElement {
  const details = Array.from(alert.querySelectorAll('details')).find((item) => item.querySelector('summary')?.textContent === summary)
  if (!details) throw new Error(`Missing details summary: ${summary}`)
  return details as HTMLElement
}
