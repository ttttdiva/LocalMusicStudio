import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { pcmToChannels } from '../components/flash/FlashPanels'
import { DEFAULT_FLASH_OPTIONS, buildFlashTask, validateFlashInput } from '../components/flash/flashTask'
import { DEFAULT_SETTINGS, FLASH_GENERATE_TASK_ID, FLASH_MAX_SEED, FLASH_RETAKE_TASK_ID } from '../types'

const base = { taskId: FLASH_GENERATE_TASK_ID, caption: 'Synth pop', lyrics: '[Verse]\nNeon', instrumental: false, duration: 61.4, seed: 42, preview: false, options: DEFAULT_FLASH_OPTIONS }

describe('Flash task builder', () => {
  it('sends only official fields and leaves defaults to the service', () => {
    expect(buildFlashTask(base)).toEqual({ caption: 'Synth pop', lyrics: '[Verse]\nNeon', instrumental: false, duration: 61, seed: 42, abc: true, streaming: true, type: 'full' })
    const tuned = buildFlashTask({ ...base, instrumental: true, options: { ...DEFAULT_FLASH_OPTIONS, bpm: 118, keyscale: ' A minor ', timesignature: '3', steps: 20, temperature: 0.9, topK: 80 } })
    expect(tuned).toMatchObject({ lyrics: '', bpm: 118, keyscale: 'A minor', timesignature: '3', steps: 20, sampling: { temperature: 0.9, top_k: 80 } })
    expect(tuned).not.toHaveProperty('cfg_scale')
    expect(buildFlashTask({ ...base, options: { ...DEFAULT_FLASH_OPTIONS, autoDuration: true } }).duration).toBeNull()
    expect(buildFlashTask({ ...base, preview: true })).toMatchObject({ duration: 10, type: 'preview' })
    expect(buildFlashTask({ ...base, options: { ...DEFAULT_FLASH_OPTIONS, score: 'X:1\nK:C\nCDEF|' } }).score).toBe('X:1\nK:C\nCDEF|')
  })

  it('builds a retake from a managed source take', () => {
    const options = { ...DEFAULT_FLASH_OPTIONS, retakeSourceArtifactId: 'artifact-1', keepSeconds: 12.5 }
    expect(buildFlashTask({ ...base, taskId: FLASH_RETAKE_TASK_ID, options })).toEqual({ source_artifact_id: 'artifact-1', keep_seconds: 12.5, seed: 42 })
  })

  it('validates the official limits before submitting', () => {
    expect(validateFlashInput(base)).toBeNull()
    expect(validateFlashInput({ ...base, seed: FLASH_MAX_SEED + 1 })).toMatch(/32-bit/)
    expect(validateFlashInput({ ...base, caption: ' ' })).toMatch(/caption/)
    expect(validateFlashInput({ ...base, caption: 'x'.repeat(4000), lyrics: 'y'.repeat(200) })).toMatch(/4,096/)
    expect(validateFlashInput({ ...base, options: { ...DEFAULT_FLASH_OPTIONS, score: 'CDEF|' } })).toMatch(/K:/)
    expect(validateFlashInput({ ...base, options: { ...DEFAULT_FLASH_OPTIONS, bpm: 500 } })).toMatch(/BPM/)
    expect(validateFlashInput({ ...base, taskId: FLASH_RETAKE_TASK_ID })).toMatch(/Choose a Flash take/)
  })

  it('deinterleaves official float32 stereo PCM', () => {
    const [left, right] = pcmToChannels(new Float32Array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3]).buffer)
    expect(Array.from(left)).toEqual([0.1, 0.2, 0.3].map(Math.fround))
    expect(Array.from(right)).toEqual([-0.1, -0.2, -0.3].map(Math.fround))
  })
})

const engine = (id: string, name: string, tasks: Array<{ id: string; display_name: string }>) => ({
  definition: { id, display_name: name, task_type: tasks[0].id, task_schema_version: 1, limits: { min_duration_seconds: 5, max_duration_seconds: 600 }, tasks },
  installation: { id: `${id}.install`, engine_id: id, source: 'local', usable: true, identity: { model_id: name, pinned_revision: 'pin' } },
  runtime_profile: { id: `${id}.profile`, engine_id: id, adapter_id: `${id}.adapter`, device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full', execution_mode: 'subprocess', runtime_kind: id },
  capabilities: { max_concurrency: 1, streaming: true, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
  tasks, installations: [], runtime_profiles: [],
})
const flashEngine = engine('ace-music-v1-flash', 'ACE Music v1 Flash', [{ id: FLASH_GENERATE_TASK_ID, display_name: 'Flash · 曲を生成' }, { id: FLASH_RETAKE_TASK_ID, display_name: 'Flash · 冒頭を残して再生成' }])
const miniEngine = engine('minimax-music3', 'MiniMax Music 3', [{ id: 'minimax-music3.generate', display_name: 'Generate' }])

function mockBackend(studioDefault: string | null) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const json = (payload: unknown) => ({ ok: true, status: 200, statusText: 'OK', text: async () => JSON.stringify(payload) }) as Response
    if (url.endsWith('/api/health')) return json({ status: 'ok' })
    if (url.endsWith('/api/system')) return json({ cuda_available: true, gpu_name: 'Mock RTX' })
    if (url.endsWith('/api/model/status')) return json({ state: 'not_downloaded', model_id: 'MiniMaxAI/MiniMax-Music3' })
    if (url.endsWith('/api/settings')) return json({ ...DEFAULT_SETTINGS })
    if (url.endsWith('/api/engines')) return json({ schema_version: 1, default_engine_id: 'minimax-music3', studio_default_engine_id: studioDefault, engines: [miniEngine, flashEngine] })
    if (url.endsWith('/api/acemusic/status')) return json({ engine_id: 'ace-music-v1-flash', runtime: { installed: true, version: '0.1.0', program: 'acemusic.exe' }, models: { models: 'F:/m', revision: 'r', loadable: true, complete: true, missing: [], present_bytes: 1, expected_bytes: 1, downloads_in_progress: [] }, model_revision: 'r', service: { running: true, url: 'http://127.0.0.1:23765', readiness: 'ready', flash_precision: 'BF16', lm_backend: 'vllm' }, official_ui_url: 'http://127.0.0.1:23765', port: null, port_range: [23765, 23784] })
    return json([])
  })
  vi.stubGlobal('fetch', fetchMock)
  vi.stubGlobal('EventSource', vi.fn(() => ({ addEventListener: vi.fn(), set onerror(_cb: () => void) {}, close: vi.fn() })))
  return fetchMock
}

describe('Flash as the Studio default engine', () => {
  beforeEach(() => { window.history.replaceState(null, '', '/'); localStorage.clear() })
  afterEach(() => { cleanup(); vi.restoreAllMocks() })

  it('preselects Flash for a user without an explicit choice and shows its controls', async () => {
    mockBackend('ace-music-v1-flash')
    render(<App />)
    await waitFor(() => expect(screen.getByLabelText('Engine')).toHaveValue('ace-music-v1-flash'))
    expect(screen.getByText('Write an ABC score first')).toBeInTheDocument()
    expect(screen.getByLabelText('Follow an ABC score (cover)')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('link', { name: /Open official ACE Music UI/ })).toHaveAttribute('href', 'http://127.0.0.1:23765'))
    expect(localStorage.getItem('lms.studio.engine')).toBeNull()
  })

  it('keeps an explicit earlier engine choice', async () => {
    localStorage.setItem('lms.studio.engine', 'minimax-music3')
    mockBackend('ace-music-v1-flash')
    render(<App />)
    await waitFor(() => expect(screen.getByRole('option', { name: 'ACE Music v1 Flash' })).toBeInTheDocument())
    expect(screen.getByLabelText('Engine')).toHaveValue('minimax-music3')
  })

  it('falls back to the compatibility default when Flash is not ready', async () => {
    mockBackend(null)
    render(<App />)
    await waitFor(() => expect(screen.getByRole('option', { name: 'ACE Music v1 Flash' })).toBeInTheDocument())
    expect(screen.getByLabelText('Engine')).toHaveValue('minimax-music3')
  })

  it('switches to the retake form and requires a source take', async () => {
    mockBackend('ace-music-v1-flash')
    render(<App />)
    await waitFor(() => expect(screen.getByLabelText('Engine')).toHaveValue('ace-music-v1-flash'))
    fireEvent.change(screen.getByLabelText('Task'), { target: { value: FLASH_RETAKE_TASK_ID } })
    expect(screen.getByLabelText('Source Flash Take')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Choose a Flash take')
    expect(screen.getByRole('button', { name: /Render full song/ })).toBeDisabled()
  })
})
