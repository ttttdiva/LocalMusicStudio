import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import App, { historyMemoryMode, isHistoryInstrumental, isMemoryModeLocked, loadedModelMemoryMode, memoryModeHint, settingsRequireModelReload, settingsSaveMessage } from '../App'
import { buildLoadPayload } from '../api'
import { DEFAULT_MODEL, DEFAULT_SETTINGS } from '../types'

function mockBackend(fetchMock: ReturnType<typeof vi.fn>) {
  vi.stubGlobal('fetch', fetchMock)
}

function connectedFetch(payloadByPath: (path: string) => unknown) {
  return vi.fn((input: RequestInfo | URL) => {
    const path = String(input)
    const payload = payloadByPath(path)
    return Promise.resolve({ ok: true, status: 200, text: async () => JSON.stringify(payload) }) as Promise<Response>
  })
}

beforeEach(() => {
  vi.restoreAllMocks()
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('backend offline')))
})

describe('settings save notice', () => {
  it('gives an actionable restart notice when the backend requests it', () => {
    expect(settingsSaveMessage({ restart_required: true })).toMatch(/Restart the app/i)
    expect(settingsSaveMessage({ restart_required: false })).toBe('Settings saved.')
  })

  it('calls out model reload separately from server restart using backend flags', () => {
    expect(settingsSaveMessage({ model_reload_required: true })).toMatch(/unload then load/i)
    expect(settingsSaveMessage({ restart_required: true, model_reload_required: true })).toMatch(/restart the app/i)
  })
})

describe('load-time memory mode', () => {
  it('locks generation selection while a model lifecycle is active', () => {
    expect(isMemoryModeLocked('ready')).toBe(true)
    expect(isMemoryModeLocked('loading')).toBe(true)
    expect(isMemoryModeLocked('generating')).toBe(true)
    expect(isMemoryModeLocked('not_downloaded')).toBe(false)
    expect(memoryModeHint(true)).toBe('Unload then select/load to change.')
  })

  it('uses requested mode as the applied generation mode, not effective mode', () => {
    expect(loadedModelMemoryMode({ ...DEFAULT_MODEL, state: 'ready', requested_memory_mode: 'auto', memory_mode: 'full' })).toBe('auto')
  })

  it('detects compute changes that need an explicit unload/load', () => {
    const model = { ...DEFAULT_MODEL, state: 'ready' as const, model_id: DEFAULT_SETTINGS.model_id, model_path: '', device: 'cuda:0', dtype: 'bfloat16', requested_memory_mode: 'auto', memory_mode: 'full' }
    expect(settingsRequireModelReload({ ...DEFAULT_SETTINGS, memory_mode: 'full' }, model)).toBe(true)
    expect(settingsRequireModelReload({ ...DEFAULT_SETTINGS, memory_mode: 'auto' }, model)).toBe(false)
  })
})

describe('history mode preservation', () => {
  it('prefers persisted instrumental false over legacy-looking text', () => {
    const item = { id: 'h1', created_at: '', caption: 'instrumental, no vocals', lyrics: '[Intro]\n(instrumental)', seed: 1, requested_duration: 10, instrumental: false }
    expect(isHistoryInstrumental(item)).toBe(false)
  })

  it('uses the legacy heuristic only when the explicit flag is absent', () => {
    const item = { id: 'h2', created_at: '', caption: 'instrumental, no vocals', lyrics: '[Intro]\n(instrumental)', seed: 1, requested_duration: 10 }
    expect(isHistoryInstrumental(item)).toBe(true)
  })

  it('restores requested Auto instead of effective Full for modern history', () => {
    const item = {
      id: 'h3',
      created_at: '',
      caption: 'bright pop',
      lyrics: '[Verse]\nhello',
      seed: 1,
      requested_duration: 60,
      metadata: { requested_memory_mode: 'auto', memory_mode: 'full' },
    }
    expect(historyMemoryMode(item)).toBe('auto')
  })

  it('falls back to effective memory mode for legacy history', () => {
    const item = {
      id: 'h4',
      created_at: '',
      caption: 'bright pop',
      lyrics: '[Verse]\nhello',
      seed: 1,
      requested_duration: 60,
      metadata: { memory_mode: 'full' },
    }
    expect(historyMemoryMode(item)).toBe('full')
  })
})

describe('connection state', () => {
  it('shows backend unreachable instead of CUDA unavailable when the API is offline', async () => {
    render(<App />)
    await waitFor(() => expect(screen.getAllByText('Backend unreachable').length).toBeGreaterThan(0))
    expect(screen.queryByText('CUDA is not available')).not.toBeInTheDocument()
  })

  it('restores an active job after the backend connects', async () => {
    const fetchMock = connectedFetch((path) => {
      if (path.endsWith('/api/health')) return { status: 'ok' }
      if (path.endsWith('/system')) return { cuda_available: true, gpu_name: 'Mock GPU' }
      if (path.endsWith('/model/status')) return { state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', requested_memory_mode: 'auto', memory_mode: 'auto' }
      if (path.endsWith('/settings')) return { ...DEFAULT_SETTINGS, model_source: 'hub' }
      if (path.endsWith('/api/jobs')) {
        return [{ id: 'job-42', status: 'generating', phase: 'generating', started_at: '2026-08-14T00:00:00Z', elapsed_seconds: 12.5, request: { type: 'full' } }]
      }
      return []
    })
    mockBackend(fetchMock)
    vi.stubGlobal('EventSource', vi.fn(() => ({ addEventListener: vi.fn(), set onerror(_cb: () => void) {}, close: vi.fn() })))
    render(<App />)
    await waitFor(() => expect(screen.getByText(/12\.5s/)).toBeInTheDocument())
    expect(screen.getByText('Generating', { selector: '.state-badge' })).toBeInTheDocument()
  })
})

describe('model source load payload', () => {
  it('does not send a Windows default path when using Hub', () => {
    expect(buildLoadPayload({ model_source: 'hub', model_path: 'C:\\example\\models\\MiniMax-Music3' }).local_path).toBeNull()
  })
})

describe('studio form', () => {
  it('shows simple/structured caption and section tag toolbar', async () => {
    render(<App />)
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Caption' })).toBeInTheDocument())
    expect(screen.getByRole('button', { name: 'Structured' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '[Chorus]' })).toBeInTheDocument()
    expect(screen.getByText('Final caption payload')).toBeInTheDocument()
  })

  it('disables the generation memory selector for a loaded model', async () => {
    const fetchMock = connectedFetch((path) => {
      if (path.endsWith('/api/health')) return { status: 'ok' }
      if (path.endsWith('/system')) return { cuda_available: true }
      if (path.endsWith('/model/status')) {
        return { state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', model_path: '', device: 'cuda:0', dtype: 'bfloat16', requested_memory_mode: 'auto', memory_mode: 'full' }
      }
      if (path.endsWith('/settings')) return { ...DEFAULT_SETTINGS }
      if (path.endsWith('/api/jobs')) return []
      return []
    })
    mockBackend(fetchMock)
    render(<App />)
    await waitFor(() => expect(screen.getByRole('combobox', { name: 'Memory mode' })).toBeDisabled())
    const user = userEvent.setup()
    await user.click(screen.getByRole('button', { name: 'Memory modeの説明' }))
    expect(screen.getByText('Unload then select/load to change.', { exact: false })).toBeInTheDocument()
    expect(screen.getByText(/Loaded effective mode:/)).toBeInTheDocument()
  })

  it('warns on an inline tag and only changes it after explicit Fix', async () => {
    render(<App />)
    const editor = screen.getByLabelText('Lyrics editor')
    fireEvent.change(editor, { target: { value: '[Verse] same line' } })
    expect(screen.getByText(/inline tag needs attention/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Fix line' }))
    await waitFor(() => expect((editor as HTMLTextAreaElement).value).toBe('[Verse]\nsame line'))
  })

  it('keeps the vocal draft visible but sends the minimum instrumental scaffold', () => {
    render(<App />)
    const editor = screen.getByLabelText('Lyrics editor') as HTMLTextAreaElement
    const vocalDraft = editor.value
    fireEvent.click(screen.getByRole('checkbox', { name: 'Instrumental' }))
    expect(editor.value).toBe(vocalDraft)
    expect(screen.getByText('(instrumental)', { exact: false })).toBeInTheDocument()
    expect(screen.getByText((_, element) => element?.tagName === 'PRE' && element.textContent?.includes('[Intro]') === true)).toBeInTheDocument()
  })

  it('offers an explicit undo after a preset overwrites the caption', () => {
    render(<App />)
    const caption = screen.getByLabelText('Caption prompt') as HTMLTextAreaElement
    const original = caption.value
    fireEvent.click(screen.getByRole('button', { name: 'J-pop' }))
    expect(screen.getByRole('button', { name: /Undo preset/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /Undo preset/i }))
    expect(caption.value).toBe(original)
  })

  it('renders settings and about/license route', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Settings' })).toBeInTheDocument())
    expect(screen.getByRole('heading', { name: 'MiniMax-Music3 Community License' })).toBeInTheDocument()
  })
})
