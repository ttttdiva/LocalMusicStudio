import { describe, expect, it, vi, beforeEach } from 'vitest'
import { api, buildLoadPayload, checkHealth, fetchWithRetry } from '../api'
import { DEFAULT_SETTINGS } from '../types'

beforeEach(() => {
  vi.restoreAllMocks()
})

describe('API contract adapters', () => {
  it('sends a preview only through the preview endpoint with canonical fields', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ id: 'job-1', status: 'queued', request: { type: 'preview' } }) })
    vi.stubGlobal('fetch', fetchMock)
    await api.createJob({ caption: 'bright pop', lyrics: '[Verse]\nhello', duration: 10, seed: 8, memory_mode: 'full', instrumental: false, type: 'preview' })
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/jobs/preview')
    expect(JSON.parse(init.body)).toEqual(expect.objectContaining({ caption: 'bright pop', lyrics: '[Verse]\nhello', duration: 10, seed: 8, memory_mode: 'full', instrumental: false }))
    expect(JSON.parse(init.body)).not.toHaveProperty('preview')
    expect(JSON.parse(init.body)).not.toHaveProperty('caption_mode')
    expect(JSON.parse(init.body)).not.toHaveProperty('engine_id')
  })

  it('normalizes additive engine discovery without changing job requests', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      text: async () => JSON.stringify({
        schema_version: 1,
        default_engine_id: 'minimax-music3',
        engines: [{
          definition: {
            id: 'minimax-music3',
            display_name: 'MiniMax Music 3',
            task_type: 'minimax-music3.generate',
            task_schema_version: 1,
            limits: {
              min_duration_seconds: 10,
              max_duration_seconds: 300,
              preview_duration_seconds: 10,
            },
          },
          installation: {
            id: 'minimax-music3.default',
            engine_id: 'minimax-music3',
            source: 'local',
            location: 'C:\\example\\models\\MiniMax-Music3',
            identity: {
              model_id: 'MiniMaxAI/MiniMax-Music3',
              pinned_revision: 'pinned',
              observed_revision: null,
            },
          },
          runtime_profile: {
            id: 'minimax-music3.cuda-default',
            engine_id: 'minimax-music3',
            adapter_id: 'minimax-music3.diffusers',
            device_family: 'cuda',
            device: 'cuda:0',
            dtype: 'bfloat16',
            memory_mode: 'auto',
          },
          capabilities: {
            max_concurrency: 1,
            streaming: false,
            interruptible: false,
            requires_explicit_load: true,
            device_families: ['cuda'],
            output_media_types: ['audio/wav'],
          },
        }],
      }),
    })

    vi.stubGlobal('fetch', fetchMock)

    const discovery = await api.getEngineDiscovery()
    expect(discovery.default_engine_id).toBe('minimax-music3')
    expect(discovery.engines).toHaveLength(1)
    expect(discovery.engines[0].capabilities.max_concurrency).toBe(1)
    expect(discovery.engines[0].capabilities.interruptible).toBe(false)
  })

  it('preserves v1 history top-level reuse fields and nested provenance', async () => {
    const caption = '  exact caption\\r\\n'
    const lyrics = '[Verse]\\r\\nexact words\\r\\n'

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      text: async () => JSON.stringify([{
        schema_version: 1,
        id: 'h-v1',
        created_at: '2026-08-30T00:00:00Z',
        caption,
        lyrics,
        seed: 123,
        requested_duration: 60,
        memory_mode: 'full',
        requested_memory_mode: 'auto',
        instrumental: false,
        run: {
          schema_version: 1,
          id: 'run-1',
          engine_id: 'minimax-music3',
          installation_id: 'minimax-music3.default',
          task_type: 'minimax-music3.generate',
          task: { caption, lyrics, duration: 60, seed: null },
          runtime: {
            profile_id: 'minimax-music3.cuda-default',
            requested_memory_mode: 'auto',
          },
          created_at: '2026-08-30T00:00:00Z',
        },
        artifacts: [{
          id: 'audio.primary',
          kind: 'audio',
          media_type: 'audio/wav',
          path: 'x/song.wav',
          sha256: 'abc',
          size_bytes: 1,
        }],
        provenance: {
          engine_id: 'minimax-music3',
          installation_id: 'minimax-music3.default',
          runtime_profile_id: 'minimax-music3.cuda-default',
          adapter_id: 'minimax-music3.diffusers',
          model: { model_id: 'MiniMaxAI/MiniMax-Music3' },
          runtime: { package_name: 'diffusers' },
          requested_seed: null,
          resolved_seed: 123,
          requested_memory_mode: 'auto',
          effective_memory_mode: 'full',
        },
      }]),
    })

    vi.stubGlobal('fetch', fetchMock)

    const items = await api.listHistory()
    expect(items[0].schema_version).toBe(1)
    expect(items[0].caption).toBe(caption)
    expect(items[0].lyrics).toBe(lyrics)
    expect(items[0].seed).toBe(123)
    expect(items[0].provenance?.resolved_seed).toBe(123)
    expect(items[0].artifacts?.[0].id).toBe('audio.primary')
  })

  it('surfaces model revision and nested Diffusers commit for About', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', model_revision: 'dafe3733', backend: { backend: 'diffusers', diffusers_version_or_commit: 'dafe3733' } }) })
    vi.stubGlobal('fetch', fetchMock)
    const status = await api.getModelStatus()
    expect(status.model_revision).toBe('dafe3733')
    expect(status.diffusers_version_or_commit).toBe('dafe3733')
    expect(typeof status.backend).toBe('object')
  })

  it('keeps the pinned model revision visible before the model is loaded', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ state: 'downloaded', model_id: 'MiniMaxAI/MiniMax-Music3', model_revision: null }) })
    vi.stubGlobal('fetch', fetchMock)
    const status = await api.getModelStatus()
    expect(status.model_revision).toBe('bd348f9c49ea3c1b39f33ace3436f8fad435f24e')
  })

  it('normalizes the backend name and version from system diagnostics', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ backend: 'diffusers', version: '0.1.0', cuda_available: false }) })
    vi.stubGlobal('fetch', fetchMock)
    const system = await api.getSystem()
    expect(system.backend).toBe('diffusers')
    expect(system.version).toBe('0.1.0')
  })

  it('throws instead of returning defaults when system diagnostics fail', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: false, status: 503, text: async () => JSON.stringify({ message: 'offline' }) })
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.getSystem()).rejects.toThrow('offline')
    await expect(api.getModelStatus()).rejects.toThrow('offline')
    await expect(api.getSettings()).rejects.toThrow('offline')
  })

  it('checks backend health', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ status: 'ok' }) })
    vi.stubGlobal('fetch', fetchMock)
    await expect(checkHealth()).resolves.toBe(true)
    const failing = vi.fn().mockResolvedValue({ ok: false, status: 503, text: async () => '{}' })
    vi.stubGlobal('fetch', failing)
    await expect(checkHealth()).resolves.toBe(false)
  })

  it('retries transient failures before surfacing the error', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 503, text: async () => JSON.stringify({ message: 'offline' }) })
      .mockResolvedValueOnce({ ok: true, status: 200, text: async () => JSON.stringify({ cuda_available: true }) })
    vi.stubGlobal('fetch', fetchMock)
    await expect(fetchWithRetry(() => api.getSystem(), 2, 1)).resolves.toEqual(expect.objectContaining({ cuda_available: true }))
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('preserves explicit instrumental false in history normalization', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify([{ id: 'h1', created_at: '2026-08-14T00:00:00Z', caption: 'instrumental, no vocals', lyrics: '[Intro]\n(instrumental)', seed: 1, requested_duration: 10, actual_duration: 10, type: 'full', instrumental: false }]) })
    vi.stubGlobal('fetch', fetchMock)
    const items = await api.listHistory()
    expect(items[0].instrumental).toBe(false)
  })

  it('normalizes requested and effective memory modes in history metadata', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify([{
      id: 'h-memory',
      created_at: '2026-08-14T00:00:00Z',
      caption: 'bright pop',
      lyrics: '[Verse]\nhello',
      seed: 1,
      requested_duration: 60,
      memory_mode: 'full',
      requested_memory_mode: 'auto',
    }]) })
    vi.stubGlobal('fetch', fetchMock)
    const items = await api.listHistory()
    expect(items[0].metadata?.memory_mode).toBe('full')
    expect(items[0].metadata?.requested_memory_mode).toBe('auto')
  })

  it('normalizes restart and model reload flags from SettingsResponse', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({
      ...DEFAULT_SETTINGS,
      history_retention: 'keep_all',
      restart_required: true,
      model_reload_required: true,
      changed_fields: ['device'],
      restart_required_fields: ['host'],
      model_reload_required_fields: ['device'],
      model_source: 'hub',
    }) })
    vi.stubGlobal('fetch', fetchMock)
    const settings = await api.getSettings()
    expect(settings.restart_required).toBe(true)
    expect(settings.model_reload_required).toBe(true)
    expect(settings.changed_fields).toEqual(['device'])
    expect(settings.model_source).toBe('hub')
  })

  it('sends backend retention keys rather than display labels', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, text: async () => JSON.stringify({ ...DEFAULT_SETTINGS, history_retention: 'last_50' }) })
    vi.stubGlobal('fetch', fetchMock)
    await api.updateSettings({ ...DEFAULT_SETTINGS, history_retention: 'last_50' })
    const body = JSON.parse(fetchMock.mock.calls[0][1].body)
    expect(body.history_retention).toBe('last_50')
    expect(body).not.toHaveProperty('historyRetention')
  })

  it('omits local_path for hub loads but sends it for local snapshots', () => {
    expect(buildLoadPayload({ model_source: 'hub', model_path: 'C:\\example\\models\\MiniMax-Music3' })).toEqual(expect.objectContaining({ local_path: null }))
    expect(buildLoadPayload({ model_source: 'local', model_path: 'C:\\example\\models\\MiniMax-Music3' })).toEqual(expect.objectContaining({ local_path: 'C:\\example\\models\\MiniMax-Music3' }))
  })

  it('normalizes named SSE phase events', () => {
    const listeners: Record<string, (event: MessageEvent<string>) => void> = {}
    const close = vi.fn()
    vi.stubGlobal('EventSource', vi.fn(() => ({ addEventListener: (name: string, cb: (event: MessageEvent<string>) => void) => { listeners[name] = cb }, set onerror(_cb: () => void) {}, close })))
    const received: unknown[] = []
    const cleanup = api.subscribeJobEvents('job-1', (event) => received.push(event))
    listeners.phase(new MessageEvent('phase', { data: JSON.stringify({ phase: 'generating', elapsed_seconds: 1.4 }) }))
    expect(received).toEqual([expect.objectContaining({ phase: 'generating', elapsed_seconds: 1.4 })])
    cleanup()
    expect(close).toHaveBeenCalled()
  })
})
