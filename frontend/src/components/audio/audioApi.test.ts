import { afterEach, describe, expect, it, vi } from 'vitest'
import { audioApi, seconds, type EditTask } from './audioApi'

const task: EditTask = { operation: 'gain', source_artifact_id: 'source', start_seconds: 0, end_seconds: 2,
  output_mode: 'full', parameters: { db: -6 }, chunk_seconds: 12, overlap_seconds: .1, num_takes: 1,
  seed: null, preview: false, auto_extract_vocals: false, isolated_vocals: false }

afterEach(() => vi.unstubAllGlobals())
describe('audio workspace API', () => {
  it('sends explicit source, output scope, quality and project without filesystem paths', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response('{"id":"run"}'))
    vi.stubGlobal('fetch', fetch)
    await audioApi.submit(task, 'audio-tools.builtin', 'project')
    const [url, init] = fetch.mock.calls[0]
    expect(url).toBe('/api/audio/edits')
    expect(JSON.parse(init.body)).toEqual({ task, installation_id: 'audio-tools.builtin', project_id: 'project' })
    expect(init.method).toBe('POST')
  })
  it('preserves the uploaded file bytes and lets the browser set multipart boundary', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response('{}'))
    vi.stubGlobal('fetch', fetch)
    const file = new File(['RIFF'], 'source.wav', { type: 'audio/wav' })
    await audioApi.import(file, 'project')
    const [, init] = fetch.mock.calls[0]
    expect(init.headers).toBeUndefined()
    expect(init.body.get('file')).toBe(file)
    expect(init.body.get('project_id')).toBe('project')
  })
  it('shows the actual application validation error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      message: 'Invalid request', details: { errors: [{ msg: 'Selection cannot be split' }] },
    }), { status: 422 })))
    await expect(audioApi.plan(task)).rejects.toThrow('Selection cannot be split')
  })
  it('URL-encodes artifact IDs and preserves request cancellation', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response('{}'))
    vi.stubGlobal('fetch', fetch)
    const abort = new AbortController()
    await audioApi.asset('test/id', abort.signal)
    expect(fetch).toHaveBeenCalledWith('/api/audio/assets/test%2Fid', { signal: abort.signal })
  })
  it('uses bounded pagination and readable durations', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response('[]'))
    vi.stubGlobal('fetch', fetch)
    await audioApi.assets(-8)
    expect(fetch).toHaveBeenCalledWith('/api/audio/assets?limit=500&offset=0', undefined)
    expect(seconds(65.25)).toBe('1:05.25')
    expect(seconds(Number.NaN)).toBe('—')
  })
})
