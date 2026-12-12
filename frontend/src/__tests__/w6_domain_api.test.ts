import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api'

/**
 * W6 wire-contract tests intentionally exercise the typed domain API rather
 * than React implementation details.  The API is the boundary that keeps
 * project/composition/run/take state reproducible across reloads and lets the
 * UI remain agnostic to which engine is selected.
 */

function response(payload: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    text: async () => JSON.stringify(payload),
  } as Response
}

function jsonBody(call: ReturnType<typeof vi.fn>, index = 0): Record<string, unknown> {
  return JSON.parse(String(call.mock.calls[index]?.[1]?.body ?? '{}')) as Record<string, unknown>
}

beforeEach(() => {
  vi.restoreAllMocks()
})

describe('W6 project and immutable composition API', () => {
  it('creates and lists projects with bounded pagination', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ id: 'p-1', name: 'Neon Rain', description: 'demo', created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z' }))
      .mockResolvedValueOnce(response([{ id: 'p-1', name: 'Neon Rain', created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z' }]))
    vi.stubGlobal('fetch', fetchMock)

    const created = await api.createProject({ name: 'Neon Rain', description: 'demo' })
    expect(created.id).toBe('p-1')
    expect(fetchMock.mock.calls[0][0]).toBe('/api/projects')
    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({ method: 'POST' }))
    expect(jsonBody(fetchMock)).toEqual({ name: 'Neon Rain', description: 'demo' })

    await api.getProjects(0)
    expect(fetchMock.mock.calls[1][0]).toBe('/api/projects?limit=1')
  })

  it('creates a composition version without silently dropping references or creative snapshot', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      id: 'c-2', project_id: 'p-1', version_number: 2,
      caption: 'bright synth pop', lyrics: '[Verse]\nhello',
      caption_sha256: 'cap-hash', lyrics_sha256: 'lyr-hash',
      references: [{ artifact_id: 'a-1', role: 'texture' }],
      creative_snapshot: { duration: 30, seed: 42, instrumental: false },
      created_at: '2026-08-31T00:00:00Z',
    }))
    vi.stubGlobal('fetch', fetchMock)

    const result = await api.createComposition('p/1', {
      caption: 'bright synth pop',
      lyrics: '[Verse]\nhello',
      references: [{ artifact_id: 'a-1', role: 'texture' }],
      creative_snapshot: { duration: 30, seed: 42, instrumental: false },
    })
    expect(result.version_number).toBe(2)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/projects/p%2F1/compositions')
    expect(jsonBody(fetchMock)).toEqual({
      caption: 'bright synth pop',
      lyrics: '[Verse]\nhello',
      references: [{ artifact_id: 'a-1', role: 'texture' }],
      creative_snapshot: { duration: 30, seed: 42, instrumental: false },
    })
  })
})

describe('W6 engine/task isolation and reproducible run submission', () => {
  it('keeps task, installation, and runtime-profile catalogs scoped to each engine', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      schema_version: 1,
      default_engine_id: 'minimax-music3',
      engines: [
        {
          definition: {
            id: 'minimax-music3', display_name: 'MiniMax Music 3', task_type: 'minimax-music3.generate', task_schema_version: 1,
            tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10 } }],
            limits: { min_duration_seconds: 10, max_duration_seconds: 300 },
          },
          installation: { id: 'mini.install', engine_id: 'minimax-music3', source: 'local', identity: { model_id: 'MiniMaxAI/MiniMax-Music3' } },
          runtime_profile: { id: 'mini.profile', engine_id: 'minimax-music3', adapter_id: 'mini', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'auto' },
          capabilities: { max_concurrency: 1, streaming: false, interruptible: false, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
          tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10 } }],
          installations: [{ id: 'mini.install', engine_id: 'minimax-music3', source: 'local', identity: { model_id: 'MiniMaxAI/MiniMax-Music3' } }],
          runtime_profiles: [{ id: 'mini.profile', engine_id: 'minimax-music3', adapter_id: 'mini', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'auto' }],
        },
        {
          definition: {
            id: 'ace-step-1.5', display_name: 'ACE-Step 1.5', task_type: 'ace-step-1.5.text2music', task_schema_version: 1,
            tasks: [{ id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10 } }],
            limits: { min_duration_seconds: 10, max_duration_seconds: 600 },
          },
          installation: { id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', identity: { model_id: 'ACE-Step/ACE-Step-v1-5' } },
          runtime_profile: { id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full' },
          capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
          tasks: [{ id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10 } }],
          installations: [{ id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', identity: { model_id: 'ACE-Step/ACE-Step-v1-5' } }],
          runtime_profiles: [{ id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full' }],
        },
      ],
    }))
    vi.stubGlobal('fetch', fetchMock)
    const discovery = await api.getEngineDiscovery()
    expect(discovery.engines).toHaveLength(2)
    const mini = discovery.engines.find((item) => item.definition.id === 'minimax-music3')!
    const ace = discovery.engines.find((item) => item.definition.id === 'ace-step-1.5')!
    expect(mini.tasks?.map((task) => task.id)).toEqual(['minimax-music3.generate'])
    expect(ace.tasks?.map((task) => task.id)).toEqual(['ace-step-1.5.text2music'])
    expect(ace.installations?.[0].engine_id).toBe('ace-step-1.5')
    expect(ace.runtime_profiles?.[0].memory_mode).toBe('full')
    expect(ace.capabilities.interruptible).toBe(true)
  })

  it('loads engine tasks through the engine-scoped endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      engine_id: 'ace-step-1.5',
      tasks: [
        { id: 'ace-step-1.5.text2music', display_name: 'Text to music', task_schema_version: 1, limits: { min_duration_seconds: 10 } },
        { id: 'ace-step-1.5.cover', display_name: 'Cover', task_schema_version: 1, limits: { min_duration_seconds: 10 }, input_schema: { source_artifact_id: { type: 'string' } } },
        { id: 'ace-step-1.5.repaint', display_name: 'Repaint', task_schema_version: 1, limits: { min_duration_seconds: 10 }, input_schema: { source_artifact_id: { type: 'string' } } },
      ],
    }))
    vi.stubGlobal('fetch', fetchMock)
    const result = await api.getEngineTasks('ace/step')
    expect(fetchMock.mock.calls[0][0]).toBe('/api/engines/ace%2Fstep/tasks')
    expect(result.engine_id).toBe('ace-step-1.5')
    expect(result.tasks.map((task) => task.id)).toEqual([
      'ace-step-1.5.text2music', 'ace-step-1.5.cover', 'ace-step-1.5.repaint',
    ])
    expect(result.tasks[1].input_schema).toEqual({ source_artifact_id: { type: 'string' } })
  })

  it('submits an engine/task/profile selection without legacy MiniMax-only fields', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      id: 'run-1', project_id: 'p-1', composition_version_id: 'c-1',
      engine_id: 'ace-step-1.5', installation_id: 'ace.installation',
      task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace-step-1.5.cuda-bfloat16',
      requested_payload: { caption: 'j-pop', duration: 30, num_takes: 2 },
      requested_compute: { dtype: 'bfloat16' }, status: 'queued', timing: {}, warnings: [],
    }))
    vi.stubGlobal('fetch', fetchMock)
    const result = await api.submitRun({
      project_id: 'p-1', composition_version_id: 'c-1',
      engine_id: 'ace-step-1.5', installation_id: 'ace.installation',
      task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace-step-1.5.cuda-bfloat16',
      task: { caption: 'j-pop', duration: 30, num_takes: 2, seed: 123 },
      runtime: { profile_id: 'ace-step-1.5.cuda-bfloat16', requested_memory_mode: 'full' },
    })
    expect(result.engine_id).toBe('ace-step-1.5')
    const body = jsonBody(fetchMock)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/runs')
    expect(body.engine_id).toBe('ace-step-1.5')
    expect(body.task_type).toBe('ace-step-1.5.text2music')
    expect(body.task_id).toBe('ace-step-1.5.text2music')
    expect(body.runtime_profile_id).toBe('ace-step-1.5.cuda-bfloat16')
    expect(body.task).toEqual({ caption: 'j-pop', duration: 30, num_takes: 2, seed: 123 })
    expect(body).not.toHaveProperty('preview')
    expect(body).not.toHaveProperty('caption_mode')
  })

  it('keeps derived cover/repaint lineage and reference artifact IDs in the run payload', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      id: 'run-derived', engine_id: 'ace-step-1.5', installation_id: 'ace.installation',
      task_type: 'ace-step-1.5.repaint', runtime_profile_id: 'ace-step-1.5.cuda-bfloat16',
      requested_payload: {}, requested_compute: {}, status: 'queued', timing: {}, warnings: [],
      derivation: { parent_run_id: 'run-1', parent_artifact_id: 'a-1', kind: 'repaint', parameters: { start_seconds: 2, end_seconds: 5 } },
    }))
    vi.stubGlobal('fetch', fetchMock)
    await api.submitRun({
      project_id: 'p-1', composition_version_id: 'c-1', engine_id: 'ace-step-1.5',
      task_type: 'ace-step-1.5.repaint', task: { source_artifact_id: 'a-1', repaint_start_seconds: 2, repaint_end_seconds: 5 },
      derivation: { parent_run_id: 'run-1', parent_artifact_id: 'a-1', kind: 'repaint', parameters: { start_seconds: 2, end_seconds: 5 } },
    })
    const body = jsonBody(fetchMock)
    expect(body.task).toEqual(expect.objectContaining({ source_artifact_id: 'a-1', repaint_start_seconds: 2, repaint_end_seconds: 5 }))
    expect(body.derivation).toEqual(expect.objectContaining({ parent_run_id: 'run-1', parent_artifact_id: 'a-1', kind: 'repaint' }))
  })
})

describe('W6 multi-take selection, reload, lineage, and failure state APIs', () => {
  it('normalizes a multi-take response and preserves per-artifact hashes/download URLs', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response([
      {
        id: 'take-0', run_id: 'run-1', ordinal: 0, metadata: { resolved_seed: 10 }, created_at: '2026-08-31T00:00:00Z',
        artifacts: [{ id: 'a-0', run_id: 'run-1', take_id: 'take-0', key: 'song.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-0', size_bytes: 100 }],
      },
      {
        id: 'take-1', run_id: 'run-1', ordinal: 1, metadata: { resolved_seed: 11 }, created_at: '2026-08-31T00:00:01Z',
        artifacts: [{ id: 'a-1', run_id: 'run-1', take_id: 'take-1', key: 'song-1.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-1', size_bytes: 101 }],
      },
    ]))
    vi.stubGlobal('fetch', fetchMock)
    const takes = await api.listTakes('run/1')
    expect(fetchMock.mock.calls[0][0]).toBe('/api/runs/run%2F1/takes')
    expect(takes).toHaveLength(2)
    expect(takes[1].ordinal).toBe(1)
    expect(takes[1].metadata.resolved_seed).toBe(11)
    expect(takes[1].artifacts[0].sha256).toBe('hash-1')
    expect(takes[1].artifacts[0].download_url).toBe('/api/artifacts/a-1/download')
  })

  it('selects a take, reads selection after reload, and treats a missing selection as null', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ id: 7, run_id: 'run-1', take_id: 'take-1', artifact_id: 'a-1', note: 'winner', created_at: '2026-08-31T00:00:00Z' }))
      .mockResolvedValueOnce(response({ id: 7, run_id: 'run-1', take_id: 'take-1', artifact_id: 'a-1', note: 'winner', created_at: '2026-08-31T00:00:00Z' }))
      .mockResolvedValueOnce(response({ code: 'not_found', reason: 'no_current_selection' }, 404))
    vi.stubGlobal('fetch', fetchMock)

    await api.selectTake('run-1', { take_id: 'take-1', artifact_id: 'a-1', note: 'winner' })
    expect(fetchMock.mock.calls[0][0]).toBe('/api/runs/run-1/selection')
    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({ method: 'POST' }))
    expect(jsonBody(fetchMock)).toEqual({ take_id: 'take-1', artifact_id: 'a-1', note: 'winner' })
    expect((await api.currentSelection('run-1'))?.take_id).toBe('take-1')
    expect(await api.currentSelection('run-2')).toBeNull()
  })

  it('surfaces warning/provenance/effective payload fields instead of flattening them away', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      id: 'run-1', engine_id: 'ace-step-1.5', installation_id: 'ace.installation',
      task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace-step-1.5.cuda-bfloat16',
      requested_payload: { duration: 30, num_takes: 2 }, effective_payload: { duration: 30, num_takes: 2, resolved_seeds: [10, 11] },
      requested_compute: { dtype: 'bfloat16' }, effective_compute: { dtype: 'bfloat16', torch: '2.11.0+cu128' },
      status: 'completed', timing: { generation_seconds: 2.1 }, warnings: [{ code: 'seed_adjusted', message: 'seed list resolved' }],
      provenance: { engine_id: 'ace-step-1.5', model: { model_id: 'ACE-Step/ACE-Step-v1-5' }, model_components: { lm: { pinned_revision: 'abc', observed_revision: 'abc' } } },
    }))
    vi.stubGlobal('fetch', fetchMock)
    const run = await api.getRun('run-1')
    expect(run.effective_payload?.resolved_seeds).toEqual([10, 11])
    expect(run.effective_compute?.torch).toBe('2.11.0+cu128')
    expect(run.warnings).toEqual([{ code: 'seed_adjusted', message: 'seed list resolved' }])
    expect(run.provenance).toEqual(expect.objectContaining({ engine_id: 'ace-step-1.5' }))
  })

  it('uses encoded run paths for events/lineage/cancel and returns artifact download URL', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response([{ id: 1, run_id: 'run/1', sequence_number: 1, status: 'completed', phase: 'saving', elapsed_seconds: 2, data: { take_count: 2 }, created_at: '2026-08-31T00:00:00Z' }]))
      .mockResolvedValueOnce(response({ run_id: 'run/1', parent_run_id: 'parent/1', parent_artifact_id: 'a/1', derivation_kind: 'cover', derivation: {}, child_run_ids: [] }))
      .mockResolvedValueOnce(response({ id: 'run/1', engine_id: 'ace-step-1.5', installation_id: 'ace.installation', task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace-step-1.5.cuda-bfloat16', requested_payload: {}, requested_compute: {}, status: 'cancelled', timing: {}, warnings: [] }))
      .mockResolvedValueOnce(response({ id: 'a/1', run_id: 'run/1', take_id: 'take-0', key: 'song.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash', size_bytes: 1 }))
    vi.stubGlobal('fetch', fetchMock)

    const events = await api.listRunEvents('run/1')
    const lineage = await api.getRunLineage('run/1')
    const cancelled = await api.cancelRun('run/1')
    const artifact = await api.getArtifact('a/1')
    expect(events[0].data).toEqual({ take_count: 2 })
    expect(lineage.parent_run_id).toBe('parent/1')
    expect(cancelled.status).toBe('cancelled')
    expect(artifact.sha256).toBe('hash')
    expect(api.artifactDownloadUrl('a/1')).toBe('/api/artifacts/a%2F1/download')
    expect(fetchMock.mock.calls.map((call) => call[0])).toEqual([
      '/api/runs/run%2F1/events', '/api/runs/run%2F1/lineage', '/api/runs/run%2F1/cancel', '/api/artifacts/a%2F1',
    ])
  })
})
