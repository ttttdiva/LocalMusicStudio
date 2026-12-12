import type { Page, Route } from '@playwright/test'

export const helpQaProject = {
  id: 'p-1', name: 'Neon Rain', description: 'release brief',
  created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z',
}

export const helpQaComposition = {
  id: 'c-1', project_id: 'p-1', version_number: 1, caption: 'bright synth pop', lyrics: '[Verse]\nhello world',
  caption_sha256: 'cap-hash', lyrics_sha256: 'lyr-hash', references: [], creative_snapshot: { duration: 30, seed: 42 }, created_at: '2026-08-31T00:00:00Z',
}

const aceTasks = [
  { id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
]

const yue2Tasks = [{ id: 'yue2.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }]

export const helpQaDiscovery = {
  schema_version: 1,
  default_engine_id: 'minimax-music3',
  engines: [
    {
      definition: {
        id: 'minimax-music3', display_name: 'MiniMax Music 3', task_type: 'minimax-music3.generate', task_schema_version: 1,
        limits: { min_duration_seconds: 10, max_duration_seconds: 300 },
        tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }],
      },
      installation: { id: 'mini.install', engine_id: 'minimax-music3', source: 'local', usable: true, identity: { model_id: 'MiniMaxAI/MiniMax-Music3', pinned_revision: 'mini-pin', observed_revision: 'mini-pin' } },
      runtime_profile: { id: 'mini.profile', engine_id: 'minimax-music3', adapter_id: 'minimax-music3.diffusers', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'auto' },
      capabilities: { max_concurrency: 1, streaming: false, interruptible: false, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
      tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }],
    },
    {
      definition: {
        id: 'yue2', display_name: 'YuE2', task_type: 'yue2.generate', task_schema_version: 1,
        limits: { min_duration_seconds: 10, max_duration_seconds: 300 }, tasks: yue2Tasks,
      },
      installation: { id: 'yue2.install', engine_id: 'yue2', source: 'local', usable: true, identity: { model_id: 'YuE2/mock', pinned_revision: 'yue-pin', observed_revision: 'yue-pin' } },
      runtime_profile: { id: 'yue2.profile', engine_id: 'yue2', adapter_id: 'yue2.native', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full' },
      capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: false, device_families: ['cuda'], output_media_types: ['audio/wav'] },
      tasks: yue2Tasks,
    },
    {
      definition: { id: 'ace-step-1.5', display_name: 'ACE-Step 1.5', task_type: 'ace-step-1.5.text2music', task_schema_version: 1, limits: { min_duration_seconds: 10, max_duration_seconds: 600 }, tasks: aceTasks },
      installation: { id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', usable: true, identity: { model_id: 'ACE-Step/ACE-Step-v1-5', pinned_revision: 'ace-pin', observed_revision: 'ace-pin' } },
      runtime_profile: { id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace-step-1.5.native', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full', execution_mode: 'subprocess', runtime_kind: 'ace-step-1.5' },
      capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] },
      tasks: aceTasks,
    },
  ],
}

export const helpQaAudioAsset = {
  id: 'asset-1', name: 'Mock clip.wav', take_index: 0, key: 'audio.primary', run_id: 'import-1', take_id: 'take-1', history_id: 'hist-1',
  engine_id: 'audio-import', operation: null, project_id: 'p-1', parent_artifact_id: null, url: '/api/artifacts/asset-1/download',
  sha256: 'b'.repeat(64), size_bytes: 96000, created_at: '2026-09-01T00:00:00Z', note: 'fixture', favorite: false, archived: false,
  original_available: true, regions: [], warnings: [],
  audio: { sample_rate: 48000, channels: 1, duration: 12, subtype: 'PCM_16', bit_depth: 16, frames: 576000 },
}

const waveform = {
  peaks: Array.from({ length: 64 }, () => [[-0.3, 0.3]]),
  duration: 12, sample_rate: 48000, channels: 1, peak_dbfs: -6, rms_dbfs: -12, clipping_ratio: 0,
}

const compositionDraft = {
  caption: 'pop sketch', lyrics: '[Verse]\ntest line', seed: 42,
  melody: { bpm: 120, notes: [{ id: 'note-fixture-1', pitch: 60, start: 0, duration: 1, voice: 'Vocal' as const }] },
  use_melody: false, reference: null, cot: 'melody' as const, cfg_scale: 1, max_tokens: 6000, run_ids: [] as string[],
}

const labCandidates = [
  { id: 'lab-cand-1', kind: 'engine', label: 'Candidate A', engine_id: 'minimax-music3', runtime_profile_id: 'mini.profile', run_id: 'run-1', artifact_id: 'a-0' },
  { id: 'lab-cand-2', kind: 'engine', label: 'Candidate B', engine_id: 'minimax-music3', runtime_profile_id: 'mini.profile', run_id: 'run-1', artifact_id: 'a-1' },
]

export const helpQaHistory = [
  {
    id: 'hist-qa-1',
    created_at: '2026-09-01T12:00:00Z',
    caption: 'Bright synth pop with wide chorus and punchy drums.',
    lyrics: '[Verse]\nMock lyrics for QA',
    seed: 831001,
    requested_duration: 30,
    actual_duration: 29.8,
    type: 'full',
    instrumental: false,
    schema_version: 1,
    audio_url: '/api/history/hist-qa-1/audio',
  },
]

export const helpQaEmptyHistory: typeof helpQaHistory = []

async function json(route: Route, payload: unknown, status = 200) {
  await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(payload) })
}

/** Deterministic API boundary for help popover QA (no generation or user-data mutation). */
export async function installHelpQaFixture(page: Page, options: { history?: typeof helpQaHistory } = {}) {
  const history = options.history ?? helpQaHistory
  let workspaceDraft = {
    sourceId: helpQaAudioAsset.id, operationId: 'denoise', parameters: {}, start: 0, end: 12,
    outputMode: 'clip' as const, quality: 'auk.base', target: 5, seed: '', numTakes: 1, chunk: 12, overlap: 0.1,
  }

  await page.route('**/api/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const pathName = url.pathname
    const method = request.method()

    if (pathName === '/api/health') return json(route, { status: 'ok' })
    if (pathName === '/api/system') return json(route, { cuda_available: true, gpu_name: 'Mock RTX', free_vram_gb: 20 })
    if (pathName === '/api/model/status') return json(route, { state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', memory_mode: 'full', requested_memory_mode: 'auto', device: 'cuda:0', dtype: 'bfloat16' })
    if (pathName === '/api/settings') return json(route, { model_id: 'MiniMaxAI/MiniMax-Music3', model_path: '', hf_cache_path: '', device: 'cuda:0', memory_mode: 'auto', dtype: 'bfloat16', output_dir: 'outputs', history_retention: 'keep_all', model_source: 'hub', host: '127.0.0.1', port: 8000 })
    if (pathName === '/api/engines') return json(route, helpQaDiscovery)
    if (pathName === '/api/jobs') return json(route, [])
    if (pathName === '/api/history' && method === 'GET') return json(route, history)
    if (pathName.startsWith('/api/history/') && method === 'DELETE') return json(route, { ok: true })
    if (pathName === '/api/projects' && method === 'GET') return json(route, [helpQaProject])
    if (pathName === '/api/projects' && method === 'POST') return json(route, helpQaProject, 201)
    if (pathName.endsWith('/compositions') && method === 'GET') return json(route, [helpQaComposition])
    if (pathName === '/api/runs' && method === 'GET') return json(route, [])
    if (pathName.match(/\/api\/runs\/[^/]+$/)) return json(route, { id: 'run-mock', status: 'completed', engine_id: 'yue2', project_id: 'p-1' })
    if (pathName.endsWith('/events')) return json(route, [])
    if (pathName.endsWith('/takes')) return json(route, [])

    if (pathName === '/api/runtime/status') {
      return json(route, {
        profiles: [{ profile_id: 'mini.profile', engine_id: 'minimax-music3', execution_mode: 'in_process', available: true, status: { state: 'ready_loaded', message: 'Loaded', error: null } }],
        instances: [],
      })
    }
    if (pathName === '/api/runtime/instances') return json(route, { instances: [] })

    if (pathName === '/api/audio/setup') return json(route, { worker_python_present: true, models: [{ id: 'auk.base', enabled: true, files_present: true, missing: [] }], note: 'mock', setup_command: 'mock-setup', download_command: 'mock-dl' })
    if (pathName === '/api/audio/diagnostics') return json(route, { ready: true, issues: [] })
    if (pathName === '/api/audio/operations') {
      return json(route, {
        operations: [
          { id: 'gain', label: 'ゲイン', group: '基本', engine_id: 'audio-tools', chunkable: true, description: '', fields: [{ name: 'db', label: 'dB', kind: 'number', default: 0 }] },
          { id: 'denoise', label: 'ノイズ除去', group: 'AI', engine_id: 'auk', chunkable: true, description: '', fields: [] },
        ],
      })
    }
    if (pathName === '/api/audio/assets' && method === 'GET') return json(route, [helpQaAudioAsset])
    if (pathName.startsWith('/api/audio/assets/') && pathName.endsWith('/waveform')) return json(route, waveform)
    if (pathName.startsWith('/api/audio/assets/')) return json(route, helpQaAudioAsset)
    if (pathName === '/api/audio/workspace' && method === 'GET') return json(route, workspaceDraft)
    if (pathName === '/api/audio/workspace' && method === 'PUT') {
      workspaceDraft = { ...workspaceDraft, ...request.postDataJSON() }
      return json(route, workspaceDraft)
    }
    if (pathName === '/api/audio/plan' && method === 'POST') {
      return json(route, {
        operation: 'denoise', engine_id: 'auk', start_seconds: 0, end_seconds: 12, selected_seconds: 12,
        target_seconds: 12, output_seconds: 12, output_mode: 'clip', instruction: 'mock', warnings: [], calls_per_take: 1, chunks: [],
      })
    }
    if (pathName === '/api/audio/edits' && method === 'POST') return json(route, { id: 'edit-run-1', status: 'queued', task_type: 'auk.edit' }, 202)

    if (pathName.startsWith('/api/composition/draft')) {
      if (method === 'PUT') return json(route, request.postDataJSON())
      return json(route, compositionDraft)
    }
    if (pathName === '/api/composition/score' && method === 'POST') {
      const body = request.postDataJSON() as typeof compositionDraft.melody
      return json(route, { abc: 'X:1\nT:Mock\n', melody: body })
    }
    if (pathName.startsWith('/api/composition/generate') || pathName.startsWith('/api/composition/transcribe')) {
      return json(route, { id: 'yue-run-1', status: 'queued', engine_id: 'yue2', project_id: helpQaProject.id, created_at: '2026-09-01T00:00:00Z', requested_payload: {}, effective_payload: {} }, 202)
    }

    if (pathName === '/api/lab/candidates') return json(route, { candidates: labCandidates })
    if (pathName === '/api/lab/comparisons' && method === 'GET') return json(route, { comparisons: [] })
    if (pathName === '/api/lab/comparisons' && method === 'POST') return json(route, { id: 'cmp-1', title: 'Mock comparison', kind: 'engine', items: [] }, 201)

    await json(route, {})
  })
}
