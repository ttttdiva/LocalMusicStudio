import { expect, test, type Page, type Route } from '@playwright/test'

const project = {
  id: 'p-1', name: 'Neon Rain', description: 'release brief',
  created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z',
}
const composition = {
  id: 'c-1', project_id: 'p-1', version_number: 1, caption: 'bright synth pop', lyrics: '[Verse]\nhello',
  caption_sha256: 'cap-hash', lyrics_sha256: 'lyr-hash', references: [], creative_snapshot: { duration: 30, seed: 42 }, created_at: '2026-08-31T00:00:00Z',
}
const run = {
  id: 'run-1', project_id: 'p-1', composition_version_id: 'c-1', engine_id: 'ace-step-1.5', installation_id: 'ace.install', task_type: 'ace-step-1.5.text2music', runtime_profile_id: 'ace.profile',
  requested_payload: { caption: 'bright synth pop', duration: 30, num_takes: 2 }, effective_payload: { caption: 'bright synth pop', duration: 30, num_takes: 2, resolved_seeds: [10, 11] },
  requested_compute: { dtype: 'bfloat16' }, effective_compute: { dtype: 'bfloat16', runtime_kind: 'ace-step-1.5' }, requested_seed: 10, resolved_seed: 10, status: 'completed', timing: { duration_seconds: 2.1 }, warnings: [{ code: 'seed_adjusted', message: 'seed list resolved' }],
  provenance: { engine_id: 'ace-step-1.5', model: { model_id: 'ACE-Step/ACE-Step-v1-5' }, model_components: { lm: { pinned_revision: 'lm-pin', observed_revision: 'lm-pin' } } },
}
const takes = [
  { id: 'take-0', run_id: 'run-1', ordinal: 0, metadata: { resolved_seed: 10 }, created_at: '2026-08-31T00:00:00Z', artifacts: [{ id: 'a-0', run_id: 'run-1', take_id: 'take-0', key: 'song.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-0', size_bytes: 100, audio: { duration: 10, sample_rate: 48_000, channels: 2, bit_depth: 16, frames: 480_000 } }] },
  { id: 'take-1', run_id: 'run-1', ordinal: 1, metadata: { resolved_seed: 11 }, created_at: '2026-08-31T00:00:01Z', artifacts: [{ id: 'a-1', run_id: 'run-1', take_id: 'take-1', key: 'song-1.wav', kind: 'audio', media_type: 'audio/wav', sha256: 'hash-1', size_bytes: 101, audio: { duration: 10, sample_rate: 48_000, channels: 2, bit_depth: 16, frames: 480_000 } }] },
]
const aceTasks = [
  { id: 'ace-step-1.5.text2music', display_name: 'Text to music', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
  { id: 'ace-step-1.5.cover', display_name: 'Cover', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
  { id: 'ace-step-1.5.repaint', display_name: 'Repaint', limits: { min_duration_seconds: 10, max_duration_seconds: 600 } },
]
const discovery = {
  schema_version: 1, default_engine_id: 'minimax-music3', engines: [
    { definition: { id: 'minimax-music3', display_name: 'MiniMax Music 3', task_type: 'minimax-music3.generate', task_schema_version: 1, limits: { min_duration_seconds: 10, max_duration_seconds: 300 }, tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }] }, installation: { id: 'mini.install', engine_id: 'minimax-music3', source: 'local', usable: true, identity: { model_id: 'MiniMaxAI/MiniMax-Music3', pinned_revision: 'mini-pin', observed_revision: 'mini-pin' } }, runtime_profile: { id: 'mini.profile', engine_id: 'minimax-music3', adapter_id: 'minimax-music3.diffusers', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'auto' }, capabilities: { max_concurrency: 1, streaming: false, interruptible: false, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] }, tasks: [{ id: 'minimax-music3.generate', display_name: 'Generate', limits: { min_duration_seconds: 10, max_duration_seconds: 300 } }] },
    { definition: { id: 'ace-step-1.5', display_name: 'ACE-Step 1.5', task_type: 'ace-step-1.5.text2music', task_schema_version: 1, limits: { min_duration_seconds: 10, max_duration_seconds: 600 }, tasks: aceTasks }, installation: { id: 'ace.install', engine_id: 'ace-step-1.5', source: 'local', usable: true, identity: { model_id: 'ACE-Step/ACE-Step-v1-5', pinned_revision: 'ace-pin', observed_revision: 'ace-pin' } }, runtime_profile: { id: 'ace.profile', engine_id: 'ace-step-1.5', adapter_id: 'ace-step-1.5.native', device_family: 'cuda', device: 'cuda:0', dtype: 'bfloat16', memory_mode: 'full', execution_mode: 'subprocess', runtime_kind: 'ace-step-1.5' }, capabilities: { max_concurrency: 1, streaming: false, interruptible: true, requires_explicit_load: true, device_families: ['cuda'], output_media_types: ['audio/wav'] }, tasks: aceTasks },
  ],
}

async function json(route: Route, payload: unknown, status = 200) {
  await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(payload) })
}

/** Install a deterministic local control-plane fixture at the browser network boundary. */
async function installApiFixture(page: Page, options: {
  projects?: unknown[]; runs?: Array<typeof run>; activeRun?: Record<string, unknown>
  compositions?: unknown[]; takesByRun?: Record<string, typeof takes>
} = {}) {
  let currentSelection: Record<string, unknown> | null = null
  await page.route('**/api/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname
    const method = request.method()
    const runId = path.match(/^\/api\/runs\/([^/]+)/)?.[1] ?? ''
    if (path === '/api/health') return json(route, { status: 'ok' })
    if (path === '/api/system') return json(route, { cuda_available: true, gpu_name: 'Mock RTX', free_vram_gb: 20 })
    if (path === '/api/model/status') return json(route, { state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', model_revision: 'mini-pin', memory_mode: 'full', requested_memory_mode: 'auto', device: 'cuda:0', dtype: 'bfloat16' })
    if (path === '/api/settings') return json(route, { model_id: 'MiniMaxAI/MiniMax-Music3', model_path: '', hf_cache_path: '', device: 'cuda:0', memory_mode: 'auto', dtype: 'bfloat16', output_dir: 'outputs', history_retention: 'keep_all', model_source: 'hub', host: '127.0.0.1', port: 8000 })
    if (path === '/api/engines') return json(route, discovery)
    if (path === '/api/jobs') return json(route, [])
    if (path === '/api/history') return json(route, [])
    if (path === '/api/projects' && method === 'GET') return json(route, options.projects ?? [project])
    if (path === '/api/projects' && method === 'POST') return json(route, project, 201)
    if (path.endsWith('/compositions') && method === 'GET') return json(route, options.compositions ?? [composition])
    if (path.endsWith('/compositions') && method === 'POST') return json(route, composition, 201)
    if (path === '/api/runs' && method === 'POST') return json(route, { ...run, status: 'queued' }, 202)
    if (path === '/api/runs' && method === 'GET') return json(route, options.runs ?? [run])
    if (path.endsWith('/takes')) return json(route, options.takesByRun ? options.takesByRun[runId] ?? [] : takes)
    if (path.endsWith('/selection') && method === 'POST') {
      const body = request.postDataJSON() as Record<string, unknown>
      currentSelection = { id: 7, run_id: 'run-1', take_id: body.take_id, artifact_id: body.artifact_id ?? null, note: body.note ?? null, created_at: '2026-08-31T00:00:00Z' }
      return json(route, currentSelection)
    }
    if (path.endsWith('/selection') && method === 'GET') return currentSelection ? json(route, currentSelection) : json(route, { reason: 'no_current_selection' }, 404)
    if (path.endsWith('/lineage')) return json(route, { run_id: 'run-1', parent_run_id: null, parent_artifact_id: null, derivation_kind: null, derivation: {}, child_run_ids: [] })
    if (path.endsWith('/cancel') && method === 'POST') return json(route, { ...(options.activeRun ?? run), status: 'cancelled' })
    if (path.match(/\/api\/runs\/[^/]+$/)) return json(route, options.activeRun ?? options.runs?.find(item => item.id === runId) ?? run)
    if (path.match(/\/api\/artifacts\/[^/]+$/)) return json(route, takes[0].artifacts[0])
    return json(route, [])
  })
}

test.describe('LocalMusicStudio W6 production bundle', () => {
  test('creates a durable project and displays the immutable workspace', async ({ page }) => {
    await installApiFixture(page, { projects: [] })
    await page.goto('/')
    await page.getByRole('button', { name: /Projects/ }).click()
    await expect(page.getByRole('heading', { name: 'Projects & Takes' })).toBeVisible()
    await page.getByLabel('New project name').fill('Neon Rain')
    await page.getByLabel(/Description/).fill('release brief')
    await page.getByRole('button', { name: 'Create project' }).click()
    await expect(page.getByRole('heading', { name: 'Neon Rain' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Composition versions' })).toBeVisible()
    await expect(page.getByRole('heading', { name: 'Runs' })).toBeVisible()
  })

  test('scopes ACE task controls and validates a repaint range before submit', async ({ page }) => {
    await installApiFixture(page, { projects: [project], runs: [run] })
    await page.goto('/?view=studio&project=p-1&run=run-1')
    await expect(page.getByLabel('Engine', { exact: true })).toBeVisible()
    await page.getByLabel('Engine', { exact: true }).selectOption('ace-step-1.5')
    await page.getByLabel('Task', { exact: true }).selectOption('ace-step-1.5.repaint')
    await expect(page.getByLabel('Repaint start (sec)', { exact: true })).toBeVisible()
    const sourceTake = page.locator('#ace-source-take')
    await expect(sourceTake).toBeVisible()
    await sourceTake.selectOption('a-0')
    await page.getByLabel('Repaint start (sec)', { exact: true }).fill('5')
    await page.getByLabel('Repaint end (sec)', { exact: true }).fill('2')
    await expect(page.getByRole('button', { name: /Render full song/ })).toBeDisabled()
    await expect(page.getByRole('alert')).toContainText('Repaint range must satisfy')
  })

  for (const engineId of ['minimax-music3', 'ace-step-1.5']) {
    test(`browsing past versions preserves the ${engineId} draft`, async ({ page }) => {
      const historical = { ...composition, caption: 'Archived brief', lyrics: '[Verse]\nArchived lyrics',
        creative_snapshot: { ...composition.creative_snapshot, engine_id: engineId } }
      const latest = { ...historical, id: 'c-2', version_number: 2, caption: 'Newer brief' }
      await installApiFixture(page, { compositions: [latest, historical] })
      await page.goto('/?view=studio&project=p-1')
      const engine = page.getByLabel('Engine', { exact: true })
      await engine.selectOption(engineId)
      const caption = page.getByLabel('Caption prompt')
      const lyrics = page.getByLabel('Lyrics editor')
      await caption.fill('Unsaved brief')
      await lyrics.fill('[Verse]\nUnsaved lyrics')
      await page.locator('#seed').fill('112')

      await page.getByRole('button', { name: /^Projects/ }).click()
      await page.locator('.composition-item').filter({ hasText: 'Archived brief' }).click()
      await expect(page).toHaveURL(/composition=c-1/)
      await page.getByRole('button', { name: 'Studio', exact: true }).click()
      await expect(caption).toHaveValue('Unsaved brief')
      await expect(lyrics).toHaveValue('[Verse]\nUnsaved lyrics')
      await expect(page.locator('#seed')).toHaveValue('112')

      await page.getByRole('button', { name: /^Projects/ }).click()
      await page.getByText('View v1 caption and lyrics', { exact: true }).click()
      await expect(page.getByText('Archived lyrics', { exact: false })).toBeVisible()
      await page.getByRole('button', { name: 'Restore v1 to Studio' }).click()
      await expect(caption).toHaveValue('Archived brief')
      await expect(lyrics).toHaveValue('[Verse]\nArchived lyrics')
      await expect(page.locator('#seed')).toHaveValue('42')
    })
  }

  test('rendering uses the version matching the draft regardless of the version being viewed', async ({ page }) => {
    const current = { ...composition, id: 'c-2', version_number: 2, creative_snapshot: {
      caption_mode: 'simple', instrumental: false, duration: 30, seed: 42,
      engine_id: 'minimax-music3', task_id: 'minimax-music3.generate',
    } }
    await installApiFixture(page, { compositions: [current, { ...composition, caption: 'Archived brief' }] })
    await page.goto('/?view=studio&project=p-1')
    await page.getByLabel('Caption prompt').fill(current.caption)
    await page.getByLabel('Lyrics editor').fill(current.lyrics)
    await page.locator('#seed').fill('42')
    await page.locator('#duration').selectOption('30')
    const projects = page.getByRole('button', { name: /^Projects/ })
    await projects.click()
    await page.locator('.composition-item').filter({ hasText: 'Archived brief' }).click()
    await expect(page).toHaveURL(/composition=c-1/)
    await page.getByRole('button', { name: 'Studio', exact: true }).click()

    const submitted = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/api/runs'))
    await page.getByRole('button', { name: /Render full song/ }).click()
    expect((await submitted).postDataJSON()).toMatchObject({
      composition_version_id: current.id,
      task: { caption: current.caption, lyrics: current.lyrics, seed: 42, duration: 30 },
    })
  })

  for (const task of ['cover', 'repaint']) {
    test(`ACE ${task} submits the source shown after opening another Run`, async ({ page }) => {
      const runB = { ...run, id: 'run-2', requested_seed: 21, resolved_seed: 21 }
      const takeB = { ...takes[0], id: 'take-b', run_id: runB.id, artifacts: [
        { ...takes[0].artifacts[0], id: 'b-0', take_id: 'take-b', run_id: runB.id, key: 'second-run.wav' },
        { ...takes[0].artifacts[0], id: 'b-mp3', take_id: 'take-b', run_id: runB.id, key: 'ineligible.mp3', media_type: 'audio/mpeg' },
      ] }
      await installApiFixture(page, { runs: [run, runB], takesByRun: { [run.id]: takes, [runB.id]: [takeB] } })
      await page.goto('/?view=projects&project=p-1')
      const operation = task === 'cover' ? 'Cover' : 'Repaint'
      await page.locator('.take-card').first().getByRole('button', { name: `Use for ${operation}` }).click()
      const source = page.getByLabel('Source Take', { exact: true })
      await expect(source).toHaveValue('a-0')

      await page.getByRole('button', { name: /^Projects/ }).click()
      await page.locator('.run-item').filter({ hasText: 'Seed 21' }).click()
      await expect(page.locator('.take-card')).toContainText('second-run.wav')
      await page.getByRole('button', { name: 'Studio', exact: true }).click()
      await expect(source).toBeVisible()
      await expect(source.locator('option[value="b-0"]')).toHaveCount(1)

      const displayedArtifactId = await source.inputValue()
      const unsupportedOptions = await source.locator('option[value="b-mp3"]').count()
      const submitted = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/api/runs'))
      await page.getByRole('button', { name: /Render full song/ }).click()
      expect((await submitted).postDataJSON()).toMatchObject({
        task_id: `ace-step-1.5.${task}`, task: { source_artifact_id: displayedArtifactId },
      })
      expect(displayedArtifactId).toBe('a-0')
      expect(unsupportedOptions).toBe(0)
    })
  }

  test('compares two Takes, persists selection through reload, and exposes evidence', async ({ page }) => {
    await installApiFixture(page, { projects: [project], runs: [run] })
    await page.goto('/?view=projects&project=p-1&run=run-1')
    await expect(page.getByRole('heading', { name: 'Projects & Takes' })).toBeVisible()
    await expect(page.locator('.take-card')).toHaveCount(2)
    await expect(page.getByText('Provenance')).toBeVisible()
    await expect(page.getByText('Warnings (1)')).toBeVisible()
    await expect(page.getByText('Lineage')).toBeVisible()
    const takeTwo = page.locator('.take-card').nth(1)
    await takeTwo.getByRole('button', { name: 'Select take' }).click()
    await expect(takeTwo.getByRole('button', { name: 'Selected' })).toBeVisible()
    await expect(page).toHaveURL(/take=take-1/)
    await page.reload()
    await expect(page.locator('.take-card').nth(1).getByRole('button', { name: 'Selected' })).toBeVisible()
  })

  test('keeps cancellation and failure states truthful at a mobile viewport', async ({ page }) => {
    const generating = { ...run, status: 'generating', error: null }
    await installApiFixture(page, { projects: [project], runs: [generating], activeRun: generating })
    await page.setViewportSize({ width: 390, height: 844 })
    await page.goto('/?view=projects&project=p-1&run=run-1')
    await expect(page.getByRole('button', { name: 'Cancel run' })).toBeVisible()
    await page.getByRole('button', { name: 'Cancel run' }).click()
    await expect(page.getByText('Run cancelled.')).toBeVisible()
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(410)
  })
})
