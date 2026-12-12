import { expect, test, type APIRequestContext, type Page } from '@playwright/test'
import path from 'node:path'

async function waitForRun(request: APIRequestContext, id: string): Promise<Record<string, any>> {
  for (let attempt = 0; attempt < 80; attempt += 1) {
    const response = await request.get(`/api/runs/${encodeURIComponent(id)}`)
    const run = await response.json() as Record<string, any>
    if (run.status === 'completed') return run
    if (run.status === 'failed' || run.status === 'cancelled') throw new Error(`run ${id} ended ${run.status}: ${JSON.stringify(run.error)}`)
    await new Promise((resolve) => setTimeout(resolve, 250))
  }
  throw new Error(`run ${id} did not complete in time`)
}

async function postRun(request: APIRequestContext, payload: Record<string, any>): Promise<Record<string, any>> {
  const response = await request.post('/api/runs', { data: payload })
  expect(response.ok(), await response.text()).toBeTruthy()
  const queued = await response.json() as Record<string, any>
  return waitForRun(request, String(queued.id))
}

async function selectCandidate(page: Page, engine: string): Promise<void> {
  const card = page.locator('.lab-candidate').filter({ hasText: engine }).first()
  await expect(card).toBeVisible()
  await card.locator('input[type="checkbox"]').check()
}

test.describe('LocalMusicStudio W7 durable Model Lab', () => {
  test('@real imports PEFT-LoRA, compares managed audio, reviews, adopts, and rehydrates', async ({ page, request }) => {
    test.skip(process.env.E2E_REAL !== '1', 'Run with E2E_REAL=1 to launch the real FastAPI/reference-worker server')

    const suffix = Date.now()
    const discoveryResponse = await request.get('/api/engines')
    expect(discoveryResponse.ok()).toBeTruthy()
    const discovery = await discoveryResponse.json() as { engines: Array<{ definition: { id: string }; installation: { id: string }; runtime_profile: { id: string } }> }
    const engine = (id: string) => discovery.engines.find((entry) => entry.definition.id === id)!
    const mini = engine('minimax-music3')
    const ace = engine('ace-step-1.5')

    const projectResponse = await request.post('/api/projects', { data: { name: `W7 Lab ${suffix}`, description: 'durable Model Lab acceptance' } })
    expect(projectResponse.ok()).toBeTruthy()
    const project = await projectResponse.json() as { id: string }
    const compositionResponse = await request.post(`/api/projects/${project.id}/compositions`, { data: { caption: 'bright controlled synth pop', lyrics: '[Verse]\nhello lab', creative_snapshot: { seed: 7 } } })
    expect(compositionResponse.ok()).toBeTruthy()
    const composition = await compositionResponse.json() as { id: string }

    const common = { project_id: project.id, composition_version_id: composition.id }
    const miniRun = await postRun(request, {
      ...common,
      engine_id: 'minimax-music3',
      installation_id: mini.installation.id,
      task_type: 'minimax-music3.generate',
      task_id: 'minimax-music3.generate',
      runtime_profile_id: mini.runtime_profile.id,
      runtime: { profile_id: mini.runtime_profile.id },
      task: { caption: 'bright controlled synth pop', lyrics: '[Verse]\nhello lab', duration: 10, seed: 7, instrumental: false, type: 'full' },
    })
    const aceBaseRun = await postRun(request, {
      ...common,
      engine_id: 'ace-step-1.5',
      installation_id: ace.installation.id,
      task_type: 'ace-step-1.5.text2music',
      task_id: 'ace-step-1.5.text2music',
      runtime_profile_id: ace.runtime_profile.id,
      runtime: { profile_id: ace.runtime_profile.id },
      task: { caption: 'bright controlled synth pop', lyrics: '[Verse]\nhello lab', duration_seconds: 10, seed: 7, instrumental: false, thinking: true, num_takes: 1 },
    })

    const importRoot = path.resolve(process.cwd(), '../.tmp/w6-browser/model-import-roots/inbox/reference-lora')
    const importedResponse = await request.post('/api/model-installations/import', {
      data: { engine_id: 'ace-step-1.5', source_path: importRoot, base_installation_id: ace.installation.id, label: 'W7 reference LoRA' },
    })
    expect(importedResponse.status()).toBe(201)
    const imported = await importedResponse.json() as { installation_id: string; asset_id: string }
    const aceAdapterRun = await postRun(request, {
      ...common,
      engine_id: 'ace-step-1.5',
      installation_id: ace.installation.id,
      task_type: 'ace-step-1.5.text2music',
      task_id: 'ace-step-1.5.text2music',
      runtime_profile_id: ace.runtime_profile.id,
      runtime: { profile_id: ace.runtime_profile.id },
      adapter: { installation_id: imported.installation_id, asset_id: imported.asset_id, scale: 0.5 },
      task: { caption: 'bright controlled synth pop', lyrics: '[Verse]\nhello lab', duration_seconds: 10, seed: 7, instrumental: false, thinking: true, num_takes: 1 },
    })
    expect(aceAdapterRun.adapter_asset_id).toBe(imported.asset_id)

    let runPosts = 0
    page.on('request', (browserRequest) => {
      if (browserRequest.method() === 'POST' && new URL(browserRequest.url()).pathname === '/api/runs') runPosts += 1
    })
    await page.goto(`/?view=lab&project=${encodeURIComponent(project.id)}&composition=${encodeURIComponent(composition.id)}`)
    await expect(page.getByRole('heading', { name: 'Experiment Lab' })).toBeVisible()
    await selectCandidate(page, 'minimax-music3')
    await selectCandidate(page, 'ace-step-1.5')
    await page.getByRole('button', { name: 'Create comparison' }).click()
    await expect(page.locator('.lab-detail')).toBeVisible()
    await expect(page.locator('a[download]:visible')).toHaveCount(4)

    const firstNote = page.getByLabel(/Review note for/).first()
    await firstNote.fill('The controlled reference has a clean transient.')
    await page.getByRole('button', { name: 'Save review' }).first().click()
    await expect(page.getByText('Exact provenance').first()).toBeVisible()
    await page.getByRole('button', { name: 'Use as winner' }).first().click()
    await expect(page.getByText('Winner').first()).toBeVisible()
    await page.getByRole('button', { name: 'Adopt candidate' }).first().click()
    await expect(page.getByText('Adopted').first()).toBeVisible()

    // Refresh is GET-only and must restore the server projections and audio
    // links without replaying any Run submission.
    runPosts = 0
    await page.reload()
    await expect(page.getByText('Adopted').first()).toBeVisible()
    await expect(page.locator('a[download]:visible')).toHaveCount(4)
    expect(runPosts).toBe(0)

    // The imported adapter and base Run are also a controlled adapter pair.
    await page.getByLabel('Candidate kind').selectOption('adapter')
    await expect(page.locator('.lab-candidate')).toHaveCount(2)
    await page.locator('.lab-candidate').nth(0).locator('input[type="checkbox"]').check()
    await page.locator('.lab-candidate').nth(1).locator('input[type="checkbox"]').check()
    await page.getByRole('button', { name: 'Create comparison' }).click()
    await expect(page.getByText(/managed candidates/).last()).toContainText('2')
  })
})
