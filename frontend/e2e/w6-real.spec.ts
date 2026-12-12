import { expect, test } from '@playwright/test'

test.describe('LocalMusicStudio W6 real FastAPI browser acceptance', () => {
  test('@real Project → Composition → MiniMax → ACE multi-Take → repaint → reload', async ({ page }) => {
    test.skip(process.env.E2E_REAL !== '1', 'Run with E2E_REAL=1 to launch the real FastAPI/reference-worker server')
    const projectName = `W6 real ${Date.now()}`
    let runPostsAfterReload = 0
    page.on('request', (request) => {
      if (request.method() === 'POST' && new URL(request.url()).pathname.endsWith('/api/runs')) runPostsAfterReload += 1
    })

    await page.goto('/')
    await expect(page.getByLabel('Engine', { exact: true })).toBeVisible()
    // New users start on Flash; this workflow explicitly chooses MiniMax first.
    await expect(page.getByLabel('Engine', { exact: true })).toHaveValue('ace-music-v1-flash')
    await page.getByLabel('Engine', { exact: true }).selectOption('minimax-music3')
    await page.getByRole('button', { name: /Projects/ }).click()
    await page.getByLabel('New project name').fill(projectName)
    await page.getByLabel(/Description/).fill('real FastAPI durable browser workflow')
    await page.getByRole('button', { name: 'Create project', exact: true }).click()
    await expect(page.getByRole('heading', { name: projectName, exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Studio', exact: true }).click()
    await page.getByRole('button', { name: 'Save composition version', exact: true }).click()
    await expect(page.getByText('Composition v1 saved.')).toBeVisible()

    // MiniMax uses the accepted generic subprocess profile; the server's
    // reference worker keeps this gate fast and deterministic without GPU ML.
    await page.getByRole('button', { name: /10 sec Preview/ }).click()
    await expect(page).toHaveURL(/view=projects/)
    await expect(page.getByText('completed', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('.take-card')).toHaveCount(1)
    await page.locator('.take-card').first().getByRole('button', { name: 'Select take', exact: true }).click()
    await page.locator('.take-card').first().getByRole('button', { name: 'Audio Edit', exact: true }).click()
    await expect(page.getByRole('heading', { name: '音声素材を編集' })).toBeVisible()
    await expect(page.getByLabel('開始秒', { exact: true })).toHaveValue('0')
    await expect(page.getByRole('img', { name: /音声波形/ })).toBeVisible()

    // Switch to ACE and request two candidates. They must remain one Run with
    // two durable Take records.
    await page.getByRole('button', { name: 'Studio', exact: true }).click()
    await page.getByLabel('Engine', { exact: true }).selectOption('ace-step-1.5')
    await page.getByLabel('Task', { exact: true }).selectOption('ace-step-1.5.text2music')
    await page.getByRole('spinbutton', { name: 'Number of Takes' }).fill('2')
    await page.locator('#seed').fill('0')
    await page.getByRole('button', { name: /10 sec Preview/ }).click()
    await expect(page).toHaveURL(/view=projects/)
    await expect(page.getByText('completed', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('.take-card')).toHaveCount(2)
    const aceId = new URL(page.url()).searchParams.get('run')
    const aceRun = await (await page.request.get(`/api/runs/${aceId}`)).json()
    expect(aceRun.requested_seed).toBe(0)
    const aceHistory = await (await page.request.get(`/api/history/${aceRun.history_id}`)).json()
    expect(aceHistory.requested_duration).toBe(10)
    expect(aceHistory.actual_duration).toBe(.25)
    await expect(page.getByText('Resolved seed:', { exact: false }).nth(1)).toBeVisible()
    await page.locator('.take-card').nth(1).getByRole('button', { name: 'Audio Edit', exact: true }).click()
    await expect(page.getByRole('heading', { name: '音声素材を編集' })).toBeVisible()
    await expect(page.getByLabel('開始秒', { exact: true })).toHaveValue('0')
    await expect(page.getByRole('img', { name: /音声波形/ })).toBeVisible()
    await page.getByRole('button', { name: /^Projects/ }).click()

    const secondTake = page.locator('.take-card').nth(1)
    await secondTake.getByRole('button', { name: 'Select take', exact: true }).click()
    await secondTake.getByRole('button', { name: 'Use for Repaint', exact: true }).click()
    const source = page.getByLabel('Source Take', { exact: true })
    const sourceId = await source.inputValue()
    expect(sourceId).toBeTruthy()
    await page.getByRole('button', { name: /^Projects/ }).click()
    await page.locator('.run-item').filter({ hasText: 'minimax-music3.generate' }).click()
    await expect(page.locator('.take-card')).toHaveCount(1)
    await page.getByRole('button', { name: 'Studio', exact: true }).click()
    await expect(source).toHaveValue(sourceId)
    await page.getByLabel('Repaint start (sec)').fill('0.05')
    await page.getByLabel('Repaint end (sec)').fill('0.20')
    const repaintResponse = page.waitForResponse(response => response.request().method() === 'POST' && response.url().endsWith('/api/runs'))
    await page.getByRole('button', { name: /Render full song/ }).click()
    const repaint = await repaintResponse
    expect(repaint.status(), await repaint.text()).toBe(202)
    expect(await repaint.json()).toMatchObject({
      requested_payload: { source_artifact_id: sourceId },
      derivation: { parent_run_id: aceId, parent_artifact_id: sourceId },
    })
    await expect(page.getByText('completed', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText('Derived from artifact', { exact: false }).first()).toBeVisible()
    await expect(page.getByText('Parent Run:', { exact: false })).toBeVisible()
    await page.locator('.take-card').first().getByRole('button', { name: 'Select take', exact: true }).click()
    await expect(page.locator('.take-card').first().getByRole('button', { name: 'Selected', exact: true })).toBeVisible()

    // Reload is a GET-only rehydration of the same durable project/run/take/
    // selection state. It must never replay POST /api/runs.
    runPostsAfterReload = 0
    await page.reload()
    await expect(page.getByRole('heading', { name: 'Projects & Takes' })).toBeVisible()
    await expect(page.locator('.run-item')).toHaveCount(3)
    // Derived repaint runs are intentionally single-Take in the W6-minimal
    // contract; the parent text2music Run above still owns two Takes.
    await expect(page.locator('.take-card')).toHaveCount(1)
    await expect(page.getByText('Parent Run:', { exact: false })).toBeVisible()
    expect(runPostsAfterReload).toBe(0)
    await expect(page.locator('.take-card').first().getByRole('button', { name: 'Selected', exact: true })).toBeVisible()

    const originalId = new URL(page.url()).searchParams.get('run')
    const original = await (await page.request.get(`/api/runs/${originalId}`)).json()
    const retryResponse = page.waitForResponse(response => response.url().endsWith(`/api/runs/${originalId}/retry`))
    await page.getByRole('button', { name: 'Render again with saved settings' }).click()
    const retry = await retryResponse
    expect(retry.status(), await retry.text()).toBe(202)
    const rerun = await retry.json()
    expect(rerun.id).not.toBe(original.id)
    expect(rerun.requested_payload).toEqual(original.requested_payload)
    expect(rerun.derivation).toEqual(original.derivation)
    await expect(page.getByRole('region', { name: 'Run details' }).getByText('Completed', { exact: true })).toBeVisible()
  })

  test('@real Flash is the default for a new user and renders, stores and offers a retake', async ({ page }) => {
    test.skip(process.env.E2E_REAL !== '1', 'Run with E2E_REAL=1 to launch the real FastAPI/reference-worker server')
    const projectName = `Flash real ${Date.now()}`
    await page.goto('/')
    await page.evaluate(() => localStorage.removeItem('lms.studio.engine'))
    await page.reload()
    await expect(page.getByLabel('Engine', { exact: true })).toHaveValue('ace-music-v1-flash')
    await expect(page.getByText('Write an ABC score first')).toBeVisible()
    await page.getByRole('button', { name: /Projects/ }).click()
    await page.getByLabel('New project name').fill(projectName)
    await page.getByRole('button', { name: 'Create project', exact: true }).click()
    await expect(page.getByRole('heading', { name: projectName, exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Studio', exact: true }).click()
    await expect(page.getByLabel('Engine', { exact: true })).toHaveValue('ace-music-v1-flash')
    await page.getByLabel('BPM').fill('118')
    await page.getByLabel('Time signature').selectOption('3')
    await page.locator('#seed').fill('77')
    const submitted = page.waitForResponse(response => response.request().method() === 'POST' && response.url().endsWith('/api/runs'))
    await page.getByRole('button', { name: /10 sec Preview/ }).click()
    const run = await submitted
    expect(run.status(), await run.text()).toBe(202)
    expect(await run.json()).toMatchObject({
      engine_id: 'ace-music-v1-flash', task_type: 'ace-music-v1-flash.generate',
      requested_payload: { duration: 10, seed: 77, abc: true, bpm: 118, timesignature: '3', type: 'preview' },
    })
    await expect(page).toHaveURL(/view=projects/)
    await expect(page.getByText('completed', { exact: true }).first()).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('.take-card')).toHaveCount(1)
    await page.locator('.take-card').first().getByRole('button', { name: 'Flash retake from here', exact: true }).click()
    await expect(page.getByLabel('Task', { exact: true })).toHaveValue('ace-music-v1-flash.retake')
    await expect(page.getByLabel('Source Flash Take', { exact: true })).not.toHaveValue('')
    // A new engine choice is remembered and survives a reload.
    await page.reload()
    await expect(page.getByLabel('Engine', { exact: true })).toHaveValue('ace-music-v1-flash')
  })
})
