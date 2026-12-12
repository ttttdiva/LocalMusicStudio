import { expect, test, type Page, type Route } from '@playwright/test'
import path from 'node:path'

const outDir = process.env.HELP_QA_DIR ?? path.join('..', '.tmp', 'help-qa', 'before')

async function json(route: Route, payload: unknown, status = 200) {
  await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(payload) })
}

async function installApiFixture(page: Page) {
  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url())
    const pathName = url.pathname
    if (pathName === '/api/health') return json(route, { status: 'ok' })
    if (pathName === '/api/system') return json(route, { cuda_available: true, gpu_name: 'Mock RTX', free_vram_gb: 20 })
    if (pathName === '/api/model/status') return json(route, { state: 'ready', model_id: 'MiniMaxAI/MiniMax-Music3', memory_mode: 'full', requested_memory_mode: 'auto', device: 'cuda:0', dtype: 'bfloat16' })
    if (pathName === '/api/settings') return json(route, { model_id: 'MiniMaxAI/MiniMax-Music3', model_path: '', hf_cache_path: '', device: 'cuda:0', memory_mode: 'auto', dtype: 'bfloat16', output_dir: 'outputs', history_retention: 'keep_all', model_source: 'hub', host: '127.0.0.1', port: 8000 })
    if (pathName === '/api/engines') return json(route, { schema_version: 1, default_engine_id: 'minimax-music3', engines: [] })
    if (pathName === '/api/jobs') return json(route, [])
    if (pathName === '/api/history') return json(route, [])
    if (pathName === '/api/projects') return json(route, [])
    await json(route, {})
  })
}

async function capture(page: Page, name: string, viewport: { width: number; height: number }, colorScheme: 'light' | 'dark') {
  await page.setViewportSize(viewport)
  await page.emulateMedia({ colorScheme })
  await page.goto('/')
  await expect(page.locator('h1').first()).toBeVisible({ timeout: 15_000 })
  await page.screenshot({ path: path.join(outDir, `${name}.png`), fullPage: true })
}

test.describe('help QA screenshots', () => {
  test('capture studio layouts', async ({ page }) => {
    await installApiFixture(page)
    await capture(page, 'studio-1280-light', { width: 1280, height: 900 }, 'light')
    await capture(page, 'studio-1280-dark', { width: 1280, height: 900 }, 'dark')
    await capture(page, 'studio-320-light', { width: 320, height: 800 }, 'light')
    await capture(page, 'studio-320-dark', { width: 320, height: 800 }, 'dark')
  })

  test('help popover keyboard and route behavior', async ({ page }) => {
    await installApiFixture(page)
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const help = page.getByRole('button', { name: 'Studioの説明' })
    await expect(help).toBeVisible()
    await help.focus()
    await page.keyboard.press('Enter')
    await expect(page.getByText('Shape the musical direction')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByText('Shape the musical direction')).toBeHidden()
    await help.click()
    await page.getByRole('button', { name: 'Projects', exact: true }).click()
    await expect(page.getByText('Shape the musical direction')).toBeHidden()
  })
})
