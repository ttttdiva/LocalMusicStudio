import { expect, type Locator, type Page } from '@playwright/test'
import path from 'node:path'

export const HELP_QA_OUT_DIR = process.env.HELP_QA_DIR ?? path.join('..', '.tmp', 'help-qa', 'after')

export type HelpQaRoute = 'studio' | 'projects' | 'settings' | 'models' | 'lab' | 'edit' | 'yue2' | 'history'

export const HELP_QA_ROUTES: HelpQaRoute[] = ['studio', 'projects', 'settings', 'models', 'lab', 'edit', 'yue2', 'history']

export const routeHelpTrigger: Record<HelpQaRoute, RegExp | string> = {
  studio: 'Studioの説明',
  projects: 'Projects and Takesの説明',
  settings: 'Settingsの説明',
  models: 'Runtime profileの説明',
  lab: 'Experiment Labの説明',
  edit: '音声編集の説明',
  yue2: 'YuE2作曲の説明',
  history: 'Your historyの説明',
}

export async function gotoHelpQaRoute(page: Page, route: HelpQaRoute) {
  switch (route) {
    case 'studio':
      await page.goto('/')
      break
    case 'projects':
      await page.goto('/?view=projects&project=p-1')
      break
    case 'settings':
      await page.goto('/?view=settings')
      break
    case 'models':
      await page.goto('/?view=models')
      break
    case 'lab':
      await page.goto('/?view=lab&project=p-1')
      break
    case 'edit':
      await page.goto('/?view=edit')
      break
    case 'history':
      await page.goto('/?view=history')
      break
    case 'yue2':
      await page.goto('/?view=studio')
      await page.evaluate(() => { try { localStorage.setItem('lms.studio.engine', 'yue2') } catch { /* ignore */ } })
      await page.reload()
      await expect(page.locator('#studio-engine')).toHaveValue('yue2', { timeout: 15_000 })
      break
  }
}

export async function expectHelpQaRouteReady(page: Page, route: HelpQaRoute) {
  if (route === 'yue2') {
    await expect(page.getByRole('region', { name: 'YuE2作曲ワークスペース' })).toBeVisible({ timeout: 15_000 })
    return
  }
  const headings: Record<Exclude<HelpQaRoute, 'yue2'>, RegExp | string> = {
    studio: /Turn an idea into/i,
    projects: 'Projects & Takes',
    settings: 'Settings',
    models: 'Models & Runtimes',
    lab: 'Experiment Lab',
    edit: '音声素材を編集',
    history: 'Your history',
  }
  await expect(page.getByRole('heading', { name: headings[route] })).toBeVisible()
}

export async function closeHelpIfOpen(page: Page) {
  const open = page.locator('.help-popover-trigger[aria-expanded="true"]')
  if (await open.count()) await page.keyboard.press('Escape')
  await expect(page.locator('.help-popover-panel')).toHaveCount(0)
}

export type PlacementResult =
  | { ok: true }
  | { ok: false; reason: string; detail?: unknown }

export async function assertOpenPanelPlacement(page: Page): Promise<PlacementResult> {
  return page.evaluate(() => {
    const panel = document.querySelector('.help-popover-panel') as HTMLElement | null
    if (!panel) return { ok: false, reason: 'panel-missing' }
    const rect = panel.getBoundingClientRect()
    const vw = window.innerWidth
    const vh = window.innerHeight
    const eps = 1.5
    if (rect.width < 1 || rect.height < 1) return { ok: false, reason: 'panel-zero-size', rect: { width: rect.width, height: rect.height } }
    if (rect.left < -eps || rect.top < -eps || rect.right > vw + eps || rect.bottom > vh + eps) {
      return { ok: false, reason: 'outside-viewport', rect: { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom }, vw, vh }
    }
    const sample = (x: number, y: number, name: string) => {
      if (x < 0 || y < 0 || x > vw || y > vh) return null
      const hit = document.elementFromPoint(x, y)
      if (!hit || !panel.contains(hit)) return { name, x, y, hit: hit ? `${hit.tagName}.${hit.className}` : null }
      return null
    }
    const inset = 3
    const failures = [
      sample(rect.left + rect.width / 2, rect.top + rect.height / 2, 'center'),
      sample(rect.left + inset, rect.top + inset, 'top-left'),
      sample(rect.right - inset, rect.top + inset, 'top-right'),
      sample(rect.left + inset, rect.bottom - inset, 'bottom-left'),
      sample(rect.right - inset, rect.bottom - inset, 'bottom-right'),
    ].filter(Boolean)
    if (failures.length) return { ok: false, reason: 'clip-or-occlusion', failures }
    return { ok: true }
  })
}

export async function openHelpTrigger(page: Page, trigger: Locator) {
  await trigger.scrollIntoViewIfNeeded()
  await closeHelpIfOpen(page)
  await trigger.click()
  await expect(page.locator('.help-popover-panel')).toHaveCount(1)
}
