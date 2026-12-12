import { expect, test, type Page } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'
import { installHelpQaFixture } from './help-qa.fixture'
import {
  HELP_QA_OUT_DIR,
  HELP_QA_ROUTES,
  gotoHelpQaRoute,
  expectHelpQaRouteReady,
  routeHelpTrigger,
  type HelpQaRoute,
} from './help-qa.shared'

const outDir = HELP_QA_OUT_DIR

async function captureRoute(page: Page, route: HelpQaRoute, viewport: { width: number; height: number }, colorScheme: 'light' | 'dark') {
  await page.setViewportSize(viewport)
  await page.emulateMedia({ colorScheme })
  await gotoHelpQaRoute(page, route)
  await expectHelpQaRouteReady(page, route)
  fs.mkdirSync(outDir, { recursive: true })
  const base = `${route}-${viewport.width}-${colorScheme}`
  await page.screenshot({ path: path.join(outDir, `${base}-closed.png`), fullPage: true })
  const help = page.getByRole('button', { name: routeHelpTrigger[route] })
  await help.first().click()
  await expect(page.locator('.help-popover-panel, .help-popover-panel--dialog').first()).toBeVisible()
  await page.screenshot({ path: path.join(outDir, `${base}-open.png`), fullPage: true })
  await page.keyboard.press('Escape')
  await expect(page.locator('.help-popover-panel, .help-popover-panel--dialog')).toHaveCount(0)
}

test.describe('help popover QA', () => {
  test.beforeAll(async () => {
    fs.mkdirSync(outDir, { recursive: true })
    const pidPath = path.join(outDir, '..', 'preview.pid')
    fs.writeFileSync(pidPath, `playwright-webServer-${process.pid}\n`, 'utf8')
  })

  test.beforeEach(async ({ page }) => {
    await installHelpQaFixture(page)
  })

  for (const route of HELP_QA_ROUTES) {
    test(`screenshots after · ${route}`, async ({ page }) => {
      await captureRoute(page, route, { width: 1280, height: 900 }, 'light')
      await captureRoute(page, route, { width: 1280, height: 900 }, 'dark')
      await captureRoute(page, route, { width: 320, height: 800 }, 'light')
      await captureRoute(page, route, { width: 320, height: 800 }, 'dark')
    })
  }

  test('studio help opens with Tab and Enter', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const help = page.getByRole('button', { name: 'Studioの説明' })
    await help.focus()
    await page.keyboard.press('Enter')
    await expect(page.getByText('Shape the musical direction')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(help).toBeFocused()
  })

  test('switching directly between help triggers keeps the new trigger focused', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const first = page.getByRole('button', { name: 'Studioの説明' })
    const second = page.getByRole('button', { name: 'Render statusの説明' })
    await first.click()
    await expect(first).toHaveAttribute('aria-expanded', 'true')
    await second.scrollIntoViewIfNeeded()
    await second.click()
    await expect(first).toHaveAttribute('aria-expanded', 'false')
    await expect(second).toHaveAttribute('aria-expanded', 'true')
    await expect(second).toBeFocused()
    await page.waitForTimeout(20)
    await expect(second).toBeFocused()
    await page.keyboard.press('Escape')
  })

  test('history help opens with Space and closes with Escape restoring focus', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await gotoHelpQaRoute(page, 'history')
    await expectHelpQaRouteReady(page, 'history')
    const help = page.getByRole('button', { name: 'Your historyの説明' })
    await help.focus()
    await page.keyboard.press('Space')
    await expect(page.getByText('Every render keeps the exact caption')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(help).toBeFocused()
  })

  test('studio help closes on outside click and restores trigger focus', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const help = page.getByRole('button', { name: 'Studioの説明' })
    await help.click()
    await expect(page.getByText('Shape the musical direction')).toBeVisible()
    await page.locator('.studio-hero, .page-heading, main').first().click({ position: { x: 8, y: 8 }, force: true })
    await expect(page.getByText('Shape the musical direction')).toBeHidden()
    await expect(help).toBeFocused()
  })

  test('dialog close button restores trigger focus at 320px', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 800 })
    await page.goto('/')
    const trigger = page.getByRole('button', { name: 'Studioの説明' })
    await trigger.click()
    await page.getByRole('button', { name: '閉じる' }).click()
    await expect(page.getByRole('dialog')).toBeHidden()
    await expect(trigger).toBeFocused()
  })

  test('studio help closes on route change and focuses nav target', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const help = page.getByRole('button', { name: 'Studioの説明' })
    await help.click()
    await expect(page.getByText('Shape the musical direction')).toBeVisible()
    const projectsNav = page.locator('.main-nav').getByRole('button', { name: /^Projects/ })
    await projectsNav.click()
    await expect(page.getByText('Shape the musical direction')).toBeHidden()
    await expect(projectsNav).toBeFocused()
  })

  test('history help closes on route change', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await gotoHelpQaRoute(page, 'history')
    const help = page.getByRole('button', { name: 'Your historyの説明' })
    await help.click()
    await expect(page.getByText('Every render keeps the exact caption')).toBeVisible()
    const studioNav = page.locator('.main-nav').getByRole('button', { name: /^Studio/ })
    await studioNav.click()
    await expect(page.getByText('Every render keeps the exact caption')).toBeHidden()
    await expect(studioNav).toBeFocused()
  })

  test('dialog mode focuses close control and traps Tab at 320px', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 800 })
    await page.goto('/')
    const trigger = page.getByRole('button', { name: 'Studioの説明' })
    await trigger.click()
    const dialog = page.getByRole('dialog')
    await expect(dialog).toHaveAttribute('aria-modal', 'true')
    const close = page.getByRole('button', { name: '閉じる' })
    await expect(close).toBeFocused()
    await page.keyboard.press('Tab')
    await expect(close).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(dialog).toBeHidden()
    await expect(trigger).toBeFocused()
  })

  test('open help suppresses background keyboard until closed', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/')
    const caption = page.locator('#simple-caption')
    await caption.fill('')
    await caption.click()
    await page.getByRole('button', { name: 'Studioの説明' }).click()
    await page.keyboard.press('x')
    await expect(caption).toHaveValue('')
    await page.keyboard.press('Escape')
    await caption.press('z')
    await expect(caption).toHaveValue('z')
  })

  test('audio edit: details summary does not toggle when help is clicked', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/?view=edit')
    await expect(page.getByRole('spinbutton', { name: '開始秒' })).toBeVisible()
    const summary = page.getByText('素材情報・原本・メモ', { exact: true })
    await summary.click()
    await expect(page.getByRole('textbox', { name: '表示名' })).toBeVisible()
    await page.getByRole('button', { name: '素材情報の説明' }).click()
    await expect(page.getByText('元音声は派生編集のため保持されます')).toBeVisible()
    await expect(page.getByRole('textbox', { name: '表示名' })).toBeVisible()
    await page.keyboard.press('Escape')
    await summary.click()
    await expect(page.getByRole('textbox', { name: '表示名' })).toBeHidden()
  })

  test('audio edit: timeline inputs work after help close', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/?view=edit')
    const start = page.getByRole('spinbutton', { name: '開始秒' })
    await expect(start).toBeVisible()
    await page.getByRole('button', { name: '音声編集の説明' }).click()
    await page.keyboard.press('Escape')
    await start.fill('1.5')
    await expect(start).toHaveValue('1.5')
  })

  test('yue2: token limit help does not steal input focus', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await gotoHelpQaRoute(page, 'yue2')
    await page.locator('#simple-caption').fill('caption')
    await page.locator('#lyrics-editor').fill('[Verse]\nline')
    const tokenInput = page.getByRole('spinbutton', { name: 'YuE2トークン上限' })
    await tokenInput.click()
    await expect(tokenInput).toBeFocused()
    await page.getByRole('button', { name: '生成トークン上限の説明' }).click()
    await expect(tokenInput).not.toBeFocused()
    await expect(page.getByRole('button', { name: '生成トークン上限の説明' })).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('button', { name: '生成トークン上限の説明' })).toBeFocused()
  })

  test('yue2: piano roll note survives help open; delete works after close', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await gotoHelpQaRoute(page, 'yue2')
    await page.locator('#simple-caption').fill('caption')
    await page.locator('#lyrics-editor').fill('[Verse]\nline')
    const note = page.getByRole('button', { name: /音符 C4/ })
    await note.click()
    const pitch = page.getByRole('spinbutton', { name: 'ノート音高' })
    await expect(pitch).toHaveValue('60')
    await page.getByRole('button', { name: 'ピアノロールの説明' }).click()
    await page.keyboard.press('Delete')
    await expect(pitch).toHaveValue('60')
    await page.keyboard.press('Escape')
    await note.focus()
    await page.keyboard.press('Delete')
    await expect(page.getByText(/0音符/)).toBeVisible()
  })

  test('lab builder help does not toggle candidate checkbox', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.goto('/?view=lab&project=p-1')
    const checkbox = page.getByRole('checkbox', { name: /Select candidate Candidate A/i })
    await expect(checkbox).not.toBeChecked()
    await page.getByRole('button', { name: 'Build a comparisonの説明' }).click()
    await expect(checkbox).not.toBeChecked()
    await page.keyboard.press('Escape')
    await checkbox.check()
    await expect(checkbox).toBeChecked()
  })
})
