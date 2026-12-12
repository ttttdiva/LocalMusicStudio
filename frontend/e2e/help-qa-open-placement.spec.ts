import { expect, test } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'
import { helpQaEmptyHistory, installHelpQaFixture } from './help-qa.fixture'
import {
  HELP_QA_OUT_DIR,
  HELP_QA_ROUTES,
  assertOpenPanelPlacement,
  closeHelpIfOpen,
  expectHelpQaRouteReady,
  gotoHelpQaRoute,
  openHelpTrigger,
} from './help-qa.shared'

const outDir = HELP_QA_OUT_DIR
type ScrollState = 'top' | 'bottom' | 'containers'

const viewports = [{ width: 1280, height: 900 }, { width: 320, height: 800 }] as const
const schemes = ['light', 'dark'] as const

async function applyScrollState(page: import('@playwright/test').Page, state: ScrollState) {
  await page.evaluate((mode) => {
    const scrollers = document.querySelectorAll(
      '.studio-grid, .editor-column, .controls-column, .ae-layout, .ae-wave-scroll, .piano-scroll, .settings-grid, .settings-page, .lab-detail, .page-section, .project-columns, .history-list, main, .app-shell',
    )
    if (mode === 'top') {
      window.scrollTo(0, 0)
      scrollers.forEach((node) => { if (node instanceof HTMLElement) node.scrollTop = 0 })
      return
    }
    window.scrollTo(0, document.documentElement.scrollHeight)
    scrollers.forEach((node) => {
      if (node instanceof HTMLElement) node.scrollTop = node.scrollHeight
    })
  }, state)
}

test.describe('help open placement QA', () => {
  test.beforeEach(async ({ page }) => {
    await installHelpQaFixture(page)
    fs.mkdirSync(outDir, { recursive: true })
  })

  for (const route of HELP_QA_ROUTES) {
    for (const viewport of viewports) {
      for (const colorScheme of schemes) {
        test(`every trigger visible in viewport · ${route} · ${viewport.width}px · ${colorScheme}`, async ({ page }) => {
          test.setTimeout(180_000)
          await page.setViewportSize(viewport)
          await page.emulateMedia({ colorScheme })
          await gotoHelpQaRoute(page, route)
          await expectHelpQaRouteReady(page, route)

          const scrollStates: ScrollState[] = viewport.width === 1280 ? ['top', 'bottom', 'containers'] : ['top', 'bottom']

          for (const scrollState of scrollStates) {
            await applyScrollState(page, scrollState)
            await page.waitForTimeout(80)

            const triggers = page.locator('button.help-popover-trigger')
            const count = await triggers.count()
            expect(count, `${route} should expose help triggers`).toBeGreaterThan(0)

            for (let index = 0; index < count; index += 1) {
              const trigger = triggers.nth(index)
              const label = (await trigger.getAttribute('aria-label')) ?? `trigger-${index}`
              await openHelpTrigger(page, trigger)
              const result = await assertOpenPanelPlacement(page)
              expect(result, `${route} ${viewport.width} ${colorScheme} ${scrollState} ${label}`).toEqual({ ok: true })

              if (viewport.width === 1280 && colorScheme === 'light' && scrollState === 'bottom' && index === count - 1) {
                const slug = label.replace(/の説明$/, '').replace(/[^\w\u3000-\u9fff-]+/g, '-').slice(0, 40)
                await page.screenshot({ path: path.join(outDir, `open-${route}-1280-light-${slug}.png`) })
              }

              await page.keyboard.press('Escape')
              await closeHelpIfOpen(page)
            }
          }
        })
      }
    }
  }
})

test.describe('empty history open placement QA', () => {
  test.beforeEach(async ({ page }) => {
    await installHelpQaFixture(page, { history: helpQaEmptyHistory })
    fs.mkdirSync(outDir, { recursive: true })
  })

  for (const viewport of viewports) {
    for (const colorScheme of schemes) {
      test(`every empty-history trigger fits and restores focus · ${viewport.width}px · ${colorScheme}`, async ({ page }) => {
        await page.setViewportSize(viewport)
        await page.emulateMedia({ colorScheme })
        await gotoHelpQaRoute(page, 'history')
        await expectHelpQaRouteReady(page, 'history')

        const historyCopy = 'Every render keeps the exact caption, lyrics, seed, and metadata for reproducibility.'
        const emptyCopy = 'When a preview or full song finishes, it will stay here with its source settings.'
        await expect(page.getByText(historyCopy)).toBeHidden()
        await expect(page.getByText(emptyCopy)).toBeHidden()
        const triggers = page.locator('button.help-popover-trigger')
        await expect(triggers).toHaveCount(2)

        for (let index = 0; index < await triggers.count(); index += 1) {
          const trigger = triggers.nth(index)
          const label = (await trigger.getAttribute('aria-label')) ?? `trigger-${index}`
          await openHelpTrigger(page, trigger)
          await expect(page.getByText(label === 'No renders yetの説明' ? emptyCopy : historyCopy)).toBeVisible()
          const result = await assertOpenPanelPlacement(page)
          expect(result, `${viewport.width} ${colorScheme} ${label}`).toEqual({ ok: true })
          if (viewport.width <= 480) {
            const backdrop = page.locator('.help-popover-backdrop')
            await expect(backdrop).toBeVisible()
            await backdrop.click({ position: { x: 1, y: 1 } })
          } else {
            await page.keyboard.press('Escape')
          }
          await closeHelpIfOpen(page)
          await expect(trigger).toBeFocused()
        }
      })
    }
  }
})
