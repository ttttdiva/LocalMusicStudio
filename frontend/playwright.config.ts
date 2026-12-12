import { defineConfig } from '@playwright/test'

/**
 * Production-equivalent browser harness.  The Vite build is served through
 * `preview`; API calls are stubbed at the browser network boundary so this
 * suite exercises the compiled React bundle, routing, URL persistence, and
 * responsive layout without requiring a local GPU worker.
 *
 * Set E2E_BASE_URL to point at an already-running production preview/server.
 * Otherwise the config builds and serves `dist` on an isolated local port.
 * E2E_AUDIO=1 selects the real production CPU editor server with no worker stubs.
 */
const audioServer = process.env.E2E_AUDIO === '1'
const compositionFixture = process.env.E2E_COMPOSITION === '1'
const realServer = process.env.E2E_REAL === '1' || compositionFixture
const baseURL = process.env.E2E_BASE_URL ?? (audioServer ? 'http://127.0.0.1:8042' : realServer ? 'http://127.0.0.1:8041' : 'http://127.0.0.1:4173')

export default defineConfig({
  testDir: './e2e',
  ...(audioServer ? { testMatch: '**/audio_editor.spec.ts' } : {}),
  timeout: 45_000,
  expect: { timeout: 8_000 },
  fullyParallel: false,
  workers: 1,
  reporter: process.env.CI ? 'line' : 'list',
  use: {
    baseURL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
    ...(compositionFixture ? { launchOptions: { args: ['--mute-audio', '--disable-gpu'] } } : {}),
  },
  webServer: process.env.E2E_BASE_URL
    ? undefined
    : audioServer
      ? {
          command: 'npm run build && python ../tests/browser/audio_server.py --host 127.0.0.1 --port 8042 --root ../.tmp/audio-browser',
          url: baseURL, reuseExistingServer: false, timeout: 120_000,
        }
    : realServer
      ? {
          command: compositionFixture
            ? 'npm run build && python ../tests/browser/w6_server.py --host 127.0.0.1 --port 8041 --root ../.local/tmp/studio-browser --composition-fixture'
            : 'npm run build && python ../tests/browser/w6_server.py --host 127.0.0.1 --port 8041 --root ../.tmp/w6-browser',
          url: baseURL,
          reuseExistingServer: false,
          timeout: 120_000,
        }
    : {
        command: 'npm run build && npm run preview -- --host 127.0.0.1 --port 4173',
        url: baseURL,
        reuseExistingServer: true,
        timeout: 120_000,
      },
})
