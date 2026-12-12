import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    setupFiles: './src/test-setup.ts',
    globals: true,
    // Playwright specs are run by `npm run test:e2e`; keep Vitest from
    // importing @playwright/test in the jsdom worker.
    exclude: ['e2e/**', 'node_modules/**', 'dist/**'],
  },
})
