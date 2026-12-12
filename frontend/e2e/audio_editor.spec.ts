import { test, expect } from '@playwright/test'

// Run only against tests/browser/audio_server.py (production CPU worker).
// This is not an AuK quality test and does not stub any audio endpoint.
test.skip(process.env.E2E_AUDIO !== '1', 'Enable E2E_AUDIO=1 for the real CPU editor suite')

function toneWav(): Buffer {
  const sampleRate = 8000, frames = sampleRate * 2
  const bytes = Buffer.alloc(44 + frames * 2)
  bytes.write('RIFF', 0); bytes.writeUInt32LE(bytes.length - 8, 4); bytes.write('WAVEfmt ', 8)
  bytes.writeUInt32LE(16, 16); bytes.writeUInt16LE(1, 20); bytes.writeUInt16LE(1, 22)
  bytes.writeUInt32LE(sampleRate, 24); bytes.writeUInt32LE(sampleRate * 2, 28)
  bytes.writeUInt16LE(2, 32); bytes.writeUInt16LE(16, 34); bytes.write('data', 36); bytes.writeUInt32LE(frames * 2, 40)
  for (let i = 0; i < frames; i++) bytes.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 220 * i / sampleRate) * 6000), 44 + i * 2)
  return bytes
}

test('import, range, production CPU edit, A/B, adoption and reload', async ({ page }) => {
  await page.goto('/?view=edit')
  const editor = page.getByRole('region', { name: 'Audio Edit', exact: true })
  await expect(editor.getByRole('heading', { name: '音声素材を編集' })).toBeVisible()
  await editor.getByLabel('音声ファイルを取り込む', { exact: true }).setInputFiles({ name: `cpu-proof-${Date.now()}.wav`, mimeType: 'audio/wav', buffer: toneWav() })
  await expect(editor.getByLabel('終了秒', { exact: true })).toHaveValue('2')
  await editor.getByLabel('編集操作', { exact: true }).selectOption('gain')
  await editor.getByLabel('開始秒', { exact: true }).fill('0.25')
  await editor.getByLabel('終了秒', { exact: true }).fill('1.25')
  await editor.getByLabel('出力方法', { exact: true }).selectOption('full')
  await editor.getByLabel('保存する範囲の名前').fill('Verse A')
  await editor.getByRole('button', { name: '範囲を保存', exact: true }).click()
  await expect(editor.getByRole('button', { name: /Verse A ·/ })).toBeVisible()
  const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/audio/edits') && response.request().method() === 'POST')
  await editor.getByRole('button', { name: '編集テイクを作成', exact: true }).click()
  const response = await responsePromise
  expect(response.status()).toBe(202)
  const run = await response.json()
  await expect.poll(async () => (await (await page.request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 30_000 }).toBe('completed')
  const completed = await (await page.request.get(`/api/runs/${run.id}`)).json()
  expect(completed.engine_id).toBe('audio-tools')
  expect(completed.derivation.parent_artifact_id).toBeTruthy()
  await editor.getByRole('button', { name: 'A/Bで比較', exact: true }).first().click()
  await expect(editor.getByRole('heading', { name: /^比較中:/ })).toBeVisible()
  await editor.getByRole('button', { name: 'このテイクを採用', exact: true }).click()
  await expect(editor.getByText('このテイクを採用しました。', { exact: true })).toBeVisible()
  await editor.getByLabel('波形ズーム').fill('3')
  await editor.getByLabel('範囲ループ', { exact: true }).check()
  // Keep a new draft selection while comparing a previously executed range.
  await editor.getByLabel('開始秒', { exact: true }).fill('0.5')
  // The debounce persists to the server; observe it rather than sleeping.
  await expect.poll(async () => (await (await page.request.get('/api/audio/workspace')).json()).start).toBe(0.5)
  await page.reload()
  await expect(editor.getByRole('heading', { name: /^比較中:/ })).toBeVisible()
  await expect(editor.getByLabel('開始秒', { exact: true })).toHaveValue('0.5')
  await expect(editor.getByLabel('波形ズーム')).toHaveValue('3')
  await expect(editor.getByLabel('範囲ループ', { exact: true })).toBeChecked()
  await expect(editor.getByRole('button', { name: /Verse A ·/ })).toBeVisible()
})

test('editor does not overflow on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/?view=edit')
  const editor = page.getByRole('region', { name: 'Audio Edit', exact: true })
  await expect(editor.getByRole('heading', { name: '音声素材を編集' })).toBeVisible()
  expect(await editor.evaluate(node => node.scrollWidth <= node.clientWidth + 2)).toBe(true)
})
