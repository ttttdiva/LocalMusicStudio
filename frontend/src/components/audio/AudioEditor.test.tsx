import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { AudioEditor } from './AudioEditor'
import { audioApi, type AudioAsset, type EditPlan } from './audioApi'

vi.mock('./audioApi', async importOriginal => {
  const actual = await importOriginal<typeof import('./audioApi')>()
  return { ...actual, audioApi: Object.fromEntries(Object.keys(actual.audioApi).map(key => [key, vi.fn()])) }
})
const asset: AudioAsset = { id: 'source', name: 'Original.wav', take_index: 0, key: 'audio.primary',
  run_id: 'import', take_id: 'take', history_id: 'history', engine_id: 'audio-import', operation: null,
  project_id: null, parent_artifact_id: null, url: '/source.wav', sha256: 'a'.repeat(64), size_bytes: 48000,
  created_at: '2026-09-13T00:00:00Z', note: '', favorite: false, archived: false, original_available: true,
  regions: [], warnings: [], audio: { channels: 1, sample_rate: 24000, frames: 48000, duration: 2, subtype: 'PCM_24', bit_depth: 24 } }
const plan: EditPlan = { operation: 'gain', engine_id: 'audio-tools', start_seconds: 0, end_seconds: 2,
  selected_seconds: 2, target_seconds: 2, output_seconds: 2, output_mode: 'clip', instruction: '', warnings: [],
  calls_per_take: 1, chunks: [] }
beforeEach(() => {
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})
  vi.mocked(audioApi.operations).mockResolvedValue({ operations: [
    { id: 'gain', label: 'ゲイン', group: '基本編集', engine_id: 'audio-tools', chunkable: true, description: '', fields: [{ name: 'db', label: 'ゲイン (dB)', kind: 'number', default: 0 }] },
    { id: 'denoise', label: 'ノイズ除去', group: 'AI', engine_id: 'auk', chunkable: true, description: '', fields: [] },
  ] })
  vi.mocked(audioApi.setup).mockResolvedValue({ worker_python_present: false, models: [], note: 'ファイル配置のみ', setup_command: 'check', download_command: 'download' })
  vi.mocked(audioApi.assets).mockResolvedValue([asset])
  vi.mocked(audioApi.asset).mockResolvedValue(asset)
  vi.mocked(audioApi.workspace).mockResolvedValue({ sourceId: asset.id, operationId: 'gain', parameters: { db: -6 } })
  vi.mocked(audioApi.saveWorkspace).mockResolvedValue({})
  vi.mocked(audioApi.waveform).mockResolvedValue({ peaks: [[[-.2, .2]]], channels: 1, sample_rate: 24000, duration: 2, peak_dbfs: -14, rms_dbfs: -18, clipping_ratio: 0 })
  vi.mocked(audioApi.runs).mockResolvedValue([])
  vi.mocked(audioApi.plan).mockResolvedValue(plan)
  vi.mocked(audioApi.update).mockResolvedValue({ ...asset, regions: [{ name: 'Verse', start: 0, end: 2 }] })
})
afterEach(() => { cleanup(); vi.resetAllMocks(); vi.restoreAllMocks() })
describe('audio editor integration contract', () => {
  it('restores a source and saved parameters without requiring the AuK worker', async () => {
    render(<AudioEditor projectId={null} onModels={() => {}} />)
    await waitFor(() => expect(screen.getByLabelText('開始秒')).toHaveValue(0))
    expect(screen.getByLabelText('終了秒')).toHaveValue(2)
    expect(screen.getByLabelText('ゲイン (dB)')).toHaveValue(-6)
    await waitFor(() => expect(screen.getByRole('button', { name: '編集テイクを作成' })).toBeEnabled())
    expect(audioApi.submit).not.toHaveBeenCalled()
  })
  it('blocks submit when server planning rejects a range', async () => {
    vi.mocked(audioApi.plan).mockRejectedValue(new Error('Input and output exceed the safe budget'))
    render(<AudioEditor projectId={null} onModels={() => {}} />)
    await screen.findByText('Input and output exceed the safe budget')
    expect(screen.getByRole('button', { name: '編集テイクを作成' })).toBeDisabled()
    expect(audioApi.submit).not.toHaveBeenCalled()
  })
  it('saves named ranges to the server and not browser-only storage', async () => {
    render(<AudioEditor projectId={null} onModels={() => {}} />)
    await screen.findByLabelText('開始秒')
    fireEvent.change(screen.getByLabelText('保存する範囲の名前'), { target: { value: 'Verse' } })
    fireEvent.click(screen.getByRole('button', { name: '範囲を保存' }))
    await waitFor(() => expect(audioApi.update).toHaveBeenCalledWith('source', { regions: [{ name: 'Verse', start: 0, end: 2 }] }))
  })
  it('offers retry after bootstrap failure and never enables a stale submit', async () => {
    vi.mocked(audioApi.assets).mockRejectedValueOnce(new Error('offline'))
    render(<AudioEditor projectId={null} onModels={() => {}} />)
    await screen.findByText('offline')
    expect(screen.getByRole('button', { name: '編集テイクを作成' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: '読み込みを再試行' }))
    await waitFor(() => expect(screen.getByRole('button', { name: '編集テイクを作成' })).toBeEnabled())
  })
})
