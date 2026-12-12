import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { ComparePlayer } from './ComparePlayer'

beforeEach(() => {
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(function (this: HTMLMediaElement) {
    Object.defineProperty(this, 'paused', { configurable: true, value: false }); return Promise.resolve()
  })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(function (this: HTMLMediaElement) {
    Object.defineProperty(this, 'paused', { configurable: true, value: true })
  })
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})
})
afterEach(() => { cleanup(); vi.restoreAllMocks() })
function player(label: string, duration: number) {
  const audio = screen.getByLabelText(label) as HTMLAudioElement
  Object.defineProperty(audio, 'duration', { configurable: true, value: duration })
  Object.defineProperty(audio, 'readyState', { configurable: true, value: 1 })
  return audio
}
describe('bounded A/B playback', () => {
  it('stops full ripple output at its actual edited duration rather than the original range end', () => {
    render(<ComparePlayer sourceUrl="/source" resultUrl="/result" start={5} end={15} fullResult resultSeconds={20} />)
    const source = player('編集前の音声', 40), result = player('編集後の音声', 50)
    fireEvent.click(screen.getByRole('button', { name: 'B · 編集結果' }))
    expect(result.currentTime).toBe(5)
    result.currentTime = 16; fireEvent.timeUpdate(result)
    expect(result.paused).toBe(false)
    result.currentTime = 25; fireEvent.timeUpdate(result)
    expect(result.paused).toBe(true)
    expect(source.paused).toBe(true)
  })
  it('switches A/B at the same relative timestamp and loops only the source range', () => {
    render(<ComparePlayer sourceUrl="/source" resultUrl="/result" start={5} end={10} resultSeconds={5} />)
    const source = player('編集前の音声', 30), result = player('編集後の音声', 5)
    fireEvent.click(screen.getByRole('button', { name: 'A · 元の選択範囲' }))
    source.currentTime = 7
    fireEvent.click(screen.getByRole('button', { name: 'B · 編集結果' }))
    expect(result.currentTime).toBe(2); expect(source.paused).toBe(true)
    fireEvent.click(screen.getByLabelText('範囲ループ'))
    fireEvent.click(screen.getByRole('button', { name: 'A · 元の選択範囲' }))
    source.currentTime = 10; fireEvent.timeUpdate(source)
    expect(source.currentTime).toBe(5)
  })
  it('invalidates a delayed metadata callback when another side is requested', () => {
    render(<ComparePlayer sourceUrl="/source" resultUrl="/result" start={1} end={3} />)
    const source = player('編集前の音声', 5), result = player('編集後の音声', 2)
    Object.defineProperty(source, 'readyState', { configurable: true, value: 0 })
    fireEvent.click(screen.getByRole('button', { name: 'A · 元の選択範囲' }))
    fireEvent.click(screen.getByRole('button', { name: 'B · 編集結果' }))
    fireEvent.loadedMetadata(source)
    expect(source.paused).toBe(true); expect(result.paused).toBe(false)
  })
  it('invalidates a pending button request when the other native player starts', () => {
    render(<ComparePlayer sourceUrl="/source" resultUrl="/result" start={1} end={3} />)
    const source = player('編集前の音声', 5), result = player('編集後の音声', 2)
    Object.defineProperty(source, 'readyState', { configurable: true, value: 0 })
    fireEvent.click(screen.getByRole('button', { name: 'A · 元の選択範囲' }))
    fireEvent.play(result)
    fireEvent.loadedMetadata(source)
    expect(source.paused).toBe(true)
  })
  it('auditions the removal join rather than a nonexistent output segment', () => {
    render(<ComparePlayer sourceUrl="/source" resultUrl="/result" start={5} end={10} fullResult resultSeconds={0} />)
    player('編集前の音声', 30)
    const result = player('編集後の音声', 25)
    fireEvent.click(screen.getByRole('button', { name: 'B · 削除位置の前後' }))
    expect(result.currentTime).toBe(4.5)
    result.currentTime = 5.5; fireEvent.timeUpdate(result)
    expect(result.paused).toBe(true)
  })
})
