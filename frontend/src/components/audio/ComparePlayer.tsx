import { useEffect, useRef, useState } from 'react'
import { pauseOtherAudio } from '../AudioPlayer'
import { HelpPopover } from '../HelpPopover'
import { mediaUrl } from './audioApi'

export function ComparePlayer({ sourceUrl, resultUrl, start, end, fullResult = false, resultSeconds, loop: savedLoop, onLoopChange }: {
  sourceUrl?: string; resultUrl?: string; start: number; end: number; fullResult?: boolean; resultSeconds?: number; loop?: boolean; onLoopChange?: (loop: boolean) => void
}) {
  const a = useRef<HTMLAudioElement>(null), b = useRef<HTMLAudioElement>(null)
  const intent = useRef(0)
  const pending = useRef<(() => void) | null>(null)
  const [localLoop, setLocalLoop] = useState(false)
  const loop = savedLoop ?? localLoop
  const setLoop = onLoopChange ?? setLocalLoop
  const [error, setError] = useState('')
  const removed = fullResult && resultSeconds === 0
  const cancelPending = () => {
    intent.current++
    pending.current?.()
    pending.current = null
  }

  useEffect(() => {
    cancelPending()
    a.current?.pause(); b.current?.pause(); setError('')
    return () => { cancelPending(); a.current?.pause(); b.current?.pause() }
  }, [sourceUrl, resultUrl, start, end, fullResult, resultSeconds])

  function bounds(side: 'a' | 'b', player: HTMLAudioElement) {
    const duration = Number.isFinite(player.duration) ? player.duration : Infinity
    // A removal has no output segment. Audition its join with a small amount
    // of surrounding audio instead of claiming the deleted span still exists.
    const begin = side === 'a' ? start : removed ? Math.max(0, start - .5) : fullResult ? start : 0
    const stop = side === 'a' ? end : removed ? start + .5 : fullResult ? start + (resultSeconds ?? end - start) : duration
    return [Math.min(Math.max(0, begin), duration), Math.min(Math.max(begin, stop), duration)] as const
  }
  const play = (side: 'a' | 'b') => {
    const next = side === 'a' ? a.current : b.current
    const previous = side === 'a' ? b.current : a.current
    if (!next) return
    cancelPending()
    const request = intent.current
    setError('')
    let relative = 0
    if (previous && !previous.paused) relative = Math.max(0, previous.currentTime - bounds(side === 'a' ? 'b' : 'a', previous)[0])
    previous?.pause()
    const apply = () => {
      if (request !== intent.current) return
      const [begin, stop] = bounds(side, next)
      if (!(stop > begin)) { setError('この位置には再生できる音声がありません。'); return }
      next.currentTime = Math.min(begin + relative, Math.max(begin, stop - .001))
      void next.play().catch(() => { if (request === intent.current) setError('再生できませんでした。ファイルの読み込み状態を確認してください。') })
    }
    if (next.readyState >= 1) apply()
    else {
      const loaded = () => { pending.current = null; apply() }
      next.addEventListener('loadedmetadata', loaded, { once: true })
      pending.current = () => next.removeEventListener('loadedmetadata', loaded)
      next.load()
    }
  }
  function onPlay(side: 'a' | 'b') {
    const player = side === 'a' ? a.current : b.current
    if (!player) return
    cancelPending()
    setError('')
    pauseOtherAudio(player)
    const [begin, stop] = bounds(side, player)
    if (player.currentTime < begin || player.currentTime >= stop) player.currentTime = begin
  }
  function onError() {
    cancelPending()
    setError('比較する音声を読み込めませんでした。')
  }
  function onTimeUpdate(side: 'a' | 'b') {
    const player = side === 'a' ? a.current : b.current
    if (!player || player.paused) return
    const [begin, stop] = bounds(side, player)
    if (stop > begin && player.currentTime >= stop) {
      if (loop) { player.currentTime = begin; void player.play().catch(() => {}) }
      else player.pause()
    }
  }
  return <section className="ae-card ae-compare"><div className="ae-row"><h3>A/B試聴<HelpPopover label="A/B試聴">{removed ? '削除結果は接続位置の前後0.5秒を試聴します。' : 'A/Bボタンで同じ相対位置から切替。話速変更など長さが異なる結果は、音節位置が一致しない場合があります。'}</HelpPopover></h3><label><input type="checkbox" checked={loop} onChange={event => setLoop(event.target.checked)} /> 範囲ループ</label></div>
    <div className="ae-players">
      <div><button type="button" disabled={!sourceUrl} onClick={() => play('a')}>A · 元の選択範囲</button><audio ref={a} src={sourceUrl ? mediaUrl(sourceUrl) : undefined} controls preload="metadata"
        aria-label="編集前の音声" onPlay={() => onPlay('a')} onTimeUpdate={() => onTimeUpdate('a')} onError={onError}
        onEnded={() => { if (loop) play('a') }} /></div>
      <div><button type="button" disabled={!resultUrl} onClick={() => play('b')}>B · {removed ? '削除位置の前後' : '編集結果'}</button><audio ref={b} src={resultUrl ? mediaUrl(resultUrl) : undefined} controls preload="metadata"
        aria-label="編集後の音声" onPlay={() => onPlay('b')} onTimeUpdate={() => onTimeUpdate('b')} onError={onError}
        onEnded={() => { if (loop) play('b') }} /></div>
    </div>{error && <p role="alert">{error}</p>}
  </section>
}
