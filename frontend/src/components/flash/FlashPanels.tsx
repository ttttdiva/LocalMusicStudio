import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../api'
import type { AceMusicStatus } from '../../types'
import { HelpPopover } from '../HelpPopover'

const SAMPLE_RATE = 48000
const CHUNK_FRAMES = SAMPLE_RATE * 8
const TERMINAL = new Set(['complete', 'stopped', 'failed'])

/** Decode the official `/pcm` body: float32 LE, stereo interleaved, 48 kHz. */
export function pcmToChannels(buffer: ArrayBuffer): [Float32Array<ArrayBuffer>, Float32Array<ArrayBuffer>] {
  const samples = new Float32Array(buffer, 0, Math.floor(buffer.byteLength / 4))
  const frames = Math.floor(samples.length / 2)
  const left = new Float32Array(new ArrayBuffer(frames * 4))
  const right = new Float32Array(new ArrayBuffer(frames * 4))
  for (let index = 0; index < frames; index += 1) {
    left[index] = samples[index * 2]
    right[index] = samples[index * 2 + 1]
  }
  return [left, right]
}

/**
 * Plays a Flash song while the official service is still writing it.
 * Audio is read from the service's documented PCM endpoint through the 74
 * read-only proxy; the finished take is still saved as a normal artifact.
 */
export function FlashLivePreview({ sessionId, active }: { sessionId: string; active: boolean }) {
  const [available, setAvailable] = useState(0)
  const [status, setStatus] = useState<string>('running')
  const [playing, setPlaying] = useState(false)
  const [played, setPlayed] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const sinceRef = useRef(0)
  const availableRef = useRef(0)
  const contextRef = useRef<AudioContext | null>(null)
  const fetchedRef = useRef(0)
  const scheduleRef = useRef(0)
  const startedAtRef = useRef(0)
  const abortRef = useRef<AbortController | null>(null)
  const pumpingRef = useRef(false)

  useEffect(() => {
    sinceRef.current = 0
    availableRef.current = 0
    setAvailable(0)
    setStatus('running')
  }, [sessionId])

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const page = await api.getAceMusicLiveEvents(sessionId, sinceRef.current)
        if (cancelled) return
        for (const event of page.events) {
          sinceRef.current = Math.max(sinceRef.current, event.seq)
          if (event.event === 'audio' && typeof event.end === 'number') availableRef.current = Math.max(availableRef.current, event.end)
        }
        // The proxy reports how far it read, including filtered-out events.
        if (typeof page.since === 'number') sinceRef.current = Math.max(sinceRef.current, page.since)
        setAvailable(availableRef.current)
        setStatus(page.status)
        if (TERMINAL.has(page.status)) return
      } catch (exc) {
        if (!cancelled) setError(exc instanceof Error ? exc.message : String(exc))
      }
      if (!cancelled) timer = window.setTimeout(poll, 1000)
    }
    if (active || playing) void poll()
    return () => { cancelled = true; if (timer) window.clearTimeout(timer) }
  }, [sessionId, active, playing])

  const stop = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    void contextRef.current?.close()
    contextRef.current = null
    pumpingRef.current = false
    setPlaying(false)
  }, [])

  useEffect(() => () => stop(), [stop])

  const pump = useCallback(async () => {
    if (pumpingRef.current) return
    pumpingRef.current = true
    try {
      while (contextRef.current && fetchedRef.current < availableRef.current) {
        const context = contextRef.current
        const start = fetchedRef.current
        const end = Math.min(availableRef.current, start + CHUNK_FRAMES)
        abortRef.current = new AbortController()
        const body = await api.getAceMusicPcm(sessionId, start, end, abortRef.current.signal)
        if (!contextRef.current) return
        const [left, right] = pcmToChannels(body)
        if (!left.length) break
        const buffer = context.createBuffer(2, left.length, SAMPLE_RATE)
        buffer.copyToChannel(left, 0)
        buffer.copyToChannel(right, 1)
        const source = context.createBufferSource()
        source.buffer = buffer
        source.connect(context.destination)
        // Leave a short gap instead of overlapping when generation falls behind playback.
        if (scheduleRef.current < context.currentTime + 0.05) scheduleRef.current = context.currentTime + 0.15
        source.start(scheduleRef.current)
        scheduleRef.current += buffer.duration
        fetchedRef.current = start + left.length
      }
    } catch (exc) {
      if (!(exc instanceof DOMException && exc.name === 'AbortError')) setError(exc instanceof Error ? exc.message : String(exc))
    } finally {
      pumpingRef.current = false
    }
  }, [sessionId])

  useEffect(() => {
    if (playing) void pump()
  }, [available, playing, pump])

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      const context = contextRef.current
      if (context) setPlayed(Math.max(0, context.currentTime - startedAtRef.current))
    }, 250)
    return () => window.clearInterval(timer)
  }, [playing])

  const start = () => {
    setError(null)
    const Context = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!Context) { setError('This browser cannot play live audio.'); return }
    const context = new Context({ sampleRate: SAMPLE_RATE })
    contextRef.current = context
    fetchedRef.current = 0
    scheduleRef.current = context.currentTime + 0.2
    startedAtRef.current = context.currentTime + 0.2
    setPlayed(0)
    setPlaying(true)
  }

  const generatedSeconds = available / SAMPLE_RATE
  return <div className="flash-live" aria-label="Live preview">
    <div className="flash-live-row">
      <span className="eyebrow">LIVE PREVIEW</span>
      <strong>{generatedSeconds.toFixed(1)}s generated</strong>
      <span className="muted">{TERMINAL.has(status) ? `song ${status}` : 'writing…'}{playing ? ` · playing ${Math.min(played, generatedSeconds).toFixed(1)}s` : ''}</span>
      {playing
        ? <button type="button" className="secondary-button compact" onClick={stop}>Stop listening</button>
        : <button type="button" className="secondary-button compact" onClick={start} disabled={available <= 0}>Listen while generating</button>}
      <HelpPopover label="Live preview"><p>公式サービスが書き出した区間をそのまま再生します（48 kHz・ラウドネス調整前のプレビュー）。</p><p>完成した曲は通常のTakeとして保存され、ここでの再生は保存内容に影響しません。</p></HelpPopover>
    </div>
    {error ? <span className="field-hint" role="alert">{error}</span> : null}
  </div>
}

/** Runtime/model readiness of the official service and its own web page. */
export function FlashRuntimeCard({ backendConnected }: { backendConnected: boolean }) {
  const [status, setStatus] = useState<AceMusicStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const refresh = useCallback(async () => {
    if (!backendConnected) return
    try { setStatus(await api.getAceMusicStatus()); setError(null) }
    catch (exc) { setError(exc instanceof Error ? exc.message : String(exc)) }
  }, [backendConnected])
  useEffect(() => {
    void refresh()
    const timer = window.setInterval(() => { void refresh() }, 10000)
    return () => window.clearInterval(timer)
  }, [refresh])
  const service = status?.service
  const ready = Boolean(status?.runtime.installed && status?.models.loadable)
  return <section className="panel flash-runtime-panel" aria-label="ACE Music runtime">
    <div className="panel-heading compact-heading"><div><span className="section-kicker">RUNTIME</span><h2>ACE Music service<HelpPopover label="ACE Music service"><p>Flashは公式の acemusic サービス（ローカルHTTP API）で推論します。最初の生成時に自動で起動・ロードし、Models &amp; Runtimes の Unload で停止してGPUメモリを解放します。</p><p>起動中は同じサービスの公式Web UIも開けます。モデルは同じフォルダを共有し、重複読み込みはしません。</p></HelpPopover></h2></div></div>
    <p className="flash-attribution">Powered by <a href="https://acemusic.ai" target="_blank" rel="noreferrer">ACE Music</a></p>
    {error ? <p className="field-hint" role="alert">{error}</p> : null}
    {status ? <div className="flash-runtime-facts">
      <span>Runtime <strong>{status.runtime.installed ? `acemusic ${status.runtime.version}` : 'not installed'}</strong></span>
      <span>Weights <strong>{status.models.loadable ? (status.models.complete ? 'BF16 verified' : 'BF16 (drafter missing)') : `incomplete (${status.models.missing.length} missing)`}</strong></span>
      <span>Service <strong>{service?.running ? `${service.readiness ?? 'running'}${service.flash_precision ? ` · ${service.flash_precision}` : ''}${service.lm_backend ? ` · ${service.lm_backend}` : ''}` : 'stopped (starts on first render)'}</strong></span>
      {status.official_ui_url ? <a className="secondary-button compact" href={status.official_ui_url} target="_blank" rel="noreferrer">Open official ACE Music UI ↗</a> : null}
      {!ready ? <span className="field-hint" role="status">{!status.runtime.installed ? 'Run scripts/setup_acemusic.py to install the official runtime.' : 'Complete the model folder before rendering.'}</span> : null}
    </div> : <p className="muted">Checking runtime…</p>}
  </section>
}
