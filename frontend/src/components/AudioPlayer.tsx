import { useEffect, useRef, useState } from 'react'
import type { AudioMetadata } from '../types'
import { formatSeconds } from '../validators'

type Props = {
  src?: string | null
  metadata?: AudioMetadata
  title?: string
}

/**
 * Decorative seek timeline. The bars are deterministic visual cues only; they
 * are not derived from measured audio peaks. The native audio element remains the source
 * of truth for playback and duration.
 */
export function SeekTimeline({ progress, onSeek }: { progress: number; onSeek?: (ratio: number) => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent))) return
    const dpr = window.devicePixelRatio || 1
    const width = Math.max(320, canvas.clientWidth || 640)
    const height = 86
    canvas.width = width * dpr
    canvas.height = height * dpr
    const context = canvas.getContext('2d')
    if (!context) return
    context.scale(dpr, dpr)
    context.clearRect(0, 0, width, height)
    const gradient = context.createLinearGradient(0, 0, width, 0)
    gradient.addColorStop(0, '#8d7aff')
    gradient.addColorStop(0.5, '#55d6be')
    gradient.addColorStop(1, '#fbca64')
    // Decorative timeline cues only; these bars are intentionally not derived from the audio signal.
    const bars = Math.floor(width / 5)
    for (let i = 0; i < bars; i += 1) {
      const wave = Math.sin(i * 0.47) * 0.18 + Math.sin(i * 0.13) * 0.19 + 0.58
      const barHeight = Math.max(8, wave * height * 0.78)
      const x = i * 5 + 1
      context.fillStyle = i / bars <= progress ? gradient : 'rgba(139, 154, 178, .28)'
      context.beginPath()
      context.roundRect(x, (height - barHeight) / 2, 3, barHeight, 2)
      context.fill()
    }
  }, [progress])

  return (
    <button
      className="seek-timeline"
      type="button"
      aria-label="Seek timeline"
      disabled={!onSeek}
      onClick={(event) => {
        const rect = event.currentTarget.getBoundingClientRect()
        if (rect.width > 0) onSeek?.(Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)))
      }}
    >
      <canvas ref={canvasRef} aria-hidden="true" />
    </button>
  )
}

export function pauseOtherAudio(selected: HTMLAudioElement) {
  selected.ownerDocument.querySelectorAll('audio').forEach(audio => {
    if (audio !== selected && !audio.paused) audio.pause()
  })
}

export function AudioPlayer({ src, metadata, title = 'Latest render' }: Props) {
  const audioRef = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [current, setCurrent] = useState(0)
  const [mediaDuration, setMediaDuration] = useState<number | null>(null)
  const [volume, setVolume] = useState(0.9)
  const [error, setError] = useState('')
  const duration = mediaDuration ?? metadata?.actual_duration ?? 0

  useEffect(() => {
    setPlaying(false)
    setCurrent(0)
    setMediaDuration(null)
    setError('')
  }, [src])
  useEffect(() => {
    if (audioRef.current) audioRef.current.volume = volume
  }, [src, volume])

  const toggle = async () => {
    const audio = audioRef.current
    if (!audio || !src) return
    setError('')
    if (audio.paused) {
      try {
        await audio.play()
      } catch {
        if (audio === audioRef.current && audio.paused) setError('Audio playback failed. Try playing again.')
      }
    } else {
      audio.pause()
    }
  }
  const seek = (time: number) => {
    const audio = audioRef.current
    if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) return
    audio.currentTime = Math.max(0, Math.min(time, audio.duration))
    setCurrent(audio.currentTime)
  }

  return (
    <section className="audio-player" aria-label="Audio player">
      <div className="player-heading">
        <div>
          <span className="eyebrow">Now available</span>
          <h3>{title}</h3>
        </div>
        {src ? (
          <a className="button secondary compact" href={src} download aria-label="Download WAV">
            ↓ Download WAV
          </a>
        ) : null}
      </div>
      <SeekTimeline progress={duration > 0 ? Math.min(1, current / duration) : 0}
        onSeek={src && mediaDuration ? ratio => seek(ratio * mediaDuration) : undefined} />
      <div className="player-controls">
        <button className="play-button" type="button" onClick={toggle} disabled={!src} aria-label={playing ? 'Pause' : 'Play'}>
          {playing ? '❚❚' : '▶'}
        </button>
        <span className="timecode">{formatSeconds(current)}</span>
        <input
          className="seekbar"
          type="range"
          min="0"
          max={duration || 1}
          step="0.01"
          value={Math.min(current, duration || 1)}
          onChange={event => seek(Number(event.target.value))}
          aria-label="Seek audio"
          disabled={!src || !mediaDuration}
        />
        <span className="timecode">{formatSeconds(duration)}</span>
        <label className="volume-control" title="Volume">
          <span aria-hidden="true">◖</span>
          <input type="range" min="0" max="1" step="0.01" value={volume}
            onChange={event => setVolume(Number(event.target.value))} aria-label="Volume" disabled={!src} />
        </label>
      </div>
      <audio
        key={src}
        ref={audioRef}
        src={src ?? undefined}
        preload="metadata"
        onDurationChange={event => setMediaDuration(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : null)}
        onLoadedMetadata={event => setMediaDuration(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : null)}
        onTimeUpdate={(event) => setCurrent(event.currentTarget.currentTime)}
        onPlay={event => { setPlaying(true); setError(''); pauseOtherAudio(event.currentTarget) }}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onError={() => { setPlaying(false); setError('Audio could not be loaded.') }}
      />
      {error && <p role="alert">{error}</p>}
      {!src ? <p className="muted player-empty">Your next render will appear here.</p> : null}
    </section>
  )
}
