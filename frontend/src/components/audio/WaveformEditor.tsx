import { useRef, useState, type PointerEvent } from 'react'
import { seconds, type WaveformData } from './audioApi'

export function WaveformEditor({ data, start, end, onChange, zoom: savedZoom, onZoomChange }: { data: WaveformData; start: number; end: number; onChange: (start: number, end: number) => void; zoom?: number; onZoomChange?: (zoom: number) => void }) {
  const [localZoom, setLocalZoom] = useState(1)
  const zoom = savedZoom ?? localZoom
  const setZoom = onZoomChange ?? setLocalZoom
  const anchor = useRef<number | null>(null)
  const duration = data.duration
  const width = 1200
  const height = data.channels * 90
  const timeAt = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    return Math.min(duration, Math.max(0, (event.clientX - box.left) / box.width * duration))
  }
  function select(a: number, b: number) {
    const low = Math.min(a, b), high = Math.max(a, b)
    if (high - low >= .01) onChange(Math.min(duration, Number(low.toFixed(3))), Math.min(duration, Number(high.toFixed(3))))
  }
  return <div className="waveform-editor">
    <div className="ae-row"><span>ドラッグで範囲選択 · {seconds(start)} — {seconds(end)}</span><label>ズーム <input aria-label="波形ズーム" type="range" min="1" max="8" step="1" value={zoom} onChange={event => setZoom(Number(event.target.value))} /></label></div>
    <div className="ae-wave-scroll"><div style={{ width: `${zoom * 100}%` }}>
      <svg className="ae-wave" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label="音声波形。範囲は下の開始秒と終了秒でも指定できます"
        onPointerDown={event => { anchor.current = timeAt(event); event.currentTarget.setPointerCapture?.(event.pointerId) }}
        onPointerMove={event => { if (anchor.current !== null) select(anchor.current, timeAt(event)) }}
        onPointerUp={event => { if (anchor.current !== null) select(anchor.current, timeAt(event)); anchor.current = null; event.currentTarget.releasePointerCapture?.(event.pointerId) }}
        onPointerCancel={() => { anchor.current = null }}>
        <rect className="ae-selection" x={start / duration * width} y="0" width={(end - start) / duration * width} height={height} />
        {Array.from({ length: data.channels }, (_, channel) => <g key={channel}>
          <line className="ae-zero" x1="0" x2={width} y1={channel * 90 + 45} y2={channel * 90 + 45} />
          <path className="ae-wave-path" d={data.peaks.map((bucket, index) => {
            const pair = bucket[channel] ?? [0, 0], x = index / data.peaks.length * width
            return `M${x.toFixed(1)},${(channel * 90 + 45 - Math.max(-1, Math.min(1, pair[1])) * 42).toFixed(1)}V${(channel * 90 + 45 - Math.max(-1, Math.min(1, pair[0])) * 42).toFixed(1)}`
          }).join(' ')} />
        </g>)}
        {[start, end].map((t, i) => <line key={i} className="ae-cursor" x1={t / duration * width} x2={t / duration * width} y1="0" y2={height} />)}
      </svg>
      <div className="ae-row ae-axis"><span>0:00</span><span>{seconds(duration / 2)}</span><span>{seconds(duration)}</span></div>
    </div></div>
  </div>
}
