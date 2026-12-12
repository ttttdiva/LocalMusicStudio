import type { JsonRecord, LabComparisonItemRecord } from './labTypes'

function finiteNumber(value: unknown): number | null {
  const number = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : NaN
  return Number.isFinite(number) ? number : null
}

function firstNumber(records: Array<JsonRecord | null | undefined>, keys: string[]): number | null {
  for (const record of records) {
    if (!record) continue
    for (const key of keys) {
      const number = finiteNumber(record[key])
      if (number != null) return number
    }
  }
  return null
}

function formatSeconds(value: number | null): string {
  return value == null ? '—' : `${value.toFixed(value >= 100 ? 0 : 2)} s`
}

function formatRtf(value: number | null): string {
  return value == null ? '—' : `${value.toFixed(3)}×`
}

export function LabMetrics({ item }: { item: LabComparisonItemRecord }) {
  const timing = item.timing && typeof item.timing === 'object' ? item.timing : null
  const metrics = item.metrics && typeof item.metrics === 'object' ? item.metrics : null
  const audio = item.audio && typeof item.audio === 'object' ? item.audio : null
  const duration = finiteNumber(item.artifact_duration_seconds) ?? firstNumber([audio, metrics, timing, item.snapshot], ['duration', 'actual_duration', 'duration_seconds', 'audio_duration_seconds', 'artifact_duration_seconds'])
  const generation = finiteNumber(item.run_generation_seconds) ?? firstNumber([metrics, timing], ['generation_seconds', 'generation_time_seconds', 'elapsed_seconds', 'wall_seconds', 'run_generation_seconds'])
  const rtf = finiteNumber(item.rtf) ?? finiteNumber(item.run_real_time_factor) ?? firstNumber([metrics, timing], ['rtf', 'real_time_factor', 'run_real_time_factor'])
  const gpu = item.gpu_metrics && typeof item.gpu_metrics === 'object' ? item.gpu_metrics : {}
  const gpuRecord: JsonRecord = {
    ...gpu,
    ...(item.gpu_peak_allocated_bytes != null ? { gpu_peak_allocated_bytes: item.gpu_peak_allocated_bytes } : {}),
    ...(item.gpu_peak_reserved_bytes != null ? { gpu_peak_reserved_bytes: item.gpu_peak_reserved_bytes } : {}),
    ...(item.gpu_measurement_source ? { gpu_measurement_source: item.gpu_measurement_source } : {}),
  }
  const gpuValues = Object.entries(gpuRecord).filter(([, value]) => value != null && value !== '')
  return (
    <section className="lab-metrics" aria-label="Measured metrics">
      <div><span>Duration</span><strong>{formatSeconds(duration)}</strong></div>
      <div><span>Generation time</span><strong>{formatSeconds(generation)}</strong></div>
      <div><span>RTF</span><strong>{formatRtf(rtf)}</strong></div>
      <div className="lab-gpu-metric">
        <span>Measured GPU</span>
        {gpuValues.length ? <strong>{gpuValues.map(([key, value]) => <span key={key}>{key.replaceAll('_', ' ')}: {typeof value === 'number' ? value.toFixed(2) : String(value)}</span>)}</strong> : <strong className="muted">Not measured</strong>}
      </div>
    </section>
  )
}
