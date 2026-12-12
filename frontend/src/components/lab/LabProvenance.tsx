import type { LabComparisonItemRecord } from './labTypes'

/** Exact server snapshot; intentionally no client-side reinterpretation. */
export function LabProvenance({ item }: { item: LabComparisonItemRecord }) {
  const provenance = item.provenance && typeof item.provenance === 'object' ? item.provenance : {}
  return (
    <details className="lab-provenance">
      <summary>Exact provenance</summary>
      <div className="lab-provenance-summary">
        <span>Snapshot SHA <code>{item.snapshot_sha256 || 'not reported'}</code></span>
        <span>Basis SHA <code>{item.basis_sha256 || 'not reported'}</code></span>
      </div>
      <pre>{JSON.stringify(provenance, null, 2)}</pre>
    </details>
  )
}
