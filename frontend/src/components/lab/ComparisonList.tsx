import type { LabComparisonRecord } from './labTypes'

interface Props {
  comparisons: LabComparisonRecord[]
  selectedId: string
  loading?: boolean
  onSelect: (id: string) => void
}

/** Server-backed saved-comparison list. */
export function ComparisonList({ comparisons, selectedId, loading, onSelect }: Props) {
  return (
    <aside className="panel lab-comparison-list" aria-label="Saved comparisons">
      <div className="panel-heading compact-heading"><div><span className="section-kicker">SERVER RECORDS</span><h2>Saved comparisons</h2></div><span className="history-total">{comparisons.length}</span></div>
      {loading ? <p className="muted">Loading comparisons…</p> : comparisons.length ? <div className="lab-saved-list">{comparisons.map((saved) => <button key={saved.id} type="button" className={`lab-saved-item ${saved.id === selectedId ? 'active' : ''}`} onClick={() => onSelect(saved.id)} aria-current={saved.id === selectedId ? 'true' : undefined}><strong>{saved.title || saved.name || `Comparison ${saved.id.slice(0, 8)}`}</strong><small>{saved.kind || 'engine'} · {saved.items?.length ?? 0} candidates</small><code>{saved.id}</code></button>)}</div> : <p className="muted">No comparisons yet. Select candidates and create the first record.</p>}
    </aside>
  )
}
