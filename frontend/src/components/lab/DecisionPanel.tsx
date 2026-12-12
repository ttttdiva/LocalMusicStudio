import { useEffect, useMemo, useState } from 'react'
import { HelpPopover } from '../HelpPopover'
import type { LabComparisonItemRecord, LabDecisionRecord } from './labTypes'

interface Props {
  items: LabComparisonItemRecord[]
  decision?: LabDecisionRecord | null
  adoptions: string[]
  onWinner: (itemId: string, note: string) => Promise<boolean>
  onAdoption: (itemId: string, adopted: boolean, note: string) => Promise<boolean>
}

export function DecisionPanel({ items, decision, adoptions, onWinner, onAdoption }: Props) {
  const [winnerId, setWinnerId] = useState(String(decision?.winner_item_id || decision?.item_id || ''))
  const [note, setNote] = useState(String(decision?.note || ''))
  const [busy, setBusy] = useState<'winner' | 'adoption' | null>(null)
  const selected = useMemo(() => items.find((item) => item.id === winnerId), [items, winnerId])
  const adopted = winnerId ? adoptions.includes(winnerId) : false
  useEffect(() => {
    setWinnerId(String(decision?.winner_item_id || decision?.item_id || ''))
    setNote(String(decision?.note || ''))
  }, [decision?.winner_item_id, decision?.item_id, decision?.note])

  return (
    <section className="panel lab-decision" aria-label="Winner and adoption decision">
      <div className="panel-heading compact-heading"><div><span className="section-kicker">DECISION</span><h2>Winner &amp; adoption<HelpPopover label="Winner and adoption">Winner and adoption are separate durable events. A failed request leaves the previous server state intact.</HelpPopover></h2></div>{selected ? <span className="status-badge good">{adopted ? 'Adopted' : 'Ready to decide'}</span> : null}</div>
      <label>Winner candidate
        <select aria-label="Winner candidate" value={winnerId} onChange={(event) => setWinnerId(event.target.value)}>
          <option value="">Choose a candidate</option>
          {items.map((item, index) => <option key={item.id} value={item.id}>{item.label || item.title || `Candidate ${index + 1}`}</option>)}
        </select>
      </label>
      <label>Decision note
        <textarea aria-label="Decision note" rows={2} maxLength={4000} value={note} onChange={(event) => setNote(event.target.value)} placeholder="Why this is the keeper…" />
      </label>
      <div className="lab-decision-actions">
        <button type="button" className="secondary-button" disabled={!winnerId || busy !== null} onClick={async () => { setBusy('winner'); await onWinner(winnerId, note); setBusy(null) }}>{busy === 'winner' ? 'Saving…' : 'Mark winner'}</button>
        <button type="button" className="primary-button" disabled={!winnerId || busy !== null} onClick={async () => { setBusy('adoption'); await onAdoption(winnerId, !adopted, note); setBusy(null) }}>{busy === 'adoption' ? 'Saving…' : adopted ? 'Undo adoption' : 'Adopt winner'}</button>
      </div>
    </section>
  )
}
