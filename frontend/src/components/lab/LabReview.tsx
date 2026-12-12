import { useEffect, useState } from 'react'
import { HelpPopover } from '../HelpPopover'
import type { LabComparisonItemRecord, LabReviewRecord } from './labTypes'
import { reviewForItem } from './labTypes'

export interface LabReviewProps {
  item: LabComparisonItemRecord
  onSave: (itemId: string, review: LabReviewRecord, previous: LabReviewRecord) => Promise<boolean>
}

/** Human review controls stay local until the operator explicitly saves. */
export function LabReview({ item, onSave }: LabReviewProps) {
  const initial = reviewForItem(item)
  const [draft, setDraft] = useState<LabReviewRecord>(initial)
  const [saving, setSaving] = useState(false)

  useEffect(() => { setDraft(reviewForItem(item)) }, [item.review?.rating, item.review?.note, item.review?.favorite])

  const save = async () => {
    setSaving(true)
    const ok = await onSave(item.id, draft, initial)
    if (!ok) setDraft(initial)
    setSaving(false)
  }

  return (
    <section className="lab-review" aria-label={`Review ${item.label || item.title || item.id}`}>
      <div className="lab-review-heading"><span className="section-kicker">HUMAN REVIEW</span><HelpPopover label="Human review">Stored on this comparison record.</HelpPopover></div>
      <div className="lab-rating" role="radiogroup" aria-label={`Rating for ${item.label || item.title || item.id}`}>
        {[1, 2, 3, 4, 5].map((rating) => (
          <button
            key={rating}
            type="button"
            role="radio"
            aria-checked={draft.rating === rating}
            className={draft.rating === rating ? 'active' : ''}
            onClick={() => setDraft((value) => ({ ...value, rating }))}
            aria-label={`Rate ${rating} of 5`}
          >★</button>
        ))}
      </div>
      <label className="lab-note">
        Note
        <textarea aria-label={`Review note for ${item.label || item.title || item.id}`} rows={2} maxLength={4000} value={String(draft.note ?? '')} onChange={(event) => setDraft((value) => ({ ...value, note: event.target.value }))} placeholder="What works or needs another pass?" />
      </label>
      <div className="lab-review-actions">
        <button type="button" className={`quiet-button ${draft.favorite ? 'is-favorite' : ''}`} aria-pressed={Boolean(draft.favorite)} onClick={() => setDraft((value) => ({ ...value, favorite: !value.favorite }))}>{draft.favorite ? '★ Favorited' : '☆ Favorite'}</button>
        <button type="button" className="secondary-button" onClick={save} disabled={saving}>{saving ? 'Saving…' : 'Save review'}</button>
      </div>
    </section>
  )
}
