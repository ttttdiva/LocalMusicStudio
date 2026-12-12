import { AudioPlayer } from '../AudioPlayer'
import { mediaUrl } from '../audio/audioApi'
import { LabMetrics } from './LabMetrics'
import { LabProvenance } from './LabProvenance'
import { LabReview } from './LabReview'
import type { LabComparisonItemRecord, LabReviewRecord } from './labTypes'

interface Props {
  item: LabComparisonItemRecord
  index: number
  winner: boolean
  adopted: boolean
  onSaveReview: (itemId: string, review: LabReviewRecord, previous: LabReviewRecord) => Promise<boolean>
  onChooseWinner: (itemId: string) => void
  onAdopt: (itemId: string, adopted: boolean) => void
}

function managedAudioUrl(item: LabComparisonItemRecord): string | null {
  if (typeof item.audio_url === 'string' && item.audio_url) return item.audio_url
  if (typeof item.download_url === 'string' && item.download_url) return item.download_url
  const audio = item.audio && typeof item.audio === 'object' ? item.audio : {}
  const nested = audio.audio_url ?? audio.download_url ?? audio.url
  if (typeof nested === 'string' && nested) return nested
  if (item.artifact_id) return `/api/artifacts/${encodeURIComponent(item.artifact_id)}/download`
  return null
}

function title(item: LabComparisonItemRecord, index: number): string {
  return String(item.label || item.title || item.candidate_id || `Candidate ${index + 1}`)
}

export function ComparisonItem({ item, index, winner, adopted, onSaveReview, onChooseWinner, onAdopt }: Props) {
  const itemTitle = title(item, index)
  const path = managedAudioUrl(item)
  const source = path ? mediaUrl(path) : null
  return (
    <article className={`panel lab-comparison-item ${winner ? 'winner' : ''} ${adopted ? 'adopted' : ''}`} data-testid={`lab-item-${item.id}`} aria-label={`Comparison candidate ${itemTitle}`}>
      <div className="lab-item-heading">
        <div><span className="section-kicker">CANDIDATE {index + 1}</span><h3>{itemTitle}</h3><code>{item.id}</code></div>
        <div className="lab-item-badges">{winner ? <span className="status-badge good">Winner</span> : null}{adopted ? <span className="status-badge good">Adopted</span> : null}</div>
      </div>
      {source ? <AudioPlayer src={source} title={`${itemTitle} · managed audio`} metadata={item.audio && typeof item.audio === 'object' ? { actual_duration: Number(item.audio.duration) || undefined } : undefined} /> : <p className="muted lab-audio-missing">Managed audio is not available for this candidate.</p>}
      <LabMetrics item={item} />
      <div className="lab-item-actions">
        <button type="button" className={winner ? 'secondary-button is-selected' : 'secondary-button'} aria-pressed={winner} onClick={() => onChooseWinner(item.id)}>{winner ? 'Winner selected' : 'Use as winner'}</button>
        <button type="button" className={adopted ? 'quiet-button is-selected' : 'quiet-button'} aria-pressed={adopted} onClick={() => onAdopt(item.id, !adopted)}>{adopted ? 'Undo adoption' : 'Adopt candidate'}</button>
        {source ? <a className="secondary-button compact" href={source} download aria-label={`Download ${itemTitle}`}>Download</a> : null}
      </div>
      <LabReview item={item} onSave={onSaveReview} />
      <LabProvenance item={item} />
    </article>
  )
}
