import { useMemo } from 'react'
import { HelpPopover } from '../HelpPopover'
import type { LabCandidateRecord, LabKind, JsonRecord } from './labTypes'

export interface ComparisonBasis {
  engine_id: string
  seed: string
  runtime_profile_id: string
  adapter_asset_id: string
}

interface Props {
  candidates: LabCandidateRecord[]
  selectedIds: string[]
  kind: LabKind
  basis: ComparisonBasis
  onToggle: (candidate: LabCandidateRecord) => void
  onBasisChange: (basis: ComparisonBasis) => void
  onCreate: (selected: LabCandidateRecord[], basis: JsonRecord) => void
  creating?: boolean
}

function candidateLabel(candidate: LabCandidateRecord): string {
  return String(candidate.label || candidate.title || candidate.id)
}

function candidateMeta(candidate: LabCandidateRecord): string {
  const details = [candidate.engine_id, candidate.runtime_profile_id, candidate.resolved_seed ?? candidate.seed ?? candidate.requested_seed]
  return details.filter((value) => value != null && String(value) !== '').join(' · ') || candidate.kind
}

/** Controlled, bounded (2–8) comparison selection. */
export function ComparisonBuilder({ candidates, selectedIds, kind, basis, onToggle, onBasisChange, onCreate, creating }: Props) {
  const selected = useMemo(() => candidates.filter((candidate) => selectedIds.includes(candidate.id)), [candidates, selectedIds])
  const engines = useMemo(() => Array.from(new Set(candidates.map((candidate) => candidate.engine_id).filter((value): value is string => Boolean(value)))), [candidates])
  const profiles = useMemo(() => Array.from(new Set(candidates.map((candidate) => candidate.runtime_profile_id).filter((value): value is string => Boolean(value)))), [candidates])
  const adapters = useMemo(() => Array.from(new Set(candidates.map((candidate) => candidate.adapter_asset_id || candidate.adapter_id).filter((value): value is string => Boolean(value)))), [candidates])
  const canAdd = selectedIds.length < 8

  return (
    <section className="panel lab-builder" aria-label="Comparison builder">
      <div className="panel-heading compact-heading">
        <div><span className="section-kicker">CONTROLLED BUILDER</span><h2>Build a comparison<HelpPopover label="Build a comparison">Choose two to eight managed Run, Take, or Artifact candidates. The server records an immutable snapshot; no browser-side audio or metadata is used as authority. Candidate IDs are resolved on the server.</HelpPopover></h2></div>
        <span className={`lab-selection-count ${selected.length >= 2 ? 'ready' : ''}`} aria-live="polite">{selected.length} / 8 selected</span>
      </div>
      <div className="lab-candidate-grid">
        {candidates.length ? candidates.map((candidate) => {
          const checked = selectedIds.includes(candidate.id)
          const disabled = !checked && !canAdd
          return (
            <label className={`lab-candidate ${checked ? 'selected' : ''} ${disabled ? 'disabled' : ''}`} key={candidate.id}>
              <input type="checkbox" checked={checked} disabled={disabled} onChange={() => onToggle(candidate)} aria-label={`Select candidate ${candidateLabel(candidate)}`} />
              <span className="lab-candidate-body"><strong>{candidateLabel(candidate)}</strong><small>{candidateMeta(candidate)}</small><code>{candidate.id}</code></span>
            </label>
          )
        }) : <p className="compact-empty">No managed candidates match this scope. Complete a Run first, then refresh.</p>}
      </div>
      <fieldset className="lab-basis">
        <legend>Comparison basis</legend>
        <label>Engine
          <select aria-label="Comparison engine" value={basis.engine_id} onChange={(event) => onBasisChange({ ...basis, engine_id: event.target.value })}>
            <option value="">Keep each candidate engine</option>
            {engines.map((engine) => <option key={engine} value={engine}>{engine}</option>)}
          </select>
        </label>
        <label>Seed
          <input aria-label="Comparison seed" inputMode="numeric" value={basis.seed} onChange={(event) => onBasisChange({ ...basis, seed: event.target.value })} placeholder="Optional" />
        </label>
        <label>Runtime profile
          <select aria-label="Comparison runtime profile" value={basis.runtime_profile_id} onChange={(event) => onBasisChange({ ...basis, runtime_profile_id: event.target.value })}>
            <option value="">Keep each candidate profile</option>
            {profiles.map((profile) => <option key={profile} value={profile}>{profile}</option>)}
          </select>
        </label>
        <label>Adapter asset
          <select aria-label="Comparison adapter asset" value={basis.adapter_asset_id} onChange={(event) => onBasisChange({ ...basis, adapter_asset_id: event.target.value })}>
            <option value="">No adapter basis</option>
            {adapters.map((adapter) => <option key={adapter} value={adapter}>{adapter}</option>)}
          </select>
        </label>
      </fieldset>
      <div className="lab-builder-footer">
        <span className="field-hint">Kind: <strong>{kind.replace('_', ' ')}</strong></span>
        <button type="button" className="primary-button" onClick={() => onCreate(selected, {
          engine_id: basis.engine_id || null,
        seed: basis.seed.trim() && Number.isFinite(Number(basis.seed)) ? Number(basis.seed) : null,
          runtime_profile_id: basis.runtime_profile_id || null,
          adapter_asset_id: basis.adapter_asset_id || null,
        })} disabled={selected.length < 2 || selected.length > 8 || creating} aria-label="Create comparison">
          {creating ? 'Creating…' : 'Create comparison'}
        </button>
      </div>
    </section>
  )
}
