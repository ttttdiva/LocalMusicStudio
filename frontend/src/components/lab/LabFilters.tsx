import type { CompositionVersion, Project } from '../../types'
import type { LabKind } from './labTypes'

export interface LabFiltersProps {
  projects: Project[]
  compositions: CompositionVersion[]
  projectId: string
  compositionId: string
  kind: LabKind
  engineId: string
  runtimeProfileId: string
  onProjectChange: (value: string) => void
  onCompositionChange: (value: string) => void
  onKindChange: (value: LabKind) => void
  onEngineChange: (value: string) => void
  onRuntimeProfileChange: (value: string) => void
  engineOptions: string[]
  runtimeProfileOptions: string[]
  candidateCount: number
  loading?: boolean
  onRefresh: () => void
}

/** Project/composition scope and server-backed candidate filters. */
export function LabFilters({
  projects,
  compositions,
  projectId,
  compositionId,
  kind,
  engineId,
  runtimeProfileId,
  onProjectChange,
  onCompositionChange,
  onKindChange,
  onEngineChange,
  onRuntimeProfileChange,
  engineOptions,
  runtimeProfileOptions,
  candidateCount,
  loading,
  onRefresh,
}: LabFiltersProps) {
  return (
    <section className="panel lab-filters" aria-label="Lab scope and filters">
      <div className="panel-heading compact-heading">
        <div>
          <span className="section-kicker">SCOPE / FILTER</span>
          <h2>Find candidates</h2>
        </div>
        <button className="quiet-button" type="button" onClick={onRefresh} disabled={loading} aria-label="Refresh Lab candidates">
          {loading ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>
      <div className="lab-filter-grid">
        <label>
          Project
          <select aria-label="Lab project" value={projectId} onChange={(event) => onProjectChange(event.target.value)}>
            <option value="">All projects</option>
            {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
          </select>
        </label>
        <label>
          Composition version
          <select aria-label="Lab composition" value={compositionId} onChange={(event) => onCompositionChange(event.target.value)}>
            <option value="">All versions</option>
            {compositions.map((composition) => <option key={composition.id} value={composition.id}>v{composition.version_number} · {composition.caption.slice(0, 48) || 'Untitled'}</option>)}
          </select>
        </label>
        <label>
          Candidate kind
          <select aria-label="Candidate kind" value={kind} onChange={(event) => onKindChange(event.target.value as LabKind)}>
            <option value="engine">Engine</option>
            <option value="seed">Seed</option>
            <option value="runtime_profile">Runtime profile</option>
            <option value="adapter">Adapter</option>
          </select>
        </label>
        <label>
          Engine
          <select aria-label="Candidate engine" value={engineId} onChange={(event) => onEngineChange(event.target.value)}>
            <option value="">All engines</option>
            {engineOptions.map((engine) => <option key={engine} value={engine}>{engine}</option>)}
          </select>
        </label>
        <label>
          Runtime profile
          <select aria-label="Candidate runtime profile" value={runtimeProfileId} onChange={(event) => onRuntimeProfileChange(event.target.value)}>
            <option value="">All profiles</option>
            {runtimeProfileOptions.map((profile) => <option key={profile} value={profile}>{profile}</option>)}
          </select>
        </label>
      </div>
      <p className="field-hint" role="status" aria-live="polite">
        {loading ? 'Loading candidates from the local API…' : `${candidateCount} managed candidate${candidateCount === 1 ? '' : 's'} in this scope.`}
      </p>
    </section>
  )
}
