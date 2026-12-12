import { FormEvent, useState } from 'react'
import { HelpPopover } from '../HelpPopover'
import type { JsonRecord } from './labTypes'

interface Props {
  onImport: (payload: { engine_id: 'ace-step-1.5'; source_path: string; base_installation_id: string; label?: string; expected_sha256?: string; origin_locator?: string; license_name?: string; license_spdx_id?: string }) => Promise<JsonRecord | null>
}

/**
 * ACE adapter import deliberately accepts a server-owned inbox path rather
 * than an arbitrary local path, URL, or executable.  The backend validates
 * the allowlisted root and performs the PEFT package inspection.
 */
export function AdapterImportPanel({ onImport }: Props) {
  const [sourcePath, setSourcePath] = useState('')
  const [baseInstallationId, setBaseInstallationId] = useState('')
  const [label, setLabel] = useState('')
  const [expectedSha256, setExpectedSha256] = useState('')
  const [originLocator, setOriginLocator] = useState('')
  const [licenseName, setLicenseName] = useState('')
  const [licenseSpdxId, setLicenseSpdxId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<JsonRecord | null>(null)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const path = sourcePath.trim()
    const installation = baseInstallationId.trim()
    if (!path || !installation) {
      setError('Provide the server-owned inbox path and ACE base installation ID.')
      return
    }
    setBusy(true); setError(null); setResult(null)
    try {
      const imported = await onImport({
        engine_id: 'ace-step-1.5',
        source_path: path,
        base_installation_id: installation,
        ...(label.trim() ? { label: label.trim() } : {}),
        ...(expectedSha256.trim() ? { expected_sha256: expectedSha256.trim() } : {}),
        ...(originLocator.trim() ? { origin_locator: originLocator.trim() } : {}),
        ...(licenseName.trim() ? { license_name: licenseName.trim() } : {}),
        ...(licenseSpdxId.trim() ? { license_spdx_id: licenseSpdxId.trim() } : {}),
      })
      if (imported) {
        setResult(imported)
        setSourcePath(''); setLabel(''); setExpectedSha256(''); setOriginLocator(''); setLicenseName(''); setLicenseSpdxId('')
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Adapter import failed.')
    } finally { setBusy(false) }
  }

  return (
    <section className="panel lab-adapter-import" aria-label="ACE PEFT adapter import">
      <div className="panel-heading compact-heading"><div><span className="section-kicker">ADAPTERS / ACE-STEP</span><h2>Import PEFT adapter<HelpPopover label="Import PEFT adapter">Register an immutable <strong>peft-lora</strong> package for ACE-Step 1.5. Only the local server reads this path; this browser never executes or uploads arbitrary files. Provide an absolute local path inside the configured server-owned adapter inbox/allowlist. Remote URLs and paths outside that inbox are rejected by the server.</HelpPopover></h2></div><span className="status-badge">ACE only</span></div>
      <form className="lab-import-form" onSubmit={submit}>
        <label>Absolute server-owned inbox path<input aria-label="Server-owned inbox path" value={sourcePath} onChange={(event) => setSourcePath(event.target.value)} placeholder="C:\\...\\model-import-inbox\\my-style" autoComplete="off" /></label>
        <label>ACE base installation ID<input aria-label="ACE base installation ID" value={baseInstallationId} onChange={(event) => setBaseInstallationId(event.target.value)} placeholder="ace.installation" /></label>
        <label>Adapter label <span className="muted">(optional)</span><input aria-label="Adapter label" value={label} onChange={(event) => setLabel(event.target.value)} placeholder="Warm vocal style" /></label>
        <label>Expected SHA-256 <span className="muted">(optional)</span><input aria-label="Expected SHA-256" value={expectedSha256} onChange={(event) => setExpectedSha256(event.target.value)} placeholder="64-character digest" inputMode="text" /></label>
        <label>Origin reference <span className="muted">(optional)</span><input aria-label="Origin reference" value={originLocator} onChange={(event) => setOriginLocator(event.target.value)} placeholder="repo, URL, or handoff id" /></label>
        <label>License name <span className="muted">(optional)</span><input aria-label="License name" value={licenseName} onChange={(event) => setLicenseName(event.target.value)} placeholder="Declared by producer" /></label>
        <label>SPDX ID <span className="muted">(optional)</span><input aria-label="SPDX ID" value={licenseSpdxId} onChange={(event) => setLicenseSpdxId(event.target.value)} placeholder="Apache-2.0" /></label>
        <div className="lab-import-actions"><button type="submit" className="secondary-button" disabled={busy}>{busy ? 'Importing…' : 'Import ACE PEFT package'}</button>{result ? <span className="field-hint" role="status">Adapter registered: {String(result.id || result.asset_id || 'server result')}</span> : null}</div>
      </form>
      {error ? <div className="callout danger compact-callout" role="alert"><span className="callout-icon">×</span><div><strong>Adapter import failed</strong><p>{error}</p></div></div> : null}
    </section>
  )
}
