import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LabView } from '../components/lab/LabView'

const project = { id: 'project-1', name: 'Neon Rain', description: null, created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z' }
const composition = { id: 'composition-1', project_id: 'project-1', version_number: 2, caption: 'bright synth pop', lyrics: '[Verse]\nhello', caption_sha256: 'cap', lyrics_sha256: 'lyrics', references: [], creative_snapshot: {}, created_at: '2026-08-31T00:00:00Z' }
const candidates = [
  { id: 'artifact-a', kind: 'engine', engine_id: 'minimax-music3', runtime_profile_id: 'mini.profile', run_id: 'run-a', take_id: 'take-a', artifact_id: 'artifact-a', label: 'MiniMax take', audio_url: '/api/artifacts/artifact-a/download', audio: { duration: 12.5 }, timing: { generation_seconds: 3.25 }, rtf: 0.26, gpu_metrics: { peak_vram_gb: 5.2 }, provenance: { engine_id: 'minimax-music3', model_revision: 'pin-a' } },
  { id: 'artifact-b', kind: 'engine', engine_id: 'ace-step-1.5', runtime_profile_id: 'ace.profile', run_id: 'run-b', take_id: 'take-b', artifact_id: 'artifact-b', label: 'ACE take', audio_url: '/api/artifacts/artifact-b/download', audio: { duration: 12.25 }, timing: { generation_seconds: 4.5 }, rtf: 0.36, gpu_metrics: null, provenance: { engine_id: 'ace-step-1.5', model_revision: 'pin-b' } },
]

function response(payload: unknown, status = 200) {
  return { ok: status >= 200 && status < 300, status, statusText: status === 200 ? 'OK' : 'Error', text: async () => JSON.stringify(payload) } as Response
}

function mockLabApi(options: { reviewFailure?: boolean; winnerFailure?: boolean } = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (url.startsWith('/api/lab/candidates')) return response(candidates)
    if (url.startsWith('/api/lab/comparisons?')) return response([])
    if (url === '/api/lab/comparisons' && method === 'POST') {
      return response({ id: 'comparison-1', project_id: 'project-1', kind: 'engine', basis: {}, basis_sha256: 'basis', items: candidates.map((candidate, index) => ({ ...candidate, comparison_id: 'comparison-1', ordinal: index, snapshot: { ...candidate }, snapshot_sha256: `sha-${index}` })), adoptions: [], created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z' }, 201)
    }
    if (url === '/api/lab/comparisons/comparison-1' && method === 'GET') return response({ id: 'comparison-1', project_id: 'project-1', kind: 'engine', basis: {}, items: candidates.map((candidate, index) => ({ ...candidate, comparison_id: 'comparison-1', ordinal: index, snapshot_sha256: `sha-${index}` })), adoptions: [], created_at: '2026-08-31T00:00:00Z', updated_at: '2026-08-31T00:00:00Z' })
    if (url.endsWith('/events')) return response([])
    if (url.endsWith('/review') && method === 'PATCH') return options.reviewFailure ? response({ message: 'review write failed' }, 500) : response({ item_id: 'artifact-a', rating: 5, note: 'keeper', favorite: true })
    if (url.endsWith('/winner') && method === 'PUT') return options.winnerFailure ? response({ message: 'winner write failed' }, 500) : response({ winner_item_id: 'item-a', item_id: 'item-a', decision: 'keep' })
    if (url.endsWith('/adoption') && method === 'PUT') return response({ item_id: 'item-a', adopted: true })
    if (url === '/api/model-installations/import' && method === 'POST') return response({ id: 'adapter-1', asset_id: 'adapter-1' }, 201)
    return response([])
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

beforeEach(() => { window.history.replaceState(null, '', '/?view=lab&project=project-1&composition=composition-1'); vi.restoreAllMocks() })
afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('W7 Experiment Lab UI', () => {
  it('loads project/composition-scoped candidates and builds a bounded comparison', async () => {
    const fetchMock = mockLabApi()
    render(<LabView projects={[project]} selectedProjectId="project-1" compositions={[composition]} selectedCompositionId="composition-1" />)
    await waitFor(() => expect(screen.getByText('MiniMax take')).toBeInTheDocument())
    fireEvent.click(screen.getByLabelText('Select candidate MiniMax take'))
    fireEvent.click(screen.getByLabelText('Select candidate ACE take'))
    expect(screen.getByText('2 / 8 selected')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Create comparison' }))
    await waitFor(() => expect(screen.getByText('Winner & adoption')).toBeInTheDocument())
    const createCall = fetchMock.mock.calls.find((call) => String(call[0]) === '/api/lab/comparisons' && call[1]?.method === 'POST')
    expect(createCall).toBeDefined()
    const payload = JSON.parse(String(createCall?.[1]?.body)) as Record<string, unknown>
    // The typed API normalizes object candidates to the canonical ID list.
    expect((payload.candidate_ids as unknown[])).toHaveLength(2)
    expect(window.location.search).toContain('comparison=comparison-1')
  })

  it('shows managed audio, truthful nullable metrics, exact provenance, and review controls', async () => {
    mockLabApi()
    render(<LabView projects={[project]} selectedProjectId="project-1" compositions={[composition]} selectedCompositionId="composition-1" />)
    await waitFor(() => expect(screen.getByText('MiniMax take')).toBeInTheDocument())
    fireEvent.click(screen.getByLabelText('Select candidate MiniMax take'))
    fireEvent.click(screen.getByLabelText('Select candidate ACE take'))
    fireEvent.click(screen.getByRole('button', { name: 'Create comparison' }))
    await waitFor(() => expect(screen.getByText('ACE take · managed audio')).toBeInTheDocument())
    expect(screen.getByText(/peak vram gb: 5\.20/)).toBeInTheDocument()
    expect(screen.getAllByText('Not measured').length).toBeGreaterThanOrEqual(1)
    fireEvent.click(screen.getAllByText('Exact provenance')[0])
    expect(screen.getAllByText(/model_revision/).length).toBeGreaterThanOrEqual(1)
    fireEvent.click(screen.getAllByLabelText('Rate 5 of 5')[0])
    fireEvent.change(screen.getByLabelText(/Review note for MiniMax take/), { target: { value: 'keeper' } })
    fireEvent.click(screen.getAllByRole('button', { name: '☆ Favorite' })[0])
    fireEvent.click(screen.getAllByRole('button', { name: 'Save review' })[0])
    await waitFor(() => expect(screen.getByText('★ Favorited')).toBeInTheDocument())
  })

  it('rolls review state back when the server rejects a write', async () => {
    mockLabApi({ reviewFailure: true })
    render(<LabView projects={[project]} selectedProjectId="project-1" compositions={[composition]} selectedCompositionId="composition-1" />)
    await waitFor(() => expect(screen.getByText('MiniMax take')).toBeInTheDocument())
    fireEvent.click(screen.getByLabelText('Select candidate MiniMax take'))
    fireEvent.click(screen.getByLabelText('Select candidate ACE take'))
    fireEvent.click(screen.getByRole('button', { name: 'Create comparison' }))
    await waitFor(() => expect(screen.getAllByRole('button', { name: 'Save review' }).length).toBe(2))
    fireEvent.click(screen.getAllByLabelText('Rate 5 of 5')[0])
    fireEvent.click(screen.getAllByRole('button', { name: 'Save review' })[0])
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('review write failed'))
    expect(screen.getAllByRole('radio', { name: 'Rate 5 of 5' })[0]).toHaveAttribute('aria-checked', 'false')
  })

  it('keeps adapter import ACE-only and submits a server-owned inbox path', async () => {
    const fetchMock = mockLabApi()
    render(<LabView projects={[project]} selectedProjectId="project-1" compositions={[composition]} selectedCompositionId="composition-1" />)
    fireEvent.change(screen.getByLabelText('Server-owned inbox path'), { target: { value: 'C:/model-import-inbox/ace-adapters/warm' } })
    fireEvent.change(screen.getByLabelText('ACE base installation ID'), { target: { value: 'ace.installation' } })
    fireEvent.click(screen.getByRole('button', { name: 'Import ACE PEFT package' }))
    await waitFor(() => expect(screen.getByText(/Adapter registered/)).toBeInTheDocument())
    const importCall = fetchMock.mock.calls.find((call) => String(call[0]) === '/api/model-installations/import')
    expect(importCall).toBeDefined()
    expect(JSON.parse(String(importCall?.[1]?.body))).toEqual(expect.objectContaining({ engine_id: 'ace-step-1.5', source_path: 'C:/model-import-inbox/ace-adapters/warm', base_installation_id: 'ace.installation' }))
    const user = userEvent.setup()
    await user.click(screen.getByRole('button', { name: 'Import PEFT adapterの説明' }))
    expect(screen.getByText(/server-owned adapter inbox/)).toBeInTheDocument()
    expect(screen.queryByText(/server-owned adapter inbox/)).toBeVisible()
  })
})
