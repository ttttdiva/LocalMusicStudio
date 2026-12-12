# W1 durable music-domain persistence

W1 adds a local control-plane-owned SQLite database without replacing the
existing filesystem history contract. The database lives at
`<state_dir>/localmusicstudio.sqlite3`, uses WAL, foreign keys, explicit
migrations, `BEGIN IMMEDIATE` write transactions, and append-only/immutable
triggers for durable records.

## Ownership boundary

- SQLite owns Projects, immutable CompositionVersions, Runs, RunEvents, Takes,
  immutable Artifact metadata, Provenance, SelectionEvents and the current
  selection projection.
- `HistoryStore` remains the compatibility filesystem boundary for
  `/api/history/*`. Existing v0 files are read without rewriting. v1 files are
  read-through imported into SQLite when needed.
- Execution artifacts are staged beneath the configured output root and the
  record directory is atomically renamed before hashes and WAV metadata are
  reread from the committed files. `metadata.json` is then atomically written.
- Artifact download resolves the recorded relative path beneath its recorded
  storage root and verifies SHA-256 and size before serving it.

## Run durability

The execution queue has an optional persistence hook. The initial `queued`
event inserts the Run and first RunEvent in one transaction before submission
returns. Later execution events update the same Run and append RunEvents.
Completion finalizes Run effective fields, Provenance, Takes and all Artifact
metadata in the same SQLite transaction as the terminal event.

On startup, committed v1 filesystem records are imported first. Remaining
non-terminal Runs are then marked failed with `process_restarted`; W1 does not
silently resume native/GPU execution.

## Generic API

Terminal MiniMax and ACE runs can be submitted again through
`POST /api/runs/{run_id}/retry` or **Render again with saved settings** in Projects.
This creates a new run from the server-side requested payload, including its
seed, project, composition version, and recorded source or adapter binding.
The original run and its take selection remain available. Catalog IDs are
resolved again and must still be usable. A recorded random seed request
(`null`) requests a new random seed again.

W1 adds:

- `POST/GET/PATCH/DELETE /api/projects`
- `POST/GET /api/projects/{project_id}/compositions`
- `GET /api/compositions/{composition_id}`
- `POST/GET /api/runs`
- `GET /api/runs/{run_id}`
- `GET /api/runs/{run_id}/events`
- `POST /api/runs/{run_id}/cancel`
- `GET /api/runs/{run_id}/takes`
- `POST/GET /api/runs/{run_id}/selection`
- `GET /api/runs/{run_id}/lineage`
- `GET /api/artifacts/{artifact_id}`
- `GET /api/artifacts/{artifact_id}/download`

Generic task validation is performed by the registered engine's Pydantic task
model. Unknown task fields are never dropped and return HTTP 422 with
`unsupported_task_fields`.

The existing `/api/jobs`, `/api/jobs/preview`, `/api/model/*` and
`/api/history/*` contracts remain compatibility facades and are not replaced.
MiniMax Music 3 remains non-interruptible after execution is claimed, so active
cancellation remains HTTP 409 while queued cancellation remains supported.

## Scope boundary

W1 does not add ACE-Step runtime code, isolated worker subprocesses, GPU
scheduling, training, adapter training, frontend changes, or distributed
schema. The current engine registry remains the runtime source of capability
and task validation truth.
