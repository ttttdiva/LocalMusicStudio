# Audio editor integration boundaries

This implementation adds a source-oriented editing workspace, not another
caption-to-music form. Engine selection, source identity, processing plan,
rendered take, and take adoption are separate state transitions.

## Control plane and data plane

```text
AudioEditor / history / generated take
       |  managed artifact id + bounded operation parameters
       v
/api/audio/plan  -> EditTask -> authoritative duration/operation validation
/api/audio/edits -> RunService -> immutable Run/Derivation snapshot
       |                              |
       v                              v
Audio Tools CPU worker           AuK isolated CUDA worker
       |                         fixed source commit / offline encoder
       +------ input staging + SHA-256 verification --------+
                              |
                   run_edit / channel and length validation
                              |
         native clip + optional full version + edit-plan.json
                              |
       manifest verification -> HistoryStore -> Run/Take/Artifact
                              |
                 A/B, export, adopt, derive another take
```

There is no caller-supplied Python command, audio filesystem path, cloud ASR,
cloud prompt enhancement, automatic model download or silent reference worker.
The worker launcher chooses a fixed module and a deployment-allowlisted Python
interpreter. Model catalog paths remain an administrative setting. Source audio
must resolve to a completed server-managed artifact. Parent/source SHA and range
are recorded on the server instead of trusting caller provenance.

## Storage and compatibility

`AudioWorkspace` uses the existing domain store for immutable artifacts/runs.
`audio-workspace.sqlite3` holds only mutable names, notes, favorites, regions,
archive state, protected history ids and one shared editor draft. The schema is
additive and created idempotently. It does not rewrite historical runs.

An import creates an immutable original-upload artifact and a normalized PCM24
editing WAV. Generated material can enter through its exact artifact id. A
history-specific lookup avoids accidentally editing the last browser selection
when an older history entry is not in the current library page.

Generic audio artifact persistence now supports mono/stereo PCM16/24/32. Legacy
MiniMax save-generation conventions remain stereo/PCM16. Original uploads are
retained byte-for-byte; generic re-encoding is not represented as bit-perfect
preservation of floating-point or PCM32 sources.

History retention checks protect imported audio and completed edits as well as
sources referenced by derived runs. Archive only hides an asset. A deletion and
space-reclamation policy that accounts for the full dependency graph is left
explicitly unimplemented, rather than allowing pruning to corrupt saved edits.

## Time and channel semantics

The application uses a 29-second shared input/output budget, conservatively
below the 30-second validation in the pinned upstream ComfyUI integration.
This is an adapter constraint, not a claim about every upstream inference path.

For input chunk duration `d` and speed factor `s`, expected output is `d/s`.
Chunk size is bounded by `29 / (1 + 1/s)`. Every chunk records its output start;
weighted overlap-add normalizes the accumulated weights and rejects uncovered
samples. Outputs differing from the plan by more than 150 ms fail. Smaller VAE
frame-rounding differences are cropped/padded, not time-stretched.

Semantic tasks with position-dependent meaning are never split. Speaker-order
selection must not reinterpret each new chunk as a new first/second speaker.
Content edit, lyric edit, arbitrary instructions and reference TTS also remain
bounded single-context operations. Preview cannot bypass these checks.

AuK input and output are mono. A full-file derivation replaces only the selected
region, resampling the output and mapping mono into both stereo channels when
necessary. It does not restore stereo spatial information or subtract a new
vocal from the original mix to invent an accompaniment stem. Changing duration
produces a ripple-length full version; removal auditions the join.

## API surface

| Endpoint | Contract |
|---|---|
| `GET /api/audio/operations` | Code-owned typed operation catalog and limits |
| `GET /api/audio/setup` | Filesystem readiness only; no CUDA/model success claims |
| `GET/POST /api/audio/assets` | Paged/filterable library or bounded multipart import |
| `GET/PATCH /api/audio/assets/{id}` | Managed metadata or mutable annotations |
| `GET /api/audio/assets/{id}/original` | Original upload with its original filename |
| `GET /api/audio/assets/{id}/waveform` | Bounded min/max buckets and measured signal metrics |
| `POST /api/audio/plan` | Validate ranges, parameters, instructions and context budget |
| `POST /api/audio/edits` | Submit to existing run service and scheduler |
| `GET/PUT /api/audio/workspace` | Typed, bounded, server-persisted editor draft |
| Existing `/api/runs/*`, `/api/artifacts/*` | Events, cancellation, takes, selection, immutable downloads |

Library filters include project/history id. The UI paginates 500 sources per
request and clearly labels search as search over loaded items. All binary
artifact retrieval goes through the existing verified download endpoint.

## Verification boundaries

Backend tests exercise the real production CPU JSONL worker, not a stand-in.
Synthetic inference functions are limited to unit tests of application-owned
chunk planning and signal assembly. They do not establish AuK quality.

Frontend tests cover API serialization/errors, restoration/validation/named
ranges, and A/B timing/race handling. The dedicated Playwright harness starts a
real FastAPI instance with the production CPU worker factory and isolated data.
It does not use the reference GPU worker from older browser tests.

`smoke_audio_edit.py --engine auk --input ...` is a real-model acceptance path.
It verifies model execution, output identity and provenance but leaves speech
content, musical quality, and Japanese-language fidelity for listening tests.
Cancellation, long-form boundaries, Base/Flash comparison and resource handoff
should be included in local GPU acceptance before relying on edited material.

AuK, the Qwen encoder and each runtime retain separate identities and license
notices. Download receipts resolve and preserve immutable model revisions;
worker startup validates AuK's installed source commit and all receipted hashes.
A missing receipt is explicitly unverified, and cannot satisfy a pinned catalog
revision. API/other model environments are never overwritten by AuK setup.
