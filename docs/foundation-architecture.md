# Local Music Studio foundation contracts

This document describes the foundation introduced while MiniMax Music 3 is
the only generation engine. It does not define or stub a second engine.

## Stable IDs

- Engine: `minimax-music3`
- Task type: `minimax-music3.generate`
- Installation: `minimax-music3.default`
- Runtime profile: `minimax-music3.cuda-default`
- Runtime adapter: `minimax-music3.diffusers`
- Primary generated artifact: `audio.primary`

These IDs are persisted and must not be changed when a local path, CUDA index,
dtype or memory mode changes.

## Compatibility API

`POST /api/jobs` and `POST /api/jobs/preview` continue accepting the existing
MiniMax `GenerateRequest`. `GenerateRequest` does not contain `engine_id`.

The compatibility facade maps that request internally to a typed
`MiniMaxMusic3Task` inside a generic `RunEnvelope`.

W1 adds a generic durable music-domain API under `/api/projects`,
`/api/compositions`, `/api/runs`, and `/api/artifacts`. The existing
`/api/jobs` and `/api/jobs/preview` endpoints remain compatibility facades and
their request/response contracts are unchanged.

## Discovery API

`GET /api/engines` reports the one registered engine, installation, current
default runtime profile and runtime capabilities.

`GET /api/engines/{engine_id}/capabilities` reports the runtime capability
contract.

MiniMax Music 3 currently reports:

- max concurrency: 1
- streaming: false
- interruptible: false
- explicit model load required: true
- device family: CUDA
- output media type: audio/wav

These are runtime capabilities, not universal queue rules.

## Runtime isolation

Generic execution code must not import Diffusers and must not reference
MiniMax component names, `language_model`, `caption` or `lyrics`.

The MiniMax runtime adapter exclusively owns:

- `ModularPipeline`
- `ComponentsManager`
- MiniMax seven-component validation
- CPU/group offloading
- `language_model` group offload
- Diffusers invocation arguments
- Diffusers output extraction
- Diffusers runtime exception translation

`ModelManager` remains the compatibility lifecycle facade used by the existing
API and tests.

## Revision semantics

`model_revision` and `diffusers_version_or_commit` remain legacy compatibility
fields containing the pinned known-good revisions.

Versioned provenance separately records:

- model pinned revision
- model observed revision
- runtime pinned revision
- runtime observed revision
- runtime package version
- optional application source revision

A pre-existing local model directory is not assumed to have the pinned model
revision. Its observed model revision remains null unless an installation
marker written by this application proves it.

A Hub model is considered observed at the pinned revision only after a
successful load resolved that revision.

`LOCALMUSICSTUDIO_SOURCE_REVISION`, falling back to `GITHUB_SHA`, may populate
the optional application source revision. No Git subprocess is used.

## History schema

New history records use `schema_version: 1`.

All pre-foundation top-level history fields remain present and retain the
existing meanings.

Additional v1 sections are:

- `run`
- `artifacts`
- `provenance`

The WAV artifact SHA-256 is calculated from the final committed file after the
atomic rename and actual WAV metadata reread.

Files without `schema_version` are legacy v0 records. They are read without
rewriting and retain the existing UI reuse/regenerate fallback behavior.

W1 also maintains `data/localmusicstudio.sqlite3` as the durable control-plane
metadata store. Existing v1 filesystem history is imported read-only when it
can be proven, and remains the compatibility source for `/api/history/*`.

## Cancellation

Queued cancellation is atomic and remains supported.

For MiniMax Music 3, cancellation after the run has been claimed remains HTTP
409 because the runtime advertises `interruptible=false`.

The generic executor consults runtime capability rather than imposing that
policy universally.\n