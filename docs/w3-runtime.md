# W3 isolated runtime foundation

W3 adds an engine-neutral process boundary without changing the MiniMax
compatibility queue. A runtime profile opts in with
`execution_mode: "subprocess"` and a code-owned worker factory (the bundled
test worker uses `runtime_kind: "reference"`); profiles left at `in_process` continue using
the existing lifecycle and `/api/jobs` routes.

## Protocol and state machine

`backend/runtime_protocol.py` defines protocol version 1 as one JSON object per
stdout line. Messages have `version`, `type`, optional `request_id`, and a
strict object `payload`. The handshake is:

```text
worker -> hello(engine_id, profile_id, adapter_id, capabilities)
control -> hello_ack
worker -> ready(engine_id, profile_id, adapter_id)
control -> load -> worker: loaded
control -> execute -> worker: progress* -> result | cancelled | error
control -> unload -> worker: unloaded
control -> shutdown -> worker: shutdown_ack
```

Worker stdout is protocol-only. The supervisor drains stderr into bounded logs;
malformed JSON, an identity mismatch, timeout, EOF, and a non-zero exit are
structured errors. Every wait has a finite timeout, and restart attempts are
bounded by `max_restarts`.

## Supervisor and resources

`WorkerSupervisor` owns one long-lived child per profile and exposes start,
load, unload, execute, cooperative cancel, forced terminate, restart, status,
logs, and shutdown. `ResourceScheduler` issues leases keyed by physical
device (`gpu:0`, `cpu:cpu`, etc.). Every physical GPU is a single-generation
resource regardless of `exclusive_device` or `max_concurrency`; CPU/test pools
may use their declared capacity. Leases are released on normal completion,
cancellation, protocol failure, crash, and application shutdown. The app
shares one scheduler between legacy MiniMax and isolated queues, so the same
GPU cannot be used concurrently by both paths.

## Staging and trust boundary

`StagingManager` creates a private `state/staging/<run-id>` directory. Workers
write only there and return a typed manifest containing relative paths,
media-types, hashes, sizes, audio metadata, and lineage. The control plane
rejects traversal, symlinked paths, missing files, forged hashes/sizes, invalid
WAV metadata, and parent artifacts not owned by the declared parent run. The
validated payload is copied into the existing `HistoryStore` staging/finalize
transaction; workers never choose a final history path or mark a run complete.

## SQLite migration 3

Migration 3 is additive to W2 and preserves wire schema version 1 and all W1/W2
rows. Runtime profiles gain explicit, non-shell fields for execution mode,
runtime kind, environment/python executable, resource class, concurrency,
VRAM reservation/headroom, exclusivity, and capability metadata. The old
`DomainStore.migration_version` property remains `2` for W2 clients; the latest
additive level is available as `runtime_migration_version`,
`catalog_schema_version`, or `latest_schema_version` (`3`).

## API and W4 seam

`/api/runtime/status`, `/api/runtime/scheduler`, and
`/api/runtime/profiles/{profile_id}/{status,start,load,unload,stop,restart,logs}` expose
strict lifecycle/status/log responses. An in-process profile reports explicit
`available: false` for these worker endpoints. Generic `POST /api/runs`
dispatches to an isolated profile only when the selected profile explicitly
opts into subprocess mode; otherwise the existing MiniMax queue and catalog
validation are unchanged. W4 can register a production worker factory and
engine adapter without importing engine-specific libraries into these generic
modules.

Direct callers of `RuntimeManager.execute` own the returned staging payload and
should call `manager.staging.cleanup(run_id)` after consuming it; the generic
run adapter performs that cleanup automatically after reading worker payloads.

`backend.workers.reference_worker` is a dependency-free test worker. It is not
a production engine; its purpose is to exercise real child-process protocol,
progress, multi-artifact staging, cooperative cancellation, malformed output,
identity failure, crash/EOF, stderr capture, and resource-release paths.
