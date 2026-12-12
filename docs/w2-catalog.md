# W2 engine catalog and runtime configuration

W2 separates the code-owned engine/task catalog from user-owned model
installations and runtime profiles.

* `TaskDefinition` entries are immutable code contracts. Each entry names a
  stable task id, display label, schema version, limits, and an exact Pydantic
  request model held by `TaskRegistration`.
* SQLite migration 2 adds `model_installations` and `runtime_profiles` plus
  immutable run catalog snapshot columns. The legacy run wire schema remains
  version 1. `DomainStore.migration_version` reports the catalog migration
  level while `schema_version` remains the compatibility value.
* MiniMax defaults are bootstrapped exactly once as
  `minimax-music3.default` and `minimax-music3.cuda-default`. A bootstrap
  tombstone prevents a deliberately deleted default from reappearing on
  restart; generation therefore fails instead of selecting an arbitrary row.
* Observed model revisions are read-only to CRUD callers. A trusted model load
  or runtime marker may call `observe_model_installation(..., trusted=True)`.
* Generic `POST /api/runs` accepts `engine_id`, `task_type`/`task_id`,
  `installation_id`, and `runtime_profile`/`runtime_profile_id`. The selected
  definitions are snapshotted into the durable run before execution.

Discovery and configuration endpoints are available at:

* `GET /api/engines`, `GET /api/engines/{engine_id}/tasks`
* `GET/POST /api/model-installations`, `GET/PATCH/DELETE
  /api/model-installations/{id}` (engine-scoped aliases are also available)
* `GET/POST /api/runtime-profiles`, `GET/PATCH/DELETE
  /api/runtime-profiles/{id}` (engine-scoped aliases are also available)

The existing `/api/jobs`, `/api/jobs/preview`, `/api/history`, and model
lifecycle routes remain unchanged. Until W3 supplies process-isolated runtime
dispatch, the in-process queue rejects a configured engine/installation/profile
that is not the loaded MiniMax default rather than silently routing it through
MiniMax.
