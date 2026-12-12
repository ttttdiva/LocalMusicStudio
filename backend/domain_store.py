"""Versioned SQLite persistence for durable music-domain records."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
import wave
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

from pydantic import ValidationError

from .config import (
    ENGINE_ID as MINIMAX_ENGINE_ID,
    RUNTIME_PROFILE_ID as MINIMAX_RUNTIME_PROFILE_ID,
    WORKER_RUNTIME_KIND,
    worker_env_relative_path,
)
from .engine_contracts import (
    AdapterSelection,
    ModelInstallation,
    ModelInstallationAsset,
    RunAdapterBinding,
    RunDerivation,
    RunEnvelope,
    RuntimeProfile,
)
from .errors import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    CompositionVersionNotFoundError,
    OutputWriteError,
    PersistenceUnavailableError,
    CatalogConflictError,
    InvalidRequestError,
    LabComparisonItemNotFoundError,
    LabComparisonNotFoundError,
    ModelInstallationNotFoundError,
    ProjectNotFoundError,
    RuntimeInstanceNotFoundError,
    RuntimeProfileNotFoundError,
    RunNotFoundError,
    RunStateConflictError,
)
from .history import HistoryStore, read_wav_metadata, sha256_file

if TYPE_CHECKING:
    from .engine_registry import EngineRegistration


# The immutable run payloads intentionally retain wire schema version 1. The
# SQLite catalog migration is tracked independently so existing clients do not
# observe a breaking run-response version bump.
LATEST_SCHEMA_VERSION = 6
WIRE_SCHEMA_VERSION = 1
ARTIFACT_NAMESPACE = uuid.UUID("412e535c-aac0-5d15-949c-56f9925b2158")
TAKE_NAMESPACE = uuid.UUID("fa29a278-b721-5f69-8589-0c967d6aaf63")
LAB_ITEM_NAMESPACE = uuid.UUID("b3d86689-8f1b-50c8-b27a-cab6f94f2097")
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
NONTERMINAL_STATUSES = {"queued", "loading", "generating", "decoding", "saving"}
RUNTIME_INSTANCE_STATES = {
    "starting",
    "ready_unloaded",
    "ready_loaded",
    "executing",
    "cancelling",
    "unloading",
    "stopped",
    "crashed",
    "interrupted",
}
RUNTIME_INSTANCE_TERMINAL_STATES = {"stopped", "crashed", "interrupted"}
RUNTIME_INSTANCE_ALLOWED_TRANSITIONS = {
    "starting": {"starting", "ready_unloaded", "stopped", "crashed", "interrupted"},
    "ready_unloaded": {"ready_unloaded", "ready_loaded", "unloading", "stopped", "crashed", "interrupted"},
    "ready_loaded": {"ready_loaded", "executing", "cancelling", "unloading", "stopped", "crashed", "interrupted"},
    "executing": {"executing", "cancelling", "ready_loaded", "stopped", "crashed", "interrupted"},
    "cancelling": {"cancelling", "ready_loaded", "stopped", "crashed", "interrupted"},
    "unloading": {"unloading", "ready_unloaded", "stopped", "crashed", "interrupted"},
    "stopped": {"stopped"},
    "crashed": {"crashed"},
    "interrupted": {"interrupted"},
}
ALLOWED_TRANSITIONS = {
    "queued": {"loading", "cancelled", "failed"},
    "loading": {"loading", "generating", "failed", "cancelled"},
    "generating": {"generating", "decoding", "saving", "failed", "cancelled"},
    "decoding": {"decoding", "saving", "failed", "cancelled"},
    # ``saving`` is retained as the durable status for compatibility.  A
    # same-status transition carries the additive ``finalizing`` event phase
    # while the artifact/history commit is in flight.
    "saving": {"saving", "completed", "failed", "cancelled"},
}
_UNSET = object()


class _LegacyV1RecordError(ValueError):
    """Malformed untrusted v1 filesystem metadata."""


def _is_transient_sqlite_operational_error(
    exc: sqlite3.OperationalError,
) -> bool:
    """Recognize only SQLite failures that can plausibly clear on retry.

    sqlite_errorcode is not available on every supported Python 3.10 build,
    so exact legacy messages remain a fallback. Programming/schema errors such
    as "no such table" deliberately return False.
    """

    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        primary_code = code & 0xFF
        if primary_code in {5, 6, 10}:  # SQLITE_BUSY, LOCKED, IOERR
            return True

    message = str(exc).strip().lower()
    return (
        "database is locked" in message
        or "database table is locked" in message
        or "database schema is locked" in message
        or "disk i/o error" in message
    )


def _validate_v1_recovery_record(record: dict[str, Any]) -> None:
    """Validate only the structural fields recovery dereferences directly."""

    run_record = record.get("run")
    if not isinstance(run_record, dict):
        raise _LegacyV1RecordError("v1 run must be an object")
    for key in ("id", "engine_id", "installation_id", "task_type"):
        if key not in run_record:
            raise _LegacyV1RecordError(
                f"v1 run is missing required field: {key}"
            )
    for key in ("runtime", "task", "derivation"):
        value = run_record.get(key)
        if value is not None and not isinstance(value, dict):
            raise _LegacyV1RecordError(
                f"v1 run field {key} must be an object"
            )
    for key in ("project_id", "composition_version_id"):
        value = run_record.get(key)
        if value is not None and not isinstance(value, str):
            raise _LegacyV1RecordError(
                f"v1 run field {key} must be a string or null"
            )
    task = run_record.get("task")
    if isinstance(task, dict):
        seed = task.get("seed")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise _LegacyV1RecordError(
                "v1 task seed must be an integer or null"
            )

    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise _LegacyV1RecordError("v1 provenance must be an object")
    for key in ("model", "runtime"):
        value = provenance.get(key)
        if value is not None and not isinstance(value, dict):
            raise _LegacyV1RecordError(
                f"v1 provenance field {key} must be an object"
            )
    for key in (
        "app_source_revision",
        "device",
        "dtype",
        "requested_memory_mode",
        "effective_memory_mode",
    ):
        value = provenance.get(key)
        if value is not None and not isinstance(value, str):
            raise _LegacyV1RecordError(
                f"v1 provenance field {key} must be a string or null"
            )
    for key in ("requested_seed", "resolved_seed"):
        value = provenance.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise _LegacyV1RecordError(
                f"v1 provenance field {key} must be an integer or null"
            )
    for container_name in ("model", "runtime"):
        container = provenance.get(container_name)
        if not isinstance(container, dict):
            continue
        for key, value in container.items():
            if value is not None and not isinstance(value, str):
                raise _LegacyV1RecordError(
                    f"v1 provenance {container_name}.{key} "
                    "must be a string or null"
                )

    artifacts = record.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise _LegacyV1RecordError(
            "v1 artifacts must be a non-empty array"
        )

    required_artifact_fields = (
        "id",
        "kind",
        "media_type",
        "path",
        "sha256",
        "size_bytes",
    )
    for index, item in enumerate(artifacts):
        if not isinstance(item, dict):
            raise _LegacyV1RecordError(
                f"v1 artifact {index} must be an object"
            )
        missing = [
            key for key in required_artifact_fields if key not in item
        ]
        if missing:
            raise _LegacyV1RecordError(
                f"v1 artifact {index} is missing: {', '.join(missing)}"
            )
        for key in ("id", "kind", "media_type", "path", "sha256"):
            if not isinstance(item[key], str) or not item[key]:
                raise _LegacyV1RecordError(
                    f"v1 artifact {index} field {key} must be a non-empty string"
                )
        try:
            ordinal = int(item.get("take_index", 0))
            size_bytes = int(item["size_bytes"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise _LegacyV1RecordError(
                f"v1 artifact {index} has invalid numeric metadata"
            ) from exc
        if ordinal < 0 or size_bytes < 0:
            raise _LegacyV1RecordError(
                f"v1 artifact {index} has negative numeric metadata"
            )
        parent_artifact_id = item.get("parent_artifact_id")
        if (
            parent_artifact_id is not None
            and not isinstance(parent_artifact_id, str)
        ):
            raise _LegacyV1RecordError(
                f"v1 artifact {index} parent_artifact_id "
                "must be a string or null"
            )
        lineage = item.get("lineage")
        if lineage is not None and not isinstance(lineage, dict):
            raise _LegacyV1RecordError(
                f"v1 artifact {index} lineage must be an object"
            )


MIGRATION_1 = r"""
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE INDEX idx_projects_created_at ON projects(created_at DESC);

CREATE TABLE composition_versions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL CHECK(version_number >= 1),
    caption TEXT NOT NULL,
    lyrics TEXT NOT NULL,
    caption_sha256 TEXT NOT NULL,
    lyrics_sha256 TEXT NOT NULL,
    references_json TEXT NOT NULL,
    creative_snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, version_number)
);
CREATE INDEX idx_composition_versions_project
    ON composition_versions(project_id, version_number DESC);

CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE RESTRICT,
    composition_version_id TEXT REFERENCES composition_versions(id) ON DELETE RESTRICT,
    engine_id TEXT NOT NULL,
    installation_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    requested_payload_json TEXT NOT NULL,
    effective_payload_json TEXT,
    runtime_profile_id TEXT NOT NULL,
    requested_compute_json TEXT NOT NULL,
    effective_compute_json TEXT,
    requested_seed INTEGER,
    resolved_seed INTEGER,
    parent_run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,
    parent_artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    derivation_kind TEXT,
    derivation_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK(status IN (
        'queued','loading','generating','decoding','saving',
        'completed','failed','cancelled'
    )),
    submitted_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    history_id TEXT UNIQUE,
    error_code TEXT,
    error_message TEXT,
    error_details_json TEXT,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    CHECK(composition_version_id IS NULL OR project_id IS NOT NULL),
    CHECK(parent_artifact_id IS NULL OR parent_run_id IS NOT NULL)
);
CREATE INDEX idx_runs_submitted ON runs(submitted_at DESC);
CREATE INDEX idx_runs_project ON runs(project_id, submitted_at DESC);
CREATE INDEX idx_runs_composition ON runs(composition_version_id, submitted_at DESC);
CREATE INDEX idx_runs_engine ON runs(engine_id, submitted_at DESC);
CREATE INDEX idx_runs_parent ON runs(parent_run_id);

CREATE TABLE run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    sequence_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    phase TEXT NOT NULL,
    elapsed_seconds REAL NOT NULL,
    message TEXT,
    data_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(run_id, sequence_number)
);
CREATE INDEX idx_run_events_run ON run_events(run_id, sequence_number);

CREATE TABLE takes (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
    label TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(run_id, ordinal)
);
CREATE INDEX idx_takes_run ON takes(run_id, ordinal);

CREATE TABLE artifacts (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    take_id TEXT NOT NULL REFERENCES takes(id) ON DELETE RESTRICT,
    artifact_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    media_type TEXT NOT NULL,
    storage_root TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
    sample_rate INTEGER,
    channels INTEGER,
    subtype TEXT,
    bit_depth INTEGER,
    frames INTEGER,
    duration REAL,
    parent_artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    lineage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(run_id, take_id, artifact_key)
);
CREATE INDEX idx_artifacts_run ON artifacts(run_id);
CREATE INDEX idx_artifacts_take ON artifacts(take_id);
CREATE INDEX idx_artifacts_parent ON artifacts(parent_artifact_id);

CREATE TABLE provenance (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE RESTRICT,
    model_id TEXT NOT NULL,
    model_pinned_revision TEXT,
    model_observed_revision TEXT,
    runtime_adapter_id TEXT NOT NULL,
    runtime_profile_id TEXT NOT NULL,
    runtime_package_name TEXT,
    runtime_pinned_revision TEXT,
    runtime_observed_revision TEXT,
    runtime_observed_version TEXT,
    app_source_revision TEXT,
    device TEXT,
    dtype TEXT,
    requested_memory_mode TEXT,
    effective_memory_mode TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE selection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    take_id TEXT NOT NULL REFERENCES takes(id) ON DELETE RESTRICT,
    artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_selection_events_run ON selection_events(run_id, id);

CREATE TABLE current_selections (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE RESTRICT,
    selection_event_id INTEGER NOT NULL REFERENCES selection_events(id) ON DELETE RESTRICT,
    take_id TEXT NOT NULL REFERENCES takes(id) ON DELETE RESTRICT,
    artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    selected_at TEXT NOT NULL
);

CREATE TRIGGER trg_composition_versions_no_update
BEFORE UPDATE ON composition_versions
BEGIN SELECT RAISE(ABORT, 'composition version is immutable'); END;
CREATE TRIGGER trg_composition_versions_no_delete
BEFORE DELETE ON composition_versions
BEGIN SELECT RAISE(ABORT, 'composition version is immutable'); END;
CREATE TRIGGER trg_runs_terminal_immutable
BEFORE UPDATE ON runs
WHEN OLD.status IN ('completed','failed','cancelled')
BEGIN SELECT RAISE(ABORT, 'terminal run is immutable'); END;
CREATE TRIGGER trg_runs_no_delete
BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'run records are immutable'); END;
CREATE TRIGGER trg_run_events_append_only_update
BEFORE UPDATE ON run_events
BEGIN SELECT RAISE(ABORT, 'run events are append-only'); END;
CREATE TRIGGER trg_run_events_append_only_delete
BEFORE DELETE ON run_events
BEGIN SELECT RAISE(ABORT, 'run events are append-only'); END;
CREATE TRIGGER trg_takes_immutable_update
BEFORE UPDATE ON takes
BEGIN SELECT RAISE(ABORT, 'takes are immutable'); END;
CREATE TRIGGER trg_takes_immutable_delete
BEFORE DELETE ON takes
BEGIN SELECT RAISE(ABORT, 'takes are immutable'); END;
CREATE TRIGGER trg_artifacts_immutable_update
BEFORE UPDATE ON artifacts
BEGIN SELECT RAISE(ABORT, 'artifacts are immutable'); END;
CREATE TRIGGER trg_artifacts_immutable_delete
BEFORE DELETE ON artifacts
BEGIN SELECT RAISE(ABORT, 'artifacts are immutable'); END;
CREATE TRIGGER trg_provenance_immutable_update
BEFORE UPDATE ON provenance
BEGIN SELECT RAISE(ABORT, 'provenance is immutable'); END;
CREATE TRIGGER trg_provenance_immutable_delete
BEFORE DELETE ON provenance
BEGIN SELECT RAISE(ABORT, 'provenance is immutable'); END;
CREATE TRIGGER trg_selection_events_append_only_update
BEFORE UPDATE ON selection_events
BEGIN SELECT RAISE(ABORT, 'selection events are append-only'); END;
CREATE TRIGGER trg_selection_events_append_only_delete
BEFORE DELETE ON selection_events
BEGIN SELECT RAISE(ABORT, 'selection events are append-only'); END;
"""


MIGRATION_2 = r"""
-- User-owned model installations and runtime profiles. There is deliberately
-- no FK to the code-owned engine catalog: an engine may be unavailable while
-- its historical configuration remains auditable.
CREATE TABLE IF NOT EXISTS model_installations (
    id TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    source TEXT NOT NULL,
    location TEXT,
    pinned_revision TEXT,
    observed_revision TEXT,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)),
    usable INTEGER NOT NULL DEFAULT 1 CHECK(usable IN (0,1)),
    is_default INTEGER NOT NULL DEFAULT 0 CHECK(is_default IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_installations_engine
    ON model_installations(engine_id, enabled, usable, id);

CREATE TABLE IF NOT EXISTS runtime_profiles (
    id TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    adapter_id TEXT NOT NULL,
    device_family TEXT NOT NULL,
    device TEXT NOT NULL,
    dtype TEXT NOT NULL,
    memory_mode TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)),
    is_default INTEGER NOT NULL DEFAULT 0 CHECK(is_default IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runtime_profiles_engine
    ON runtime_profiles(engine_id, enabled, id);

-- Prevent bootstrap from resurrecting a user-deleted default on restart.
CREATE TABLE IF NOT EXISTS catalog_bootstrap (
    engine_id TEXT NOT NULL,
    item_kind TEXT NOT NULL,
    item_id TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    PRIMARY KEY(engine_id, item_kind, item_id)
);

ALTER TABLE runs ADD COLUMN engine_snapshot_json TEXT;
ALTER TABLE runs ADD COLUMN task_snapshot_json TEXT;
ALTER TABLE runs ADD COLUMN installation_snapshot_json TEXT;
ALTER TABLE runs ADD COLUMN runtime_profile_snapshot_json TEXT;
CREATE INDEX IF NOT EXISTS idx_runs_installation ON runs(installation_id, submitted_at DESC);
"""


# W3 runtime profile metadata is additive.  The legacy wire schema remains
# version 1; this migration only describes how a user-owned profile is
# executed by the optional process supervisor.  No arbitrary command/shell
# field is persisted: the runtime kind/environment/python executable are
# allow-listed metadata resolved by code-owned worker factories.
MIGRATION_3 = r"""
ALTER TABLE runtime_profiles ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'in_process';
ALTER TABLE runtime_profiles ADD COLUMN runtime_kind TEXT NOT NULL DEFAULT 'python';
ALTER TABLE runtime_profiles ADD COLUMN environment TEXT;
ALTER TABLE runtime_profiles ADD COLUMN python_executable TEXT;
ALTER TABLE runtime_profiles ADD COLUMN resource_class TEXT NOT NULL DEFAULT 'gpu';
ALTER TABLE runtime_profiles ADD COLUMN max_concurrency INTEGER NOT NULL DEFAULT 1 CHECK(max_concurrency >= 1);
ALTER TABLE runtime_profiles ADD COLUMN reserved_vram_gb REAL CHECK(reserved_vram_gb >= 0);
ALTER TABLE runtime_profiles ADD COLUMN vram_headroom_gb REAL CHECK(vram_headroom_gb >= 0);
ALTER TABLE runtime_profiles ADD COLUMN exclusive_device INTEGER NOT NULL DEFAULT 1 CHECK(exclusive_device IN (0,1));
ALTER TABLE runtime_profiles ADD COLUMN capabilities_json TEXT NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS idx_runtime_profiles_execution
    ON runtime_profiles(execution_mode, resource_class, enabled, id);

-- One durable row describes each managed worker process.  Instance rows are
-- append/update records rather than a source of truth for liveness: a fresh
-- control-plane process reconciles non-terminal rows to ``interrupted``
-- before it starts any new child.  Runtime protocol schema remains v1.
CREATE TABLE IF NOT EXISTS runtime_instances (
    instance_id TEXT PRIMARY KEY,
    engine_id TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    adapter_id TEXT NOT NULL,
    pid INTEGER,
    protocol_version INTEGER,
    python_version TEXT,
    runtime_identity_json TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    ready_at TEXT,
    loaded_at TEXT,
    updated_at TEXT NOT NULL,
    stopped_at TEXT,
    active_run_id TEXT,
    exit_code INTEGER,
    crash_code TEXT,
    error_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_runtime_instances_profile
    ON runtime_instances(profile_id, updated_at DESC, instance_id);
CREATE INDEX IF NOT EXISTS idx_runtime_instances_state
    ON runtime_instances(state, updated_at DESC);

CREATE TABLE IF NOT EXISTS runtime_instance_events (
    instance_id TEXT NOT NULL,
    sequence_number INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    state TEXT NOT NULL,
    active_run_id TEXT,
    exit_code INTEGER,
    crash_code TEXT,
    error_json TEXT,
    data_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY(instance_id, sequence_number),
    FOREIGN KEY(instance_id) REFERENCES runtime_instances(instance_id)
        ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_runtime_instance_events_created
    ON runtime_instance_events(instance_id, created_at, sequence_number);
"""


# W4 promotion is deliberately represented by a durable marker rather than a
# schema rewrite.  The profile/installation tables already contain all
# required columns from migration 3; this level records that the code-owned
# MiniMax worker profile promotion has been considered.  Keeping it additive
# lets W1/W2 callers continue to observe migration_version=2 and wire schema
# version 1 while future databases fail closed on unknown markers.
MIGRATION_4 = r"""
-- Stable MiniMax worker profile promotion (catalog_bootstrap marker only).
SELECT 1;
"""


# W5 component provenance is additive.  A run may snapshot multiple model
# installations (for example ACE-Step's XL SFT primary model plus its 4B
# language model), while the existing single-installation columns remain
# untouched for MiniMax and legacy records.
MIGRATION_5 = r"""
ALTER TABLE runs ADD COLUMN component_installation_snapshots_json TEXT;
ALTER TABLE provenance ADD COLUMN model_components_json TEXT NOT NULL DEFAULT '{}';
"""


# W7 Lab/adapter records are entirely additive.  Existing model installations,
# runs, provenance rows, migration markers, and filesystem history are left
# untouched; nullable adapter columns are repaired independently below.
MIGRATION_6 = r"""
CREATE TABLE IF NOT EXISTS model_installation_assets (
    id TEXT PRIMARY KEY,
    asset_id TEXT UNIQUE,
    installation_id TEXT NOT NULL UNIQUE
        REFERENCES model_installations(id) ON DELETE RESTRICT,
    asset_kind TEXT NOT NULL DEFAULT 'adapter'
        CHECK(asset_kind = 'adapter'),
    format TEXT NOT NULL DEFAULT 'peft-lora'
        CHECK(format = 'peft-lora'),
    base_installation_id TEXT NOT NULL
        REFERENCES model_installations(id) ON DELETE RESTRICT,
    content_sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
    managed_relpath TEXT,
    source_kind TEXT NOT NULL DEFAULT 'managed',
    source_locator TEXT,
    license TEXT NOT NULL DEFAULT 'unknown',
    manifest_json TEXT NOT NULL DEFAULT '{}',
    producer_json TEXT NOT NULL DEFAULT '{}',
    identity_json TEXT NOT NULL DEFAULT '{}',
    immutable_identity_json TEXT NOT NULL DEFAULT '{}',
    identity_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_installation_assets_base
    ON model_installation_assets(base_installation_id, asset_kind, format, id);
CREATE INDEX IF NOT EXISTS idx_model_installation_assets_digest
    ON model_installation_assets(content_sha256, id);
CREATE TRIGGER IF NOT EXISTS trg_model_installation_assets_immutable_update
BEFORE UPDATE ON model_installation_assets
BEGIN SELECT RAISE(ABORT, 'model installation assets are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_model_installation_assets_immutable_delete
BEFORE DELETE ON model_installation_assets
BEGIN SELECT RAISE(ABORT, 'model installation assets are immutable'); END;
CREATE TABLE IF NOT EXISTS model_installation_asset_state (
    asset_id TEXT PRIMARY KEY REFERENCES model_installation_assets(id) ON DELETE RESTRICT,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)),
    usable INTEGER NOT NULL DEFAULT 1 CHECK(usable IN (0,1)),
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_installation_asset_state_enabled
    ON model_installation_asset_state(enabled, usable, asset_id);

CREATE TABLE IF NOT EXISTS lab_comparisons (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE RESTRICT,
    composition_version_id TEXT REFERENCES composition_versions(id) ON DELETE RESTRICT,
    name TEXT,
    title TEXT,
    kind TEXT NOT NULL DEFAULT 'engine'
        CHECK(kind IN ('engine','seed','runtime_profile','adapter')),
    comparison_family TEXT NOT NULL DEFAULT 'engine',
    basis_json TEXT NOT NULL DEFAULT '{}',
    basis_sha256 TEXT NOT NULL,
    snapshot_json TEXT NOT NULL DEFAULT '{}',
    snapshot_sha256 TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lab_comparisons_project
    ON lab_comparisons(project_id, created_at DESC, id);
CREATE INDEX IF NOT EXISTS idx_lab_comparisons_kind
    ON lab_comparisons(kind, created_at DESC, id);

CREATE TABLE IF NOT EXISTS lab_comparison_items (
    id TEXT PRIMARY KEY,
    comparison_id TEXT NOT NULL REFERENCES lab_comparisons(id) ON DELETE RESTRICT,
    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
    kind TEXT NOT NULL DEFAULT 'engine'
        CHECK(kind IN ('engine','seed','runtime_profile','adapter')),
    candidate_id TEXT,
    run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,
    take_id TEXT REFERENCES takes(id) ON DELETE RESTRICT,
    artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    basis_json TEXT NOT NULL DEFAULT '{}',
    basis_sha256 TEXT NOT NULL,
    snapshot_json TEXT NOT NULL DEFAULT '{}',
    snapshot_sha256 TEXT NOT NULL,
    provenance_json TEXT NOT NULL DEFAULT '{}',
    timing_json TEXT NOT NULL DEFAULT '{}',
    rtf REAL,
    gpu_metrics_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(comparison_id, ordinal),
    UNIQUE(comparison_id, candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_lab_comparison_items_comparison
    ON lab_comparison_items(comparison_id, ordinal, id);
CREATE INDEX IF NOT EXISTS idx_lab_comparison_items_run
    ON lab_comparison_items(run_id, take_id, artifact_id);
CREATE TRIGGER IF NOT EXISTS trg_lab_comparison_items_immutable_update
BEFORE UPDATE ON lab_comparison_items
BEGIN SELECT RAISE(ABORT, 'lab comparison items are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_lab_comparison_items_immutable_delete
BEFORE DELETE ON lab_comparison_items
BEGIN SELECT RAISE(ABORT, 'lab comparison items are immutable'); END;

CREATE TRIGGER IF NOT EXISTS trg_lab_comparisons_immutable_update
BEFORE UPDATE ON lab_comparisons
BEGIN SELECT RAISE(ABORT, 'lab comparisons are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_lab_comparisons_immutable_delete
BEFORE DELETE ON lab_comparisons
BEGIN SELECT RAISE(ABORT, 'lab comparisons are immutable'); END;

CREATE TABLE IF NOT EXISTS lab_evaluation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    comparison_id TEXT NOT NULL REFERENCES lab_comparisons(id) ON DELETE RESTRICT,
    item_id TEXT REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    event_type TEXT NOT NULL DEFAULT 'review'
        CHECK(event_type IN ('review','decision','adoption')),
    event_kind TEXT NOT NULL DEFAULT 'review'
        CHECK(event_kind IN ('review','decision','adoption')),
    rating INTEGER CHECK(rating IS NULL OR (rating BETWEEN 1 AND 5)),
    note TEXT CHECK(note IS NULL OR length(note) <= 4000),
    favorite INTEGER CHECK(favorite IS NULL OR favorite IN (0,1)),
    decision TEXT,
    winner_item_id TEXT REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    adopted INTEGER CHECK(adopted IS NULL OR adopted IN (0,1)),
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lab_evaluation_events_comparison
    ON lab_evaluation_events(comparison_id, id);
CREATE INDEX IF NOT EXISTS idx_lab_evaluation_events_item
    ON lab_evaluation_events(item_id, id);
CREATE TRIGGER IF NOT EXISTS trg_lab_evaluation_events_append_only_update
BEFORE UPDATE ON lab_evaluation_events
BEGIN SELECT RAISE(ABORT, 'lab evaluation events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_lab_evaluation_events_append_only_delete
BEFORE DELETE ON lab_evaluation_events
BEGIN SELECT RAISE(ABORT, 'lab evaluation events are append-only'); END;

CREATE TABLE IF NOT EXISTS current_item_reviews (
    item_id TEXT PRIMARY KEY REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    comparison_id TEXT NOT NULL REFERENCES lab_comparisons(id) ON DELETE RESTRICT,
    evaluation_event_id INTEGER NOT NULL UNIQUE REFERENCES lab_evaluation_events(id) ON DELETE RESTRICT,
    rating INTEGER CHECK(rating IS NULL OR (rating BETWEEN 1 AND 5)),
    note TEXT CHECK(note IS NULL OR length(note) <= 4000),
    favorite INTEGER CHECK(favorite IS NULL OR favorite IN (0,1)),
    reviewed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_current_item_reviews_comparison
    ON current_item_reviews(comparison_id, reviewed_at DESC, item_id);

CREATE TABLE IF NOT EXISTS current_comparison_decisions (
    comparison_id TEXT PRIMARY KEY REFERENCES lab_comparisons(id) ON DELETE RESTRICT,
    evaluation_event_id INTEGER NOT NULL UNIQUE REFERENCES lab_evaluation_events(id) ON DELETE RESTRICT,
    decision TEXT NOT NULL,
    item_id TEXT REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    winner_item_id TEXT REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    note TEXT CHECK(note IS NULL OR length(note) <= 4000),
    decided_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_current_comparison_decisions_item
    ON current_comparison_decisions(winner_item_id, decided_at DESC);

CREATE TABLE IF NOT EXISTS current_adoptions (
    item_id TEXT PRIMARY KEY REFERENCES lab_comparison_items(id) ON DELETE RESTRICT,
    comparison_id TEXT NOT NULL REFERENCES lab_comparisons(id) ON DELETE RESTRICT,
    evaluation_event_id INTEGER NOT NULL UNIQUE REFERENCES lab_evaluation_events(id) ON DELETE RESTRICT,
    adopted INTEGER NOT NULL CHECK(adopted IN (0,1)),
    note TEXT CHECK(note IS NULL OR length(note) <= 4000),
    adopted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_current_adoptions_comparison
    ON current_adoptions(comparison_id, adopted_at DESC, item_id);

-- Descriptive W7 names retained as read-only aliases for clients that prefix
-- projection tables with ``lab_``.  The writable source projections above
-- remain the single authority for append-only event updates.
CREATE VIEW IF NOT EXISTS lab_current_item_reviews AS
    SELECT * FROM current_item_reviews;
CREATE VIEW IF NOT EXISTS lab_current_comparison_decisions AS
    SELECT * FROM current_comparison_decisions;
CREATE VIEW IF NOT EXISTS lab_current_adoptions AS
    SELECT * FROM current_adoptions;
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canonical_json(value: Any) -> str:
    """Encode JSON deterministically for immutable Lab identities."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _json_load(value: str | None, default: Any) -> Any:
    if value in (None, ""):
        return default
    return json.loads(value)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _task_payload(envelope: RunEnvelope[Any]) -> dict[str, Any]:
    return envelope.to_record().task


def _take_id(run_id: str, ordinal: int) -> str:
    return str(uuid.uuid5(TAKE_NAMESPACE, f"{run_id}:{ordinal}"))


def _artifact_id(run_id: str, ordinal: int, key: str) -> str:
    return str(uuid.uuid5(ARTIFACT_NAMESPACE, f"{run_id}:{ordinal}:{key}"))


class DomainStore:
    """Small local SQLite store owned by the control plane."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migration_lock = threading.RLock()
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    @staticmethod
    def _execute_script(
        connection: sqlite3.Connection,
        script: str,
    ) -> None:
        buffer = ""
        for line in script.splitlines(keepends=True):
            buffer += line
            if sqlite3.complete_statement(buffer):
                statement = buffer.strip()
                if statement:
                    connection.execute(statement)
                buffer = ""
        if buffer.strip():
            raise RuntimeError("incomplete SQLite migration statement")

    def _migrate(self) -> None:
        with self._migration_lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
                ).fetchone()
                version = 0
                if exists is not None:
                    row = connection.execute(
                        "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
                    ).fetchone()
                    version = int(row["version"])
                # SQLite migration levels are tracked by catalog_bootstrap so
                # the legacy schema_migrations table remains at wire version
                # 1.  Any externally inserted version >=2 is a future schema
                # marker and must fail closed.
                if version >= 2 or version > LATEST_SCHEMA_VERSION:
                    raise RuntimeError(
                        f"database schema {version} is newer than supported schema {LATEST_SCHEMA_VERSION}"
                    )
                if version == 0:
                    self._execute_script(connection, MIGRATION_1)
                    connection.execute(
                        "INSERT INTO schema_migrations(version, name, applied_at) VALUES(?, ?, ?)",
                        (1, "initial_music_domain", _utc_now()),
                    )
                    version = 1
                migration_marker = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_bootstrap'"
                ).fetchone()
                if migration_marker is None:
                    self._execute_script(connection, MIGRATION_2)
                    connection.execute(
                        "INSERT OR IGNORE INTO catalog_bootstrap(engine_id, item_kind, item_id, applied_at) VALUES(?,?,?,?)",
                        ("__schema__", "migration", "2", _utc_now()),
                    )
                else:
                    future_markers = connection.execute(
                        "SELECT item_id FROM catalog_bootstrap WHERE engine_id=? AND item_kind=?",
                        ("__schema__", "migration"),
                    ).fetchall()
                    for marker in future_markers:
                        try:
                            marker_version = int(marker["item_id"])
                        except (TypeError, ValueError):
                            continue
                        if marker_version > LATEST_SCHEMA_VERSION:
                            raise RuntimeError(
                                f"database runtime migration {marker_version} is newer than supported migration {LATEST_SCHEMA_VERSION}"
                            )
                # Migration 3 is additive and may be applied to databases
                # created by either W1 or W2.  ALTER TABLE has no portable
                # IF-NOT-EXISTS form, so inspect PRAGMA table_info and execute
                # only the missing statements.  This also repairs a database
                # interrupted halfway through the migration without touching
                # existing rows.
                migration3_marker = connection.execute(
                    "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
                    ("__schema__", "migration", "3"),
                ).fetchone()
                if migration3_marker is None:
                    existing_columns = {
                        str(row[1])
                        for row in connection.execute(
                            "PRAGMA table_info(runtime_profiles)"
                        ).fetchall()
                    }
                    migration3_statements = (
                        ("execution_mode", "ALTER TABLE runtime_profiles ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'in_process'"),
                        ("runtime_kind", "ALTER TABLE runtime_profiles ADD COLUMN runtime_kind TEXT NOT NULL DEFAULT 'python'"),
                        ("environment", "ALTER TABLE runtime_profiles ADD COLUMN environment TEXT"),
                        ("python_executable", "ALTER TABLE runtime_profiles ADD COLUMN python_executable TEXT"),
                        ("resource_class", "ALTER TABLE runtime_profiles ADD COLUMN resource_class TEXT NOT NULL DEFAULT 'gpu'"),
                        ("max_concurrency", "ALTER TABLE runtime_profiles ADD COLUMN max_concurrency INTEGER NOT NULL DEFAULT 1"),
                        ("reserved_vram_gb", "ALTER TABLE runtime_profiles ADD COLUMN reserved_vram_gb REAL"),
                        ("vram_headroom_gb", "ALTER TABLE runtime_profiles ADD COLUMN vram_headroom_gb REAL"),
                        ("exclusive_device", "ALTER TABLE runtime_profiles ADD COLUMN exclusive_device INTEGER NOT NULL DEFAULT 1"),
                        ("capabilities_json", "ALTER TABLE runtime_profiles ADD COLUMN capabilities_json TEXT NOT NULL DEFAULT '{}'"),
                    )
                    for column, statement in migration3_statements:
                        if column not in existing_columns:
                            connection.execute(statement)
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_runtime_profiles_execution "
                        "ON runtime_profiles(execution_mode, resource_class, enabled, id)"
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
                        ("__schema__", "migration", "3", _utc_now()),
                    )
                # Runtime instance/event tables are part of additive level 3.
                # Keep this repair path outside the marker branch so a
                # database created by an earlier W3 build (which recorded
                # marker ``3`` before these tables existed) is upgraded
                # idempotently without changing the W1/W2 migration values.
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS runtime_instances (
                        instance_id TEXT PRIMARY KEY,
                        engine_id TEXT NOT NULL,
                        profile_id TEXT NOT NULL,
                        adapter_id TEXT NOT NULL,
                        pid INTEGER,
                        protocol_version INTEGER,
                        python_version TEXT,
                        runtime_identity_json TEXT NOT NULL DEFAULT '{}',
                        state TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        started_at TEXT,
                        ready_at TEXT,
                        loaded_at TEXT,
                        updated_at TEXT NOT NULL,
                        stopped_at TEXT,
                        active_run_id TEXT,
                        exit_code INTEGER,
                        crash_code TEXT,
                        error_json TEXT
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runtime_instances_profile "
                    "ON runtime_instances(profile_id, updated_at DESC, instance_id)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runtime_instances_state "
                    "ON runtime_instances(state, updated_at DESC)"
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS runtime_instance_events (
                        instance_id TEXT NOT NULL,
                        sequence_number INTEGER NOT NULL,
                        event_type TEXT NOT NULL,
                        state TEXT NOT NULL,
                        active_run_id TEXT,
                        exit_code INTEGER,
                        crash_code TEXT,
                        error_json TEXT,
                        data_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        PRIMARY KEY(instance_id, sequence_number),
                        FOREIGN KEY(instance_id) REFERENCES runtime_instances(instance_id)
                            ON DELETE CASCADE
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runtime_instance_events_created "
                    "ON runtime_instance_events(instance_id, created_at, sequence_number)"
                )
                # W4 is an additive catalog promotion marker.  There is no
                # ALTER TABLE here: migration 3 already introduced the
                # runtime metadata needed by the isolated worker.  Insert the
                # marker in the same transaction so a partially initialized
                # database deterministically retries the whole migration on
                # the next open.
                migration4_marker = connection.execute(
                    "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
                    ("__schema__", "migration", "4"),
                ).fetchone()
                if migration4_marker is None:
                    self._execute_script(connection, MIGRATION_4)
                    connection.execute(
                        "INSERT OR IGNORE INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
                        ("__schema__", "migration", "4", _utc_now()),
                    )
                # W5 component provenance is additive and must also repair a
                # database whose migration marker was recorded before the
                # process was interrupted. SQLite has no portable
                # ``ADD COLUMN IF NOT EXISTS``; inspect both tables first.
                migration5_marker = connection.execute(
                    "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
                    ("__schema__", "migration", "5"),
                ).fetchone()
                run_columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(runs)").fetchall()
                }
                provenance_columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(provenance)").fetchall()
                }
                if "component_installation_snapshots_json" not in run_columns:
                    connection.execute(
                        "ALTER TABLE runs ADD COLUMN component_installation_snapshots_json TEXT"
                    )
                if "model_components_json" not in provenance_columns:
                    connection.execute(
                        "ALTER TABLE provenance ADD COLUMN model_components_json TEXT NOT NULL DEFAULT '{}'"
                    )
                if migration5_marker is None:
                    connection.execute(
                        "INSERT OR IGNORE INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
                        ("__schema__", "migration", "5", _utc_now()),
                    )
                # W7 Lab and adapter records are fully additive.  Execute the
                # idempotent DDL on every open so a process interrupted after
                # creating a subset of objects repairs itself without touching
                # any existing rows.  Nullable run/provenance columns are
                # inspected separately because SQLite lacks ADD COLUMN IF NOT
                # EXISTS on the supported versions.
                self._execute_script(connection, MIGRATION_6)
                lab_comparison_columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(lab_comparisons)").fetchall()
                }
                if "composition_version_id" not in lab_comparison_columns:
                    connection.execute(
                        "ALTER TABLE lab_comparisons ADD COLUMN composition_version_id TEXT"
                    )
                lab_comparison_columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(lab_comparisons)").fetchall()
                }
                if "snapshot_json" not in lab_comparison_columns:
                    connection.execute(
                        "ALTER TABLE lab_comparisons ADD COLUMN snapshot_json TEXT NOT NULL DEFAULT '{}'"
                    )
                if "snapshot_sha256" not in lab_comparison_columns:
                    connection.execute(
                        "ALTER TABLE lab_comparisons ADD COLUMN snapshot_sha256 TEXT NOT NULL DEFAULT ''"
                    )
                if "comparison_family" not in lab_comparison_columns:
                    connection.execute(
                        "ALTER TABLE lab_comparisons ADD COLUMN comparison_family TEXT NOT NULL DEFAULT 'engine'"
                    )
                asset_columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(model_installation_assets)").fetchall()
                }
                if "license" not in asset_columns:
                    connection.execute(
                        "ALTER TABLE model_installation_assets ADD COLUMN license TEXT NOT NULL DEFAULT 'unknown'"
                    )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_lab_comparisons_composition "
                    "ON lab_comparisons(composition_version_id, created_at DESC, id)"
                )
                for table, columns in {
                    "runs": (
                        ("adapter_installation_id", "TEXT"),
                        ("adapter_asset_id", "TEXT"),
                        ("adapter_snapshot_json", "TEXT"),
                        ("adapter_binding_json", "TEXT"),
                        ("adapter_selection_json", "TEXT"),
                    ),
                    "provenance": (
                        ("adapter_installation_id", "TEXT"),
                        ("adapter_asset_id", "TEXT"),
                        ("adapter_snapshot_json", "TEXT"),
                        ("adapter_binding_json", "TEXT"),
                    ),
                }.items():
                    existing_columns = {
                        str(row[1])
                        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
                    }
                    for column, declaration in columns:
                        if column not in existing_columns:
                            connection.execute(
                                f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                            )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_adapter_asset "
                    "ON runs(adapter_installation_id, adapter_asset_id, submitted_at DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_provenance_adapter_asset "
                    "ON provenance(adapter_installation_id, adapter_asset_id)"
                )
                connection.execute(
                    "INSERT OR IGNORE INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) "
                    "VALUES(?,?,?,?)",
                    ("__schema__", "migration", "6", _utc_now()),
                )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                connection.close()

    @property
    def schema_version(self) -> int:
        """Legacy wire schema version (kept at 1 for compatibility)."""
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
            ).fetchone()
            return min(int(row["version"]), WIRE_SCHEMA_VERSION)
        finally:
            connection.close()

    @property
    def migration_version(self) -> int:
        """Legacy catalog migration level retained for W2 callers.

        W2 clients asserted that this property equals ``2``.  W3 migration 3
        is additive and therefore exposed through :attr:`runtime_migration_version`
        and :attr:`catalog_schema_version` without changing that contract.
        """
        return 2 if self._has_catalog_bootstrap() else WIRE_SCHEMA_VERSION

    def _has_catalog_bootstrap(self) -> bool:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalog_bootstrap'"
            ).fetchone()
            return row is not None
        finally:
            connection.close()

    @property
    def runtime_migration_version(self) -> int:
        """Latest additive SQLite migration level (W5 currently ``5``)."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT item_id FROM catalog_bootstrap WHERE engine_id=? AND item_kind=?",
                ("__schema__", "migration"),
            ).fetchall()
            levels: list[int] = []
            for row in rows:
                try:
                    levels.append(int(row["item_id"]))
                except (TypeError, ValueError):
                    continue
            return max(levels) if levels else (2 if self._has_catalog_bootstrap() else WIRE_SCHEMA_VERSION)
        finally:
            connection.close()

    @property
    def catalog_schema_version(self) -> int:
        """Explicit name for callers that need the additive migration level."""
        return self.runtime_migration_version

    @property
    def latest_schema_version(self) -> int:
        """Alias for the latest additive SQLite migration level."""
        return self.runtime_migration_version

    @property
    def journal_mode(self) -> str:
        connection = self._connect()
        try:
            row = connection.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower()
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # User-owned engine catalog
    # ------------------------------------------------------------------
    @staticmethod
    def _promote_minimax_worker_profile_tx(
        connection: sqlite3.Connection,
        registration: "EngineRegistration",
    ) -> dict[str, Any] | None:
        """Promote the stable MiniMax profile to the isolated worker once.

        W2 stored the canonical profile as an in-process Diffusers record. W4
        keeps that public ID and all user-owned compute/default fields while
        adding only the code-owned worker metadata needed to launch the
        process. A separate promotion marker makes the operation idempotent
        and, importantly, prevents a deleted row from being recreated on a
        later startup. Adapter conflicts are treated as user-owned state and
        are left untouched rather than silently rewritten.
        """

        profile = registration.runtime_profile
        if (
            profile.engine_id != MINIMAX_ENGINE_ID
            or profile.id != MINIMAX_RUNTIME_PROFILE_ID
        ):
            return None

        marker_kind = "profile_promotion"
        marker = connection.execute(
            "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
            (profile.engine_id, marker_kind, profile.id),
        ).fetchone()
        row = connection.execute(
            "SELECT * FROM runtime_profiles WHERE id=?",
            (profile.id,),
        ).fetchone()
        if marker is not None and row is None:
            # A prior promotion marker plus a missing row is the durable
            # tombstone case.  Never recreate the deleted compatibility
            # profile, but allow existing rows to receive additive repair
            # fields below.
            return None
        if row is not None and row["engine_id"] != profile.engine_id:
            raise CatalogConflictError(
                "Runtime profile id belongs to another engine.",
                details={"runtime_profile_id": profile.id},
            )

        if row is not None and row["adapter_id"] == profile.adapter_id:
            # The worker environment is persisted as a relative catalog value
            # even when the current process supplied an override.  Explicit
            # registration metadata wins; otherwise use the configured safe
            # repository-relative default.
            environment = worker_env_relative_path(profile.environment)
            runtime_kind = profile.runtime_kind
            if runtime_kind in {"", "python"}:
                runtime_kind = WORKER_RUNTIME_KIND
            existing_capabilities = _json_load(row["capabilities_json"], {})
            if not isinstance(existing_capabilities, dict):
                existing_capabilities = {}
            # MiniMax's worker contract is authoritative for these generic
            # scheduling flags.  Preserve any user/engine extension keys but
            # never advertise interruptibility or streaming the worker cannot
            # safely provide.
            promoted_capabilities = {
                **existing_capabilities,
                "max_concurrency": 1,
                "streaming": False,
                "interruptible": False,
                "requires_explicit_load": True,
                "device_families": ["cuda"],
                "output_media_types": ["audio/wav"],
            }
            updates: list[str] = []
            values: list[Any] = []
            for column, value in (
                ("execution_mode", "subprocess"),
                ("runtime_kind", runtime_kind),
                ("environment", environment),
                ("capabilities_json", _json_dump(promoted_capabilities)),
            ):
                if row[column] != value:
                    updates.append(f"{column}=?")
                    values.append(value)
            if updates:
                values.extend([_utc_now(), profile.id])
                connection.execute(
                    f"UPDATE runtime_profiles SET {', '.join(updates)}, updated_at=? WHERE id=?",
                    values,
                )

        # Mark both successful promotions and safe no-op cases (deleted row,
        # disabled row, or adapter mismatch).  This marker is intentionally
        # independent of the W2 profile tombstone: it records that this code
        # release has considered the stable ID without claiming ownership of
        # mutable user state.
        if marker is None:
            connection.execute(
                "INSERT OR IGNORE INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
                (profile.engine_id, marker_kind, profile.id, _utc_now()),
            )
        return dict(row) if row is not None else None

    def promote_minimax_worker_profile(
        self,
        registration: "EngineRegistration",
    ) -> dict[str, Any] | None:
        """Apply the idempotent W4 stable-profile promotion.

        ``EngineRegistry.attach_catalog_store`` invokes this automatically via
        :meth:`bootstrap_engine_catalog`; exposing it explicitly gives
        embedding applications a deterministic migration hook after swapping
        in a code-owned worker registration.
        """

        with self._tx() as connection:
            self._promote_minimax_worker_profile_tx(connection, registration)
        try:
            return self.get_runtime_profile(registration.runtime_profile.id)
        except RuntimeProfileNotFoundError:
            # A user-deleted/tombstoned stable row remains deleted by design.
            return None

    # Descriptive alias for callers that treat catalog changes as migrations.
    w4_migrate = promote_minimax_worker_profile

    @staticmethod
    def _bootstrap_installation_tx(
        connection: sqlite3.Connection,
        installation: ModelInstallation,
        *,
        now: str,
    ) -> None:
        """Insert one code-owned installation exactly once.

        ``catalog_bootstrap`` is a tombstone: once a user deletes a stable
        row, a later process restart must not recreate it. Existing rows are
        never rewritten by bootstrap, preserving user-owned locations and
        revisions.
        """

        marker = connection.execute(
            "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
            (installation.engine_id, "installation", installation.id),
        ).fetchone()
        if marker is not None:
            return
        existing = connection.execute(
            "SELECT engine_id FROM model_installations WHERE id=?",
            (installation.id,),
        ).fetchone()
        if existing is not None and existing["engine_id"] != installation.engine_id:
            raise CatalogConflictError(
                "Model installation id belongs to another engine.",
                details={"installation_id": installation.id},
            )
        if existing is None:
            identity = installation.identity
            prior_default = connection.execute(
                "SELECT 1 FROM model_installations WHERE engine_id=? AND is_default=1 LIMIT 1",
                (installation.engine_id,),
            ).fetchone()
            connection.execute(
                """INSERT INTO model_installations(
                    id, engine_id, model_id, source, location,
                    pinned_revision, observed_revision, enabled, usable,
                    is_default, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    installation.id,
                    installation.engine_id,
                    installation.model_id or identity.model_id,
                    installation.source,
                    installation.location,
                    installation.pinned_revision or identity.pinned_revision,
                    installation.observed_revision or identity.observed_revision,
                    int(installation.enabled),
                    int(installation.usable),
                    int(bool(installation.is_default) and prior_default is None),
                    installation.created_at or now,
                    installation.updated_at or now,
                ),
            )
        connection.execute(
            "INSERT INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
            (installation.engine_id, "installation", installation.id, now),
        )

    @staticmethod
    def _bootstrap_profile_tx(
        connection: sqlite3.Connection,
        profile: RuntimeProfile,
        *,
        now: str,
    ) -> None:
        """Insert one code-owned runtime profile exactly once."""

        marker = connection.execute(
            "SELECT 1 FROM catalog_bootstrap WHERE engine_id=? AND item_kind=? AND item_id=?",
            (profile.engine_id, "profile", profile.id),
        ).fetchone()
        if marker is not None:
            return
        existing = connection.execute(
            "SELECT engine_id FROM runtime_profiles WHERE id=?",
            (profile.id,),
        ).fetchone()
        if existing is not None and existing["engine_id"] != profile.engine_id:
            raise CatalogConflictError(
                "Runtime profile id belongs to another engine.",
                details={"runtime_profile_id": profile.id},
            )
        if existing is None:
            prior_default = connection.execute(
                "SELECT 1 FROM runtime_profiles WHERE engine_id=? AND is_default=1 LIMIT 1",
                (profile.engine_id,),
            ).fetchone()
            connection.execute(
                """INSERT INTO runtime_profiles(
                    id, engine_id, adapter_id, device_family, device,
                    dtype, memory_mode, execution_mode, runtime_kind,
                    environment, python_executable, resource_class,
                    max_concurrency, reserved_vram_gb,
                    vram_headroom_gb, exclusive_device, capabilities_json,
                    enabled, is_default, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    profile.id,
                    profile.engine_id,
                    profile.adapter_id,
                    profile.device_family,
                    profile.device,
                    profile.dtype,
                    profile.memory_mode,
                    profile.execution_mode,
                    profile.runtime_kind,
                    profile.environment,
                    profile.python_executable,
                    profile.resource_class,
                    int(profile.max_concurrency),
                    profile.reserved_vram_gb,
                    profile.vram_headroom_gb,
                    int(profile.exclusive_device),
                    _json_dump(profile.capabilities),
                    int(profile.enabled),
                    int(bool(profile.is_default) and prior_default is None),
                    profile.created_at or now,
                    profile.updated_at or now,
                ),
            )
        connection.execute(
            "INSERT INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
            (profile.engine_id, "profile", profile.id, now),
        )

    def bootstrap_engine_catalog(self, registration: "EngineRegistration") -> None:
        """Insert all code-owned defaults once, without resurrecting tombstones.

        A registration may publish multiple installations/profiles. The
        legacy singular attributes remain the compatibility defaults, while
        each additional component receives its own durable row and marker.
        """

        now = _utc_now()
        installations = tuple(
            getattr(registration, "installations", ())
            or (registration.installation,)
        )
        profiles = tuple(
            getattr(registration, "runtime_profiles", ())
            or (registration.runtime_profile,)
        )
        with self._tx() as connection:
            for installation in installations:
                self._bootstrap_installation_tx(
                    connection,
                    installation,
                    now=now,
                )
            for profile in profiles:
                self._bootstrap_profile_tx(connection, profile, now=now)

            # W4 promotion is deliberately after normal bootstrap logic: a
            # newly-created MiniMax row can be promoted in this transaction,
            # while a deleted/tombstoned row remains absent. Other engines are
            # untouched and retain their native subprocess metadata.
            self._promote_minimax_worker_profile_tx(connection, registration)

    @staticmethod
    def _model_installation_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "engine_id": row["engine_id"],
            "model_id": row["model_id"],
            "source": row["source"],
            "location": row["location"],
            "pinned_revision": row["pinned_revision"],
            "observed_revision": row["observed_revision"],
            "identity": {
                "model_id": row["model_id"],
                "pinned_revision": row["pinned_revision"],
                "observed_revision": row["observed_revision"],
            },
            "enabled": bool(row["enabled"]),
            "usable": bool(row["usable"]),
            "is_default": bool(row["is_default"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _runtime_profile_row(row: sqlite3.Row) -> dict[str, Any]:
        columns = set(row.keys())

        def value(name: str, default: Any = None) -> Any:
            return row[name] if name in columns else default

        return {
            "id": row["id"],
            "engine_id": row["engine_id"],
            "adapter_id": row["adapter_id"],
            "device_family": row["device_family"],
            "device": row["device"],
            "dtype": row["dtype"],
            "memory_mode": row["memory_mode"],
            "execution_mode": value("execution_mode", "in_process"),
            "runtime_kind": value("runtime_kind", "python"),
            "environment": value("environment"),
            "python_executable": value("python_executable"),
            "resource_class": value("resource_class", "gpu"),
            "max_concurrency": int(value("max_concurrency", 1) or 1),
            "reserved_vram_gb": value("reserved_vram_gb"),
            "vram_headroom_gb": value("vram_headroom_gb"),
            "exclusive_device": bool(value("exclusive_device", 1)),
            "capabilities": _json_load(value("capabilities_json"), {}),
            "enabled": bool(row["enabled"]),
            "is_default": bool(row["is_default"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_model_installations(
        self,
        *,
        engine_id: str | None = None,
        enabled: bool | None = None,
        usable: bool | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if engine_id is not None:
            clauses.append("engine_id=?")
            values.append(engine_id)
        if enabled is not None:
            clauses.append("enabled=?")
            values.append(int(enabled))
        if usable is not None:
            clauses.append("usable=?")
            values.append(int(usable))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM model_installations {where} ORDER BY engine_id, id{limit_sql}",
                values,
            ).fetchall()
        finally:
            connection.close()
        return [self._model_installation_row(row) for row in rows]

    def get_model_installation(self, installation_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM model_installations WHERE id=?",
                (installation_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise ModelInstallationNotFoundError(
                details={"installation_id": installation_id}
            )
        return self._model_installation_row(row)

    def get_default_model_installation(self, engine_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            rows = connection.execute(
                """SELECT * FROM model_installations
                WHERE engine_id=? AND is_default=1 AND enabled=1 AND usable=1
                ORDER BY id""",
                (engine_id,),
            ).fetchall()
        finally:
            connection.close()
        # Multiple defaults are an invalid configuration, not permission to
        # choose whichever SQLite happens to return first.
        return self._model_installation_row(rows[0]) if len(rows) == 1 else None

    def create_model_installation(
        self,
        installation: ModelInstallation | None = None,
        *,
        id: str | None = None,
        engine_id: str | None = None,
        model_id: str | None = None,
        source: str | None = None,
        location: str | None = None,
        pinned_revision: str | None = None,
        enabled: bool = True,
        usable: bool = True,
        is_default: bool = False,
        trusted_observation: bool = False,
    ) -> dict[str, Any]:
        if installation is None:
            if not id or not engine_id or not model_id or not source:
                raise InvalidRequestError(
                    "id, engine_id, model_id, and source are required to create an installation."
                )
            installation = ModelInstallation(
                id=id,
                engine_id=engine_id,
                source=source,
                location=location,
                identity={
                    "model_id": model_id,
                    "pinned_revision": pinned_revision,
                },
                enabled=enabled,
                usable=usable,
                is_default=is_default,
            )
        if installation.observed_revision is not None and not trusted_observation:
            raise InvalidRequestError(
                "Observed revisions may only be written by a trusted runtime marker or load.",
                details={"installation_id": installation.id},
            )
        now = _utc_now()
        identity = installation.identity
        with self._tx() as connection:
            existing = connection.execute(
                "SELECT 1 FROM model_installations WHERE id=?", (installation.id,)
            ).fetchone()
            if existing is not None:
                raise CatalogConflictError(
                    "A model installation with this id already exists.",
                    details={"installation_id": installation.id},
                )
            if installation.is_default:
                connection.execute(
                    "UPDATE model_installations SET is_default=0, updated_at=? WHERE engine_id=?",
                    (now, installation.engine_id),
                )
            connection.execute(
                """INSERT INTO model_installations(
                    id, engine_id, model_id, source, location,
                    pinned_revision, observed_revision, enabled, usable,
                    is_default, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    installation.id,
                    installation.engine_id,
                    installation.model_id or identity.model_id,
                    installation.source,
                    installation.location,
                    installation.pinned_revision or identity.pinned_revision,
                    # Public CRUD never supplies observed_revision; callers
                    # reaching this low-level method are still prevented from
                    # changing it unless they use observe_model_installation.
                    (
                        installation.observed_revision or identity.observed_revision
                        if trusted_observation
                        else None
                    ),
                    int(installation.enabled),
                    int(installation.usable),
                    int(installation.is_default),
                    installation.created_at or now,
                    installation.updated_at or now,
                ),
            )
        return self.get_model_installation(installation.id)

    def update_model_installation(
        self,
        installation_id: str,
        *,
        model_id: Any = _UNSET,
        source: Any = _UNSET,
        location: Any = _UNSET,
        pinned_revision: Any = _UNSET,
        observed_revision: Any = _UNSET,
        enabled: Any = _UNSET,
        usable: Any = _UNSET,
        is_default: Any = _UNSET,
    ) -> dict[str, Any]:
        if observed_revision is not _UNSET:
            raise InvalidRequestError(
                "Observed revisions may only be written by a trusted runtime marker or load.",
                details={"installation_id": installation_id},
            )
        current = self.get_model_installation(installation_id)
        updates: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("model_id", model_id),
            ("source", source),
            ("location", location),
            ("pinned_revision", pinned_revision),
            ("enabled", int(enabled) if enabled not in (_UNSET, None) else _UNSET),
            ("usable", int(usable) if usable not in (_UNSET, None) else _UNSET),
            ("is_default", int(is_default) if is_default not in (_UNSET, None) else _UNSET),
        ):
            if value is not _UNSET:
                updates.append(f"{column}=?")
                values.append(value)
        if updates:
            now = _utc_now()
            with self._tx() as connection:
                if is_default is True:
                    connection.execute(
                        "UPDATE model_installations SET is_default=0, updated_at=? WHERE engine_id=?",
                        (now, current["engine_id"]),
                    )
                values.extend([now, installation_id])
                connection.execute(
                    f"UPDATE model_installations SET {', '.join(updates)}, updated_at=? WHERE id=?",
                    values,
                )
        return self.get_model_installation(installation_id)

    def delete_model_installation(self, installation_id: str) -> None:
        self.get_model_installation(installation_id)
        with self._tx() as connection:
            asset = connection.execute(
                "SELECT asset_id FROM model_installation_assets WHERE installation_id=? OR base_installation_id=? LIMIT 1",
                (installation_id, installation_id),
            ).fetchone()
            if asset is not None:
                raise CatalogConflictError(
                    "A model installation referenced by an immutable adapter asset cannot be deleted.",
                    details={"installation_id": installation_id, "asset_id": asset["asset_id"], "action": "disable_asset_or_installation"},
                )
            connection.execute(
                "DELETE FROM model_installations WHERE id=?", (installation_id,)
            )

    def observe_model_installation(
        self,
        installation_id: str,
        observed_revision: str | None,
        *,
        trusted: bool = False,
    ) -> dict[str, Any]:
        if not trusted:
            raise InvalidRequestError(
                "Observed revisions may only be written by a trusted runtime marker or load.",
                details={"installation_id": installation_id},
            )
        if observed_revision is not None and (
            not isinstance(observed_revision, str) or not observed_revision.strip()
        ):
            raise InvalidRequestError(
                "observed_revision must be a non-empty string or null.",
                details={"installation_id": installation_id},
            )
        self.get_model_installation(installation_id)
        with self._tx() as connection:
            connection.execute(
                "UPDATE model_installations SET observed_revision=?, updated_at=? WHERE id=?",
                (observed_revision, _utc_now(), installation_id),
            )
        return self.get_model_installation(installation_id)

    # ------------------------------------------------------------------
    # Immutable model-installation assets (W7 adapter catalog)
    # ------------------------------------------------------------------
    @staticmethod
    def _model_installation_asset_row(row: sqlite3.Row) -> dict[str, Any]:
        columns = set(row.keys())

        def value(name: str, default: Any = None) -> Any:
            return row[name] if name in columns else default

        asset_id = value("asset_id") or row["id"]
        immutable_identity = _json_load(
            value("immutable_identity_json") or value("identity_json"), {}
        )
        if not isinstance(immutable_identity, dict):
            immutable_identity = {}
        manifest_value = _json_load(row["manifest_json"], {})
        producer_value = _json_load(row["producer_json"], {})
        origin_value = immutable_identity.get("origin") or (
            producer_value.get("origin") if isinstance(producer_value, Mapping) else None
        ) or {"status": "unknown", "locator": None}
        license_value = immutable_identity.get("license") or (
            producer_value.get("license") if isinstance(producer_value, Mapping) else None
        ) or {"status": "unknown", "spdx_id": None, "name": None, "url": None}
        return {
            "id": row["id"],
            "asset_id": asset_id,
            "installation_id": row["installation_id"],
            "asset_kind": row["asset_kind"],
            "format": row["format"],
            "base_installation_id": row["base_installation_id"],
            "name": immutable_identity.get("name"),
            "path": row["managed_relpath"],
            "sha256": row["content_sha256"],
            "base_engine_id": immutable_identity.get("base_engine_id"),
            "base_model_id": immutable_identity.get("base_model_id"),
            "base_pinned_revision": immutable_identity.get("base_pinned_revision"),
            "content_sha256": row["content_sha256"],
            "size_bytes": int(row["size_bytes"]),
            "managed_relpath": row["managed_relpath"],
            "source_kind": row["source_kind"],
            "source_locator": row["source_locator"],
            "locator": row["source_locator"],
            "license": row["license"] if "license" in columns else (license_value.get("name") if isinstance(license_value, Mapping) else license_value) or "unknown",
            "origin": origin_value if isinstance(origin_value, Mapping) else {"status": "unknown", "locator": None},
            "license_provenance": license_value if isinstance(license_value, Mapping) else {"status": "unknown", "spdx_id": None, "name": None, "url": None},
            "manifest": manifest_value,
            "producer": producer_value,
            "immutable_identity": immutable_identity,
            # Alias retained for workers that use the shorter term.
            "identity": immutable_identity,
            "identity_sha256": row["identity_sha256"],
            "enabled": bool(immutable_identity.get("enabled", True)),
            "usable": bool(immutable_identity.get("usable", True)),
            "scale": immutable_identity.get("scale"),
            "min_scale": immutable_identity.get("min_scale"),
            "max_scale": immutable_identity.get("max_scale"),
            "fingerprint": immutable_identity.get("fingerprint"),
            "created_at": row["created_at"],
            "updated_at": row["created_at"],
        }

    @staticmethod
    def _validate_managed_relpath(value: str | None) -> str | None:
        if value is None:
            return None
        text = str(value).replace("\\", "/").strip()
        if not text or text.startswith("/") or ":" in text:
            raise InvalidRequestError("managed_relpath must be a relative path")
        parts = text.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise InvalidRequestError("managed_relpath must not contain traversal segments")
        return "/".join(parts)

    @staticmethod
    def _asset_input_value(asset: Any, name: str, default: Any = None) -> Any:
        if isinstance(asset, Mapping):
            return asset.get(name, default)
        return getattr(asset, name, default)

    def create_model_installation_asset(
        self,
        asset: ModelInstallationAsset | Mapping[str, Any] | None = None,
        *,
        id: str | None = None,
        asset_id: str | None = None,
        installation_id: str | None = None,
        asset_kind: str = "adapter",
        format: str = "peft-lora",
        base_installation_id: str | None = None,
        name: str | None = None,
        path: str | None = None,
        sha256: str | None = None,
        base_engine_id: str | None = None,
        base_model_id: str | None = None,
        base_pinned_revision: str | None = None,
        content_sha256: str | None = None,
        size_bytes: int | None = None,
        managed_relpath: str | None = None,
        source_kind: str = "managed",
        source_locator: str | None = None,
        locator: str | None = None,
        manifest: Mapping[str, Any] | None = None,
        producer: Mapping[str, Any] | None = None,
        immutable_identity: Mapping[str, Any] | None = None,
        license: str | None = None,
        enabled: bool = True,
        usable: bool = True,
        scale: float | None = None,
        min_scale: float | None = None,
        max_scale: float | None = None,
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Create one immutable PEFT-LoRA asset attached 1:1 to an installation.

        This method intentionally accepts both a typed contract and explicit
        keyword fields so importer/API workers can evolve independently.  The
        returned identity/digest fields are computed from the normalized
        server-side values; caller-supplied identity hashes are ignored.
        """

        if asset is not None:
            id = self._asset_input_value(asset, "id", id)
            asset_id = self._asset_input_value(asset, "asset_id", asset_id)
            installation_id = self._asset_input_value(asset, "installation_id", installation_id)
            asset_kind = self._asset_input_value(asset, "asset_kind", asset_kind)
            format = self._asset_input_value(asset, "format", format)
            base_installation_id = self._asset_input_value(asset, "base_installation_id", base_installation_id)
            name = self._asset_input_value(asset, "name", name)
            path = self._asset_input_value(asset, "path", path)
            sha256 = self._asset_input_value(asset, "sha256", sha256)
            base_engine_id = self._asset_input_value(asset, "base_engine_id", base_engine_id)
            base_model_id = self._asset_input_value(asset, "base_model_id", base_model_id)
            base_pinned_revision = self._asset_input_value(asset, "base_pinned_revision", base_pinned_revision)
            content_sha256 = self._asset_input_value(asset, "content_sha256", content_sha256)
            content_sha256 = content_sha256 or sha256
            size_bytes = self._asset_input_value(asset, "size_bytes", size_bytes)
            managed_relpath = self._asset_input_value(asset, "managed_relpath", managed_relpath)
            managed_relpath = managed_relpath or path
            source_kind = self._asset_input_value(asset, "source_kind", source_kind)
            source_locator = self._asset_input_value(asset, "source_locator", source_locator)
            source_locator = source_locator or self._asset_input_value(asset, "locator", locator)
            license = self._asset_input_value(asset, "license", license)
            manifest = self._asset_input_value(asset, "manifest", manifest)
            producer = self._asset_input_value(asset, "producer", producer)
            immutable_identity = self._asset_input_value(asset, "immutable_identity", immutable_identity)

        def required(value: Any, name: str) -> str:
            if not isinstance(value, str) or not value.strip() or len(value.strip()) > 512:
                raise InvalidRequestError(f"{name} must be a non-empty string")
            return value.strip()

        installation_id = required(installation_id, "installation_id")
        base_installation_id = required(base_installation_id, "base_installation_id")
        asset_id = required(asset_id or id or str(uuid.uuid4()), "asset_id")
        # Keep id and asset_id equivalent when callers provide only one.  The
        # separate columns are an additive compatibility aid for workers.
        id = required(id or asset_id, "id")
        if asset_kind != "adapter":
            raise InvalidRequestError("asset_kind must be 'adapter'")
        if format != "peft-lora":
            raise InvalidRequestError("format must be 'peft-lora'")
        content_sha256 = content_sha256 or sha256
        if not isinstance(content_sha256, str):
            raise InvalidRequestError("content_sha256 is required")
        digest = content_sha256.strip().lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise InvalidRequestError("content_sha256 must be a 64-character hexadecimal digest")
        if isinstance(size_bytes, bool) or size_bytes is None:
            raise InvalidRequestError("size_bytes is required")
        try:
            size = int(size_bytes)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidRequestError("size_bytes must be a non-negative integer") from exc
        if size < 0:
            raise InvalidRequestError("size_bytes must be a non-negative integer")
        managed_relpath = self._validate_managed_relpath(managed_relpath or path)
        source_kind = required(source_kind or "managed", "source_kind")
        source_locator = source_locator or locator
        if source_locator is not None:
            source_locator = required(source_locator, "source_locator")
        if license is None:
            license = "unknown"
        if not isinstance(license, str) or not license.strip() or len(license.encode("utf-8")) > 256:
            raise InvalidRequestError("license must be a bounded non-empty string")
        license = license.strip()
        manifest_value = dict(manifest or {})
        producer_value = dict(producer or {})
        if not isinstance(manifest_value, dict) or not isinstance(producer_value, dict):
            raise InvalidRequestError("manifest and producer must be objects")

        # Resolve both FK targets in one transaction so no caller can create an
        # orphan adapter or silently bind it to a missing base installation.
        now = _utc_now()
        provided_identity: dict[str, Any]
        if isinstance(immutable_identity, Mapping):
            provided_identity = dict(immutable_identity)
        else:
            provided_identity = {}
        # Enablement is a mutable projection, not part of immutable identity.
        # Prevent a caller-supplied identity object from smuggling those (or
        # a stale identity hash) into the canonical digest.
        provided_identity.pop("enabled", None)
        provided_identity.pop("usable", None)
        provided_identity.pop("identity_sha256", None)
        if not isinstance(provided_identity.get("license"), Mapping):
            provided_identity["license"] = {
                "status": "unknown" if license == "unknown" else "declared",
                "spdx_id": None,
                "name": None if license == "unknown" else license,
                "url": None,
            }
        if not isinstance(provided_identity.get("origin"), Mapping):
            provided_identity["origin"] = {"status": "unknown", "locator": None}
        # Preserve descriptive producer/import metadata while authoritative
        # catalog fields below always win.  The caller's identity hash is never
        # accepted; this method computes a fresh digest from the canonical map.
        identity = {
            **provided_identity,
            "id": id,
            "asset_id": asset_id,
            "installation_id": installation_id,
            "asset_kind": "adapter",
            "format": "peft-lora",
            "base_installation_id": base_installation_id,
            "content_sha256": digest,
            "size_bytes": size,
            "managed_relpath": managed_relpath,
            "source_kind": source_kind,
            "source_locator": source_locator,
            "name": name,
            "base_engine_id": base_engine_id,
            "base_model_id": base_model_id,
            "base_pinned_revision": base_pinned_revision,
            "scale": scale,
            "min_scale": min_scale,
            "max_scale": max_scale,
            "fingerprint": fingerprint,
            "manifest": manifest_value,
            "producer": producer_value,
        }
        identity_json = _canonical_json(identity)
        identity_sha256 = hashlib.sha256(identity_json.encode("utf-8")).hexdigest()
        with self._tx() as connection:
            installation = connection.execute(
                "SELECT id FROM model_installations WHERE id=?", (installation_id,)
            ).fetchone()
            if installation is None:
                raise ModelInstallationNotFoundError(details={"installation_id": installation_id})
            base = connection.execute(
                "SELECT id FROM model_installations WHERE id=?", (base_installation_id,)
            ).fetchone()
            if base is None:
                raise ModelInstallationNotFoundError(
                    details={"installation_id": base_installation_id, "role": "base"}
                )
            existing = connection.execute(
                "SELECT id, installation_id FROM model_installation_assets "
                "WHERE id=? OR asset_id=? OR installation_id=?",
                (id, asset_id, installation_id),
            ).fetchone()
            if existing is not None:
                raise CatalogConflictError(
                    "A model installation asset with this id or installation already exists.",
                    details={
                        "asset_id": asset_id,
                        "installation_id": installation_id,
                    },
                )
            connection.execute(
                """INSERT INTO model_installation_assets(
                    id, asset_id, installation_id, asset_kind, format,
                    base_installation_id, content_sha256, size_bytes,
                    managed_relpath, source_kind, source_locator, license,
                    manifest_json, producer_json, identity_json,
                    immutable_identity_json, identity_sha256, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    id,
                    asset_id,
                    installation_id,
                    "adapter",
                    "peft-lora",
                    base_installation_id,
                    digest,
                    size,
                    managed_relpath,
                    source_kind,
                    source_locator,
                    license,
                    _json_dump(manifest_value),
                    _json_dump(producer_value),
                    identity_json,
                    identity_json,
                    identity_sha256,
                    now,
                ),
            )
            connection.execute(
                "INSERT OR IGNORE INTO model_installation_asset_state(asset_id, enabled, usable, updated_at) VALUES(?,?,?,?)",
                (id, int(bool(enabled)), int(bool(usable)), now),
            )
        return self.get_model_installation_asset(id)

    # Importer/runtime/API naming aliases.
    register_model_installation_asset = create_model_installation_asset
    create_asset = create_model_installation_asset
    register_asset = create_model_installation_asset
    create_model_asset = create_model_installation_asset
    register_adapter_asset = create_model_installation_asset

    def get_model_installation_asset(self, asset_id: str) -> dict[str, Any]:
        asset_id = str(asset_id)
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM model_installation_assets WHERE id=? OR asset_id=? OR installation_id=?",
                (asset_id, asset_id, asset_id),
            ).fetchone()
            state = (
                connection.execute(
                    "SELECT enabled, usable, updated_at FROM model_installation_asset_state WHERE asset_id=?",
                    (row["id"],),
                ).fetchone()
                if row is not None
                else None
            )
            base_identity = (
                connection.execute(
                    "SELECT engine_id, model_id, pinned_revision FROM model_installations WHERE id=(SELECT base_installation_id FROM model_installation_assets WHERE id=?)",
                    (row["id"],),
                ).fetchone()
                if row is not None
                else None
            )
            adapter_identity = (
                connection.execute(
                    "SELECT engine_id, model_id, pinned_revision, observed_revision FROM model_installations WHERE id=?",
                    (row["installation_id"],),
                ).fetchone()
                if row is not None
                else None
            )
        finally:
            connection.close()
        if row is None:
            raise ModelInstallationNotFoundError(
                "The requested model installation asset was not found.",
                details={"asset_id": asset_id},
            )
        result = self._model_installation_asset_row(row)
        manifest_value = result.get("manifest")
        if isinstance(manifest_value, Mapping) and isinstance(manifest_value.get("files"), list):
            result["files"] = [dict(item) for item in manifest_value["files"] if isinstance(item, Mapping)]
        if adapter_identity is not None:
            result["engine_id"] = adapter_identity["engine_id"]
            result["model_id"] = adapter_identity["model_id"]
            result["pinned_revision"] = adapter_identity["pinned_revision"]
            result["observed_revision"] = adapter_identity["observed_revision"]
        if base_identity is not None:
            result["base_engine_id"] = result.get("base_engine_id") or base_identity["engine_id"]
            result["base_model_id"] = result.get("base_model_id") or base_identity["model_id"]
            result["base_pinned_revision"] = result.get("base_pinned_revision") or base_identity["pinned_revision"]
            result["engine_id"] = result.get("engine_id") or base_identity["engine_id"]
        # State is mutable only through the dedicated projection; immutable
        # identity/bytes stay in model_installation_assets.
        if state is not None:
            result["enabled"] = bool(state["enabled"])
            result["usable"] = bool(state["usable"])
            result["updated_at"] = state["updated_at"]
        return result

    get_asset = get_model_installation_asset
    get_installation_asset = get_model_installation_asset
    get_adapter_asset = get_model_installation_asset

    def list_model_installation_assets(
        self,
        *,
        installation_id: str | None = None,
        base_installation_id: str | None = None,
        asset_kind: str | None = None,
        format: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("installation_id", installation_id),
            ("base_installation_id", base_installation_id),
            ("asset_kind", asset_kind),
            ("format", format),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                values.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM model_installation_assets {where} ORDER BY created_at DESC, id{limit_sql}",
                values,
            ).fetchall()
        finally:
            connection.close()
        result = [self._model_installation_asset_row(row) for row in rows]
        if result:
            connection = self._connect()
            try:
                states = {
                    str(item["asset_id"]): item
                    for item in connection.execute(
                        "SELECT asset_id, enabled, usable, updated_at FROM model_installation_asset_state WHERE asset_id IN (%s)"
                        % ",".join("?" for _ in result),
                        [item["id"] for item in result],
                    ).fetchall()
                }
            finally:
                connection.close()
            for item in result:
                state = states.get(str(item["id"]))
                if state is not None:
                    item["enabled"] = bool(state["enabled"])
                    item["usable"] = bool(state["usable"])
                    item["updated_at"] = state["updated_at"]
        return result

    list_assets = list_model_installation_assets
    list_installation_assets = list_model_installation_assets
    list_adapter_assets = list_model_installation_assets

    def update_model_installation_asset(
        self,
        asset_id: str,
        *,
        enabled: bool | object = _UNSET,
        usable: bool | object = _UNSET,
    ) -> dict[str, Any]:
        current = self.get_model_installation_asset(asset_id)
        if enabled is _UNSET and usable is _UNSET:
            return current
        if enabled is not _UNSET and not isinstance(enabled, bool):
            raise InvalidRequestError("asset enabled must be boolean")
        if usable is not _UNSET and not isinstance(usable, bool):
            raise InvalidRequestError("asset usable must be boolean")
        now = _utc_now()
        with self._tx() as connection:
            connection.execute(
                "INSERT INTO model_installation_asset_state(asset_id, enabled, usable, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(asset_id) DO UPDATE SET enabled=excluded.enabled, usable=excluded.usable, updated_at=excluded.updated_at",
                (
                    current["id"],
                    int(current["enabled"] if enabled is _UNSET else enabled),
                    int(current["usable"] if usable is _UNSET else usable),
                    now,
                ),
            )
        return self.get_model_installation_asset(current["id"])

    update_asset = update_model_installation_asset
    patch_model_installation_asset = update_model_installation_asset

    def delete_model_installation_asset(self, asset_id: str) -> None:
        current = self.get_model_installation_asset(asset_id)
        raise CatalogConflictError(
            "Model installation assets are immutable; disable the asset instead of deleting it.",
            details={"asset_id": current["asset_id"], "action": "disable_asset"},
        )

    delete_asset = delete_model_installation_asset

    def sync_loaded_compatibility(
        self,
        *,
        installation_id: str,
        profile_id: str,
        model_id: str,
        source: str,
        location: str | None,
        pinned_revision: str | None,
        observed_revision: str | None,
        device_family: str,
        device: str,
        dtype: str,
        memory_mode: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically record a successful legacy MiniMax load.

        ``/api/model/load`` predates explicit installation/profile selection,
        so it updates the existing stable compatibility rows rather than
        creating a new row.  The rows must already be enabled/usable; a
        deleted or disabled stable row is an actionable configuration error,
        never an invitation to resurrect it.  The observed revision is written
        in this trusted lifecycle path, not via ordinary CRUD.
        """

        if not isinstance(model_id, str) or not model_id.strip() or not isinstance(source, str) or not source.strip():
            raise InvalidRequestError(
                "A loaded model must report a non-empty model_id and source.",
                details={"installation_id": installation_id},
            )
        if any(not isinstance(value, str) or not value.strip() for value in (device_family, device, dtype, memory_mode)):
            raise InvalidRequestError(
                "A loaded runtime profile must report non-empty compute fields.",
                details={"runtime_profile_id": profile_id},
            )
        if observed_revision is not None and (not isinstance(observed_revision, str) or not observed_revision.strip()):
            raise InvalidRequestError(
                "observed_revision must be a non-empty string or null.",
                details={"installation_id": installation_id},
            )
        with self._tx() as connection:
            installation_row = connection.execute(
                "SELECT * FROM model_installations WHERE id=?",
                (installation_id,),
            ).fetchone()
            if installation_row is None:
                raise ModelInstallationNotFoundError(
                    details={"installation_id": installation_id}
                )
            if not bool(installation_row["enabled"]) or not bool(installation_row["usable"]):
                raise InvalidRequestError(
                    "The stable model installation is disabled or unusable.",
                    details={
                        "installation_id": installation_id,
                        "enabled": bool(installation_row["enabled"]),
                        "usable": bool(installation_row["usable"]),
                    },
                )
            profile_row = connection.execute(
                "SELECT * FROM runtime_profiles WHERE id=?",
                (profile_id,),
            ).fetchone()
            if profile_row is None:
                raise RuntimeProfileNotFoundError(
                    details={"runtime_profile_id": profile_id}
                )
            if not bool(profile_row["enabled"]):
                raise InvalidRequestError(
                    "The stable runtime profile is disabled.",
                    details={"runtime_profile_id": profile_id},
                )
            now = _utc_now()
            connection.execute(
                """UPDATE model_installations SET
                    model_id=?, source=?, location=?, pinned_revision=?,
                    observed_revision=?, updated_at=?
                WHERE id=?""",
                (model_id, source, location, pinned_revision, observed_revision, now, installation_id),
            )
            connection.execute(
                """UPDATE runtime_profiles SET
                    device_family=?, device=?, dtype=?, memory_mode=?, updated_at=?
                WHERE id=?""",
                (device_family, device, dtype, memory_mode, now, profile_id),
            )
        return (
            self.get_model_installation(installation_id),
            self.get_runtime_profile(profile_id),
        )

    def list_runtime_profiles(
        self,
        *,
        engine_id: str | None = None,
        enabled: bool | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if engine_id is not None:
            clauses.append("engine_id=?")
            values.append(engine_id)
        if enabled is not None:
            clauses.append("enabled=?")
            values.append(int(enabled))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM runtime_profiles {where} ORDER BY engine_id, id{limit_sql}",
                values,
            ).fetchall()
        finally:
            connection.close()
        return [self._runtime_profile_row(row) for row in rows]

    def get_runtime_profile(self, profile_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM runtime_profiles WHERE id=?", (profile_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise RuntimeProfileNotFoundError(
                details={"runtime_profile_id": profile_id}
            )
        return self._runtime_profile_row(row)

    def get_default_runtime_profile(self, engine_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            rows = connection.execute(
                """SELECT * FROM runtime_profiles
                WHERE engine_id=? AND is_default=1 AND enabled=1
                ORDER BY id""",
                (engine_id,),
            ).fetchall()
        finally:
            connection.close()
        return self._runtime_profile_row(rows[0]) if len(rows) == 1 else None

    def create_runtime_profile(
        self,
        profile: RuntimeProfile | None = None,
        *,
        id: str | None = None,
        engine_id: str | None = None,
        adapter_id: str | None = None,
        device_family: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        memory_mode: str | None = None,
        execution_mode: str = "in_process",
        runtime_kind: str = "python",
        environment: str | None = None,
        python_executable: str | None = None,
        resource_class: str = "gpu",
        max_concurrency: int = 1,
        reserved_vram_gb: float | None = None,
        vram_headroom_gb: float | None = None,
        exclusive_device: bool = True,
        capabilities: dict[str, Any] | None = None,
        enabled: bool = True,
        is_default: bool = False,
    ) -> dict[str, Any]:
        if profile is None:
            if not all((id, engine_id, adapter_id, device_family, device, dtype, memory_mode)):
                raise InvalidRequestError(
                    "id, engine_id, adapter_id, device_family, device, dtype, and memory_mode are required to create a profile."
                )
            profile = RuntimeProfile(
                id=id,
                engine_id=engine_id,
                adapter_id=adapter_id,
                device_family=device_family,
                device=device,
                dtype=dtype,
                memory_mode=memory_mode,
                execution_mode=execution_mode,
                runtime_kind=runtime_kind,
                environment=environment,
                python_executable=python_executable,
                resource_class=resource_class,
                max_concurrency=max_concurrency,
                reserved_vram_gb=reserved_vram_gb,
                vram_headroom_gb=vram_headroom_gb,
                exclusive_device=exclusive_device,
                capabilities=capabilities or {},
                enabled=enabled,
                is_default=is_default,
            )
        now = _utc_now()
        with self._tx() as connection:
            existing = connection.execute(
                "SELECT 1 FROM runtime_profiles WHERE id=?", (profile.id,)
            ).fetchone()
            if existing is not None:
                raise CatalogConflictError(
                    "A runtime profile with this id already exists.",
                    details={"runtime_profile_id": profile.id},
                )
            if profile.is_default:
                connection.execute(
                    "UPDATE runtime_profiles SET is_default=0, updated_at=? WHERE engine_id=?",
                    (now, profile.engine_id),
                )
            connection.execute(
                """INSERT INTO runtime_profiles(
                    id, engine_id, adapter_id, device_family, device,
                    dtype, memory_mode, execution_mode, runtime_kind,
                    environment, python_executable, resource_class,
                    max_concurrency, reserved_vram_gb, vram_headroom_gb,
                    exclusive_device, capabilities_json, enabled, is_default,
                    created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    profile.id,
                    profile.engine_id,
                    profile.adapter_id,
                    profile.device_family,
                    profile.device,
                    profile.dtype,
                    profile.memory_mode,
                    profile.execution_mode,
                    profile.runtime_kind,
                    profile.environment,
                    profile.python_executable,
                    profile.resource_class,
                    int(profile.max_concurrency),
                    profile.reserved_vram_gb,
                    profile.vram_headroom_gb,
                    int(profile.exclusive_device),
                    _json_dump(profile.capabilities),
                    int(profile.enabled),
                    int(profile.is_default),
                    profile.created_at or now,
                    profile.updated_at or now,
                ),
            )
        return self.get_runtime_profile(profile.id)

    def update_runtime_profile(
        self,
        profile_id: str,
        *,
        adapter_id: Any = _UNSET,
        device_family: Any = _UNSET,
        device: Any = _UNSET,
        dtype: Any = _UNSET,
        memory_mode: Any = _UNSET,
        execution_mode: Any = _UNSET,
        runtime_kind: Any = _UNSET,
        environment: Any = _UNSET,
        python_executable: Any = _UNSET,
        resource_class: Any = _UNSET,
        max_concurrency: Any = _UNSET,
        reserved_vram_gb: Any = _UNSET,
        vram_headroom_gb: Any = _UNSET,
        exclusive_device: Any = _UNSET,
        capabilities: Any = _UNSET,
        enabled: Any = _UNSET,
        is_default: Any = _UNSET,
    ) -> dict[str, Any]:
        current = self.get_runtime_profile(profile_id)
        updates: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("adapter_id", adapter_id),
            ("device_family", device_family),
            ("device", device),
            ("dtype", dtype),
            ("memory_mode", memory_mode),
            ("execution_mode", execution_mode),
            ("runtime_kind", runtime_kind),
            ("environment", environment),
            ("python_executable", python_executable),
            ("resource_class", resource_class),
            ("max_concurrency", int(max_concurrency) if max_concurrency not in (_UNSET, None) else _UNSET),
            ("reserved_vram_gb", reserved_vram_gb),
            ("vram_headroom_gb", vram_headroom_gb),
            ("exclusive_device", int(exclusive_device) if exclusive_device not in (_UNSET, None) else _UNSET),
            ("capabilities_json", _json_dump(capabilities) if capabilities not in (_UNSET, None) else _UNSET),
            ("enabled", int(enabled) if enabled not in (_UNSET, None) else _UNSET),
            ("is_default", int(is_default) if is_default not in (_UNSET, None) else _UNSET),
        ):
            if value is not _UNSET:
                updates.append(f"{column}=?")
                values.append(value)
        if updates:
            now = _utc_now()
            with self._tx() as connection:
                if is_default is True:
                    connection.execute(
                        "UPDATE runtime_profiles SET is_default=0, updated_at=? WHERE engine_id=?",
                        (now, current["engine_id"]),
                    )
                values.extend([now, profile_id])
                connection.execute(
                    f"UPDATE runtime_profiles SET {', '.join(updates)}, updated_at=? WHERE id=?",
                    values,
                )
        return self.get_runtime_profile(profile_id)

    def delete_runtime_profile(self, profile_id: str) -> None:
        self.get_runtime_profile(profile_id)
        with self._tx() as connection:
            connection.execute("DELETE FROM runtime_profiles WHERE id=?", (profile_id,))

    # ------------------------------------------------------------------
    # Durable process runtime instances (additive migration level 3)
    # ------------------------------------------------------------------
    @staticmethod
    def _runtime_instance_row(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a runtime instance row to a defensive JSON-shaped dict."""

        def decode(value: Any, default: Any) -> Any:
            if value in (None, ""):
                return default
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError):
                return default
            return parsed

        instance_id = str(row["instance_id"])
        return {
            "id": instance_id,
            "instance_id": instance_id,
            "engine_id": row["engine_id"],
            "profile_id": row["profile_id"],
            "runtime_profile_id": row["profile_id"],
            "adapter_id": row["adapter_id"],
            "pid": int(row["pid"]) if row["pid"] is not None else None,
            "protocol_version": (
                int(row["protocol_version"])
                if row["protocol_version"] is not None
                else None
            ),
            "python_version": row["python_version"],
            "runtime_identity": decode(row["runtime_identity_json"], {}),
            "state": row["state"],
            "lifecycle_state": row["state"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "ready_at": row["ready_at"],
            "loaded_at": row["loaded_at"],
            "updated_at": row["updated_at"],
            "stopped_at": row["stopped_at"],
            "active_run_id": row["active_run_id"],
            "exit_code": (
                int(row["exit_code"]) if row["exit_code"] is not None else None
            ),
            "crash_code": row["crash_code"],
            "error": decode(row["error_json"], None),
            "error_details": decode(row["error_json"], None),
            "stale": row["state"] in {"interrupted", "stale"},
        }

    @staticmethod
    def _validate_runtime_instance_state(state: str) -> str:
        value = str(state)
        if value not in RUNTIME_INSTANCE_STATES:
            raise InvalidRequestError(
                "Unsupported runtime instance lifecycle state.",
                details={"state": value, "allowed": sorted(RUNTIME_INSTANCE_STATES)},
            )
        return value

    @staticmethod
    def _runtime_instance_event_tx(
        connection: sqlite3.Connection,
        *,
        instance_id: str,
        state: str,
        event_type: str,
        active_run_id: str | None,
        exit_code: int | None,
        crash_code: str | None,
        error: Mapping[str, Any] | None,
        data: Mapping[str, Any] | None,
        created_at: str,
    ) -> None:
        sequence = connection.execute(
            "SELECT COALESCE(MAX(sequence_number), 0) + 1 AS sequence_number "
            "FROM runtime_instance_events WHERE instance_id=?",
            (instance_id,),
        ).fetchone()["sequence_number"]
        connection.execute(
            """INSERT INTO runtime_instance_events(
                instance_id, sequence_number, event_type, state,
                active_run_id, exit_code, crash_code, error_json,
                data_json, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                instance_id,
                int(sequence),
                str(event_type),
                state,
                active_run_id,
                exit_code,
                crash_code,
                _json_dump(dict(error)) if error is not None else None,
                _json_dump(dict(data or {})),
                created_at,
            ),
        )

    def create_runtime_instance(
        self,
        *,
        instance_id: str,
        engine_id: str,
        profile_id: str,
        adapter_id: str,
        pid: int | None = None,
        protocol_version: int | None = None,
        python_version: str | None = None,
        runtime_identity: Mapping[str, Any] | None = None,
        state: str = "starting",
        active_run_id: str | None = None,
        exit_code: int | None = None,
        crash_code: str | None = None,
        error: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        event_type: str = "created",
    ) -> dict[str, Any]:
        """Create one durable worker instance and its initial event."""

        instance_id = str(instance_id).strip()
        if not instance_id:
            raise InvalidRequestError("runtime instance id must not be empty")
        state = self._validate_runtime_instance_state(state)
        if not str(engine_id).strip() or not str(profile_id).strip() or not str(adapter_id).strip():
            raise InvalidRequestError(
                "engine_id, profile_id, and adapter_id are required for a runtime instance"
            )
        now = _utc_now()
        started_at = now if state not in {"stopped", "crashed", "interrupted"} else None
        ready_at = now if state in {"ready_unloaded", "ready_loaded", "executing", "cancelling", "unloading"} else None
        loaded_at = now if state in {"ready_loaded", "executing", "cancelling", "unloading"} else None
        stopped_at = now if state in RUNTIME_INSTANCE_TERMINAL_STATES else None
        with self._tx() as connection:
            existing = connection.execute(
                "SELECT 1 FROM runtime_instances WHERE instance_id=?", (instance_id,)
            ).fetchone()
            if existing is not None:
                raise CatalogConflictError(
                    "A runtime instance with this id already exists.",
                    details={"instance_id": instance_id},
                )
            connection.execute(
                """INSERT INTO runtime_instances(
                    instance_id, engine_id, profile_id, adapter_id, pid,
                    protocol_version, python_version, runtime_identity_json,
                    state, created_at, started_at, ready_at, loaded_at,
                    updated_at, stopped_at, active_run_id, exit_code,
                    crash_code, error_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    instance_id,
                    str(engine_id),
                    str(profile_id),
                    str(adapter_id),
                    pid,
                    protocol_version,
                    python_version,
                    _json_dump(dict(runtime_identity or {})),
                    state,
                    now,
                    started_at,
                    ready_at,
                    loaded_at,
                    now,
                    stopped_at,
                    active_run_id,
                    exit_code,
                    crash_code,
                    _json_dump(dict(error)) if error is not None else None,
                ),
            )
            self._runtime_instance_event_tx(
                connection,
                instance_id=instance_id,
                state=state,
                event_type=event_type,
                active_run_id=active_run_id,
                exit_code=exit_code,
                crash_code=crash_code,
                error=error,
                data=data,
                created_at=now,
            )
        return self.get_runtime_instance(instance_id)

    def get_runtime_instance(self, instance_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM runtime_instances WHERE instance_id=?", (str(instance_id),)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise RuntimeInstanceNotFoundError(details={"instance_id": str(instance_id)})
        return self._runtime_instance_row(row)

    def list_runtime_instances(
        self,
        *,
        engine_id: str | None = None,
        profile_id: str | None = None,
        state: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if engine_id is not None:
            clauses.append("engine_id=?")
            values.append(str(engine_id))
        if profile_id is not None:
            clauses.append("profile_id=?")
            values.append(str(profile_id))
        if state is not None:
            self._validate_runtime_instance_state(state)
            clauses.append("state=?")
            values.append(str(state))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        suffix = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM runtime_instances "
                f"{where} ORDER BY updated_at DESC, instance_id DESC{suffix}",
                values,
            ).fetchall()
        finally:
            connection.close()
        return [self._runtime_instance_row(row) for row in rows]

    def latest_runtime_instance(self, profile_id: str) -> dict[str, Any] | None:
        values = self.list_runtime_instances(profile_id=profile_id, limit=1)
        return values[0] if values else None

    # Descriptive alias used by lifecycle callers.
    get_latest_runtime_instance = latest_runtime_instance

    def update_runtime_instance(
        self,
        instance_id: str,
        *,
        state: Any = _UNSET,
        pid: Any = _UNSET,
        protocol_version: Any = _UNSET,
        python_version: Any = _UNSET,
        runtime_identity: Any = _UNSET,
        active_run_id: Any = _UNSET,
        exit_code: Any = _UNSET,
        crash_code: Any = _UNSET,
        error: Any = _UNSET,
        event_type: str | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically update instance state and append a lifecycle event."""

        now = _utc_now()
        with self._tx() as connection:
            row = connection.execute(
                "SELECT * FROM runtime_instances WHERE instance_id=?", (str(instance_id),)
            ).fetchone()
            if row is None:
                raise RuntimeInstanceNotFoundError(details={"instance_id": str(instance_id)})
            current = self._runtime_instance_row(row)
            next_state = current["state"] if state is _UNSET else self._validate_runtime_instance_state(state)
            allowed_states = RUNTIME_INSTANCE_ALLOWED_TRANSITIONS.get(current["state"], {current["state"]})
            if next_state not in allowed_states:
                raise RunStateConflictError(
                    "Runtime instance lifecycle transition is not allowed.",
                    details={
                        "instance_id": str(instance_id),
                        "from": current["state"],
                        "to": next_state,
                        "allowed": sorted(allowed_states),
                    },
                )
            values_by_column: dict[str, Any] = {
                "state": next_state,
                "pid": current["pid"] if pid is _UNSET else pid,
                "protocol_version": current["protocol_version"] if protocol_version is _UNSET else protocol_version,
                "python_version": current["python_version"] if python_version is _UNSET else python_version,
                "runtime_identity_json": _json_dump(current["runtime_identity"] if runtime_identity is _UNSET else dict(runtime_identity or {})),
                "active_run_id": current["active_run_id"] if active_run_id is _UNSET else active_run_id,
                "exit_code": current["exit_code"] if exit_code is _UNSET else exit_code,
                "crash_code": current["crash_code"] if crash_code is _UNSET else crash_code,
                "error_json": (
                    _json_dump(current["error"]) if error is _UNSET and current["error"] is not None
                    else (_json_dump(dict(error)) if error is not _UNSET and error is not None else None)
                ),
            }
            if next_state in {"ready_unloaded", "ready_loaded", "executing", "cancelling", "unloading"}:
                started_at = current["started_at"] or now
                ready_at = current["ready_at"] or now
            else:
                started_at = current["started_at"]
                ready_at = current["ready_at"]
            loaded_at = current["loaded_at"]
            if next_state in {"ready_loaded", "executing", "cancelling", "unloading"}:
                loaded_at = loaded_at or now
            stopped_at = current["stopped_at"]
            if next_state in RUNTIME_INSTANCE_TERMINAL_STATES:
                stopped_at = stopped_at or now
            connection.execute(
                """UPDATE runtime_instances SET
                    pid=?, protocol_version=?, python_version=?,
                    runtime_identity_json=?, state=?, started_at=?, ready_at=?,
                    loaded_at=?, updated_at=?, stopped_at=?, active_run_id=?,
                    exit_code=?, crash_code=?, error_json=?
                WHERE instance_id=?""",
                (
                    values_by_column["pid"],
                    values_by_column["protocol_version"],
                    values_by_column["python_version"],
                    values_by_column["runtime_identity_json"],
                    values_by_column["state"],
                    started_at,
                    ready_at,
                    loaded_at,
                    now,
                    stopped_at,
                    values_by_column["active_run_id"],
                    values_by_column["exit_code"],
                    values_by_column["crash_code"],
                    values_by_column["error_json"],
                    str(instance_id),
                ),
            )
            self._runtime_instance_event_tx(
                connection,
                instance_id=str(instance_id),
                state=next_state,
                event_type=event_type or next_state,
                active_run_id=values_by_column["active_run_id"],
                exit_code=values_by_column["exit_code"],
                crash_code=values_by_column["crash_code"],
                error=(
                    None
                    if values_by_column["error_json"] is None
                    else json.loads(values_by_column["error_json"])
                ),
                data=data,
                created_at=now,
            )
        return self.get_runtime_instance(instance_id)

    def record_runtime_instance_event(
        self,
        instance_id: str,
        *,
        state: str,
        event_type: str | None = None,
        pid: int | None | object = _UNSET,
        protocol_version: int | None | object = _UNSET,
        python_version: str | None | object = _UNSET,
        runtime_identity: Mapping[str, Any] | None | object = _UNSET,
        active_run_id: str | None | object = _UNSET,
        exit_code: int | None | object = _UNSET,
        crash_code: str | None | object = _UNSET,
        error: Mapping[str, Any] | None | object = _UNSET,
        data: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.update_runtime_instance(
            instance_id,
            state=state,
            event_type=event_type,
            pid=pid,
            protocol_version=protocol_version,
            python_version=python_version,
            runtime_identity=runtime_identity,
            active_run_id=active_run_id,
            exit_code=exit_code,
            crash_code=crash_code,
            error=error,
            data=data,
        )

    def list_runtime_instance_events(self, instance_id: str) -> list[dict[str, Any]]:
        # Raise the same stable 404 used for instance retrieval.
        self.get_runtime_instance(instance_id)
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM runtime_instance_events WHERE instance_id=? "
                "ORDER BY sequence_number",
                (str(instance_id),),
            ).fetchall()
        finally:
            connection.close()
        events: list[dict[str, Any]] = []
        for row in rows:
            events.append(
                {
                    "instance_id": row["instance_id"],
                    "sequence_number": int(row["sequence_number"]),
                    "event_type": row["event_type"],
                    "state": row["state"],
                    "active_run_id": row["active_run_id"],
                    "exit_code": row["exit_code"],
                    "crash_code": row["crash_code"],
                    "error": _json_load(row["error_json"], None),
                    "data": _json_load(row["data_json"], {}),
                    "created_at": row["created_at"],
                }
            )
        return events

    def reconcile_runtime_instances(self) -> int:
        """Mark prior live workers stale without touching their PIDs.

        A new control-plane process cannot safely assume that a PID is still
        owned by the previous worker.  It therefore records an interrupted
        lifecycle event and leaves any recovered process untouched for the
        caller/OS to inspect.
        """

        now = _utc_now()
        with self._tx() as connection:
            rows = connection.execute(
                "SELECT * FROM runtime_instances WHERE state NOT IN (?,?,?)",
                tuple(sorted(RUNTIME_INSTANCE_TERMINAL_STATES)),
            ).fetchall()
            for row in rows:
                instance_id = str(row["instance_id"])
                error = {
                    "code": "process_restarted",
                    "message": "The control plane restarted while this runtime instance was live.",
                    "previous_state": row["state"],
                    "previous_pid": row["pid"],
                }
                connection.execute(
                    """UPDATE runtime_instances SET
                        state='interrupted', updated_at=?, stopped_at=?,
                        active_run_id=NULL, crash_code='process_restarted',
                        error_json=?
                    WHERE instance_id=?""",
                    (now, now, _json_dump(error), instance_id),
                )
                self._runtime_instance_event_tx(
                    connection,
                    instance_id=instance_id,
                    state="interrupted",
                    event_type="recovered",
                    active_run_id=None,
                    exit_code=row["exit_code"],
                    crash_code="process_restarted",
                    error=error,
                    data={"previous_state": row["state"], "previous_pid": row["pid"]},
                    created_at=now,
                )
        return len(rows)

    # Alternate names used by restart/recovery callers.
    mark_runtime_instances_stale = reconcile_runtime_instances
    reconcile_interrupted_runtime_instances = reconcile_runtime_instances

    # Concise aliases used by callers that treat the catalog as a generic
    # installation/profile repository.
    list_installations = list_model_installations
    get_installation = get_model_installation
    create_installation = create_model_installation
    update_installation = update_model_installation
    delete_installation = delete_model_installation
    list_profiles = list_runtime_profiles
    get_profile = get_runtime_profile
    create_profile = create_runtime_profile
    update_profile = update_runtime_profile
    delete_profile = delete_runtime_profile

    def create_project(self, *, name: str, description: str | None = None) -> dict[str, Any]:
        project_id = str(uuid.uuid4())
        now = _utc_now()
        with self._tx() as connection:
            connection.execute(
                "INSERT INTO projects(id, name, description, created_at, updated_at) VALUES(?,?,?,?,?)",
                (project_id, name, description, now, now),
            )
        return self.get_project(project_id)

    def get_project(self, project_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM projects WHERE id=? AND deleted_at IS NULL",
                (project_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise ProjectNotFoundError(details={"project_id": project_id})
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_projects(self, *, limit: int = 100) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM projects WHERE deleted_at IS NULL ORDER BY created_at DESC LIMIT ?",
                (max(0, int(limit)),),
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def update_project(
        self,
        project_id: str,
        *,
        name: Any = _UNSET,
        description: Any = _UNSET,
    ) -> dict[str, Any]:
        self.get_project(project_id)
        updates: list[str] = []
        values: list[Any] = []
        if name is not _UNSET:
            updates.append("name=?")
            values.append(name)
        if description is not _UNSET:
            updates.append("description=?")
            values.append(description)
        if updates:
            updates.append("updated_at=?")
            values.append(_utc_now())
            values.append(project_id)
            with self._tx() as connection:
                connection.execute(
                    f"UPDATE projects SET {', '.join(updates)} WHERE id=? AND deleted_at IS NULL",
                    values,
                )
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> None:
        self.get_project(project_id)
        now = _utc_now()
        with self._tx() as connection:
            connection.execute(
                "UPDATE projects SET deleted_at=?, updated_at=? WHERE id=? AND deleted_at IS NULL",
                (now, now, project_id),
            )

    def create_composition_version(
        self,
        project_id: str,
        *,
        caption: str,
        lyrics: str,
        references: list[dict[str, Any]],
        creative_snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        self.get_project(project_id)
        composition_id = str(uuid.uuid4())
        created_at = _utc_now()
        with self._tx() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(version_number), 0) + 1 AS next_version "
                "FROM composition_versions WHERE project_id=?",
                (project_id,),
            ).fetchone()
            version_number = int(row["next_version"])
            connection.execute(
                """INSERT INTO composition_versions(
                    id, project_id, version_number, caption, lyrics,
                    caption_sha256, lyrics_sha256, references_json,
                    creative_snapshot_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    composition_id,
                    project_id,
                    version_number,
                    caption,
                    lyrics,
                    _sha256_text(caption),
                    _sha256_text(lyrics),
                    _json_dump(references),
                    _json_dump(creative_snapshot),
                    created_at,
                ),
            )
        return self.get_composition_version(composition_id)

    def get_composition_version(self, composition_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM composition_versions WHERE id=?",
                (composition_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise CompositionVersionNotFoundError(
                details={"composition_version_id": composition_id}
            )
        return self._composition_row(row)

    def list_composition_versions(self, project_id: str) -> list[dict[str, Any]]:
        self.get_project(project_id)
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM composition_versions WHERE project_id=? ORDER BY version_number DESC",
                (project_id,),
            ).fetchall()
        finally:
            connection.close()
        return [self._composition_row(row) for row in rows]

    @staticmethod
    def _composition_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "version_number": int(row["version_number"]),
            "caption": row["caption"],
            "lyrics": row["lyrics"],
            "caption_sha256": row["caption_sha256"],
            "lyrics_sha256": row["lyrics_sha256"],
            "references": _json_load(row["references_json"], []),
            "creative_snapshot": _json_load(row["creative_snapshot_json"], {}),
            "created_at": row["created_at"],
        }

    def validate_run_links(
        self,
        *,
        project_id: str | None,
        composition_version_id: str | None,
        derivation: RunDerivation | None,
    ) -> None:
        if project_id is not None:
            self.get_project(project_id)
        if composition_version_id is not None:
            composition = self.get_composition_version(composition_version_id)
            if project_id is None or composition["project_id"] != project_id:
                raise RunStateConflictError(
                    "Composition version does not belong to the requested project.",
                    details={
                        "project_id": project_id,
                        "composition_version_id": composition_version_id,
                    },
                )
        if derivation is not None:
            self.get_run(derivation.parent_run_id)
            if derivation.parent_artifact_id is not None:
                artifact = self.get_artifact(derivation.parent_artifact_id)
                if artifact["run_id"] != derivation.parent_run_id:
                    raise RunStateConflictError(
                        "Parent artifact does not belong to the parent run.",
                        details={
                            "parent_run_id": derivation.parent_run_id,
                            "parent_artifact_id": derivation.parent_artifact_id,
                        },
                    )

    def persist_execution_event(self, run: Any, event: dict[str, Any]) -> None:
        try:
            self._persist_execution_event(run, event)
        except sqlite3.OperationalError as exc:
            if not _is_transient_sqlite_operational_error(exc):
                raise
            raise PersistenceUnavailableError(
                details={
                    "run_id": run.id,
                    "sqlite_error": str(exc),
                },
                cause=exc,
            ) from exc

    def _persist_execution_event(
        self,
        run: Any,
        event: dict[str, Any],
    ) -> None:
        status = str(event["status"])
        with self._tx() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE id=?",
                (run.id,),
            ).fetchone()
            if row is None:
                if status != "queued":
                    raise RunStateConflictError(
                        "The first durable run event must be queued.",
                        details={"run_id": run.id, "status": status},
                    )
                self._insert_run(connection, run.envelope, run)
                previous_status = None
            else:
                previous_status = str(row["status"])
                if previous_status in TERMINAL_STATUSES:
                    raise RunStateConflictError(
                        details={"run_id": run.id, "status": previous_status}
                    )
                allowed = ALLOWED_TRANSITIONS.get(previous_status, set())
                if status not in allowed:
                    raise RunStateConflictError(
                        details={
                            "run_id": run.id,
                            "from": previous_status,
                            "to": status,
                        }
                    )
                if status == "completed":
                    history_record = getattr(run, "history_record", None)
                    if not isinstance(history_record, dict):
                        raise RunStateConflictError(
                            "Completed run has no committed history record.",
                            details={"run_id": run.id},
                        )
                    self._finalize_completed(
                        connection,
                        run.id,
                        history_record,
                        storage_root=history_record.get("_storage_root"),
                    )
                self._update_run_status(connection, run, status)

            sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence_number), 0) + 1 AS seq FROM run_events WHERE run_id=?",
                (run.id,),
            ).fetchone()["seq"]
            connection.execute(
                """INSERT INTO run_events(
                    run_id, sequence_number, status, phase, elapsed_seconds,
                    message, data_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    run.id,
                    int(sequence),
                    status,
                    str(event["phase"]),
                    float(event.get("elapsed_seconds") or 0.0),
                    event.get("message"),
                    _json_dump(
                        event.get("data")
                        if isinstance(event.get("data"), Mapping)
                        else {}
                    ),
                    str(event["created_at"]),
                ),
            )

    def _insert_run(self, connection: sqlite3.Connection, envelope: RunEnvelope[Any], run: Any) -> None:
        self._validate_run_links_in_tx(
            connection,
            project_id=envelope.project_id,
            composition_version_id=envelope.composition_version_id,
            derivation=envelope.derivation,
        )
        task = _task_payload(envelope)
        derivation = envelope.derivation
        requested_seed = task.get("seed") if isinstance(task, dict) else None
        adapter_installation_id, adapter_asset_id, adapter_snapshot, adapter_binding = (
            self._resolve_adapter_binding_tx(connection, envelope)
        )
        connection.execute(
            """INSERT INTO runs(
                id, project_id, composition_version_id, engine_id, installation_id,
                task_type, requested_payload_json, runtime_profile_id,
                requested_compute_json, requested_seed, parent_run_id,
                parent_artifact_id, derivation_kind, derivation_json, status,
                submitted_at, started_at, finished_at, warnings_json,
                engine_snapshot_json, task_snapshot_json,
                installation_snapshot_json, runtime_profile_snapshot_json,
                component_installation_snapshots_json,
                adapter_installation_id, adapter_asset_id, adapter_snapshot_json,
                adapter_binding_json, adapter_selection_json
             ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                envelope.id,
                envelope.project_id,
                envelope.composition_version_id,
                envelope.engine_id,
                envelope.installation_id,
                envelope.task_type,
                _json_dump(task),
                envelope.runtime.profile_id,
                _json_dump(envelope.runtime.model_dump(mode="json")),
                requested_seed,
                derivation.parent_run_id if derivation else None,
                derivation.parent_artifact_id if derivation else None,
                derivation.kind if derivation else None,
                _json_dump(derivation.parameters if derivation else {}),
                "queued",
                run.created_at.isoformat(),
                run.started_at.isoformat() if run.started_at else None,
                run.finished_at.isoformat() if run.finished_at else None,
                _json_dump([]),
                _json_dump(envelope.engine_snapshot) if envelope.engine_snapshot is not None else None,
                _json_dump(envelope.task_snapshot) if envelope.task_snapshot is not None else None,
                _json_dump(envelope.installation_snapshot) if envelope.installation_snapshot is not None else None,
                _json_dump(envelope.runtime_profile_snapshot) if envelope.runtime_profile_snapshot is not None else None,
                 _json_dump(envelope.component_installation_snapshots)
                 if envelope.component_installation_snapshots is not None
                 else None,
                 adapter_installation_id,
                 adapter_asset_id,
                 _json_dump(adapter_snapshot) if adapter_snapshot is not None else None,
                 _json_dump(adapter_binding) if adapter_binding is not None else None,
                 _json_dump(adapter_binding) if adapter_binding is not None else None,
             ),
        )

    def _resolve_adapter_binding_tx(
        self,
        connection: sqlite3.Connection,
        envelope: RunEnvelope[Any],
    ) -> tuple[str | None, str | None, dict[str, Any] | None, dict[str, Any] | None]:
        """Resolve a run adapter selection to a trusted immutable asset snapshot."""

        binding = (
            getattr(envelope, "adapter_binding", None)
            or getattr(envelope, "adapter_selection", None)
            or getattr(envelope, "adapter", None)
        )
        binding_data: dict[str, Any] = {}
        if isinstance(binding, RunAdapterBinding):
            binding_data = binding.model_dump(mode="json", exclude_none=True)
        elif isinstance(binding, Mapping):
            binding_data = dict(binding)
        elif binding is not None:
            try:
                binding_data = dict(binding)
            except (TypeError, ValueError):
                raise InvalidRequestError("adapter_binding must be an object")
        installation_id = getattr(envelope, "adapter_installation_id", None) or binding_data.get(
            "adapter_installation_id"
        ) or binding_data.get("installation_id")
        asset_id = getattr(envelope, "adapter_asset_id", None) or binding_data.get(
            "adapter_asset_id"
        ) or binding_data.get("asset_id")
        explicit_snapshot = getattr(envelope, "adapter_snapshot", None)
        if installation_id is None and asset_id is None and not binding_data and explicit_snapshot is None:
            return None, None, None, None
        if installation_id is not None:
            installation_id = str(installation_id).strip()
        if asset_id is not None:
            asset_id = str(asset_id).strip()
        clauses: list[str] = []
        values: list[Any] = []
        if asset_id:
            clauses.extend(["id=?", "asset_id=?"])
            values.extend([asset_id, asset_id])
        if installation_id:
            clauses.append("installation_id=?")
            values.append(installation_id)
        row = None
        if clauses:
            # Build OR for the two asset-id aliases, then AND installation id
            # when both are present.  This avoids trusting a caller's snapshot.
            if asset_id and installation_id:
                row = connection.execute(
                    "SELECT * FROM model_installation_assets WHERE (id=? OR asset_id=?) AND installation_id=?",
                    (asset_id, asset_id, installation_id),
                ).fetchone()
            elif asset_id:
                row = connection.execute(
                    "SELECT * FROM model_installation_assets WHERE id=? OR asset_id=?",
                    (asset_id, asset_id),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM model_installation_assets WHERE installation_id=?",
                    (installation_id,),
                ).fetchone()
        if row is None:
            raise InvalidRequestError(
                "The selected adapter asset does not exist.",
                details={"adapter_installation_id": installation_id, "adapter_asset_id": asset_id},
            )
        adapter_installation_row = connection.execute(
            "SELECT engine_id, enabled, usable FROM model_installations WHERE id=?",
            (row["installation_id"],),
        ).fetchone()
        base_installation_row = connection.execute(
            "SELECT engine_id, enabled, usable FROM model_installations WHERE id=?",
            (row["base_installation_id"],),
        ).fetchone()
        if adapter_installation_row is None or base_installation_row is None:
            raise InvalidRequestError("The selected adapter asset has missing installation metadata.")
        if row["base_installation_id"] != envelope.installation_id:
            raise InvalidRequestError(
                "The adapter asset base installation does not match the run installation.",
                details={
                    "base_installation_id": row["base_installation_id"],
                    "installation_id": envelope.installation_id,
                },
            )
        if adapter_installation_row["engine_id"] != envelope.engine_id or base_installation_row["engine_id"] != envelope.engine_id:
            raise InvalidRequestError(
                "The adapter asset installations do not belong to the run engine.",
                details={"engine_id": envelope.engine_id},
            )
        if not bool(adapter_installation_row["enabled"]) or not bool(adapter_installation_row["usable"]):
            raise InvalidRequestError("The selected adapter installation is disabled or unusable.")
        canonical = self._model_installation_asset_row(row)
        # Selection scale is the only mutable run parameter; all asset identity
        # and metadata above comes from SQLite.  Normalize aliases for runtime
        # workers while retaining their supplied scale.
        selection = {
            "installation_id": canonical["installation_id"],
            "asset_id": canonical["asset_id"],
            "adapter_installation_id": canonical["installation_id"],
            "adapter_asset_id": canonical["asset_id"],
            "adapter_id": canonical["asset_id"],
            "scale": binding_data.get("scale", 1.0),
        }
        try:
            normalized = AdapterSelection.model_validate(selection)
        except ValidationError as exc:
            raise InvalidRequestError("The adapter selection is invalid.", cause=exc)
        canonical = dict(canonical)
        base_row = connection.execute(
            "SELECT engine_id, model_id, pinned_revision FROM model_installations WHERE id=?",
            (row["base_installation_id"],),
        ).fetchone()
        if base_row is not None:
            canonical["engine_id"] = canonical.get("engine_id") or base_row["engine_id"]
            canonical["base_engine_id"] = canonical.get("base_engine_id") or base_row["engine_id"]
            canonical["base_model_id"] = canonical.get("base_model_id") or base_row["model_id"]
            canonical["base_pinned_revision"] = canonical.get("base_pinned_revision") or base_row["pinned_revision"]
        canonical.setdefault("adapter_id", canonical.get("asset_id") or canonical.get("id"))
        # The asset identity remains immutable, while the selected scale is a
        # run-scoped binding value.  Echo it in the trusted snapshot as well
        # as the binding so a recovered Run/Lab record remains self-describing.
        canonical["scale"] = normalized.scale
        canonical["selection"] = {"scale": normalized.scale}
        return (
            canonical["installation_id"],
            canonical["asset_id"],
            canonical,
            normalized.model_dump(mode="json", exclude_none=True),
        )

    def _validate_run_links_in_tx(
        self,
        connection: sqlite3.Connection,
        *,
        project_id: str | None,
        composition_version_id: str | None,
        derivation: RunDerivation | None,
    ) -> None:
        if project_id is not None:
            row = connection.execute(
                "SELECT id FROM projects WHERE id=? AND deleted_at IS NULL",
                (project_id,),
            ).fetchone()
            if row is None:
                raise ProjectNotFoundError(details={"project_id": project_id})
        if composition_version_id is not None:
            row = connection.execute(
                "SELECT project_id FROM composition_versions WHERE id=?",
                (composition_version_id,),
            ).fetchone()
            if row is None:
                raise CompositionVersionNotFoundError(
                    details={"composition_version_id": composition_version_id}
                )
            if project_id is None or row["project_id"] != project_id:
                raise RunStateConflictError(
                    "Composition version does not belong to the requested project."
                )
        if derivation is not None:
            parent = connection.execute(
                "SELECT id FROM runs WHERE id=?",
                (derivation.parent_run_id,),
            ).fetchone()
            if parent is None:
                raise RunNotFoundError(details={"run_id": derivation.parent_run_id})
            if derivation.parent_artifact_id is not None:
                artifact = connection.execute(
                    "SELECT run_id FROM artifacts WHERE id=?",
                    (derivation.parent_artifact_id,),
                ).fetchone()
                if artifact is None:
                    raise ArtifactNotFoundError(
                        details={"artifact_id": derivation.parent_artifact_id}
                    )
                if artifact["run_id"] != derivation.parent_run_id:
                    raise RunStateConflictError(
                        "Parent artifact does not belong to the parent run."
                    )

    def _update_run_status(self, connection: sqlite3.Connection, run: Any, status: str) -> None:
        error = getattr(run, "error", None)
        connection.execute(
            """UPDATE runs SET
                status=?, started_at=?, finished_at=?, history_id=?,
                error_code=?, error_message=?, error_details_json=?
            WHERE id=?""",
            (
                status,
                run.started_at.isoformat() if run.started_at else None,
                run.finished_at.isoformat() if run.finished_at else None,
                getattr(run, "history_id", None),
                getattr(error, "code", None),
                getattr(error, "message", None),
                _json_dump(getattr(error, "details", {})) if error is not None else None,
                run.id,
            ),
        )

    def _finalize_completed(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        record: dict[str, Any],
        *,
        storage_root: str | Path | None,
    ) -> None:
        root = Path(storage_root).expanduser().resolve() if storage_root is not None else None
        if root is None:
            raise ArtifactIntegrityError(
                "Artifact storage root is unavailable for finalization.",
                details={"run_id": run_id},
            )
        provenance = record.get("provenance")
        artifacts = record.get("artifacts")
        if not isinstance(provenance, dict) or not isinstance(artifacts, list) or not artifacts:
            raise ArtifactIntegrityError(
                "Completed history is missing provenance or artifacts.",
                details={"run_id": run_id},
            )

        run_row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if run_row is None:
            raise RunNotFoundError(details={"run_id": run_id})

        requested_payload = _json_load(run_row["requested_payload_json"], {})
        resolved_seed = provenance.get("resolved_seed")
        effective_compute = record.get("effective_compute")
        if not isinstance(effective_compute, dict):
            effective_compute = {}
        effective_compute = dict(effective_compute)
        effective_compute.setdefault(
            "profile_id",
            provenance.get("runtime_profile_id") or run_row["runtime_profile_id"],
        )
        effective_compute.setdefault("device", provenance.get("device"))
        effective_compute.setdefault("dtype", provenance.get("dtype"))
        effective_compute.setdefault(
            "memory_mode", provenance.get("effective_memory_mode")
        )
        effective_payload = record.get("effective_payload")
        if not isinstance(effective_payload, dict):
            effective_payload = requested_payload
        warnings = record.get("warnings") if isinstance(record.get("warnings"), list) else []
        connection.execute(
            """UPDATE runs SET
                effective_payload_json=?, effective_compute_json=?, resolved_seed=?,
                history_id=?, warnings_json=?
            WHERE id=?""",
            (
                _json_dump(effective_payload),
                _json_dump(effective_compute),
                resolved_seed,
                str(record.get("id")) if record.get("id") is not None else None,
                _json_dump(warnings),
                run_id,
            ),
        )

        created_at = str(record.get("created_at") or _utc_now())
        take_metadata: dict[int, dict[str, Any]] = {}
        for item in artifacts:
            try:
                ordinal = int(item.get("take_index", 0))
            except (TypeError, ValueError, OverflowError):
                ordinal = 0
            resolved = item.get("resolved_seed")
            if isinstance(resolved, int) and not isinstance(resolved, bool):
                take_metadata.setdefault(ordinal, {})["resolved_seed"] = resolved
        take_ordinals = sorted({int(item.get("take_index", 0)) for item in artifacts})
        for ordinal in take_ordinals:
            connection.execute(
                "INSERT INTO takes(id, run_id, ordinal, label, metadata_json, created_at) VALUES(?,?,?,?,?,?)",
                (_take_id(run_id, ordinal), run_id, ordinal, None, _json_dump(take_metadata.get(ordinal, {})), created_at),
            )

        for item in artifacts:
            ordinal = int(item.get("take_index", 0))
            key = str(item["id"])
            verified = self._verify_artifact(root, item)
            parent_artifact_id = item.get("parent_artifact_id")
            if parent_artifact_id is not None:
                parent = connection.execute(
                    "SELECT id, run_id FROM artifacts WHERE id=?",
                    (parent_artifact_id,),
                ).fetchone()
                if parent is None:
                    raise ArtifactIntegrityError(
                        "Artifact lineage references an unknown parent artifact.",
                        details={"parent_artifact_id": parent_artifact_id},
                    )
                expected_parent_run = run_row["parent_run_id"]
                if expected_parent_run is None or parent["run_id"] != expected_parent_run:
                    raise ArtifactIntegrityError(
                        "Artifact lineage parent does not belong to the declared parent run.",
                        details={
                            "parent_artifact_id": parent_artifact_id,
                            "expected_parent_run_id": expected_parent_run,
                            "actual_parent_run_id": parent["run_id"],
                        },
                    )
            audio = verified.get("audio")
            connection.execute(
                """INSERT INTO artifacts(
                    id, run_id, take_id, artifact_key, kind, media_type,
                    storage_root, relative_path, sha256, size_bytes,
                    sample_rate, channels, subtype, bit_depth, frames, duration,
                    parent_artifact_id, lineage_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    _artifact_id(run_id, ordinal, key),
                    run_id,
                    _take_id(run_id, ordinal),
                    key,
                    str(item["kind"]),
                    str(item["media_type"]),
                    str(root),
                    str(item["path"]),
                    verified["sha256"],
                    verified["size_bytes"],
                    audio.get("sample_rate") if audio else None,
                    audio.get("channels") if audio else None,
                    audio.get("subtype") if audio else None,
                    audio.get("bit_depth") if audio else None,
                    audio.get("frames") if audio else None,
                    audio.get("duration") if audio else None,
                    parent_artifact_id,
                    _json_dump(item.get("lineage") if isinstance(item.get("lineage"), dict) else {}),
                    created_at,
                ),
            )

        model = provenance.get("model") if isinstance(provenance.get("model"), dict) else {}
        runtime = provenance.get("runtime") if isinstance(provenance.get("runtime"), dict) else {}
        run_columns = set(run_row.keys())
        stored_adapter_installation_id = (
            run_row["adapter_installation_id"] if "adapter_installation_id" in run_columns else None
        )
        stored_adapter_asset_id = (
            run_row["adapter_asset_id"] if "adapter_asset_id" in run_columns else None
        )
        stored_adapter_snapshot_json = (
            run_row["adapter_snapshot_json"] if "adapter_snapshot_json" in run_columns else None
        )
        stored_adapter_binding_json = (
            run_row["adapter_binding_json"] if "adapter_binding_json" in run_columns else None
        )
        connection.execute(
            """INSERT INTO provenance(
                run_id, model_id, model_pinned_revision, model_observed_revision,
                runtime_adapter_id, runtime_profile_id, runtime_package_name,
                runtime_pinned_revision, runtime_observed_revision,
                runtime_observed_version, app_source_revision, device, dtype,
                requested_memory_mode, effective_memory_mode, model_components_json,
                adapter_installation_id, adapter_asset_id, adapter_snapshot_json,
                adapter_binding_json, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                str(model.get("model_id") or "unknown"),
                model.get("pinned_revision"),
                model.get("observed_revision"),
                str(provenance.get("adapter_id") or "unknown"),
                str(provenance.get("runtime_profile_id") or run_row["runtime_profile_id"]),
                runtime.get("package_name"),
                runtime.get("pinned_revision"),
                runtime.get("observed_revision"),
                runtime.get("observed_version"),
                provenance.get("app_source_revision"),
                provenance.get("device"),
                provenance.get("dtype"),
                provenance.get("requested_memory_mode"),
                provenance.get("effective_memory_mode"),
                _json_dump(
                    provenance.get("model_components")
                    if isinstance(provenance.get("model_components"), dict)
                    else {}
                ),
                stored_adapter_installation_id,
                stored_adapter_asset_id,
                stored_adapter_snapshot_json,
                stored_adapter_binding_json,
                created_at,
            ),
        )

    @staticmethod
    def _verify_artifact(root: Path, item: dict[str, Any]) -> dict[str, Any]:
        relative_text = str(item.get("path") or "")
        relative = Path(relative_text)
        if not relative_text or relative.is_absolute():
            raise ArtifactIntegrityError(details={"path": relative_text})
        try:
            candidate = (root / relative).resolve()
            candidate.relative_to(root)
        except (OSError, RuntimeError) as exc:
            raise ArtifactIntegrityError(
                "Artifact path could not be resolved safely.",
                details={"path": relative_text},
                cause=exc,
            ) from exc
        except ValueError as exc:
            raise ArtifactIntegrityError(
                "Artifact path escapes the configured storage root.",
                details={"path": relative_text},
                cause=exc,
            ) from exc
        if not candidate.is_file():
            raise ArtifactIntegrityError(
                "Artifact file is missing.",
                details={"path": relative_text},
            )
        try:
            actual_hash = sha256_file(candidate)
            actual_size = int(candidate.stat().st_size)
        except OSError as exc:
            raise ArtifactIntegrityError(
                "Artifact file could not be read for integrity validation.",
                details={"path": relative_text},
                cause=exc,
            ) from exc
        claimed_hash = item.get("sha256")
        claimed_size = item.get("size_bytes")
        if claimed_hash is not None and str(claimed_hash) != actual_hash:
            raise ArtifactIntegrityError(
                "Artifact SHA-256 does not match the committed file.",
                details={"path": relative_text},
            )
        if claimed_size is not None and int(claimed_size) != actual_size:
            raise ArtifactIntegrityError(
                "Artifact size does not match the committed file.",
                details={"path": relative_text},
            )
        audio = None
        if str(item.get("media_type")) == "audio/wav":
            audio = read_wav_metadata(candidate)
        return {"sha256": actual_hash, "size_bytes": actual_size, "audio": audio}

    # ------------------------------------------------------------------
    # Lab comparisons, immutable candidate snapshots, and projections (W7)
    # ------------------------------------------------------------------
    @staticmethod
    def _lab_required_id(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 512:
            raise InvalidRequestError(f"{field_name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _lab_optional_id(value: Any, field_name: str) -> str | None:
        return None if value is None else DomainStore._lab_required_id(value, field_name)

    @staticmethod
    def _lab_kind(value: Any) -> str:
        kind = str(value or "engine")
        if kind not in {"engine", "seed", "runtime_profile", "adapter"}:
            raise InvalidRequestError(
                "Lab kind must be one of engine, seed, runtime_profile, or adapter.",
                details={"kind": kind},
            )
        return kind

    @staticmethod
    def _lab_note(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or len(value) > 4000:
            raise InvalidRequestError("Lab notes must be at most 4000 characters.")
        return value

    @staticmethod
    def _lab_rating(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise InvalidRequestError("Lab rating must be an integer from 1 to 5 or null.")
        try:
            rating = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidRequestError("Lab rating must be an integer from 1 to 5 or null.") from exc
        if rating < 1 or rating > 5:
            raise InvalidRequestError("Lab rating must be an integer from 1 to 5 or null.")
        return rating

    @staticmethod
    def _lab_input_value(candidate: Any, name: str, default: Any = None) -> Any:
        if isinstance(candidate, Mapping):
            return candidate.get(name, default)
        return getattr(candidate, name, default)

    def _build_lab_candidate_snapshot(
        self,
        candidate: Any,
        *,
        comparison_kind: str,
        comparison_basis: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Resolve a candidate from durable records and build trusted snapshot."""

        if isinstance(candidate, str):
            candidate = {"id": candidate}
        candidate_id = self._lab_input_value(candidate, "candidate_id") or self._lab_input_value(candidate, "id")
        candidate_id = self._lab_optional_id(candidate_id, "candidate_id")
        kind = self._lab_kind(self._lab_input_value(candidate, "kind", comparison_kind))
        run_id = self._lab_optional_id(self._lab_input_value(candidate, "run_id"), "run_id")
        take_id = self._lab_optional_id(self._lab_input_value(candidate, "take_id"), "take_id")
        artifact_id = self._lab_optional_id(self._lab_input_value(candidate, "artifact_id"), "artifact_id")
        label = self._lab_input_value(candidate, "label")
        if label is not None and (not isinstance(label, str) or len(label) > 512):
            raise InvalidRequestError("candidate label must be at most 512 characters")

        artifact: dict[str, Any] | None = None
        # Bare candidate IDs are accepted as a convenience and resolved in a
        # safe order (artifact -> run).  The resulting snapshot still comes
        # exclusively from durable rows.
        if candidate_id is not None and run_id is None and take_id is None and artifact_id is None:
            try:
                artifact = self.get_artifact(candidate_id)
            except ArtifactNotFoundError:
                try:
                    run_probe = self.get_run(candidate_id)
                except RunNotFoundError:
                    run_probe = None
                if run_probe is not None:
                    run_id = candidate_id
            else:
                artifact_id = candidate_id
        if artifact_id is not None:
            artifact = self.get_artifact(artifact_id)
            if run_id is not None and artifact["run_id"] != run_id:
                raise RunStateConflictError("Candidate artifact does not belong to candidate run.")
            run_id = run_id or artifact["run_id"]
            if take_id is not None and artifact["take_id"] != take_id:
                raise RunStateConflictError("Candidate artifact does not belong to candidate take.")
            take_id = take_id or artifact["take_id"]
        if run_id is None and take_id is None:
            raise InvalidRequestError(
                "Each Lab candidate must reference a run, take, or artifact.",
                details={"candidate_id": candidate_id},
            )
        if take_id is not None:
            connection = self._connect()
            try:
                take_row = connection.execute(
                    "SELECT * FROM takes WHERE id=?", (take_id,)
                ).fetchone()
            finally:
                connection.close()
            if take_row is None:
                raise RunStateConflictError("Candidate take was not found.")
            if run_id is not None and take_row["run_id"] != run_id:
                raise RunStateConflictError("Candidate take does not belong to candidate run.")
            run_id = run_id or take_row["run_id"]
        if run_id is None:
            raise InvalidRequestError("Candidate run could not be resolved.")
        run = self.get_run(run_id)
        if str(run.get("status") or "") != "completed":
            raise RunStateConflictError("Only completed Runs may be added to a Lab comparison.")
        expected_project = comparison_basis.get("project_id") if isinstance(comparison_basis, Mapping) else None
        expected_composition = comparison_basis.get("composition_version_id") if isinstance(comparison_basis, Mapping) else None
        if expected_project is not None and run.get("project_id") != expected_project:
            raise RunStateConflictError("Candidate run does not belong to the comparison project.")
        if expected_composition is not None and run.get("composition_version_id") != expected_composition:
            raise RunStateConflictError("Candidate run does not belong to the comparison composition.")
        if candidate_id is None:
            candidate_id = artifact_id or take_id or run_id
        if artifact is None and artifact_id is not None:
            artifact = self.get_artifact(artifact_id)
        if artifact is not None and artifact["run_id"] != run_id:
            raise RunStateConflictError("Candidate artifact does not belong to candidate run.")
        if take_id is not None and artifact is not None and artifact["take_id"] != take_id:
            raise RunStateConflictError("Candidate artifact does not belong to candidate take.")

        provenance = run.get("provenance") if isinstance(run.get("provenance"), dict) else {}
        timing = run.get("timing") if isinstance(run.get("timing"), dict) else {}
        adapter_binding = run.get("adapter_binding") if isinstance(run.get("adapter_binding"), Mapping) else {}
        adapter_snapshot = run.get("adapter_snapshot") if isinstance(run.get("adapter_snapshot"), Mapping) else None
        adapter_installation_id = run.get("adapter_installation_id") or adapter_binding.get("adapter_installation_id") or adapter_binding.get("installation_id")
        adapter_asset_id = run.get("adapter_asset_id") or adapter_binding.get("adapter_asset_id") or adapter_binding.get("asset_id")
        adapter_scale = adapter_binding.get("scale") if isinstance(adapter_binding, Mapping) else None
        if adapter_scale is None and isinstance(adapter_snapshot, Mapping):
            adapter_scale = adapter_snapshot.get("scale")
        # Generation duration/RTF is accepted only from persisted runtime
        # records.  Caller-provided candidate metadata never enters this path.
        generation_seconds: float | None = None
        for container in (run.get("effective_compute"), provenance, timing):
            if not isinstance(container, Mapping):
                continue
            for key in ("generation_seconds", "elapsed_seconds", "duration_seconds"):
                value = container.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        if float(value) >= 0 and float(value) == float(value):
                            generation_seconds = float(value)
                            break
                    except (TypeError, ValueError, OverflowError):
                        pass
            if generation_seconds is not None:
                break
        audio_duration: float | None = None
        if artifact and isinstance(artifact.get("audio"), Mapping):
            value = artifact["audio"].get("duration")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0:
                audio_duration = float(value)
        rtf = (
            generation_seconds / audio_duration
            if generation_seconds is not None and audio_duration and audio_duration > 0
            else None
        )
        gpu_metrics = None
        for container in (run.get("effective_compute"), provenance):
            if isinstance(container, Mapping) and isinstance(container.get("gpu_metrics"), Mapping):
                gpu_metrics = dict(container["gpu_metrics"])
                break
        snapshot = {
            "candidate_id": candidate_id,
            "kind": kind,
            "run": {
                "id": run["id"],
                "engine_id": run.get("engine_id"),
                "installation_id": run.get("installation_id"),
                "task_type": run.get("task_type"),
                "requested_payload": run.get("requested_payload", {}),
                "effective_payload": run.get("effective_payload"),
                "runtime_profile_id": run.get("runtime_profile_id"),
                "requested_seed": run.get("requested_seed"),
                "resolved_seed": run.get("resolved_seed"),
                "status": run.get("status"),
                "adapter_installation_id": adapter_installation_id,
                "adapter_asset_id": adapter_asset_id,
                "adapter_scale": adapter_scale,
                "adapter_snapshot": adapter_snapshot,
            },
            "take": (
                {"id": take_id, "run_id": run_id}
                if take_id is not None
                else None
            ),
            "artifact": artifact,
            "provenance": provenance,
        }
        basis = {
            "comparison_kind": comparison_kind,
            "candidate_kind": kind,
            "run_id": run_id,
            "take_id": take_id,
            "artifact_id": artifact_id,
            "requested": dict(comparison_basis),
        }
        return {
            "candidate_id": candidate_id,
            "kind": kind,
            "run_id": run_id,
            "take_id": take_id,
            "artifact_id": artifact_id,
            "label": label,
            "basis": basis,
            "basis_sha256": _canonical_sha256(basis),
            "snapshot": snapshot,
            "snapshot_sha256": _canonical_sha256(snapshot),
            "provenance": provenance,
            "timing": timing,
            "rtf": rtf,
            "gpu_metrics": gpu_metrics,
            "adapter_installation_id": adapter_installation_id,
            "adapter_asset_id": adapter_asset_id,
            "adapter_scale": adapter_scale,
            "adapter_snapshot": adapter_snapshot,
        }

    @staticmethod
    def _lab_item_row(row: sqlite3.Row, review: sqlite3.Row | None = None) -> dict[str, Any]:
        columns = set(row.keys())
        item = {
            "id": row["id"],
            "comparison_id": row["comparison_id"],
            "ordinal": int(row["ordinal"]),
            "kind": row["kind"],
            "candidate_id": row["candidate_id"],
            "run_id": row["run_id"],
            "take_id": row["take_id"],
            "artifact_id": row["artifact_id"],
            "basis": _json_load(row["basis_json"], {}),
            "basis_sha256": row["basis_sha256"],
            "snapshot": _json_load(row["snapshot_json"], {}),
            "snapshot_sha256": row["snapshot_sha256"],
            "provenance": _json_load(row["provenance_json"], {}),
            "timing": _json_load(row["timing_json"], {}),
            "rtf": float(row["rtf"]) if row["rtf"] is not None else None,
            "gpu_metrics": _json_load(row["gpu_metrics_json"], None),
            "created_at": row["created_at"],
        }
        if review is not None:
            item["review"] = {
                "id": int(review["evaluation_event_id"]),
                "item_id": review["item_id"],
                "comparison_id": review["comparison_id"],
                "rating": review["rating"],
                "note": review["note"],
                "favorite": bool(review["favorite"]) if review["favorite"] is not None else None,
                "created_at": review["reviewed_at"],
            }
        else:
            item["review"] = None
        return item

    def create_lab_comparison(
        self,
        comparison: Mapping[str, Any] | Any | None = None,
        *,
        id: str | None = None,
        project_id: str | None = None,
        composition_version_id: str | None = None,
        name: str | None = None,
        title: str | None = None,
        kind: str = "engine",
        comparison_family: str | None = None,
        candidates: list[Any] | tuple[Any, ...] | None = None,
        basis: Mapping[str, Any] | None = None,
        items: list[Any] | tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        # Lab service workers historically passed candidate IDs as the first
        # positional argument.  Treat a sequence as candidates while retaining
        # the typed/mapping comparison form for direct callers.
        if comparison is not None and isinstance(comparison, (list, tuple)) and candidates is None and items is None:
            candidates = list(comparison)
            comparison = None
        if comparison is not None:
            id = self._lab_input_value(comparison, "id", id)
            project_id = self._lab_input_value(comparison, "project_id", project_id)
            composition_version_id = self._lab_input_value(comparison, "composition_version_id", composition_version_id)
            name = self._lab_input_value(comparison, "name", name)
            title = self._lab_input_value(comparison, "title", title)
            kind = self._lab_input_value(comparison, "kind", kind)
            comparison_family = self._lab_input_value(comparison, "comparison_family", comparison_family)
            candidates = self._lab_input_value(comparison, "candidates", candidates)
            items = self._lab_input_value(comparison, "items", items)
            basis = self._lab_input_value(comparison, "basis", basis)
        selected_candidates = list(candidates if candidates is not None else (items or []))
        if len(selected_candidates) < 1 or len(selected_candidates) > 8:
            raise InvalidRequestError(
                "A Lab comparison requires between 1 and 8 candidates.",
                details={"minimum": 1, "maximum": 8},
            )
        kind = self._lab_kind(kind)
        comparison_family = self._lab_required_id(comparison_family or kind, "comparison_family")
        project_id = self._lab_optional_id(project_id, "project_id")
        composition_version_id = self._lab_optional_id(composition_version_id, "composition_version_id")
        if project_id is not None:
            self.get_project(project_id)
        if composition_version_id is not None:
            composition = self.get_composition_version(composition_version_id)
            if project_id is None:
                project_id = composition["project_id"]
            elif composition["project_id"] != project_id:
                raise RunStateConflictError("Composition version does not belong to project.")
        comparison_id = self._lab_required_id(id or str(uuid.uuid4()), "comparison_id")
        if name is not None and (not isinstance(name, str) or not name.strip() or len(name) > 512):
            raise InvalidRequestError("comparison name must be a non-empty string of at most 512 characters")
        if title is not None and (not isinstance(title, str) or not title.strip() or len(title) > 512):
            raise InvalidRequestError("comparison title must be a non-empty string of at most 512 characters")
        if basis is None:
            requested_basis: dict[str, Any] = {}
        elif isinstance(basis, Mapping):
            requested_basis = dict(basis)
        else:
            # Legacy Lab service uses a concise basis label such as
            # ``"composition"``.  Preserve that value under a typed key while
            # still hashing a canonical object server-side.
            requested_basis = {"value": basis}
        canonical_basis = {
            "kind": kind,
            "project_id": project_id,
            "composition_version_id": composition_version_id,
            "requested": requested_basis,
            "candidate_count": len(selected_candidates),
        }
        basis_json = _canonical_json(canonical_basis)
        basis_sha = hashlib.sha256(basis_json.encode("utf-8")).hexdigest()
        resolved_items = [
            self._build_lab_candidate_snapshot(
                candidate,
                comparison_kind=kind,
                comparison_basis=canonical_basis,
            )
            for candidate in selected_candidates
        ]
        comparison_snapshot = {
            "kind": kind,
            "basis": canonical_basis,
            "items": [
                {
                    "candidate_id": item.get("candidate_id"),
                    "kind": item.get("kind"),
                    "run_id": item.get("run_id"),
                    "take_id": item.get("take_id"),
                    "artifact_id": item.get("artifact_id"),
                    "snapshot_sha256": item.get("snapshot_sha256"),
                    "snapshot": item.get("snapshot"),
                }
                for item in resolved_items
            ],
        }
        comparison_snapshot_json = _canonical_json(comparison_snapshot)
        comparison_snapshot_sha = hashlib.sha256(
            comparison_snapshot_json.encode("utf-8")
        ).hexdigest()
        seen_ids: set[str] = set()
        for item in resolved_items:
            candidate_id = item.get("candidate_id")
            if candidate_id is not None:
                if candidate_id in seen_ids:
                    raise InvalidRequestError("candidate ids must be unique")
                seen_ids.add(candidate_id)
        now = _utc_now()
        with self._tx() as connection:
            if connection.execute("SELECT 1 FROM lab_comparisons WHERE id=?", (comparison_id,)).fetchone():
                raise CatalogConflictError(
                    "A Lab comparison with this id already exists.",
                    details={"comparison_id": comparison_id},
                )
            connection.execute(
                """INSERT INTO lab_comparisons(
                    id, project_id, composition_version_id, name, title, kind, comparison_family,
                    basis_json, basis_sha256, snapshot_json, snapshot_sha256, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    comparison_id,
                    project_id,
                    composition_version_id,
                    name,
                    title,
                    kind,
                    comparison_family,
                    basis_json,
                    basis_sha,
                    comparison_snapshot_json,
                    comparison_snapshot_sha,
                    now,
                    now,
                ),
            )
            for ordinal, item in enumerate(resolved_items):
                item_id = str(uuid.uuid5(LAB_ITEM_NAMESPACE, f"{comparison_id}:{ordinal}"))
                item["id"] = item_id
                item["comparison_id"] = comparison_id
                connection.execute(
                    """INSERT INTO lab_comparison_items(
                        id, comparison_id, ordinal, kind, candidate_id,
                        run_id, take_id, artifact_id, basis_json, basis_sha256,
                        snapshot_json, snapshot_sha256, provenance_json,
                        timing_json, rtf, gpu_metrics_json, created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        item_id,
                        comparison_id,
                        ordinal,
                        item["kind"],
                        item["candidate_id"],
                        item["run_id"],
                        item["take_id"],
                        item["artifact_id"],
                        _canonical_json(item["basis"]),
                        item["basis_sha256"],
                        _canonical_json(item["snapshot"]),
                        item["snapshot_sha256"],
                        _json_dump(item["provenance"]),
                        _json_dump(item["timing"]),
                        item["rtf"],
                        _json_dump(item["gpu_metrics"]) if item["gpu_metrics"] is not None else None,
                        now,
                    ),
                )
        return self.get_lab_comparison(comparison_id)

    create_comparison = create_lab_comparison

    def list_lab_candidates(
        self,
        *,
        project_id: str | None = None,
        composition_version_id: str | None = None,
        engine_id: str | None = None,
        runtime_profile_id: str | None = None,
        adapter_installation_id: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List server-derived candidate references for the Lab UI."""

        if kind is not None:
            kind = self._lab_kind(kind)
        runs = self.list_runs(limit=max(0, min(int(limit) * 4, 1000)), project_id=project_id, engine_id=engine_id)
        result: list[dict[str, Any]] = []
        for run in runs:
            if kind == "adapter" and run.get("engine_id") != "ace-step-1.5":
                # Adapter comparisons are currently an ACE-Step-only
                # capability; keep MiniMax candidates out of that filter
                # rather than presenting a pair that can only fail later.
                continue
            if composition_version_id is not None and run.get("composition_version_id") != composition_version_id:
                continue
            if runtime_profile_id is not None and run.get("runtime_profile_id") != runtime_profile_id:
                continue
            if adapter_installation_id is not None and run.get("adapter_installation_id") != adapter_installation_id:
                continue
            takes = self.list_takes(run["id"])
            if not takes:
                takes = [{"id": None, "run_id": run["id"], "ordinal": 0, "artifacts": []}]
            for take in takes:
                artifacts = take.get("artifacts") or []
                if not artifacts:
                    artifacts = [None]
                for artifact in artifacts:
                    candidate_kind = kind or "engine"
                    candidate_id = (
                        artifact.get("id") if isinstance(artifact, Mapping) else None
                    ) or take.get("id") or run["id"]
                    item = {
                        "id": candidate_id,
                        "candidate_id": candidate_id,
                        "kind": candidate_kind,
                        "run_id": run["id"],
                        "take_id": take.get("id"),
                        "artifact_id": artifact.get("id") if isinstance(artifact, Mapping) else None,
                        "project_id": run.get("project_id"),
                        "composition_version_id": run.get("composition_version_id"),
                        "engine_id": run.get("engine_id"),
                        "runtime_profile_id": run.get("runtime_profile_id"),
                        "adapter_installation_id": run.get("adapter_installation_id"),
                        "adapter_asset_id": run.get("adapter_asset_id"),
                        "adapter_scale": (
                            run.get("adapter_scale")
                            if run.get("adapter_scale") is not None
                            else (
                                run.get("adapter_binding", {}).get("scale")
                                if isinstance(run.get("adapter_binding"), Mapping)
                                else None
                            )
                        ),
                        "seed": run["resolved_seed"] if run.get("resolved_seed") is not None else run.get("requested_seed"),
                        "status": run.get("status"),
                        "run": run,
                        "take": take,
                        "artifact": artifact,
                    }
                    result.append(item)
                    if len(result) >= int(limit):
                        return result
        return result

    get_lab_candidates = list_lab_candidates
    list_model_lab_candidates = list_lab_candidates

    def list_lab_comparisons(
        self,
        *,
        project_id: str | None = None,
        composition_version_id: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if project_id is not None:
            clauses.append("project_id=?")
            values.append(project_id)
        if composition_version_id is not None:
            clauses.append("composition_version_id=?")
            values.append(composition_version_id)
        if kind is not None:
            clauses.append("kind=?")
            values.append(self._lab_kind(kind))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM lab_comparisons {where} ORDER BY created_at DESC, id LIMIT ?",
                values,
            ).fetchall()
        finally:
            connection.close()
        return [self._lab_comparison_summary(row) for row in rows]

    list_comparisons = list_lab_comparisons

    @staticmethod
    def _lab_comparison_summary(row: sqlite3.Row) -> dict[str, Any]:
        columns = set(row.keys())
        return {
            "id": row["id"],
            "comparison_id": row["id"],
            "project_id": row["project_id"],
            "composition_version_id": row["composition_version_id"] if "composition_version_id" in columns else None,
            "name": row["name"],
            "title": row["title"],
            "kind": row["kind"],
            "comparison_family": row["comparison_family"] if "comparison_family" in columns else row["kind"],
            "basis": _json_load(row["basis_json"], {}),
            "basis_sha256": row["basis_sha256"],
            "snapshot": _json_load(row["snapshot_json"], {}) if "snapshot_json" in columns else {},
            "snapshot_sha256": row["snapshot_sha256"] if "snapshot_sha256" in columns else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_lab_comparison(self, comparison_id: str) -> dict[str, Any]:
        comparison_id = self._lab_required_id(comparison_id, "comparison_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM lab_comparisons WHERE id=?", (comparison_id,)
            ).fetchone()
            if row is None:
                raise LabComparisonNotFoundError(
                    "The Lab comparison was not found.",
                    details={"comparison_id": comparison_id},
                )
            item_rows = connection.execute(
                """SELECT i.*, r.item_id AS review_item_id,
                          r.comparison_id AS review_comparison_id,
                          r.evaluation_event_id, r.rating, r.note AS review_note,
                          r.favorite, r.reviewed_at
                   FROM lab_comparison_items i
                   LEFT JOIN current_item_reviews r ON r.item_id=i.id
                   WHERE i.comparison_id=? ORDER BY i.ordinal""",
                (comparison_id,),
            ).fetchall()
            decision = connection.execute(
                "SELECT * FROM current_comparison_decisions WHERE comparison_id=?",
                (comparison_id,),
            ).fetchone()
            adoptions = connection.execute(
                "SELECT * FROM current_adoptions WHERE comparison_id=? ORDER BY item_id",
                (comparison_id,),
            ).fetchall()
        finally:
            connection.close()
        items: list[dict[str, Any]] = []
        for item_row in item_rows:
            review = None
            if item_row["review_item_id"] is not None:
                review = {
                    "evaluation_event_id": item_row["evaluation_event_id"],
                    "item_id": item_row["review_item_id"],
                    "comparison_id": item_row["review_comparison_id"],
                    "rating": item_row["rating"],
                    "note": item_row["review_note"],
                    "favorite": bool(item_row["favorite"]) if item_row["favorite"] is not None else None,
                    "reviewed_at": item_row["reviewed_at"],
                }
            # sqlite Row contains the item columns plus review aliases; the
            # converter only dereferences the former.
            items.append(self._lab_item_row(item_row, review))
        decision_payload = None
        if decision is not None:
            decision_payload = {
                "evaluation_event_id": decision["evaluation_event_id"],
                "comparison_id": decision["comparison_id"],
                "decision": decision["decision"],
                "item_id": decision["item_id"],
                "winner_item_id": decision["winner_item_id"],
                "note": decision["note"],
                "decided_at": decision["decided_at"],
            }
        adoption_payload = [
            {
                "evaluation_event_id": row["evaluation_event_id"],
                "comparison_id": row["comparison_id"],
                "item_id": row["item_id"],
                "adopted": bool(row["adopted"]),
                "note": row["note"],
                "adopted_at": row["adopted_at"],
            }
            for row in adoptions
        ]
        result = self._lab_comparison_summary(row)
        result.update(
            {
                "items": items,
                "decision": decision_payload,
                "adoptions": adoption_payload,
            }
        )
        return result

    get_comparison = get_lab_comparison

    def list_lab_comparison_items(self, comparison_id: str) -> list[dict[str, Any]]:
        comparison = self.get_lab_comparison(comparison_id)
        return comparison["items"]

    list_comparison_items = list_lab_comparison_items

    def get_lab_comparison_item(self, item_id: str) -> dict[str, Any]:
        item_id = self._lab_required_id(item_id, "item_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM lab_comparison_items WHERE id=?", (item_id,)
            ).fetchone()
            review = connection.execute(
                "SELECT * FROM current_item_reviews WHERE item_id=?", (item_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise LabComparisonItemNotFoundError(details={"item_id": item_id})
        return self._lab_item_row(row, review)

    get_comparison_item = get_lab_comparison_item

    def list_lab_evaluation_events(
        self,
        comparison_id: str | None = None,
        *,
        item_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if comparison_id is not None:
            clauses.append("comparison_id=?")
            values.append(self._lab_required_id(comparison_id, "comparison_id"))
        if item_id is not None:
            clauses.append("item_id=?")
            values.append(self._lab_required_id(item_id, "item_id"))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM lab_evaluation_events {where} ORDER BY id", values
            ).fetchall()
        finally:
            connection.close()
        return [self._lab_event_row(row) for row in rows]

    list_evaluation_events = list_lab_evaluation_events
    list_lab_comparison_events = list_lab_evaluation_events
    list_lab_events = list_lab_evaluation_events

    @staticmethod
    def _lab_event_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "comparison_id": row["comparison_id"],
            "item_id": row["item_id"],
            "event_type": row["event_type"],
            "event_kind": row["event_kind"],
            "rating": row["rating"],
            "note": row["note"],
            "favorite": bool(row["favorite"]) if row["favorite"] is not None else None,
            "decision": row["decision"],
            "winner_item_id": row["winner_item_id"],
            "adopted": bool(row["adopted"]) if row["adopted"] is not None else None,
            "payload": _json_load(row["payload_json"], {}),
            "created_at": row["created_at"],
        }

    def append_lab_review(
        self,
        comparison_id: str,
        item_id: str,
        *,
        rating: int | None | object = _UNSET,
        note: str | None | object = _UNSET,
        favorite: bool | None | object = _UNSET,
    ) -> dict[str, Any]:
        comparison_id = self._lab_required_id(comparison_id, "comparison_id")
        item_id = self._lab_required_id(item_id, "item_id")
        connection = self._connect()
        try:
            prior = connection.execute(
                "SELECT rating, note, favorite FROM current_item_reviews WHERE item_id=? AND comparison_id=?",
                (item_id, comparison_id),
            ).fetchone()
        finally:
            connection.close()
        if rating is _UNSET:
            rating = prior["rating"] if prior is not None else None
        else:
            rating = self._lab_rating(rating)
        if note is _UNSET:
            note = prior["note"] if prior is not None else None
        else:
            note = self._lab_note(note)
        if favorite is _UNSET:
            favorite = bool(prior["favorite"]) if prior is not None and prior["favorite"] is not None else None
        if favorite is not None and not isinstance(favorite, bool):
            raise InvalidRequestError("favorite must be boolean or null")
        now = _utc_now()
        with self._tx() as connection:
            item = connection.execute(
                "SELECT id, comparison_id FROM lab_comparison_items WHERE id=?", (item_id,)
            ).fetchone()
            if item is None or item["comparison_id"] != comparison_id:
                raise RunStateConflictError("Lab review item does not belong to comparison.")
            payload = {"rating": rating, "note": note, "favorite": favorite}
            cursor = connection.execute(
                """INSERT INTO lab_evaluation_events(
                    comparison_id, item_id, event_type, event_kind,
                    rating, note, favorite, payload_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (comparison_id, item_id, "review", "review", rating, note,
                 int(favorite) if favorite is not None else None, _canonical_json(payload), now),
            )
            event_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO current_item_reviews(
                    item_id, comparison_id, evaluation_event_id, rating,
                    note, favorite, reviewed_at
                ) VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(item_id) DO UPDATE SET
                    comparison_id=excluded.comparison_id,
                    evaluation_event_id=excluded.evaluation_event_id,
                    rating=excluded.rating,
                    note=excluded.note,
                    favorite=excluded.favorite,
                    reviewed_at=excluded.reviewed_at""",
                (item_id, comparison_id, event_id, rating, note,
                 int(favorite) if favorite is not None else None, now),
            )
        return {
            "id": event_id,
            "evaluation_event_id": event_id,
            "comparison_id": comparison_id,
            "item_id": item_id,
            "rating": rating,
            "note": note,
            "favorite": favorite,
            "created_at": now,
        }

    record_lab_review = append_lab_review

    def create_lab_review(
        self,
        item_id: str,
        *,
        comparison_id: str | None = None,
        rating: int | None = None,
        note: str | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any]:
        item_id = self._lab_required_id(item_id, "item_id")
        if comparison_id is None:
            row = self.get_lab_comparison_item(item_id)
            comparison_id = row["comparison_id"]
        return self.append_lab_review(
            comparison_id,
            item_id,
            rating=rating,
            note=note,
            favorite=favorite,
        )

    review_lab_item = create_lab_review

    def get_current_item_review(self, item_id: str) -> dict[str, Any] | None:
        item_id = self._lab_required_id(item_id, "item_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM current_item_reviews WHERE item_id=?", (item_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return {
            "id": int(row["evaluation_event_id"]),
            "evaluation_event_id": int(row["evaluation_event_id"]),
            "item_id": row["item_id"],
            "comparison_id": row["comparison_id"],
            "rating": row["rating"],
            "note": row["note"],
            "favorite": bool(row["favorite"]) if row["favorite"] is not None else None,
            "created_at": row["reviewed_at"],
        }

    current_item_review = get_current_item_review

    def list_current_item_reviews(self, comparison_id: str | None = None) -> list[dict[str, Any]]:
        clauses = "WHERE comparison_id=?" if comparison_id is not None else ""
        values: tuple[Any, ...] = (comparison_id,) if comparison_id is not None else ()
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM current_item_reviews {clauses} ORDER BY item_id", values
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "id": int(row["evaluation_event_id"]),
                "evaluation_event_id": int(row["evaluation_event_id"]),
                "item_id": row["item_id"],
                "comparison_id": row["comparison_id"],
                "rating": row["rating"],
                "note": row["note"],
                "favorite": bool(row["favorite"]) if row["favorite"] is not None else None,
                "created_at": row["reviewed_at"],
            }
            for row in rows
        ]

    def append_lab_decision(
        self,
        comparison_id: str,
        *,
        decision: str = "keep",
        item_id: str | None = None,
        winner_item_id: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        comparison_id = self._lab_required_id(comparison_id, "comparison_id")
        decision = self._lab_required_id(decision, "decision")
        item_id = self._lab_optional_id(item_id, "item_id")
        winner_item_id = self._lab_optional_id(winner_item_id, "winner_item_id") or item_id
        note = self._lab_note(note)
        with self._tx() as connection:
            comparison = connection.execute(
                "SELECT id FROM lab_comparisons WHERE id=?", (comparison_id,)
            ).fetchone()
            if comparison is None:
                raise RunStateConflictError("The Lab comparison was not found.")
            for candidate_id in {item_id, winner_item_id} - {None}:
                item = connection.execute(
                    "SELECT comparison_id FROM lab_comparison_items WHERE id=?", (candidate_id,)
                ).fetchone()
                if item is None or item["comparison_id"] != comparison_id:
                    raise RunStateConflictError("Lab decision item does not belong to comparison.")
            now = _utc_now()
            payload = {
                "decision": decision,
                "item_id": item_id,
                "winner_item_id": winner_item_id,
                "note": note,
            }
            cursor = connection.execute(
                """INSERT INTO lab_evaluation_events(
                    comparison_id, item_id, event_type, event_kind,
                    decision, winner_item_id, note, payload_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (comparison_id, item_id, "decision", "decision", decision,
                 winner_item_id, note, _canonical_json(payload), now),
            )
            event_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO current_comparison_decisions(
                    comparison_id, evaluation_event_id, decision, item_id,
                    winner_item_id, note, decided_at
                ) VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(comparison_id) DO UPDATE SET
                    evaluation_event_id=excluded.evaluation_event_id,
                    decision=excluded.decision,
                    item_id=excluded.item_id,
                    winner_item_id=excluded.winner_item_id,
                    note=excluded.note,
                    decided_at=excluded.decided_at""",
                (comparison_id, event_id, decision, item_id, winner_item_id, note, now),
            )
        return {
            "id": event_id,
            "evaluation_event_id": event_id,
            "comparison_id": comparison_id,
            "decision": decision,
            "item_id": item_id,
            "winner_item_id": winner_item_id,
            "note": note,
            "created_at": now,
        }

    record_lab_decision = append_lab_decision
    decide_lab_comparison = append_lab_decision

    def get_current_comparison_decision(self, comparison_id: str) -> dict[str, Any] | None:
        comparison_id = self._lab_required_id(comparison_id, "comparison_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM current_comparison_decisions WHERE comparison_id=?",
                (comparison_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return {
            "id": int(row["evaluation_event_id"]),
            "evaluation_event_id": int(row["evaluation_event_id"]),
            "comparison_id": row["comparison_id"],
            "decision": row["decision"],
            "item_id": row["item_id"],
            "winner_item_id": row["winner_item_id"],
            "note": row["note"],
            "created_at": row["decided_at"],
        }

    current_comparison_decision = get_current_comparison_decision

    def append_lab_adoption(
        self,
        comparison_id: str,
        item_id: str,
        *,
        adopted: bool = True,
        note: str | None = None,
    ) -> dict[str, Any]:
        comparison_id = self._lab_required_id(comparison_id, "comparison_id")
        item_id = self._lab_required_id(item_id, "item_id")
        if not isinstance(adopted, bool):
            raise InvalidRequestError("adopted must be boolean")
        note = self._lab_note(note)
        now = _utc_now()
        with self._tx() as connection:
            item = connection.execute(
                "SELECT comparison_id FROM lab_comparison_items WHERE id=?", (item_id,)
            ).fetchone()
            if item is None or item["comparison_id"] != comparison_id:
                raise RunStateConflictError("Lab adoption item does not belong to comparison.")
            decision = connection.execute(
                "SELECT winner_item_id, item_id FROM current_comparison_decisions WHERE comparison_id=?",
                (comparison_id,),
            ).fetchone()
            winner = decision["winner_item_id"] if decision is not None else None
            winner = winner or (decision["item_id"] if decision is not None else None)
            if winner != item_id:
                raise RunStateConflictError(
                    "A current winner is required before adopting a Lab item."
                )
            payload = {"item_id": item_id, "adopted": adopted, "note": note}
            cursor = connection.execute(
                """INSERT INTO lab_evaluation_events(
                    comparison_id, item_id, event_type, event_kind,
                    adopted, note, payload_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (comparison_id, item_id, "adoption", "adoption", int(adopted), note, _canonical_json(payload), now),
            )
            event_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO current_adoptions(
                    item_id, comparison_id, evaluation_event_id, adopted,
                    note, adopted_at
                ) VALUES(?,?,?,?,?,?)
                ON CONFLICT(item_id) DO UPDATE SET
                    comparison_id=excluded.comparison_id,
                    evaluation_event_id=excluded.evaluation_event_id,
                    adopted=excluded.adopted,
                    note=excluded.note,
                    adopted_at=excluded.adopted_at""",
                (item_id, comparison_id, event_id, int(adopted), note, now),
            )
        return {
            "id": event_id,
            "evaluation_event_id": event_id,
            "comparison_id": comparison_id,
            "item_id": item_id,
            "adopted": adopted,
            "note": note,
            "created_at": now,
        }

    record_lab_adoption = append_lab_adoption
    adopt_lab_item = append_lab_adoption

    def get_current_adoption(self, item_id: str) -> dict[str, Any] | None:
        item_id = self._lab_required_id(item_id, "item_id")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM current_adoptions WHERE item_id=?", (item_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return {
            "id": int(row["evaluation_event_id"]),
            "evaluation_event_id": int(row["evaluation_event_id"]),
            "comparison_id": row["comparison_id"],
            "item_id": row["item_id"],
            "adopted": bool(row["adopted"]),
            "note": row["note"],
            "created_at": row["adopted_at"],
        }

    current_adoption = get_current_adoption

    def list_current_adoptions(self, comparison_id: str | None = None) -> list[dict[str, Any]]:
        clauses = "WHERE comparison_id=?" if comparison_id is not None else ""
        values: tuple[Any, ...] = (comparison_id,) if comparison_id is not None else ()
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM current_adoptions {clauses} ORDER BY item_id", values
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "id": int(row["evaluation_event_id"]),
                "evaluation_event_id": int(row["evaluation_event_id"]),
                "comparison_id": row["comparison_id"],
                "item_id": row["item_id"],
                "adopted": bool(row["adopted"]),
                "note": row["note"],
                "created_at": row["adopted_at"],
            }
            for row in rows
        ]

    def get_run(self, run_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            provenance = connection.execute(
                "SELECT * FROM provenance WHERE run_id=?", (run_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise RunNotFoundError(details={"run_id": run_id})
        return self._run_row(row, provenance)

    def list_runs(
        self,
        *,
        limit: int = 100,
        project_id: str | None = None,
        engine_id: str | None = None,
        unassigned: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if project_id is not None:
            clauses.append("project_id=?")
            values.append(project_id)
        elif unassigned:
            clauses.append("project_id IS NULL")
        if engine_id is not None:
            clauses.append("engine_id=?")
            values.append(engine_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        values.append(max(0, int(limit)))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT * FROM runs {where} ORDER BY submitted_at DESC LIMIT ?",
                values,
            ).fetchall()
            provenance_rows = connection.execute("SELECT * FROM provenance").fetchall()
        finally:
            connection.close()
        provenance_by_run = {row["run_id"]: row for row in provenance_rows}
        return [self._run_row(row, provenance_by_run.get(row["id"])) for row in rows]

    @staticmethod
    def _run_row(row: sqlite3.Row, provenance: sqlite3.Row | None) -> dict[str, Any]:
        derivation = None
        if row["parent_run_id"] is not None:
            derivation = {
                "parent_run_id": row["parent_run_id"],
                "parent_artifact_id": row["parent_artifact_id"],
                "kind": row["derivation_kind"],
                "parameters": _json_load(row["derivation_json"], {}),
            }
        error = None
        if row["error_code"] is not None:
            error = {
                "code": row["error_code"],
                "message": row["error_message"],
                "details": _json_load(row["error_details_json"], {}),
            }
        provenance_payload = None
        if provenance is not None:
            provenance_payload = {
                "model_id": provenance["model_id"],
                "model_pinned_revision": provenance["model_pinned_revision"],
                "model_observed_revision": provenance["model_observed_revision"],
                "runtime_adapter_id": provenance["runtime_adapter_id"],
                "runtime_profile_id": provenance["runtime_profile_id"],
                "runtime_package_name": provenance["runtime_package_name"],
                "runtime_pinned_revision": provenance["runtime_pinned_revision"],
                "runtime_observed_revision": provenance["runtime_observed_revision"],
                "runtime_observed_version": provenance["runtime_observed_version"],
                "app_source_revision": provenance["app_source_revision"],
                "device": provenance["device"],
                "dtype": provenance["dtype"],
                "requested_memory_mode": provenance["requested_memory_mode"],
                "effective_memory_mode": provenance["effective_memory_mode"],
                "model_components": _json_load(
                    provenance["model_components_json"]
                    if "model_components_json" in provenance.keys()
                    else None,
                    {},
                ),
            }
            provenance_columns = set(provenance.keys())
            provenance_payload.update(
                {
                    "adapter_installation_id": (
                        provenance["adapter_installation_id"]
                        if "adapter_installation_id" in provenance_columns
                        else None
                    ),
                    "adapter_asset_id": (
                        provenance["adapter_asset_id"]
                        if "adapter_asset_id" in provenance_columns
                        else None
                    ),
                    "adapter_snapshot": _json_load(
                        provenance["adapter_snapshot_json"]
                        if "adapter_snapshot_json" in provenance_columns
                        else None,
                        None,
                    ),
                }
            )
        run_columns = set(row.keys())
        component_snapshot = _json_load(
            row["component_installation_snapshots_json"]
            if "component_installation_snapshots_json" in run_columns
            else None,
            None,
        )
        snapshot = {
            "engine": _json_load(row["engine_snapshot_json"], None),
            "task": _json_load(row["task_snapshot_json"], None),
            "installation": _json_load(row["installation_snapshot_json"], None),
            "runtime_profile": _json_load(row["runtime_profile_snapshot_json"], None),
            "components": component_snapshot,
            # Additive aliases keep clients from having to know whether the
            # field originated as a run-envelope or catalog term.
            "component_installations": component_snapshot,
            "component_installation_snapshots": component_snapshot,
            "adapter": _json_load(
                row["adapter_snapshot_json"]
                if "adapter_snapshot_json" in run_columns
                else None,
                None,
            ),
            "adapter_snapshot": _json_load(
                row["adapter_snapshot_json"]
                if "adapter_snapshot_json" in run_columns
                else None,
                None,
            ),
        }
        adapter_installation_id = (
            row["adapter_installation_id"] if "adapter_installation_id" in run_columns else None
        )
        adapter_asset_id = row["adapter_asset_id"] if "adapter_asset_id" in run_columns else None
        adapter_binding = _json_load(
            row["adapter_binding_json"] if "adapter_binding_json" in run_columns else None,
            None,
        )
        return {
            "schema_version": WIRE_SCHEMA_VERSION,
            "id": row["id"],
            "project_id": row["project_id"],
            "composition_version_id": row["composition_version_id"],
            "engine_id": row["engine_id"],
            "installation_id": row["installation_id"],
            "task_type": row["task_type"],
            "requested_payload": _json_load(row["requested_payload_json"], {}),
            "effective_payload": _json_load(row["effective_payload_json"], None),
            "runtime_profile_id": row["runtime_profile_id"],
            "requested_compute": _json_load(row["requested_compute_json"], {}),
            "effective_compute": _json_load(row["effective_compute_json"], None),
            "requested_seed": row["requested_seed"],
            "resolved_seed": row["resolved_seed"],
            "derivation": derivation,
            "status": row["status"],
            "timing": {
                "submitted_at": row["submitted_at"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
            },
            "history_id": row["history_id"],
            "error": error,
            "warnings": _json_load(row["warnings_json"], []),
            "provenance": provenance_payload,
            "catalog_snapshot": snapshot if any(value is not None for value in snapshot.values()) else None,
            "adapter_installation_id": adapter_installation_id,
            "adapter_asset_id": adapter_asset_id,
            "adapter_scale": (
                adapter_binding.get("scale")
                if isinstance(adapter_binding, Mapping)
                else None
            ),
            "adapter": adapter_binding,
            "adapter_binding": adapter_binding,
            "adapter_selection": adapter_binding,
            "adapter_snapshot": snapshot.get("adapter_snapshot"),
        }

    def list_run_events(self, run_id: str) -> list[dict[str, Any]]:
        self.get_run(run_id)
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM run_events WHERE run_id=? ORDER BY sequence_number",
                (run_id,),
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "id": int(row["id"]),
                "run_id": row["run_id"],
                "sequence_number": int(row["sequence_number"]),
                "status": row["status"],
                "phase": row["phase"],
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "message": row["message"],
                "data": _json_load(row["data_json"], {}),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_takes(self, run_id: str) -> list[dict[str, Any]]:
        self.get_run(run_id)
        connection = self._connect()
        try:
            takes = connection.execute(
                "SELECT * FROM takes WHERE run_id=? ORDER BY ordinal", (run_id,)
            ).fetchall()
            artifacts = connection.execute(
                "SELECT * FROM artifacts WHERE run_id=? ORDER BY take_id, artifact_key", (run_id,)
            ).fetchall()
        finally:
            connection.close()
        by_take: dict[str, list[dict[str, Any]]] = {}
        for row in artifacts:
            by_take.setdefault(row["take_id"], []).append(self._artifact_row(row))
        return [
            {
                "id": row["id"],
                "run_id": row["run_id"],
                "ordinal": int(row["ordinal"]),
                "label": row["label"],
                "metadata": _json_load(row["metadata_json"], {}),
                "artifacts": by_take.get(row["id"], []),
                "created_at": row["created_at"],
            }
            for row in takes
        ]

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        finally:
            connection.close()
        if row is None:
            raise ArtifactNotFoundError(details={"artifact_id": artifact_id})
        return self._artifact_row(row)

    @staticmethod
    def _artifact_row(row: sqlite3.Row) -> dict[str, Any]:
        audio = None
        if row["sample_rate"] is not None:
            audio = {
                "sample_rate": int(row["sample_rate"]),
                "channels": int(row["channels"]),
                "subtype": row["subtype"],
                "bit_depth": int(row["bit_depth"]),
                "frames": int(row["frames"]),
                "duration": float(row["duration"]),
            }
        return {
            "id": row["id"],
            "run_id": row["run_id"],
            "take_id": row["take_id"],
            "key": row["artifact_key"],
            "kind": row["kind"],
            "media_type": row["media_type"],
            "sha256": row["sha256"],
            "size_bytes": int(row["size_bytes"]),
            "audio": audio,
            "parent_artifact_id": row["parent_artifact_id"],
            "lineage": _json_load(row["lineage_json"], {}),
            "created_at": row["created_at"],
        }

    def resolve_artifact_file(self, artifact_id: str) -> tuple[Path, str]:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        finally:
            connection.close()
        if row is None:
            raise ArtifactNotFoundError(details={"artifact_id": artifact_id})
        root = Path(row["storage_root"]).expanduser().resolve()
        verified = self._verify_artifact(
            root,
            {
                "path": row["relative_path"],
                "sha256": row["sha256"],
                "size_bytes": row["size_bytes"],
                "media_type": row["media_type"],
            },
        )
        path = (root / Path(row["relative_path"])).resolve()
        if verified["sha256"] != row["sha256"]:
            raise ArtifactIntegrityError(details={"artifact_id": artifact_id})
        return path, str(row["media_type"])

    def select_take(
        self,
        run_id: str,
        *,
        take_id: str,
        artifact_id: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        self.get_run(run_id)
        created_at = _utc_now()
        with self._tx() as connection:
            take = connection.execute(
                "SELECT run_id FROM takes WHERE id=?", (take_id,)
            ).fetchone()
            if take is None or take["run_id"] != run_id:
                raise RunStateConflictError(
                    "Selected take does not belong to the run.",
                    details={"run_id": run_id, "take_id": take_id},
                )
            if artifact_id is not None:
                artifact = connection.execute(
                    "SELECT run_id, take_id FROM artifacts WHERE id=?", (artifact_id,)
                ).fetchone()
                if artifact is None:
                    raise ArtifactNotFoundError(details={"artifact_id": artifact_id})
                if artifact["run_id"] != run_id or artifact["take_id"] != take_id:
                    raise RunStateConflictError(
                        "Selected artifact does not belong to the selected take."
                    )
            cursor = connection.execute(
                "INSERT INTO selection_events(run_id, take_id, artifact_id, note, created_at) VALUES(?,?,?,?,?)",
                (run_id, take_id, artifact_id, note, created_at),
            )
            selection_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO current_selections(
                    run_id, selection_event_id, take_id, artifact_id, selected_at
                ) VALUES(?,?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    selection_event_id=excluded.selection_event_id,
                    take_id=excluded.take_id,
                    artifact_id=excluded.artifact_id,
                    selected_at=excluded.selected_at""",
                (run_id, selection_id, take_id, artifact_id, created_at),
            )
        return self.get_current_selection(run_id)

    def get_current_selection(self, run_id: str) -> dict[str, Any]:
        self.get_run(run_id)
        connection = self._connect()
        try:
            row = connection.execute(
                """SELECT e.* FROM current_selections c
                JOIN selection_events e ON e.id=c.selection_event_id
                WHERE c.run_id=?""",
                (run_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise RunStateConflictError(
                "The run has no current take selection.",
                # Stable machine-readable reason for a first-load/no-selection
                # UI state.  Keep the existing error code and human message so
                # older clients remain compatible.
                details={"run_id": run_id, "reason": "no_current_selection"},
            )
        return {
            "id": int(row["id"]),
            "run_id": row["run_id"],
            "take_id": row["take_id"],
            "artifact_id": row["artifact_id"],
            "note": row["note"],
            "created_at": row["created_at"],
        }

    def get_run_lineage(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        connection = self._connect()
        try:
            children = connection.execute(
                "SELECT id FROM runs WHERE parent_run_id=? ORDER BY submitted_at", (run_id,)
            ).fetchall()
        finally:
            connection.close()
        derivation = run["derivation"] or {}
        return {
            "run_id": run_id,
            "parent_run_id": derivation.get("parent_run_id"),
            "parent_artifact_id": derivation.get("parent_artifact_id"),
            "derivation_kind": derivation.get("kind"),
            "derivation": derivation.get("parameters") or {},
            "child_run_ids": [row["id"] for row in children],
        }

    def recover_v1_history(self, history: HistoryStore) -> int:
        recovered = 0
        root = history.root.resolve()
        records = history.list(limit=None)
        for record in reversed(records):
            try:
                schema_version = int(
                    record.get("schema_version", 0) or 0
                )
            except (TypeError, ValueError, OverflowError):
                continue
            if schema_version != 1:
                continue
            try:
                _validate_v1_recovery_record(record)
                if self._recover_one_v1(record, root):
                    recovered += 1
            except (
                _LegacyV1RecordError,
                ValidationError,
                ArtifactIntegrityError,
                OutputWriteError,
                OSError,
                wave.Error,
                EOFError,
            ):
                # Legacy v1 filesystem records are untrusted read-through
                # input. One malformed artifact must not abort startup or
                # prevent later valid records from being recovered.
                continue
        return recovered

    def _recover_one_v1(self, record: dict[str, Any], root: Path) -> bool:
        run_record = record["run"]
        run_id = str(run_record["id"])
        with self._tx() as connection:
            existing = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if existing is not None and existing["status"] in TERMINAL_STATUSES:
                return False
            runtime = run_record.get("runtime") if isinstance(run_record.get("runtime"), dict) else {}
            task = run_record.get("task") if isinstance(run_record.get("task"), dict) else {}
            derivation_data = run_record.get("derivation") if isinstance(run_record.get("derivation"), dict) else None
            derivation = RunDerivation.model_validate(derivation_data) if derivation_data else None
            project_id = run_record.get("project_id")
            composition_id = run_record.get("composition_version_id")
            if existing is None:
                # Historic v1 files may predate Projects.  Only keep links that
                # can be proven against the current database.
                if project_id is not None:
                    project = connection.execute(
                        "SELECT id FROM projects WHERE id=?", (project_id,)
                    ).fetchone()
                    if project is None:
                        project_id = None
                        composition_id = None
                if composition_id is not None:
                    composition = connection.execute(
                        "SELECT project_id FROM composition_versions WHERE id=?", (composition_id,)
                    ).fetchone()
                    if composition is None or composition["project_id"] != project_id:
                        composition_id = None
                if derivation is not None:
                    parent = connection.execute(
                        "SELECT id FROM runs WHERE id=?", (derivation.parent_run_id,)
                    ).fetchone()
                    if parent is None:
                        derivation = None
                provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
                connection.execute(
                    """INSERT INTO runs(
                        id, project_id, composition_version_id, engine_id, installation_id,
                        task_type, requested_payload_json, runtime_profile_id,
                        requested_compute_json, requested_seed, parent_run_id,
                        parent_artifact_id, derivation_kind, derivation_json, status,
                        submitted_at, started_at, finished_at, history_id, warnings_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        run_id,
                        project_id,
                        composition_id,
                        str(run_record["engine_id"]),
                        str(run_record["installation_id"]),
                        str(run_record["task_type"]),
                        _json_dump(task),
                        str(runtime.get("profile_id") or provenance.get("runtime_profile_id") or "unknown"),
                        _json_dump(runtime),
                        provenance.get("requested_seed", task.get("seed")),
                        derivation.parent_run_id if derivation else None,
                        derivation.parent_artifact_id if derivation else None,
                        derivation.kind if derivation else None,
                        _json_dump(derivation.parameters if derivation else {}),
                        "saving",
                        str(run_record.get("created_at") or record.get("created_at") or _utc_now()),
                        None,
                        None,
                        str(record.get("id")),
                        _json_dump([]),
                    ),
                )
            else:
                connection.execute(
                    "UPDATE runs SET status='saving', history_id=? WHERE id=?",
                    (str(record.get("id")), run_id),
                )

            self._finalize_completed(connection, run_id, record, storage_root=root)
            finished_at = str(record.get("created_at") or _utc_now())
            connection.execute(
                "UPDATE runs SET status='completed', finished_at=? WHERE id=?",
                (finished_at, run_id),
            )
            sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence_number),0)+1 AS seq FROM run_events WHERE run_id=?",
                (run_id,),
            ).fetchone()["seq"]
            connection.execute(
                """INSERT INTO run_events(
                    run_id, sequence_number, status, phase, elapsed_seconds,
                    message, data_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    int(sequence),
                    "completed",
                    "recovered",
                    0.0,
                    "Recovered from committed v1 filesystem history",
                    _json_dump({"source": "history_v1"}),
                    _utc_now(),
                ),
            )
        return True

    def reconcile_interrupted_runs(self) -> int:
        now = _utc_now()
        with self._tx() as connection:
            rows = connection.execute(
                "SELECT id FROM runs WHERE status IN ('queued','loading','generating','decoding','saving')"
            ).fetchall()
            for row in rows:
                run_id = row["id"]
                connection.execute(
                    """UPDATE runs SET
                        status='failed', finished_at=?, error_code='process_restarted',
                        error_message=?, error_details_json=?
                    WHERE id=?""",
                    (
                        now,
                        "The control plane restarted before the run reached a terminal state.",
                        _json_dump({"action": "resubmit"}),
                        run_id,
                    ),
                )
                sequence = connection.execute(
                    "SELECT COALESCE(MAX(sequence_number),0)+1 AS seq FROM run_events WHERE run_id=?",
                    (run_id,),
                ).fetchone()["seq"]
                connection.execute(
                    """INSERT INTO run_events(
                        run_id, sequence_number, status, phase, elapsed_seconds,
                        message, data_json, created_at
                    ) VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        run_id,
                        int(sequence),
                        "failed",
                        "recovered",
                        0.0,
                        "Control plane restarted before completion",
                        _json_dump({"code": "process_restarted"}),
                        now,
                    ),
                )
        return len(rows)


__all__ = [
    "LATEST_SCHEMA_VERSION",
    "MIGRATION_3",
    "MIGRATION_4",
    "MIGRATION_5",
    "MIGRATION_6",
    "RUNTIME_INSTANCE_STATES",
    "RUNTIME_INSTANCE_TERMINAL_STATES",
    "RUNTIME_INSTANCE_ALLOWED_TRANSITIONS",
    "DomainStore",
]
