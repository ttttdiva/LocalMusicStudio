"""Generic engine/run/artifact/provenance contracts.

This module must remain free of Diffusers and engine-specific task fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_duration_seconds: float | None = None
    max_duration_seconds: float | None = None
    preview_duration_seconds: float | None = None


class TaskDefinition(BaseModel):
    """Code-owned description of one task an engine can execute.

    The executable Pydantic model is kept on the registry's task registration
    (rather than serialized into this wire model).  Keeping the public
    definition data-only makes discovery deterministic and safe to persist in
    run snapshots.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    schema_version: int = SCHEMA_VERSION
    task_schema_version: int | None = None
    limits: TaskLimits = Field(default_factory=TaskLimits)

    @model_validator(mode="after")
    def normalize_schema_version(self) -> "TaskDefinition":
        if self.task_schema_version is not None:
            self.schema_version = self.task_schema_version
        else:
            self.task_schema_version = self.schema_version
        return self


class EngineDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    task_type: str | None = None
    task_schema_version: int = SCHEMA_VERSION
    limits: TaskLimits = Field(default_factory=TaskLimits)
    # ``task_type`` is retained as the legacy primary task field.  New
    # engines expose all supported task definitions through ``tasks``.
    tasks: list[TaskDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_primary_task(self) -> "EngineDefinition":
        if not self.tasks:
            if not self.task_type:
                raise ValueError("an engine must declare at least one task")
            self.tasks = [
                TaskDefinition(
                    id=self.task_type,
                    display_name=self.display_name,
                    schema_version=self.task_schema_version,
                    limits=self.limits,
                )
            ]
        elif self.task_type is None:
            self.task_type = self.tasks[0].id
        elif self.task_type not in {task.id for task in self.tasks}:
            raise ValueError("task_type must identify one of the engine tasks")
        task_ids = [task.id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("engine task ids must be unique")
        return self


class EngineComponentDefinition(BaseModel):
    """Code-owned mapping for one engine component installation.

    Multi-component engines (for example ACE-Step's XL checkpoint and
    language-model checkpoint) expose their required component identities in
    discovery.  The mapping is deliberately expressed as an installation
    *id*, never a filesystem path supplied by a caller; the registry resolves
    the id against the durable catalog when a run is submitted.
    """

    model_config = ConfigDict(extra="forbid")

    role: str
    installation_id: str

    @field_validator("role", "installation_id")
    @classmethod
    def validate_component_identifier(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("engine component identifiers must be non-empty strings")
        return value


class ModelIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    pinned_revision: str | None = None
    observed_revision: str | None = None

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("model_id must be a non-empty string")
        return value


class ModelInstallation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    engine_id: str
    source: str
    location: str | None = None
    identity: ModelIdentity = Field(default_factory=lambda: ModelIdentity(model_id=""))
    # Flattened aliases are additive and make catalog CRUD convenient.  The
    # nested identity remains for existing discovery/provenance clients.
    model_id: str | None = None
    pinned_revision: str | None = None
    observed_revision: str | None = None
    enabled: bool = True
    usable: bool = True
    is_default: bool = False
    created_at: str | None = None
    updated_at: str | None = None

    @model_validator(mode="after")
    def normalize_identity(self) -> "ModelInstallation":
        identity = self.identity
        model_id = self.model_id or identity.model_id
        if not model_id or not model_id.strip():
            raise ValueError("model_id must not be empty")
        pinned = self.pinned_revision if self.pinned_revision is not None else identity.pinned_revision
        observed = self.observed_revision if self.observed_revision is not None else identity.observed_revision
        self.model_id = model_id
        self.pinned_revision = pinned
        self.observed_revision = observed
        self.identity = ModelIdentity(
            model_id=model_id,
            pinned_revision=pinned,
            observed_revision=observed,
        )
        return self


class RuntimeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    engine_id: str
    adapter_id: str
    device_family: str
    device: str
    dtype: str
    memory_mode: str
    # W3 process-isolated execution metadata.  The default preserves the
    # existing in-process MiniMax lifecycle; a profile opts into a managed
    # child only by explicitly selecting ``execution_mode=subprocess``.
    execution_mode: str = "in_process"
    runtime_kind: str = "python"
    environment: str | None = None
    python_executable: str | None = None
    resource_class: str = "gpu"
    max_concurrency: int = Field(default=1, ge=1)
    reserved_vram_gb: float | None = Field(default=None, ge=0)
    vram_headroom_gb: float | None = Field(default=None, ge=0)
    exclusive_device: bool = True
    capabilities: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    is_default: bool = False
    created_at: str | None = None
    updated_at: str | None = None

    @field_validator("execution_mode")
    @classmethod
    def validate_execution_mode(cls, value: str) -> str:
        if value not in {"in_process", "subprocess"}:
            raise ValueError("execution_mode must be 'in_process' or 'subprocess'")
        return value

    @field_validator("runtime_kind", "resource_class")
    @classmethod
    def validate_runtime_labels(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("runtime labels must be non-empty strings")
        return value


class RuntimeCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(ge=1)
    streaming: bool
    interruptible: bool
    requires_explicit_load: bool
    device_families: list[str]
    output_media_types: list[str]


class EngineDiscoveryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    definition: EngineDefinition
    installation: ModelInstallation
    runtime_profile: RuntimeProfile
    capabilities: RuntimeCapabilities
    tasks: list[TaskDefinition] = Field(default_factory=list)
    # Code-owned component role -> durable installation id mappings.  This is
    # additive to the legacy single ``installation`` field and is intentionally
    # serializable in discovery so clients can present truthful multi-checkpoint
    # setup state without receiving host paths.
    components: list[EngineComponentDefinition] = Field(default_factory=list)
    installations: list[ModelInstallation] = Field(default_factory=list)
    runtime_profiles: list[RuntimeProfile] = Field(default_factory=list)


class EngineDiscoveryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    # Engine of the legacy MiniMax compatibility facade (/api/generate etc.).
    default_engine_id: str
    engines: list[EngineDiscoveryItem]
    # Engine the Studio preselects for a user without an explicit choice.
    # Additive: older clients keep using ``default_engine_id``.
    studio_default_engine_id: str | None = None


class EngineCapabilitiesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    engine_id: str
    runtime_profile_id: str
    capabilities: RuntimeCapabilities


class RunRuntimeSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str
    requested_memory_mode: str | None = None


class RunDerivation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parent_run_id: str
    parent_artifact_id: str | None = None
    kind: str
    parameters: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# W7 adapter contracts
# ---------------------------------------------------------------------------


def _validate_contract_identifier(value: str, field_name: str = "identifier") -> str:
    """Validate identifiers shared by durable adapter/Lab contracts.

    IDs are deliberately treated as opaque strings by the domain layer.  The
    only assumptions made at this boundary are that they are non-empty and
    reasonably bounded, which prevents accidental path/SQL abuse while
    retaining compatibility with UUIDs and code-owned dotted IDs.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if len(value) > 512:
        raise ValueError(f"{field_name} is too long")
    return value.strip()


class AdapterSelection(BaseModel):
    """Immutable-at-run-submission selection of a model adapter asset.

    ``installation_id``/``asset_id`` are the canonical durable references.
    The ``adapter_*`` spellings are additive aliases used by runtime workers;
    callers may provide either spelling, but the server resolves the selected
    asset and writes a trusted snapshot rather than trusting caller metadata.
    """

    model_config = ConfigDict(extra="forbid")

    installation_id: str | None = None
    asset_id: str | None = None
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_id: str | None = None
    # ACE-Step's PEFT-LoRA integration accepts a finite, positive blend
    # factor no greater than one.  Keep this contract narrow so a malformed
    # or legacy negative/oversized value cannot reach a worker.
    scale: float = Field(default=1.0, gt=0.0, le=1.0)

    @field_validator(
        "installation_id",
        "asset_id",
        "adapter_installation_id",
        "adapter_asset_id",
        "adapter_id",
    )
    @classmethod
    def validate_optional_identifier(cls, value: str | None) -> str | None:
        return None if value is None else _validate_contract_identifier(value)

    @field_validator("scale")
    @classmethod
    def validate_scale(cls, value: float) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("adapter scale must be finite")
        if number <= 0.0 or number > 1.0:
            raise ValueError("adapter scale must be greater than 0 and at most 1")
        return number

    @model_validator(mode="after")
    def normalize_adapter_identifiers(self) -> "AdapterSelection":
        # Keep both naming conventions populated in-memory.  A selection may
        # intentionally be empty to represent "no adapter"; the store rejects
        # an empty selection only when an adapter is explicitly required.
        if self.installation_id is None and self.adapter_installation_id is not None:
            self.installation_id = self.adapter_installation_id
        if self.adapter_installation_id is None and self.installation_id is not None:
            self.adapter_installation_id = self.installation_id
        if self.asset_id is None and self.adapter_asset_id is not None:
            self.asset_id = self.adapter_asset_id
        if self.adapter_asset_id is None and self.asset_id is not None:
            self.adapter_asset_id = self.asset_id
        if self.adapter_id is None:
            self.adapter_id = self.asset_id or self.installation_id
        return self


class RunAdapterBinding(AdapterSelection):
    """Adapter selection persisted on a Run and copied into provenance."""

    model_config = ConfigDict(extra="forbid")

    # Optional trusted snapshot.  Runtime/store code replaces this with the
    # canonical asset row and never treats caller supplied values as identity.
    snapshot: dict[str, Any] | None = None


# Friendly aliases used by API/runtime workers.  Keeping aliases here avoids
# coupling those layers to one historical spelling while preserving one wire
# shape and one validator implementation.
RunAdapterSelection = AdapterSelection
AdapterBinding = RunAdapterBinding


class ModelInstallationAsset(BaseModel):
    """Durable immutable adapter asset attached 1:1 to an installation."""

    model_config = ConfigDict(extra="forbid")

    id: str
    installation_id: str
    asset_id: str | None = None
    adapter_id: str | None = None
    asset_kind: Literal["adapter"] = "adapter"
    format: Literal["peft-lora"] = "peft-lora"
    base_installation_id: str
    # Optional descriptive aliases retained for adapter discovery clients.
    name: str | None = None
    path: str | None = None
    sha256: str | None = None
    base_engine_id: str | None = None
    base_model_id: str | None = None
    base_pinned_revision: str | None = None
    content_sha256: str
    size_bytes: int = Field(ge=0)
    managed_relpath: str | None = None
    source_kind: str = "managed"
    source_locator: str | None = None
    locator: str | None = None
    manifest: dict[str, Any] = Field(default_factory=dict)
    producer: dict[str, Any] = Field(default_factory=dict)
    immutable_identity: dict[str, Any] = Field(default_factory=dict)
    identity: dict[str, Any] = Field(default_factory=dict)
    identity_sha256: str | None = None
    enabled: bool = True
    usable: bool = True
    scale: float | None = None
    min_scale: float | None = None
    max_scale: float | None = None
    fingerprint: str | None = None
    engine_id: str | None = None
    model_id: str | None = None
    pinned_revision: str | None = None
    observed_revision: str | None = None
    license: str | None = None
    origin: dict[str, Any] = Field(default_factory=dict)
    license_provenance: dict[str, Any] = Field(default_factory=dict)
    files: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None

    @field_validator("scale", "min_scale", "max_scale")
    @classmethod
    def validate_scale_fields(cls, value: float | None) -> float | None:
        if value is None:
            return None
        number = float(value)
        if not math.isfinite(number) or number <= 0.0 or number > 1.0:
            raise ValueError("adapter scale values must be finite, greater than 0, and at most 1")
        return number

    @model_validator(mode="after")
    def validate_scale_range(self) -> "ModelInstallationAsset":
        if self.min_scale is not None and self.max_scale is not None and self.min_scale > self.max_scale:
            raise ValueError("adapter scale range is malformed")
        return self

    @field_validator("id", "installation_id", "base_installation_id", "source_kind")
    @classmethod
    def validate_required_identifier(cls, value: str) -> str:
        return _validate_contract_identifier(value)

    @field_validator("asset_id", "adapter_id", "source_locator", "managed_relpath")
    @classmethod
    def validate_optional_string(cls, value: str | None) -> str | None:
        return None if value is None else _validate_contract_identifier(value)

    @field_validator("content_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        value = _validate_contract_identifier(value, "content_sha256").lower()
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("content_sha256 must be a 64-character hexadecimal digest")
        return value

    @model_validator(mode="after")
    def normalize_asset_aliases(self) -> "ModelInstallationAsset":
        if self.sha256 is None:
            self.sha256 = self.content_sha256
        if self.content_sha256 is None and self.sha256 is not None:
            self.content_sha256 = self.sha256
        if self.path is None:
            self.path = self.managed_relpath
        if self.adapter_id is None:
            self.adapter_id = self.asset_id or self.id
        if not self.immutable_identity and self.identity:
            self.immutable_identity = dict(self.identity)
        if not self.identity and self.immutable_identity:
            self.identity = dict(self.immutable_identity)
        return self


AdapterAsset = ModelInstallationAsset
AdapterAssetResponse = ModelInstallationAsset
ModelInstallationAssetResponse = ModelInstallationAsset


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    id: str
    engine_id: str
    installation_id: str
    task_type: str
    task: dict[str, Any]
    runtime: RunRuntimeSelection
    created_at: str
    project_id: str | None = None
    composition_version_id: str | None = None
    derivation: RunDerivation | None = None
    engine_snapshot: dict[str, Any] | None = None
    task_snapshot: dict[str, Any] | None = None
    installation_snapshot: dict[str, Any] | None = None
    runtime_profile_snapshot: dict[str, Any] | None = None
    # Optional immutable component installation snapshots (for engines that
    # require more than one checkpoint, e.g. ACE-Step XL + language model).
    # Keys are code-owned component roles such as ``primary`` and
    # ``language_model``; values are JSON-shaped installation snapshots.
    component_installation_snapshots: dict[str, dict[str, Any]] | None = None
    # Optional model-adapter binding (W7).  These fields are appended to keep
    # the legacy wire schema and positional RunEnvelope construction stable.
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_binding: RunAdapterBinding | None = None
    adapter: RunAdapterBinding | None = None
    adapter_selection: RunAdapterBinding | None = None
    adapter_snapshot: dict[str, Any] | None = None


TaskT = TypeVar("TaskT")


@dataclass(frozen=True, slots=True)
class RunEnvelope(Generic[TaskT]):
    id: str
    engine_id: str
    installation_id: str
    task_type: str
    task: TaskT
    runtime: RunRuntimeSelection
    schema_version: int = SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now_iso)
    project_id: str | None = None
    composition_version_id: str | None = None
    derivation: RunDerivation | None = None
    # Immutable catalog snapshots selected at submission time.  These fields
    # are appended so the legacy positional constructor remains compatible.
    engine_snapshot: dict[str, Any] | None = None
    task_snapshot: dict[str, Any] | None = None
    installation_snapshot: dict[str, Any] | None = None
    runtime_profile_snapshot: dict[str, Any] | None = None
    component_installation_snapshots: dict[str, dict[str, Any]] | None = None
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_binding: RunAdapterBinding | None = None
    adapter: RunAdapterBinding | None = None
    adapter_selection: RunAdapterBinding | None = None
    adapter_snapshot: dict[str, Any] | None = None

    def to_record(self) -> RunRecord:
        task = self.task
        if isinstance(task, BaseModel):
            task_payload = task.model_dump(mode="json")
        elif isinstance(task, dict):
            task_payload = dict(task)
        else:
            raise TypeError("run task must be a Pydantic model or dictionary")
        return RunRecord(
            schema_version=self.schema_version,
            id=self.id,
            engine_id=self.engine_id,
            installation_id=self.installation_id,
            task_type=self.task_type,
            task=task_payload,
            runtime=self.runtime,
            created_at=self.created_at,
            project_id=self.project_id,
            composition_version_id=self.composition_version_id,
            derivation=self.derivation,
            engine_snapshot=self.engine_snapshot,
            task_snapshot=self.task_snapshot,
            installation_snapshot=self.installation_snapshot,
            runtime_profile_snapshot=self.runtime_profile_snapshot,
            component_installation_snapshots=self.component_installation_snapshots,
            adapter_installation_id=self.adapter_installation_id,
            adapter_asset_id=self.adapter_asset_id,
            adapter_binding=self.adapter_binding,
            adapter=self.adapter,
            adapter_selection=self.adapter_selection,
            adapter_snapshot=self.adapter_snapshot,
        )


class RuntimeRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_name: str
    pinned_revision: str | None = None
    observed_revision: str | None = None
    observed_version: str | None = None


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: str
    installation_id: str
    runtime_profile_id: str
    adapter_id: str
    model: ModelIdentity
    runtime: RuntimeRevision
    app_source_revision: str | None = None
    requested_seed: int | None = None
    resolved_seed: int | None = None
    requested_memory_mode: str | None = None
    effective_memory_mode: str | None = None
    device: str | None = None
    dtype: str | None = None
    # Immutable component installation identities observed by the runtime.
    # Values intentionally remain JSON-shaped because components may carry
    # engine-specific metadata in addition to the generic model identity.
    model_components: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Optional model-adapter identity selected for this run.  ``adapter_id``
    # above remains the runtime execution adapter for backwards compatibility.
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_snapshot: dict[str, Any] | None = None


class ArtifactAudioMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_rate: int
    channels: int
    subtype: str
    bit_depth: int
    frames: int
    duration: float

    @field_validator("sample_rate", "channels", "bit_depth", "frames")
    @classmethod
    def validate_positive_audio_integer(cls, value: int) -> int:
        if isinstance(value, bool) or int(value) <= 0:
            raise ValueError("audio metadata integer fields must be positive")
        return int(value)

    @field_validator("duration")
    @classmethod
    def validate_audio_duration(cls, value: float) -> float:
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError("audio duration must be finite and non-negative")
        return float(value)


class ArtifactRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    media_type: str
    path: str
    sha256: str
    size_bytes: int
    audio: ArtifactAudioMetadata | None = None
    take_index: int = Field(default=0, ge=0)
    parent_artifact_id: str | None = None
    lineage: dict[str, Any] = Field(default_factory=dict)


@dataclass(slots=True)
class GeneratedArtifact:
    id: str
    kind: str
    media_type: str
    payload: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    take_index: int = 0
    parent_artifact_id: str | None = None
    lineage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExecutionResult:
    artifacts: tuple[GeneratedArtifact, ...]
    provenance: ProvenanceRecord
    history_fields: dict[str, Any]


@runtime_checkable
class RuntimeExecutionAdapter(Protocol):
    capabilities: RuntimeCapabilities

    def execute_sync(self, run: RunEnvelope[Any]) -> ExecutionResult:
        ...

    def cancel_sync(self, run_id: str) -> bool:
        ...


@runtime_checkable
class ExecutionResultStore(Protocol):
    def save_execution(
        self,
        run: RunEnvelope[Any],
        result: ExecutionResult,
        *,
        history_id: str | None = None,
    ) -> dict[str, Any]:
        ...


__all__ = [
    "SCHEMA_VERSION",
    "TaskLimits",
    "TaskDefinition",
    "EngineDefinition",
    "EngineComponentDefinition",
    "ModelIdentity",
    "ModelInstallation",
    "RuntimeProfile",
    "RuntimeCapabilities",
    "EngineDiscoveryItem",
    "EngineDiscoveryResponse",
    "EngineCapabilitiesResponse",
    "RunRuntimeSelection",
    "RunDerivation",
    "AdapterSelection",
    "RunAdapterSelection",
    "RunAdapterBinding",
    "AdapterBinding",
    "ModelInstallationAsset",
    "AdapterAsset",
    "AdapterAssetResponse",
    "ModelInstallationAssetResponse",
    "RunRecord",
    "RunEnvelope",
    "RuntimeRevision",
    "ProvenanceRecord",
    "ArtifactAudioMetadata",
    "ArtifactRecord",
    "GeneratedArtifact",
    "ExecutionResult",
    "RuntimeExecutionAdapter",
    "ExecutionResultStore",
]
