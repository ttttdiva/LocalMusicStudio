"""Pydantic models for the durable music-domain API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .engine_contracts import (
    AdapterAsset,
    AdapterSelection,
    ModelIdentity,
    ModelInstallationAsset,
    RunAdapterBinding,
    RunDerivation,
    RunRuntimeSelection,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


_LAB_KINDS = {"engine", "seed", "runtime_profile", "adapter"}
_LAB_NOTE_MAX = 4000


def _required_id(value: Any, field_name: str = "id") -> Any:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if len(value.strip()) > 512:
        raise ValueError(f"{field_name} is too long")
    return value.strip()


def _optional_id(value: Any, field_name: str = "id") -> Any:
    return None if value is None else _required_id(value, field_name)


def _bounded_note(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("note must be a string or null")
    if len(value) > _LAB_NOTE_MAX:
        raise ValueError(f"note must be at most {_LAB_NOTE_MAX} characters")
    return value


class ProjectCreate(StrictModel):
    name: str
    description: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, value: Any) -> Any:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        return value


class ProjectUpdate(StrictModel):
    name: str | None = None
    description: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, value: Any) -> Any:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        return value


class ProjectResponse(StrictModel):
    id: str
    name: str
    description: str | None = None
    created_at: str
    updated_at: str


class CompositionCreate(StrictModel):
    caption: str
    lyrics: str
    references: list[dict[str, Any]] = Field(default_factory=list)
    creative_snapshot: dict[str, Any] = Field(default_factory=dict)


class CompositionResponse(StrictModel):
    id: str
    project_id: str
    version_number: int
    caption: str
    lyrics: str
    caption_sha256: str
    lyrics_sha256: str
    references: list[dict[str, Any]]
    creative_snapshot: dict[str, Any]
    created_at: str


class RunSubmitRequest(StrictModel):
    project_id: str | None = None
    composition_version_id: str | None = None
    engine_id: str
    installation_id: str | None = None
    task_type: str | None = None
    # ``task_id`` and ``runtime_profile_id`` are additive aliases used by the
    # catalog-aware API. Legacy clients continue to send task_type/runtime.
    task_id: str | None = None
    runtime_profile_id: str | None = None
    task: dict[str, Any]
    runtime: RunRuntimeSelection | None = None
    derivation: RunDerivation | None = None
    adapter: AdapterSelectionRequest | None = None
    adapter_selection: AdapterSelectionRequest | None = None
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_scale: float | None = Field(default=None, gt=0.0, le=1.0)

    @field_validator(
        "task_type",
        "task_id",
        "installation_id",
        "runtime_profile_id",
        "adapter_installation_id",
        "adapter_asset_id",
    )
    @classmethod
    def validate_identifier(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("identifier must be a non-empty string")
        return value

    @model_validator(mode="after")
    def normalize_task_and_profile_aliases(self) -> "RunSubmitRequest":
        if self.task_type and self.task_id and self.task_type != self.task_id:
            raise ValueError("task_type and task_id must match when both are supplied")
        if self.runtime_profile_id and self.runtime and self.runtime.profile_id != self.runtime_profile_id:
            raise ValueError("runtime_profile_id and runtime.profile_id must match")
        if self.adapter and self.adapter_selection:
            if self.adapter.model_dump(mode="json") != self.adapter_selection.model_dump(mode="json"):
                raise ValueError("adapter and adapter_selection must match when both are supplied")
        if self.adapter is None:
            self.adapter = self.adapter_selection
        if self.adapter_selection is None:
            self.adapter_selection = self.adapter
        if self.adapter_installation_id or self.adapter_asset_id:
            if self.adapter and self.adapter.installation_id and self.adapter.installation_id != self.adapter_installation_id:
                raise ValueError("adapter_installation_id and adapter.installation_id must match")
            if self.adapter is None:
                self.adapter = AdapterSelectionRequest(
                    installation_id=self.adapter_installation_id,
                    asset_id=self.adapter_asset_id,
                )
        if self.adapter_asset_id:
            if self.adapter and self.adapter.asset_id and self.adapter.asset_id != self.adapter_asset_id:
                raise ValueError("adapter_asset_id and adapter.asset_id must match")
        if self.adapter_scale is not None:
            if self.adapter is not None and abs(float(self.adapter.scale) - float(self.adapter_scale)) > 1e-9:
                raise ValueError("adapter_scale and adapter.scale must match")
            if self.adapter is None:
                self.adapter = AdapterSelectionRequest(
                    installation_id=self.adapter_installation_id,
                    asset_id=self.adapter_asset_id,
                    scale=self.adapter_scale,
                )
        if self.adapter_selection is None:
            self.adapter_selection = self.adapter
        return self


class RunResponse(StrictModel):
    schema_version: int = 1
    id: str
    project_id: str | None = None
    composition_version_id: str | None = None
    engine_id: str
    installation_id: str
    task_type: str
    requested_payload: dict[str, Any]
    effective_payload: dict[str, Any] | None = None
    runtime_profile_id: str
    requested_compute: dict[str, Any]
    effective_compute: dict[str, Any] | None = None
    requested_seed: int | None = None
    resolved_seed: int | None = None
    derivation: dict[str, Any] | None = None
    status: str
    timing: dict[str, str | None]
    history_id: str | None = None
    error: dict[str, Any] | None = None
    warnings: list[Any] = Field(default_factory=list)
    provenance: dict[str, Any] | None = None
    catalog_snapshot: dict[str, Any] | None = None
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_scale: float | None = None
    adapter: dict[str, Any] | None = None
    adapter_binding: dict[str, Any] | None = None
    adapter_selection: dict[str, Any] | None = None
    adapter_snapshot: dict[str, Any] | None = None


class RunEventResponse(StrictModel):
    id: int
    run_id: str
    sequence_number: int
    status: str
    phase: str
    elapsed_seconds: float
    message: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ArtifactResponse(StrictModel):
    id: str
    run_id: str
    take_id: str
    key: str
    kind: str
    media_type: str
    sha256: str
    size_bytes: int
    audio: dict[str, Any] | None = None
    parent_artifact_id: str | None = None
    lineage: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class TakeResponse(StrictModel):
    id: str
    run_id: str
    ordinal: int
    label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactResponse] = Field(default_factory=list)
    created_at: str


class SelectionCreate(StrictModel):
    take_id: str
    artifact_id: str | None = None
    note: str | None = None


class SelectionResponse(StrictModel):
    id: int
    run_id: str
    take_id: str
    artifact_id: str | None = None
    note: str | None = None
    created_at: str


class LineageResponse(StrictModel):
    run_id: str
    parent_run_id: str | None = None
    parent_artifact_id: str | None = None
    derivation_kind: str | None = None
    derivation: dict[str, Any] = Field(default_factory=dict)
    child_run_ids: list[str] = Field(default_factory=list)


class ModelInstallationCreate(StrictModel):
    id: str
    engine_id: str | None = None
    model_id: str | None = None
    identity: ModelIdentity | None = None
    source: str
    location: str | None = None
    pinned_revision: str | None = None
    enabled: bool = True
    usable: bool = True
    is_default: bool = False

    @field_validator("id", "engine_id", "model_id", "source")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("value must be a non-empty string")
        return value

    @model_validator(mode="after")
    def require_model_identity(self) -> "ModelInstallationCreate":
        if not self.model_id and self.identity is None:
            raise ValueError("model_id or identity is required")
        if self.model_id is None and self.identity is not None:
            self.model_id = self.identity.model_id
        return self


class ModelInstallationUpdate(StrictModel):
    model_id: str | None = None
    source: str | None = None
    location: str | None = None
    pinned_revision: str | None = None
    enabled: bool | None = None
    usable: bool | None = None
    is_default: bool | None = None

    @field_validator("model_id", "source")
    @classmethod
    def validate_optional_non_empty(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("value must be a non-empty string")
        return value


class RuntimeProfileCreate(StrictModel):
    id: str
    engine_id: str | None = None
    adapter_id: str
    device_family: str
    device: str
    dtype: str
    memory_mode: str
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

    @field_validator("id", "engine_id", "adapter_id", "device_family", "device", "dtype", "memory_mode")
    @classmethod
    def validate_profile_strings(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("value must be a non-empty string")
        return value

    @field_validator("execution_mode")
    @classmethod
    def validate_execution_mode(cls, value: str) -> str:
        if value not in {"in_process", "subprocess"}:
            raise ValueError("execution_mode must be 'in_process' or 'subprocess'")
        return value


class RuntimeProfileUpdate(StrictModel):
    adapter_id: str | None = None
    device_family: str | None = None
    device: str | None = None
    dtype: str | None = None
    memory_mode: str | None = None
    execution_mode: str | None = None
    runtime_kind: str | None = None
    environment: str | None = None
    python_executable: str | None = None
    resource_class: str | None = None
    max_concurrency: int | None = Field(default=None, ge=1)
    reserved_vram_gb: float | None = Field(default=None, ge=0)
    vram_headroom_gb: float | None = Field(default=None, ge=0)
    exclusive_device: bool | None = None
    capabilities: dict[str, Any] | None = None
    enabled: bool | None = None
    is_default: bool | None = None

    @field_validator("adapter_id", "device_family", "device", "dtype", "memory_mode")
    @classmethod
    def validate_optional_profile_strings(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("value must be a non-empty string")
        return value

    @field_validator("execution_mode")
    @classmethod
    def validate_optional_execution_mode(cls, value: str | None) -> str | None:
        if value is not None and value not in {"in_process", "subprocess"}:
            raise ValueError("execution_mode must be 'in_process' or 'subprocess'")
        return value


# ---------------------------------------------------------------------------
# W7 adapter and Lab contracts
# ---------------------------------------------------------------------------


class AdapterSelectionRequest(StrictModel):
    """Request payload for selecting an immutable PEFT-LoRA asset."""

    installation_id: str | None = None
    asset_id: str | None = None
    adapter_installation_id: str | None = None
    adapter_asset_id: str | None = None
    adapter_id: str | None = None
    scale: float = Field(default=1.0, gt=0.0, le=1.0)

    @field_validator(
        "installation_id",
        "asset_id",
        "adapter_installation_id",
        "adapter_asset_id",
        "adapter_id",
    )
    @classmethod
    def validate_selection_ids(cls, value: str | None) -> str | None:
        return _optional_id(value)

    @field_validator("scale")
    @classmethod
    def validate_selection_scale(cls, value: float) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("adapter scale must be finite")
        if number <= 0.0 or number > 1.0:
            raise ValueError("adapter scale must be greater than 0 and at most 1")
        return number

    @model_validator(mode="after")
    def normalize_selection_aliases(self) -> "AdapterSelectionRequest":
        if self.installation_id is None:
            self.installation_id = self.adapter_installation_id
        if self.adapter_installation_id is None:
            self.adapter_installation_id = self.installation_id
        if self.asset_id is None:
            self.asset_id = self.adapter_asset_id
        if self.adapter_asset_id is None:
            self.adapter_asset_id = self.asset_id
        if self.adapter_id is None:
            self.adapter_id = self.asset_id or self.installation_id
        return self


AdapterSelection = AdapterSelectionRequest
RunAdapterSelectionRequest = AdapterSelectionRequest


class ModelInstallationAssetCreate(StrictModel):
    id: str | None = None
    asset_id: str | None = None
    adapter_id: str | None = None
    installation_id: str
    asset_kind: Literal["adapter"] = "adapter"
    format: Literal["peft-lora"] = "peft-lora"
    base_installation_id: str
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
    enabled: bool = True
    usable: bool = True
    scale: float | None = None
    min_scale: float | None = None
    max_scale: float | None = None
    fingerprint: str | None = None
    updated_at: str | None = None
    license: str | None = None
    origin: dict[str, Any] = Field(default_factory=dict)
    license_provenance: dict[str, Any] = Field(default_factory=dict)

    @field_validator("scale", "min_scale", "max_scale")
    @classmethod
    def validate_asset_scale_fields(cls, value: float | None) -> float | None:
        if value is None:
            return None
        number = float(value)
        if not math.isfinite(number) or number <= 0.0 or number > 1.0:
            raise ValueError("adapter scale values must be finite, greater than 0, and at most 1")
        return number

    @model_validator(mode="after")
    def validate_asset_scale_range(self) -> "ModelInstallationAssetCreate":
        if self.min_scale is not None and self.max_scale is not None and self.min_scale > self.max_scale:
            raise ValueError("adapter scale range is malformed")
        return self

    @field_validator(
        "id",
        "asset_id",
        "adapter_id",
        "installation_id",
        "base_installation_id",
        "source_kind",
        "source_locator",
        "managed_relpath",
    )
    @classmethod
    def validate_asset_ids(cls, value: str | None) -> str | None:
        return _optional_id(value)

    @field_validator("content_sha256")
    @classmethod
    def validate_asset_digest(cls, value: str) -> str:
        value = _required_id(value, "content_sha256").lower()
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("content_sha256 must be a 64-character hexadecimal digest")
        return value

    @model_validator(mode="after")
    def normalize_asset_id(self) -> "ModelInstallationAssetCreate":
        if self.id is None:
            self.id = self.asset_id or self.adapter_id
        if self.asset_id is None:
            self.asset_id = self.id or self.adapter_id
        return self


class ModelInstallationAssetResponse(ModelInstallationAsset, StrictModel):
    """Wire response for a durable immutable adapter asset."""

    pass


AdapterAssetCreate = ModelInstallationAssetCreate
AdapterAssetResponse = ModelInstallationAssetResponse


class LabCandidate(StrictModel):
    """Candidate reference used when creating a Lab comparison.

    The candidate's run/take/artifact metadata is resolved from SQLite by the
    store.  Any caller-provided snapshot or digest is intentionally excluded
    from this model; server-side code computes those values canonically.
    """

    id: str | None = None
    candidate_id: str | None = None
    kind: Literal["engine", "seed", "runtime_profile", "adapter"] = "engine"
    run_id: str | None = None
    take_id: str | None = None
    artifact_id: str | None = None
    label: str | None = None

    @field_validator("id", "candidate_id", "run_id", "take_id", "artifact_id")
    @classmethod
    def validate_candidate_ids(cls, value: str | None) -> str | None:
        return _optional_id(value)

    @field_validator("label")
    @classmethod
    def validate_candidate_label(cls, value: str | None) -> str | None:
        if value is not None and len(value) > 512:
            raise ValueError("label is too long")
        return value

    @model_validator(mode="after")
    def normalize_candidate_id(self) -> "LabCandidate":
        if self.id is None:
            self.id = self.candidate_id
        if self.candidate_id is None:
            self.candidate_id = self.id
        return self


LabCandidateRequest = LabCandidate


class LabComparisonCreateRequest(StrictModel):
    project_id: str | None = None
    composition_version_id: str | None = None
    id: str | None = None
    name: str | None = None
    title: str | None = None
    kind: Literal["engine", "seed", "runtime_profile", "adapter"] = "engine"
    comparison_family: str | None = None
    candidates: list[LabCandidate] = Field(min_length=2, max_length=8)
    basis: dict[str, Any] = Field(default_factory=dict)

    @field_validator("project_id", "composition_version_id", "id")
    @classmethod
    def validate_comparison_ids(cls, value: str | None) -> str | None:
        return _optional_id(value)

    @field_validator("name", "title")
    @classmethod
    def validate_comparison_text(cls, value: str | None) -> str | None:
        if value is not None:
            if not value.strip():
                raise ValueError("name/title must not be blank")
            if len(value) > 512:
                raise ValueError("name/title is too long")
        return value

    @model_validator(mode="after")
    def validate_candidates(self) -> "LabComparisonCreateRequest":
        ids = [item.id or item.candidate_id for item in self.candidates]
        if any(item is not None for item in ids) and len([item for item in ids if item is not None]) != len(set(item for item in ids if item is not None)):
            raise ValueError("candidate ids must be unique")
        return self


LabComparisonRequest = LabComparisonCreateRequest


class LabComparisonItemResponse(StrictModel):
    id: str
    comparison_id: str
    ordinal: int = Field(ge=0)
    kind: Literal["engine", "seed", "runtime_profile", "adapter"]
    candidate_id: str | None = None
    run_id: str | None = None
    take_id: str | None = None
    artifact_id: str | None = None
    snapshot: dict[str, Any] = Field(default_factory=dict)
    snapshot_sha256: str
    basis: dict[str, Any] = Field(default_factory=dict)
    basis_sha256: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    timing: dict[str, Any] = Field(default_factory=dict)
    rtf: float | None = None
    gpu_metrics: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    created_at: str


class LabComparisonResponse(StrictModel):
    id: str
    project_id: str | None = None
    composition_version_id: str | None = None
    name: str | None = None
    title: str | None = None
    kind: Literal["engine", "seed", "runtime_profile", "adapter"]
    comparison_family: str = "engine"
    basis: dict[str, Any] = Field(default_factory=dict)
    basis_sha256: str
    snapshot: dict[str, Any] = Field(default_factory=dict)
    snapshot_sha256: str | None = None
    items: list[LabComparisonItemResponse] = Field(default_factory=list)
    decision: dict[str, Any] | None = None
    adoptions: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    updated_at: str


class LabReviewRequest(StrictModel):
    item_id: str
    rating: int | None = Field(default=None, ge=1, le=5)
    note: str | None = None
    favorite: bool | None = None

    @field_validator("item_id")
    @classmethod
    def validate_review_item_id(cls, value: str) -> str:
        return _required_id(value, "item_id")

    @field_validator("note")
    @classmethod
    def validate_review_note(cls, value: str | None) -> str | None:
        return _bounded_note(value)


class LabReviewResponse(StrictModel):
    id: int
    comparison_id: str
    item_id: str
    rating: int | None = Field(default=None, ge=1, le=5)
    note: str | None = None
    favorite: bool | None = None
    created_at: str


class LabDecisionRequest(StrictModel):
    comparison_id: str | None = None
    item_id: str | None = None
    winner_item_id: str | None = None
    decision: str = "keep"
    note: str | None = None

    @field_validator("comparison_id", "item_id", "winner_item_id")
    @classmethod
    def validate_decision_ids(cls, value: str | None) -> str | None:
        return _optional_id(value)

    @field_validator("decision")
    @classmethod
    def validate_decision(cls, value: str) -> str:
        return _required_id(value, "decision")

    @field_validator("note")
    @classmethod
    def validate_decision_note(cls, value: str | None) -> str | None:
        return _bounded_note(value)

    @model_validator(mode="after")
    def normalize_winner(self) -> "LabDecisionRequest":
        if self.winner_item_id is None:
            self.winner_item_id = self.item_id
        if self.item_id is None:
            self.item_id = self.winner_item_id
        return self


class LabDecisionResponse(StrictModel):
    id: int
    comparison_id: str
    decision: str
    item_id: str | None = None
    winner_item_id: str | None = None
    note: str | None = None
    created_at: str


class LabAdoptionRequest(StrictModel):
    item_id: str
    adopted: bool = True
    note: str | None = None

    @field_validator("item_id")
    @classmethod
    def validate_adoption_item_id(cls, value: str) -> str:
        return _required_id(value, "item_id")

    @field_validator("note")
    @classmethod
    def validate_adoption_note(cls, value: str | None) -> str | None:
        return _bounded_note(value)


class LabAdoptionResponse(StrictModel):
    id: int
    comparison_id: str
    item_id: str
    adopted: bool
    note: str | None = None
    created_at: str


# ``RunSubmitRequest`` is declared alongside the legacy request models so its
# positional/wire shape remains stable, while the W7 adapter model is defined
# below it.  Resolve that forward reference once all declarations are loaded.
RunSubmitRequest.model_rebuild()


__all__ = [
    "ProjectCreate",
    "ProjectUpdate",
    "ProjectResponse",
    "CompositionCreate",
    "CompositionResponse",
    "RunSubmitRequest",
    "RunResponse",
    "RunEventResponse",
    "ArtifactResponse",
    "TakeResponse",
    "SelectionCreate",
    "SelectionResponse",
    "LineageResponse",
    "ModelInstallationCreate",
    "ModelInstallationUpdate",
    "RuntimeProfileCreate",
    "RuntimeProfileUpdate",
    "AdapterSelectionRequest",
    "AdapterSelection",
    "RunAdapterSelectionRequest",
    "ModelInstallationAssetCreate",
    "ModelInstallationAssetResponse",
    "AdapterAssetCreate",
    "AdapterAssetResponse",
    "LabCandidate",
    "LabCandidateRequest",
    "LabComparisonCreateRequest",
    "LabComparisonRequest",
    "LabComparisonItemResponse",
    "LabComparisonResponse",
    "LabReviewRequest",
    "LabReviewResponse",
    "LabDecisionRequest",
    "LabDecisionResponse",
    "LabAdoptionRequest",
    "LabAdoptionResponse",
]
