"""Durable Model Lab API and application service.

The Model Lab is deliberately a thin control-plane layer.  It never accepts a
filesystem path (or caller supplied metadata) and it does not inspect model
files itself.  Candidate records are re-hydrated from :class:`DomainStore`
before a comparison is written; persistence, immutable snapshots and adoption
projection are delegated to the store when those methods are available.

The contracts worker owns the durable models/store methods.  This module keeps
small compatibility adapters so an older store (or an embedded test store)
can still expose the API while the shared contracts are rolled out.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from fastapi import APIRouter, Body, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain_models import (
    LabAdoptionRequest as SharedLabAdoptionRequest,
    LabCandidate as SharedLabCandidate,
    LabComparisonCreateRequest as SharedLabComparisonCreateRequest,
    LabDecisionRequest as SharedLabDecisionRequest,
    LabReviewRequest as SharedLabReviewRequest,
)
from .domain_store import TERMINAL_STATUSES
from .errors import (
    ArtifactNotFoundError,
    BackendError,
    CatalogConflictError,
    ComparisonNotControlledError,
    InvalidRequestError,
    RunNotFoundError,
)


LAB_KINDS = ("engine", "seed", "runtime_profile", "adapter")
LabKind = Literal["engine", "seed", "runtime_profile", "adapter"]
_NOTE_MAX_BYTES = 4000
_UNSAFE_KEYS = {
    "caller_metadata",
    "source_path",
    "filesystem_path",
    "storage_path",
    "relative_path",
    "absolute_path",
    "path",
    "metadata",
    "snapshot",
    "metrics",
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LabComparisonCreate(_StrictModel):
    """Create payload.

    ``candidate_ids`` is canonical.  ``ids`` and ``item_ids`` are accepted as
    wire aliases because early clients used those names; all are normalized to
    the same server-derived candidate lookup.  No candidate object, path or
    metadata may be supplied by a caller.
    """

    candidate_ids: list[str] | None = Field(default=None, min_length=2, max_length=8)
    ids: list[str] | None = Field(default=None, min_length=2, max_length=8)
    item_ids: list[str] | None = Field(default=None, min_length=2, max_length=8)
    candidates: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=8)
    project_id: str | None = None
    composition_version_id: str | None = None
    name: str | None = None
    title: str | None = None
    dimension: LabKind | None = None
    kind: LabKind = "engine"
    comparison_family: str | None = None
    basis: str | dict[str, Any] = "composition"

    @field_validator("candidate_ids", "ids", "item_ids")
    @classmethod
    def validate_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        result: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("candidate ids must be non-empty strings")
            result.append(item.strip())
        return result

    @field_validator("basis")
    @classmethod
    def validate_basis(cls, value: str | dict[str, Any]) -> str | dict[str, Any]:
        if isinstance(value, str):
            if not value.strip() or len(value.encode("utf-8")) > 256:
                raise ValueError("basis must be a bounded non-empty string")
            return value.strip()
        _reject_unsafe_keys(value)
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("basis must be JSON serializable") from exc
        return value

    @model_validator(mode="after")
    def normalize_payload(self) -> "LabComparisonCreate":
        values = [
            value
            for value in (self.candidate_ids, self.ids, self.item_ids, self.candidates)
            if value is not None
        ]
        if len(values) != 1:
            raise ValueError("exactly one candidate id/list is required")
        if self.dimension is not None:
            if self.kind != "engine" and self.kind != self.dimension:
                raise ValueError("kind and dimension must match")
            self.kind = self.dimension
        return self


class LabReviewPatch(_StrictModel):
    rating: int | None = Field(default=None, ge=1, le=5)
    note: str | None = None
    favorite: bool | None = None

    @field_validator("note")
    @classmethod
    def validate_note(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("note must be a string or null")
        try:
            size = len(value.encode("utf-8"))
        except UnicodeError as exc:
            raise ValueError("note must be valid UTF-8") from exc
        if size > _NOTE_MAX_BYTES:
            raise ValueError("note is too long")
        return value

    @model_validator(mode="after")
    def require_change(self) -> "LabReviewPatch":
        if not self.model_fields_set:
            raise ValueError("at least one review field is required")
        return self


class LabWinnerRequest(_StrictModel):
    item_id: str | None = None
    candidate_id: str | None = None
    winner_id: str | None = None

    @field_validator("item_id", "candidate_id", "winner_id")
    @classmethod
    def validate_winner_id(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("winner id must be a non-empty string")
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def one_id(self) -> "LabWinnerRequest":
        supplied = [value for value in (self.item_id, self.candidate_id, self.winner_id) if value]
        if len(supplied) != 1:
            raise ValueError("exactly one winner id is required")
        return self

    @property
    def resolved_id(self) -> str:
        return self.item_id or self.candidate_id or self.winner_id or ""


class LabAdoptionRequest(_StrictModel):
    """Optional explicit winner assertion for an adoption operation."""

    item_id: str | None = None
    candidate_id: str | None = None
    winner_id: str | None = None

    @field_validator("item_id", "candidate_id", "winner_id")
    @classmethod
    def validate_adoption_id(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("winner id must be a non-empty string")
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def at_most_one(self) -> "LabAdoptionRequest":
        values = [value for value in (self.item_id, self.candidate_id, self.winner_id) if value]
        if len(values) > 1:
            raise ValueError("only one winner id may be supplied")
        return self

    @property
    def resolved_id(self) -> str | None:
        return self.item_id or self.candidate_id or self.winner_id


class ModelInstallationImportRequest(_StrictModel):
    """Wire payload passed through to the model-import service.

    The importer, not this route, owns path validation and filesystem access.
    ``location``/``path`` are intentionally not interpreted here.
    """

    installation_id: str | None = None
    id: str | None = None
    engine_id: str | None = None
    model_id: str | None = None
    source: str | None = None
    location: str | None = None
    source_path: str | None = None
    pinned_revision: str | None = None
    expected_sha256: str | None = None
    expected_manifest_sha256: str | None = None
    base_installation_id: str | None = None
    label: str | None = None
    origin: dict[str, Any] | str | None = None
    origin_status: str | None = None
    origin_locator: str | None = None
    license: dict[str, Any] | str | None = None
    license_status: str | None = None
    license_spdx_id: str | None = None
    license_name: str | None = None
    license_url: str | None = None
    asset_id: str | None = None
    path: str | None = None

    @field_validator(
        "installation_id",
        "id",
        "engine_id",
        "model_id",
        "source",
        "location",
        "source_path",
        "pinned_revision",
        "expected_sha256",
        "expected_manifest_sha256",
        "base_installation_id",
        "label",
        "origin_status",
        "origin_locator",
        "license_status",
        "license_spdx_id",
        "license_name",
        "license_url",
        "asset_id",
        "path",
    )
    @classmethod
    def validate_import_strings(cls, value: str | None) -> str | None:
        if value is not None and not isinstance(value, str):
            raise ValueError("import fields must be strings")
        return value

    @field_validator("origin", "license")
    @classmethod
    def validate_import_provenance(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, (str, Mapping)):
            raise ValueError("origin/license metadata must be an object or string")
        return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reject_unsafe_keys(value: Any) -> None:
    """Reject caller-controlled path/metadata objects recursively."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _UNSAFE_KEYS or str(key).lower().endswith("_path"):
                raise ValueError(f"{key} is not accepted")
            _reject_unsafe_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_unsafe_keys(item)


def _as_dict(value: Any) -> Any:
    """Convert shared pydantic/dataclass rows to JSON-compatible mappings."""

    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()
    if isinstance(value, Mapping):
        return {str(key): _as_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_dict(item) for item in value]
    if isinstance(value, Path):
        # Paths are never returned as caller metadata.  This branch is only for
        # defensive conversion of an unexpected shared model.
        return str(value)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _numeric(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _unwrap_items(value: Any) -> list[Any]:
    value = _as_dict(value)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Mapping):
        for key in ("items", "candidates", "comparisons", "events", "results"):
            nested = value.get(key)
            if isinstance(nested, (list, tuple)):
                return list(nested)
        return [value]
    return []


def _find_method(store: Any, names: Sequence[str]) -> Any | None:
    for name in names:
        fn = getattr(store, name, None)
        if callable(fn):
            return fn
    return None


def _invoke(fn: Any, *, positional: tuple[Any, ...] = (), values: Mapping[str, Any] | None = None) -> Any:
    """Invoke a store/importer method while adapting shared-contract aliases."""

    values = dict(values or {})
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*positional)
    params = signature.parameters
    accepts_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    kwargs = values if accepts_var_kw else {key: value for key, value in values.items() if key in params}
    # Do not pass a named value twice when the caller supplied the same
    # argument positionally (e.g. ``get_lab_comparison(comparison_id)``).
    positional_names = [
        name
        for name, parameter in params.items()
        if parameter.kind
        in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    ]
    for name in positional_names[: len(positional)]:
        kwargs.pop(name, None)
    # A method with a named first argument is most reliably called by keyword;
    # positional IDs remain available for legacy methods with ``*args``.
    try:
        if kwargs or not positional:
            return fn(*positional, **kwargs)
        return fn(*positional)
    except TypeError as exc:
        # A handful of early prototypes used ``ids`` rather than
        # ``candidate_ids``. Retry only for argument-shape errors; internal
        # TypeErrors are surfaced unchanged.
        text = str(exc).lower()
        if not any(token in text for token in ("unexpected keyword", "required positional", "missing ")):
            raise
        if positional:
            return fn(*positional)
        return fn(**kwargs)


class ModelLabService:
    """Service facade over the durable DomainStore Model Lab methods."""

    def __init__(self, store: Any, *, importer: Any | None = None) -> None:
        self.store = store
        self.importer = importer
        # Compatibility fallback for stores predating W7.  Production stores
        # persist through the methods below; this cache is process-local only.
        self._comparisons: dict[str, dict[str, Any]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}

    # --------------------------- candidate derivation -------------------
    def list_candidates(self, filters: Mapping[str, Any]) -> list[dict[str, Any]]:
        fn = _find_method(
            self.store,
            (
                "list_lab_candidates",
                "list_model_lab_candidates",
                "get_lab_candidates",
            ),
        )
        if fn is not None:
            values = dict(filters)
            values["filters"] = dict(filters)
            rows: list[dict[str, Any]] = []
            for item in _unwrap_items(_invoke(fn, values=values)):
                candidate = self._candidate_payload(_as_dict(item))
                # Candidate listing is intentionally restricted to durable,
                # completed audio artifacts. The store's low-level helper may
                # include a run with no finalized take while it is still
                # useful for recovery; that row is not a Lab candidate.
                artifact = candidate.get("artifact")
                if str(candidate.get("status")) != "completed":
                    continue
                if not isinstance(artifact, Mapping):
                    continue
                if not str(artifact.get("media_type") or "").startswith("audio/"):
                    continue
                if not isinstance(artifact.get("audio"), Mapping):
                    continue
                rows.append(candidate)
                if len(rows) >= int(filters.get("limit") or 100):
                    break
            return rows

        return self._derive_candidates(filters)

    def _derive_candidates(self, filters: Mapping[str, Any]) -> list[dict[str, Any]]:
        project_id = filters.get("project_id")
        composition_id = filters.get("composition_version_id") or filters.get("composition_id")
        engine_id = filters.get("engine_id")
        runtime_profile_id = filters.get("runtime_profile_id")
        adapter_installation_id = filters.get("adapter_installation_id")
        limit = int(filters.get("limit") or 100)
        list_runs = getattr(self.store, "list_runs", None)
        if not callable(list_runs):
            return []
        values = {"limit": max(1, min(limit * 8, 1000)), "project_id": project_id, "engine_id": engine_id}
        runs = _unwrap_items(_invoke(list_runs, values=values))
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_run in runs:
            run = _as_dict(raw_run)
            if not isinstance(run, Mapping):
                continue
            if str(run.get("status")) != "completed":
                continue
            if project_id is not None and run.get("project_id") != project_id:
                continue
            if composition_id is not None and run.get("composition_version_id") != composition_id:
                continue
            if engine_id is not None and run.get("engine_id") != engine_id:
                continue
            if str(filters.get("kind") or "") == "adapter" and run.get("engine_id") != "ace-step-1.5":
                continue
            if runtime_profile_id is not None and run.get("runtime_profile_id") != runtime_profile_id:
                continue
            if adapter_installation_id is not None and run.get("adapter_installation_id") != adapter_installation_id:
                continue
            run_id = run.get("id")
            if not isinstance(run_id, str):
                continue
            list_takes = getattr(self.store, "list_takes", None)
            takes = _unwrap_items(_invoke(list_takes, positional=(run_id,))) if callable(list_takes) else []
            for raw_take in takes:
                take = _as_dict(raw_take)
                if not isinstance(take, Mapping):
                    continue
                artifacts = take.get("artifacts")
                if not isinstance(artifacts, list):
                    continue
                for raw_artifact in artifacts:
                    artifact = _as_dict(raw_artifact)
                    if not isinstance(artifact, Mapping):
                        continue
                    candidate = self._make_candidate(run, take, artifact, kind=str(filters.get("kind") or "engine"))
                    candidate_id = candidate.get("id")
                    if not isinstance(candidate_id, str) or candidate_id in seen:
                        continue
                    seen.add(candidate_id)
                    result.append(candidate)
                    if len(result) >= limit:
                        return result
        return result

    def _make_candidate(
        self,
        run: Mapping[str, Any],
        take: Mapping[str, Any],
        artifact: Mapping[str, Any],
        *,
        kind: str = "engine",
    ) -> dict[str, Any]:
        candidate = {
            "id": artifact.get("id") or artifact.get("artifact_id"),
            "candidate_id": artifact.get("id") or artifact.get("artifact_id"),
            "artifact_id": artifact.get("id") or artifact.get("artifact_id"),
            "kind": kind if kind in LAB_KINDS else "engine",
            "take_id": artifact.get("take_id") or take.get("id"),
            "run_id": artifact.get("run_id") or run.get("id"),
            "project_id": run.get("project_id"),
            "composition_id": run.get("composition_version_id"),
            "composition_version_id": run.get("composition_version_id"),
            "engine_id": run.get("engine_id"),
            "runtime_profile_id": run.get("runtime_profile_id"),
            "adapter_id": self._adapter_id(run),
            "adapter_installation_id": run.get("adapter_installation_id"),
            "adapter_asset_id": run.get("adapter_asset_id"),
            "adapter_scale": run.get("adapter_scale"),
            "adapter_snapshot": run.get("adapter_snapshot"),
            "seed": self._seed(run, take),
            "status": run.get("status"),
            "artifact": dict(artifact),
            "take": dict(take),
            "run": dict(run),
        }
        candidate["group_key"] = self._group_key(candidate)
        candidate["metrics"] = self._metrics(run, artifact)
        candidate["timing"] = dict(run.get("timing")) if isinstance(run.get("timing"), Mapping) else {}
        candidate["audio"] = dict(artifact.get("audio")) if isinstance(artifact.get("audio"), Mapping) else None
        candidate["provenance"] = dict(run.get("provenance")) if isinstance(run.get("provenance"), Mapping) else None
        candidate["gpu_metrics"] = candidate["metrics"].get("gpu")
        candidate["resolved_seed"] = candidate.get("seed")
        # Flat aliases are useful to clients and make measured-only semantics
        # explicit without requiring them to understand the nested map.
        candidate.update(candidate["metrics"])
        return candidate

    @staticmethod
    def _adapter_id(run: Mapping[str, Any]) -> str | None:
        # ``runtime_adapter_id`` identifies the code/runtime implementation,
        # not a user-selected model adapter.  Only model-asset bindings count
        # for Lab adapter/seed/profile control dimensions.
        for key in ("adapter_asset_id", "adapter_installation_id"):
            value = run.get(key)
            if isinstance(value, str) and value:
                return value
        for container_name in ("adapter_binding", "adapter_selection", "adapter_snapshot"):
            container = run.get(container_name)
            if isinstance(container, Mapping):
                for key in ("adapter_id", "adapter_asset_id", "asset_id", "adapter_installation_id", "installation_id"):
                    value = container.get(key)
                    if isinstance(value, str) and value:
                        return value
        provenance = run.get("provenance")
        if isinstance(provenance, Mapping):
            for key in ("adapter_asset_id", "adapter_installation_id"):
                value = provenance.get(key)
                if isinstance(value, str) and value:
                    return value
            snapshot = provenance.get("adapter_snapshot")
            if isinstance(snapshot, Mapping):
                for key in ("adapter_id", "adapter_asset_id", "asset_id", "adapter_installation_id", "installation_id"):
                    value = snapshot.get(key)
                    if isinstance(value, str) and value:
                        return value
        return None

    @staticmethod
    def _seed(run: Mapping[str, Any], take: Mapping[str, Any]) -> int | None:
        for source in (take, run):
            for key in ("resolved_seed", "seed", "requested_seed"):
                value = source.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
            metadata = source.get("metadata")
            if isinstance(metadata, Mapping):
                for key in ("resolved_seed", "seed", "requested_seed"):
                    value = metadata.get(key)
                    if isinstance(value, int) and not isinstance(value, bool):
                        return value
        return None

    @staticmethod
    def _group_key(candidate: Mapping[str, Any]) -> str:
        project = candidate.get("project_id") or "-"
        composition = candidate.get("composition_version_id") or candidate.get("composition_id") or "-"
        kind = str(candidate.get("kind") or "engine")
        dimensions = {
            "engine": ("seed", "runtime_profile_id", "adapter_asset_id", "adapter_id"),
            "seed": ("engine_id", "runtime_profile_id", "adapter_asset_id", "adapter_id"),
            "runtime_profile": ("engine_id", "seed", "adapter_asset_id", "adapter_id"),
            "adapter": ("engine_id", "seed", "runtime_profile_id"),
        }.get(kind, ())
        suffix = ":".join(str(candidate.get(key) or "-") for key in dimensions)
        return f"{project}:{composition}:{kind}:{suffix}" if suffix else f"{project}:{composition}:{kind}"

    @staticmethod
    def _metrics(run: Mapping[str, Any], artifact: Mapping[str, Any]) -> dict[str, Any]:
        timing = run.get("timing")
        timing = timing if isinstance(timing, Mapping) else {}
        generation: float | int | None = None
        for key in (
            "generation_time_seconds",
            "generation_seconds",
            "inference_seconds",
            "elapsed_seconds",
        ):
            value = _numeric(timing.get(key))
            if value is not None and value >= 0:
                generation = value
                break
        audio = artifact.get("audio")
        audio = audio if isinstance(audio, Mapping) else {}
        duration = _numeric(audio.get("duration") or audio.get("duration_seconds"))
        if duration is not None and duration < 0:
            duration = None
        rtf: float | None = None
        if generation is not None and duration is not None and float(duration) > 0:
            rtf = float(generation) / float(duration)
        # GPU is a measured diagnostic only.  Do not infer it from a runtime
        # profile/device field; absent worker measurement remains null.
        gpu = run.get("gpu")
        if not isinstance(gpu, Mapping):
            diagnostics = run.get("diagnostics")
            gpu = diagnostics.get("gpu") if isinstance(diagnostics, Mapping) else None
        if not isinstance(gpu, Mapping):
            gpu = None
        return {
            "generation_time_seconds": generation,
            "audio_duration_seconds": duration,
            "rtf": rtf,
            "gpu": dict(gpu) if isinstance(gpu, Mapping) else None,
        }

    def _candidate_payload(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        candidate = dict(raw)
        # Shared store rows may call the canonical identifier ``artifact_id``
        # or ``id``. Keep both aliases stable for the API.
        candidate_id = candidate.get("candidate_id") or candidate.get("artifact_id") or candidate.get("id")
        if candidate_id is not None:
            candidate.setdefault("id", candidate_id)
            candidate.setdefault("candidate_id", candidate_id)
            candidate.setdefault("artifact_id", candidate_id)
        if "composition_id" not in candidate and "composition_version_id" in candidate:
            candidate["composition_id"] = candidate["composition_version_id"]
        if "composition_version_id" not in candidate and "composition_id" in candidate:
            candidate["composition_version_id"] = candidate["composition_id"]
        candidate.setdefault("group_key", self._group_key(candidate))
        metrics = candidate.get("metrics")
        if not isinstance(metrics, Mapping):
            metrics = self._metrics(
                candidate.get("run") if isinstance(candidate.get("run"), Mapping) else candidate,
                candidate.get("artifact") if isinstance(candidate.get("artifact"), Mapping) else candidate,
            )
        # Never advertise unsupported perceptual metrics. They are not
        # measured by the local control plane.
        metrics = {key: metrics.get(key) for key in ("generation_time_seconds", "audio_duration_seconds", "rtf", "gpu")}
        candidate["metrics"] = metrics
        candidate.update({key: value for key, value in metrics.items() if key not in candidate})
        artifact = candidate.get("artifact")
        if isinstance(artifact, Mapping):
            candidate.setdefault("audio", artifact.get("audio"))
        run = candidate.get("run")
        if isinstance(run, Mapping):
            candidate.setdefault("timing", run.get("timing") or {})
            candidate.setdefault("provenance", run.get("provenance"))
            candidate.setdefault("resolved_seed", run.get("resolved_seed") or run.get("requested_seed"))
            candidate.setdefault("adapter_installation_id", run.get("adapter_installation_id"))
            candidate.setdefault("adapter_asset_id", run.get("adapter_asset_id"))
        candidate.setdefault("gpu_metrics", metrics.get("gpu"))
        return candidate

    # ---------------------------- resource validation -------------------
    def resolve_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        if len(ids) < 2 or len(ids) > 8:
            raise InvalidRequestError(
                "A comparison requires between 2 and 8 candidate ids.",
                details={"minimum": 2, "maximum": 8},
            )
        if len(set(ids)) != len(ids):
            raise InvalidRequestError("Comparison candidate ids must be unique.")
        resolved: list[dict[str, Any]] = []
        for item_id in ids:
            resolved.extend(self._resolve_one(item_id))
        if not resolved:
            raise InvalidRequestError("The comparison contains no completed audio candidates.")
        # Resource IDs may expand to several artifacts (a run/take/project).
        # The comparison cardinality remains bounded by the same 2–8 contract.
        deduped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for candidate in resolved:
            key = str(candidate.get("id") or candidate.get("artifact_id") or "")
            if not key or key in seen:
                if key:
                    raise InvalidRequestError("Comparison candidate ids must resolve to unique artifacts.")
                continue
            seen.add(key)
            deduped.append(candidate)
        if len(deduped) < 2 or len(deduped) > 8:
            raise InvalidRequestError(
                "A comparison must resolve to between 2 and 8 audio candidates.",
                details={"resolved_count": len(deduped), "minimum": 2, "maximum": 8},
            )

        project = deduped[0].get("project_id")
        composition = deduped[0].get("composition_version_id") or deduped[0].get("composition_id")
        if not project or not composition:
            raise InvalidRequestError("Comparison candidates must belong to a project and composition.")
        for candidate in deduped:
            if str(candidate.get("status")) != "completed":
                raise InvalidRequestError("Only completed runs may be compared.")
            if candidate.get("project_id") != project:
                raise InvalidRequestError("Comparison candidates must share one project.")
            current_composition = candidate.get("composition_version_id") or candidate.get("composition_id")
            if current_composition != composition:
                raise InvalidRequestError("Comparison candidates must share one composition.")
            artifact = candidate.get("artifact")
            if isinstance(artifact, Mapping):
                media_type = str(artifact.get("media_type") or "")
                if not media_type.startswith("audio/"):
                    raise InvalidRequestError("Comparison candidates must be audio artifacts.")
                if not isinstance(artifact.get("audio"), Mapping):
                    raise InvalidRequestError("Comparison candidates must include measured audio metadata.")
                if artifact.get("run_id") and artifact.get("run_id") != candidate.get("run_id"):
                    raise InvalidRequestError("Artifact does not belong to its run.")
                if artifact.get("take_id") and artifact.get("take_id") != candidate.get("take_id"):
                    raise InvalidRequestError("Artifact does not belong to its take.")
        return deduped

    # ------------------------ controlled dimensions --------------------
    @staticmethod
    def _candidate_run(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        value = candidate.get("run")
        return value if isinstance(value, Mapping) else candidate

    @classmethod
    def _persisted_task_payload(cls, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """Return the persisted request payload used for semantic equality.

        Lab control must compare what the server actually persisted, never a
        caller-provided candidate object.  The store rows use
        ``requested_payload``; the small fallbacks keep old embedded stores
        useful without widening the wire contract.
        """

        run = cls._candidate_run(candidate)
        for key in ("requested_payload", "task", "payload"):
            value = run.get(key)
            if isinstance(value, Mapping):
                return dict(value)
        return {}

    @classmethod
    def _candidate_seed(cls, candidate: Mapping[str, Any]) -> int | None:
        value = candidate.get("resolved_seed")
        if value is None:
            value = candidate.get("seed")
        if value is None:
            run = cls._candidate_run(candidate)
            value = run.get("resolved_seed")
            if value is None:
                value = run.get("requested_seed")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @classmethod
    def _candidate_engine(cls, candidate: Mapping[str, Any]) -> str | None:
        value = candidate.get("engine_id")
        if value is None:
            value = cls._candidate_run(candidate).get("engine_id")
        return str(value) if isinstance(value, str) and value else None

    @classmethod
    def _candidate_installation(cls, candidate: Mapping[str, Any]) -> str | None:
        value = candidate.get("installation_id")
        if value is None:
            value = cls._candidate_run(candidate).get("installation_id")
        return str(value) if isinstance(value, str) and value else None

    @classmethod
    def _candidate_profile(cls, candidate: Mapping[str, Any]) -> str | None:
        value = candidate.get("runtime_profile_id")
        if value is None:
            value = cls._candidate_run(candidate).get("runtime_profile_id")
        return str(value) if isinstance(value, str) and value else None

    @classmethod
    def _candidate_adapter_key(cls, candidate: Mapping[str, Any]) -> tuple[Any, ...] | None:
        run = cls._candidate_run(candidate)
        source: Mapping[str, Any] = candidate
        binding = candidate.get("adapter_binding") or run.get("adapter_binding")
        if isinstance(binding, Mapping):
            source = {**run, **candidate, **dict(binding)}
        snapshot = source.get("adapter_snapshot") or run.get("adapter_snapshot")
        if not isinstance(snapshot, Mapping):
            snapshot = None
        asset = snapshot.get("asset") if isinstance(snapshot, Mapping) else None
        asset = asset if isinstance(asset, Mapping) else snapshot
        # Prefer adapter_installation_id; do not fall back to the base
        # installation id when no adapter exists.
        installation_id = source.get("adapter_installation_id")
        asset_id = source.get("adapter_asset_id")
        adapter_id = source.get("adapter_id")
        scale = source.get("adapter_scale", source.get("scale"))
        if isinstance(asset, Mapping):
            installation_id = installation_id or asset.get("installation_id") or asset.get("adapter_installation_id")
            asset_id = asset_id or asset.get("asset_id") or asset.get("adapter_asset_id") or asset.get("id")
            adapter_id = adapter_id or asset.get("adapter_id") or asset.get("name")
            scale = scale if scale is not None else asset.get("scale")
            digest = asset.get("content_sha256") or asset.get("sha256")
        else:
            digest = None
        digest = digest or (snapshot.get("content_sha256") if isinstance(snapshot, Mapping) else None)
        if installation_id is None and asset_id is None and adapter_id is None and digest is None:
            return None
        try:
            normalized_scale = float(scale) if scale is not None else None
        except (TypeError, ValueError):
            normalized_scale = str(scale)
        return (
            str(installation_id) if installation_id is not None else None,
            str(asset_id) if asset_id is not None else None,
            str(adapter_id) if adapter_id is not None else None,
            str(digest).lower() if digest is not None else None,
            normalized_scale,
        )

    @classmethod
    def _task_signature(cls, candidate: Mapping[str, Any], *, strip_seed: bool = False) -> str:
        payload = cls._persisted_task_payload(candidate)
        normalized: dict[str, Any] = {}
        for key, value in payload.items():
            if key in {"task_type", "task_id"}:
                continue
            if strip_seed and key in {"seed", "requested_seed", "resolved_seed"}:
                continue
            normalized[key] = value
        # Canonical aliases keep ACE's duration_seconds and MiniMax's
        # duration comparable for the engine dimension.
        if "duration" in normalized or "duration_seconds" in normalized:
            duration = normalized.get("duration_seconds", normalized.get("duration"))
            normalized.pop("duration", None)
            normalized.pop("duration_seconds", None)
            normalized["duration_seconds"] = duration
        if "caption" in normalized or "prompt" in normalized:
            normalized["caption"] = normalized.get("caption", normalized.get("prompt"))
            normalized.pop("prompt", None)
        return _canonical_json(normalized)

    @classmethod
    def _engine_semantic_signature(cls, candidate: Mapping[str, Any]) -> str:
        payload = cls._persisted_task_payload(candidate)
        common: dict[str, Any] = {
            "caption": payload.get("caption", payload.get("prompt", "")),
            "lyrics": payload.get("lyrics", ""),
            "duration_seconds": payload.get("duration_seconds", payload.get("duration")),
            "instrumental": bool(payload.get("instrumental", False)),
        }
        try:
            if common["duration_seconds"] is not None:
                common["duration_seconds"] = float(common["duration_seconds"])
        except (TypeError, ValueError, OverflowError):
            pass
        return _canonical_json(common)

    @classmethod
    def _validate_engine_defaults(cls, candidate: Mapping[str, Any]) -> None:
        """Reject non-default engine-specific knobs in an engine comparison."""

        payload = cls._persisted_task_payload(candidate)
        defaults: dict[str, Any] = {
            "type": "full",
            "num_takes": 1,
            "vocal_language": "en",
            "bpm": None,
            "keyscale": None,
            "timesignature": None,
            "steps": 8,
            "num_inference_steps": 8,
            "guidance_scale": 7.0,
            "shift": 3.0,
            "cfg_interval_start": 0.0,
            "cfg_interval_end": 1.0,
            "lm_temperature": 0.85,
            "lm_cfg_scale": 2.0,
            "lm_top_k": 50,
            "lm_top_p": 0.95,
            "lm_repetition_penalty": 1.0,
            "lm_max_new_tokens": 2048,
            "thinking": True,
            "use_cot_metas": True,
            "use_cot_caption": True,
            "use_cot_language": True,
        }
        for key, default in defaults.items():
            if key not in payload:
                continue
            value = payload[key]
            if isinstance(value, (int, float)) and isinstance(default, (int, float)):
                if abs(float(value) - float(default)) <= 1e-9:
                    continue
            elif value == default:
                continue
            cls._controlled_mismatch(
                "engine comparisons require engine-specific fields to remain at defaults",
                field=key,
            )

    @classmethod
    def _task_family(cls, candidate: Mapping[str, Any]) -> str | None:
        run = cls._candidate_run(candidate)
        raw = run.get("task_type") or candidate.get("task_type")
        if raw is None:
            raw = cls._persisted_task_payload(candidate).get("task_type")
        if not isinstance(raw, str) or not raw:
            return None
        return raw.rsplit(".", 1)[-1].lower()

    @classmethod
    def _controlled_mismatch(cls, reason: str, **details: Any) -> None:
        raise ComparisonNotControlledError(
            "The selected candidates are not a controlled comparison: " + reason,
            details={"reason": reason, **details},
        )

    @classmethod
    def _validate_controlled_comparison(
        cls,
        candidates: Sequence[Mapping[str, Any]],
        *,
        kind: str,
    ) -> None:
        if len(candidates) < 2:
            cls._controlled_mismatch("at least two candidates are required")
        engines = [cls._candidate_engine(item) for item in candidates]
        installations = [cls._candidate_installation(item) for item in candidates]
        profiles = [cls._candidate_profile(item) for item in candidates]
        seeds = [cls._candidate_seed(item) for item in candidates]
        if any(value is None for value in engines):
            cls._controlled_mismatch("every candidate must identify an engine")
        if any(value is None for value in profiles):
            cls._controlled_mismatch("every candidate must identify a runtime profile")

        if kind == "engine":
            if len(set(engines)) != len(engines):
                cls._controlled_mismatch("engine comparisons require distinct engine ids")
            families = [cls._task_family(item) for item in candidates]
            known_families = {value for value in families if value is not None}
            if known_families and (not known_families <= {"text2music", "text-to-music", "generate"} or any(value is None for value in families)):
                cls._controlled_mismatch("engine comparisons require the text2music task family")
            if any(seed is None for seed in seeds) or len(set(seeds)) != 1:
                cls._controlled_mismatch("engine comparisons require one common resolved seed")
            for candidate in candidates:
                cls._validate_engine_defaults(candidate)
            signatures = [cls._engine_semantic_signature(item) for item in candidates]
            if len(set(signatures)) != 1:
                cls._controlled_mismatch("engine comparisons require identical semantic text2music requests")
            return

        if kind == "seed":
            families = [cls._task_family(item) for item in candidates]
            known_families = {value for value in families if value is not None}
            if len(known_families) > 1 or (known_families and any(value is None for value in families)):
                cls._controlled_mismatch("seed comparisons require one task family")
            if len(set(engines)) != 1 or len(set(installations)) != 1 or len(set(profiles)) != 1:
                cls._controlled_mismatch("seed comparisons require one engine, base installation, and runtime profile")
            adapters = [cls._candidate_adapter_key(item) for item in candidates]
            if len(set(adapters)) != 1:
                cls._controlled_mismatch("seed comparisons require one common adapter binding")
            if any(seed is None for seed in seeds) or len(set(seeds)) != len(seeds):
                cls._controlled_mismatch("seed comparisons require distinct resolved seeds")
            if len({cls._task_signature(item, strip_seed=True) for item in candidates}) != 1:
                cls._controlled_mismatch("seed comparisons may differ only by seed")
            return

        if kind == "runtime_profile":
            families = [cls._task_family(item) for item in candidates]
            known_families = {value for value in families if value is not None}
            if len(known_families) > 1 or (known_families and any(value is None for value in families)):
                cls._controlled_mismatch("runtime-profile comparisons require one task family")
            if len(set(engines)) != 1 or len(set(installations)) != 1 or len(set(profiles)) != len(profiles):
                cls._controlled_mismatch("runtime-profile comparisons require one engine/base and distinct profiles")
            adapters = [cls._candidate_adapter_key(item) for item in candidates]
            if len(set(adapters)) != 1:
                cls._controlled_mismatch("runtime-profile comparisons require one common adapter binding")
            if len({cls._task_signature(item) for item in candidates}) != 1:
                cls._controlled_mismatch("runtime-profile comparisons may differ only by runtime profile/compute")
            return

        if kind == "adapter":
            families = [cls._task_family(item) for item in candidates]
            known_families = {value for value in families if value is not None}
            if len(known_families) > 1 or (known_families and any(value is None for value in families)):
                cls._controlled_mismatch("adapter comparisons require one task family")
            if any(engine != "ace-step-1.5" for engine in engines):
                cls._controlled_mismatch("adapter comparisons are supported only for ACE-Step")
            if len(set(installations)) != 1 or len(set(profiles)) != 1:
                cls._controlled_mismatch("adapter comparisons require one ACE base installation and runtime profile")
            if len({cls._task_signature(item) for item in candidates}) != 1:
                cls._controlled_mismatch("adapter comparisons may differ only by adapter binding")
            adapters = [cls._candidate_adapter_key(item) for item in candidates]
            if len(set(adapters)) != len(adapters):
                cls._controlled_mismatch("adapter comparisons require distinct adapter bindings")
            return

        cls._controlled_mismatch("unsupported comparison dimension", kind=kind)

    def _resolve_one(self, item_id: str) -> list[dict[str, Any]]:
        # A store-native resolver can enforce ownership atomically.
        fn = _find_method(self.store, ("resolve_lab_candidate", "resolve_model_lab_candidate"))
        if fn is not None:
            rows = _unwrap_items(_invoke(fn, positional=(item_id,), values={"item_id": item_id, "id": item_id}))
            return [self._candidate_payload(_as_dict(row)) for row in rows]

        artifact = self._try_get(("get_artifact", "get_lab_artifact"), item_id)
        if isinstance(artifact, Mapping) and (artifact.get("run_id") or artifact.get("take_id")):
            run = self._try_get(("get_run", "get_lab_run"), str(artifact.get("run_id")))
            take = self._find_take(str(artifact.get("run_id")), str(artifact.get("take_id")))
            if not isinstance(run, Mapping) or not isinstance(take, Mapping):
                raise InvalidRequestError("Artifact ownership could not be verified.")
            return [self._candidate_payload(self._make_candidate(run, take, artifact))]

        take = self._find_take_by_id(item_id)
        if isinstance(take, Mapping):
            run_id = take.get("run_id")
            run = self._try_get(("get_run", "get_lab_run"), str(run_id)) if run_id else None
            return self._candidates_for_take(run, take)

        run = self._try_get(("get_run", "get_lab_run"), item_id)
        if isinstance(run, Mapping) and run.get("id"):
            return self._candidates_for_run(run)

        composition = self._try_get(("get_composition_version", "get_composition", "get_lab_composition"), item_id)
        if isinstance(composition, Mapping) and composition.get("id"):
            return self._candidates_for_composition(composition)

        project = self._try_get(("get_project", "get_lab_project"), item_id)
        if isinstance(project, Mapping) and (project.get("id") or project.get("project_id")):
            return self._candidates_for_project(project)
        raise InvalidRequestError("One or more candidate ids could not be resolved.")

    def _try_get(self, names: Sequence[str], item_id: str) -> Mapping[str, Any] | None:
        if not item_id:
            return None
        fn = _find_method(self.store, names)
        if fn is None:
            return None
        try:
            value = _invoke(fn, positional=(item_id,), values={"id": item_id, "item_id": item_id})
        except BackendError as exc:
            # A missing resource lets resolution try the next resource kind;
            # integrity/state conflicts must remain structured 409s.
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return _as_dict(value) if isinstance(_as_dict(value), Mapping) else None

    def _find_take(self, run_id: str, take_id: str) -> Mapping[str, Any] | None:
        fn = _find_method(self.store, ("get_take", "get_lab_take"))
        if fn is not None:
            value = self._try_get(("get_take", "get_lab_take"), take_id)
            if isinstance(value, Mapping) and value.get("run_id") == run_id:
                return value
        list_takes = getattr(self.store, "list_takes", None)
        if callable(list_takes):
            for raw in _unwrap_items(_invoke(list_takes, positional=(run_id,))):
                value = _as_dict(raw)
                if isinstance(value, Mapping) and value.get("id") == take_id:
                    return value
        return None

    def _find_take_by_id(self, take_id: str) -> Mapping[str, Any] | None:
        direct = self._try_get(("get_take", "get_lab_take"), take_id)
        if direct is not None:
            return direct
        # The current store exposes list_takes(run_id), so scan completed runs
        # only when no direct take method exists.
        list_runs = getattr(self.store, "list_runs", None)
        list_takes = getattr(self.store, "list_takes", None)
        if not callable(list_runs) or not callable(list_takes):
            return None
        for raw_run in _unwrap_items(_invoke(list_runs, values={"limit": 1000})):
            run = _as_dict(raw_run)
            run_id = run.get("id") if isinstance(run, Mapping) else None
            if not run_id:
                continue
            for raw_take in _unwrap_items(_invoke(list_takes, positional=(str(run_id),))):
                take = _as_dict(raw_take)
                if isinstance(take, Mapping) and take.get("id") == take_id:
                    return take
        return None

    def _candidates_for_run(self, run: Mapping[str, Any]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        list_takes = getattr(self.store, "list_takes", None)
        if callable(list_takes):
            for raw_take in _unwrap_items(_invoke(list_takes, positional=(str(run.get("id")),))):
                result.extend(self._candidates_for_take(run, _as_dict(raw_take)))
        return result

    def _candidates_for_take(self, run: Mapping[str, Any] | None, take: Mapping[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(run, Mapping):
            return []
        result: list[dict[str, Any]] = []
        artifacts = take.get("artifacts")
        if isinstance(artifacts, list):
            for raw_artifact in artifacts:
                artifact = _as_dict(raw_artifact)
                if isinstance(artifact, Mapping):
                    result.append(self._candidate_payload(self._make_candidate(run, take, artifact)))
        return result

    def _candidates_for_composition(self, composition: Mapping[str, Any]) -> list[dict[str, Any]]:
        project_id = composition.get("project_id")
        composition_id = composition.get("id")
        return self._derive_candidates(
            {"project_id": project_id, "composition_version_id": composition_id, "limit": 1000}
        )

    def _candidates_for_project(self, project: Mapping[str, Any]) -> list[dict[str, Any]]:
        project_id = project.get("id") or project.get("project_id")
        return self._derive_candidates({"project_id": project_id, "limit": 1000})

    # ---------------------------- comparisons ----------------------------
    def create_comparison(
        self,
        ids: Sequence[str],
        *,
        kind: str,
        basis: Any,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if kind not in LAB_KINDS:
            raise InvalidRequestError(
                "comparison kind is not supported",
                details={"allowed": list(LAB_KINDS)},
            )
        candidates = self.resolve_ids(ids)
        # Candidate ``kind`` is a server-selected comparison dimension, not a
        # caller-controlled snapshot field.  Stamp it only after all resource
        # ownership/completion checks have succeeded.
        for candidate in candidates:
            candidate["kind"] = kind
            candidate["group_key"] = self._group_key(candidate)
        basis = _as_dict(basis)
        _reject_unsafe_keys(basis)
        try:
            _canonical_json(basis)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError("comparison basis must be finite JSON") from exc
        context = dict(context or {})
        if context.get("project_id") is not None and context["project_id"] != candidates[0].get("project_id"):
            raise InvalidRequestError("project_id does not match server-derived candidates")
        if context.get("composition_version_id") is not None:
            expected_composition = candidates[0].get("composition_version_id") or candidates[0].get("composition_id")
            if context["composition_version_id"] != expected_composition:
                raise InvalidRequestError("composition_version_id does not match server-derived candidates")
        refs = context.get("candidate_refs")
        if isinstance(refs, Sequence) and not isinstance(refs, (str, bytes)):
            if len(refs) != len(ids) or len(candidates) != len(refs):
                raise InvalidRequestError("candidate references could not be resolved")
            # Re-check optional ownership IDs supplied alongside a candidate
            # id. They are never used as authoritative metadata, but a caller
            # that sends contradictory run/take/artifact IDs must fail closed
            # rather than silently comparing a different resource.
            for index, ref in enumerate(refs):
                if not isinstance(ref, Mapping):
                    continue
                candidate = candidates[index]
                for key in ("run_id", "take_id", "artifact_id", "project_id", "composition_id", "composition_version_id"):
                    supplied = ref.get(key)
                    if supplied is None:
                        continue
                    actual_key = "composition_version_id" if key in {"composition_id", "composition_version_id"} else key
                    actual = candidate.get(actual_key)
                    if actual is None and actual_key == "composition_version_id":
                        actual = candidate.get("composition_id")
                    if supplied != actual:
                        raise InvalidRequestError("Candidate ownership does not match server records.")
        # Validate the requested dimension against the server-derived runs
        # before persisting any immutable snapshot.
        self._validate_controlled_comparison(candidates, kind=kind)
        snapshots = [self._snapshot_candidate(item) for item in candidates]
        snapshot = {
            "kind": kind,
            "basis": basis,
            "candidates": snapshots,
        }
        snapshot_sha = _sha256_json(snapshot)
        fn = _find_method(
            self.store,
            ("create_lab_comparison", "create_model_lab_comparison"),
        )
        values = {
            "candidate_ids": list(ids),
            "ids": list(ids),
            "project_id": context.get("project_id") or candidates[0].get("project_id"),
            "composition_version_id": context.get("composition_version_id") or candidates[0].get("composition_version_id") or candidates[0].get("composition_id"),
            "comparison_id": context.get("comparison_id"),
            "id": context.get("comparison_id"),
            "name": context.get("name"),
            "title": context.get("title"),
            "kind": kind,
            "comparison_family": kind,
            "basis": basis,
            "candidates": candidates,
            "snapshots": snapshots,
            "snapshot": snapshot,
            "snapshot_sha256": snapshot_sha,
        }
        if fn is not None:
            # The canonical DomainStore accepts one ``comparison`` mapping;
            # older test doubles often take ``candidate_ids`` as the first
            # positional argument. Select the shape from the declared name.
            try:
                first_parameter = next(iter(inspect.signature(fn).parameters.values()))
            except (TypeError, StopIteration, ValueError):
                first_parameter = None
            comparison_input = {
                "id": context.get("comparison_id"),
                "project_id": values["project_id"],
                "composition_version_id": values["composition_version_id"],
                "name": context.get("name"),
                "title": context.get("title"),
                "kind": kind,
                "comparison_family": kind,
                "candidates": candidates,
                "basis": basis,
            }
            positional = (
                (comparison_input,)
                if first_parameter is not None and first_parameter.name in {"comparison", "request", "payload"}
                else (list(ids),)
            )
            result = _invoke(fn, positional=positional, values=values)
            payload = _as_dict(result)
            if isinstance(payload, Mapping):
                output = dict(payload)
                output.setdefault("snapshot", snapshot)
                output.setdefault("snapshot_sha256", snapshot_sha)
                output.setdefault("candidates", snapshots)
                return self._comparison_payload(output)

        now = _utc_now()
        comparison_id = str(uuid.uuid4())
        output = {
            "id": comparison_id,
            "comparison_id": comparison_id,
            "project_id": candidates[0].get("project_id"),
            "composition_version_id": candidates[0].get("composition_version_id") or candidates[0].get("composition_id"),
            "composition_id": candidates[0].get("composition_version_id"),
            "composition_version_id": candidates[0].get("composition_version_id"),
            "name": context.get("name"),
            "title": context.get("title"),
            "kind": kind,
            "basis": basis,
            "candidate_ids": [item.get("id") for item in candidates],
            "candidates": snapshots,
            "items": snapshots,
            "winner_id": None,
            "adoption": None,
            "snapshot": snapshot,
            "snapshot_sha256": snapshot_sha,
            "status": "open",
            "created_at": now,
            "updated_at": now,
        }
        self._comparisons[comparison_id] = output
        self._events[comparison_id] = [
            {
                "id": 1,
                "comparison_id": comparison_id,
                "sequence_number": 1,
                "event_type": "created",
                "data": {"kind": kind, "candidate_count": len(candidates)},
                "created_at": now,
            }
        ]
        return output

    def _snapshot_candidate(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        # Keep a bounded, server-derived immutable record. Avoid persisting
        # paths and untrusted metadata while retaining provenance/metrics.
        snapshot: dict[str, Any] = {}
        for key in (
            "id",
            "candidate_id",
            "artifact_id",
            "take_id",
            "run_id",
            "project_id",
            "composition_id",
            "composition_version_id",
            "engine_id",
            "runtime_profile_id",
            "adapter_id",
            "adapter_installation_id",
            "adapter_asset_id",
            "adapter_scale",
            "adapter_snapshot",
            "seed",
            "status",
            "metrics",
            "artifact",
            "take",
            "run",
            "group_key",
        ):
            if key in candidate:
                snapshot[key] = _as_dict(candidate[key])
        return snapshot

    def list_comparisons(self, filters: Mapping[str, Any]) -> list[dict[str, Any]]:
        fn = _find_method(self.store, ("list_lab_comparisons", "list_model_lab_comparisons"))
        if fn is not None:
            values = dict(filters)
            values["filters"] = dict(filters)
            return [self._comparison_payload(_as_dict(item)) for item in _unwrap_items(_invoke(fn, values=values))]
        rows = list(self._comparisons.values())
        result: list[dict[str, Any]] = []
        for item in rows:
            if filters.get("project_id") and item.get("project_id") != filters["project_id"]:
                continue
            if filters.get("composition_version_id") and item.get("composition_version_id") != filters["composition_version_id"]:
                continue
            if filters.get("kind") and item.get("kind") != filters["kind"]:
                continue
            result.append(self._comparison_payload(item))
        return result[: int(filters.get("limit") or 100)]

    def get_comparison(self, comparison_id: str) -> dict[str, Any]:
        fn = _find_method(self.store, ("get_lab_comparison", "get_model_lab_comparison"))
        if fn is not None:
            try:
                result = _invoke(fn, positional=(comparison_id,), values={"comparison_id": comparison_id, "id": comparison_id})
            except BackendError:
                raise
            payload = _as_dict(result)
            if isinstance(payload, Mapping):
                return self._comparison_payload(payload)
        if comparison_id not in self._comparisons:
            raise InvalidRequestError("The Model Lab comparison was not found.", details={"comparison_id": comparison_id})
        return self._comparison_payload(self._comparisons[comparison_id])

    def list_events(self, comparison_id: str) -> list[dict[str, Any]]:
        # Ensure a structured not-found response before querying events.
        self.get_comparison(comparison_id)
        fn = _find_method(self.store, ("list_lab_comparison_events", "list_lab_events", "get_lab_comparison_events"))
        if fn is not None:
            values = {"comparison_id": comparison_id, "id": comparison_id}
            return [_as_dict(item) for item in _unwrap_items(_invoke(fn, positional=(comparison_id,), values=values))]
        return list(self._events.get(comparison_id, []))

    def get_item(self, comparison_id: str, item_id: str) -> dict[str, Any]:
        comparison = self.get_comparison(comparison_id)
        self._ensure_item(comparison, item_id)
        fn = _find_method(self.store, ("get_lab_comparison_item", "get_comparison_item"))
        if fn is not None:
            value = _invoke(fn, positional=(item_id,), values={"item_id": item_id, "id": item_id})
            payload = _as_dict(value)
            if isinstance(payload, Mapping):
                return dict(payload)
        for item in comparison.get("items") or []:
            if isinstance(item, Mapping) and str(item.get("id")) == item_id:
                return dict(item)
        raise InvalidRequestError("The comparison item was not found.")

    @staticmethod
    def _comparison_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(raw)
        comparison_id = payload.get("comparison_id") or payload.get("id")
        if comparison_id is not None:
            payload.setdefault("id", comparison_id)
            payload.setdefault("comparison_id", comparison_id)
        if "items" not in payload and "candidates" in payload:
            payload["items"] = payload["candidates"]
        if "candidates" not in payload and "items" in payload:
            payload["candidates"] = payload["items"]
        if "snapshot_sha256" not in payload and isinstance(payload.get("snapshot"), Mapping):
            payload["snapshot_sha256"] = _sha256_json(payload["snapshot"])
        decision = payload.get("decision")
        if isinstance(decision, Mapping):
            payload.setdefault("winner_item_id", decision.get("winner_item_id"))
            payload.setdefault("winner_id", decision.get("winner_item_id") or decision.get("item_id"))
        # Explicitly remove unsupported perceptual metric claims.
        def scrub(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {
                    str(key): scrub(item)
                    for key, item in value.items()
                    if str(key).lower() not in {"clap", "fad", "clap_score", "fad_score"}
                }
            if isinstance(value, list):
                return [scrub(item) for item in value]
            return value

        return scrub(payload)

    def update_review(self, comparison_id: str, item_id: str, patch: Mapping[str, Any]) -> dict[str, Any]:
        comparison = self.get_comparison(comparison_id)
        self._ensure_item(comparison, item_id)
        fn = _find_method(
            self.store,
            ("append_lab_review", "update_lab_item_review", "review_lab_item", "patch_lab_item"),
        )
        if fn is not None:
            values = {
                "comparison_id": comparison_id,
                "item_id": item_id,
                "candidate_id": item_id,
                **dict(patch),
            }
            result = _invoke(fn, positional=(comparison_id, item_id), values=values)
            payload = _as_dict(result)
            if isinstance(payload, Mapping):
                return self._comparison_payload(payload)
        items = comparison.get("items") or comparison.get("candidates") or []
        for item in items:
            if isinstance(item, Mapping) and str(item.get("id") or item.get("candidate_id") or item.get("artifact_id")) == item_id:
                item.update(dict(patch))
        comparison["updated_at"] = _utc_now()
        self._comparisons[comparison_id] = comparison
        return self._comparison_payload(comparison)

    def set_winner(
        self,
        comparison_id: str,
        item_id: str,
        *,
        decision: str = "keep",
        note: str | None = None,
    ) -> dict[str, Any]:
        comparison = self.get_comparison(comparison_id)
        self._ensure_item(comparison, item_id)
        fn = _find_method(
            self.store,
            ("append_lab_decision", "set_lab_winner", "choose_lab_winner", "update_lab_winner"),
        )
        if fn is not None:
            result = _invoke(
                fn,
                positional=(comparison_id,),
                values={
                    "comparison_id": comparison_id,
                    "item_id": item_id,
                    "candidate_id": item_id,
                    "winner_id": item_id,
                    "winner_item_id": item_id,
                    "decision": decision,
                    "note": note,
                },
            )
            payload = _as_dict(result)
            if isinstance(payload, Mapping):
                return self._comparison_payload(payload)
        comparison["winner_id"] = item_id
        comparison["updated_at"] = _utc_now()
        self._comparisons[comparison_id] = comparison
        return self._comparison_payload(comparison)

    def adopt(
        self,
        comparison_id: str,
        explicit_item_id: str | None = None,
        *,
        adopted: bool = True,
        note: str | None = None,
    ) -> dict[str, Any]:
        comparison = self.get_comparison(comparison_id)
        winner = comparison.get("winner_id") or comparison.get("winner_candidate_id")
        if not winner and isinstance(comparison.get("decision"), Mapping):
            decision = comparison["decision"]
            winner = decision.get("winner_item_id") or decision.get("item_id")
        if not winner:
            raise CatalogConflictError(
                "A current winner is required before adoption.",
                details={"comparison_id": comparison_id, "action": "set_winner"},
            )
        if explicit_item_id is not None and explicit_item_id != winner:
            raise CatalogConflictError(
                "The adoption winner does not match the current winner.",
                details={"comparison_id": comparison_id},
            )
        fn = _find_method(
            self.store,
            (
                "append_lab_adoption",
                "adopt_lab_winner",
                "adopt_model_lab_winner",
                "project_lab_adoption",
            ),
        )
        if fn is not None:
            result = _invoke(
                fn,
                positional=(comparison_id,),
                values={
                    "comparison_id": comparison_id,
                    "winner_id": winner,
                    "item_id": winner,
                    "adopted": adopted,
                    "note": note,
                },
            )
            payload = _as_dict(result)
            if isinstance(payload, Mapping):
                return self._comparison_payload(payload)
        # Fallback projection is represented on the comparison only; the
        # immutable composition row is never edited by this layer.
        comparison["adoption"] = {"winner_id": winner, "item_id": winner, "adopted": adopted, "note": note, "adopted_at": _utc_now()}
        comparison["status"] = "adopted" if adopted else "open"
        comparison["updated_at"] = comparison["adoption"]["adopted_at"]
        self._comparisons[comparison_id] = comparison
        return self._comparison_payload(comparison)

    @staticmethod
    def _ensure_item(comparison: Mapping[str, Any], item_id: str) -> None:
        items = comparison.get("items") or comparison.get("candidates") or []
        ids = {
            str(item.get("id") or item.get("candidate_id") or item.get("artifact_id"))
            for item in items
            if isinstance(item, Mapping)
        }
        if item_id not in ids:
            raise InvalidRequestError("The item does not belong to this comparison.")

    # ----------------------------- importer ------------------------------
    def import_installation(self, payload: Mapping[str, Any]) -> Any:
        importer = self.importer
        if importer is None:
            importer = _find_method(self.store, ("import_model_installation", "import_installation"))
        else:
            importer = importer
        if importer is None:
            raise InvalidRequestError("Model installation import is unavailable.")
        fn = importer if callable(importer) else _find_method(
            importer,
            (
                "import_model_installation",
                "import_installation",
                "import_adapter",
                "import_lora_adapter",
                "import_adapter_directory",
                "import_model",
                "install",
            ),
        )
        if fn is None:
            raise InvalidRequestError("Model installation import is unavailable.")
        # Pass through to the service. It owns filesystem safety and catalog
        # writes; the route performs no path resolution or file I/O.
        values = dict(payload)
        # ModelImportService.import_adapter has a positional ``source`` and
        # explicit keyword options.  Older test doubles expose a single
        # payload/dict method, so retain the generic invocation fallback.
        source = values.get("source_path") or values.get("path")
        if source is None and values.get("source") not in {None, "hub", "local", "managed"}:
            source = values.get("source")
        if source is not None:
            kwargs = {
                "engine_id": values.get("engine_id"),
                "base_installation_id": values.get("base_installation_id"),
                "installation_id": values.get("installation_id") or values.get("id"),
                "asset_id": values.get("asset_id"),
                "model_id": values.get("model_id"),
                "expected_sha256": values.get("expected_sha256"),
                "expected_manifest_sha256": values.get("expected_manifest_sha256"),
                "pinned_revision": values.get("pinned_revision"),
                "origin": values.get("origin"),
                "origin_status": values.get("origin_status"),
                "origin_locator": values.get("origin_locator"),
                "license": values.get("license"),
                "license_status": values.get("license_status"),
                "license_spdx_id": values.get("license_spdx_id"),
                "license_name": values.get("license_name"),
                "license_url": values.get("license_url"),
                "producer": ({"label": values["label"]} if values.get("label") else None),
            }
            kwargs = {key: value for key, value in kwargs.items() if value is not None}
            try:
                result = _invoke(fn, positional=(source,), values=kwargs)
            except TypeError:
                result = _invoke(fn, values={**values, "payload": values})
        else:
            # The canonical importer requires a local source directory.  Do
            # not invoke it with a missing positional source (which would
            # otherwise surface as an opaque Python TypeError).
            if getattr(fn, "__name__", "") in {"import_adapter", "import_lora_adapter", "import_adapter_directory"}:
                raise InvalidRequestError("source_path is required for model adapter import")
            result = _invoke(fn, values={**values, "payload": values})
        return _as_dict(result)

    def get_installation(self, installation_id: str) -> Any:
        fn = _find_method(self.store, ("get_model_installation", "get_installation", "get_lab_installation"))
        if fn is None:
            raise InvalidRequestError("Model installation detail is unavailable.")
        return _as_dict(_invoke(fn, positional=(installation_id,), values={"installation_id": installation_id, "id": installation_id}))

    def get_asset(self, asset_id: str) -> Any:
        fn = _find_method(self.store, ("get_lab_asset", "get_asset", "get_model_asset"))
        if fn is None:
            # Installation assets are commonly keyed by installation ID.
            return self.get_installation(asset_id)
        return _as_dict(_invoke(fn, positional=(asset_id,), values={"asset_id": asset_id, "id": asset_id}))


# ``domain_api.router`` already carries the ``/api`` prefix.  Keep this router
# relative so the mounted paths are exactly ``/api/lab/...`` (not ``/api/api``).
router = APIRouter(prefix="/lab", tags=["model-lab"])
legacy_router = APIRouter(tags=["model-lab"])

# Public names mirror the shared domain-model contracts for embedders that
# import request classes from ``backend.lab`` rather than ``domain_models``.
LabComparisonCreateRequest = SharedLabComparisonCreateRequest
LabCandidateRequest = SharedLabCandidate
LabReviewRequest = SharedLabReviewRequest
LabDecisionRequest = SharedLabDecisionRequest
LabAdoptionRequest = SharedLabAdoptionRequest


def _service(request: Request) -> ModelLabService:
    service = getattr(request.app.state, "lab_service", None)
    if service is None:
        importer = getattr(request.app.state, "model_imports", None)
        if importer is None:
            # Keep model-import filesystem policy in ModelImportService.  The
            # route only constructs the service with app-owned settings and
            # forwards the validated handoff below.
            try:
                from .model_imports import ModelImportService

                settings = getattr(request.app.state, "settings", None)
                configured_asset_root = getattr(settings, "model_asset_root", None) if settings is not None else None
                if configured_asset_root is None and settings is not None:
                    state_dir = getattr(settings, "state_dir", None)
                    if state_dir is None:
                        state_dir = Path(getattr(settings, "output_dir", Path("data"))).expanduser().resolve().parent / "data"
                    configured_asset_root = Path(state_dir).expanduser() / "model-assets"
                importer = ModelImportService(
                    request.app.state.domain_store,
                    settings=settings,
                    managed_root=configured_asset_root,
                    max_total_bytes=(
                        getattr(settings, "model_import_max_bytes", None)
                        if settings is not None
                        else None
                    ),
                )
            except Exception:
                # Import remains an explicit 422 when the optional service is
                # unavailable; candidate/comparison reads still work.
                importer = None
        service = ModelLabService(request.app.state.domain_store, importer=importer)
        request.app.state.lab_service = service
    return service


def _comparison_request_values(payload: Any) -> tuple[list[str], str, Any, dict[str, Any]]:
    """Normalize the shared W7 request model and the early ids-only shape.

    The contracts worker's canonical request carries ``candidates`` (each
    candidate is a reference containing run/take/artifact IDs).  A short
    ``candidate_ids``/``ids`` form remains accepted for API clients that only
    retain the server-issued candidate IDs.  In both cases all metadata is
    discarded before the service re-fetches records from SQLite.
    """

    raw = _as_dict(payload)
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("comparison payload must be an object")
    parsed: Any
    try:
        parsed = SharedLabComparisonCreateRequest.model_validate(raw)
    except Exception:
        try:
            parsed = LabComparisonCreate.model_validate(raw)
        except Exception as exc:
            raise InvalidRequestError("comparison payload is invalid", details={"fields": ["candidates"]}) from exc

    kind = str(getattr(parsed, "kind", "engine"))
    if kind not in LAB_KINDS:
        raise InvalidRequestError("comparison kind is not supported", details={"allowed": list(LAB_KINDS)})
    basis = getattr(parsed, "basis", {})
    project_id = getattr(parsed, "project_id", None)
    context = {
        "project_id": project_id,
        "composition_version_id": getattr(parsed, "composition_version_id", None),
        "name": getattr(parsed, "name", None),
        "title": getattr(parsed, "title", None),
        "comparison_family": getattr(parsed, "comparison_family", None),
        # The durable store owns comparison identifiers; ignore a caller
        # supplied id rather than allowing an overwrite/collision probe.
        "comparison_id": None,
    }
    refs = getattr(parsed, "candidates", None)
    if refs is not None:
        ids: list[str] = []
        normalized_refs: list[dict[str, Any]] = []
        for ref in refs:
            item = _as_dict(ref)
            if not isinstance(item, Mapping):
                raise InvalidRequestError("each comparison candidate must be an object")
            try:
                _reject_unsafe_keys(item)
            except ValueError as exc:
                raise InvalidRequestError("candidate metadata/path is not accepted") from exc
            # Candidate GET rows carry all three ownership IDs.  Prefer the
            # artifact identifier, then take/run; the service performs the
            # authoritative ownership/audio checks after this extraction.
            candidate_id = (
                item.get("id")
                or item.get("candidate_id")
                or item.get("artifact_id")
                or item.get("take_id")
                or item.get("run_id")
                or item.get("composition_id")
                or item.get("composition_version_id")
                or item.get("project_id")
            )
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise InvalidRequestError("each comparison candidate requires a server-issued id")
            ids.append(candidate_id.strip())
            normalized_refs.append(dict(item))
    else:
        ids = list(getattr(parsed, "candidate_ids", None) or getattr(parsed, "ids", None) or getattr(parsed, "item_ids", None) or [])
    if len(ids) < 2 or len(ids) > 8:
        raise InvalidRequestError(
            "A comparison requires between 2 and 8 candidate ids.",
            details={"minimum": 2, "maximum": 8},
        )
    if len(set(ids)) != len(ids):
        raise InvalidRequestError("Comparison candidate ids must be unique.")
    context["candidate_ids"] = ids
    if refs is not None:
        context["candidate_refs"] = normalized_refs
    return ids, kind, basis, context


def _review_values(payload: Any, item_id: str | None = None) -> tuple[str, dict[str, Any]]:
    raw = _as_dict(payload)
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("review payload must be an object")
    if item_id is not None:
        if raw.get("item_id") not in (None, item_id):
            raise InvalidRequestError("review item_id does not match the path")
        raw = {**raw, "item_id": raw.get("item_id") or item_id}
    try:
        parsed = SharedLabReviewRequest.model_validate(raw)
    except Exception as exc:
        raise InvalidRequestError("review payload is invalid") from exc
    resolved = str(parsed.item_id)
    fields = {name: getattr(parsed, name) for name in ("rating", "note", "favorite") if name in parsed.model_fields_set}
    if not fields:
        raise InvalidRequestError("at least one review field is required")
    if "note" in fields and fields["note"] is not None and len(str(fields["note"]).encode("utf-8")) > _NOTE_MAX_BYTES:
        raise InvalidRequestError("review note is too long")
    # ``favorite`` is optional in the contract; preserving an omitted field
    # avoids accidentally clearing a previous review value.
    return resolved, fields


def _winner_values(payload: Any) -> tuple[str, str, str | None]:
    raw = _as_dict(payload)
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("winner payload must be an object")
    try:
        parsed = SharedLabDecisionRequest.model_validate(raw)
    except Exception:
        try:
            parsed = LabWinnerRequest.model_validate(raw)
        except Exception as exc:
            raise InvalidRequestError("winner payload is invalid") from exc
    winner = getattr(parsed, "winner_item_id", None) or getattr(parsed, "item_id", None) or getattr(parsed, "resolved_id", None)
    if not isinstance(winner, str) or not winner.strip():
        raise InvalidRequestError("winner_item_id is required")
    decision = str(getattr(parsed, "decision", "keep") or "keep")
    note = getattr(parsed, "note", None)
    if note is not None and len(str(note).encode("utf-8")) > _NOTE_MAX_BYTES:
        raise InvalidRequestError("winner note is too long")
    return winner.strip(), decision, note


def _adoption_values(payload: Any) -> tuple[str | None, bool, str | None]:
    if payload is None:
        return None, True, None
    raw = _as_dict(payload)
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("adoption payload must be an object")
    try:
        parsed = SharedLabAdoptionRequest.model_validate(raw)
    except Exception as exc:
        raise InvalidRequestError("adoption payload is invalid") from exc
    note = parsed.note
    if note is not None and len(str(note).encode("utf-8")) > _NOTE_MAX_BYTES:
        raise InvalidRequestError("adoption note is too long")
    return str(parsed.item_id), bool(parsed.adopted), note


@router.get("/candidates")
async def list_lab_candidates(
    request: Request,
    project_id: str | None = None,
    composition_id: str | None = None,
    composition_version_id: str | None = None,
    engine_id: str | None = None,
    runtime_profile_id: str | None = None,
    adapter_installation_id: str | None = None,
    kind: LabKind | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> list[dict[str, Any]]:
    if composition_id and composition_version_id and composition_id != composition_version_id:
        raise InvalidRequestError("composition_id and composition_version_id must match")
    return _service(request).list_candidates(
        {
            "project_id": project_id,
            "composition_id": composition_id,
            "composition_version_id": composition_version_id or composition_id,
            "engine_id": engine_id,
            "runtime_profile_id": runtime_profile_id,
            "adapter_installation_id": adapter_installation_id,
            "kind": kind,
            "limit": limit,
        }
    )


@router.post("/comparisons", status_code=201)
async def create_lab_comparison(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
    ids, kind, basis, context = _comparison_request_values(payload)
    return _service(request).create_comparison(ids, kind=kind, basis=basis, context=context)


@router.get("/comparisons")
async def list_lab_comparisons(
    request: Request,
    project_id: str | None = None,
    composition_id: str | None = None,
    composition_version_id: str | None = None,
    kind: LabKind | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> list[dict[str, Any]]:
    if composition_id and composition_version_id and composition_id != composition_version_id:
        raise InvalidRequestError("composition_id and composition_version_id must match")
    return _service(request).list_comparisons(
        {
            "project_id": project_id,
            "composition_id": composition_id,
            "composition_version_id": composition_version_id or composition_id,
            "kind": kind,
            "limit": limit,
        }
    )


@router.get("/comparisons/{comparison_id}")
async def get_lab_comparison(comparison_id: str, request: Request) -> dict[str, Any]:
    return _service(request).get_comparison(comparison_id)


@router.get("/comparisons/{comparison_id}/events")
async def get_lab_comparison_events(comparison_id: str, request: Request) -> list[dict[str, Any]]:
    return _service(request).list_events(comparison_id)


@router.get("/comparisons/{comparison_id}/items/{item_id}")
async def get_lab_comparison_item(comparison_id: str, item_id: str, request: Request) -> dict[str, Any]:
    return _service(request).get_item(comparison_id, item_id)


@router.patch("/comparisons/{comparison_id}/items/{item_id}")
@router.patch("/comparisons/{comparison_id}/items/{item_id}/review")
async def patch_lab_item_review(
    comparison_id: str,
    item_id: str,
    request: Request,
    payload: Any = Body(...),
) -> dict[str, Any]:
    resolved_item_id, fields = _review_values(payload, item_id)
    return _service(request).update_review(
        comparison_id,
        resolved_item_id,
        fields,
    )


@router.patch("/comparisons/{comparison_id}/review")
async def patch_lab_item_review_body(
    comparison_id: str,
    request: Request,
    payload: Any = Body(...),
) -> dict[str, Any]:
    item_id, fields = _review_values(payload)
    return _service(request).update_review(comparison_id, item_id, fields)


@router.put("/comparisons/{comparison_id}/winner")
async def put_lab_winner(
    comparison_id: str,
    request: Request,
    payload: Any = Body(...),
) -> dict[str, Any]:
    item_id, decision, note = _winner_values(payload)
    return _service(request).set_winner(comparison_id, item_id, decision=decision, note=note)


@router.put("/comparisons/{comparison_id}/adoption")
async def put_lab_adoption(
    comparison_id: str,
    request: Request,
    payload: Any = Body(default=None),
) -> dict[str, Any]:
    item_id, adopted, note = _adoption_values(payload)
    # A false adoption is still an append-only evaluation event.  The durable
    # store owns that operation; no composition mutation occurs.
    return _service(request).adopt(comparison_id, item_id, adopted=adopted, note=note)


# Model installation import and detail aliases are kept under ``/lab`` so the
# lab UI can discover them without relying on legacy catalog route names.
@router.post("/model-installations/import", status_code=201)
@router.post("/installations/import", status_code=201)
@router.post("/assets/import", status_code=201)
async def import_lab_installation(
    payload: ModelInstallationImportRequest,
    request: Request,
) -> Any:
    return _service(request).import_installation(payload.model_dump(exclude_none=True))


@legacy_router.post("/model-installations/import", status_code=201)
@legacy_router.post("/installations/import", status_code=201)
async def import_model_installation_legacy(
    payload: ModelInstallationImportRequest,
    request: Request,
) -> Any:
    """Compatibility aliases used by the Lab UI's importer handoff."""

    return _service(request).import_installation(payload.model_dump(exclude_none=True))


@router.get("/model-installations/{installation_id}")
@router.get("/installations/{installation_id}")
async def get_lab_installation(installation_id: str, request: Request) -> Any:
    return _service(request).get_installation(installation_id)


@router.get("/assets/{asset_id}")
async def get_lab_asset(asset_id: str, request: Request) -> Any:
    return _service(request).get_asset(asset_id)


@router.patch("/assets/{asset_id}")
@router.put("/assets/{asset_id}")
async def update_lab_asset(asset_id: str, request: Request, payload: Any = Body(...)) -> Any:
    raw = _as_dict(payload)
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("asset update payload must be an object")
    unknown = set(raw) - {"enabled", "usable"}
    if unknown:
        raise InvalidRequestError(
            "only enabled and usable may be changed on an adapter asset",
            details={"fields": sorted(str(item) for item in unknown)},
        )
    fn = _find_method(request.app.state.domain_store, ("update_model_installation_asset", "update_asset"))
    if fn is None:
        raise InvalidRequestError("model adapter asset updates are unavailable")
    return _as_dict(_invoke(fn, positional=(asset_id,), values={"asset_id": asset_id, "id": asset_id, **dict(raw)}))


@router.delete("/assets/{asset_id}")
async def delete_lab_asset(asset_id: str, request: Request) -> Any:
    fn = _find_method(request.app.state.domain_store, ("delete_model_installation_asset", "delete_asset"))
    if fn is None:
        raise InvalidRequestError("model adapter asset deletion is unavailable")
    _invoke(fn, positional=(asset_id,), values={"asset_id": asset_id, "id": asset_id})
    return {"deleted": False, "id": asset_id, "disabled": False}


@legacy_router.get("/model-installation-assets/{asset_id}")
@legacy_router.get("/installation-assets/{asset_id}")
async def get_model_installation_asset_legacy(asset_id: str, request: Request) -> Any:
    return _service(request).get_asset(asset_id)


@legacy_router.patch("/model-installation-assets/{asset_id}")
@legacy_router.put("/model-installation-assets/{asset_id}")
async def update_model_installation_asset_legacy(asset_id: str, request: Request, payload: Any = Body(...)) -> Any:
    return await update_lab_asset(asset_id, request, payload)


@legacy_router.delete("/model-installation-assets/{asset_id}")
async def delete_model_installation_asset_legacy(asset_id: str, request: Request) -> Any:
    return await delete_lab_asset(asset_id, request)


@legacy_router.get("/model-installations/{installation_id}/asset")
@legacy_router.get("/installations/{installation_id}/asset")
async def get_installation_asset_legacy(installation_id: str, request: Request) -> Any:
    return _service(request).get_asset(installation_id)


__all__ = [
    "LAB_KINDS",
    "SharedLabCandidate",
    "SharedLabComparisonCreateRequest",
    "SharedLabReviewRequest",
    "SharedLabDecisionRequest",
    "SharedLabAdoptionRequest",
    "LabComparisonCreate",
    "LabReviewPatch",
    "LabWinnerRequest",
    "LabAdoptionRequest",
    "ModelInstallationImportRequest",
    "ModelLabService",
    "router",
    "legacy_router",
]
