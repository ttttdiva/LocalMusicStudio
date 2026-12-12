"""FastAPI router for durable music-domain resources."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from .domain_models import (
    ArtifactResponse,
    CompositionCreate,
    CompositionResponse,
    LineageResponse,
    ModelInstallationCreate,
    ModelInstallationUpdate,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    RunEventResponse,
    RunResponse,
    RunSubmitRequest,
    SelectionCreate,
    SelectionResponse,
    TakeResponse,
    RuntimeProfileCreate,
    RuntimeProfileUpdate,
)
from .domain_service import RunService
from .domain_store import DomainStore
from .engine_contracts import ModelIdentity, ModelInstallation, RuntimeProfile
from .engine_registry import EngineRegistry
from .errors import CatalogConflictError, InvalidRequestError
from .lab import legacy_router as lab_legacy_router
from .lab import router as lab_router


router = APIRouter(prefix="/api")


def _store(request: Request) -> DomainStore:
    return request.app.state.domain_store


def _runs(request: Request) -> RunService:
    return request.app.state.run_service


def _registry(request: Request) -> EngineRegistry:
    return request.app.state.engine_registry


def _profile_busy(request: Request, profile_id: str) -> bool:
    """Return whether a subprocess profile has queued/native work."""

    runtime_manager = getattr(request.app.state, "runtime_manager", None)
    legacy_queue = getattr(request.app.state, "queue", None)
    if legacy_queue is not None:
        try:
            registration = getattr(legacy_queue, "_registration", None)
            if registration is not None and registration.runtime_profile.id == profile_id:
                if callable(getattr(legacy_queue, "has_nonterminal", None)) and legacy_queue.has_nonterminal():
                    return True
                if int(getattr(legacy_queue, "_subprocess_admissions", 0) or 0) > 0:
                    return True
        except Exception:
            return True
    queues = getattr(runtime_manager, "_queues", {}) if runtime_manager is not None else {}
    queue = queues.get(profile_id) if isinstance(queues, dict) else None
    if queue is not None and callable(getattr(queue, "has_nonterminal", None)):
        if queue.has_nonterminal():
            return True
    supervisors = getattr(runtime_manager, "_supervisors", {}) if runtime_manager is not None else {}
    supervisor = supervisors.get(profile_id) if isinstance(supervisors, dict) else None
    return supervisor is not None and supervisor.status.active_run_id is not None


@router.post("/projects", response_model=ProjectResponse, status_code=201)
async def create_project(payload: ProjectCreate, request: Request) -> dict:
    return _store(request).create_project(
        name=payload.name,
        description=payload.description,
    )


@router.get("/projects", response_model=list[ProjectResponse])
async def list_projects(
    request: Request,
    limit: int = Query(100, ge=1, le=1000),
) -> list[dict]:
    return _store(request).list_projects(limit=limit)


@router.get("/projects/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: str, request: Request) -> dict:
    return _store(request).get_project(project_id)


@router.patch("/projects/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    payload: ProjectUpdate,
    request: Request,
) -> dict:
    kwargs = {
        name: getattr(payload, name)
        for name in payload.model_fields_set
        if name in {"name", "description"}
    }
    return _store(request).update_project(project_id, **kwargs)


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict:
    _store(request).delete_project(project_id)
    return {"deleted": True, "id": project_id}


@router.post(
    "/projects/{project_id}/compositions",
    response_model=CompositionResponse,
    status_code=201,
)
async def create_composition(
    project_id: str,
    payload: CompositionCreate,
    request: Request,
) -> dict:
    return _store(request).create_composition_version(
        project_id,
        caption=payload.caption,
        lyrics=payload.lyrics,
        references=payload.references,
        creative_snapshot=payload.creative_snapshot,
    )


@router.get(
    "/projects/{project_id}/compositions",
    response_model=list[CompositionResponse],
)
async def list_compositions(project_id: str, request: Request) -> list[dict]:
    return _store(request).list_composition_versions(project_id)


@router.get("/compositions/{composition_id}", response_model=CompositionResponse)
async def get_composition(composition_id: str, request: Request) -> dict:
    return _store(request).get_composition_version(composition_id)


@router.post("/runs", response_model=RunResponse, status_code=202)
async def submit_run(payload: RunSubmitRequest, request: Request) -> dict:
    return await _runs(request).submit(payload)


@router.get("/runs", response_model=list[RunResponse])
async def list_runs(
    request: Request,
    limit: int = Query(100, ge=1, le=1000),
    project_id: str | None = None,
    engine_id: str | None = None,
    unassigned: bool = False,
) -> list[dict]:
    return _store(request).list_runs(
        limit=limit,
        project_id=project_id,
        engine_id=engine_id,
        unassigned=unassigned,
    )


@router.get("/runs/{run_id}", response_model=RunResponse)
async def get_run(run_id: str, request: Request) -> dict:
    return _store(request).get_run(run_id)


@router.get("/runs/{run_id}/events", response_model=list[RunEventResponse])
async def get_run_events(run_id: str, request: Request) -> list[dict]:
    return _store(request).list_run_events(run_id)


@router.post("/runs/{run_id}/cancel", response_model=RunResponse)
async def cancel_run(run_id: str, request: Request) -> dict:
    return _runs(request).cancel(run_id)

@router.post("/runs/{run_id}/retry", response_model=RunResponse, status_code=202)
async def retry_run(run_id: str, request: Request) -> dict:
    return await _runs(request).retry(run_id)


@router.get("/runs/{run_id}/takes", response_model=list[TakeResponse])
async def list_takes(run_id: str, request: Request) -> list[dict]:
    return _store(request).list_takes(run_id)


@router.post("/runs/{run_id}/selection", response_model=SelectionResponse)
async def select_take(
    run_id: str,
    payload: SelectionCreate,
    request: Request,
) -> dict:
    return _store(request).select_take(
        run_id,
        take_id=payload.take_id,
        artifact_id=payload.artifact_id,
        note=payload.note,
    )


@router.get("/runs/{run_id}/selection", response_model=SelectionResponse)
async def current_selection(run_id: str, request: Request) -> dict:
    return _store(request).get_current_selection(run_id)


@router.get("/runs/{run_id}/lineage", response_model=LineageResponse)
async def run_lineage(run_id: str, request: Request) -> dict:
    return _store(request).get_run_lineage(run_id)


@router.get("/artifacts/{artifact_id}", response_model=ArtifactResponse)
async def get_artifact(artifact_id: str, request: Request) -> dict:
    return _store(request).get_artifact(artifact_id)


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(artifact_id: str, request: Request) -> FileResponse:
    path, media_type = _store(request).resolve_artifact_file(artifact_id)
    return FileResponse(
        Path(path),
        media_type=media_type,
        filename=Path(path).name,
    )


# ---------------------------------------------------------------------------
# Catalog discovery and user-owned configuration
# ---------------------------------------------------------------------------
@router.get("/engines/{engine_id}/tasks")
async def list_engine_tasks(engine_id: str, request: Request) -> dict:
    return {
        "engine_id": engine_id,
        "tasks": [task.model_dump(mode="json") for task in _registry(request).tasks(engine_id)],
    }


@router.get("/model-installations", response_model=list[ModelInstallation])
@router.get("/installations", response_model=list[ModelInstallation])
async def list_model_installations(
    request: Request,
    engine_id: str | None = None,
    enabled: bool | None = None,
    usable: bool | None = None,
) -> list[ModelInstallation]:
    if engine_id is not None:
        _registry(request).get(engine_id)
    return _registry(request).list_installations(
        engine_id,
        enabled=enabled,
        usable=usable,
    )


@router.get("/engines/{engine_id}/installations", response_model=list[ModelInstallation])
async def list_engine_installations(
    engine_id: str,
    request: Request,
    enabled: bool | None = None,
    usable: bool | None = None,
) -> list[ModelInstallation]:
    return await list_model_installations(
        request,
        engine_id=engine_id,
        enabled=enabled,
        usable=usable,
    )


@router.get("/model-installations/{installation_id}", response_model=ModelInstallation)
@router.get("/installations/{installation_id}", response_model=ModelInstallation)
async def get_model_installation(installation_id: str, request: Request) -> ModelInstallation:
    registry = _registry(request)
    if registry.catalog_store is not None:
        return ModelInstallation.model_validate(
            registry.catalog_store.get_model_installation(installation_id)
        )
    for item in registry.list_installations():
        if item.id == installation_id:
            return item
    from .errors import ModelInstallationNotFoundError

    raise ModelInstallationNotFoundError(details={"installation_id": installation_id})


@router.get("/engines/{engine_id}/installations/{installation_id}", response_model=ModelInstallation)
async def get_engine_installation(
    engine_id: str,
    installation_id: str,
    request: Request,
) -> ModelInstallation:
    return _registry(request).get_installation(engine_id, installation_id)


@router.post("/model-installations", response_model=ModelInstallation, status_code=201)
@router.post("/installations", response_model=ModelInstallation, status_code=201)
async def create_model_installation(
    payload: ModelInstallationCreate,
    request: Request,
) -> ModelInstallation:
    engine_id = payload.engine_id
    if not engine_id:
        raise InvalidRequestError("engine_id is required")
    _registry(request).get(engine_id)
    identity = payload.identity or ModelIdentity(model_id=str(payload.model_id))
    if identity.observed_revision is not None:
        raise InvalidRequestError(
            "Observed revisions may only be written by a trusted runtime marker or load.",
            details={"installation_id": payload.id},
        )
    installation = ModelInstallation(
        id=payload.id,
        engine_id=engine_id,
        source=payload.source,
        location=payload.location,
        identity=ModelIdentity(
            model_id=str(payload.model_id or identity.model_id),
            pinned_revision=payload.pinned_revision or identity.pinned_revision,
        ),
        enabled=payload.enabled,
        usable=payload.usable,
        is_default=payload.is_default,
    )
    return ModelInstallation.model_validate(
        _registry(request).catalog_store.create_model_installation(installation)
    )


@router.post("/engines/{engine_id}/installations", response_model=ModelInstallation, status_code=201)
async def create_engine_installation(
    engine_id: str,
    payload: ModelInstallationCreate,
    request: Request,
) -> ModelInstallation:
    if payload.engine_id is not None and payload.engine_id != engine_id:
        raise InvalidRequestError("engine_id does not match path")
    return await create_model_installation(
        payload.model_copy(update={"engine_id": engine_id}), request
    )


@router.patch("/model-installations/{installation_id}", response_model=ModelInstallation)
@router.put("/model-installations/{installation_id}", response_model=ModelInstallation)
@router.patch("/installations/{installation_id}", response_model=ModelInstallation)
@router.put("/installations/{installation_id}", response_model=ModelInstallation)
async def update_model_installation(
    installation_id: str,
    payload: ModelInstallationUpdate,
    request: Request,
) -> ModelInstallation:
    values = {
        name: getattr(payload, name)
        for name in payload.model_fields_set
        if name in {"model_id", "source", "location", "pinned_revision", "enabled", "usable", "is_default"}
        and (getattr(payload, name) is not None or name in {"location", "pinned_revision"})
    }
    return ModelInstallation.model_validate(
        _registry(request).catalog_store.update_model_installation(
            installation_id,
            **values,
        )
    )


@router.patch("/engines/{engine_id}/installations/{installation_id}", response_model=ModelInstallation)
@router.put("/engines/{engine_id}/installations/{installation_id}", response_model=ModelInstallation)
async def update_engine_installation(
    engine_id: str,
    installation_id: str,
    payload: ModelInstallationUpdate,
    request: Request,
) -> ModelInstallation:
    installation = _registry(request).get_installation(engine_id, installation_id)
    updated = await update_model_installation(installation_id, payload, request)
    return updated


@router.delete("/model-installations/{installation_id}")
@router.delete("/installations/{installation_id}")
async def delete_model_installation(installation_id: str, request: Request) -> dict:
    _registry(request).catalog_store.delete_model_installation(installation_id)
    return {"deleted": True, "id": installation_id}


@router.delete("/engines/{engine_id}/installations/{installation_id}")
async def delete_engine_installation(engine_id: str, installation_id: str, request: Request) -> dict:
    _registry(request).get_installation(engine_id, installation_id)
    return await delete_model_installation(installation_id, request)


@router.get("/runtime-profiles", response_model=list[RuntimeProfile])
@router.get("/profiles", response_model=list[RuntimeProfile])
async def list_runtime_profiles(
    request: Request,
    engine_id: str | None = None,
    enabled: bool | None = None,
) -> list[RuntimeProfile]:
    if engine_id is not None:
        _registry(request).get(engine_id)
    return _registry(request).list_profiles(engine_id, enabled=enabled)


@router.get("/engines/{engine_id}/runtime-profiles", response_model=list[RuntimeProfile])
async def list_engine_runtime_profiles(
    engine_id: str,
    request: Request,
    enabled: bool | None = None,
) -> list[RuntimeProfile]:
    return await list_runtime_profiles(request, engine_id=engine_id, enabled=enabled)


@router.get("/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
@router.get("/profiles/{profile_id}", response_model=RuntimeProfile)
async def get_runtime_profile(profile_id: str, request: Request) -> RuntimeProfile:
    registry = _registry(request)
    if registry.catalog_store is not None:
        return RuntimeProfile.model_validate(
            registry.catalog_store.get_runtime_profile(profile_id)
        )
    for item in registry.list_profiles():
        if item.id == profile_id:
            return item
    from .errors import RuntimeProfileNotFoundError

    raise RuntimeProfileNotFoundError(details={"runtime_profile_id": profile_id})


@router.get("/engines/{engine_id}/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
async def get_engine_runtime_profile(
    engine_id: str,
    profile_id: str,
    request: Request,
) -> RuntimeProfile:
    return _registry(request).get_profile(engine_id, profile_id)


@router.post("/runtime-profiles", response_model=RuntimeProfile, status_code=201)
@router.post("/profiles", response_model=RuntimeProfile, status_code=201)
async def create_runtime_profile(
    payload: RuntimeProfileCreate,
    request: Request,
) -> RuntimeProfile:
    engine_id = payload.engine_id
    if not engine_id:
        raise InvalidRequestError("engine_id is required")
    _registry(request).get(engine_id)
    profile = RuntimeProfile(
        id=payload.id,
        engine_id=engine_id,
        adapter_id=payload.adapter_id,
        device_family=payload.device_family,
        device=payload.device,
        dtype=payload.dtype,
        memory_mode=payload.memory_mode,
        execution_mode=payload.execution_mode,
        runtime_kind=payload.runtime_kind,
        environment=payload.environment,
        python_executable=payload.python_executable,
        resource_class=payload.resource_class,
        max_concurrency=payload.max_concurrency,
        reserved_vram_gb=payload.reserved_vram_gb,
        vram_headroom_gb=payload.vram_headroom_gb,
        exclusive_device=payload.exclusive_device,
        capabilities=payload.capabilities,
        enabled=payload.enabled,
        is_default=payload.is_default,
    )
    return RuntimeProfile.model_validate(
        _registry(request).catalog_store.create_runtime_profile(profile)
    )


@router.post("/engines/{engine_id}/runtime-profiles", response_model=RuntimeProfile, status_code=201)
async def create_engine_runtime_profile(
    engine_id: str,
    payload: RuntimeProfileCreate,
    request: Request,
) -> RuntimeProfile:
    if payload.engine_id is not None and payload.engine_id != engine_id:
        raise InvalidRequestError("engine_id does not match path")
    return await create_runtime_profile(
        payload.model_copy(update={"engine_id": engine_id}), request
    )


@router.patch("/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
@router.put("/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
@router.patch("/profiles/{profile_id}", response_model=RuntimeProfile)
@router.put("/profiles/{profile_id}", response_model=RuntimeProfile)
async def update_runtime_profile(
    profile_id: str,
    payload: RuntimeProfileUpdate,
    request: Request,
) -> RuntimeProfile:
    if _profile_busy(request, profile_id):
        raise CatalogConflictError(
            "Runtime profile cannot be edited while a run is queued or active.",
            details={"runtime_profile_id": profile_id, "action": "wait_for_run"},
        )
    values = {
        name: getattr(payload, name)
        for name in payload.model_fields_set
        if name in {
            "adapter_id", "device_family", "device", "dtype", "memory_mode",
            "execution_mode", "runtime_kind", "environment", "python_executable",
            "resource_class", "max_concurrency", "reserved_vram_gb",
            "vram_headroom_gb", "exclusive_device", "capabilities", "enabled",
            "is_default",
        }
        and getattr(payload, name) is not None
    }
    return RuntimeProfile.model_validate(
        _registry(request).catalog_store.update_runtime_profile(profile_id, **values)
    )


@router.patch("/engines/{engine_id}/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
@router.put("/engines/{engine_id}/runtime-profiles/{profile_id}", response_model=RuntimeProfile)
async def update_engine_runtime_profile(
    engine_id: str,
    profile_id: str,
    payload: RuntimeProfileUpdate,
    request: Request,
) -> RuntimeProfile:
    _registry(request).get_profile(engine_id, profile_id)
    return await update_runtime_profile(profile_id, payload, request)


@router.delete("/runtime-profiles/{profile_id}")
@router.delete("/profiles/{profile_id}")
async def delete_runtime_profile(profile_id: str, request: Request) -> dict:
    if _profile_busy(request, profile_id):
        raise CatalogConflictError(
            "Runtime profile cannot be deleted while a run is queued or active.",
            details={"runtime_profile_id": profile_id, "action": "wait_for_run"},
        )
    _registry(request).catalog_store.delete_runtime_profile(profile_id)
    return {"deleted": True, "id": profile_id}


@router.delete("/engines/{engine_id}/runtime-profiles/{profile_id}")
async def delete_engine_runtime_profile(engine_id: str, profile_id: str, request: Request) -> dict:
    _registry(request).get_profile(engine_id, profile_id)
    return await delete_runtime_profile(profile_id, request)


# The Model Lab router is nested under ``/api/lab`` and shares this module's
# local-trust/error middleware through the parent FastAPI application. Keeping
# the include here avoids a second application wiring point and preserves the
# legacy domain router import used by embedders/tests.
router.include_router(lab_router)
router.include_router(lab_legacy_router)


__all__ = ["router"]
