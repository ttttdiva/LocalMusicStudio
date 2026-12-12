"""FastAPI application for the local MiniMax Music 3 WebUI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import (
    AppSettings,
    BACKEND_NAME,
    BACKEND_VERSION,
    ENGINE_ID,
    MODEL_ID,
    MODEL_REVISION,
    PREVIEW_DURATION,
    ModelSource,
    default_hf_cache_dir,
    normalize_history_retention,
)
from .domain_api import router as domain_router
from .domain_service import RunService
from .domain_store import DomainStore
from .engine_contracts import (
    EngineCapabilitiesResponse,
    EngineDiscoveryResponse,
    ModelInstallation,
    RuntimeProfile,
)
from .engine_registry import EngineRegistry, get_engine_registry
from .errors import (
    BackendError,
    InvalidRequestError,
    QueueBusyError,
    SettingsChangeBlockedError,
    classify_exception,
)
from .history import HistoryStore
from .logging_setup import configure_logging, get_logger
from .queue import GenerationQueue
from .runtime_api import (
    RuntimeManager,
    router as runtime_router,
    runtime_alias_router,
)
from .schemas import (
    ErrorResponse,
    GenerateRequest,
    JobResponse,
    JobType,
    MemoryMode,
    ModelLoadRequest,
    ModelState,
    SettingsResponse,
    validate_cuda_device,
)
from .settings_diff import SettingsDiff, compute_settings_diff
from .settings_store import save_settings

class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None = None
    model_path: str | None = None
    model_source: ModelSource | None = None
    hf_cache_path: str | None = None
    output_dir: str | None = None
    log_dir: str | None = None
    frontend_dist: str | None = None
    history_retention: str | None = None
    device: str | None = None
    dtype: Literal["bfloat16", "float16"] | None = None
    memory_mode: MemoryMode | None = None
    host: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)

    @field_validator("model_path", "hf_cache_path", mode="before")
    @classmethod
    def allow_clearable_paths(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("path must be a string")
        return value

    @field_validator("history_retention")
    @classmethod
    def validate_retention(cls, value: str | None) -> str | None:
        return normalize_history_retention(value) if value is not None else None

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str | None) -> str | None:
        return validate_cuda_device(value) if value is not None else None


class _LightweightManager:
    """ML-free compatibility facade used by the production control plane.

    The API module is imported by uvicorn and by runtime workers.  It must be
    safe to import on hosts that intentionally do not have torch/Diffusers
    installed.  A real ``ModelManager`` is still accepted through the
    explicit ``manager=`` injection used by tests and embedders; production
    generation is routed through the isolated runtime worker instead.
    """

    pipe = None
    backend = None

    def __init__(self, settings: AppSettings) -> None:
        self.model_id = settings.model_id
        self.model_path = str(settings.model_path)
        self.hf_cache_path = settings.hf_cache_dir
        self.device = settings.device
        self.dtype = settings.dtype
        self.memory_mode = MemoryMode(settings.memory_mode)
        self.model_source = ModelSource(settings.model_source)
        self.state = ModelState.NOT_DOWNLOADED.value
        self.error: dict[str, Any] | None = None
        self.model_observed_revision: str | None = None
        self.download_progress: dict[str, Any] = {
            "state": "idle",
            "destination": self.model_path,
            "cache_dir": self.hf_cache_path,
            "model_id": self.model_id,
            "revision": None,
            "message": None,
            "error": None,
            "progress": None,
        }

    def preflight(self, device: str | None = None) -> dict[str, Any]:
        # Do not import or probe torch here.  The child worker owns ML
        # dependency diagnostics and reports them through runtime status.
        return {
            "cuda_available": None,
            "gpu_name": None,
            "torch_version": None,
            "runtime_managed": True,
            "reason": "ML diagnostics are owned by the isolated runtime worker.",
            "device": device or self.device,
        }

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "model_source": self.model_source.value,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": self.memory_mode.value,
            "requested_memory_mode": self.memory_mode.value,
            "gpu": self.preflight(self.device),
            "backend": {"loaded": False, "runtime_managed": True},
        }

    async def load(self, **_kwargs: Any) -> dict[str, Any]:
        raise InvalidRequestError(
            "The production app loads models through its isolated runtime worker.",
            details={"action": "select_runtime_profile"},
        )

    async def unload(self) -> dict[str, Any]:
        raise InvalidRequestError(
            "The production app unloads models through its isolated runtime worker.",
            details={"action": "select_runtime_profile"},
        )

    async def download(
        self,
        *,
        local_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        revision: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Download/validate the model snapshot without importing ML stacks.

        Hugging Face download and snapshot-marker validation are control-plane
        safe; Torch/Diffusers remain worker-only.  This preserves the legacy
        setup endpoint while keeping model execution isolated.
        """

        from .config import MODEL_REVISION, default_hf_cache_dir, default_model_path
        from .model_download import (
            download_snapshot,
            validate_downloaded_snapshot,
            write_installation_marker,
        )

        destination = Path(local_dir or self.model_path or default_model_path()).expanduser().resolve()
        cache = Path(cache_dir or self.hf_cache_path or default_hf_cache_dir()).expanduser().resolve()
        selected_revision = str(revision or MODEL_REVISION)
        self.download_progress.update(
            {
                "state": "downloading",
                "destination": str(destination),
                "cache_dir": str(cache),
                "model_id": self.model_id,
                "revision": selected_revision,
                "message": "Downloading MiniMax Music 3 snapshot",
                "error": None,
            }
        )
        self.state = ModelState.DOWNLOADING.value
        self.error = None
        try:
            await asyncio.to_thread(
                download_snapshot,
                local_dir=destination,
                cache_dir=cache,
                revision=selected_revision,
            )
            ok, issues = validate_downloaded_snapshot(destination)
            if not ok:
                raise InvalidRequestError(
                    "The downloaded model snapshot is incomplete.",
                    details={"path": str(destination), "issues": issues},
                )
            if self.model_id == MODEL_ID:
                write_installation_marker(
                    destination,
                    model_id=self.model_id,
                    revision=selected_revision,
                )
            self.model_path = str(destination)
            self.model_observed_revision = (
                selected_revision if self.model_id == MODEL_ID else None
            )
            self.state = ModelState.DOWNLOADED.value
            self.download_progress.update(
                {"state": "completed", "message": "Download completed", "progress": 1.0}
            )
            return self.download_status()
        except Exception as exc:
            self.state = ModelState.ERROR.value
            self.error = {"code": getattr(exc, "code", "model_download_failed"), "message": str(exc)}
            self.download_progress.update(
                {"state": "failed", "message": str(exc), "error": self.error}
            )
            raise

    def download_status(self) -> dict[str, Any]:
        return dict(self.download_progress)

    def refresh_installation_identity(self) -> None:
        return None


def _settings_response(
    settings: AppSettings,
    *,
    diff: SettingsDiff | None = None,
) -> SettingsResponse:
    return SettingsResponse(
        model_id=settings.model_id,
        model_path=settings.model_path,
        model_source=settings.model_source,
        hf_cache_path=settings.hf_cache_dir,
        output_dir=str(settings.output_dir),
        log_dir=str(settings.log_dir),
        frontend_dist=str(settings.frontend_dist) if settings.frontend_dist else None,
        history_retention=settings.history_retention,
        restart_required=diff.restart_required if diff else False,
        model_reload_required=diff.model_reload_required if diff else False,
        changed_fields=list(diff.changed_fields) if diff else [],
        restart_required_fields=list(diff.restart_required_fields) if diff else [],
        model_reload_required_fields=list(diff.model_reload_required_fields) if diff else [],
        device=settings.device,
        dtype=settings.dtype,
        memory_mode=settings.memory_mode,
        host=settings.host,
        port=settings.port,
    )


def _error_payload(error: BackendError, request_id: str | None = None) -> JSONResponse:
    payload = ErrorResponse(code=error.code, message=error.message, details=error.details, request_id=request_id)
    return JSONResponse(status_code=error.status_code, content=payload.model_dump())


def _resolve_load_request(settings: AppSettings, request: ModelLoadRequest | None) -> dict[str, Any]:
    payload = request or ModelLoadRequest()
    fields = payload.model_fields_set
    model_source = (
        payload.model_source.value
        if "model_source" in fields and payload.model_source is not None
        else settings.model_source
    )
    model_id = payload.model_id if "model_id" in fields and payload.model_id is not None else settings.model_id
    if "hf_cache_path" in fields:
        if payload.hf_cache_path is None:
            hf_cache_path = str(default_hf_cache_dir())
        elif payload.hf_cache_path == "":
            hf_cache_path = str(default_hf_cache_dir())
        else:
            hf_cache_path = payload.hf_cache_path
    else:
        hf_cache_path = settings.hf_cache_dir
    local_path: str | None = None
    if model_source == ModelSource.LOCAL.value:
        if "local_path" in fields:
            if payload.local_path is None or payload.local_path == "":
                local_path = None
            else:
                local_path = payload.local_path
        else:
            local_path = settings.model_path
    device = payload.device if "device" in fields and payload.device is not None else settings.device
    dtype = payload.dtype if "dtype" in fields and payload.dtype is not None else settings.dtype
    memory_mode = (
        payload.memory_mode
        if "memory_mode" in fields and payload.memory_mode is not None
        else MemoryMode(settings.memory_mode)
    )
    return {
        "model_id": model_id,
        "model_source": model_source,
        "local_path": local_path,
        "hf_cache_path": hf_cache_path,
        "device": device,
        "dtype": dtype,
        "memory_mode": memory_mode,
    }


def _default_runtime_worker_factory(
    settings: AppSettings,
    staging_root: Path,
) -> Any:
    """Return a lazy production worker factory without importing ML modules."""

    def factory(profile: RuntimeProfile) -> Any:
        # ``runtime_workers`` is intentionally lightweight; its child module
        # import happens only in the spawned process selected by the factory.
        from .runtime_workers import default_runtime_worker_factory

        # The legacy settings model_path belongs only to the MiniMax
        # compatibility facade.  Passing it to another engine would make an
        # ACE worker attempt to load MiniMax weights.  ACE installations carry
        # their own immutable component locations and the ACE factory resolves
        # those from the selected catalog snapshot instead.
        kwargs: dict[str, Any] = {"staging_root": staging_root}
        if profile.engine_id == ENGINE_ID:
            kwargs["model_path"] = settings.model_path
        return default_runtime_worker_factory(profile, **kwargs)

    return factory


def _compatibility_state(runtime_state: str, *, loaded: bool = False) -> str:
    """Translate runtime supervisor states to the legacy ModelState values."""

    state = str(runtime_state or "stopped")
    if state in {"loading", "starting"}:
        return ModelState.LOADING.value
    if state in {"unloading"}:
        return ModelState.UNLOADING.value
    if state in {"executing", "busy", "cancelling"}:
        return ModelState.GENERATING.value
    if state in {"ready_loaded"} or loaded:
        return ModelState.READY.value
    if state in {"ready_unloaded", "ready"}:
        return ModelState.DOWNLOADED.value
    if state in {"crashed", "error", "unavailable"}:
        return ModelState.ERROR.value
    return ModelState.NOT_DOWNLOADED.value


def create_app(
    settings: AppSettings | None = None,
    *,
    manager: Any | None = None,
    history: HistoryStore | None = None,
    queue: GenerationQueue | None = None,
    engine_registry: EngineRegistry | None = None,
    domain_store: DomainStore | None = None,
    runtime_worker_factory: Any | None = None,
) -> FastAPI:
    settings = settings or AppSettings.from_sources()
    manager_was_injected = manager is not None
    # ``get_engine_registry`` is a process-wide code-owned template.  Each
    # FastAPI app needs its own attached durable catalog so creating a second
    # app cannot redirect the first app's installations/profiles to another
    # SQLite database.  An explicitly supplied registry is cloned for the
    # same isolation while preserving its executable registrations.
    engine_registry = (engine_registry or get_engine_registry()).clone()
    if manager is None:
        # Keep the control plane importable/runnable without optional ML
        # dependencies.  ``ModelManager`` is imported only for explicit
        # manager injection (tests/embedding) or by callers that construct it
        # directly from ``backend.model_manager``.
        manager = _LightweightManager(settings)
    history = history or HistoryStore(
        settings.output_dir,
        history_retention=settings.history_retention,
    )
    state_dir = (
        Path(settings.state_dir).expanduser()
        if settings.state_dir is not None
        else Path(settings.output_dir).expanduser().resolve().parent / "data"
    )
    if domain_store is None:
        domain_store = DomainStore(
            state_dir / "localmusicstudio.sqlite3"
        )
    else:
        # An injected store is authoritative for tests/embedding.  Keep W3
        # staging beside that database rather than accidentally using another
        # app's configured state directory.
        state_dir = Path(domain_store.db_path).expanduser().resolve().parent
    if runtime_worker_factory is None and not manager_was_injected:
        runtime_worker_factory = _default_runtime_worker_factory(
            settings,
            state_dir / "staging",
        )
    # Process-isolated workers are opt-in per runtime profile.  Constructing
    # the manager is cheap and starts no subprocess; the legacy MiniMax queue
    # therefore retains its existing lifecycle unless a W3 profile is chosen.
    runtime_manager = RuntimeManager(
        domain_store=domain_store,
        history_store=history,
        staging_root=state_dir / "staging",
        adapter_asset_root=(
            settings.model_asset_root
            if settings.model_asset_root is not None
            else state_dir / "model-assets"
        ),
        worker_factory=runtime_worker_factory,
    )
    # Bind user-owned catalog rows after migrations and before any queue or
    # request service resolves defaults. Bootstrap is idempotent and leaves a
    # tombstone when a default is intentionally deleted.
    engine_registry.attach_catalog_store(domain_store)
    if queue is None:
        queue = GenerationQueue(
            manager,
            history,
            engine_registry=engine_registry,
            persistence=domain_store,
        )
    else:
        bind_registry = getattr(queue, "attach_engine_registry", None)
        if callable(bind_registry):
            bind_registry(engine_registry)
        attach_persistence = getattr(queue, "attach_persistence", None)
        if callable(attach_persistence):
            attach_persistence(domain_store)
    attach_runtime_manager = getattr(queue, "attach_runtime_manager", None)
    if callable(attach_runtime_manager):
        attach_runtime_manager(
            runtime_manager,
            legacy_subprocess=not manager_was_injected,
        )
    attach_resource_scheduler = getattr(queue, "attach_resource_scheduler", None)
    if callable(attach_resource_scheduler):
        attach_resource_scheduler(runtime_manager.scheduler)
    run_service = RunService(
        registry=engine_registry,
        queue=queue,
        store=domain_store,
    )

    def _stable_catalog_context() -> tuple[Any, Any]:
        """Return the stable compatibility installation/profile rows."""

        registration = engine_registry.default_registration()
        try:
            installation = engine_registry.get_installation(
                registration.definition.id,
                registration.installation.id,
            )
            profile = engine_registry.get_profile(
                registration.definition.id,
                registration.runtime_profile.id,
            )
        except Exception:
            # Catalog bootstrap normally guarantees these rows.  Falling back
            # to the code-owned registration keeps health/status usable while
            # a damaged database is reported by the normal API error path.
            installation = registration.installation
            profile = registration.runtime_profile
        return installation, profile

    def _legacy_worker_enabled() -> bool:
        _installation, profile = _stable_catalog_context()
        return bool(
            not manager_was_injected
            and profile.execution_mode == "subprocess"
            and runtime_worker_factory is not None
        )

    def _legacy_runtime_status() -> dict[str, Any]:
        installation, profile = _stable_catalog_context()
        try:
            payload = runtime_manager.status(profile.id)
        except Exception as exc:
            # ``status`` is a compatibility read endpoint.  A missing worker
            # environment or unavailable CUDA runtime should be represented
            # as a normal legacy ``error`` state rather than turning a status
            # poll into a 5xx response.
            payload = {
                "status": {
                    "state": "unavailable",
                    "reason": "isolated runtime is unavailable",
                    "last_error": {
                        "code": getattr(exc, "code", "runtime_worker_unavailable"),
                        "message": str(exc),
                    },
                }
            }
        raw_status = payload.get("status") if isinstance(payload, dict) else None
        status = dict(raw_status) if isinstance(raw_status, dict) else {}
        state = str(
            status.get("lifecycle_state")
            or status.get("runtime_state")
            or status.get("state")
            or payload.get("state")
            or "stopped"
        )
        loaded_profiles = getattr(runtime_manager, "_loaded", set())
        loaded = state in {"ready_loaded", "executing", "busy", "cancelling"} or (
            isinstance(loaded_profiles, (set, frozenset, list, tuple))
            and profile.id in loaded_profiles
        )
        identity = status.get("runtime_identity")
        identity = identity if isinstance(identity, dict) else {}
        model_id = str(
            identity.get("model_id")
            or status.get("model_id")
            or getattr(installation, "model_id", None)
            or settings.model_id
        )
        model_source = str(
            status.get("model_source")
            or getattr(installation, "source", None)
            or settings.model_source
        )
        model_path = status.get("model_path") or getattr(installation, "location", None)
        if model_path is None and model_source == ModelSource.LOCAL.value:
            model_path = settings.model_path
        pinned_revision = (
            identity.get("pinned_revision")
            or getattr(installation, "pinned_revision", None)
        )
        observed_revision = (
            identity.get("observed_revision")
            or getattr(installation, "observed_revision", None)
        )
        effective_compute = status.get("effective_compute")
        effective_compute = effective_compute if isinstance(effective_compute, dict) else {}
        device = str(
            effective_compute.get("device")
            or status.get("device")
            or identity.get("device")
            or identity.get("preflight_selected_device")
            or profile.device
        )
        dtype = str(
            effective_compute.get("dtype")
            or status.get("dtype")
            or identity.get("dtype")
            or profile.dtype
        )
        requested_memory_mode = str(
            effective_compute.get("requested_memory_mode")
            or status.get("requested_memory_mode")
            or identity.get("requested_memory_mode")
            or profile.memory_mode
        )
        memory_mode = str(
            effective_compute.get("memory_mode")
            or status.get("memory_mode")
            or identity.get("effective_memory_mode")
            or profile.memory_mode
        )
        gpu = status.get("gpu")
        if not isinstance(gpu, dict):
            gpu = {}
        if not gpu:
            # MiniMax worker diagnostics are carried in runtime_identity to
            # keep WorkerStatus engine-neutral.  Project the bounded preflight
            # values into the legacy GPU object without importing torch.
            for key, value in identity.items():
                if key.startswith("preflight_"):
                    gpu[key[len("preflight_") :]] = value
            if "selected_device" in gpu and "device" not in gpu:
                gpu["device"] = gpu["selected_device"]
        compatibility = {
            "state": _compatibility_state(state, loaded=loaded),
            "model_id": model_id,
            "model_path": model_path,
            "model_source": model_source,
            "model_revision": pinned_revision,
            "model_observed_revision": observed_revision,
            "device": device,
            "dtype": dtype,
            "memory_mode": memory_mode,
            "requested_memory_mode": requested_memory_mode,
            "cuda_available": gpu.get("cuda_available"),
            "gpu_name": gpu.get("gpu_name"),
            "torch_version": gpu.get("torch_version"),
            "gpu": gpu,
            "backend": {
                "loaded": loaded,
                "runtime_managed": True,
                "profile_id": profile.id,
                "runtime_kind": profile.runtime_kind,
                "worker": status,
            },
        }
        return compatibility

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger = configure_logging(settings.log_dir)
        logger.info("app startup backend=%s version=%s", BACKEND_NAME, BACKEND_VERSION)
        recovered = domain_store.recover_v1_history(history)
        history.set_retention(settings.history_retention)
        interrupted = domain_store.reconcile_interrupted_runs()
        runtime_manager.cleanup_stale_staging()
        logger.info(
            "domain recovery imported_v1=%d interrupted=%d database=%s",
            recovered,
            interrupted,
            domain_store.db_path,
        )
        if manager_was_injected:
            # Explicit manager injection is the compatibility/test path and
            # retains its historical preflight diagnostics.  The production
            # app intentionally does not import/probe torch here; the worker
            # owns ML environment checks.
            try:
                info = manager.preflight()
                logger.info(
                    "environment cuda_available=%s gpu=%s torch=%s",
                    info.get("cuda_available"),
                    info.get("gpu_name"),
                    info.get("torch_version"),
                )
            except Exception:
                logger.exception("environment preflight failed")
        try:
            yield
        finally:
            await runtime_manager.aclose()
            await queue.close()
            log_root = str(Path(settings.log_dir).expanduser().resolve())
            logger = get_logger()
            for handler in list(logger.handlers):
                handler_path = getattr(handler, "_minimax_path", "")
                if handler_path and str(handler_path).startswith(log_root):
                    logger.removeHandler(handler)
                    handler.close()

    api = FastAPI(title="MiniMax Music 3", version=BACKEND_VERSION, lifespan=lifespan)
    api.state.settings = settings
    api.state.manager = manager
    api.state.history = history
    api.state.queue = queue
    api.state.engine_registry = engine_registry
    api.state.domain_store = domain_store
    api.state.runtime_manager = runtime_manager
    api.state.runtime_lifecycle_lock = asyncio.Lock()
    api.state.run_service = run_service
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1", "http://localhost"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    from .audio_edit.api import router as audio_router
    from .audio_edit.workspace import AudioWorkspace
    api.state.audio_workspace = AudioWorkspace(domain_store, history, state_dir)
    history.retention_guard = api.state.audio_workspace.is_protected
    api.include_router(audio_router)
    from .composition.api import router as composition_router
    api.include_router(composition_router)
    from .acemusic_flash.api import router as acemusic_router
    api.include_router(acemusic_router)
    api.include_router(domain_router)
    api.include_router(runtime_router)
    api.include_router(runtime_alias_router)

    @api.exception_handler(BackendError)
    async def backend_error_handler(request: Request, exc: BackendError) -> JSONResponse:
        get_logger().error(
            "request failed path=%s code=%s message=%s",
            request.url.path,
            exc.code,
            exc.message,
            exc_info=exc.cause,
        )
        return _error_payload(exc, request.headers.get("x-request-id"))

    @api.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(error.get("loc", ())),
                "type": error.get("type", "value_error"),
                "msg": error.get("msg", "Invalid value"),
            }
            for error in exc.errors()
        ]
        payload = ErrorResponse(
            code="validation_error",
            message="The request is invalid.",
            details={"errors": safe_errors},
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @api.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        get_logger().exception("unhandled request failure path=%s", request.url.path)
        return _error_payload(classify_exception(exc), request.headers.get("x-request-id"))

    @api.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": "minimax-music3", "backend": BACKEND_NAME, "version": BACKEND_VERSION}

    @api.get("/api/system")
    async def system() -> dict[str, Any]:
        if manager_was_injected:
            diagnostics = manager.preflight()
        else:
            # Runtime diagnostics belong to the worker environment.  Avoid a
            # control-plane torch import/preflight on the default app.
            diagnostics = {
                "cuda_available": None,
                "gpu_name": None,
                "torch_version": None,
                "runtime_managed": True,
            }
            if _legacy_worker_enabled():
                runtime = _legacy_runtime_status()
                diagnostics["runtime"] = runtime
                diagnostics["cuda_available"] = runtime.get("cuda_available")
                diagnostics["gpu_name"] = runtime.get("gpu_name")
                diagnostics["torch_version"] = runtime.get("torch_version")
        return {"backend": BACKEND_NAME, "version": BACKEND_VERSION, **diagnostics}

    @api.get(
        "/api/engines",
        response_model=EngineDiscoveryResponse,
    )
    async def engines() -> EngineDiscoveryResponse:
        runtime_state = (
            _legacy_runtime_status()
            if _legacy_worker_enabled()
            else manager.status()
        )
        return engine_registry.discovery(runtime_state=runtime_state)

    @api.get(
        "/api/engines/{engine_id}/capabilities",
        response_model=EngineCapabilitiesResponse,
    )
    async def engine_capabilities(
        engine_id: str,
        runtime_profile_id: str | None = None,
    ) -> EngineCapabilitiesResponse:
        return engine_registry.capabilities(
            engine_id,
            runtime_profile_id=runtime_profile_id,
        )

    @api.get("/api/model/status")
    async def model_status() -> dict[str, Any]:
        if _legacy_worker_enabled():
            return _legacy_runtime_status()
        return manager.status()

    @api.post("/api/model/load")
    async def model_load(request: ModelLoadRequest | None = Body(default=None)) -> dict[str, Any]:
        resolved = _resolve_load_request(settings, request)
        compatibility_registration = engine_registry.default_registration()
        # Legacy model lifecycle has no installation/profile fields.  It is
        # therefore bound to the stable compatibility records and must fail
        # closed if a user deleted or disabled either one; a load must never
        # recreate a tombstoned row behind their back.
        stable_installation = engine_registry.get_installation(
            compatibility_registration.definition.id,
            compatibility_registration.installation.id,
        )
        stable_profile = engine_registry.get_profile(
            compatibility_registration.definition.id,
            compatibility_registration.runtime_profile.id,
        )
        if not stable_installation.enabled or not stable_installation.usable:
            raise InvalidRequestError(
                "The stable model installation is disabled or unusable.",
                details={"installation_id": stable_installation.id},
            )
        if not stable_profile.enabled:
            raise InvalidRequestError(
                "The stable runtime profile is disabled.",
                details={"runtime_profile_id": stable_profile.id},
            )
        lifecycle_reserved = False
        reserve_lifecycle = getattr(queue, "reserve_unload", None)
        release_lifecycle = getattr(queue, "release_unload", None)
        if callable(reserve_lifecycle):
            reserve_lifecycle()
            lifecycle_reserved = True
        if _legacy_worker_enabled():
            # Keep the legacy request shape while delegating lifecycle to the
            # same stable MiniMax worker used by generic runs.  Engine/model
            # fields live under the typed ``config`` object so the worker
            # protocol remains closed-world at the command level.
            load_payload = {
                "engine_id": stable_profile.engine_id,
                "runtime_profile": stable_profile.model_dump(mode="json"),
                "installation": stable_installation.model_dump(mode="json"),
                "config": {
                    "model_id": str(resolved["model_id"]),
                    "model_source": str(resolved["model_source"]),
                    "local_path": resolved.get("local_path"),
                    "hf_cache_path": resolved.get("hf_cache_path"),
                    "device": str(resolved["device"]),
                    "dtype": str(resolved["dtype"]),
                    "memory_mode": (
                        resolved["memory_mode"].value
                        if isinstance(resolved["memory_mode"], MemoryMode)
                        else str(resolved["memory_mode"])
                    ),
                },
            }
            try:
                runtime_manager.load(stable_profile.id, load_payload)
                # The worker is the trusted lifecycle owner.  Persist the
                # requested compute and the worker-observed model identity to
                # the stable compatibility rows before exposing READY to
                # legacy clients; this keeps subsequent queued runs pinned to
                # the exact configuration that was actually loaded.
                worker_status = _legacy_runtime_status()
                identity = (
                    worker_status.get("backend", {}).get("worker", {}).get("runtime_identity", {})
                    if isinstance(worker_status.get("backend"), dict)
                    else {}
                )
                identity = identity if isinstance(identity, dict) else {}
                loaded_model_id = str(
                    identity.get("model_id")
                    or stable_installation.model_id
                    or resolved["model_id"]
                )
                loaded_source = str(resolved["model_source"])
                loaded_location = (
                    str(resolved.get("local_path"))
                    if loaded_source == ModelSource.LOCAL.value and resolved.get("local_path")
                    else (
                        str(stable_installation.location)
                        if loaded_source == ModelSource.LOCAL.value and stable_installation.location
                        else None
                    )
                )
                requested_mode = resolved["memory_mode"]
                if isinstance(requested_mode, MemoryMode):
                    requested_mode = requested_mode.value
                pinned_revision = (
                    str(identity.get("model_pinned_revision") or MODEL_REVISION)
                    if loaded_model_id == MODEL_ID
                    else None
                )
                observed_revision = identity.get("model_observed_revision")
                installation_row, profile_row = domain_store.sync_loaded_compatibility(
                    installation_id=stable_installation.id,
                    profile_id=stable_profile.id,
                    model_id=loaded_model_id,
                    source=loaded_source,
                    location=loaded_location,
                    pinned_revision=pinned_revision,
                    observed_revision=(str(observed_revision) if observed_revision is not None else None),
                    device_family=str(worker_status.get("device") or resolved["device"]).split(":", 1)[0],
                    device=str(worker_status.get("device") or resolved["device"]),
                    dtype=str(worker_status.get("dtype") or resolved["dtype"]),
                    memory_mode=str(requested_mode),
                )
                object.__setattr__(
                    compatibility_registration,
                    "installation",
                    ModelInstallation.model_validate(installation_row),
                )
                promoted_profile = RuntimeProfile.model_validate(profile_row)
                object.__setattr__(compatibility_registration, "runtime_profile", promoted_profile)
                # A trusted load may intentionally change device/dtype/memory
                # mode.  Keep the supervisor's loaded selection in sync so the
                # next run reuses the resident pipeline instead of treating
                # the catalog projection as an unsafe out-of-band edit.
                synchronize = getattr(runtime_manager, "synchronize_loaded_selection", None)
                if callable(synchronize):
                    synchronize(stable_profile.id, installation_row, promoted_profile)
                return worker_status
            except Exception:
                # Do not leave the worker loaded if the durable compatibility
                # projection fails after a successful READY_LOADED response.
                try:
                    runtime_manager.unload(stable_profile.id)
                except Exception:
                    get_logger().warning(
                        "could not roll back worker after catalog sync failure",
                        exc_info=True,
                    )
                raise
            finally:
                if lifecycle_reserved and callable(release_lifecycle):
                    release_lifecycle()
        if resolved["model_source"] == ModelSource.HUB.value:
            manager.model_path = settings.model_path
        try:
            loaded = await manager.load(
                model_id=str(resolved["model_id"]),
                local_path=resolved["local_path"],
                hf_cache_path=resolved["hf_cache_path"],
                device=str(resolved["device"]),
                dtype=str(resolved["dtype"]),
                memory_mode=resolved["memory_mode"],
                model_source=str(resolved["model_source"]),
            )
        except BaseException:
            if lifecycle_reserved and callable(release_lifecycle):
                release_lifecycle()
            raise
        # A successful load is a trusted lifecycle transition.  Synchronize
        # the stable compatibility rows with the actual loaded identity and
        # requested compute mode before reporting success, so a subsequent
        # legacy or generic run cannot see a stale catalog snapshot.
        try:
            status = manager.status() if callable(getattr(manager, "status", None)) else {}
            if not isinstance(status, dict):
                status = {}
            loaded_model_id = str(
                (loaded.get("model_id") if isinstance(loaded, dict) else None)
                or status.get("model_id")
                or resolved["model_id"]
            )
            loaded_source = str(
                (loaded.get("model_source") if isinstance(loaded, dict) else None)
                or status.get("model_source")
                or resolved["model_source"]
            )
            raw_location = (
                (loaded.get("model_path") if isinstance(loaded, dict) else None)
                or status.get("model_path")
                or resolved.get("local_path")
                or settings.model_path
            )
            loaded_location = None
            if loaded_source == ModelSource.LOCAL.value and raw_location:
                loaded_location = str(Path(str(raw_location)).expanduser().resolve())
            observed = loaded.get("model_observed_revision") if isinstance(loaded, dict) else None
            if observed is None:
                observed = status.get("model_observed_revision")
            loaded_revision = (loaded.get("model_revision") if isinstance(loaded, dict) else None) or status.get("model_revision")
            # The pinned MiniMax revision is valid only for the canonical
            # MiniMax model identity.  Alternate identities are observed but
            # never inherit that pin.
            pinned_revision = (
                str(loaded_revision or MODEL_REVISION)
                if loaded_model_id == MODEL_ID
                else None
            )
            loaded_device = str(
                status.get("device") or resolved["device"]
            )
            loaded_dtype = str(
                status.get("dtype") or resolved["dtype"]
            )
            requested_mode = resolved["memory_mode"]
            if isinstance(requested_mode, MemoryMode):
                requested_mode = requested_mode.value
            installation_row, profile_row = domain_store.sync_loaded_compatibility(
                installation_id=stable_installation.id,
                profile_id=stable_profile.id,
                model_id=loaded_model_id,
                source=loaded_source,
                location=loaded_location,
                pinned_revision=pinned_revision,
                observed_revision=(str(observed) if observed is not None else None),
                device_family=loaded_device.split(":", 1)[0],
                device=loaded_device,
                dtype=loaded_dtype,
                memory_mode=str(requested_mode),
            )
        except Exception:
            # Do not report a successful lifecycle transition if its durable
            # catalog synchronization failed.  Best-effort unload avoids
            # leaving an untracked model loaded; the original typed error is
            # preserved for the caller.
            unload = getattr(manager, "unload", None)
            if callable(unload):
                try:
                    maybe = unload()
                    if hasattr(maybe, "__await__"):
                        await maybe
                except Exception:
                    get_logger().warning("could not roll back model after catalog sync failure", exc_info=True)
            if lifecycle_reserved and callable(release_lifecycle):
                release_lifecycle()
            raise
        # Keep this app's in-memory registration aligned with the durable
        # compatibility rows.  The adapter identity remains code-owned, while
        # successful legacy loads may legitimately change model/source/path or
        # requested compute settings.
        try:
            object.__setattr__(
                compatibility_registration,
                "installation",
                ModelInstallation.model_validate(installation_row),
            )
            object.__setattr__(
                compatibility_registration,
                "runtime_profile",
                RuntimeProfile.model_validate(profile_row),
            )
        finally:
            if lifecycle_reserved and callable(release_lifecycle):
                release_lifecycle()
        return loaded

    @api.post("/api/model/download")
    async def model_download() -> dict[str, Any]:
        return await manager.download(
            local_dir=settings.model_path,
            cache_dir=settings.hf_cache_dir,
        )

    @api.get("/api/model/download/status")
    async def model_download_status() -> dict[str, Any]:
        return manager.download_status()

    @api.post("/api/model/unload")
    async def model_unload() -> dict[str, Any]:
        if _legacy_worker_enabled():
            reserve = getattr(queue, "reserve_unload", None)
            if callable(reserve):
                reserve()
            try:
                _installation, profile = _stable_catalog_context()
                runtime_manager.unload(profile.id)
                return _legacy_runtime_status()
            finally:
                release = getattr(queue, "release_unload", None)
                if callable(release):
                    release()
        reserve = getattr(queue, "reserve_unload", None)
        if callable(reserve):
            reserve()
        elif getattr(queue, "has_nonterminal", lambda: False)():
            raise QueueBusyError(details={"action": "wait_for_jobs"})
        try:
            return await manager.unload()
        finally:
            release = getattr(queue, "release_unload", None)
            if callable(release):
                release()

    @api.post("/api/jobs", response_model=JobResponse)
    async def create_job(request: GenerateRequest) -> JobResponse:
        job = await queue.submit(request)
        return job.snapshot()

    @api.post("/api/jobs/preview", response_model=JobResponse)
    async def create_preview_job(request: GenerateRequest) -> JobResponse:
        preview = request.model_copy(update={"duration": PREVIEW_DURATION, "type": JobType.PREVIEW})
        job = await queue.submit(preview)
        return job.snapshot()

    @api.get("/api/jobs", response_model=list[JobResponse])
    async def list_jobs(limit: int = Query(100, ge=1, le=1000)) -> list[JobResponse]:
        return queue.list(limit=limit)

    @api.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        queue.get(job_id)

        async def stream():
            async for event in queue.events(job_id):
                yield f"event: phase\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/api/jobs/{job_id}", response_model=JobResponse)
    async def get_job(job_id: str) -> JobResponse:
        return queue.get(job_id).snapshot()

    @api.post("/api/jobs/{job_id}/cancel", response_model=JobResponse)
    async def cancel_job(job_id: str) -> JobResponse:
        return queue.cancel(job_id).snapshot()

    @api.get("/api/history")
    async def list_history(limit: int = Query(100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return history.list(limit=limit)

    @api.get("/api/history/{history_id}/audio")
    async def history_audio(history_id: str) -> FileResponse:
        path = history.audio_path(history_id)
        return FileResponse(path, media_type="audio/wav", filename="song.wav")

    @api.get("/api/history/{history_id}")
    async def get_history(history_id: str) -> dict[str, Any]:
        return history.get(history_id)

    @api.delete("/api/history/{history_id}")
    async def delete_history(history_id: str) -> dict[str, Any]:
        history.delete(history_id)
        return {"deleted": True, "id": history_id}

    @api.get("/api/settings", response_model=SettingsResponse)
    async def get_settings() -> SettingsResponse:
        return _settings_response(settings)

    @api.put("/api/settings", response_model=SettingsResponse)
    async def update_settings(update: SettingsUpdate) -> SettingsResponse:
        before = settings.as_settings_dict()
        fields = update.model_fields_set
        lifecycle_fields = {
            "model_id": update.model_id if "model_id" in fields else None,
            "model_path": update.model_path if "model_path" in fields else None,
            "model_source": update.model_source if "model_source" in fields else None,
            "hf_cache_path": update.hf_cache_path if "hf_cache_path" in fields else None,
            "device": update.device if "device" in fields else None,
            "dtype": update.dtype if "dtype" in fields else None,
            "memory_mode": update.memory_mode if "memory_mode" in fields else None,
        }
        active_state = getattr(manager, "state", None)
        active_state_value = active_state.value if isinstance(active_state, ModelState) else str(active_state or "")
        if active_state_value in {
            ModelState.GENERATING.value,
            ModelState.DOWNLOADING.value,
            ModelState.LOADING.value,
            ModelState.UNLOADING.value,
        } and any(value is not None for value in lifecycle_fields.values()):
            changed = [name for name, value in lifecycle_fields.items() if value is not None]
            raise SettingsChangeBlockedError(
                details={"state": active_state_value, "fields": changed, "action": "wait_then_retry"}
            )
        queue_busy = getattr(queue, "has_nonterminal", lambda: False)()
        if any(value is not None for value in lifecycle_fields.values()) and queue_busy:
            changed = [name for name, value in lifecycle_fields.items() if value is not None]
            raise SettingsChangeBlockedError(
                details={"state": "runtime_busy", "fields": changed, "action": "wait_then_retry"}
            )
        if manager_was_injected and "device" in fields and update.device is not None:
            manager.preflight(update.device)
        if "model_id" in fields and update.model_id is not None:
            settings.model_id = update.model_id
        if "model_source" in fields and update.model_source is not None:
            settings.model_source = update.model_source.value
            if settings.model_source == ModelSource.HUB.value and getattr(manager, "pipe", None) is None:
                manager.model_path = settings.model_path
        if "model_path" in fields and settings.model_source != ModelSource.HUB.value:
            if update.model_path is None or update.model_path == "":
                from .config import default_model_path

                settings.model_path = str(default_model_path())
            else:
                settings.model_path = update.model_path
        if "hf_cache_path" in fields:
            settings.hf_cache_dir = (
                str(default_hf_cache_dir()) if update.hf_cache_path is None or update.hf_cache_path == "" else update.hf_cache_path
            )
        if "output_dir" in fields and update.output_dir is not None:
            settings.output_dir = Path(update.output_dir).expanduser()
            settings.output_dir = history.set_root(settings.output_dir)
        if "log_dir" in fields and update.log_dir is not None:
            settings.log_dir = Path(update.log_dir).expanduser()
        if "frontend_dist" in fields:
            settings.frontend_dist = Path(update.frontend_dist).expanduser() if update.frontend_dist else None
        if "device" in fields and update.device is not None:
            settings.device = update.device
        if "dtype" in fields and update.dtype is not None:
            settings.dtype = update.dtype
        if "host" in fields and update.host is not None:
            settings.host = update.host
        if "port" in fields and update.port is not None:
            settings.port = update.port
        if "memory_mode" in fields and update.memory_mode is not None:
            settings.memory_mode = update.memory_mode.value
        if "history_retention" in fields and update.history_retention is not None:
            settings.history_retention = normalize_history_retention(update.history_retention)
            history.set_retention(settings.history_retention)
        diff = compute_settings_diff(before, settings.as_settings_dict())
        save_settings(settings)
        if getattr(manager, "pipe", None) is None:
            manager.model_id = settings.model_id
            manager.model_path = settings.model_path
            manager.hf_cache_path = settings.hf_cache_dir
            manager.device = settings.device
            manager.dtype = settings.dtype
            manager.memory_mode = MemoryMode(settings.memory_mode)
            manager.model_source = ModelSource(settings.model_source)
        refresh_identity = getattr(manager, "refresh_installation_identity", None)
        if callable(refresh_identity):
            refresh_identity()
        return _settings_response(settings, diff=diff)

    configured_dist = getattr(settings, "frontend_dist", None)
    frontend_dist = (
        Path(configured_dist).expanduser()
        if configured_dist
        else Path(__file__).resolve().parents[1] / "frontend" / "dist"
    )
    frontend_dist = frontend_dist.resolve()
    index_path = frontend_dist / "index.html"
    assets_path = frontend_dist / "assets"
    if assets_path.is_dir():
        api.mount("/assets", StaticFiles(directory=str(assets_path), html=False), name="frontend-assets")

    def _frontend_file(path: str) -> Path | None:
        candidate = (frontend_dist / path).resolve()
        try:
            candidate.relative_to(frontend_dist)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    @api.get("/", include_in_schema=False)
    async def frontend_index() -> Any:
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html")
        return JSONResponse(
            status_code=404,
            content={"code": "frontend_not_built", "message": "Frontend assets are not built. Run the frontend build first."},
        )

    @api.get("/{frontend_path:path}", include_in_schema=False)
    async def frontend_spa_fallback(frontend_path: str) -> Any:
        if frontend_path == "api" or frontend_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"code": "not_found", "message": "API endpoint not found."})
        if not index_path.is_file():
            return JSONResponse(
                status_code=404,
                content={"code": "frontend_not_built", "message": "Frontend assets are not built. Run the frontend build first."},
            )
        asset = _frontend_file(frontend_path)
        if asset is not None:
            return FileResponse(asset)
        return FileResponse(index_path, media_type="text/html")

    return api


app = create_app()


__all__ = ["app", "create_app", "SettingsUpdate"]
