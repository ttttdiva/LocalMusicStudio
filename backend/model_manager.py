"""Singleton model lifecycle and VRAM mode management."""

from __future__ import annotations

import asyncio
import gc
import inspect
import logging
import re
import threading
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_MODEL_PATH,
    DIFFUSERS_COMMIT,
    ENGINE_ID,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    MODEL_REVISION,
    RUNTIME_ADAPTER_ID,
    RUNTIME_PROFILE_ID,
    ModelSource,
    default_hf_cache_dir,
)
from .engines.minimax_music3 import (
    CPU_OFFLOAD_TOTAL_BYTES,
    FULL_GPU_HEADROOM_BYTES,
    FULL_GPU_TOTAL_BYTES,
    MiniMaxMusic3RuntimeAdapter,
    select_memory_mode,
)
from .errors import (
    BackendError,
    CorruptModelError,
    CUDAUnavailableError,
    IncompatibleDiffusersError,
    InvalidRequestError,
    ModelDownloadError,
    ModelLoadError,
    ModelReloadRequiredError,
)
from .model_download import (
    DownloadProgress,
    download_snapshot,
    read_installation_marker,
    resolve_download_paths,
    validate_downloaded_snapshot,
    write_installation_marker,
)
from .model_snapshot import missing_snapshot_components, snapshot_complete
from .schemas import MemoryMode, ModelState, validate_cuda_device, validate_dtype

logger = logging.getLogger("minimax")

class ModelManager:
    """Own exactly one pipeline instance and serialize lifecycle operations."""

    def __init__(
        self,
        *,
        model_id: str = MODEL_ID,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hf_cache_path: str | Path | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        memory_mode: str | MemoryMode = MemoryMode.AUTO,
        model_source: str | ModelSource = ModelSource.LOCAL,
        pipeline_factory: Any | None = None,
    ) -> None:
        try:
            validate_cuda_device(device)
            validate_dtype(dtype)
        except ValueError as exc:
            raise InvalidRequestError(
                str(exc),
                details={"device": device, "dtype": dtype},
                cause=exc,
            ) from exc
        self.model_id = model_id
        self.model_path = str(model_path)
        self.hf_cache_path = str(hf_cache_path) if hf_cache_path is not None else None
        self.device = device
        self.dtype = dtype
        self.memory_mode = MemoryMode(memory_mode)
        self.model_source = ModelSource(model_source)
        self.selected_memory_mode = self.memory_mode
        self.auto_memory_selection: dict[str, Any] | None = None
        self.state = ModelState.NOT_DOWNLOADED
        self.error: dict[str, Any] | None = None
        self.pipe: Any | None = None
        self.backend: MiniMaxMusic3RuntimeAdapter | Any | None = None
        self.runtime_adapter: MiniMaxMusic3RuntimeAdapter | None = None
        self.model_observed_revision: str | None = None
        self.model_revision: str | None = None
        self._pipeline_factory = pipeline_factory
        self._loaded_config: dict[str, Any] | None = None
        self._lock = threading.RLock()
        # Lifecycle operations claim this token while expensive work runs
        # outside ``_lock``.  Transitional states remain visible to status()
        # without permitting a second load/unload operation to replace a pipe.
        self._operation_token: object | None = None
        self._download_lock = threading.RLock()
        self._download_progress = DownloadProgress()
        self._download_thread: threading.Thread | None = None
        # A path can exist while a Hub snapshot is still incomplete.  Report
        # Downloaded only when the modular index and all seven component
        # snapshots are present.
        if self._local_model_complete(self.model_path):
            self.state = ModelState.DOWNLOADED
            self.model_observed_revision = self._observed_local_model_revision(
                self.model_path,
                self.model_id,
            )

    @staticmethod
    def _local_model_complete(path: str | Path) -> bool:
        return snapshot_complete(path)

    # Public aliases useful to setup diagnostics and tests.
    local_model_complete = _local_model_complete

    @staticmethod
    def _local_model_missing(path: str | Path) -> list[str]:
        return missing_snapshot_components(path)

    missing_local_components = _local_model_missing

    @staticmethod
    def _observed_local_model_revision(
        path: str | Path,
        model_id: str,
    ) -> str | None:
        marker = read_installation_marker(path)
        if marker is None:
            return None
        if marker.get("model_id") != model_id:
            return None
        revision = marker.get("revision")
        return str(revision) if revision else None

    def refresh_installation_identity(self) -> str | None:
        if self.model_source is ModelSource.LOCAL:
            self.model_observed_revision = self._observed_local_model_revision(
                self.model_path,
                self.model_id,
            )
        elif self.pipe is None:
            # A configured Hub revision is pinned, but is not called "observed"
            # until an actual load resolves it successfully.
            self.model_observed_revision = None
        return self.model_observed_revision

    # -- preflight -----------------------------------------------------
    @staticmethod
    def _cuda_index(device: str) -> int:
        """Validate CUDA spelling and return the selected index."""

        try:
            validate_cuda_device(device)
        except ValueError as exc:
            raise InvalidRequestError(
                "Only CUDA devices are supported; use 'cuda' or 'cuda:N'.",
                details={"device": device, "expected": "cuda or cuda:N"},
                cause=exc,
            ) from exc
        match = re.fullmatch(r"cuda(?::([0-9]+))?", device)
        assert match is not None
        return int(match.group(1) or 0)

    @staticmethod
    def cuda_preflight(device: str = "cuda") -> dict[str, Any]:
        index = ModelManager._cuda_index(device)
        try:
            import torch  # type: ignore
        except ImportError:
            return {
                "cuda_available": False,
                "torch_version": None,
                "cuda_runtime_version": None,
                "gpu_name": None,
                "gpu_count": 0,
                "total_vram": 0,
                "free_vram": 0,
                "total_vram_bytes": 0,
                "free_vram_bytes": 0,
                "bf16_available": False,
                "selected_device": device,
                "error": "PyTorch is not installed",
            }
        available = bool(torch.cuda.is_available())
        result: dict[str, Any] = {
            "cuda_available": available,
            "torch_version": getattr(torch, "__version__", None),
            "cuda_runtime_version": getattr(getattr(torch, "version", None), "cuda", None),
            "gpu_name": None,
            "gpu_count": int(torch.cuda.device_count()) if available else 0,
            "total_vram": 0,
            "free_vram": 0,
            "total_vram_bytes": 0,
            "free_vram_bytes": 0,
            "bf16_available": False,
            "selected_device": device,
        }
        if not available:
            return result
        try:
            count = int(torch.cuda.device_count())
            if index >= count:
                raise InvalidRequestError(
                    "The selected CUDA device index is out of range.",
                    details={"device": device, "index": index, "gpu_count": count},
                )
            result["gpu_name"] = torch.cuda.get_device_name(index)
            properties = torch.cuda.get_device_properties(index)
            total = int(getattr(properties, "total_memory", 0))
            free, _total = torch.cuda.mem_get_info(index)
            result["total_vram_bytes"] = total
            result["free_vram_bytes"] = int(free)
            # Human-friendly GiB values while retaining exact byte values.
            result["total_vram"] = total / (1024**3)
            result["free_vram"] = int(free) / (1024**3)
            checker = getattr(torch.cuda, "is_bf16_supported", None)
            result["bf16_available"] = ModelManager._probe_bf16_support(torch, checker, index) if checker else False
        except BackendError:
            raise
        except Exception as exc:  # preflight should still return diagnostics
            result["error"] = str(exc)
        return result

    @staticmethod
    def _probe_bf16_support(torch_module: Any, checker: Any, index: int) -> bool:
        """Probe bf16 support for the selected CUDA device safely.

        Torch versions disagree on the signature of
        ``torch.cuda.is_bf16_supported``.  In current Torch the positional
        argument is ``including_emulation`` (not a device index), so passing
        ``checker(index)`` accidentally probes the current device and treats
        the index as a boolean.  Prefer an explicit ``device=`` keyword when
        supported; otherwise select the device with the CUDA context manager
        and call the checker without positional arguments.
        """

        try:
            parameters = inspect.signature(checker).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "device" in parameters:
            try:
                return bool(checker(device=index))
            except (TypeError, ValueError):
                # Some wrappers advertise `device` but reject integer indices;
                # use the context-manager fallback below.
                pass
        device_context = getattr(getattr(torch_module, "cuda", None), "device", None)
        if callable(device_context):
            try:
                with device_context(index):
                    return bool(checker())
            except (TypeError, RuntimeError, AttributeError):
                pass
        # Last resort for old/fake Torch APIs with no device context.  Never
        # pass the selected index positionally: it is commonly interpreted as
        # `including_emulation`.
        return bool(checker())

    def preflight(self, device: str | None = None) -> dict[str, Any]:
        return self.cuda_preflight(device or self.device)

    def choose_memory_mode(
        self,
        requested: str | MemoryMode | None = None,
        *,
        device: str | None = None,
    ) -> MemoryMode:
        requested_mode = MemoryMode(requested or self.memory_mode)

        if requested_mode is MemoryMode.AUTO:
            selected, selection = select_memory_mode(
                requested_mode,
                self.preflight(device),
            )
        else:
            selected, selection = select_memory_mode(
                requested_mode,
                None,
            )

        self.auto_memory_selection = selection
        return selected

    # -- lifecycle -----------------------------------------------------
    def _require_cuda(self, device: str | None = None) -> None:
        info = self.preflight(device)
        if not info.get("cuda_available"):
            raise CUDAUnavailableError(details={"preflight": info})

    @staticmethod
    def _cleanup_partial_pipeline(pipe: Any | None) -> BaseException | None:
        return MiniMaxMusic3RuntimeAdapter.cleanup_pipeline(pipe)

    def _load_sync(
        self,
        *,
        model_id: str | None = None,
        local_path: str | Path | None = None,
        hf_cache_path: str | Path | None = None,
        device: str | None = None,
        dtype: str | None = None,
        memory_mode: str | MemoryMode | None = None,
        model_source: str | ModelSource | None = None,
        require_cuda: bool = True,
    ) -> dict[str, Any]:
        # Validate explicit lifecycle options before mutating manager defaults
        # or claiming LOADING.  This also covers embedding callers that bypass
        # the Pydantic request schema.
        target_device_option = device if device is not None else self.device
        try:
            validate_cuda_device(target_device_option)
        except ValueError as exc:
            raise InvalidRequestError(
                "Only CUDA devices are supported; use 'cuda' or 'cuda:N'.",
                details={"device": target_device_option, "expected": "cuda or cuda:N"},
                cause=exc,
            ) from exc
        target_dtype_option = dtype if dtype is not None else self.dtype
        try:
            validate_dtype(target_dtype_option)
        except ValueError as exc:
            raise InvalidRequestError(
                "dtype must be bfloat16 or float16",
                details={"dtype": target_dtype_option, "allowed": ["bfloat16", "float16"]},
                cause=exc,
            ) from exc
        # Claim the operation and publish LOADING before any CUDA/HuggingFace
        # work.  ``status()`` can therefore report a prompt transitional state.
        with self._lock:
            if self.state is ModelState.READY and self.pipe is not None:
                mismatches = self._ready_config_mismatches(
                    model_id=model_id,
                    local_path=local_path,
                    hf_cache_path=hf_cache_path,
                    device=device,
                    dtype=dtype,
                    memory_mode=memory_mode,
                )
                if mismatches:
                    raise ModelReloadRequiredError(
                        details={"differences": mismatches, "action": "unload_then_load"}
                    )
                return self.status()
            if self.state is ModelState.GENERATING:
                raise ModelLoadError("Cannot load or reload the model while a generation is running")
            if self.state in (ModelState.DOWNLOADING, ModelState.LOADING):
                raise ModelLoadError("Model loading is already in progress")
            if self.state is ModelState.UNLOADING:
                raise ModelLoadError("Model unloading is already in progress")
            if model_id is not None:
                self.model_id = model_id
            if local_path is not None:
                self.model_path = str(local_path)
            if hf_cache_path is not None:
                self.hf_cache_path = str(hf_cache_path)
            if device is not None:
                self.device = device
            if dtype is not None:
                self.dtype = dtype
            if model_source is not None:
                self.model_source = ModelSource(model_source)
            self.refresh_installation_identity()
            operation = object()
            self._operation_token = operation
            self.state = ModelState.LOADING
            self.error = None
            target_model_id = self.model_id
            target_model_path = self.model_path
            target_hf_cache = self.hf_cache_path
            target_device = self.device
            target_dtype = self.dtype
            target_requested_mode = MemoryMode(memory_mode or self.memory_mode)
            target_model_source = self.model_source
            # This is a future/default field only while no pipe is live; once
            # claimed it describes the request that produced this pipeline,
            # while ``selected_memory_mode`` remains the effective mode.
            self.memory_mode = target_requested_mode

        logger.info(
            "model_load_start model_id=%s model_path=%s device=%s dtype=%s mode=%s",
            target_model_id,
            target_model_path,
            target_device,
            target_dtype,
            target_requested_mode.value,
        )

        pipe: Any | None = None
        adapter: MiniMaxMusic3RuntimeAdapter | None = None
        try:
            if require_cuda:
                self._require_cuda(target_device)
            selected_mode = self.choose_memory_mode(target_requested_mode, device=target_device)
            with self._lock:
                if self._operation_token is not operation:
                    raise ModelLoadError("Model load operation was superseded")
                self.selected_memory_mode = selected_mode

            model_ref: str = target_model_id
            local_dir: Path | None = None
            use_local = target_model_source is ModelSource.LOCAL
            if use_local and target_model_path:
                candidate = Path(target_model_path).expanduser()
                if candidate.exists():
                    if not candidate.is_dir():
                        raise ModelLoadError(
                            "The configured local model path is not a directory",
                            details={"path": str(candidate)},
                        )
                    missing = self._local_model_missing(candidate)
                    if missing:
                        raise ModelLoadError(
                            "The configured local model snapshot is incomplete; finish downloading the missing components before loading.",
                            details={"path": str(candidate), "missing": missing},
                        )
                    local_dir = candidate.resolve()
                    model_ref = str(local_dir)
                elif local_path is not None:
                    # Explicitly requested local paths should fail clearly;
                    # absent default paths may fall back to the Hub model ID.
                    raise ModelLoadError(
                        "The configured local model directory does not exist",
                        details={"path": str(candidate)},
                    )
            if local_dir is None and self._pipeline_factory is None:
                with self._lock:
                    if self._operation_token is operation:
                        self.state = ModelState.DOWNLOADING
            adapter = MiniMaxMusic3RuntimeAdapter(
                device=target_device,
                dtype=target_dtype,
            )

            def publish_component_loading() -> None:
                with self._lock:
                    if self._operation_token is operation:
                        self.state = ModelState.LOADING

            pipe = adapter.load_pipeline(
                model_ref=model_ref,
                local_dir=local_dir,
                cache_dir=target_hf_cache,
                device=target_device,
                dtype=target_dtype,
                memory_mode=selected_mode,
                pipeline_factory=self._pipeline_factory,
                on_components_loading=publish_component_loading,
            )
            with self._lock:
                if self._operation_token is not operation:
                    raise ModelLoadError("Model load operation was superseded")
                self.pipe = pipe
                self.runtime_adapter = adapter
                self.backend = adapter

                self.model_revision = (
                    None
                    if self._pipeline_factory is not None
                    else MODEL_REVISION
                )

                if self._pipeline_factory is not None:
                    self.model_observed_revision = None
                elif local_dir is None:
                    # Hub resolution actually succeeded using the pinned revision.
                    self.model_observed_revision = MODEL_REVISION
                else:
                    self.model_observed_revision = (
                        self._observed_local_model_revision(
                            local_dir,
                            target_model_id,
                        )
                    )

                self._loaded_config = {
                    "model_id": target_model_id,
                    "model_path": target_model_path,
                    "hf_cache_path": target_hf_cache,
                    "device": target_device,
                    "dtype": target_dtype,
                    "memory_mode": selected_mode,
                    "requested_memory_mode": target_requested_mode,
                }
                self.state = ModelState.READY
                self._operation_token = None
                logger.info(
                    "model_load_ready model_id=%s model_path=%s "
                    "revision=%s observed_revision=%s mode=%s",
                    target_model_id,
                    target_model_path,
                    self.model_revision,
                    self.model_observed_revision,
                    selected_mode.value,
                )
                return self.status()
        except Exception as exc:
            cleanup_error = (
                adapter.cleanup_partial_pipeline()
                if adapter is not None
                else self._cleanup_partial_pipeline(pipe)
            )
            with self._lock:
                if self._operation_token is operation:
                    self.pipe = None
                    self.backend = None
                    self.runtime_adapter = None
                    self._loaded_config = None
                    self.state = ModelState.ERROR
                    self._operation_token = None
                    self.error = {
                        "code": getattr(exc, "code", "model_load_failed"),
                        "message": str(exc),
                        **({"cleanup_error": str(cleanup_error)} if cleanup_error else {}),
                    }
            logger.exception(
                "model_load_failed model_id=%s model_path=%s device=%s mode=%s",
                target_model_id,
                target_model_path,
                target_device,
                target_requested_mode.value,
            )
            if isinstance(exc, (ModelLoadError, BackendError)):
                raise
            raise ModelLoadError(cause=exc) from exc

    async def load(self, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._load_sync, **kwargs)

    def _unload_sync(self) -> dict[str, Any]:
        with self._lock:
            if self.state is ModelState.GENERATING:
                raise ModelLoadError("Cannot unload while a generation is running")
            if self.state in (ModelState.DOWNLOADING, ModelState.LOADING):
                raise ModelLoadError("Cannot unload while a model load is running")
            if self.state is ModelState.UNLOADING:
                raise ModelLoadError("Model unloading is already in progress")
            if self.pipe is None:
                self.state = ModelState.DOWNLOADED if self._local_model_complete(self.model_path) else ModelState.NOT_DOWNLOADED
                return self.status()
            operation = object()
            self._operation_token = operation
            self.state = ModelState.UNLOADING
            # Detach references before expensive GC/cache cleanup so status is
            # immediately transitional and no generation can reuse the pipe.
            pipe = self.pipe
            backend = self.backend
            self.pipe = None
            self.backend = None
            self.runtime_adapter = None
            self._loaded_config = None
        logger.info("model_unload_start model_path=%s", self.model_path)
        cleanup_error: BaseException | None = None
        try:
            detach = getattr(backend, "detach_pipeline", None)
            if callable(detach):
                detach()
            del backend
            del pipe
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        except BaseException as exc:
            cleanup_error = exc

        with self._lock:
            if self._operation_token is operation:
                if cleanup_error is None:
                    self.state = ModelState.DOWNLOADED if self._local_model_complete(self.model_path) else ModelState.NOT_DOWNLOADED
                    self.error = None
                else:
                    # Never report a successful unload when GC/cache cleanup
                    # failed; callers must see a typed failure and can retry.
                    self.state = ModelState.ERROR
                    self.error = {"code": "model_unload_failed", "message": str(cleanup_error)}
                self._operation_token = None
                if cleanup_error is None:
                    logger.info("model_unload_complete model_path=%s", self.model_path)
                else:
                    logger.error(
                        "model_unload_failed model_path=%s",
                        self.model_path,
                        exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                    )
                status = self.status()
            else:
                status = self.status()
        if cleanup_error is not None:
            raise ModelLoadError("The model cleanup failed; retry unload before loading again.", cause=cleanup_error) from cleanup_error
        return status

    async def unload(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._unload_sync)

    def unload_sync(self) -> dict[str, Any]:
        return self._unload_sync()

    # -- generation ----------------------------------------------------
    def generate_sync(self, *, caption: str, lyrics: str, duration: float, seed: int) -> Any:
        with self._lock:
            if self.state is ModelState.GENERATING:
                raise ModelLoadError("A generation is already running")
            if self.backend is None or self.pipe is None or self.state is not ModelState.READY:
                raise ModelLoadError("The model is not ready")
            self.state = ModelState.GENERATING
        try:
            assert self.backend is not None
            return self.backend.generate_sync(caption=caption, lyrics=lyrics, duration=duration, seed=seed)
        finally:
            with self._lock:
                if self.pipe is not None and self.state is ModelState.GENERATING:
                    self.state = ModelState.READY

    async def generate(self, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.generate_sync, **kwargs)

    # -- download ------------------------------------------------------
    def download_status(self) -> dict[str, Any]:
        with self._download_lock:
            progress = self._download_progress
            return {
                "state": progress.state,
                "destination": progress.destination,
                "cache_dir": progress.cache_dir,
                "model_id": progress.model_id,
                "revision": progress.revision,
                "message": progress.message,
                "error": progress.error,
                "progress": progress.progress,
            }

    def _download_sync(
        self,
        *,
        local_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        revision: str = MODEL_REVISION,
    ) -> None:
        destination, cache = resolve_download_paths(local_dir=local_dir or self.model_path, cache_dir=cache_dir or self.hf_cache_path)
        with self._download_lock:
            self._download_progress = DownloadProgress(
                state="downloading",
                destination=str(destination),
                cache_dir=str(cache),
                model_id=self.model_id,
                revision=revision,
                message="Downloading MiniMax Music 3 snapshot",
            )
        with self._lock:
            self.state = ModelState.DOWNLOADING
            self.error = None
        try:
            download_snapshot(local_dir=destination, cache_dir=cache, revision=revision)
            ok, issues = validate_downloaded_snapshot(destination)
            if not ok:
                raise ModelDownloadError(
                    "The downloaded model snapshot is incomplete.",
                    details={"path": str(destination), "issues": issues},
                )
            if self.model_id == MODEL_ID:
                write_installation_marker(
                    destination,
                    model_id=self.model_id,
                    revision=revision,
                )
                self.model_observed_revision = revision
            else:
                self.model_observed_revision = None
            with self._download_lock:
                self._download_progress.state = "completed"
                self._download_progress.message = "Download completed"
            with self._lock:
                self.model_path = str(destination)
                self.state = ModelState.DOWNLOADED
        except Exception as exc:
            with self._download_lock:
                self._download_progress.state = "failed"
                self._download_progress.message = str(exc)
                self._download_progress.error = {
                    "code": getattr(exc, "code", "model_download_failed"),
                    "message": str(exc),
                }
            with self._lock:
                self.state = ModelState.ERROR
                self.error = self._download_progress.error
            if isinstance(exc, BackendError):
                raise
            raise ModelDownloadError(cause=exc) from exc
        finally:
            with self._download_lock:
                self._download_thread = None

    def start_download(
        self,
        *,
        local_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        revision: str = MODEL_REVISION,
    ) -> dict[str, Any]:
        with self._download_lock:
            if self._download_thread is not None and self._download_thread.is_alive():
                return self.download_status()
            if self.state in (ModelState.LOADING, ModelState.GENERATING, ModelState.UNLOADING):
                raise ModelLoadError("Cannot download while another model lifecycle operation is active")
            self._download_thread = threading.Thread(
                target=self._download_sync,
                kwargs={"local_dir": local_dir, "cache_dir": cache_dir, "revision": revision},
                daemon=True,
            )
            self._download_thread.start()
        return self.download_status()

    async def download(self, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.start_download, **kwargs)

    # -- introspection -------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            info = self.preflight()
            requested_mode = (self._loaded_config or {}).get("requested_memory_mode", self.memory_mode)
            if isinstance(requested_mode, MemoryMode):
                requested_mode = requested_mode.value
            reported_model_revision = self.model_revision
            if reported_model_revision is None and self._pipeline_factory is None:
                # The configured direct-Diffusers path is pinned even before a
                # pipeline is loaded (and after unload), so the UI never shows
                # an ambiguous revision placeholder.
                reported_model_revision = MODEL_REVISION
            warnings: list[dict[str, str]] = []
            if self.dtype == "bfloat16" and not info.get("bf16_available"):
                warnings.append(
                    {
                        "code": "bf16_unavailable",
                        "message": (
                            "dtype is set to bfloat16 but the selected CUDA device does not "
                            "report bf16 support; generation may fail until dtype is changed."
                        ),
                    }
                )
            payload = {
                "state": self.state.value,
                "engine_id": ENGINE_ID,
                "installation_id": MODEL_INSTALLATION_ID,
                "runtime_profile_id": RUNTIME_PROFILE_ID,
                "runtime_adapter_id": RUNTIME_ADAPTER_ID,
                "model_id": self.model_id,
                "model_path": self.model_path,
                "model_source": self.model_source.value,
                "hf_cache_path": self.hf_cache_path,
                "device": self.device,
                "dtype": self.dtype,
                "memory_mode": self.selected_memory_mode.value,
                "requested_memory_mode": str(requested_mode),
                "gpu": info,
                "model_revision": reported_model_revision,
                "model_observed_revision": self.model_observed_revision,
                "backend": self.backend.status()
                if self.backend
                else {
                    "backend": "diffusers",
                    "adapter_id": RUNTIME_ADAPTER_ID,
                    "loaded": False,
                    "diffusers_version_or_commit": DIFFUSERS_COMMIT,
                    "runtime_revision": (
                        MiniMaxMusic3RuntimeAdapter
                        .runtime_revision()
                        .model_dump(mode="json")
                    ),
                },
                "error": self.error,
                "warnings": warnings,
            }
            if self.auto_memory_selection is not None:
                payload["auto_memory_selection"] = dict(self.auto_memory_selection)
            download = self.download_status()
            if download.get("state") not in (None, "idle"):
                payload["download"] = download
            return payload

    @staticmethod
    def _canonical_path(value: str | Path | None) -> str | None:
        if value is None:
            return None
        return str(Path(value).expanduser().resolve())

    def _ready_config_mismatches(
        self,
        *,
        model_id: str | None,
        local_path: str | Path | None,
        hf_cache_path: str | Path | None,
        device: str | None,
        dtype: str | None,
        memory_mode: str | MemoryMode | None,
    ) -> dict[str, dict[str, Any]]:
        """Compare explicitly supplied load options with the live pipeline."""

        loaded = self._loaded_config or {
            "model_id": self.model_id,
            "model_path": self.model_path,
            "hf_cache_path": self.hf_cache_path,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": self.selected_memory_mode,
        }
        differences: dict[str, dict[str, Any]] = {}

        def compare(name: str, requested: Any, current: Any, *, canonical_path: bool = False) -> None:
            if requested is None:
                return
            expected = self._canonical_path(current) if canonical_path else current
            actual = self._canonical_path(requested) if canonical_path else requested
            if actual != expected:
                differences[name] = {"loaded": expected, "requested": actual}

        compare("model_id", model_id, loaded["model_id"])
        compare("local_path", local_path, loaded["model_path"], canonical_path=True)
        compare("hf_cache_path", hf_cache_path, loaded["hf_cache_path"], canonical_path=True)
        compare("device", device, loaded["device"])
        compare("dtype", dtype, loaded["dtype"])
        if memory_mode is not None:
            requested_mode = self.choose_memory_mode(memory_mode)
            loaded_mode = loaded["memory_mode"]
            if isinstance(loaded_mode, str):
                loaded_mode = MemoryMode(loaded_mode)
            if requested_mode is not loaded_mode:
                differences["memory_mode"] = {"loaded": loaded_mode.value, "requested": requested_mode.value}
        return differences


_singleton: ModelManager | None = None
_singleton_lock = threading.Lock()


def get_model_manager(**kwargs: Any) -> ModelManager:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = ModelManager(**kwargs)
        return _singleton


def reset_model_manager() -> None:
    """Reset singleton for tests/embedded applications (does not load CUDA)."""

    global _singleton
    with _singleton_lock:
        _singleton = None


__all__ = ["ModelManager", "get_model_manager", "reset_model_manager"]
