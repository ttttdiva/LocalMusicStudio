"""MiniMax Music 3 process worker.

This module is the engine-owned half of the W3 JSON-lines boundary.  It is
imported only inside the supervised child process: optional ``torch`` and
``diffusers`` dependencies are loaded lazily on ``load`` and the control
plane never imports them.  The worker owns model lifecycle and emits only
protocol messages on stdout; diagnostics go to stderr.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import platform
import random
import re
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Mapping

from pydantic import ValidationError

from ..config import (
    DIFFUSERS_COMMIT,
    ENGINE_ID,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    MODEL_REVISION,
    RUNTIME_ADAPTER_ID,
)
from ..errors import BackendError
from ..runtime_protocol import (
    MessageType,
    ProtocolError,
    ProtocolMessage,
    decode_message,
    encode_message,
    make_message,
)
from ..schemas import MAX_SAFE_SEED, MemoryMode, validate_cuda_device, validate_dtype


# The seven component names are part of the MiniMax model contract.  Keep a
# local copy so the worker can validate a loaded pipeline without importing
# any control-plane module that might eagerly initialize a runtime.
REQUIRED_COMPONENTS = (
    "condition_encoder",
    "language_model",
    "rvq_depth_decoder",
    "scheduler",
    "tokenizer",
    "transformer",
    "vocoder",
)

_CAPABILITIES: dict[str, Any] = {
    "max_concurrency": 1,
    "streaming": False,
    "interruptible": False,
    "supports_terminate": False,
    "requires_explicit_load": True,
    "device_families": ["cuda"],
    "output_media_types": ["audio/wav"],
    "multi_artifact": False,
}


class MiniMaxWorkerError(BackendError):
    """Typed engine-worker error returned over the protocol."""

    code = "runtime_minimax_worker_error"
    status_code = 503


class MiniMaxWorker:
    """Own one lazily loaded MiniMax Diffusers pipeline."""

    def __init__(self) -> None:
        self.engine_id = os.getenv("LMS_WORKER_ENGINE_ID", ENGINE_ID)
        self.profile_id = os.getenv("LMS_WORKER_PROFILE_ID", "")
        self.adapter_id = os.getenv("LMS_WORKER_ADAPTER_ID", RUNTIME_ADAPTER_ID)
        self.staging_root = self._resolve_staging_root(os.getenv("LMS_WORKER_STAGING_ROOT"))
        self.loaded = False
        self.closed = False
        self._adapter: Any | None = None
        self._pipe: Any | None = None
        self._profile: dict[str, Any] = {}
        self._installation: dict[str, Any] = {}
        self._requested_memory_mode = "auto"
        self._effective_memory_mode = "auto"
        self._device = "cuda"
        self._dtype = "bfloat16"
        self._model_id = MODEL_ID
        self._pinned_model_revision: str | None = MODEL_REVISION
        self._observed_model_revision: str | None = None
        self._runtime_revision: dict[str, Any] = {
            "package_name": "diffusers",
            "pinned_revision": DIFFUSERS_COMMIT,
            "observed_revision": None,
            "observed_version": None,
        }
        self._preflight: dict[str, Any] = {}
        self._active_run_id: str | None = None
        self._active_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()

    @staticmethod
    def _resolve_staging_root(value: str | None) -> Path | None:
        if not value:
            return None
        try:
            return Path(value).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    # -- protocol output -------------------------------------------------
    @staticmethod
    def _write(message: ProtocolMessage) -> None:
        # stdout is reserved exclusively for one complete JSON protocol line.
        sys.stdout.buffer.write(encode_message(message))
        sys.stdout.buffer.flush()

    @staticmethod
    def _error_payload(exc: BaseException, *, run_id: str | None = None) -> dict[str, Any]:
        code = str(getattr(exc, "code", "runtime_minimax_worker_error"))
        payload: dict[str, Any] = {"code": code, "message": str(exc) or type(exc).__name__}
        if run_id is not None:
            payload["run_id"] = run_id
        details = getattr(exc, "details", None)
        if isinstance(details, Mapping):
            payload["details"] = dict(details)
        return payload

    def _send_error(self, exc: BaseException, *, request_id: str | None = None, run_id: str | None = None) -> None:
        try:
            self._write(
                make_message(
                    MessageType.ERROR,
                    request_id=request_id,
                    payload=self._error_payload(exc, run_id=run_id),
                )
            )
        except Exception as output_error:  # pragma: no cover - process teardown
            print(f"MiniMax worker protocol output failed: {output_error}", file=sys.stderr, flush=True)

    # -- runtime identity -----------------------------------------------
    @staticmethod
    def _observed_diffusers_runtime() -> dict[str, Any]:
        version: str | None = None
        revision: str | None = None
        try:
            distribution = importlib.metadata.distribution("diffusers")
            version = distribution.version
            raw_direct_url = distribution.read_text("direct_url.json")
            if raw_direct_url:
                direct_url = json.loads(raw_direct_url)
                vcs_info = direct_url.get("vcs_info")
                if isinstance(vcs_info, dict) and vcs_info.get("commit_id"):
                    revision = str(vcs_info["commit_id"])
        except (
            importlib.metadata.PackageNotFoundError,
            OSError,
            ValueError,
            json.JSONDecodeError,
        ):
            pass
        return {
            "package_name": "diffusers",
            "pinned_revision": DIFFUSERS_COMMIT,
            "observed_revision": revision,
            "observed_version": version,
        }

    def _runtime_identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "worker": "minimax-music3",
            "worker_kind": "minimax-music3",
            "adapter_id": self.adapter_id,
            "protocol_version": 1,
            "runtime_package": "diffusers",
            "runtime_pinned_revision": DIFFUSERS_COMMIT,
            "runtime_observed_revision": self._runtime_revision.get("observed_revision"),
            "runtime_version": self._runtime_revision.get("observed_version"),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "model_id": self._model_id,
            "model_pinned_revision": self._pinned_model_revision,
            "model_observed_revision": self._observed_model_revision,
            "app_source_revision": os.getenv("LOCALMUSICSTUDIO_SOURCE_REVISION") or os.getenv("GITHUB_SHA"),
            "device": self._device,
            "dtype": self._dtype,
        }
        if self._preflight:
            # Keep identity values JSON-safe and bounded; this is diagnostic
            # metadata, never a control-plane scheduling claim.
            for key in (
                "cuda_available",
                "gpu_count",
                "selected_device",
                "gpu_name",
                "total_vram_bytes",
                "free_vram_bytes",
                "torch_version",
                "cuda_runtime_version",
                "bf16_available",
            ):
                if key in self._preflight:
                    identity[f"preflight_{key}"] = self._preflight[key]
        identity["requested_memory_mode"] = self._requested_memory_mode
        identity["effective_memory_mode"] = self._effective_memory_mode
        return identity

    def hello(self) -> None:
        self._write(
            make_message(
                MessageType.HELLO,
                payload={
                    "engine_id": self.engine_id,
                    "profile_id": self.profile_id,
                    "adapter_id": self.adapter_id,
                    "protocol_version": 1,
                    "worker_kind": "minimax-music3",
                    "python_version": platform.python_version(),
                    "python_executable": sys.executable,
                    "runtime_identity": self._runtime_identity(),
                    "capabilities": dict(_CAPABILITIES),
                },
            )
        )

    def _ready(self, *, request_id: str | None = None) -> None:
        self._write(
            make_message(
                MessageType.READY,
                request_id=request_id,
                payload={
                    "ok": True,
                    "engine_id": self.engine_id,
                    "profile_id": self.profile_id,
                    "adapter_id": self.adapter_id,
                    "protocol_version": 1,
                    "python_version": platform.python_version(),
                    "python_executable": sys.executable,
                    "runtime_identity": self._runtime_identity(),
                    "capabilities": dict(_CAPABILITIES),
                },
            )
        )

    # -- profile/installation validation -------------------------------
    def _validate_binding(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        profile_raw = payload.get("runtime_profile")
        installation_raw = payload.get("installation")
        if not isinstance(profile_raw, Mapping):
            raise MiniMaxWorkerError("MiniMax load requires runtime_profile metadata")
        if not isinstance(installation_raw, Mapping):
            raise MiniMaxWorkerError("MiniMax load requires model installation metadata")
        profile = dict(profile_raw)
        installation = dict(installation_raw)
        if str(profile.get("engine_id") or self.engine_id) != ENGINE_ID:
            raise MiniMaxWorkerError(
                "runtime profile engine identity does not match MiniMax Music 3",
                details={"expected_engine_id": ENGINE_ID, "observed_engine_id": profile.get("engine_id")},
            )
        if self.profile_id and str(profile.get("id") or "") != self.profile_id:
            raise MiniMaxWorkerError(
                "runtime profile identity does not match the worker binding",
                details={"expected_profile_id": self.profile_id, "observed_profile_id": profile.get("id")},
            )
        if str(profile.get("adapter_id") or self.adapter_id) != self.adapter_id:
            raise MiniMaxWorkerError(
                "runtime profile adapter identity does not match the worker binding",
                details={"expected_adapter_id": self.adapter_id, "observed_adapter_id": profile.get("adapter_id")},
            )
        if str(profile.get("execution_mode") or "subprocess") != "subprocess":
            raise MiniMaxWorkerError("MiniMax worker requires execution_mode=subprocess")
        if str(profile.get("runtime_kind") or "") not in {"minimax-music3", "minimax-music3.diffusers"}:
            raise MiniMaxWorkerError(
                "runtime profile runtime_kind is not supported by MiniMax worker",
                details={"runtime_kind": profile.get("runtime_kind")},
            )
        try:
            validate_cuda_device(str(profile.get("device") or "cuda"))
            validate_dtype(str(profile.get("dtype") or "bfloat16"))
        except ValueError as exc:
            raise MiniMaxWorkerError("runtime profile has an invalid CUDA device or dtype", cause=exc) from exc
        if str(profile.get("device_family") or "cuda").lower() != "cuda":
            raise MiniMaxWorkerError("MiniMax Music 3 requires a CUDA runtime profile")
        if str(profile.get("resource_class") or "gpu").lower() != "gpu":
            raise MiniMaxWorkerError("MiniMax Music 3 requires a GPU resource class")

        # Normalize flattened/nested installation identities without silently
        # accepting a different checkpoint under the stable MiniMax IDs.
        identity_raw = installation.get("identity")
        identity = dict(identity_raw) if isinstance(identity_raw, Mapping) else {}
        model_id = str(installation.get("model_id") or identity.get("model_id") or "")
        installation_id = str(installation.get("id") or "")
        engine_id = str(installation.get("engine_id") or "")
        pinned = installation.get("pinned_revision")
        if pinned is None:
            pinned = identity.get("pinned_revision")
        observed = installation.get("observed_revision")
        if observed is None:
            observed = identity.get("observed_revision")
        if installation_id != MODEL_INSTALLATION_ID:
            raise MiniMaxWorkerError(
                "model installation id is not supported by MiniMax Music 3",
                details={"expected_installation_id": MODEL_INSTALLATION_ID, "installation_id": installation_id},
            )
        if engine_id != ENGINE_ID:
            raise MiniMaxWorkerError(
                "model installation engine identity does not match MiniMax Music 3",
                details={"expected_engine_id": ENGINE_ID, "engine_id": engine_id},
            )
        if model_id != MODEL_ID:
            raise MiniMaxWorkerError(
                "model installation model_id does not match the pinned MiniMax checkpoint",
                details={"expected_model_id": MODEL_ID, "model_id": model_id},
            )
        if pinned is not None and str(pinned) != MODEL_REVISION:
            raise MiniMaxWorkerError(
                "model installation pinned revision does not match the supported checkpoint",
                details={"expected_revision": MODEL_REVISION, "pinned_revision": pinned},
            )
        if observed is not None and not isinstance(observed, str):
            raise MiniMaxWorkerError("model installation observed revision must be a string or null")
        installation["identity"] = {
            "model_id": MODEL_ID,
            "pinned_revision": MODEL_REVISION,
            "observed_revision": str(observed) if observed is not None else None,
        }
        installation["model_id"] = MODEL_ID
        installation["pinned_revision"] = MODEL_REVISION
        installation["observed_revision"] = str(observed) if observed is not None else None
        return profile, installation

    @staticmethod
    def _local_missing(path: Path) -> list[str]:
        # ``model_snapshot`` is dependency-free and performs dynamic seven
        # component/index validation.  Import it only while handling a load.
        try:
            from ..model_snapshot import missing_snapshot_components

            return list(missing_snapshot_components(path))
        except Exception:
            # If an exotic runtime omits this helper, Diffusers component
            # validation below remains authoritative.
            return []

    def _model_location(
        self,
        installation: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
    ) -> tuple[str, Path | None, str | None]:
        config = config or {}
        source = str(config.get("model_source") or installation.get("source") or "local").lower()
        configured = config.get("local_path") or installation.get("location")
        if source == "local":
            candidate = configured or os.getenv("MINIMAX_MODEL_PATH")
            if not candidate:
                try:
                    from ..config import default_model_path

                    candidate = str(default_model_path())
                except Exception:
                    candidate = None
            if not candidate:
                raise MiniMaxWorkerError("a local MiniMax model path is required")
            path = Path(str(candidate)).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            try:
                path = path.resolve(strict=False)
            except OSError as exc:
                raise MiniMaxWorkerError("the configured MiniMax model path is invalid", cause=exc) from exc
            if path.is_symlink() or not path.is_dir():
                raise MiniMaxWorkerError(
                    "the configured MiniMax model directory does not exist",
                    details={"path": str(path)},
                )
            missing = self._local_missing(path)
            if missing:
                raise MiniMaxWorkerError(
                    "the configured MiniMax model snapshot is incomplete",
                    details={"path": str(path), "missing": missing},
                )
            return str(path), path, None
        if source == "hub":
            cache = (
                config.get("hf_cache_path")
                or os.getenv("MINIMAX_HF_CACHE_PATH")
                or os.getenv("HF_HOME")
                or os.getenv("HUGGINGFACE_HUB_CACHE")
            )
            return MODEL_ID, None, str(cache) if cache else None
        raise MiniMaxWorkerError("model installation source must be local or hub", details={"source": source})

    # -- CUDA/runtime loading ------------------------------------------
    @staticmethod
    def _cuda_preflight(torch_module: Any, device: str) -> dict[str, Any]:
        try:
            match = re.fullmatch(r"cuda(?::([0-9]+))?", device)
            index = int(match.group(1) or 0) if match else 0
            available = bool(torch_module.cuda.is_available())
            count = int(torch_module.cuda.device_count()) if available else 0
            result: dict[str, Any] = {
                "cuda_available": available,
                "gpu_count": count,
                "selected_device": device,
                "gpu_name": None,
                "total_vram_bytes": 0,
                "free_vram_bytes": 0,
                "torch_version": getattr(torch_module, "__version__", None),
                "cuda_runtime_version": getattr(getattr(torch_module, "version", None), "cuda", None),
                "bf16_available": False,
            }
            if not available:
                raise MiniMaxWorkerError("CUDA is unavailable in the selected runtime", details=result)
            if index >= count:
                raise MiniMaxWorkerError("selected CUDA device index is out of range", details={**result, "index": index})
            result["gpu_name"] = str(torch_module.cuda.get_device_name(index))
            properties = torch_module.cuda.get_device_properties(index)
            result["total_vram_bytes"] = int(getattr(properties, "total_memory", 0) or 0)
            free, _total = torch_module.cuda.mem_get_info(index)
            result["free_vram_bytes"] = int(free)
            checker = getattr(torch_module.cuda, "is_bf16_supported", None)
            if callable(checker):
                try:
                    result["bf16_available"] = bool(checker(device=index))
                except Exception:
                    try:
                        result["bf16_available"] = bool(checker())
                    except Exception:
                        result["bf16_available"] = False
            return result
        except MiniMaxWorkerError:
            raise
        except Exception as exc:
            raise MiniMaxWorkerError("CUDA preflight failed", details={"device": device, "error": str(exc)}, cause=exc) from exc

    def _load(self, message: ProtocolMessage) -> None:
        with self._lifecycle_lock:
            profile, installation = self._validate_binding(message.payload)
            config_raw = message.payload.get("config")
            config = dict(config_raw) if isinstance(config_raw, Mapping) else {}
            if config.get("model_id") not in (None, "", MODEL_ID):
                raise MiniMaxWorkerError(
                    "MiniMax load config model_id does not match the pinned checkpoint",
                    details={"expected_model_id": MODEL_ID, "model_id": config.get("model_id")},
                )
            # The legacy model-load facade supplies resolved device/dtype/mode
            # under an opaque config object.  Generic runs leave this object
            # empty and use the persisted runtime profile values.
            effective_profile = dict(profile)
            for key in ("device", "dtype", "memory_mode"):
                if config.get(key) is not None:
                    effective_profile[key] = config[key]
            device = str(effective_profile.get("device") or "cuda")
            dtype = str(effective_profile.get("dtype") or "bfloat16")
            requested_mode = MemoryMode(str(effective_profile.get("memory_mode") or "auto"))

            # A repeated LOAD may intentionally select a different local
            # snapshot or compute mode.  Reuse the resident pipeline only when
            # every load-affecting value matches; otherwise unload it inside
            # the serialized lifecycle lock before constructing the new one.
            desired_source = str(config.get("model_source") or installation.get("source") or "local").lower()
            desired_location = config.get("local_path") or installation.get("location")
            current_source = str(self._installation.get("source") or "local").lower()
            current_location = self._installation.get("location")
            try:
                desired_location_key = (
                    str(Path(str(desired_location)).expanduser().resolve(strict=False))
                    if desired_location is not None
                    else None
                )
                current_location_key = (
                    str(Path(str(current_location)).expanduser().resolve(strict=False))
                    if current_location is not None
                    else None
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                desired_location_key = str(desired_location) if desired_location is not None else None
                current_location_key = str(current_location) if current_location is not None else None
            can_reuse = bool(
                self.loaded
                and self._pipe is not None
                and self._device == device
                and self._dtype == dtype
                and self._requested_memory_mode == requested_mode.value
                and current_source == desired_source
                and current_location_key == desired_location_key
            )
            if self.loaded and self._pipe is not None and not can_reuse:
                self._unload(
                    make_message(MessageType.UNLOAD, request_id=message.request_id, payload={}),
                    emit=False,
                )
            if can_reuse:
                self._write(
                    make_message(
                        MessageType.LOADED,
                        request_id=message.request_id,
                        payload={
                            "loaded": True,
                            "pid": os.getpid(),
                            "engine_id": self.engine_id,
                            "profile_id": self.profile_id,
                            "runtime_identity": self._runtime_identity(),
                        },
                    )
                )
                return
            try:
                validate_cuda_device(device)
                validate_dtype(dtype)
            except ValueError as exc:
                raise MiniMaxWorkerError("MiniMax load config has an invalid CUDA device or dtype", cause=exc) from exc
            try:
                import torch  # type: ignore
            except ImportError as exc:
                raise MiniMaxWorkerError("PyTorch is not installed in the MiniMax runtime", cause=exc) from exc
            preflight = self._cuda_preflight(torch, device)
            self._preflight = dict(preflight)
            # Optional engine dependencies are imported only after the profile
            # and checkpoint identity have been validated.
            from ..engines.minimax_music3 import MiniMaxMusic3RuntimeAdapter, select_memory_mode

            selected_mode, selection = select_memory_mode(requested_mode, preflight)
            model_ref, local_dir, cache_dir = self._model_location(installation, config)
            adapter = MiniMaxMusic3RuntimeAdapter(device=device, dtype=dtype)
            try:
                pipe = adapter.load_pipeline(
                    model_ref=model_ref,
                    local_dir=local_dir,
                    cache_dir=cache_dir,
                    device=device,
                    dtype=dtype,
                    memory_mode=selected_mode,
                )
            except Exception:
                try:
                    adapter.cleanup_partial_pipeline()
                except Exception:
                    pass
                raise
            missing_components: list[str] = []
            for component in REQUIRED_COMPONENTS:
                try:
                    if getattr(pipe, component, None) is None:
                        missing_components.append(component)
                except Exception:
                    missing_components.append(component)
            if missing_components:
                try:
                    adapter.cleanup_partial_pipeline()
                except Exception:
                    pass
                raise MiniMaxWorkerError(
                    "MiniMax pipeline loaded with missing components",
                    details={"missing_components": missing_components},
                )
            observed_revision: str | None = None
            if local_dir is not None:
                try:
                    from ..model_download import read_installation_marker

                    marker = read_installation_marker(local_dir)
                    if marker and marker.get("model_id") == MODEL_ID:
                        observed_revision = str(marker.get("revision"))
                except Exception:
                    observed_revision = None
            elif model_ref == MODEL_ID:
                observed_revision = MODEL_REVISION
            self._adapter = adapter
            self._pipe = pipe
            self._profile = effective_profile
            self._installation = dict(installation)
            if config.get("model_source") is not None:
                self._installation["source"] = str(config["model_source"])
            if config.get("local_path") is not None:
                self._installation["location"] = str(config["local_path"])
            self._requested_memory_mode = requested_mode.value
            self._effective_memory_mode = selected_mode.value
            self._device = device
            self._dtype = dtype
            self._model_id = MODEL_ID
            self._pinned_model_revision = MODEL_REVISION
            self._observed_model_revision = observed_revision
            self._runtime_revision = self._observed_diffusers_runtime()
            self.loaded = True
            runtime_identity = self._runtime_identity()
            if selection is not None:
                runtime_identity["memory_selection"] = dict(selection)
            self._write(
                make_message(
                    MessageType.LOADED,
                    request_id=message.request_id,
                    payload={
                        "loaded": True,
                        "pid": os.getpid(),
                        "engine_id": self.engine_id,
                        "profile_id": self.profile_id,
                        "runtime_identity": runtime_identity,
                    },
                )
            )

    def _unload(self, message: ProtocolMessage, *, emit: bool = True) -> None:
        with self._active_lock:
            active = self._active_run_id
        if active is not None:
            raise MiniMaxWorkerError(
                "cannot unload while MiniMax generation is active",
                details={"run_id": active},
            )
        with self._lifecycle_lock:
            adapter = self._adapter
            pipe = self._pipe
            self._adapter = None
            self._pipe = None
            self.loaded = False
            if adapter is not None:
                cleanup_error = adapter.cleanup_pipeline(pipe)
                if cleanup_error is not None:
                    raise MiniMaxWorkerError("MiniMax pipeline cleanup failed", cause=cleanup_error) from cleanup_error
            if emit:
                self._write(
                    make_message(
                        MessageType.UNLOADED,
                        request_id=message.request_id,
                        payload={"loaded": False, "pid": os.getpid()},
                    )
                )

    # -- generation and staging ----------------------------------------
    @staticmethod
    def _to_numpy(audio: Any) -> Any:
        value = audio
        detach = getattr(value, "detach", None)
        if callable(detach):
            value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy = getattr(value, "numpy", None)
        if callable(numpy):
            value = numpy()
        try:
            import numpy as np

            return np.asarray(value)
        except Exception as exc:
            raise MiniMaxWorkerError("MiniMax returned an invalid audio tensor", cause=exc) from exc

    @classmethod
    def _stereo_pcm16(cls, audio: Any) -> tuple[bytes, int]:
        import numpy as np

        array = cls._to_numpy(audio)
        if array.size == 0:
            raise MiniMaxWorkerError("MiniMax returned an empty audio tensor")
        while array.ndim > 2:
            array = array[0]
        if array.ndim == 1:
            channels = np.repeat(array[None, :], 2, axis=0)
        elif array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
            channels = array
        else:
            channels = array.T
        if channels.ndim != 2 or channels.shape[1] <= 0:
            raise MiniMaxWorkerError("MiniMax returned an audio tensor with invalid shape", details={"shape": list(array.shape)})
        if channels.shape[0] == 1:
            channels = np.repeat(channels, 2, axis=0)
        elif channels.shape[0] >= 2:
            channels = channels[:2]
        else:
            raise MiniMaxWorkerError("MiniMax returned no audio channels")
        values = np.asarray(channels, dtype=np.float32)
        if not np.isfinite(values).all():
            raise MiniMaxWorkerError("MiniMax returned non-finite audio samples")
        interleaved = (np.clip(values, -1.0, 1.0).T * 32767.0).round().astype("<i2")
        return interleaved.tobytes(order="C"), int(interleaved.shape[0])

    def _stage_manifest(self, *, run_id: str, stage_dir: Path, wav_bytes: bytes, frames: int, sample_rate: int) -> dict[str, Any]:
        if self.staging_root is not None:
            try:
                stage_dir.relative_to(self.staging_root)
            except ValueError as exc:
                raise MiniMaxWorkerError("worker stage path is outside the staging root") from exc
        if stage_dir.is_symlink() or not stage_dir.is_dir():
            raise MiniMaxWorkerError("worker stage directory is missing or symlinked")
        path = stage_dir / "song.wav"
        if path.exists() and path.is_symlink():
            raise MiniMaxWorkerError("worker stage artifact path is symlinked")
        temp = stage_dir / f".song-{os.getpid()}-{random.getrandbits(64):016x}.tmp"
        try:
            temp.write_bytes(wav_bytes)
            os.replace(temp, path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
        audio = {
            "sample_rate": int(sample_rate),
            "channels": 2,
            "subtype": "PCM_16",
            "bit_depth": 16,
            "frames": int(frames),
            "duration": float(frames / sample_rate),
        }
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "artifacts": [
                {
                    "id": "audio.primary",
                    "key": "audio.primary",
                    "kind": "audio",
                    "media_type": "audio/wav",
                    "relative_path": "song.wav",
                    "sha256": hashlib.sha256(wav_bytes).hexdigest(),
                    "size_bytes": len(wav_bytes),
                    "audio": audio,
                    "take_index": 0,
                    "lineage": {},
                }
            ],
        }
        try:
            from ..staging import StagingManifest

            return StagingManifest.model_validate(manifest).model_dump(mode="json")
        except ValidationError as exc:
            raise MiniMaxWorkerError("MiniMax staging manifest is malformed", cause=exc) from exc

    @staticmethod
    def _wav_bytes(pcm_payload: bytes, *, sample_rate: int) -> bytes:
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(int(sample_rate))
            handle.writeframes(pcm_payload)
        return output.getvalue()

    def _execute(self, message: ProtocolMessage) -> None:
        payload = dict(message.payload)
        run_id = str(payload.get("run_id") or "")
        if not run_id:
            raise MiniMaxWorkerError("MiniMax execute requires run_id")
        stage_raw = payload.get("stage_dir")
        if not isinstance(stage_raw, str) or not stage_raw.strip():
            raise MiniMaxWorkerError("MiniMax execute requires stage_dir", details={"run_id": run_id})
        stage_dir = Path(stage_raw).expanduser().resolve(strict=False)
        task_raw = payload.get("task")
        if not isinstance(task_raw, Mapping):
            raise MiniMaxWorkerError("MiniMax execute requires an opaque task object", details={"run_id": run_id})
        try:
            from ..engines.minimax_music3 import MiniMaxMusic3Task

            task = MiniMaxMusic3Task.model_validate(dict(task_raw))
        except ValidationError as exc:
            raise MiniMaxWorkerError("MiniMax task payload is invalid", details={"run_id": run_id, "errors": exc.errors()}) from exc
        with self._active_lock:
            if self._active_run_id is not None:
                raise MiniMaxWorkerError("MiniMax worker is already generating", details={"active_run_id": self._active_run_id})
            self._active_run_id = run_id
        started = time.perf_counter()
        try:
            adapter = self._adapter
            if not self.loaded or adapter is None or self._pipe is None:
                raise MiniMaxWorkerError("MiniMax model is not loaded", details={"run_id": run_id})
            resolved_seed = task.seed
            if resolved_seed is None:
                resolved_seed = random.SystemRandom().randint(0, MAX_SAFE_SEED)
            generation = adapter.generate_sync(
                caption=task.caption,
                lyrics=task.lyrics,
                duration=task.duration,
                seed=resolved_seed,
            )
            sample_rate = int(getattr(generation, "sampling_rate", 0) or 0)
            if sample_rate <= 0:
                raise MiniMaxWorkerError("MiniMax returned an invalid sample rate", details={"sample_rate": sample_rate})
            pcm, frames = self._stereo_pcm16(getattr(generation, "audio", generation))
            encoded = self._wav_bytes(pcm, sample_rate=sample_rate)
            manifest = self._stage_manifest(
                run_id=run_id,
                stage_dir=stage_dir,
                wav_bytes=encoded,
                frames=frames,
                sample_rate=sample_rate,
            )
            effective = {
                "worker_pid": os.getpid(),
                "device": self._device,
                "dtype": self._dtype,
                "memory_mode": self._effective_memory_mode,
                "requested_memory_mode": self._requested_memory_mode,
                "resolved_seed": int(resolved_seed),
                "generation_seconds": float(getattr(generation, "generation_seconds", 0.0) or (time.perf_counter() - started)),
                "runtime_package": "diffusers",
                "runtime_version": self._runtime_revision.get("observed_version"),
                "runtime_pinned_revision": DIFFUSERS_COMMIT,
                "runtime_observed_revision": self._runtime_revision.get("observed_revision"),
                "app_source_revision": os.getenv("LOCALMUSICSTUDIO_SOURCE_REVISION") or os.getenv("GITHUB_SHA"),
                "python_executable": sys.executable,
                "adapter_id": self.adapter_id,
                "model_id": self._model_id,
                "model_pinned_revision": self._pinned_model_revision,
                "model_observed_revision": self._observed_model_revision,
                "torch_version": self._torch_version(),
                "gpu_name": self._gpu_name(),
                "gpu_count": self._preflight.get("gpu_count"),
                "total_vram_bytes": self._preflight.get("total_vram_bytes"),
                "free_vram_bytes": self._preflight.get("free_vram_bytes"),
                "cuda_runtime_version": self._preflight.get("cuda_runtime_version"),
                "bf16_available": self._preflight.get("bf16_available"),
            }
            self._write(
                make_message(
                    MessageType.RESULT,
                    request_id=message.request_id,
                    payload={"run_id": run_id, "manifest": manifest, "effective_compute": effective},
                )
            )
        finally:
            with self._active_lock:
                self._active_run_id = None

    def _torch_version(self) -> str | None:
        try:
            import torch  # type: ignore

            return str(getattr(torch, "__version__", "")) or None
        except Exception:
            return None

    def _gpu_name(self) -> str | None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                match = re.fullmatch(r"cuda(?::([0-9]+))?", self._device)
                index = int(match.group(1) or 0) if match else 0
                return str(torch.cuda.get_device_name(index))
        except Exception:
            pass
        return None

    # -- command dispatch -----------------------------------------------
    def handle(self, message: ProtocolMessage) -> None:
        if message.type is MessageType.HELLO_ACK:
            self._ready(request_id=message.request_id)
            return
        if message.type is MessageType.LOAD:
            self._load(message)
            return
        if message.type is MessageType.UNLOAD:
            self._unload(message)
            return
        if message.type is MessageType.EXECUTE:
            if not self.loaded:
                raise MiniMaxWorkerError("MiniMax model is not loaded")
            # Keep the protocol reader alive while Diffusers runs so a cancel
            # request can be answered truthfully.  The request is not
            # interruptible; cancellation is rejected and generation proceeds.
            threading.Thread(
                target=self._run_execute_guarded,
                args=(message,),
                daemon=True,
                name=f"minimax-run-{message.payload.get('run_id', '')}",
            ).start()
            return
        if message.type is MessageType.CANCEL:
            run_id = str(message.payload.get("run_id") or "")
            with self._active_lock:
                active = self._active_run_id
            if active is not None and active == run_id:
                self._send_error(
                    MiniMaxWorkerError(
                        "MiniMax Music 3 generation is not interruptible",
                        details={"run_id": run_id, "interruptible": False, "supports_terminate": False},
                    ),
                    request_id=message.request_id,
                    run_id=run_id,
                )
            else:
                self._send_error(
                    MiniMaxWorkerError("requested MiniMax run is not active", details={"run_id": run_id}),
                    request_id=message.request_id,
                    run_id=run_id,
                )
            return
        if message.type is MessageType.SHUTDOWN:
            with self._active_lock:
                if self._active_run_id is not None:
                    raise MiniMaxWorkerError("cannot shut down while MiniMax generation is active", details={"run_id": self._active_run_id})
            if self.loaded:
                # Shutdown has its own acknowledgement; do not interleave an
                # ``unloaded`` reply that would be unexpected to the
                # supervisor's shutdown waiter.
                self._unload(
                    make_message(MessageType.UNLOAD, request_id=message.request_id, payload={}),
                    emit=False,
                )
            self.closed = True
            self._write(make_message(MessageType.SHUTDOWN_ACK, request_id=message.request_id, payload={"shutdown": True}))
            return
        raise MiniMaxWorkerError("unsupported MiniMax worker command", details={"type": message.type.value})

    def _run_execute_guarded(self, message: ProtocolMessage) -> None:
        try:
            self._execute(message)
        except BaseException as exc:
            self._send_error(exc, request_id=message.request_id, run_id=str(message.payload.get("run_id") or "") or None)

    def run(self) -> int:
        self.hello()
        for raw in sys.stdin.buffer:
            try:
                message = decode_message(raw)
                self.handle(message)
                if self.closed:
                    break
            except ProtocolError as exc:
                self._send_error(exc)
            except BaseException as exc:
                self._send_error(exc)
        return 0


def main() -> int:
    return MiniMaxWorker().run()


if __name__ == "__main__":  # pragma: no cover - exercised in child process
    raise SystemExit(main())


__all__ = ["MiniMaxWorker", "MiniMaxWorkerError", "main"]
