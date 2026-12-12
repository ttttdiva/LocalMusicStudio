"""ACE-Step 1.5 process worker.

The control plane launches this module only through the allow-listed factory
in :mod:`backend.runtime_workers`.  Importing the module is intentionally
cheap: ACE-Step, torch, and audio dependencies are imported only while a
child handles ``load``/``execute``.  Stdout is reserved for the versioned
JSON-lines protocol; upstream progress/logging is redirected to stderr by
the child process boundary.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import random
import struct
import sys
import threading
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Mapping

from pydantic import ValidationError

from .. import config as _config
from ..errors import BackendError
from ..runtime_protocol import (
    MessageType,
    ProtocolError,
    ProtocolMessage,
    decode_message,
    encode_message,
    make_message,
)
from ..schemas import MAX_SAFE_SEED, validate_cuda_device, validate_dtype


ACE_ENGINE_ID = str(getattr(_config, "ACE_ENGINE_ID", "ace-step-1.5"))
ACE_PROFILE_ID = str(
    getattr(_config, "ACE_RUNTIME_PROFILE_ID", "ace-step-1.5.cuda-bfloat16")
)
ACE_ADAPTER_ID = str(
    getattr(_config, "ACE_RUNTIME_ADAPTER_ID", "ace-step-1.5.native")
)
ACE_RUNTIME_KIND = str(getattr(_config, "ACE_RUNTIME_KIND", "ace-step-1.5"))
ACE_PRIMARY_MODEL_ID = str(
    getattr(_config, "ACE_PRIMARY_MODEL_ID", "ACE-Step/acestep-v15-xl-sft")
)
ACE_PRIMARY_MODEL_REVISION = str(
    getattr(_config, "ACE_PRIMARY_MODEL_REVISION", "d06de46b4622f781cf07f4a013a67d591ca52819")
)
ACE_LANGUAGE_MODEL_ID = str(
    getattr(_config, "ACE_LANGUAGE_MODEL_ID", "ACE-Step/acestep-5Hz-lm-4B")
)
ACE_LANGUAGE_MODEL_REVISION = str(
    getattr(_config, "ACE_LANGUAGE_MODEL_REVISION", "0a3ec94b557aea7d508da38b31cfe7341f6ff737")
)

_TASK_SUFFIXES = {
    "ace-step-1.5.text2music": "text2music",
    "ace-step-1.5.cover": "cover",
    "ace-step-1.5.repaint": "repaint",
    # The child accepts short task names for direct protocol callers while
    # the public catalog remains strict and uses the names above.
    "text2music": "text2music",
    "cover": "cover",
    "repaint": "repaint",
}

_CAPABILITIES: dict[str, Any] = {
    "max_concurrency": 1,
    "streaming": False,
    "interruptible": False,
    "supports_terminate": True,
    "cancel_strategy": "terminate_owned",
    "requires_explicit_load": True,
    "device_families": ["cuda"],
    "output_media_types": ["audio/wav"],
    "multi_artifact": True,
    "reference_audio": True,
    "tasks": [
        "ace-step-1.5.text2music",
        "ace-step-1.5.cover",
        "ace-step-1.5.repaint",
    ],
    # ACE-Step 1.5 is deliberately PT-only in this integration.  A caller
    # asking for vLLM receives a typed validation error rather than silently
    # taking a different runtime path.
    "backends": ["pt"],
    # W7 deliberately exposes only the PEFT-LoRA format.  LoKr/LyCORIS and
    # full-checkpoint adapter loading are never part of this worker contract.
    "supports_adapters": True,
    "adapter_formats": ["peft-lora"],
    "supported_adapter_formats": ["peft-lora"],
    "adapter_scale_range": {"min": 0.0, "max": 1.0},
}


class AceStepWorkerError(BackendError):
    code = "runtime_acestep_worker_error"
    status_code = 503


class AceStepWorker:
    """Own one ACE-Step service and its private staged artifacts."""

    def __init__(self) -> None:
        self.engine_id = os.getenv("LMS_WORKER_ENGINE_ID", ACE_ENGINE_ID)
        self.profile_id = os.getenv("LMS_WORKER_PROFILE_ID", ACE_PROFILE_ID)
        self.adapter_id = os.getenv("LMS_WORKER_ADAPTER_ID", ACE_ADAPTER_ID)
        self.staging_root = self._resolve_path(os.getenv("LMS_WORKER_STAGING_ROOT"))
        self.loaded = False
        self.closed = False
        self._profile: dict[str, Any] = {}
        self._installation: dict[str, Any] = {}
        self._config: dict[str, Any] = {}
        self._primary_model: dict[str, Any] = {}
        self._language_model: dict[str, Any] = {}
        self._dit_handler: Any | None = None
        self._llm_handler: Any | None = None
        self._pipe: Any | None = None
        self._lora_manager: Any | None = None
        self._test_mode = False
        self._requested_memory_mode = "full"
        self._effective_memory_mode = "full"
        self._device = "cuda"
        self._dtype = "bfloat16"
        self._model_id = ACE_PRIMARY_MODEL_ID
        self._pinned_model_revision: str | None = ACE_PRIMARY_MODEL_REVISION
        self._observed_model_revision: str | None = None
        self._runtime_revision: dict[str, Any] = {
            "package_name": "ace-step",
            "pinned_revision": str(getattr(_config, "ACE_RUNTIME_REVISION", "dce621408bee8c31b4fcf4811682eb9359e1bc94")),
            "observed_revision": None,
            "observed_version": None,
        }
        self._preflight: dict[str, Any] = {}
        # Adapter state is deliberately independent from base model state.  A
        # load of the same checkpoint may switch/unload this binding without
        # reloading the heavyweight ACE service; every run receives an exact
        # immutable server snapshot and the worker revalidates it.
        self._adapter_snapshot: dict[str, Any] | None = None
        self._model_adapter: dict[str, Any] | None = None
        self._adapter_binding_fingerprint: tuple[Any, ...] | None = None
        self._adapter_status: dict[str, Any] = {
            "loaded": False,
            "active": False,
            "active_adapter": None,
            "scale": 1.0,
            "adapters": [],
        }
        self._active_run_id: str | None = None
        self._active_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()

    @staticmethod
    def _resolve_path(value: str | None) -> Path | None:
        if not value:
            return None
        try:
            return Path(value).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    # -- protocol ------------------------------------------------------
    @staticmethod
    def _write(message: ProtocolMessage) -> None:
        sys.stdout.buffer.write(encode_message(message))
        sys.stdout.buffer.flush()

    @staticmethod
    def _safe_text(value: Any, *, fallback: str = "") -> str:
        """Return a bounded, non-throwing diagnostic string.

        Exception ``__str__`` implementations and status objects supplied by
        optional ACE dependencies are outside this process' control.  Error
        reporting must never mask the original load failure if one of those
        objects is malformed.
        """

        try:
            text = str(value)
        except Exception:
            text = fallback or type(value).__name__
        text = text or fallback or type(value).__name__
        if len(text) > 4096:
            text = f"{text[:4093]}..."
        return text

    @classmethod
    def _safe_json_value(
        cls,
        value: Any,
        *,
        depth: int = 0,
        seen: set[int] | None = None,
    ) -> Any:
        """Convert arbitrary exception details to bounded JSON-safe values.

        ACE-Step status values are normally strings, but a failed optional
        dependency can return mappings, paths, tensors, or even recursive
        objects.  Protocol serialization runs while handling the original
        exception, so diagnostics are deliberately best effort and bounded.
        """

        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            # JSON permits NaN/Infinity in some encoders but they are not
            # portable protocol values.  Preserve ordinary numbers and make
            # non-finite diagnostics explicit strings.
            return value if math.isfinite(value) else cls._safe_text(value)
        if depth >= 6:
            return "<diagnostic depth limit>"
        if seen is None:
            seen = set()
        marker = id(value)
        if marker in seen:
            return "<recursive diagnostic>"
        seen.add(marker)
        try:
            if isinstance(value, Mapping):
                result: dict[str, Any] = {}
                try:
                    for key, item in value.items():
                        result[cls._safe_text(key, fallback="<key>")] = cls._safe_json_value(
                            item,
                            depth=depth + 1,
                            seen=seen,
                        )
                except Exception as exc:
                    result.setdefault("_diagnostic_error", cls._safe_text(exc))
                return result
            if isinstance(value, (list, tuple, set, frozenset)):
                result_list: list[Any] = []
                try:
                    for item in value:
                        result_list.append(
                            cls._safe_json_value(item, depth=depth + 1, seen=seen)
                        )
                except Exception as exc:
                    result_list.append(cls._safe_text(exc))
                return result_list
            if isinstance(value, Path):
                return str(value)
            # Do not retain arbitrary objects in the protocol payload.  A
            # concise representation is more useful and guarantees that
            # ``encode_message`` cannot fail on a diagnostic object.
            return cls._safe_text(value)
        finally:
            seen.discard(marker)

    @staticmethod
    def _exception_cause(exc: BaseException) -> BaseException | None:
        """Resolve an exception's explicit or chained cause without cycles."""

        try:
            chained = getattr(exc, "__cause__", None)
        except Exception:
            chained = None
        try:
            explicit = getattr(exc, "cause", None)
        except Exception:
            explicit = None
        cause = chained if isinstance(chained, BaseException) else explicit
        if not isinstance(cause, BaseException) or cause is exc:
            return None
        return cause

    @classmethod
    def _nested_exception_payload(
        cls,
        exc: BaseException,
        *,
        depth: int = 0,
        seen: set[int] | None = None,
    ) -> dict[str, Any]:
        """Serialize a nested cause while keeping protocol output safe."""

        if seen is None:
            seen = set()
        marker = id(exc)
        if marker in seen or depth >= 6:
            return {"type": type(exc).__name__, "message": "<diagnostic depth limit>"}
        seen.add(marker)
        try:
            result: dict[str, Any] = {
                "type": type(exc).__name__,
                "message": cls._safe_text(exc, fallback=type(exc).__name__),
            }
            try:
                code = getattr(exc, "code", None)
            except Exception:
                code = None
            if isinstance(code, str) and code.strip():
                result["code"] = code
            try:
                details = getattr(exc, "details", None)
            except Exception:
                details = None
            if isinstance(details, Mapping):
                result["details"] = cls._safe_json_value(details, seen=seen)
            cause = cls._exception_cause(exc)
            if cause is not None:
                result["cause"] = cls._nested_exception_payload(
                    cause,
                    depth=depth + 1,
                    seen=seen,
                )
            return result
        finally:
            seen.discard(marker)

    @classmethod
    def _error_payload(cls, exc: BaseException, *, run_id: str | None = None) -> dict[str, Any]:
        """Build one JSON-safe child ERROR envelope.

        ``_load_real_service`` wraps a component-specific
        :class:`AceStepWorkerError` in a generic service initialization error.
        Keep the wrapper for a stable top-level message, but merge the
        component's structured diagnostics into the outer details so callers
        do not have to parse a stringified exception to recover status/stage,
        device, or memory mode.  The full nested exception remains under
        ``details.cause`` for internal diagnostics.
        """

        try:
            raw_code = getattr(exc, "code", "runtime_acestep_worker_error")
        except Exception:
            raw_code = "runtime_acestep_worker_error"
        payload: dict[str, Any] = {
            "code": cls._safe_text(
                raw_code,
                fallback="runtime_acestep_worker_error",
            ),
            "message": cls._safe_text(exc, fallback=type(exc).__name__),
        }
        if run_id:
            payload["run_id"] = run_id

        try:
            raw_details = getattr(exc, "details", None)
        except Exception:
            raw_details = None
        details: dict[str, Any] = {}
        if isinstance(raw_details, Mapping):
            safe_details = cls._safe_json_value(raw_details)
            if isinstance(safe_details, Mapping):
                details.update(dict(safe_details))

        cause = cls._exception_cause(exc)
        if cause is not None:
            # Preserve the complete nested ACE error (including its own
            # cause/details) while retaining direct access to the diagnostics
            # most useful to the control plane.
            details["cause"] = cls._nested_exception_payload(cause)
            if isinstance(cause, AceStepWorkerError):
                try:
                    nested_details = getattr(cause, "details", None)
                except Exception:
                    nested_details = None
                if isinstance(nested_details, Mapping):
                    # ``cause_details`` is an additive compatibility alias
                    # for consumers that only need the structured component
                    # diagnostics and do not want to inspect ``cause``.
                    safe_nested = cls._safe_json_value(nested_details)
                    if isinstance(safe_nested, Mapping):
                        details["cause_details"] = dict(safe_nested)
            current: BaseException | None = cause
            visited: set[int] = set()
            while current is not None and id(current) not in visited and len(visited) < 6:
                visited.add(id(current))
                try:
                    nested = getattr(current, "details", None)
                except Exception:
                    nested = None
                if isinstance(nested, Mapping):
                    for key in ("status", "stage", "device", "memory_mode"):
                        if key in nested and key not in details:
                            details[key] = cls._safe_json_value(nested[key])
                current = cls._exception_cause(current)

        if details:
            payload["details"] = details
        return payload

    @staticmethod
    def _cleanup_partial_handlers(
        dit: Any | None,
        lm: Any | None,
        *,
        torch_module: Any | None = None,
    ) -> None:
        """Best-effort cleanup for a failed ACE service initialization.

        A handler may allocate CUDA memory before returning ``ok=False`` (or
        before raising).  Cleanup is intentionally isolated from the original
        exception: missing optional methods, broken handler teardown, and an
        unavailable torch module must never replace the useful load error.
        """

        seen: set[int] = set()
        for value in (dit, lm):
            if value is None or id(value) in seen:
                continue
            seen.add(id(value))
            for method_name in ("cleanup", "shutdown", "unload"):
                try:
                    method = getattr(value, method_name, None)
                except Exception:
                    method = None
                if not callable(method):
                    continue
                try:
                    method()
                except Exception:
                    pass
                break

        # ``torch`` is imported by ``_load`` before this helper is reached in
        # production.  Do not import it here: failed dependency discovery
        # should remain cheap, and tests/direct callers may intentionally run
        # without ACE's heavyweight environment.
        try:
            module = torch_module if torch_module is not None else sys.modules.get("torch")
            cuda = getattr(module, "cuda", None) if module is not None else None
            if cuda is not None:
                available = True
                checker = getattr(cuda, "is_available", None)
                if callable(checker):
                    try:
                        available = bool(checker())
                    except Exception:
                        available = False
                empty_cache = getattr(cuda, "empty_cache", None)
                if available and callable(empty_cache):
                    try:
                        empty_cache()
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass

    def _send_error(
        self,
        exc: BaseException,
        *,
        request_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        try:
            self._write(
                make_message(
                    MessageType.ERROR,
                    request_id=request_id,
                    payload=self._error_payload(exc, run_id=run_id),
                )
            )
        except Exception as output_error:  # pragma: no cover - teardown
            print(f"ACE-Step worker protocol output failed: {output_error}", file=sys.stderr, flush=True)

    @staticmethod
    def _observed_runtime() -> dict[str, Any]:
        version: str | None = None
        revision: str | None = None
        for distribution_name in ("ace-step", "acestep", "diffusers"):
            try:
                distribution = importlib.metadata.distribution(distribution_name)
                version = distribution.version
                raw = distribution.read_text("direct_url.json")
                if raw:
                    data = json.loads(raw)
                    vcs = data.get("vcs_info") if isinstance(data, dict) else None
                    if isinstance(vcs, dict) and vcs.get("commit_id"):
                        revision = str(vcs["commit_id"])
                break
            except (importlib.metadata.PackageNotFoundError, OSError, ValueError, json.JSONDecodeError):
                continue
        return {
            "package_name": "ace-step",
            "pinned_revision": str(getattr(_config, "ACE_RUNTIME_REVISION", "dce621408bee8c31b4fcf4811682eb9359e1bc94")),
            "observed_revision": revision,
            "observed_version": version,
        }

    def _runtime_identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "worker": "ace-step-1.5",
            "worker_kind": "ace-step-1.5",
            "adapter_id": self.adapter_id,
            "protocol_version": 1,
            "runtime_package": self._runtime_revision.get("package_name", "ace-step"),
            "runtime_pinned_revision": self._runtime_revision.get("pinned_revision"),
            "runtime_observed_revision": self._runtime_revision.get("observed_revision"),
            "runtime_version": self._runtime_revision.get("observed_version"),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "model_id": self._model_id,
            "model_pinned_revision": self._pinned_model_revision,
            "model_observed_revision": self._observed_model_revision,
            "device": self._device,
            "dtype": self._dtype,
            "requested_memory_mode": self._requested_memory_mode,
            "effective_memory_mode": self._effective_memory_mode,
            "backend": "pt",
            "component_models": {
                "primary": dict(self._primary_model),
                "language_model": dict(self._language_model),
            },
            # Exact server-selected adapter identity (paths intentionally
            # omitted).  ``None`` is explicit for base-only runs so a prior
            # adapter can never be mistaken as sticky runtime state.
            "model_adapter": dict(self._model_adapter) if self._model_adapter is not None else None,
        }
        if self._test_mode:
            identity["test_mode"] = True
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
                    "worker_kind": "ace-step-1.5",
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

    # -- validation/loading -------------------------------------------
    def _validate_binding(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        profile_raw = payload.get("runtime_profile")
        installation_raw = payload.get("installation")
        if not isinstance(profile_raw, Mapping):
            raise AceStepWorkerError("ACE-Step load requires runtime_profile metadata")
        if not isinstance(installation_raw, Mapping):
            raise AceStepWorkerError("ACE-Step load requires model installation metadata")
        profile = dict(profile_raw)
        installation = dict(installation_raw)
        if str(profile.get("engine_id") or self.engine_id) != ACE_ENGINE_ID:
            raise AceStepWorkerError(
                "runtime profile engine identity does not match ACE-Step",
                details={"expected_engine_id": ACE_ENGINE_ID, "observed_engine_id": profile.get("engine_id")},
            )
        if self.profile_id and str(profile.get("id") or "") != self.profile_id:
            raise AceStepWorkerError(
                "runtime profile identity does not match the worker binding",
                details={"expected_profile_id": self.profile_id, "observed_profile_id": profile.get("id")},
            )
        if str(profile.get("adapter_id") or self.adapter_id) != self.adapter_id:
            raise AceStepWorkerError(
                "runtime profile adapter identity does not match the worker binding",
                details={"expected_adapter_id": self.adapter_id, "observed_adapter_id": profile.get("adapter_id")},
            )
        if str(profile.get("execution_mode") or "subprocess") != "subprocess":
            raise AceStepWorkerError("ACE-Step worker requires execution_mode=subprocess")
        if str(profile.get("runtime_kind") or ACE_RUNTIME_KIND) != ACE_RUNTIME_KIND:
            raise AceStepWorkerError(
                "runtime profile runtime_kind is not supported by ACE-Step",
                details={"runtime_kind": profile.get("runtime_kind")},
            )
        try:
            validate_cuda_device(str(profile.get("device") or "cuda"))
            validate_dtype(str(profile.get("dtype") or "bfloat16"))
        except ValueError as exc:
            raise AceStepWorkerError("runtime profile has an invalid CUDA device or dtype", cause=exc) from exc
        if str(profile.get("device_family") or "cuda").lower() != "cuda":
            raise AceStepWorkerError("ACE-Step requires a CUDA runtime profile")
        if str(profile.get("resource_class") or "gpu").lower() != "gpu":
            raise AceStepWorkerError("ACE-Step requires a GPU resource class")

        identity_raw = installation.get("identity")
        identity = dict(identity_raw) if isinstance(identity_raw, Mapping) else {}
        model_id = str(installation.get("model_id") or identity.get("model_id") or "")
        engine_id = str(installation.get("engine_id") or "")
        installation_id = str(installation.get("id") or "")
        if installation.get("enabled") is False or installation.get("usable") is False:
            raise AceStepWorkerError(
                "model installation is disabled or unusable",
                details={
                    "installation_id": installation_id,
                    "enabled": installation.get("enabled"),
                    "usable": installation.get("usable"),
                },
            )
        pinned = installation.get("pinned_revision")
        if pinned is None:
            pinned = identity.get("pinned_revision")
        observed = installation.get("observed_revision")
        if observed is None:
            observed = identity.get("observed_revision")
        allowed_ids = {
            ACE_PRIMARY_MODEL_ID,
            ACE_LANGUAGE_MODEL_ID,
            "acestep-v15-xl-sft",
            "acestep-5Hz-lm-4B",
        }
        if engine_id != ACE_ENGINE_ID:
            raise AceStepWorkerError(
                "model installation engine identity does not match ACE-Step",
                details={"expected_engine_id": ACE_ENGINE_ID, "engine_id": engine_id},
            )
        if model_id not in allowed_ids:
            raise AceStepWorkerError(
                "model installation model_id is not allowlisted for ACE-Step",
                details={"model_id": model_id, "allowed_model_ids": sorted(allowed_ids)},
            )
        expected_revision = (
            ACE_LANGUAGE_MODEL_REVISION
            if "5Hz" in model_id or "5hz" in model_id
            else ACE_PRIMARY_MODEL_REVISION
        )
        if pinned is not None and str(pinned) != expected_revision:
            raise AceStepWorkerError(
                "model installation pinned revision does not match the supported ACE-Step checkpoint",
                details={"expected_revision": expected_revision, "pinned_revision": pinned},
            )
        if observed is not None and not isinstance(observed, str):
            raise AceStepWorkerError("model installation observed revision must be a string or null")
        installation["identity"] = {
            "model_id": model_id,
            "pinned_revision": expected_revision,
            "observed_revision": str(observed) if observed is not None else None,
        }
        installation["model_id"] = model_id
        installation["pinned_revision"] = expected_revision
        installation["observed_revision"] = str(observed) if observed is not None else None
        return profile, installation

    # -- W7 PEFT-LoRA binding -------------------------------------------
    @staticmethod
    def _adapter_source(snapshot: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the asset sub-object from a server adapter snapshot.

        The durable store has used both ``asset`` and ``adapter_asset`` names
        while the W7 contract was being finalized.  Accepting those aliases
        is safe because the caller cannot submit this payload directly: the
        control plane resolves and snapshots an immutable managed asset first.
        """

        for key in ("asset", "adapter_asset", "model_installation_asset"):
            value = snapshot.get(key)
            if isinstance(value, Mapping):
                return value
        return snapshot

    @staticmethod
    def _adapter_field(snapshot: Mapping[str, Any], *names: str) -> Any:
        source = AceStepWorker._adapter_source(snapshot)
        for mapping in (snapshot, source):
            for name in names:
                if name in mapping and mapping.get(name) is not None:
                    return mapping.get(name)
        return None

    @staticmethod
    def _adapter_identity_payload(snapshot: Mapping[str, Any]) -> dict[str, Any]:
        """Extract only stable adapter identity fields for provenance/status."""

        source = AceStepWorker._adapter_source(snapshot)
        identity_raw = source.get("immutable_identity")
        identity = dict(identity_raw) if isinstance(identity_raw, Mapping) else {}
        # Explicit snapshot fields are authoritative over optional manifest
        # metadata; callers cannot override these after server resolution.
        values: dict[str, Any] = {
            "adapter_id": AceStepWorker._adapter_field(
                snapshot, "adapter_id", "name", "adapter_name", "id", "asset_id"
            ),
            "adapter_installation_id": AceStepWorker._adapter_field(
                snapshot, "adapter_installation_id", "installation_id"
            ),
            "adapter_asset_id": AceStepWorker._adapter_field(
                snapshot, "adapter_asset_id", "asset_id", "id"
            ),
            "format": AceStepWorker._adapter_field(snapshot, "format", "adapter_format"),
            "content_sha256": AceStepWorker._adapter_field(
                snapshot, "content_sha256", "sha256", "digest"
            ),
            "base_installation_id": AceStepWorker._adapter_field(
                snapshot, "base_installation_id", "base_model_installation_id"
            ),
            "base_model_id": AceStepWorker._adapter_field(
                snapshot, "base_model_id", "base_model"
            ),
            "base_pinned_revision": AceStepWorker._adapter_field(
                snapshot, "base_pinned_revision", "base_revision"
            ),
            "scale": AceStepWorker._adapter_field(snapshot, "scale", "lora_scale"),
        }
        # Preserve only JSON-safe immutable metadata from the server.  Do not
        # echo paths, manifests, producer fields, or arbitrary objects into
        # model_adapter/provenance.
        for key in (
            "adapter_id",
            "adapter_installation_id",
            "adapter_asset_id",
            "format",
            "content_sha256",
            "base_installation_id",
            "base_model_id",
            "base_pinned_revision",
            "scale",
        ):
            if values.get(key) is None and identity.get(key) is not None:
                values[key] = identity[key]
        return {
            key: value
            for key, value in values.items()
            if value is not None
        }

    @staticmethod
    def _adapter_digest(path: Path) -> tuple[str, int]:
        """Hash one managed file/directory deterministically.

        Directory adapters are hashed as ``relative-path\\0bytes`` records,
        which prevents file-order and filename-collision ambiguity while
        retaining a stable digest for importer-generated snapshots.
        """

        if path.is_symlink():
            raise AceStepWorkerError("adapter asset path may not be a symlink")
        if path.is_file():
            payload = path.read_bytes()
            return hashlib.sha256(payload).hexdigest(), len(payload)
        if not path.is_dir():
            raise AceStepWorkerError("adapter asset path is not a regular file or directory")
        digest = hashlib.sha256()
        total = 0
        files: list[Path] = []
        for candidate in path.rglob("*"):
            if candidate.is_symlink():
                raise AceStepWorkerError("adapter asset directory contains a symlink")
            if candidate.is_file():
                files.append(candidate)
        for candidate in sorted(files, key=lambda item: item.relative_to(path).as_posix()):
            relative = candidate.relative_to(path).as_posix().encode("utf-8")
            payload = candidate.read_bytes()
            digest.update(relative)
            digest.update(b"\0")
            digest.update(payload)
            total += len(payload)
        if not files:
            raise AceStepWorkerError("adapter asset directory is empty")
        return digest.hexdigest(), total

    @staticmethod
    def _adapter_scale_range(profile: Mapping[str, Any], snapshot: Mapping[str, Any]) -> tuple[float, float]:
        capabilities = profile.get("capabilities")
        capabilities = capabilities if isinstance(capabilities, Mapping) else {}
        range_raw = (
            snapshot.get("scale_range")
            or snapshot.get("adapter_scale_range")
            or capabilities.get("adapter_scale_range")
        )
        minimum = snapshot.get("scale_min")
        maximum = snapshot.get("scale_max")
        if isinstance(range_raw, Mapping):
            minimum = range_raw.get("min", range_raw.get("minimum", minimum))
            maximum = range_raw.get("max", range_raw.get("maximum", maximum))
        elif isinstance(range_raw, (tuple, list)) and len(range_raw) == 2:
            minimum, maximum = range_raw
        if minimum is None:
            minimum = capabilities.get("adapter_scale_min", capabilities.get("scale_min", 0.0))
        if maximum is None:
            maximum = capabilities.get("adapter_scale_max", capabilities.get("scale_max", 1.0))
        try:
            minimum_value = float(minimum)
            maximum_value = float(maximum)
        except (TypeError, ValueError) as exc:
            raise AceStepWorkerError("ACE-Step adapter scale range is malformed") from exc
        if not math.isfinite(minimum_value) or not math.isfinite(maximum_value) or minimum_value > maximum_value:
            raise AceStepWorkerError("ACE-Step adapter scale range is not finite or ordered")
        return minimum_value, maximum_value

    def _validate_adapter_snapshot(
        self,
        raw_snapshot: Mapping[str, Any] | None,
        *,
        profile: Mapping[str, Any],
        installation: Mapping[str, Any],
        allow_missing_path: bool = False,
    ) -> dict[str, Any] | None:
        """Validate a server-resolved managed PEFT-LoRA snapshot.

        No caller path or shell command is accepted.  The worker only honors
        a path marked as managed by the importer/store and verifies its digest
        before handing it to ACE's code-owned ``LoraManagerMixin`` methods.
        """

        if raw_snapshot is None:
            return None
        if not isinstance(raw_snapshot, Mapping):
            raise AceStepWorkerError("ACE-Step adapter snapshot must be an object")
        snapshot = dict(raw_snapshot)
        source = self._adapter_source(snapshot)
        format_value = str(self._adapter_field(snapshot, "format", "adapter_format") or "").strip().lower()
        if format_value != "peft-lora":
            raise AceStepWorkerError(
                "ACE-Step supports only peft-lora adapters",
                details={"format": format_value or None, "supported_formats": ["peft-lora"]},
            )
        # Explicit LoKr/LyCORIS markers are rejected even when a malformed
        # snapshot claims to be PEFT-LoRA.  The worker never imports LyCORIS.
        forbidden_text = " ".join(
            str(self._adapter_field(snapshot, key) or "")
            for key in ("adapter_type", "algorithm", "name", "adapter_name", "managed_relpath", "source_locator")
        ).lower()
        if "lokr" in forbidden_text or "lycoris" in forbidden_text:
            raise AceStepWorkerError("LoKr/LyCORIS adapters are not supported")
        asset_kind = self._adapter_field(snapshot, "asset_kind", "kind")
        if asset_kind is not None and str(asset_kind).lower() not in {"adapter", "model_adapter"}:
            raise AceStepWorkerError("adapter asset kind is not supported", details={"asset_kind": asset_kind})
        for key in ("enabled", "usable"):
            value = self._adapter_field(snapshot, key)
            if value is not None and value is not True:
                raise AceStepWorkerError(
                    "the selected adapter installation is disabled or unusable",
                    details={key: value},
                )

        engine_id = self._adapter_field(snapshot, "engine_id")
        if engine_id is not None and str(engine_id) != ACE_ENGINE_ID:
            raise AceStepWorkerError(
                "adapter installation belongs to a different engine",
                details={"expected_engine_id": ACE_ENGINE_ID, "engine_id": engine_id},
            )
        expected_base_installation = str(installation.get("id") or "")
        base_installation = self._adapter_field(
            snapshot, "base_installation_id", "base_model_installation_id"
        )
        if base_installation is None:
            raise AceStepWorkerError("adapter snapshot is missing base_installation_id")
        if str(base_installation) != expected_base_installation:
            raise AceStepWorkerError(
                "adapter base installation does not match selected ACE checkpoint",
                details={"expected_base_installation_id": expected_base_installation, "base_installation_id": base_installation},
            )
        expected_identity_raw = installation.get("identity")
        expected_identity = expected_identity_raw if isinstance(expected_identity_raw, Mapping) else installation
        expected_model_id = str(installation.get("model_id") or expected_identity.get("model_id") or "")
        expected_pin = installation.get("pinned_revision") or expected_identity.get("pinned_revision")
        base_model_id = self._adapter_field(snapshot, "base_model_id", "base_model")
        base_pin = self._adapter_field(snapshot, "base_pinned_revision", "base_revision")
        if base_model_id is not None and str(base_model_id) != expected_model_id:
            raise AceStepWorkerError(
                "adapter base model identity does not match selected ACE checkpoint",
                details={"expected_base_model_id": expected_model_id, "base_model_id": base_model_id},
            )
        if expected_pin is not None and base_pin is not None and str(base_pin) != str(expected_pin):
            raise AceStepWorkerError(
                "adapter base revision does not match selected ACE checkpoint",
                details={"expected_base_pinned_revision": expected_pin, "base_pinned_revision": base_pin},
            )
        capabilities = profile.get("capabilities")
        capabilities = capabilities if isinstance(capabilities, Mapping) else {}
        formats = capabilities.get("adapter_formats")
        if formats is None:
            formats = capabilities.get("supported_adapter_formats")
        if formats is None:
            formats = capabilities.get("adapters")
        if isinstance(formats, str):
            formats = [formats]
        if formats is not None and "peft-lora" not in {str(item).lower() for item in formats}:
            raise AceStepWorkerError(
                "runtime profile does not advertise peft-lora support",
                details={"supported_formats": list(formats) if isinstance(formats, (list, tuple, set)) else formats},
            )
        scale_raw = self._adapter_field(snapshot, "scale", "lora_scale")
        try:
            scale = float(1.0 if scale_raw is None else scale_raw)
        except (TypeError, ValueError) as exc:
            raise AceStepWorkerError("adapter scale must be numeric") from exc
        if not math.isfinite(scale):
            raise AceStepWorkerError("adapter scale must be finite")
        if scale <= 0.0 or scale > 1.0:
            raise AceStepWorkerError("adapter scale must be greater than 0 and at most 1")
        scale_min, scale_max = self._adapter_scale_range(profile, snapshot)
        if scale < scale_min or scale > scale_max:
            raise AceStepWorkerError(
                "adapter scale is outside the advertised runtime range",
                details={"scale": scale, "minimum": scale_min, "maximum": scale_max},
            )

        digest_value = self._adapter_field(snapshot, "content_sha256", "sha256", "digest")
        if not isinstance(digest_value, str) or len(digest_value) != 64:
            raise AceStepWorkerError("adapter snapshot is missing a valid content_sha256 digest")
        digest_value = digest_value.lower()
        if any(char not in "0123456789abcdef" for char in digest_value):
            raise AceStepWorkerError("adapter content_sha256 is not hexadecimal")
        size_raw = self._adapter_field(snapshot, "size_bytes", "content_size_bytes")
        try:
            expected_size = int(size_raw) if size_raw is not None else None
        except (TypeError, ValueError) as exc:
            raise AceStepWorkerError("adapter size_bytes must be an integer") from exc
        if expected_size is not None and expected_size < 0:
            raise AceStepWorkerError("adapter size_bytes must be non-negative")

        managed = self._adapter_field(snapshot, "managed", "managed_asset")
        source_kind = self._adapter_field(snapshot, "source_kind")
        if managed is False or (source_kind is not None and str(source_kind).lower() not in {"managed", "imported"}):
            raise AceStepWorkerError("adapter asset is not a server-managed asset")
        raw_path = self._adapter_field(
            snapshot, "managed_path", "asset_path", "path", "location", "source_locator"
        )
        path: Path | None = None
        if raw_path not in (None, ""):
            try:
                path = Path(str(raw_path)).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                if not allow_missing_path:
                    raise AceStepWorkerError("managed adapter asset path does not exist", cause=exc) from exc
            if path is not None and (path.is_symlink() or not path.is_file() and not path.is_dir()):
                raise AceStepWorkerError("managed adapter asset path is not regular")
        elif not allow_missing_path:
            raise AceStepWorkerError("managed adapter asset path is required")

        if path is not None:
            # PEFT directory shape is intentionally narrow.  Do not accept a
            # full checkpoint or arbitrary extension/command.
            if path.is_dir():
                config_path = path / "adapter_config.json"
                if config_path.is_symlink() or not config_path.is_file():
                    raise AceStepWorkerError("PEFT adapter directory is missing adapter_config.json")
                try:
                    config_data = json.loads(config_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    raise AceStepWorkerError("PEFT adapter_config.json is invalid", cause=exc) from exc
                if not isinstance(config_data, Mapping) or str(config_data.get("peft_type") or "").upper() != "LORA":
                    raise AceStepWorkerError("adapter_config.json is not a PEFT LoRA configuration")
                candidates = [item for item in path.iterdir() if item.is_file() and not item.is_symlink()]
                if not any(item.name == "adapter_model.safetensors" for item in candidates):
                    raise AceStepWorkerError("PEFT adapter directory is missing adapter_model.safetensors")
            elif path.suffix.lower() != ".safetensors":
                raise AceStepWorkerError("PEFT adapter file must be .safetensors")
            elif "model" in path.name.lower() and "adapter" not in path.name.lower() and "lora" not in path.name.lower():
                # Avoid accidentally treating a full checkpoint (for example
                # ``pytorch_model.safetensors``) as an adapter artifact.
                raise AceStepWorkerError("PEFT adapter file name does not identify adapter weights")
            observed_digest, observed_size = self._adapter_digest(path)
            if observed_digest != digest_value:
                raise AceStepWorkerError(
                    "managed adapter integrity check failed",
                    details={"expected_sha256": digest_value, "observed_sha256": observed_digest},
                )
            if expected_size is not None and observed_size != expected_size:
                raise AceStepWorkerError(
                    "managed adapter size check failed",
                    details={"expected_size_bytes": expected_size, "observed_size_bytes": observed_size},
                )
        normalized = dict(snapshot)
        normalized["format"] = "peft-lora"
        normalized["content_sha256"] = digest_value
        normalized["scale"] = scale
        normalized["scale_min"] = scale_min
        normalized["scale_max"] = scale_max
        normalized["base_installation_id"] = str(base_installation)
        normalized["base_model_id"] = expected_model_id
        if expected_pin is not None:
            normalized["base_pinned_revision"] = str(expected_pin)
        if path is not None:
            normalized["managed_path"] = str(path)
        normalized["identity"] = self._adapter_identity_payload(normalized)
        return normalized

    @staticmethod
    def _manager_result_ok(result: Any) -> bool:
        """ACE's pinned manager APIs return human-readable status strings."""

        if isinstance(result, bool):
            return result
        if result is None:
            return True
        text = str(result).strip().lower()
        return text.startswith("✅") or text.startswith("ok") or text in {"true", "loaded", "unloaded"}

    def _lora_status_from_manager(self, manager: Any) -> dict[str, Any]:
        getter = getattr(manager, "get_lora_status", None)
        if not callable(getter):
            raise AceStepWorkerError("ACE-Step LoraManager does not expose get_lora_status")
        try:
            status = getter()
        except Exception as exc:
            raise AceStepWorkerError("ACE-Step LoraManager status check failed", cause=exc) from exc
        if not isinstance(status, Mapping):
            raise AceStepWorkerError("ACE-Step LoraManager returned malformed status")
        return dict(status)

    def _verify_adapter_status(self, status: Mapping[str, Any], snapshot: Mapping[str, Any]) -> dict[str, Any]:
        identity = self._adapter_identity_payload(snapshot)
        adapter_name = str(identity.get("adapter_id") or identity.get("adapter_asset_id") or "")
        active_name = status.get("active_adapter") or status.get("active")
        loaded = bool(status.get("loaded", status.get("lora_loaded", False)))
        active = bool(status.get("active", status.get("use_lora", loaded)))
        if not loaded or not active:
            raise AceStepWorkerError("ACE-Step LoraManager did not activate the selected adapter", details={"status": dict(status)})
        if adapter_name and isinstance(active_name, str) and active_name not in {adapter_name, str(identity.get("adapter_asset_id") or "")}:
            raise AceStepWorkerError(
                "ACE-Step LoraManager activated a different adapter",
                details={"expected_adapter_id": adapter_name, "active_adapter": active_name},
            )
        try:
            observed_scale = float(status.get("scale", status.get("lora_scale", identity.get("scale", 1.0))))
        except (TypeError, ValueError) as exc:
            raise AceStepWorkerError("ACE-Step LoraManager returned malformed adapter scale", cause=exc) from exc
        expected_scale = float(identity.get("scale", 1.0))
        if not math.isfinite(observed_scale) or abs(observed_scale - expected_scale) > 1e-6:
            raise AceStepWorkerError(
                "ACE-Step LoraManager reported a different adapter scale",
                details={"expected_scale": expected_scale, "observed_scale": observed_scale},
            )
        result = dict(identity)
        result["active"] = True
        result["loaded"] = True
        result["scale"] = observed_scale
        result["active_adapter"] = active_name or adapter_name
        return result

    def _bind_adapter(
        self,
        raw_snapshot: Mapping[str, Any] | None,
        *,
        profile: Mapping[str, Any],
        installation: Mapping[str, Any],
        allow_missing_path: bool = False,
    ) -> None:
        snapshot = self._validate_adapter_snapshot(
            raw_snapshot,
            profile=profile,
            installation=installation,
            allow_missing_path=allow_missing_path,
        )
        desired_fingerprint = None
        if snapshot is not None:
            identity = snapshot.get("identity") if isinstance(snapshot.get("identity"), Mapping) else self._adapter_identity_payload(snapshot)
            desired_fingerprint = (
                identity.get("adapter_installation_id"),
                identity.get("adapter_asset_id"),
                identity.get("content_sha256"),
                identity.get("base_installation_id"),
                identity.get("base_model_id"),
                identity.get("base_pinned_revision"),
                float(identity.get("scale", snapshot.get("scale", 1.0))),
            )
        if desired_fingerprint == self._adapter_binding_fingerprint:
            # Keep the exact normalized immutable snapshot but avoid touching
            # PEFT state on every request.
            self._adapter_snapshot = snapshot
            return

        manager = self._lora_manager or self._dit_handler
        if snapshot is None:
            if self._adapter_snapshot is not None and manager is not None:
                unload = getattr(manager, "unload_lora", None)
                if not callable(unload):
                    raise AceStepWorkerError("ACE-Step LoraManager does not expose unload_lora")
                if not self._manager_result_ok(unload()):
                    raise AceStepWorkerError("ACE-Step LoraManager failed to unload adapter")
                status = self._lora_status_from_manager(manager)
                if bool(status.get("loaded", status.get("lora_loaded", False))):
                    raise AceStepWorkerError("ACE-Step LoraManager still reports an adapter after unload", details={"status": status})
            self._adapter_snapshot = None
            self._model_adapter = None
            self._adapter_binding_fingerprint = None
            self._adapter_status = {"loaded": False, "active": False, "active_adapter": None, "scale": 1.0, "adapters": []}
            return

        if manager is None and not self._test_mode:
            raise AceStepWorkerError("ACE-Step LoraManager is unavailable in the selected runtime")
        if self._test_mode:
            identity = self._adapter_identity_payload(snapshot)
            name = str(identity.get("adapter_id") or identity.get("adapter_asset_id") or "adapter")
            status = {
                "loaded": True,
                "active": True,
                "active_adapter": name,
                "scale": float(snapshot.get("scale", 1.0)),
                "adapters": [name],
                "format": "peft-lora",
            }
            self._adapter_snapshot = snapshot
            self._model_adapter = self._verify_adapter_status(status, snapshot)
            self._adapter_status = status
            self._adapter_binding_fingerprint = desired_fingerprint
            return

        # A switch is explicit: remove all previous adapters before loading the
        # requested managed asset, so adapter A can never stick to a base-only
        # or adapter-B run.
        if self._adapter_snapshot is not None:
            unload = getattr(manager, "unload_lora", None)
            if not callable(unload) or not self._manager_result_ok(unload()):
                raise AceStepWorkerError("ACE-Step LoraManager failed to clear the previous adapter")
        raw_path = snapshot.get("managed_path")
        if not isinstance(raw_path, str) or not raw_path:
            raise AceStepWorkerError("validated adapter snapshot has no managed path")
        adapter_name = str(
            snapshot.get("adapter_name")
            or snapshot.get("name")
            or snapshot.get("adapter_id")
            or snapshot.get("asset_id")
            or snapshot.get("id")
            or "adapter"
        )
        loader = getattr(manager, "add_lora", None)
        if callable(loader):
            try:
                result = loader(raw_path, adapter_name=adapter_name)
            except TypeError:
                result = loader(raw_path, adapter_name)
        else:
            loader = getattr(manager, "load_lora", None)
            if not callable(loader):
                raise AceStepWorkerError("ACE-Step LoraManager does not expose a PEFT-LoRA load API")
            result = loader(raw_path)
        if not self._manager_result_ok(result):
            raise AceStepWorkerError("ACE-Step LoraManager failed to load the managed adapter", details={"result": self._safe_text(result)})
        select = getattr(manager, "set_active_lora_adapter", None)
        if callable(select) and not self._manager_result_ok(select(adapter_name)):
            raise AceStepWorkerError("ACE-Step LoraManager failed to select the managed adapter")
        scale_setter = getattr(manager, "set_lora_scale", None)
        if not callable(scale_setter):
            raise AceStepWorkerError("ACE-Step LoraManager does not expose set_lora_scale")
        try:
            result = scale_setter(adapter_name, float(snapshot["scale"]))
        except TypeError:
            result = scale_setter(float(snapshot["scale"]))
        if not self._manager_result_ok(result):
            raise AceStepWorkerError("ACE-Step LoraManager failed to set adapter scale")
        toggle = getattr(manager, "set_use_lora", None)
        if callable(toggle) and not self._manager_result_ok(toggle(True)):
            raise AceStepWorkerError("ACE-Step LoraManager failed to enable adapter")
        status = self._lora_status_from_manager(manager)
        self._adapter_snapshot = snapshot
        self._model_adapter = self._verify_adapter_status(status, snapshot)
        self._adapter_status = status
        self._adapter_binding_fingerprint = desired_fingerprint

    @staticmethod
    def _cuda_preflight(torch_module: Any, device: str) -> dict[str, Any]:
        try:
            index = int(device.split(":", 1)[1]) if ":" in device else 0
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
                raise AceStepWorkerError("CUDA is unavailable in the selected ACE-Step runtime", details=result)
            if index >= count:
                raise AceStepWorkerError("selected CUDA device index is out of range", details={**result, "index": index})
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
                    result["bf16_available"] = bool(checker())
            return result
        except AceStepWorkerError:
            raise
        except Exception as exc:
            raise AceStepWorkerError("ACE-Step CUDA preflight failed", details={"device": device, "error": str(exc)}, cause=exc) from exc

    @staticmethod
    def _component_identity(installation: Mapping[str, Any], model_id: str, revision: str | None) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "pinned_revision": revision,
            "observed_revision": installation.get("observed_revision"),
        }

    @staticmethod
    def _read_installation_marker(
        directory: Path | None,
        *,
        engine_id: str,
        installation_id: str,
        model_id: str,
        pinned_revision: str | None,
    ) -> str | None:
        """Read a trusted local snapshot marker without fabricating identity.

        Markers are written only by an operator/runtime verifier after a
        pinned Hugging Face snapshot has been materialized.  A marker with a
        mismatched engine, installation, model, or pin is ignored so a copied
        directory cannot spoof provenance.  An absent marker remains a
        truthful ``None`` observation.
        """

        if directory is None:
            return None
        marker = directory / ".localmusicstudio-installation.json"
        try:
            if marker.is_symlink() or not marker.is_file():
                return None
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        if not isinstance(data, Mapping):
            return None
        if str(data.get("engine_id") or "") != str(engine_id):
            return None
        if str(data.get("installation_id") or "") != str(installation_id):
            return None
        if str(data.get("model_id") or "") != str(model_id):
            return None
        marker_pin = data.get("pinned_revision")
        if pinned_revision is not None and marker_pin is not None and str(marker_pin) != str(pinned_revision):
            return None
        observed = data.get("observed_revision") or marker_pin
        if not isinstance(observed, str) or not observed.strip():
            return None
        return observed.strip()

    def _model_location(self, installation: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[str, Path | None]:
        source = str(config.get("model_source") or installation.get("source") or "local").lower()
        configured = (
            config.get("local_path")
            or installation.get("location")
            or os.getenv("ACESTEP_MODEL_PATH")
            or os.getenv("ACESTEP_XL_MODEL_PATH")
        )
        if source == "local":
            if configured is None:
                raise AceStepWorkerError(
                    "a local ACE-Step model path is required",
                    details={"action": "configure_model_location", "model_id": installation.get("model_id")},
                )
            path = Path(str(configured)).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise AceStepWorkerError("the configured ACE-Step model directory does not exist", details={"path": str(path)}, cause=exc) from exc
            if path.is_symlink() or resolved.is_symlink() or not resolved.is_dir():
                raise AceStepWorkerError("the configured ACE-Step model path is not a regular directory", details={"path": str(resolved)})
            return str(resolved), resolved
        if source == "hub":
            # A hub identity may be materialized locally without changing the
            # immutable catalog pin.  Prefer the explicit operator path when
            # present; otherwise let the upstream handler resolve its cache.
            if configured:
                path = Path(str(configured)).expanduser()
                if not path.is_absolute():
                    path = Path.cwd() / path
                try:
                    resolved = path.resolve(strict=True)
                except (OSError, RuntimeError):
                    resolved = None
                if resolved is not None and resolved.is_dir() and not path.is_symlink():
                    return str(resolved), resolved
            return str(installation.get("model_id")), None
        raise AceStepWorkerError("ACE-Step model installation source must be local or hub", details={"source": source})

    def _load_real_service(
        self,
        model_ref: str,
        *,
        local_dir: Path | None,
        config: Mapping[str, Any],
        language_model_dir: Path | None = None,
    ) -> None:
        """Initialize the official ACE-Step handlers, imported only in child."""

        # Keep local references even when a handler only partially
        # initializes.  Some ACE-Step versions allocate CUDA state before
        # returning ``ok=False`` or raising; the references are needed by the
        # failure cleanup path below.
        dit: Any | None = None
        lm: Any | None = None
        failure_stage: str | None = "import"
        # These values are also used when optional ACE dependencies are
        # missing, before the normal model-location setup below has run.
        device = self._device
        project_root: str | None = None

        try:
            from acestep.handler import AceStepHandler  # type: ignore
            from acestep.llm_inference import LLMHandler  # type: ignore
        except ImportError as exc:
            raise AceStepWorkerError(
                "ACE-Step runtime is not installed in the selected environment; run setup_worker_env",
                details={"action": "install_acestep_environment", "backend": "pt"},
                cause=exc,
            ) from exc

        device = self._device
        offload = self._effective_memory_mode in {"cpu_offload", "aggressive"}
        # The upstream service API resolves the DiT checkpoint as
        # ``<checkpoints_dir>/<config_path>``.  LocalMusicStudio catalog rows
        # point at the concrete XL directory, so pass its parent as the
        # checkpoint root and use the directory name as config_path.  This
        # keeps separately managed XL and LM component directories supported
        # without copying multi-gigabyte weights or exposing host paths over
        # the worker protocol.
        if local_dir is not None:
            project_root = str(local_dir.parent)
            dit_config_path = local_dir.name
        else:
            project_root = model_ref
            dit_config_path = "acestep-v15-xl-sft"
        checkpoint_dir = str(
            language_model_dir.parent
            if language_model_dir is not None
            else (local_dir.parent if local_dir is not None else project_root)
        )
        lm_model_path = (
            language_model_dir.name
            if language_model_dir is not None
            else "acestep-5Hz-lm-4B"
        )
        # All failures before the LM constructor belong to the DiT/component
        # stage (including a missing local component snapshot).
        failure_stage = "dit"
        try:
            # Upstream service helpers may print banners/progress to stdout;
            # redirect those diagnostics so protocol framing remains valid.
            with redirect_stdout(sys.stderr):
                previous_checkpoints_dir = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
                try:
                    if local_dir is not None:
                        os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(local_dir.parent)
                    if local_dir is not None:
                        # The upstream helper's default MAIN_MODEL_COMPONENTS
                        # is tuned to its bundled Turbo/1.7B distribution and
                        # would otherwise trigger an unpinned auto-download
                        # even when the selected XL + 4B components are
                        # present.  Replace it only for this initialization
                        # call with the exact catalog-selected components;
                        # missing files then fail closed instead of silently
                        # fetching another model family/revision.
                        from acestep import model_downloader as _model_downloader  # type: ignore

                        required_components = [
                            dit_config_path,
                            "vae",
                            "Qwen3-Embedding-0.6B",
                            lm_model_path,
                        ]
                        missing_components = [
                            name
                            for name in required_components
                            if not (local_dir.parent / name).is_dir()
                        ]
                        if missing_components:
                            raise AceStepWorkerError(
                                "selected ACE-Step component directories are missing",
                                details={"missing_components": missing_components},
                            )
                        previous_components = list(_model_downloader.MAIN_MODEL_COMPONENTS)
                        _model_downloader.MAIN_MODEL_COMPONENTS = required_components
                    else:
                        _model_downloader = None
                        previous_components = None
                    dit = AceStepHandler()
                    try:
                        dit_status, dit_ok = dit.initialize_service(
                            project_root=project_root,
                            config_path=dit_config_path,
                            device=device,
                            offload_to_cpu=offload,
                        )
                    finally:
                        if _model_downloader is not None and previous_components is not None:
                            _model_downloader.MAIN_MODEL_COMPONENTS = previous_components
                    if not dit_ok:
                        raise AceStepWorkerError(
                            "ACE-Step DiT initialization was not successful",
                            details={
                                "stage": "dit",
                                "status": self._safe_text(dit_status),
                                "device": device,
                                "memory_mode": self._effective_memory_mode,
                                "config_path": dit_config_path,
                            },
                        )
                finally:
                    if local_dir is not None:
                        if previous_checkpoints_dir is None:
                            os.environ.pop("ACESTEP_CHECKPOINTS_DIR", None)
                        else:
                            os.environ["ACESTEP_CHECKPOINTS_DIR"] = previous_checkpoints_dir
                failure_stage = "lm"
                lm = LLMHandler()
                lm_status, lm_ok = lm.initialize(
                    checkpoint_dir=checkpoint_dir,
                    lm_model_path=lm_model_path,
                    backend="pt",
                    device=device,
                    offload_to_cpu=offload,
                    dtype=None,
                )
                if not lm_ok:
                    raise AceStepWorkerError(
                        "ACE-Step language-model initialization was not successful",
                        details={
                            "stage": "lm",
                            "status": self._safe_text(lm_status),
                            "device": device,
                            "memory_mode": self._effective_memory_mode,
                            "model_path": lm_model_path,
                        },
                    )
        except Exception as exc:
            # Handler cleanup is deliberately best effort and isolated from
            # the original error.  ``_load`` imported torch before invoking
            # this method, so use an already-loaded module when available;
            # avoid importing a heavyweight optional dependency merely to
            # report a missing ACE installation.
            try:
                self._cleanup_partial_handlers(
                    dit,
                    lm,
                    torch_module=sys.modules.get("torch"),
                )
            except Exception:
                # A future handler implementation (or a test double) may
                # still escape the helper's defensive guards.  Never let a
                # cleanup regression replace the original load failure.
                pass
            failure_details: dict[str, Any] = {
                "action": "verify_acestep_snapshot_and_runtime",
                # This is backend/internal diagnostic context.  It is not a
                # new public path input and remains available for operators
                # without changing the user-facing error message.
                "model_path": project_root or str(getattr(self, "_model_id", "ACE-Step")),
                "device": device,
                "memory_mode": self._effective_memory_mode,
            }
            if failure_stage is not None:
                failure_details["stage"] = failure_stage
            # Preserve component status/stage and any other structured fields
            # in the nested error; _error_payload will also promote the four
            # stable diagnostics to the outer envelope for supervisors that
            # only inspect top-level details.
            if isinstance(exc, AceStepWorkerError) and isinstance(exc.details, Mapping):
                for key in ("status", "stage", "device", "memory_mode"):
                    if key in exc.details:
                        failure_details[key] = self._safe_json_value(exc.details[key])
            raise AceStepWorkerError(
                "ACE-Step service initialization failed",
                details=failure_details,
                cause=exc,
            ) from exc
        self._dit_handler = dit
        self._llm_handler = lm
        self._pipe = dit
        self._lora_manager = dit

    def _load(self, message: ProtocolMessage) -> None:
        with self._lifecycle_lock:
            profile, installation = self._validate_binding(message.payload)
            config_raw = message.payload.get("config")
            config = dict(config_raw) if isinstance(config_raw, Mapping) else {}
            # Test mode is dependency-free but still exercises the complete
            # adapter validation/binding contract.  Set it before resolving the
            # optional managed asset so tests may provide a deterministic
            # snapshot without materializing multi-gigabyte checkpoints.
            requested_test_mode = bool(config.get("test_mode")) or os.getenv("ACESTEP_TEST_MODE", "").strip().lower() in {"1", "true", "yes"}
            self._test_mode = requested_test_mode
            if str(config.get("backend") or "pt").lower() != "pt" or bool(config.get("use_vllm", False)):
                raise AceStepWorkerError(
                    "ACE-Step integration supports only the PT backend; vLLM is not enabled",
                    details={"backend": config.get("backend"), "use_vllm": config.get("use_vllm", False)},
                )
            effective_profile = dict(profile)
            for key in ("device", "dtype", "memory_mode"):
                if config.get(key) is not None:
                    effective_profile[key] = config[key]
            self._device = str(effective_profile.get("device") or "cuda")
            self._dtype = str(effective_profile.get("dtype") or "bfloat16")
            self._requested_memory_mode = str(effective_profile.get("memory_mode") or "full")
            if self._requested_memory_mode == "auto":
                self._requested_memory_mode = "full"
            if self._requested_memory_mode not in {"full", "cpu_offload", "aggressive"}:
                raise AceStepWorkerError("unsupported ACE-Step memory mode", details={"memory_mode": self._requested_memory_mode})
            self._effective_memory_mode = self._requested_memory_mode
            source = str(config.get("model_source") or installation.get("source") or "local").lower()
            location_hint = config.get("local_path") or installation.get("location") or os.getenv("ACESTEP_MODEL_PATH")
            current_key = self._installation.get("location")
            desired_key = str(Path(str(location_hint)).expanduser().resolve(strict=False)) if location_hint else None
            can_reuse = bool(
                self.loaded
                and (self._pipe is not None or self._test_mode)
                and str(self._installation.get("source") or "local").lower() == source
                and current_key == desired_key
                and self._device == str(self._profile.get("device") or self._device)
                and self._dtype == str(self._profile.get("dtype") or self._dtype)
                and self._model_id == str(installation.get("model_id"))
            )
            if can_reuse:
                # Adapter changes are intentionally orthogonal to the base
                # model.  Reuse the resident service and only switch/unload
                # through the code-owned LoraManager APIs.
                adapter_raw = message.payload.get("adapter_snapshot")
                if adapter_raw is None:
                    adapter_raw = message.payload.get("adapter")
                if adapter_raw is None:
                    adapter_raw = config.get("adapter_snapshot") or config.get("adapter")
                self._bind_adapter(
                    adapter_raw if isinstance(adapter_raw, Mapping) else None,
                    profile=profile,
                    installation=installation,
                    allow_missing_path=self._test_mode,
                )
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
            if self.loaded:
                self._unload(make_message(MessageType.UNLOAD, request_id=message.request_id, payload={}), emit=False)

            self._profile = profile
            self._installation = installation
            self._model_id = str(installation.get("model_id") or ACE_PRIMARY_MODEL_ID)
            self._pinned_model_revision = str(installation.get("pinned_revision")) if installation.get("pinned_revision") is not None else None
            self._observed_model_revision = str(installation.get("observed_revision")) if installation.get("observed_revision") is not None else None
            self._runtime_revision = self._observed_runtime()
            # A reload must not retain component observations from a prior
            # installation.  Reset both component descriptors before applying
            # the selected load payload.
            self._primary_model = {}
            self._language_model = {}
            self._primary_model = self._component_identity(installation, ACE_PRIMARY_MODEL_ID, ACE_PRIMARY_MODEL_REVISION)
            components_raw = installation.get("components")
            if not isinstance(components_raw, Mapping):
                components_raw = message.payload.get("components") or message.payload.get("component_installations")
            if isinstance(components_raw, Mapping):
                primary_raw = components_raw.get("primary")
                language_raw = components_raw.get("language_model") or components_raw.get("language")
                if isinstance(primary_raw, Mapping):
                    self._primary_model.update(dict(primary_raw))
                if isinstance(language_raw, Mapping):
                    self._language_model = dict(language_raw)
            if not self._language_model:
                # The language model is a distinct pinned component; never
                # inherit the primary XL installation's observed revision.
                self._language_model = {
                    "model_id": ACE_LANGUAGE_MODEL_ID,
                    "pinned_revision": ACE_LANGUAGE_MODEL_REVISION,
                    "observed_revision": None,
                }

            if self._test_mode:
                self._preflight = {
                    "cuda_available": True,
                    "gpu_count": 1,
                    "selected_device": self._device,
                    "gpu_name": "test-gpu",
                    "total_vram_bytes": 0,
                    "free_vram_bytes": 0,
                    "torch_version": None,
                    "cuda_runtime_version": None,
                    "bf16_available": self._dtype.lower() in {"bfloat16", "bf16"},
                }
            else:
                try:
                    import torch  # type: ignore
                except ImportError as exc:
                    raise AceStepWorkerError(
                        "PyTorch is not installed in the selected ACE-Step environment",
                        details={"action": "install_acestep_environment"},
                        cause=exc,
                    ) from exc
                self._preflight = self._cuda_preflight(torch, self._device)
                _model_ref, local_dir = self._model_location(installation, config)
                language_dir: Path | None = None
                if isinstance(components_raw, Mapping):
                    language_raw = components_raw.get("language_model") or components_raw.get("language")
                    if isinstance(language_raw, Mapping):
                        raw_location = language_raw.get("location")
                        if raw_location:
                            candidate = Path(str(raw_location)).expanduser()
                            if not candidate.is_absolute():
                                candidate = Path.cwd() / candidate
                            try:
                                language_dir = candidate.resolve(strict=True)
                            except (OSError, RuntimeError) as exc:
                                raise AceStepWorkerError("the configured ACE-Step language-model directory does not exist", details={"path": str(candidate)}, cause=exc) from exc
                            if language_dir.is_symlink() or not language_dir.is_dir():
                                raise AceStepWorkerError("the configured ACE-Step language-model path is not a regular directory", details={"path": str(language_dir)})
                if language_dir is None:
                    raw_location = os.getenv("ACESTEP_LM_MODEL_PATH")
                    if raw_location:
                        candidate = Path(raw_location).expanduser()
                        if not candidate.is_absolute():
                            candidate = Path.cwd() / candidate
                        try:
                            resolved = candidate.resolve(strict=True)
                        except (OSError, RuntimeError) as exc:
                            raise AceStepWorkerError("the configured ACE-Step language-model directory does not exist", details={"path": str(candidate)}, cause=exc) from exc
                        if resolved.is_symlink() or not resolved.is_dir():
                            raise AceStepWorkerError("the configured ACE-Step language-model path is not a regular directory", details={"path": str(resolved)})
                        language_dir = resolved
                if language_dir is None and local_dir is not None:
                    sibling = local_dir.parent / "acestep-5Hz-lm-4B"
                    if sibling.is_dir() and not sibling.is_symlink():
                        language_dir = sibling.resolve(strict=True)
                # A verified local marker upgrades the worker observation from
                # ``None`` to the exact pinned snapshot revision.  Without a
                # matching marker the observation intentionally remains null.
                primary_observed = self._read_installation_marker(
                    local_dir,
                    engine_id=ACE_ENGINE_ID,
                    installation_id=str(installation.get("id") or ""),
                    model_id=self._model_id,
                    pinned_revision=self._pinned_model_revision,
                )
                if primary_observed is not None:
                    self._observed_model_revision = primary_observed
                    self._primary_model["observed_revision"] = primary_observed
                language_raw = (
                    components_raw.get("language_model") or components_raw.get("language")
                    if isinstance(components_raw, Mapping)
                    else None
                )
                if language_dir is not None:
                    language_raw = language_raw if isinstance(language_raw, Mapping) else {}
                    language_identity = language_raw.get("identity") if isinstance(language_raw.get("identity"), Mapping) else {}
                    language_id = str(language_raw.get("id") or "ace-step-1.5.lm-4b")
                    language_model_id = str(
                        language_raw.get("model_id")
                        or language_identity.get("model_id")
                        or ACE_LANGUAGE_MODEL_ID
                    )
                    language_pin = (
                        language_raw.get("pinned_revision")
                        or language_identity.get("pinned_revision")
                        or ACE_LANGUAGE_MODEL_REVISION
                    )
                    language_observed = self._read_installation_marker(
                        language_dir,
                        engine_id=ACE_ENGINE_ID,
                        installation_id=language_id,
                        model_id=language_model_id,
                        pinned_revision=str(language_pin) if language_pin is not None else None,
                    )
                    if language_observed is not None:
                        self._language_model["observed_revision"] = language_observed
                self._load_real_service(_model_ref, local_dir=local_dir, config=config, language_model_dir=language_dir)
            adapter_raw = message.payload.get("adapter_snapshot")
            if adapter_raw is None:
                adapter_raw = message.payload.get("adapter")
            if adapter_raw is None:
                adapter_raw = config.get("adapter_snapshot") or config.get("adapter")
            self._bind_adapter(
                adapter_raw if isinstance(adapter_raw, Mapping) else None,
                profile=profile,
                installation=installation,
                allow_missing_path=self._test_mode,
            )
            self.loaded = True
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

    def _unload(self, message: ProtocolMessage, *, emit: bool = True) -> None:
        with self._lifecycle_lock:
            if self._active_run_id is not None:
                raise AceStepWorkerError("cannot unload while ACE-Step generation is active", details={"run_id": self._active_run_id})
            dit, lm, pipe = self._dit_handler, self._llm_handler, self._pipe
            # Clear PEFT state before tearing down the base handlers.  This is
            # best-effort during shutdown, but an explicit adapter unload must
            # never leave stale bookkeeping that could stick to the next base
            # load.
            if self._adapter_snapshot is not None and dit is not None:
                unload = getattr(dit, "unload_lora", None)
                if callable(unload):
                    try:
                        unload()
                    except Exception:
                        pass
            self._dit_handler = None
            self._llm_handler = None
            self._pipe = None
            self._lora_manager = None
            self.loaded = False
            self._adapter_snapshot = None
            self._model_adapter = None
            self._adapter_binding_fingerprint = None
            self._adapter_status = {
                "loaded": False,
                "active": False,
                "active_adapter": None,
                "scale": 1.0,
                "adapters": [],
            }
            for value in (dit, lm, pipe):
                if value is None:
                    continue
                for method_name in ("cleanup", "shutdown", "unload"):
                    method = getattr(value, method_name, None)
                    if callable(method):
                        try:
                            method()
                        except Exception:
                            pass
                        break
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if emit:
                self._write(
                    make_message(
                        MessageType.UNLOADED,
                        request_id=message.request_id,
                        payload={"loaded": False, "pid": os.getpid()},
                    )
                )

    # -- managed inputs / output --------------------------------------
    @staticmethod
    def _validate_descriptor(stage_dir: Path, descriptor: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
        relative = str(descriptor.get("relative_path") or "")
        candidate = relative.replace("\\", "/")
        parts = candidate.split("/")
        if not candidate or candidate.startswith("/") or any(part in {"", ".", ".."} for part in parts) or ":" in candidate:
            raise AceStepWorkerError("managed input descriptor has an unsafe relative path")
        if not candidate.startswith("inputs/"):
            raise AceStepWorkerError("managed input descriptor must remain beneath inputs/")
        path = (stage_dir / Path(candidate)).resolve(strict=False)
        try:
            path.relative_to(stage_dir.resolve())
        except ValueError as exc:
            raise AceStepWorkerError("managed input descriptor escapes the run staging directory") from exc
        current = stage_dir.resolve()
        for part in Path(candidate).parts:
            current = current / part
            if current.is_symlink():
                raise AceStepWorkerError("managed input descriptor points through a symlink")
        if not path.is_file() or path.is_symlink():
            raise AceStepWorkerError("managed input file is missing")
        expected_size = int(descriptor.get("size_bytes") or 0)
        expected_hash = str(descriptor.get("sha256") or "").lower()
        observed_size = path.stat().st_size
        observed_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_size != observed_size or expected_hash != observed_hash:
            raise AceStepWorkerError(
                "managed input integrity check failed",
                details={"expected_size_bytes": expected_size, "observed_size_bytes": observed_size, "expected_sha256": expected_hash, "observed_sha256": observed_hash},
            )
        return path, dict(descriptor)

    def _input_descriptors(self, payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        raw = payload.get("inputs")
        if raw is None:
            raw = payload.get("input_descriptors")
        if isinstance(raw, Mapping):
            return {str(key): value for key, value in raw.items() if isinstance(value, Mapping)}
        if isinstance(raw, list):
            result: dict[str, Mapping[str, Any]] = {}
            for item in raw:
                if isinstance(item, Mapping):
                    result[str(item.get("key") or item.get("name") or "source")] = item
            return result
        return {}

    @staticmethod
    def _task_kind(task: Mapping[str, Any]) -> str:
        raw = task.get("task_type") or task.get("type") or task.get("id") or "ace-step-1.5.text2music"
        value = _TASK_SUFFIXES.get(str(raw))
        if value is None:
            raise AceStepWorkerError("unsupported ACE-Step task type", details={"task_type": raw, "supported": sorted(_TASK_SUFFIXES)})
        return value

    @staticmethod
    def _duration(task: Mapping[str, Any], *, default: float = 10.0) -> float:
        raw = task.get("duration")
        if raw is None:
            raw = task.get("audio_duration")
        if raw is None:
            raw = task.get("duration_seconds")
        try:
            value = float(raw if raw is not None else default)
        except (TypeError, ValueError) as exc:
            raise AceStepWorkerError("ACE-Step task duration must be numeric") from exc
        if not math.isfinite(value) or value <= 0 or value > 600:
            raise AceStepWorkerError("ACE-Step task duration is outside the supported range", details={"duration": value})
        return value

    def _validate_inputs_and_range(
        self,
        *,
        stage_dir: Path,
        task: Mapping[str, Any],
        kind: str,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        descriptors = self._input_descriptors(payload)
        source_id = task.get("source_artifact_id")
        if kind in {"cover", "repaint"} and (not isinstance(source_id, str) or not source_id.strip()):
            raise AceStepWorkerError(
                f"ACE-Step {kind} requires source_artifact_id",
                details={"task_type": kind},
            )
        source_descriptor: dict[str, Any] | None = None
        if source_id is not None:
            source = descriptors.get("source") or descriptors.get("audio")
            if not isinstance(source, Mapping):
                raise AceStepWorkerError("ACE-Step source artifact was not staged by the control plane")
            if str(source.get("artifact_id")) != str(source_id):
                raise AceStepWorkerError("managed source descriptor artifact id does not match task source_artifact_id")
            path, source_descriptor = self._validate_descriptor(stage_dir, source)
            if str(source.get("media_type") or "audio/wav") != "audio/wav":
                raise AceStepWorkerError("ACE-Step reference input must be audio/wav")
            try:
                with wave.open(str(path), "rb") as handle:
                    duration = handle.getnframes() / float(handle.getframerate() or 1)
            except Exception as exc:
                raise AceStepWorkerError("ACE-Step source input is not a valid WAV") from exc
            start = task.get("repainting_start")
            if start is None:
                start = task.get("repaint_start_seconds", task.get("source_start_seconds"))
            end = task.get("repainting_end")
            if end is None:
                end = task.get("repaint_end_seconds", task.get("source_end_seconds"))
            if kind == "repaint":
                if start is None or end is None:
                    raise AceStepWorkerError("ACE-Step repaint requires a start and end range")
                try:
                    start_value, end_value = float(start), float(end)
                except (TypeError, ValueError) as exc:
                    raise AceStepWorkerError("ACE-Step repaint range must be numeric") from exc
                if not (0 <= start_value < end_value <= duration):
                    raise AceStepWorkerError(
                        "ACE-Step repaint range is outside the source audio",
                        details={"start": start_value, "end": end_value, "source_duration": duration},
                    )
            # Cover/repaint preserve source duration unless an explicit task
            # validator in the catalog already constrained it.
            if kind in {"cover", "repaint"}:
                task_duration = self._duration(task, default=duration)
                if abs(task_duration - duration) > 1e-3:
                    raise AceStepWorkerError(
                        "ACE-Step reference task duration must match source audio duration",
                        details={"requested_duration": task_duration, "source_duration": duration},
                    )
        return descriptors, source_descriptor

    @staticmethod
    def _to_numpy(audio: Any) -> Any:
        value = audio
        for method_name in ("detach", "cpu", "numpy"):
            method = getattr(value, method_name, None)
            if callable(method):
                value = method()
        try:
            import numpy as np

            return np.asarray(value)
        except Exception as exc:
            raise AceStepWorkerError("ACE-Step returned an invalid audio tensor", cause=exc) from exc

    @classmethod
    def _stereo_pcm16(cls, audio: Any) -> tuple[bytes, int]:
        import numpy as np

        array = cls._to_numpy(audio)
        if array.size == 0:
            raise AceStepWorkerError("ACE-Step returned an empty audio tensor")
        while array.ndim > 2:
            array = array[0]
        if array.ndim == 1:
            channels = np.repeat(array[None, :], 2, axis=0)
        elif array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
            channels = array
        else:
            channels = array.T
        if channels.shape[0] == 1:
            channels = np.repeat(channels, 2, axis=0)
        channels = channels[:2]
        values = np.asarray(channels, dtype=np.float32)
        if not np.isfinite(values).all() or values.shape[1] <= 0:
            raise AceStepWorkerError("ACE-Step returned non-finite or empty audio samples")
        interleaved = (np.clip(values, -1.0, 1.0).T * 32767.0).round().astype("<i2")
        return interleaved.tobytes(order="C"), int(interleaved.shape[0])

    @staticmethod
    def _wav_bytes(pcm_payload: bytes, *, sample_rate: int) -> bytes:
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(int(sample_rate))
            handle.writeframes(pcm_payload)
        return output.getvalue()

    @staticmethod
    def _test_audio(*, seed: int, duration: float, sample_rate: int = 48000) -> tuple[bytes, int]:
        # Dependency-free deterministic stereo tone used by protocol tests and
        # setup smoke checks.  Production loads never enable this mode.
        frames = max(1, int(round(duration * sample_rate)))
        frequency = 220.0 + (int(seed) % 400)
        amplitude = 0.15
        data = bytearray()
        for index in range(frames):
            sample = int(max(-1.0, min(1.0, amplitude * math.sin(2.0 * math.pi * frequency * index / sample_rate))) * 32767)
            packed = struct.pack("<h", sample)
            data.extend(packed)
            data.extend(packed)
        return bytes(data), frames

    def _real_generate(self, task: Mapping[str, Any], *, source_path: Path | None, run_dir: Path) -> tuple[Any, int, float]:
        try:
            from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore
        except ImportError as exc:
            raise AceStepWorkerError("ACE-Step inference API is unavailable in the selected environment", cause=exc) from exc
        kind = self._task_kind(task)
        seed = int(task.get("seed")) if task.get("seed") is not None else random.SystemRandom().randint(0, MAX_SAFE_SEED)
        duration = self._duration(task)
        kwargs: dict[str, Any] = {
            "caption": str(task.get("caption") or task.get("prompt") or ""),
            "lyrics": str(task.get("lyrics") or ""),
            "task_type": kind,
            "duration": duration,
            "inference_steps": int(task.get("inference_steps") or task.get("steps") or task.get("num_inference_steps") or 8),
            "guidance_scale": float(task.get("guidance_scale") or 7.0),
            "seed": seed,
        }
        # Forward every supported typed ACE control explicitly.  The control
        # plane validates the public task schema; the worker is responsible
        # for preserving those values at the upstream API boundary rather than
        # silently discarding them.
        for key in (
            "bpm",
            "keyscale",
            "timesignature",
            "vocal_language",
            "instrumental",
            "thinking",
            "lm_temperature",
            "lm_cfg_scale",
            "lm_top_k",
            "lm_top_p",
            "lm_negative_prompt",
            "use_cot_metas",
            "use_cot_caption",
            "use_cot_language",
            "instruction",
            "shift",
            "cfg_interval_start",
            "cfg_interval_end",
        ):
            if task.get(key) is not None:
                kwargs[key] = task[key]
        if source_path is not None:
            kwargs["src_audio"] = str(source_path)
        for key in ("repainting_start", "repainting_end", "audio_cover_strength"):
            if task.get(key) is not None:
                kwargs[key] = task[key]
        if task.get("repaint_start_seconds") is not None:
            kwargs["repainting_start"] = task["repaint_start_seconds"]
        if task.get("repaint_end_seconds") is not None:
            kwargs["repainting_end"] = task["repaint_end_seconds"]
        try:
            params = GenerationParams(**kwargs)
            generation_config = GenerationConfig(batch_size=1, seeds=[seed], use_random_seed=False, audio_format="wav")
            started = time.perf_counter()
            with redirect_stdout(sys.stderr):
                result = generate_music(self._dit_handler, self._llm_handler, params, generation_config, save_dir=str(run_dir))
            elapsed = time.perf_counter() - started
        except Exception as exc:
            raise AceStepWorkerError("ACE-Step generation failed", details={"task_type": kind}, cause=exc) from exc
        sample_rate = 48000
        audio = result
        if isinstance(result, Mapping):
            audio = result.get("audio") or result.get("audios") or result.get("wav") or result
            sample_rate = int(result.get("sampling_rate") or result.get("sample_rate") or sample_rate)
        elif isinstance(result, (tuple, list)):
            if result:
                audio = result[0]
            if len(result) > 1 and isinstance(result[1], (int, float)):
                sample_rate = int(result[1])
        # The pinned ACE inference API returns GenerationResult.audios as a
        # list of dictionaries containing both a CPU tensor and the saved WAV
        # path.  Do not feed the dictionary itself into numpy (which produces
        # an opaque shape/index error); prefer the tensor and fall back to the
        # verified WAV path when an embedding omits it.
        audios_value = getattr(result, "audios", None)
        if isinstance(audios_value, (tuple, list)) and audios_value:
            first_audio = audios_value[0]
            if isinstance(first_audio, Mapping):
                if first_audio.get("tensor") is not None:
                    audio = first_audio["tensor"]
                else:
                    audio_path = first_audio.get("path")
                    if audio_path:
                        path = Path(str(audio_path)).expanduser().resolve(strict=True)
                        if path.is_symlink() or not path.is_file():
                            raise AceStepWorkerError("ACE-Step returned an invalid audio path")
                        with wave.open(str(path), "rb") as handle:
                            sample_rate = int(handle.getframerate())
                            channels = int(handle.getnchannels())
                            width = int(handle.getsampwidth())
                            frames = int(handle.getnframes())
                            raw = handle.readframes(frames)
                        if channels <= 0 or width != 2:
                            raise AceStepWorkerError("ACE-Step returned a non-PCM16 audio file")
                        import numpy as np

                        audio = np.frombuffer(raw, dtype="<i2").reshape(frames, channels).T
            else:
                audio = first_audio
            if isinstance(first_audio, Mapping):
                sample_rate = int(first_audio.get("sample_rate") or sample_rate)
        for name in ("audio", "waveform"):
            value = getattr(result, name, None)
            if value is not None:
                audio = value[0] if isinstance(value, (tuple, list)) else value
                break
        return audio, sample_rate, elapsed

    def _stage_manifest(
        self,
        *,
        run_id: str,
        stage_dir: Path,
        wav_bytes: bytes,
        frames: int,
        sample_rate: int,
        source_descriptor: Mapping[str, Any] | None,
        take_index: int = 0,
    ) -> dict[str, Any]:
        if self.staging_root is not None:
            try:
                stage_dir.relative_to(self.staging_root)
            except ValueError as exc:
                raise AceStepWorkerError("worker stage path is outside the staging root") from exc
        if stage_dir.is_symlink() or not stage_dir.is_dir():
            raise AceStepWorkerError("worker stage directory is missing or symlinked")
        relative_path = "song.wav" if take_index == 0 else f"song-{take_index}.wav"
        path = stage_dir / relative_path
        if path.exists() and path.is_symlink():
            raise AceStepWorkerError("worker stage artifact path is symlinked")
        temporary = stage_dir / f".song-{os.getpid()}-{random.getrandbits(64):016x}.tmp"
        try:
            temporary.write_bytes(wav_bytes)
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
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
        lineage: dict[str, Any] = {}
        artifact: dict[str, Any] = {
            "id": "audio.primary" if take_index == 0 else f"audio.take-{take_index}",
            "key": "audio.primary" if take_index == 0 else f"audio.take-{take_index}",
            "kind": "audio",
            "media_type": "audio/wav",
            "relative_path": relative_path,
            "sha256": hashlib.sha256(wav_bytes).hexdigest(),
            "size_bytes": len(wav_bytes),
            "audio": audio,
            "take_index": take_index,
            "lineage": lineage,
        }
        if source_descriptor is not None:
            artifact["parent_artifact_id"] = source_descriptor.get("artifact_id")
            artifact["parent_run_id"] = source_descriptor.get("parent_run_id")
        manifest = {"schema_version": 1, "run_id": run_id, "artifacts": [artifact]}
        try:
            from ..staging import StagingManifest

            return StagingManifest.model_validate(manifest).model_dump(mode="json")
        except ValidationError as exc:
            raise AceStepWorkerError("ACE-Step staging manifest is malformed", cause=exc) from exc

    def _execute(self, message: ProtocolMessage) -> None:
        payload = dict(message.payload)
        run_id = str(payload.get("run_id") or "")
        stage_raw = payload.get("stage_dir")
        task_raw = payload.get("task")
        if not run_id or not isinstance(stage_raw, str) or not stage_raw.strip() or not isinstance(task_raw, Mapping):
            raise AceStepWorkerError("ACE-Step execute requires run_id, stage_dir, and task")
        stage_dir = Path(stage_raw).expanduser().resolve(strict=False)
        task = dict(task_raw)
        kind = self._task_kind(task)
        descriptors, source_descriptor = self._validate_inputs_and_range(stage_dir=stage_dir, task=task, kind=kind, payload=payload)
        source_path: Path | None = None
        source_raw = descriptors.get("source") or descriptors.get("audio")
        if isinstance(source_raw, Mapping):
            source_path, _ = self._validate_descriptor(stage_dir, source_raw)
        with self._active_lock:
            if self._active_run_id is not None:
                raise AceStepWorkerError("ACE-Step worker is already generating", details={"active_run_id": self._active_run_id})
            self._active_run_id = run_id
        started = time.perf_counter()
        # Optional run-scoped CUDA peak telemetry.  It is reported only when
        # the backend exposes both reset/max APIs around this generation; a
        # missing/ambiguous measurement remains ``None`` rather than a
        # misleading preflight free-memory estimate.
        cuda_peak_memory_bytes: int | None = None
        torch_for_peak: Any | None = None
        peak_measurement_enabled = False
        if not self._test_mode:
            try:
                import torch as _torch  # type: ignore

                cuda = getattr(_torch, "cuda", None)
                reset_peak = getattr(cuda, "reset_peak_memory_stats", None)
                max_allocated = getattr(cuda, "max_memory_allocated", None)
                is_available = getattr(cuda, "is_available", None)
                available = bool(is_available()) if callable(is_available) else False
                if available and callable(reset_peak) and callable(max_allocated):
                    reset_peak(self._device)
                    torch_for_peak = _torch
                    peak_measurement_enabled = True
            except Exception:
                torch_for_peak = None
                peak_measurement_enabled = False
        try:
            if not self.loaded:
                raise AceStepWorkerError("ACE-Step model is not loaded", details={"run_id": run_id})
            requested_seed = task.get("seed")
            resolved_seed = int(requested_seed) if requested_seed is not None else random.SystemRandom().randint(0, MAX_SAFE_SEED)
            num_takes = int(task.get("num_takes") or 1)
            if num_takes < 1 or num_takes > 8:
                raise AceStepWorkerError("ACE-Step num_takes is outside the supported range", details={"num_takes": num_takes})
            resolved_seeds = [min(MAX_SAFE_SEED, resolved_seed + index) for index in range(num_takes)]
            source_duration = None
            if source_descriptor is not None and isinstance(source_descriptor.get("audio"), Mapping):
                source_duration = source_descriptor["audio"].get("duration")
            duration = self._duration(
                task,
                default=float(source_duration) if source_duration is not None else 10.0,
            )
            if self._test_mode:
                generated_wavs: list[tuple[bytes, int, int]] = []
                for take_index, take_seed in enumerate(resolved_seeds):
                    pcm, frames = self._test_audio(seed=take_seed, duration=duration)
                    generated_wavs.append((self._wav_bytes(pcm, sample_rate=48000), frames, 48000))
                generation_seconds = time.perf_counter() - started
                warnings: list[Any] = [{"code": "test_mode", "message": "ACE-Step test audio path was used"}]
            else:
                generated_wavs = []
                generation_seconds = 0.0
                warnings = []
                for take_index, take_seed in enumerate(resolved_seeds):
                    take_task = dict(task)
                    take_task["seed"] = take_seed
                    audio, sample_rate, elapsed = self._real_generate(
                        take_task,
                        source_path=source_path,
                        run_dir=stage_dir,
                    )
                    pcm, frames = self._stereo_pcm16(audio)
                    generated_wavs.append((self._wav_bytes(pcm, sample_rate=sample_rate), frames, int(sample_rate)))
                    generation_seconds += float(elapsed or 0.0)
            if peak_measurement_enabled and torch_for_peak is not None:
                try:
                    value = int(torch_for_peak.cuda.max_memory_allocated(self._device))
                    if value >= 0:
                        cuda_peak_memory_bytes = value
                except Exception:
                    cuda_peak_memory_bytes = None
            manifest_artifacts: list[dict[str, Any]] = []
            for take_index, (encoded, frames, sample_rate) in enumerate(generated_wavs):
                single_manifest = self._stage_manifest(
                    run_id=run_id,
                    stage_dir=stage_dir,
                    wav_bytes=encoded,
                    frames=frames,
                    sample_rate=sample_rate,
                    source_descriptor=source_descriptor,
                    take_index=take_index,
                )
                manifest_artifacts.extend(single_manifest["artifacts"])
            try:
                from ..staging import StagingManifest

                manifest = StagingManifest.model_validate(
                    {"schema_version": 1, "run_id": run_id, "artifacts": manifest_artifacts}
                ).model_dump(mode="json")
            except ValidationError as exc:
                raise AceStepWorkerError("ACE-Step staging manifest is malformed", cause=exc) from exc
            effective_payload = dict(task)
            effective_payload["task_type"] = f"ace-step-1.5.{kind}"
            effective_payload["seed"] = resolved_seed
            effective_payload["resolved_seeds"] = resolved_seeds
            effective_payload["num_takes"] = num_takes
            effective_payload["duration"] = duration
            effective_payload.setdefault("backend", "pt")
            effective = {
                "worker_pid": os.getpid(),
                "device": self._device,
                "dtype": self._dtype,
                "memory_mode": self._effective_memory_mode,
                "requested_memory_mode": self._requested_memory_mode,
                "resolved_seed": resolved_seed,
                "resolved_seeds": resolved_seeds,
                "generation_seconds": float(generation_seconds or (time.perf_counter() - started)),
                "runtime_package": self._runtime_revision.get("package_name", "ace-step"),
                "runtime_version": self._runtime_revision.get("observed_version"),
                "runtime_pinned_revision": self._runtime_revision.get("pinned_revision"),
                "runtime_observed_revision": self._runtime_revision.get("observed_revision"),
                "python_executable": sys.executable,
                "adapter_id": self.adapter_id,
                "model_id": self._model_id,
                "model_pinned_revision": self._pinned_model_revision,
                "model_observed_revision": self._observed_model_revision,
                "component_models": {
                    "primary": dict(self._primary_model),
                    "language_model": dict(self._language_model),
                },
                "model_adapter": (
                    dict(self._model_adapter)
                    if self._model_adapter is not None
                    else None
                ),
                "torch_version": self._preflight.get("torch_version"),
                "gpu_name": self._preflight.get("gpu_name"),
                "gpu_count": self._preflight.get("gpu_count"),
                "total_vram_bytes": self._preflight.get("total_vram_bytes"),
                "free_vram_bytes": self._preflight.get("free_vram_bytes"),
                "cuda_runtime_version": self._preflight.get("cuda_runtime_version"),
                "bf16_available": self._preflight.get("bf16_available"),
                "cuda_peak_memory_bytes": cuda_peak_memory_bytes,
                "task_type": f"ace-step-1.5.{kind}",
            }
            self._write(
                make_message(
                    MessageType.RESULT,
                    request_id=message.request_id,
                    payload={
                        "run_id": run_id,
                        "manifest": manifest,
                        "effective_compute": effective,
                        "effective_payload": effective_payload,
                        "warnings": warnings,
                    },
                )
            )
        finally:
            with self._active_lock:
                self._active_run_id = None

    # -- command dispatch ---------------------------------------------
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
                raise AceStepWorkerError("ACE-Step model is not loaded")
            threading.Thread(
                target=self._run_execute_guarded,
                args=(message,),
                daemon=True,
                name=f"acestep-run-{message.payload.get('run_id', '')}",
            ).start()
            return
        if message.type is MessageType.CANCEL:
            run_id = str(message.payload.get("run_id") or "")
            with self._active_lock:
                active = self._active_run_id
            if active is not None and active == run_id:
                # Generation itself is not safely interruptible; the
                # supervisor's force path is the sole owner allowed to
                # terminate this child.  Return a truthful capability error.
                self._send_error(
                    AceStepWorkerError(
                        "ACE-Step generation requires owned-process termination",
                        details={"run_id": run_id, "interruptible": False, "supports_terminate": True, "cancel_strategy": "terminate_owned"},
                    ),
                    request_id=message.request_id,
                    run_id=run_id,
                )
            else:
                self._send_error(AceStepWorkerError("requested ACE-Step run is not active", details={"run_id": run_id}), request_id=message.request_id, run_id=run_id)
            return
        if message.type is MessageType.SHUTDOWN:
            with self._active_lock:
                if self._active_run_id is not None:
                    raise AceStepWorkerError("cannot shut down while ACE-Step generation is active", details={"run_id": self._active_run_id})
            if self.loaded:
                self._unload(make_message(MessageType.UNLOAD, request_id=message.request_id, payload={}), emit=False)
            self.closed = True
            self._write(make_message(MessageType.SHUTDOWN_ACK, request_id=message.request_id, payload={"shutdown": True}))
            return
        raise AceStepWorkerError("unsupported ACE-Step worker command", details={"type": message.type.value})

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
    return AceStepWorker().run()


if __name__ == "__main__":  # pragma: no cover - exercised in child process
    raise SystemExit(main())


__all__ = ["AceStepWorker", "AceStepWorkerError", "main"]
