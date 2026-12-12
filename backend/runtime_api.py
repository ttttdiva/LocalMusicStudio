"""Control-plane API and orchestration for optional isolated workers."""

from __future__ import annotations

import asyncio
import io
import json
import math
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .engine_contracts import (
    ExecutionResult,
    GeneratedArtifact,
    ModelIdentity,
    ModelInstallation,
    ProvenanceRecord,
    RunEnvelope,
    RuntimeCapabilities,
    RuntimeProfile,
    RuntimeRevision,
)
from .errors import UnsupportedCapabilityError
from .execution import ExecutionQueue, ExecutionRun
from .schemas import JobStatus
from .resource_scheduler import ResourceLease, ResourceScheduler, resource_key_for_profile
from .runtime_protocol import ProtocolIdentityError
from .staging import StagedArtifact, StagingManager, StagingManifest, StagingValidationError
from .worker_supervisor import (
    WorkerSupervisor,
    WorkerBusyError,
    WorkerCancelError,
    WorkerCrashError,
    WorkerSupervisorError,
    WorkerUnavailableError,
)


_UNSET = object()


class RuntimeActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: dict[str, Any] = Field(default_factory=dict)


class RuntimeStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str
    engine_id: str
    execution_mode: str
    available: bool
    status: dict[str, Any]


class RuntimeExecuteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    profile_id: str
    lease_id: str
    manifest: StagingManifest
    artifacts: list[dict[str, Any]]
    effective_compute: dict[str, Any] = Field(default_factory=dict)
    # Engine workers may normalize defaults or expand a task-specific request
    # (for example ACE-Step cover/repaint parameters).  Keep this additive so
    # legacy MiniMax/reference workers that omit the fields remain valid.
    effective_payload: dict[str, Any] = Field(default_factory=dict)
    warnings: list[Any] = Field(default_factory=list)
    # Immutable server-resolved adapter binding echoed for run/provenance
    # consumers.  ``None`` is explicit for base-only runs.
    adapter_snapshot: dict[str, Any] | None = None
    model_adapter: dict[str, Any] | None = None


class RuntimeManager:
    """Own supervisors, scheduler leases, and staging for runtime profiles."""

    def __init__(
        self,
        *,
        domain_store: Any,
        history_store: Any | None = None,
        staging_root: str | Path | None = None,
        scheduler: ResourceScheduler | None = None,
        worker_factory: Callable[[RuntimeProfile], WorkerSupervisor] | None = None,
        adapter_asset_root: str | Path | None = None,
        startup_timeout: float = 10.0,
        request_timeout: float = 300.0,
        resource_timeout: float = 30.0,
        max_restarts: int = 1,
    ) -> None:
        self.domain_store = domain_store
        self.history_store = history_store
        root = Path(staging_root).expanduser().resolve() if staging_root is not None else Path(tempfile.gettempdir()) / "localmusicstudio-staging"
        self.staging = StagingManager(root)
        self.scheduler = scheduler or ResourceScheduler(default_gpu_capacity=1)
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.resource_timeout = max(0.1, float(resource_timeout))
        self.max_restarts = max_restarts
        self.worker_factory = worker_factory
        self.adapter_asset_root = (
            Path(adapter_asset_root).expanduser().resolve(strict=False)
            if adapter_asset_root is not None
            else None
        )
        self._supervisors: dict[str, WorkerSupervisor] = {}
        self._profile_fingerprints: dict[str, tuple[Any, ...]] = {}
        self._queues: dict[str, ExecutionQueue] = {}
        self._loaded: set[str] = set()
        self._loaded_pids: dict[str, int | None] = {}
        self._loaded_installations: dict[str, tuple[Any, ...]] = {}
        # Adapter bindings have an independent cache/fingerprint.  Changing a
        # PEFT-LoRA asset or scale must not force a base checkpoint reload, but
        # must always trigger an explicit worker switch/unload.
        self._loaded_adapters: dict[str, tuple[Any, ...] | None] = {}
        self._pending_cancels: set[str] = set()
        self._lock = threading.RLock()
        # Reconcile only durable metadata.  No recovered PID is signalled or
        # terminated; a new supervisor must be explicitly created by the
        # injected factory before any process is touched.
        reconcile = getattr(self.domain_store, "reconcile_runtime_instances", None)
        if callable(reconcile):
            try:
                reconcile()
            except Exception:
                # A runtime metadata repair must not make the control plane
                # unconstructable; normal catalog/run recovery remains the
                # authoritative startup gate.
                pass

    @staticmethod
    def _runtime_state(status: Mapping[str, Any], *, loaded: bool | None = None) -> str:
        state = str(status.get("state") or "stopped")
        if state in {"crashed", "unavailable"}:
            return "crashed" if state == "crashed" else "stopped"
        if state in {"busy", "executing"}:
            return "executing"
        if state in {"loading"}:
            return "ready_loaded" if loaded else "ready_unloaded"
        if state in {"unloading"}:
            return "unloading"
        if state in {"ready", "ready_loaded"}:
            return "ready_loaded" if loaded else "ready_unloaded"
        if state in {"cancelling"}:
            return "cancelling"
        return "stopped" if state in {"stopped", "closed"} else "ready_unloaded"

    def _persist_instance(
        self,
        profile: RuntimeProfile,
        supervisor: Any,
        *,
        state: str | None = None,
        event_type: str | None = None,
        active_run_id: str | None | object = _UNSET,
        error: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        status_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Project supervisor metadata into one durable instance/event row."""

        store = self.domain_store
        status_value = status_override if status_override is not None else getattr(supervisor, "status", None)
        try:
            status_value = status_value() if callable(status_value) else status_value
        except Exception:
            status_value = None
        if status_value is None:
            getter = getattr(supervisor, "status_dict", None)
            try:
                status_value = getter() if callable(getter) else {}
            except Exception:
                status_value = {}
        if hasattr(status_value, "as_dict"):
            status = status_value.as_dict()
        elif isinstance(status_value, Mapping):
            status = dict(status_value)
        else:
            status = {}
        instance_id = status.get("instance_id")
        if not instance_id:
            # A custom test factory may not expose the optional metadata. Do
            # not manufacture a durable row that cannot be tied to a child.
            return None
        target_state = state or self._runtime_state(status, loaded=(profile.id in self._loaded))
        error_payload = dict(error) if error is not None else status.get("last_error")
        event_data = dict(data or {})
        if status.get("python_executable") is not None:
            # Runtime-instance schemas from W3 do not require a dedicated
            # executable column; retain the observed interpreter in the
            # durable event/data envelope as well as runtime_identity.
            event_data.setdefault("python_executable", status.get("python_executable"))
        kwargs = {
            "instance_id": str(instance_id),
            "engine_id": profile.engine_id,
            "profile_id": profile.id,
            "adapter_id": profile.adapter_id,
            # WorkerSupervisor clears ``pid`` after exit but keeps
            # ``last_pid`` so durable history retains which child instance
            # produced the lifecycle events.
            "pid": status.get("pid") or status.get("last_pid"),
            "protocol_version": status.get("protocol_version"),
            "python_version": status.get("python_version"),
            "runtime_identity": status.get("runtime_identity") if isinstance(status.get("runtime_identity"), Mapping) else {},
            "state": target_state,
            "active_run_id": (
                status.get("active_run_id")
                if active_run_id is _UNSET
                else active_run_id
            ),
            "exit_code": status.get("exit_code"),
            "crash_code": status.get("crash_code"),
            "error": error_payload if isinstance(error_payload, Mapping) else None,
            "event_type": event_type or target_state,
            "data": event_data or None,
        }
        try:
            current = store.get_runtime_instance(str(instance_id))
        except Exception:
            current = None
        if current is None:
            creator = getattr(store, "create_runtime_instance", None)
            if not callable(creator):
                return None
            return creator(**kwargs)
        # Durable terminal rows are historical process identities.  A status
        # projection can observe a freshly-created supervisor (or a stale
        # in-memory status) with the same instance id and a different
        # lifecycle state; never rewrite that historical row in place.  A
        # replacement child receives a new instance id and therefore creates
        # a new durable row normally.
        if (
            isinstance(current, Mapping)
            and current.get("state") in {"stopped", "crashed", "interrupted"}
            and target_state != current.get("state")
        ):
            return dict(current)
        updater = getattr(store, "update_runtime_instance", None)
        if not callable(updater):
            return current
        # Existing rows retain immutable identity values; only lifecycle and
        # observations change after process creation.
        return updater(
            str(instance_id),
            state=target_state,
            pid=kwargs["pid"],
            protocol_version=kwargs["protocol_version"],
            python_version=kwargs["python_version"],
            runtime_identity=kwargs["runtime_identity"],
            active_run_id=kwargs["active_run_id"],
            exit_code=kwargs["exit_code"],
            crash_code=kwargs["crash_code"],
            error=kwargs["error"],
            event_type=kwargs["event_type"],
            data=data,
        )

    @staticmethod
    def _load_error_payload(exc: BaseException) -> dict[str, Any]:
        """Build one durable, detail-preserving load failure payload."""

        payload: dict[str, Any] = {
            "message": str(exc) or type(exc).__name__,
            "code": getattr(exc, "code", "runtime_worker_error"),
        }
        details = getattr(exc, "details", None)
        if isinstance(details, Mapping):
            # Keep the complete structured envelope.  WorkerSupervisor
            # flattens child ERROR.details, so ACE-Step diagnostics such as
            # status/stage/device/memory_mode remain directly addressable;
            # nested values are retained as-is for compatibility.
            payload["details"] = dict(details)
            for key in ("status", "stage", "device", "memory_mode"):
                if key in details and key not in payload:
                    payload[key] = details[key]
        return payload

    def _clear_loaded_cache(self, profile_id: str) -> None:
        with self._lock:
            self._loaded.discard(profile_id)
            self._loaded_pids.pop(profile_id, None)
            self._loaded_installations.pop(profile_id, None)
            self._loaded_adapters.pop(profile_id, None)

    def _record_load_failure(
        self,
        profile: RuntimeProfile,
        supervisor: Any,
        exc: BaseException,
        *,
        event_type: str = "load_failed",
    ) -> str:
        """Persist a failed load without poisoning a healthy child.

        A validated child ``ERROR`` is request-scoped.  When the supervisor
        reports that its channel is still ``ready``, the durable instance is
        therefore returned to ``ready_unloaded`` and can be retried.  Any
        channel/process failure, unavailable worker, or identity mismatch is
        durable ``crashed``.  The loaded caches are cleared for both paths so
        an installation that did not finish loading can never be reused.
        """

        self._clear_loaded_cache(profile.id)
        worker_state = ""
        try:
            status_value = getattr(supervisor, "status", None)
            status_value = status_value() if callable(status_value) else status_value
            if hasattr(status_value, "state"):
                worker_state = str(getattr(status_value, "state") or "")
            elif isinstance(status_value, Mapping):
                worker_state = str(status_value.get("state") or "")
            if not worker_state:
                getter = getattr(supervisor, "status_dict", None)
                observed = getter() if callable(getter) else {}
                if isinstance(observed, Mapping):
                    worker_state = str(observed.get("state") or "")
        except Exception:
            worker_state = ""

        # WorkerUnavailableError is itself a WorkerSupervisorError, but it is
        # a control/channel failure rather than a child request ERROR.  The
        # same applies to explicit crash and identity errors.
        request_scoped = (
            (isinstance(exc, WorkerSupervisorError) or getattr(exc, "code", None) == "unsupported_capability")
            and not isinstance(
                exc,
                (WorkerCrashError, WorkerUnavailableError, ProtocolIdentityError),
            )
            and worker_state == "ready"
        )
        target_state = "ready_unloaded" if request_scoped else "crashed"
        if target_state == "crashed" and worker_state not in {"crashed", "unavailable", "stopped"}:
            # A durable crash denotes an unusable child identity.  Tear down
            # a still-live process (for example an identity mismatch raised
            # after a successful protocol reply) so a retry starts a fresh
            # instance instead of attempting to resurrect a terminal row.
            stopper = getattr(supervisor, "stop", None)
            if callable(stopper):
                try:
                    stopper()
                except Exception:
                    pass
        # A request-scoped adapter/load rejection can happen while a healthy
        # base checkpoint is already resident (for example switching from
        # adapter A to an invalid adapter B).  The durable lifecycle graph
        # intentionally does not permit ready_loaded -> ready_unloaded in one
        # edge.  Emit the unload edge first and ask the child to clear state so
        # the next request cannot inherit a sticky adapter.
        if target_state == "ready_unloaded":
            try:
                current = getattr(self.domain_store, "latest_runtime_instance", lambda _id: None)(profile.id)
            except Exception:
                current = None
            if isinstance(current, Mapping) and current.get("state") == "ready_loaded":
                try:
                    self._persist_instance(
                        profile,
                        supervisor,
                        state="unloading",
                        event_type=f"{event_type}_unloading",
                        active_run_id=None,
                    )
                    supervisor.unload({"reason": "load_rejected"})
                except Exception as unload_exc:
                    target_state = "crashed"
                    exc = unload_exc
        self._persist_instance(
            profile,
            supervisor,
            state=target_state,
            event_type=event_type,
            error=self._load_error_payload(exc),
            active_run_id=None,
        )
        return target_state

    @staticmethod
    def _profile_fingerprint(profile: RuntimeProfile) -> tuple[Any, ...]:
        """Fields that determine worker identity and launch semantics."""
        return (
            profile.id,
            profile.engine_id,
            profile.adapter_id,
            profile.execution_mode,
            profile.runtime_kind,
            profile.environment,
            profile.python_executable,
            profile.resource_class,
            profile.device_family,
            profile.device,
            profile.dtype,
            profile.memory_mode,
            profile.max_concurrency,
            profile.reserved_vram_gb,
            profile.vram_headroom_gb,
            profile.exclusive_device,
            json.dumps(profile.capabilities or {}, sort_keys=True, separators=(",", ":")),
        )

    @staticmethod
    def _installation_fingerprint(
        installation: Mapping[str, Any] | None,
    ) -> tuple[Any, ...]:
        value = dict(installation or {})
        identity = value.get("identity") if isinstance(value.get("identity"), Mapping) else {}
        return (
            value.get("id"),
            value.get("engine_id"),
            value.get("model_id") or identity.get("model_id"),
            value.get("source"),
            value.get("location"),
            value.get("pinned_revision") or identity.get("pinned_revision"),
            value.get("observed_revision") or identity.get("observed_revision"),
        )

    @staticmethod
    def _adapter_fingerprint(
        adapter_snapshot: Mapping[str, Any] | None,
    ) -> tuple[Any, ...] | None:
        """Return a cache key independent from the loaded base checkpoint."""

        if adapter_snapshot is None:
            return None
        value = dict(adapter_snapshot)
        nested = value.get("asset") or value.get("adapter_asset")
        if isinstance(nested, Mapping):
            source = dict(nested)
        else:
            source = value
        identity = source.get("immutable_identity")
        identity = identity if isinstance(identity, Mapping) else {}
        def pick(*names: str) -> Any:
            for mapping in (value, source, identity):
                for name in names:
                    if mapping.get(name) is not None:
                        return mapping.get(name)
            return None
        return (
            pick("adapter_installation_id", "installation_id"),
            pick("adapter_asset_id", "asset_id", "id"),
            pick("adapter_id", "adapter_name", "name"),
            pick("format", "adapter_format"),
            pick("content_sha256", "sha256", "digest"),
            pick("base_installation_id", "base_model_installation_id"),
            pick("base_model_id", "base_model"),
            pick("base_pinned_revision", "base_revision"),
            pick("scale", "lora_scale"),
        )

    @staticmethod
    def _normalize_adapter_snapshot(
        adapter_snapshot: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if adapter_snapshot is None:
            return None
        if not isinstance(adapter_snapshot, Mapping):
            raise WorkerSupervisorError("adapter snapshot must be an object")
        # Defensive JSON-shaped copy: no host object/path references are kept
        # in the runtime cache.  The worker performs the authoritative digest
        # and base-identity validation before loading.
        try:
            value = json.loads(
                json.dumps(dict(adapter_snapshot), ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise WorkerSupervisorError("adapter snapshot is not JSON serializable") from exc
        if not isinstance(value, dict):
            raise WorkerSupervisorError("adapter snapshot must be an object")
        return value

    def _prepare_adapter_snapshot(
        self,
        adapter_snapshot: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Attach the server-owned absolute managed path when needed.

        Catalog/API payloads expose only a relative ``managed_relpath``.  A
        caller cannot choose the destination; this control-plane helper joins
        that relative value to the app-owned asset root before the worker sees
        it.  Direct embedders may still provide an already-resolved managed
        path, which is revalidated by the worker.
        """

        normalized = self._normalize_adapter_snapshot(adapter_snapshot)
        if normalized is None:
            return None
        # Always derive the absolute path from the server-owned root when a
        # relative managed path is present.  A caller-supplied managed_path is
        # never authoritative and is overwritten (or rejected below).
        relative = normalized.get("managed_relpath")
        if isinstance(relative, str) and relative and self.adapter_asset_root is not None:
            rel_parts = relative.replace("\\", "/").split("/")
            if any(part in {"", ".", ".."} for part in rel_parts) or ":" in relative or relative.startswith(("/", "\\")):
                raise WorkerSupervisorError("runtime adapter managed_relpath is invalid")
            candidate = (self.adapter_asset_root / Path(relative)).resolve(strict=False)
            try:
                candidate.relative_to(self.adapter_asset_root)
            except ValueError as exc:
                raise WorkerSupervisorError("managed adapter path escapes the server asset root") from exc
            normalized["managed_path"] = str(candidate)
        nested = normalized.get("asset") or normalized.get("adapter_asset")
        if isinstance(nested, Mapping) and not normalized.get("managed_path"):
            relative = nested.get("managed_relpath")
            if isinstance(relative, str) and relative and self.adapter_asset_root is not None and not normalized.get("managed_path"):
                rel_parts = relative.replace("\\", "/").split("/")
                if any(part in {"", ".", ".."} for part in rel_parts) or ":" in relative or relative.startswith(("/", "\\")):
                    raise WorkerSupervisorError("runtime adapter managed_relpath is invalid")
                candidate = (self.adapter_asset_root / Path(relative)).resolve(strict=False)
                try:
                    candidate.relative_to(self.adapter_asset_root)
                except ValueError as exc:
                    raise WorkerSupervisorError("managed adapter path escapes the server asset root") from exc
                normalized["managed_path"] = str(candidate)
                normalized["managed_relpath"] = relative.replace("\\", "/")
        return normalized

    @classmethod
    def _validate_server_adapter_snapshot(
        cls,
        adapter_snapshot: Mapping[str, Any] | None,
        *,
        profile: RuntimeProfile,
        installation: ModelInstallation,
    ) -> dict[str, Any] | None:
        """Validate control-plane adapter invariants before child dispatch.

        The child repeats these checks against the managed bytes.  Keeping a
        small server-side gate avoids queueing obviously unsupported MiniMax
        requests and prevents mutable caller dictionaries from becoming part
        of an envelope/cache key.
        """

        normalized = cls._normalize_adapter_snapshot(adapter_snapshot)
        if normalized is None:
            return None
        if normalized.get("managed_path") and not normalized.get("managed_relpath"):
            raise WorkerSupervisorError(
                "runtime adapter managed_path must be derived from a managed_relpath"
            )
        if not normalized.get("adapter_installation_id") or not normalized.get("adapter_asset_id"):
            raise WorkerSupervisorError(
                "runtime adapter snapshot must identify a managed installation and asset"
            )
        source = normalized.get("asset") or normalized.get("adapter_asset")
        source = source if isinstance(source, Mapping) else normalized
        format_value = str(source.get("format") or normalized.get("format") or "").lower()
        if format_value != "peft-lora":
            raise WorkerSupervisorError(
                "runtime adapter format is unsupported",
                details={"format": format_value or None, "supported_formats": ["peft-lora"]},
            )
        if str(source.get("asset_kind") or normalized.get("asset_kind") or "adapter").lower() != "adapter":
            raise WorkerSupervisorError("runtime adapter asset_kind is unsupported")
        for flag in ("enabled", "usable"):
            if flag in normalized and normalized.get(flag) is not True:
                raise WorkerSupervisorError(
                    "runtime adapter installation is disabled or unusable",
                    details={flag: normalized.get(flag)},
                )
            if flag in source and source.get(flag) is not True:
                raise WorkerSupervisorError(
                    "runtime adapter installation is disabled or unusable",
                    details={flag: source.get(flag)},
                )
        source_installation_id = source.get("installation_id") or source.get("adapter_installation_id")
        if source_installation_id is not None and str(source_installation_id) != str(normalized.get("adapter_installation_id")):
            raise WorkerSupervisorError("runtime adapter asset does not belong to the selected installation")
        nested_installation = normalized.get("adapter_installation") or normalized.get("installation")
        if isinstance(nested_installation, Mapping):
            if nested_installation.get("enabled") is False or nested_installation.get("usable") is False:
                raise WorkerSupervisorError(
                    "runtime adapter installation is disabled or unusable",
                    details={
                        "enabled": nested_installation.get("enabled"),
                        "usable": nested_installation.get("usable"),
                    },
                )
        forbidden = " ".join(
            str(normalized.get(key) or source.get(key) or "")
            for key in ("adapter_type", "algorithm", "name", "adapter_name", "managed_relpath", "source_locator")
        ).lower()
        if "lokr" in forbidden or "lycoris" in forbidden:
            raise UnsupportedCapabilityError("LoKr/LyCORIS adapters are not supported")
        if profile.engine_id != "ace-step-1.5":
            # RuntimeManager is intentionally generic, but only ACE's
            # allow-listed worker owns adapter semantics today.
            raise UnsupportedCapabilityError(
                "runtime profile does not support model adapters",
                details={"engine_id": profile.engine_id, "capability": "peft-lora"},
            )
        capabilities = dict(profile.capabilities or {})
        formats = capabilities.get("adapter_formats") or capabilities.get("supported_adapter_formats")
        if isinstance(formats, str):
            formats = [formats]
        if formats is not None and "peft-lora" not in {str(item).lower() for item in formats}:
            raise UnsupportedCapabilityError(
                "runtime profile does not advertise peft-lora support",
                details={"supported_formats": formats},
            )
        base_id = source.get("base_installation_id") or normalized.get("base_installation_id")
        if base_id is None:
            raise WorkerSupervisorError("runtime adapter snapshot is missing base_installation_id")
        if str(base_id) != str(installation.id):
            raise WorkerSupervisorError(
                "runtime adapter base installation does not match selected model",
                details={"expected_base_installation_id": installation.id, "base_installation_id": base_id},
            )
        expected_identity = installation.identity
        base_model_id = source.get("base_model_id") or normalized.get("base_model_id")
        if base_model_id is not None and str(base_model_id) != str(expected_identity.model_id):
            raise WorkerSupervisorError(
                "runtime adapter base model does not match selected model",
                details={"expected_base_model_id": expected_identity.model_id, "base_model_id": base_model_id},
            )
        base_pin = source.get("base_pinned_revision") or normalized.get("base_pinned_revision")
        expected_pin = installation.pinned_revision or expected_identity.pinned_revision
        if expected_pin is not None and base_pin is not None and str(base_pin) != str(expected_pin):
            raise WorkerSupervisorError(
                "runtime adapter base revision does not match selected model",
                details={"expected_base_pinned_revision": expected_pin, "base_pinned_revision": base_pin},
            )
        digest_value = source.get("content_sha256") or source.get("sha256") or normalized.get("content_sha256") or normalized.get("sha256")
        if not isinstance(digest_value, str) or len(digest_value) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in digest_value
        ):
            raise WorkerSupervisorError("runtime adapter snapshot is missing a valid content_sha256 digest")
        normalized["content_sha256"] = digest_value.lower()
        scale_raw = source.get("scale")
        if scale_raw is None:
            scale_raw = normalized.get("scale", 1.0)
        try:
            scale = float(scale_raw)
        except (TypeError, ValueError) as exc:
            raise WorkerSupervisorError("runtime adapter scale must be numeric") from exc
        if not math.isfinite(scale):
            raise WorkerSupervisorError("runtime adapter scale must be finite")
        if scale <= 0.0 or scale > 1.0:
            raise WorkerSupervisorError("runtime adapter scale must be greater than 0 and at most 1")
        range_raw = normalized.get("scale_range") or normalized.get("adapter_scale_range") or capabilities.get("adapter_scale_range")
        min_raw = normalized.get("scale_min")
        max_raw = normalized.get("scale_max")
        if isinstance(range_raw, Mapping):
            min_raw = range_raw.get("min", range_raw.get("minimum", min_raw))
            max_raw = range_raw.get("max", range_raw.get("maximum", max_raw))
        minimum = float(0.0 if min_raw is None else min_raw)
        maximum = float(1.0 if max_raw is None else max_raw)
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
            raise WorkerSupervisorError("runtime adapter scale range is malformed")
        if scale < minimum or scale > maximum:
            raise WorkerSupervisorError(
                "runtime adapter scale is outside the advertised range",
                details={"scale": scale, "minimum": minimum, "maximum": maximum},
            )
        normalized["scale"] = scale
        normalized.setdefault("format", "peft-lora")
        normalized.setdefault("base_installation_id", str(installation.id))
        normalized["scale_min"] = minimum
        normalized["scale_max"] = maximum
        return normalized

    @staticmethod
    def _source_artifact_id(payload: Mapping[str, Any]) -> str | None:
        """Extract the managed source-artifact reference from an opaque task.

        ACE-Step cover/repaint tasks expose ``source_artifact_id`` at the
        task root.  A small nested ``input``/``reference`` compatibility path
        is accepted for embedders, while absolute paths and arbitrary input
        objects are intentionally ignored/rejected by the caller.
        """

        value = payload.get("source_artifact_id")
        if value is None:
            for key in ("input", "reference", "source"):
                nested = payload.get(key)
                if isinstance(nested, Mapping):
                    value = nested.get("source_artifact_id") or nested.get("artifact_id")
                    if value is not None:
                        break
        if value in (None, ""):
            return None
        if not isinstance(value, str) or not value.strip():
            raise WorkerSupervisorError("source_artifact_id must be a non-empty string")
        return value

    def _stage_managed_inputs(
        self,
        *,
        run_id: str,
        run_root: Path,
        payload: Mapping[str, Any],
        parent_artifacts: Mapping[str, str] | None,
    ) -> dict[str, dict[str, Any]]:
        """Resolve one committed source Artifact into private ``inputs/``.

        Only the opaque artifact id crosses the public API.  The resolver and
        staging manager verify ownership, root containment, hash/size, and
        WAV metadata before emitting a relative descriptor to the worker.
        """

        for key in ("inputs", "input_descriptors"):
            if key in payload:
                raise WorkerSupervisorError(
                    "managed source inputs are server-created; caller descriptors are not accepted",
                    details={"field": key},
                )
        source_artifact_id = self._source_artifact_id(payload)
        if source_artifact_id is None:
            # Reject the most common unsafe shape explicitly rather than
            # silently accepting a caller-provided local path.
            for key in ("source_path", "input_path", "audio_path"):
                if payload.get(key) not in (None, ""):
                    raise WorkerSupervisorError(
                        "managed source inputs require source_artifact_id; local paths are not accepted",
                        details={"field": key},
                    )
            return {}

        getter = getattr(self.domain_store, "get_artifact", None)
        resolver = getattr(self.domain_store, "resolve_artifact_file", None)
        if not callable(getter) or not callable(resolver):
            raise WorkerUnavailableError(
                "managed source artifact resolution is unavailable",
                details={"artifact_id": source_artifact_id},
            )
        try:
            artifact = getter(source_artifact_id)
            source_path, media_type = resolver(source_artifact_id)
        except Exception as exc:
            # Preserve typed domain errors while exposing a stable runtime
            # boundary for stores that use a generic exception type.
            if isinstance(exc, WorkerSupervisorError):
                raise
            raise WorkerSupervisorError(
                "managed source artifact could not be resolved",
                details={"artifact_id": source_artifact_id, "error": str(exc)},
            ) from exc
        if not isinstance(artifact, Mapping):
            raise WorkerSupervisorError("managed source artifact metadata is malformed", details={"artifact_id": source_artifact_id})
        artifact_run_id = artifact.get("run_id")
        expected_parent_run = (parent_artifacts or {}).get(source_artifact_id)
        if expected_parent_run is not None and str(artifact_run_id) != str(expected_parent_run):
            raise WorkerSupervisorError(
                "managed source artifact is not owned by the selected parent run",
                details={"artifact_id": source_artifact_id, "expected_parent_run_id": expected_parent_run, "observed_parent_run_id": artifact_run_id},
            )
        artifact_media_type = str(artifact.get("media_type") or media_type or "")
        if artifact_media_type != str(media_type):
            raise WorkerSupervisorError(
                "managed source artifact media type changed during resolution",
                details={"artifact_id": source_artifact_id, "metadata_media_type": artifact_media_type, "resolved_media_type": media_type},
            )
        if artifact_media_type != "audio/wav":
            raise WorkerSupervisorError(
                "managed source input must be an audio/wav artifact",
                details={"artifact_id": source_artifact_id, "media_type": artifact_media_type},
            )
        try:
            descriptor = self.staging.stage_input(
                run_id,
                source_path,
                artifact_id=source_artifact_id,
                parent_run_id=str(artifact_run_id) if artifact_run_id is not None else None,
                relative_path="inputs/source.wav",
                media_type=artifact_media_type,
                sha256=str(artifact.get("sha256") or "") or None,
                size_bytes=int(artifact["size_bytes"]) if artifact.get("size_bytes") is not None else None,
                audio=artifact.get("audio") if isinstance(artifact.get("audio"), Mapping) else None,
            )
        except Exception:
            raise
        # ``run_root`` is intentionally only used as a containment assertion;
        # stage_input performs the actual path checks and copy atomically.
        try:
            descriptor_path = self.staging.artifact_path(run_id, descriptor["relative_path"])
            descriptor_path.resolve().relative_to(run_root.resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            raise WorkerSupervisorError("managed source descriptor escaped the run staging directory") from exc
        return {"source": descriptor}

    def _ensure_resident_exclusive(self, profile: RuntimeProfile) -> None:
        """Unload idle resident workers that share the selected GPU.

        Generation leases already serialize active work.  This additional
        residency gate prevents two heavyweight models from remaining loaded
        simultaneously while still allowing a safe, explicit engine switch
        when the previous supervisor has no active/queued run.
        """

        resource_key = resource_key_for_profile(profile)
        with self._lock:
            candidates = [
                (profile_id, supervisor)
                for profile_id, supervisor in self._supervisors.items()
                if profile_id != profile.id
                and profile_id in self._loaded
                and resource_key_for_profile(self._profile(profile_id)) == resource_key
            ]
        for other_profile_id, supervisor in candidates:
            other_profile = self._profile(other_profile_id)
            queue = self._queues.get(other_profile_id)
            if (queue is not None and queue.has_nonterminal()) or supervisor.status.active_run_id is not None:
                raise WorkerBusyError(
                    "another runtime resident on the selected resource is busy",
                    details={"profile_id": profile.id, "resident_profile_id": other_profile_id, "resource_key": resource_key},
                )
            if any(
                lease.resource_key == resource_key and lease.profile_id != profile.id
                for lease in self.scheduler.leases()
            ):
                raise WorkerBusyError(
                    "another runtime currently leases the selected resource",
                    details={"profile_id": profile.id, "resident_profile_id": other_profile_id, "resource_key": resource_key},
                )
            try:
                # Persist the normal lifecycle edge before the unload.  The
                # durable instance state machine intentionally rejects a
                # direct ready_loaded -> ready_unloaded jump.
                self._persist_instance(
                    other_profile,
                    supervisor,
                    state="unloading",
                    event_type="resident_switch_unloading",
                )
                # The worker protocol intentionally keeps UNLOAD closed-world;
                # the target profile is control-plane bookkeeping and must not
                # be sent as an unknown command field.
                supervisor.unload({"reason": "resident_switch"})
            except Exception as exc:
                stopper = getattr(supervisor, "stop", None)
                if callable(stopper):
                    try:
                        stopper()
                    except Exception:
                        pass
                self._clear_loaded_cache(other_profile_id)
                self._persist_instance(
                    other_profile,
                    supervisor,
                    state="crashed",
                    event_type="resident_switch_failed",
                    error=self._load_error_payload(exc),
                )
                raise
            with self._lock:
                self._loaded.discard(other_profile_id)
                self._loaded_pids.pop(other_profile_id, None)
                self._loaded_installations.pop(other_profile_id, None)
                self._loaded_adapters.pop(other_profile_id, None)
            self._persist_instance(other_profile, supervisor, state="ready_unloaded", event_type="resident_switch")
            # A cross-engine handoff must terminate the old subprocess so its
            # CUDA context is released.  Same-engine profile switches can
            # keep a healthy process resident after unloading; stopping them
            # would turn an ordinary profile change into an unnecessary cold
            # start and is not required for resource safety.
            stopper = getattr(supervisor, "stop", None) if other_profile.engine_id != profile.engine_id else None
            if callable(stopper):
                try:
                    stopper()
                except Exception as exc:
                    self._persist_instance(
                        other_profile,
                        supervisor,
                        state="crashed",
                        event_type="resident_switch_stop_failed",
                        error=self._load_error_payload(exc),
                    )
                    raise
                self._persist_instance(other_profile, supervisor, state="stopped", event_type="resident_switch_stopped")

    @staticmethod
    def _validate_worker_model_identity(
        installation: ModelInstallation,
        identity: Mapping[str, Any] | None,
        *,
        run_id: str,
        components: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Validate worker observations against the immutable installation."""

        if not isinstance(identity, Mapping):
            return
        expected_model_id = str(installation.model_id or installation.identity.model_id)
        observed_model_id = identity.get("model_id")
        if observed_model_id is not None and str(observed_model_id) != expected_model_id:
            raise ProtocolIdentityError(
                "runtime worker reported a different model identity",
                details={
                    "run_id": run_id,
                    "expected_model_id": expected_model_id,
                    "observed_model_id": observed_model_id,
                },
            )

        expected_pin = installation.pinned_revision or installation.identity.pinned_revision
        observed_pin = identity.get("model_pinned_revision") or identity.get("pinned_revision")
        if expected_pin is not None and observed_pin is not None and str(observed_pin) != str(expected_pin):
            raise ProtocolIdentityError(
                "runtime worker reported a different pinned model revision",
                details={
                    "run_id": run_id,
                    "expected_model_pinned_revision": expected_pin,
                    "observed_model_pinned_revision": observed_pin,
                },
            )

        expected_observed = installation.observed_revision or installation.identity.observed_revision
        observed_revision = identity.get("model_observed_revision") or identity.get("observed_revision")
        if (
            expected_observed is not None
            and observed_revision is not None
            and str(observed_revision) != str(expected_observed)
        ):
            raise ProtocolIdentityError(
                "runtime worker reported a conflicting observed model revision",
                details={
                    "run_id": run_id,
                    "expected_model_observed_revision": expected_observed,
                    "observed_model_observed_revision": observed_revision,
                },
            )

        # A single ``primary`` entry is the compatibility representation used
        # by MiniMax/reference engines and older workers.  Only engines with
        # multiple declared model components (currently ACE XL + LM) require
        # the stricter component identity handshake.
        required_components = (
            components if components and len(components) > 1 else {}
        )
        observed_components = identity.get("component_models")
        if required_components and not isinstance(observed_components, Mapping):
            raise ProtocolIdentityError(
                "runtime worker did not report selected component model identities",
                details={"run_id": run_id, "components": sorted(str(key) for key in required_components)},
            )
        if required_components and isinstance(observed_components, Mapping):
            for role, expected_raw in required_components.items():
                if not isinstance(expected_raw, Mapping):
                    continue
                observed_raw = observed_components.get(role)
                if not isinstance(observed_raw, Mapping):
                    raise ProtocolIdentityError(
                        "runtime worker omitted a selected component model identity",
                        details={"run_id": run_id, "component": str(role)},
                    )
                expected_identity = (
                    expected_raw.get("identity")
                    if isinstance(expected_raw.get("identity"), Mapping)
                    else expected_raw
                )
                expected_id = expected_raw.get("model_id") or expected_identity.get("model_id")
                observed_id = observed_raw.get("model_id")
                if expected_id is not None and observed_id is not None and str(expected_id) != str(observed_id):
                    raise ProtocolIdentityError(
                        "runtime worker reported a different component model identity",
                        details={
                            "run_id": run_id,
                            "component": str(role),
                            "expected_model_id": expected_id,
                            "observed_model_id": observed_id,
                        },
                    )
                expected_pin = expected_raw.get("pinned_revision") or expected_identity.get("pinned_revision")
                observed_pin = observed_raw.get("pinned_revision") or observed_raw.get("model_pinned_revision")
                if expected_pin is not None and observed_pin is not None and str(expected_pin) != str(observed_pin):
                    raise ProtocolIdentityError(
                        "runtime worker reported a different component pinned revision",
                        details={
                            "run_id": run_id,
                            "component": str(role),
                            "expected_pinned_revision": expected_pin,
                            "observed_pinned_revision": observed_pin,
                        },
                    )

    @staticmethod
    def _validate_worker_adapter_identity(
        expected_snapshot: Mapping[str, Any] | None,
        identity: Mapping[str, Any] | None,
        *,
        run_id: str,
    ) -> None:
        """Ensure the worker reports the exact server-selected adapter."""

        expected = RuntimeManager._adapter_fingerprint(expected_snapshot)
        observed_raw = identity.get("model_adapter") if isinstance(identity, Mapping) else None
        observed = observed_raw if isinstance(observed_raw, Mapping) else None
        if expected is None:
            if observed is not None and bool(observed.get("active", observed.get("loaded", False))):
                raise ProtocolIdentityError(
                    "runtime worker reported an adapter for a base-only load",
                    details={"run_id": run_id, "model_adapter": dict(observed)},
                )
            return
        if observed is None:
            raise ProtocolIdentityError(
                "runtime worker did not report the selected model adapter",
                details={"run_id": run_id},
            )
        observed_snapshot = dict(observed)
        observed_fp = RuntimeManager._adapter_fingerprint(observed_snapshot)
        # Scale/asset digest/base identity are part of the fingerprint.  A
        # worker may omit optional aliases, so compare only stable values that
        # are present in both normalized payloads while requiring the digest.
        if expected[4] is not None and observed_fp[4] is not None and str(expected[4]) != str(observed_fp[4]):
            raise ProtocolIdentityError(
                "runtime worker reported a different model adapter identity",
                details={"run_id": run_id, "expected": expected[4], "observed": observed_fp[4]},
            )
        if expected[3] is not None and observed_fp[3] is not None and str(expected[3]) != str(observed_fp[3]):
            raise ProtocolIdentityError(
                "runtime worker reported a different model adapter format",
                details={"run_id": run_id},
            )
    @staticmethod
    def _worker_supported(profile: RuntimeProfile, worker_factory: Callable[[RuntimeProfile], WorkerSupervisor] | None) -> bool:
        # The built-in worker is intentionally a test/reference implementation
        # and must never be selected for a production profile by accident.
        # Every subprocess profile therefore requires an explicitly injected
        # code-owned factory.  ``runtime_kind=reference`` is only a label for
        # tests that provide that factory; it is never an implicit activation
        # of ``backend.workers.reference_worker``.
        return worker_factory is not None

    def _profile(self, profile_id: str) -> RuntimeProfile:
        return RuntimeProfile.model_validate(self.domain_store.get_runtime_profile(profile_id))

    def synchronize_loaded_selection(
        self,
        profile_id: str,
        installation: Mapping[str, Any] | ModelInstallation,
        profile: RuntimeProfile | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically align loaded caches with trusted post-load catalog rows."""

        selected_profile = (
            profile
            if isinstance(profile, RuntimeProfile)
            else RuntimeProfile.model_validate(profile)
            if profile is not None
            else self._profile(profile_id)
        )
        selected_installation = (
            installation
            if isinstance(installation, ModelInstallation)
            else ModelInstallation.model_validate(installation)
        )
        if selected_profile.id != str(profile_id):
            raise WorkerSupervisorError(
                "loaded runtime profile does not match the requested profile",
                details={"profile_id": profile_id, "selected_profile_id": selected_profile.id},
            )
        with self._lock:
            if selected_profile.id not in self._loaded:
                raise WorkerSupervisorError(
                    "runtime profile is not loaded",
                    details={"profile_id": selected_profile.id},
                )
            supervisor = self._supervisors.get(selected_profile.id)
            if supervisor is None:
                raise WorkerSupervisorError(
                    "loaded runtime supervisor is unavailable",
                    details={"profile_id": selected_profile.id},
                )
            status = supervisor.status_dict()
            loaded_pid = self._loaded_pids.get(selected_profile.id)
            if loaded_pid is not None and status.get("pid") not in {None, loaded_pid}:
                raise WorkerSupervisorError(
                    "runtime worker changed while synchronizing its loaded selection",
                    details={
                        "profile_id": selected_profile.id,
                        "expected_pid": loaded_pid,
                        "observed_pid": status.get("pid"),
                    },
                )
            self._loaded_installations[selected_profile.id] = self._installation_fingerprint(
                selected_installation.model_dump(mode="json")
            )
            self._profile_fingerprints[selected_profile.id] = self._profile_fingerprint(selected_profile)
            return {
                "profile_id": selected_profile.id,
                "installation_id": selected_installation.id,
                "pid": loaded_pid,
            }

    sync_loaded_selection = synchronize_loaded_selection

    def _ensure_not_busy(self, profile_id: str) -> None:
        """Reject blocking lifecycle operations while a run is active."""

        with self._lock:
            queue = self._queues.get(profile_id)
            if queue is not None and queue.has_nonterminal():
                raise WorkerBusyError(
                    "runtime profile has an active or queued run",
                    details={"profile_id": profile_id, "action": "wait_for_run"},
                )
            supervisor = self._supervisors.get(profile_id)
            if supervisor is not None and supervisor.status.active_run_id is not None:
                raise WorkerBusyError(
                    "runtime profile has an active worker run",
                    details={"profile_id": profile_id, "action": "wait_for_run"},
                )
            try:
                profile = self._profile(profile_id)
                key = resource_key_for_profile(profile)
                if any(lease.resource_key == key for lease in self.scheduler.leases()):
                    raise WorkerBusyError(
                        "runtime resource is leased by an active run",
                        details={
                            "profile_id": profile_id,
                            "resource_key": key,
                            "action": "wait_for_run",
                        },
                    )
            except WorkerBusyError:
                raise

    @staticmethod
    def _unavailable(profile: RuntimeProfile, reason: str = "profile is not configured for process-isolated execution") -> dict[str, Any]:
        return {
            "profile_id": profile.id,
            "engine_id": profile.engine_id,
            "execution_mode": profile.execution_mode,
            "available": False,
            "status": {
                "state": "unavailable",
                "reason": reason,
            },
        }

    def _supervisor(self, profile: RuntimeProfile) -> WorkerSupervisor:
        with self._lock:
            existing = self._supervisors.get(profile.id)
            if existing is not None:
                fingerprint = self._profile_fingerprint(profile)
                previous = self._profile_fingerprints.get(profile.id)
                if previous != fingerprint:
                    state = existing.status.state
                    if state not in {"stopped", "unavailable", "crashed"}:
                        raise WorkerSupervisorError(
                            "runtime profile changed while its worker is active",
                            details={"profile_id": profile.id, "state": state},
                        )
                    existing.close()
                    self._supervisors.pop(profile.id, None)
                    existing = None
                else:
                    return existing
            if not self._worker_supported(profile, self.worker_factory):
                raise WorkerUnavailableError(
                    "no code-owned worker factory is registered for this runtime profile",
                    details={"profile_id": profile.id, "runtime_kind": profile.runtime_kind},
                )
            # Production code must inject a code-owned factory.  No fallback
            # command/module is selected here, including for ``reference``.
            supervisor = self.worker_factory(profile) if self.worker_factory is not None else None
            if supervisor is None:
                raise WorkerUnavailableError(
                    "no code-owned worker factory is registered for this runtime profile",
                    details={"profile_id": profile.id, "runtime_kind": profile.runtime_kind},
                )
            self._supervisors[profile.id] = supervisor
            self._profile_fingerprints[profile.id] = self._profile_fingerprint(profile)
            return supervisor

    def status(self, profile_id: str) -> dict[str, Any]:
        profile = self._profile(profile_id)
        latest_instance = None
        latest_getter = getattr(self.domain_store, "latest_runtime_instance", None)
        if callable(latest_getter):
            try:
                latest_instance = latest_getter(profile.id)
            except Exception:
                latest_instance = None
        if not profile.enabled:
            result = self._unavailable(profile)
            result["status"]["reason"] = "runtime profile is disabled"
            if latest_instance is not None:
                result["status"]["instance"] = latest_instance
            return result
        if profile.execution_mode != "subprocess":
            result = self._unavailable(profile)
            if latest_instance is not None:
                result["status"]["instance"] = latest_instance
            return result
        if not self._worker_supported(profile, self.worker_factory):
            result = self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
            if latest_instance is not None:
                # Persisted state is useful even when this process has no
                # factory (for example after a restart or in a safe-mode UI).
                result["status"].update(latest_instance)
            return result
        supervisor = self._supervisor(profile)
        value = supervisor.status_dict()
        persisted_instance = self._persist_instance(profile, supervisor)
        if persisted_instance is not None:
            latest_instance = persisted_instance
        if latest_instance is not None and value.get("state") in {"stopped", "unavailable"}:
            # A freshly created supervisor has no child instance yet; expose
            # the durable restart state rather than hiding it behind the
            # in-memory ``stopped`` placeholder.
            if value.get("instance_id") in {None, latest_instance.get("instance_id")}:
                value = {**value, **latest_instance}
        # Expose the durable lifecycle state (loaded/executing/cancelling /
        # unloading) rather than only the supervisor's protocol state
        # (ready/busy).  Keep the protocol state as an additive observation so
        # existing callers that need it can still inspect ``worker_state``.
        if latest_instance is not None and latest_instance.get("state") in {
            "starting",
            "ready_unloaded",
            "ready_loaded",
            "executing",
            "cancelling",
            "unloading",
            "stopped",
            "crashed",
            "interrupted",
        }:
            value["worker_state"] = value.get("state")
            value["state"] = latest_instance["state"]
            value["lifecycle_state"] = latest_instance["state"]
        value["execution_mode"] = profile.execution_mode
        return {
            "profile_id": profile.id,
            "engine_id": profile.engine_id,
            "execution_mode": profile.execution_mode,
            "available": value.get("state") not in {"unavailable", "crashed", "stopped", "interrupted"},
            "status": value,
        }

    def start(self, profile_id: str) -> dict[str, Any]:
        profile = self._profile(profile_id)
        self._ensure_not_busy(profile_id)
        if not profile.enabled:
            result = self._unavailable(profile)
            result["status"]["reason"] = "runtime profile is disabled"
            return result
        if profile.execution_mode != "subprocess":
            return self._unavailable(profile)
        if not self._worker_supported(profile, self.worker_factory):
            return self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
        supervisor = self._supervisor(profile)
        try:
            value = supervisor.start()
        except Exception as exc:
            self._persist_instance(profile, supervisor, state="crashed", event_type="start_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
            raise
        with self._lock:
            already_loaded = (
                profile.id in self._loaded
                and self._loaded_pids.get(profile.id) == value.get("pid")
            )
        self._persist_instance(
            profile,
            supervisor,
            state="ready_loaded" if already_loaded else "ready_unloaded",
            event_type="ready",
        )
        return {
            "profile_id": profile.id,
            "engine_id": profile.engine_id,
            "execution_mode": profile.execution_mode,
            "available": True,
            "status": value,
        }

    def load(self, profile_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        profile = self._profile(profile_id)
        self._ensure_not_busy(profile_id)
        if not profile.enabled:
            result = self._unavailable(profile)
            result["status"]["reason"] = "runtime profile is disabled"
            return result
        if profile.execution_mode != "subprocess":
            return self._unavailable(profile)
        if not self._worker_supported(profile, self.worker_factory):
            return self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
        self._ensure_resident_exclusive(profile)
        supervisor = self._supervisor(profile)
        try:
            started = supervisor.start()
        except Exception as exc:
            self._persist_instance(profile, supervisor, state="crashed", event_type="start_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
            raise
        # ``load`` is also a public lifecycle entrypoint and may start a
        # previously stopped supervisor implicitly.  Record that child before
        # validating/dispatching the load payload so an installation error
        # cannot leave an untracked process.
        with self._lock:
            already_loaded = (
                profile.id in self._loaded
                and self._loaded_pids.get(profile.id) == started.get("pid")
            )
        self._persist_instance(
            profile,
            supervisor,
            state="ready_loaded" if already_loaded else "ready_unloaded",
            event_type="ready",
        )
        load_payload = dict(payload or {})
        try:
            selected_installation = load_payload.get("installation")
            if not isinstance(selected_installation, Mapping):
                selected_installation = self.domain_store.get_default_model_installation(profile.engine_id)
                if not selected_installation:
                    raise WorkerUnavailableError(
                        "no enabled model installation is configured for this runtime",
                        details={"engine_id": profile.engine_id, "profile_id": profile.id},
                    )
                load_payload["installation"] = selected_installation
            try:
                selected_installation_model = ModelInstallation.model_validate(selected_installation)
            except ValidationError as exc:
                raise WorkerUnavailableError(
                    "selected model installation metadata is malformed",
                    details={"engine_id": profile.engine_id, "profile_id": profile.id},
                ) from exc
            if (
                selected_installation_model.engine_id != profile.engine_id
                or not selected_installation_model.enabled
                or not selected_installation_model.usable
            ):
                raise WorkerUnavailableError(
                    "selected model installation is disabled, unusable, or belongs to another engine",
                    details={
                        "engine_id": profile.engine_id,
                        "installation_id": selected_installation_model.id,
                    },
                )
            raw_adapter_snapshot = load_payload.get("adapter_snapshot")
            if raw_adapter_snapshot is None:
                raw_adapter_snapshot = load_payload.get("adapter")
            if raw_adapter_snapshot is None:
                config_value = load_payload.get("config")
                if isinstance(config_value, Mapping):
                    raw_adapter_snapshot = config_value.get("adapter_snapshot") or config_value.get("adapter")
            adapter_snapshot = self._prepare_adapter_snapshot(raw_adapter_snapshot)
            adapter_snapshot = self._validate_server_adapter_snapshot(
                adapter_snapshot,
                profile=profile,
                installation=selected_installation_model,
            )
            # Canonical closed-world protocol spelling.  ``None`` is omitted
            # during ProtocolMessage serialization and therefore represents
            # the explicit base-only state to the worker.
            load_payload["adapter_snapshot"] = adapter_snapshot
            load_payload.pop("adapter", None)
            load_payload.setdefault("engine_id", profile.engine_id)
            load_payload.setdefault("runtime_profile", profile.model_dump(mode="json"))
            component_values = load_payload.get("components") or load_payload.get("component_installations")
            if profile.engine_id in {"yue2", "sheetsage2"}:
                # The public Load button resolves the same durable components
                # as queued Runs; callers cannot substitute arbitrary paths.
                role = "vae" if profile.engine_id == "yue2" else "backbone"
                component = ModelInstallation.model_validate(self.domain_store.get_model_installation(f"{profile.engine_id}.component"))
                if not component.enabled or not component.usable or component.engine_id != profile.engine_id:
                    raise WorkerUnavailableError("Required YuE2/SheetSage2 component is disabled or unusable")
                component_values = {"primary": selected_installation_model.model_dump(mode="json"), role: component.model_dump(mode="json")}
                load_payload["components"] = component_values
            if not isinstance(component_values, Mapping):
                component_values = None
            response = supervisor.load(load_payload)
            self._validate_worker_model_identity(
                selected_installation_model,
                response.get("runtime_identity") if isinstance(response, Mapping) else None,
                run_id=f"load:{profile.id}",
                components=component_values,
            )
        except Exception as exc:
            self._record_load_failure(profile, supervisor, exc)
            raise
        with self._lock:
            self._loaded.add(profile.id)
            self._loaded_pids[profile.id] = started.get("pid")
            self._loaded_installations[profile.id] = self._installation_fingerprint(
                selected_installation_model.model_dump(mode="json")
            )
            self._loaded_adapters[profile.id] = self._adapter_fingerprint(adapter_snapshot)
        self._persist_instance(profile, supervisor, state="ready_loaded", event_type="loaded")
        return response

    def unload(self, profile_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        profile = self._profile(profile_id)
        self._ensure_not_busy(profile_id)
        if not profile.enabled:
            result = self._unavailable(profile)
            result["status"]["reason"] = "runtime profile is disabled"
            return result
        if profile.execution_mode != "subprocess":
            return self._unavailable(profile)
        if not self._worker_supported(profile, self.worker_factory):
            return self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
        supervisor = self._supervisor(profile)
        self._persist_instance(profile, supervisor, state="unloading", event_type="unloading")
        try:
            response = supervisor.unload(payload)
        except Exception as exc:
            self._persist_instance(profile, supervisor, state="crashed", event_type="unload_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
            raise
        with self._lock:
            self._loaded.discard(profile.id)
            self._loaded_pids.pop(profile.id, None)
            self._loaded_installations.pop(profile.id, None)
            self._loaded_adapters.pop(profile.id, None)
        self._persist_instance(profile, supervisor, state="ready_unloaded", event_type="unloaded")
        return response

    def stop(self, profile_id: str) -> dict[str, Any]:
        profile = self._profile(profile_id)
        self._ensure_not_busy(profile_id)
        if profile.execution_mode != "subprocess":
            return self._unavailable(profile)
        if not self._worker_supported(profile, self.worker_factory):
            return self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
        supervisor = self._supervisor(profile)
        try:
            response = supervisor.stop()
        except Exception as exc:
            self._persist_instance(profile, supervisor, state="crashed", event_type="stop_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
            raise
        with self._lock:
            self._loaded.discard(profile.id)
            self._loaded_pids.pop(profile.id, None)
            self._loaded_installations.pop(profile.id, None)
            self._loaded_adapters.pop(profile.id, None)
        self._persist_instance(profile, supervisor, state="stopped", event_type="stopped")
        return response

    def restart(self, profile_id: str) -> dict[str, Any]:
        profile = self._profile(profile_id)
        self._ensure_not_busy(profile_id)
        if profile.execution_mode != "subprocess" or not profile.enabled:
            result = self._unavailable(profile)
            if not profile.enabled:
                result["status"]["reason"] = "runtime profile is disabled"
            return result
        if not self._worker_supported(profile, self.worker_factory):
            return self._unavailable(profile, "no code-owned worker factory is registered for this runtime profile")
        supervisor = self._supervisor(profile)
        try:
            value = supervisor.restart()
        except Exception as exc:
            self._persist_instance(profile, supervisor, state="crashed", event_type="restart_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
            raise
        with self._lock:
            self._loaded.discard(profile.id)
            self._loaded_pids.pop(profile.id, None)
            self._loaded_installations.pop(profile.id, None)
            self._loaded_adapters.pop(profile.id, None)
        self._persist_instance(profile, supervisor, state="ready_unloaded", event_type="ready")
        return {
            "profile_id": profile.id,
            "engine_id": profile.engine_id,
            "execution_mode": profile.execution_mode,
            "available": True,
            "status": value,
        }

    def logs(self, profile_id: str) -> list[str]:
        profile = self._profile(profile_id)
        if profile.execution_mode != "subprocess" or not profile.enabled:
            return []
        if not self._worker_supported(profile, self.worker_factory):
            return []
        return self._supervisor(profile).logs

    def list_instances(
        self,
        *,
        engine_id: str | None = None,
        profile_id: str | None = None,
        state: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        getter = getattr(self.domain_store, "list_runtime_instances", None)
        if not callable(getter):
            return []
        return getter(
            engine_id=engine_id,
            profile_id=profile_id,
            state=state,
            limit=limit,
        )

    def get_instance(self, instance_id: str) -> dict[str, Any]:
        getter = getattr(self.domain_store, "get_runtime_instance", None)
        if not callable(getter):
            raise WorkerUnavailableError("runtime instance persistence is unavailable")
        return getter(instance_id)

    def instance_events(self, instance_id: str) -> list[dict[str, Any]]:
        getter = getattr(self.domain_store, "list_runtime_instance_events", None)
        if not callable(getter):
            return []
        return getter(instance_id)

    def reconcile_instances(self) -> int:
        reconciler = getattr(self.domain_store, "reconcile_runtime_instances", None)
        if not callable(reconciler):
            return 0
        return int(reconciler())

    def cleanup_stale_staging(self, *, max_age_seconds: float = 24 * 60 * 60) -> int:
        """Prune abandoned staging directories while retaining active runs."""

        active: set[str] = set()
        try:
            for run in self.domain_store.list_runs(limit=100000):
                if run.get("status") not in {"completed", "failed", "cancelled"}:
                    active.add(str(run.get("id")))
        except Exception:
            # Startup recovery remains authoritative; if the DB cannot be
            # read, leave staging untouched rather than deleting live work.
            return 0
        return self.staging.cleanup_stale(active, max_age_seconds=max_age_seconds)

    @staticmethod
    def _capabilities(profile: RuntimeProfile) -> RuntimeCapabilities:
        # RuntimeProfile capabilities may carry worker-specific metadata such
        # as ``supports_terminate`` or ``multi_artifact``.  Keep the generic
        # scheduler contract strict by projecting only RuntimeCapabilities
        # fields; the opaque profile metadata remains available to the worker
        # factory/supervisor.
        allowed = set(RuntimeCapabilities.model_fields)
        values = {
            key: value
            for key, value in dict(profile.capabilities or {}).items()
            if key in allowed
        }
        values.setdefault("max_concurrency", profile.max_concurrency)
        values.setdefault("streaming", True)
        values.setdefault("interruptible", True)
        values.setdefault("requires_explicit_load", True)
        values.setdefault("device_families", [profile.device_family])
        values.setdefault("output_media_types", ["audio/wav"])
        return RuntimeCapabilities.model_validate(values)

    def _reconcile_worker_capabilities(
        self,
        profile: RuntimeProfile,
        supervisor: WorkerSupervisor,
    ) -> RuntimeCapabilities:
        """Downgrade queue behavior to the worker's observed capabilities."""

        configured = self._capabilities(profile)
        observed = supervisor.status.capabilities
        if not isinstance(observed, Mapping):
            return configured
        updates: dict[str, Any] = {}
        for name in ("streaming", "interruptible", "requires_explicit_load"):
            if observed.get(name) is False:
                updates[name] = False
        raw_max = observed.get("max_concurrency")
        if isinstance(raw_max, int) and raw_max >= 1:
            updates["max_concurrency"] = min(configured.max_concurrency, raw_max)
        effective = configured.model_copy(update=updates)
        with self._lock:
            queue = self._queues.get(profile.id)
            if queue is not None:
                queue.capabilities = effective
                runtime = getattr(queue, "runtime", None)
                if runtime is not None and hasattr(runtime, "capabilities"):
                    runtime.capabilities = effective
        return effective

    def _execution_queue(self, profile: RuntimeProfile) -> ExecutionQueue:
        if self.history_store is None:
            raise WorkerUnavailableError(
                "isolated runtime has no history store",
                details={"profile_id": profile.id},
            )
        with self._lock:
            existing = self._queues.get(profile.id)
            if existing is not None:
                existing_adapter = getattr(existing, "runtime", None)
                existing_profile = getattr(existing_adapter, "profile", None)
                if isinstance(existing_profile, RuntimeProfile) and self._profile_fingerprint(existing_profile) != self._profile_fingerprint(profile):
                    if existing.has_nonterminal():
                        raise WorkerSupervisorError(
                            "runtime profile changed while its execution queue is active",
                            details={"profile_id": profile.id},
                        )
                    self._queues.pop(profile.id, None)
                    existing = None
                else:
                    return existing
            adapter = _SubprocessExecutionAdapter(self, profile)
            queue = ExecutionQueue(
                adapter,
                self.history_store,
                # A WorkerSupervisor owns one in-flight protocol request per
                # long-lived child.  Keep the control-plane queue conservative
                # even if a profile advertises a larger future capacity; a
                # later worker implementation can raise this explicitly.
                concurrency=1,
                persistence=self.domain_store,
            )
            self._queues[profile.id] = queue
            return queue

    async def submit_envelope(self, envelope: RunEnvelope[Any]) -> ExecutionRun:
        """Submit a W2-selected envelope to its explicitly opted-in worker."""
        profile = self._profile(envelope.runtime.profile_id)
        if profile.engine_id != envelope.engine_id:
            raise WorkerUnavailableError("runtime profile belongs to another engine")
        if profile.execution_mode != "subprocess":
            raise WorkerUnavailableError(
                "runtime profile is not configured for a subprocess worker",
                details={"profile_id": profile.id, "execution_mode": profile.execution_mode},
            )
        if not profile.enabled:
            raise WorkerUnavailableError("runtime profile is disabled", details={"profile_id": profile.id})
        if not self._worker_supported(profile, self.worker_factory):
            raise WorkerUnavailableError(
                "no code-owned worker factory is registered for this runtime profile",
                details={"profile_id": profile.id, "runtime_kind": profile.runtime_kind},
            )
        return await self._execution_queue(profile).submit(envelope)

    def execute(
        self,
        profile_id: str,
        run_id: str,
        payload: Mapping[str, Any],
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
        resource_timeout: float | None = None,
        parent_artifacts: Mapping[str, str] | None = None,
        installation: Mapping[str, Any] | None = None,
        component_installations: Mapping[str, Mapping[str, Any]] | None = None,
        adapter_snapshot: Mapping[str, Any] | None = None,
        adapter: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> RuntimeExecuteResponse:
        profile = self._profile(profile_id)
        if adapter_snapshot is None:
            adapter_snapshot = adapter
        if profile.execution_mode != "subprocess" or not profile.enabled:
            raise WorkerUnavailableError(
                "runtime profile has no process-isolated worker",
                details={"profile_id": profile.id, "execution_mode": profile.execution_mode},
            )
        if not self._worker_supported(profile, self.worker_factory):
            raise WorkerUnavailableError(
                "no code-owned worker factory is registered for this runtime profile",
                details={"profile_id": profile.id, "runtime_kind": profile.runtime_kind},
            )
        # Switch an idle resident model before acquiring the generation lease;
        # the lease acquired below then belongs only to this run.
        self._ensure_resident_exclusive(profile)
        run_root = self.staging.create(run_id)
        try:
            lease = self.scheduler.acquire(
                profile,
                run_id,
                timeout=self.resource_timeout if resource_timeout is None else resource_timeout,
            )
        except Exception:
            self.staging.cleanup(run_id)
            raise
        completed = False
        supervisor: WorkerSupervisor | None = None
        instance_failure_persisted = False
        runtime_config = dict(config or {})
        input_descriptors: dict[str, dict[str, Any]] = {}
        try:
            input_descriptors = self._stage_managed_inputs(
                run_id=run_id,
                run_root=run_root,
                payload=payload,
                parent_artifacts=parent_artifacts,
            )
            supervisor = self._supervisor(profile)
            try:
                started_status = supervisor.start()
            except Exception as exc:
                self._persist_instance(profile, supervisor, state="crashed", event_type="start_failed", error={"message": str(exc), "code": getattr(exc, "code", "runtime_worker_error")})
                instance_failure_persisted = True
                raise
            with self._lock:
                already_loaded = (
                    profile.id in self._loaded
                    and self._loaded_pids.get(profile.id) == started_status.get("pid")
                )
            self._persist_instance(
                profile,
                supervisor,
                state="ready_loaded" if already_loaded else "ready_unloaded",
                event_type="ready",
            )
            current_pid = started_status.get("pid")
            self._reconcile_worker_capabilities(profile, supervisor)
            try:
                selected_installation = dict(installation or {})
                if not selected_installation:
                    selected_installation = dict(
                        self.domain_store.get_default_model_installation(profile.engine_id) or {}
                    )
                    if not selected_installation:
                        raise WorkerUnavailableError(
                            "no enabled model installation is configured for this runtime",
                            details={"engine_id": profile.engine_id, "profile_id": profile.id},
                        )
                try:
                    selected_installation_model = ModelInstallation.model_validate(selected_installation)
                except ValidationError as exc:
                    raise WorkerUnavailableError(
                        "selected model installation metadata is malformed",
                        details={"engine_id": profile.engine_id, "profile_id": profile.id},
                    ) from exc
                if (
                    selected_installation_model.engine_id != profile.engine_id
                    or not selected_installation_model.enabled
                    or not selected_installation_model.usable
                ):
                    raise WorkerUnavailableError(
                        "selected model installation is disabled, unusable, or belongs to another engine",
                        details={
                            "engine_id": profile.engine_id,
                            "installation_id": selected_installation_model.id,
                        },
                    )
                selected_adapter_snapshot = self._validate_server_adapter_snapshot(
                    self._prepare_adapter_snapshot(adapter_snapshot),
                    profile=profile,
                    installation=selected_installation_model,
                )
            except Exception as exc:
                self._record_load_failure(profile, supervisor, exc)
                instance_failure_persisted = True
                raise
            installation_fingerprint = self._installation_fingerprint(selected_installation)
            adapter_fingerprint = self._adapter_fingerprint(selected_adapter_snapshot)
            requested_memory_override = runtime_config.get("memory_mode")
            if requested_memory_override is None:
                requested_memory_override = runtime_config.get("requested_memory_mode")
            with self._lock:
                loaded = (
                    profile.id in self._loaded
                    and self._loaded_pids.get(profile.id) == current_pid
                    and self._loaded_installations.get(profile.id) == installation_fingerprint
                )
                if loaded and requested_memory_override is not None:
                    observed_requested = supervisor.status.runtime_identity.get(
                        "requested_memory_mode"
                    )
                    if (
                        observed_requested is not None
                        and str(observed_requested) != str(requested_memory_override)
                    ):
                        loaded = False
                if not loaded:
                    previous_loaded = (
                        profile.id in self._loaded
                        and self._loaded_pids.get(profile.id) == current_pid
                    )
                    self._loaded.discard(profile.id)
                    self._loaded_pids.pop(profile.id, None)
                    self._loaded_installations.pop(profile.id, None)
                    self._loaded_adapters.pop(profile.id, None)
            if not loaded:
                if previous_loaded:
                    previous_status = supervisor.status_dict()
                    try:
                        supervisor.unload({"reason": "installation_changed"})
                    except Exception as unload_exc:
                        unload_error: dict[str, Any] = {
                            "message": str(unload_exc),
                            "code": getattr(unload_exc, "code", "runtime_worker_error"),
                        }
                        unload_details = getattr(unload_exc, "details", None)
                        if isinstance(unload_details, Mapping):
                            unload_error["details"] = dict(unload_details)
                        crashed_status = dict(previous_status)
                        crashed_status["state"] = "crashed"
                        crashed_status["crash_code"] = unload_error["code"]
                        crashed_status["last_error"] = unload_error
                        if isinstance(unload_details, Mapping) and unload_details.get("returncode") is not None:
                            crashed_status["exit_code"] = unload_details.get("returncode")
                        self._persist_instance(
                            profile,
                            supervisor,
                            status_override=crashed_status,
                            state="crashed",
                            event_type="unload_failed",
                            error=unload_error,
                            active_run_id=None,
                        )
                        restarted = supervisor.restart()
                        current_pid = restarted.get("pid")
                        self._persist_instance(
                            profile,
                            supervisor,
                            state="ready_unloaded",
                            event_type="restarted",
                            active_run_id=None,
                        )
                try:
                    load_payload = {
                        "engine_id": profile.engine_id,
                        "runtime_profile": profile.model_dump(mode="json"),
                        "installation": selected_installation,
                        "adapter_snapshot": selected_adapter_snapshot,
                    }
                    if component_installations:
                        load_payload["components"] = {
                            str(role): dict(value)
                            for role, value in component_installations.items()
                            if isinstance(value, Mapping)
                        }
                    if runtime_config:
                        load_payload["config"] = runtime_config
                    try:
                        loaded_response = supervisor.load(load_payload, progress_callback=progress_callback)
                    except TypeError as exc:
                        # Embedding/test supervisors written before load
                        # progress existed keep the one-argument signature.
                        if "progress_callback" not in str(exc):
                            raise
                        loaded_response = supervisor.load(load_payload)
                    loaded_identity = (
                        loaded_response.get("runtime_identity")
                        if isinstance(loaded_response, Mapping)
                        else None
                    )
                    self._validate_worker_model_identity(
                        selected_installation_model,
                        loaded_identity,
                        run_id=run_id,
                        components=component_installations,
                    )
                except Exception as exc:
                    self._record_load_failure(profile, supervisor, exc)
                    instance_failure_persisted = True
                    raise
                with self._lock:
                    self._loaded.add(profile.id)
                    self._loaded_pids[profile.id] = current_pid
                    self._loaded_installations[profile.id] = installation_fingerprint
                    self._loaded_adapters[profile.id] = adapter_fingerprint
                self._persist_instance(profile, supervisor, state="ready_loaded", event_type="loaded")
            else:
                # Base checkpoint remains resident; adapter identity is a
                # separate cache and can change without invoking the full ACE
                # model loader.  The worker's LOAD handler routes this focused
                # update through its code-owned LoraManager APIs.
                with self._lock:
                    loaded_adapter_fingerprint = self._loaded_adapters.get(profile.id)
                if loaded_adapter_fingerprint != adapter_fingerprint:
                    try:
                        switch_payload: dict[str, Any] = {
                            "engine_id": profile.engine_id,
                            "runtime_profile": profile.model_dump(mode="json"),
                            "installation": selected_installation,
                            "adapter_snapshot": selected_adapter_snapshot,
                        }
                        if component_installations:
                            switch_payload["components"] = {
                                str(role): dict(value)
                                for role, value in component_installations.items()
                                if isinstance(value, Mapping)
                            }
                        if runtime_config:
                            switch_payload["config"] = runtime_config
                        switched_response = supervisor.load(switch_payload)
                        switched_identity = (
                            switched_response.get("runtime_identity")
                            if isinstance(switched_response, Mapping)
                            else None
                        )
                        self._validate_worker_model_identity(
                            selected_installation_model,
                            switched_identity,
                            run_id=run_id,
                            components=component_installations,
                        )
                    except Exception as exc:
                        self._record_load_failure(profile, supervisor, exc)
                        instance_failure_persisted = True
                        raise
                    with self._lock:
                        self._loaded_adapters[profile.id] = adapter_fingerprint
            with self._lock:
                pending_cancel = str(run_id) in self._pending_cancels
                self._pending_cancels.discard(str(run_id))
            if pending_cancel:
                raise WorkerCancelError(
                    "runtime worker run was cancelled before execution began",
                    details={"run_id": run_id, "pending": True},
                )
            execution_started = time.perf_counter()
            self._persist_instance(profile, supervisor, state="executing", event_type="executing", active_run_id=run_id)
            # Keep an immutable snapshot of the child that owns this run.
            # ``WorkerSupervisor`` may automatically replace a crashed child
            # before re-raising the original error; the snapshot lets the
            # control plane close the old durable instance and record the
            # replacement as a fresh, unloaded process.
            executing_status = supervisor.status_dict()
            try:
                execute_kwargs: dict[str, Any] = {
                    "stage_dir": run_root,
                    "config": runtime_config or None,
                    "progress_callback": progress_callback,
                    "timeout": timeout,
                }
                if input_descriptors:
                    execute_kwargs["inputs"] = input_descriptors
                response = supervisor.execute(run_id, payload, **execute_kwargs)
            except Exception as exc:
                # Cooperative cancellation returns through the normal result
                # path; protocol/child errors are durable crashes.
                request_level_failure = isinstance(exc, WorkerSupervisorError) and not isinstance(
                    exc,
                    (WorkerCrashError, ProtocolIdentityError, WorkerUnavailableError),
                )
                if getattr(exc, "code", None) == "unsupported_capability":
                    request_level_failure = True
                next_state = (
                    "ready_loaded"
                    if request_level_failure or getattr(exc, "code", "") == "runtime_worker_cancel_failed"
                    else "crashed"
                )
                error_payload: dict[str, Any] = {
                    "message": str(exc),
                    "code": getattr(exc, "code", "runtime_worker_error"),
                }
                details = getattr(exc, "details", None)
                if isinstance(details, Mapping):
                    error_payload["details"] = dict(details)

                current_status = supervisor.status_dict()
                previous_instance_id = executing_status.get("instance_id")
                current_instance_id = current_status.get("instance_id")
                child_replaced = bool(
                    previous_instance_id
                    and current_instance_id
                    and current_instance_id != previous_instance_id
                )

                # A crash invalidates the loaded model and any cached
                # installation fingerprint, even when the supervisor has
                # already auto-restarted a fresh child.
                if next_state == "crashed":
                    with self._lock:
                        self._loaded.discard(profile.id)
                        self._loaded_pids.pop(profile.id, None)
                        self._loaded_installations.pop(profile.id, None)
                        self._loaded_adapters.pop(profile.id, None)

                if child_replaced:
                    # Persist the old process as crashed using its pre-restart
                    # identity, then create a separate row/event for the
                    # replacement.  Include the worker-reported exit code
                    # when available in the crash details.
                    crashed_status = dict(executing_status)
                    crashed_status["state"] = "crashed"
                    crashed_status["crash_code"] = error_payload["code"]
                    crashed_status["last_error"] = error_payload
                    if isinstance(details, Mapping) and details.get("returncode") is not None:
                        crashed_status["exit_code"] = details.get("returncode")
                    self._persist_instance(
                        profile,
                        supervisor,
                        status_override=crashed_status,
                        state="crashed",
                        event_type="execute_failed",
                        error=error_payload,
                        active_run_id=None,
                    )
                    # The restarted supervisor is alive but has not loaded an
                    # installation; expose that explicit state rather than
                    # attributing the crash to the new PID.
                    self._persist_instance(
                        profile,
                        supervisor,
                        state="ready_unloaded",
                        event_type="restarted",
                        active_run_id=None,
                    )
                else:
                    self._persist_instance(
                        profile,
                        supervisor,
                        state=next_state,
                        event_type="execute_failed",
                        error=error_payload,
                        active_run_id=None,
                    )
                instance_failure_persisted = True
                raise
            raw_manifest = response.get("manifest")
            if response.get("cancelled"):
                if raw_manifest is not None:
                    self._persist_instance(profile, supervisor, state="ready_loaded", event_type="cancelled_invalid", active_run_id=None)
                    instance_failure_persisted = True
                    raise WorkerSupervisorError(
                        "runtime worker returned both cancelled and manifest payloads",
                        details={"run_id": run_id},
                    )
                self._persist_instance(profile, supervisor, state="ready_loaded", event_type="cancelled", active_run_id=None)
                instance_failure_persisted = True
                raise WorkerCancelError(
                    "runtime worker cooperatively cancelled the run",
                    details={"run_id": run_id, "cooperative": True},
                )
            if not isinstance(raw_manifest, Mapping):
                raise WorkerSupervisorError("runtime worker result has no manifest")
            try:
                manifest = StagingManifest.model_validate(raw_manifest)
            except ValidationError as exc:
                raise StagingValidationError(
                    "runtime worker manifest is malformed",
                    details={"run_id": run_id},
                ) from exc
            if manifest.run_id != run_id:
                raise StagingValidationError(
                    "runtime worker manifest run_id does not match the requested run",
                    details={"requested_run_id": run_id, "manifest_run_id": manifest.run_id},
                )
            artifacts = self.staging.validate(
                manifest,
                expected_run_id=run_id,
                parent_artifacts=parent_artifacts,
            )
            raw_effective_compute = response.get("effective_compute") or {}
            if not isinstance(raw_effective_compute, Mapping):
                raise WorkerSupervisorError(
                    "runtime worker effective_compute must be an object",
                    details={"run_id": run_id},
                )
            effective_compute = dict(raw_effective_compute)
            raw_effective_payload = response.get("effective_payload")
            if raw_effective_payload is None or raw_effective_payload == {}:
                # W3/W4 workers predate the generic effective-payload field;
                # preserving the requested task is the least surprising
                # fallback and keeps their history schema compatible.
                effective_payload: dict[str, Any] = dict(payload)
            elif isinstance(raw_effective_payload, Mapping):
                effective_payload = dict(raw_effective_payload)
            else:
                raise WorkerSupervisorError(
                    "runtime worker effective_payload must be an object",
                    details={"run_id": run_id},
                )
            raw_warnings = response.get("warnings")
            if raw_warnings is None:
                warnings: list[Any] = []
            elif isinstance(raw_warnings, list):
                warnings = list(raw_warnings)
            else:
                raise WorkerSupervisorError(
                    "runtime worker warnings must be an array",
                    details={"run_id": run_id},
                )
            effective_compute.setdefault("generation_seconds", time.perf_counter() - execution_started)
            worker_status = supervisor.status_dict()
            worker_identity = worker_status.get("runtime_identity")
            if isinstance(worker_identity, Mapping):
                for key in (
                    "model_id",
                    "model_pinned_revision",
                    "model_observed_revision",
                    "runtime_package",
                    "runtime_pinned_revision",
                    "runtime_observed_revision",
                    "runtime_version",
                    "app_source_revision",
                    "python_executable",
                    "component_models",
                ):
                    if key not in effective_compute and worker_identity.get(key) is not None:
                        effective_compute[key] = worker_identity.get(key)
                self._validate_worker_model_identity(
                    selected_installation_model,
                    worker_identity,
                    run_id=run_id,
                    components=component_installations,
                )
            self._validate_worker_model_identity(
                selected_installation_model,
                effective_compute,
                run_id=run_id,
                components=component_installations,
            )
            # Worker-reported identity/compute is advisory.  The control
            # plane owns the supervisor PID and selected profile values; keep
            # those authoritative so a manifest/result cannot spoof runtime
            # provenance.
            if "worker_pid" in effective_compute:
                effective_compute["reported_worker_pid"] = effective_compute["worker_pid"]
            effective_compute["worker_pid"] = worker_status.get("pid")
            effective_compute.setdefault("profile_id", profile.id)
            if "device" in effective_compute:
                effective_compute["reported_device"] = effective_compute["device"]
                if str(effective_compute["device"]).lower() != str(profile.device).lower():
                    raise WorkerSupervisorError(
                        "runtime worker reported a device different from the selected profile",
                        details={
                            "run_id": run_id,
                            "selected_device": profile.device,
                            "reported_device": effective_compute["reported_device"],
                        },
                    )
            if "dtype" in effective_compute:
                effective_compute["reported_dtype"] = effective_compute["dtype"]
                if str(effective_compute["dtype"]).lower() != str(profile.dtype).lower():
                    raise WorkerSupervisorError(
                        "runtime worker reported a dtype different from the selected profile",
                        details={
                            "run_id": run_id,
                            "selected_dtype": profile.dtype,
                            "reported_dtype": effective_compute["reported_dtype"],
                        },
                    )
            if "memory_mode" in effective_compute:
                effective_compute["reported_memory_mode"] = effective_compute["memory_mode"]
            # Keep requested and effective memory modes distinct.  ``memory_mode``
            # is retained as the effective value for the existing W3 bridge;
            # the additive ``requested_memory_mode``/``effective_memory_mode``
            # fields make auto-selection auditable.
            requested_memory_mode = (
                effective_compute.get("requested_memory_mode")
                or runtime_config.get("memory_mode")
                or runtime_config.get("requested_memory_mode")
                or profile.memory_mode
            )
            effective_memory_mode = (
                effective_compute.get("memory_mode")
                or profile.memory_mode
            )
            effective_compute["requested_memory_mode"] = str(requested_memory_mode)
            effective_compute["effective_memory_mode"] = str(effective_memory_mode)
            effective_compute["device"] = profile.device
            effective_compute["dtype"] = profile.dtype
            effective_compute["memory_mode"] = str(effective_memory_mode)
            effective_compute.setdefault("runtime_kind", profile.runtime_kind)
            observed_model_adapter = effective_compute.get("model_adapter")
            if selected_adapter_snapshot is not None and not isinstance(observed_model_adapter, Mapping):
                raise ProtocolIdentityError(
                    "runtime worker did not report the selected model adapter",
                    details={"run_id": run_id},
                )
            if selected_adapter_snapshot is None and isinstance(observed_model_adapter, Mapping) and bool(
                observed_model_adapter.get("active", observed_model_adapter.get("loaded", False))
            ):
                raise ProtocolIdentityError(
                    "runtime worker reported an adapter for a base-only run",
                    details={"run_id": run_id, "model_adapter": dict(observed_model_adapter)},
                )
            result = RuntimeExecuteResponse(
                run_id=run_id,
                profile_id=profile.id,
                lease_id=lease.id,
                manifest=manifest,
                artifacts=artifacts,
                effective_compute=effective_compute,
                effective_payload=effective_payload,
                warnings=warnings,
                adapter_snapshot=(
                    dict(selected_adapter_snapshot)
                    if isinstance(selected_adapter_snapshot, Mapping)
                    else None
                ),
                model_adapter=(
                    dict(observed_model_adapter)
                    if isinstance(observed_model_adapter, Mapping)
                    else None
                ),
            )
            self._persist_instance(profile, supervisor, state="ready_loaded", event_type="result", active_run_id=None)
            completed = True
            return result
        except Exception as exc:
            # Manifest/staging/result validation runs after the child has
            # returned.  Keep the durable instance from being stranded in
            # ``executing`` when one of those checks rejects the output.
            # Child/protocol failures are already recorded by the inner
            # execute handler; do not append a duplicate event for them.
            if supervisor is not None and not instance_failure_persisted:
                status = supervisor.status_dict()
                status_state = str(status.get("state") or "")
                if status_state in {"crashed", "unavailable"}:
                    next_state = "crashed"
                else:
                    next_state = "ready_loaded" if profile.id in self._loaded else "ready_unloaded"
                error_payload: dict[str, Any] = {
                    "message": str(exc),
                    "code": getattr(exc, "code", "runtime_worker_error"),
                }
                details = getattr(exc, "details", None)
                if isinstance(details, Mapping):
                    error_payload["details"] = dict(details)
                self._persist_instance(
                    profile,
                    supervisor,
                    state=next_state,
                    event_type="result_failed" if next_state != "crashed" else "execute_failed",
                    error=error_payload,
                    active_run_id=None,
                )
            raise
        finally:
            self.scheduler.release(lease)
            if not completed:
                self.staging.cleanup(run_id)

    def cancel(self, profile_id: str, run_id: str, *, force: bool = False) -> dict[str, Any]:
        profile = self._profile(profile_id)
        if profile.execution_mode != "subprocess":
            raise WorkerUnavailableError("runtime profile has no process-isolated worker")
        # The execute call owns the lease and releases it only after the
        # worker has acknowledged cancellation or exited. Releasing here
        # would allow a second run to overlap a still-running child.
        supervisor = self._supervisor(profile)
        if supervisor.status.active_run_id is None and not force:
            with self._lock:
                self._pending_cancels.add(str(run_id))
            return {
                "run_id": run_id,
                "accepted": True,
                "pending": True,
                "cooperative": True,
            }
        self._persist_instance(
            profile,
            supervisor,
            state="cancelling",
            event_type="cancelling",
            active_run_id=run_id,
        )
        try:
            result = supervisor.cancel(run_id, force=force)
        except Exception as exc:
            self._persist_instance(
                profile,
                supervisor,
                state="crashed",
                event_type="cancel_failed",
                error={
                    "message": str(exc),
                    "code": getattr(exc, "code", "runtime_worker_error"),
                },
                active_run_id=None,
            )
            raise
        if result.get("terminated"):
            # Force termination has ended the child; the execution waiter will
            # observe the crash and release its lease before the queue emits a
            # terminal CANCELLED event.
            self._persist_instance(
                profile,
                supervisor,
                state="crashed",
                event_type="cancelled_terminated",
                active_run_id=None,
            )
        else:
            # A cooperative cancel acknowledgement only means the request was
            # accepted.  The child/staging/lease are still unwinding, so keep
            # the durable instance in CANCELLING until ``execute`` returns and
            # records READY_LOADED (or CRASHED).
            self._persist_instance(
                profile,
                supervisor,
                state="cancelling",
                event_type="cancel_requested",
                active_run_id=run_id,
            )
        return result

    # Descriptive aliases used by embedding code and lifecycle tests.
    get_status = status
    start_profile = start
    load_profile = load
    unload_profile = unload
    stop_profile = stop
    restart_profile = restart
    get_logs = logs
    execute_run = execute
    cancel_run = cancel

    async def aclose(self) -> None:
        # Close per-profile execution queues first so no adapter can race the
        # supervisor shutdown.  ``ExecutionQueue.close`` is async because it
        # waits for native/child work to leave its capability slot.
        for queue in list(self._queues.values()):
            try:
                await queue.close()
            except Exception:
                pass
        with self._lock:
            supervisors = list(self._supervisors.values())
            self._loaded.clear()
            self._loaded_pids.clear()
            self._loaded_installations.clear()
            self._loaded_adapters.clear()
            self._pending_cancels.clear()
        for supervisor in supervisors:
            try:
                supervisor.close()
            except Exception:
                pass
            try:
                profile_id = getattr(supervisor, "profile_id", None)
                if profile_id is not None:
                    profile = self._profile(str(profile_id))
                    self._persist_instance(profile, supervisor, state="stopped", event_type="stopped")
            except Exception:
                pass
        for lease in self.scheduler.leases():
            self.scheduler.release(lease)

    def close(self) -> None:
        """Synchronous close for embedding code outside an event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.aclose())
        else:
            # The FastAPI lifespan uses ``aclose``.  In an already-running
            # loop, stop supervisors immediately; active queues will be
            # drained by their own lifecycle owner.
            with self._lock:
                supervisors = list(self._supervisors.values())
                self._loaded.clear()
                self._loaded_pids.clear()
                self._loaded_installations.clear()
                self._loaded_adapters.clear()
                self._pending_cancels.clear()
            for supervisor in supervisors:
                try:
                    supervisor.close()
                except Exception:
                    pass


class _SubprocessExecutionAdapter:
    """Generic ``RuntimeExecutionAdapter`` bridge for a supervised worker."""

    # ExecutionQueue publishes CANCELLED only after execute_sync unwinds so
    # the worker process and scheduler lease cannot outlive the terminal event.
    deferred_cancellation = True

    def __init__(self, manager: RuntimeManager, profile: RuntimeProfile) -> None:
        self.manager = manager
        self.profile = profile
        # ACE-Step does not expose a reliable cooperative cancellation API in
        # the selected native/PT runtime.  Its profile explicitly advertises
        # owned-process termination; MiniMax remains non-interruptible and is
        # intentionally not granted this escape hatch.
        self.supports_forced_cancel = bool(
            profile.engine_id == "ace-step-1.5"
            and (profile.capabilities or {}).get("supports_terminate", False)
        )
        capability_getter = getattr(manager, "_capabilities", None)
        if callable(capability_getter):
            self.capabilities = capability_getter(profile)
        else:
            # Small embedding/test managers may expose only ``execute`` and
            # ``staging``; retain the same conservative projection used by
            # RuntimeManager rather than requiring a concrete manager type.
            self.capabilities = RuntimeManager._capabilities(profile)

    @staticmethod
    def _read_wav(payload: bytes) -> Any:
        import numpy as np

        with wave.open(io.BytesIO(payload), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
        if channels not in (1, 2) or width not in (2, 3, 4):
            raise WorkerSupervisorError("isolated worker returned unsupported PCM audio")
        if channels != 2 or width != 2:
            import soundfile as sf
            values, _ = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
            if not np.isfinite(values).all():
                raise WorkerSupervisorError("isolated worker returned non-finite audio")
            return values.T

        values = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).T
        return values.astype(np.float32) / 32767.0

    @staticmethod
    def _adapter_identity(snapshot: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if snapshot is None:
            return None
        source = snapshot.get("asset") or snapshot.get("adapter_asset")
        source = source if isinstance(source, Mapping) else snapshot
        identity = source.get("immutable_identity")
        identity = identity if isinstance(identity, Mapping) else {}
        def pick(*names: str) -> Any:
            for mapping in (snapshot, source, identity):
                for name in names:
                    if mapping.get(name) is not None:
                        return mapping.get(name)
            return None
        result = {
            "adapter_id": pick("adapter_id", "adapter_name", "name", "id", "asset_id"),
            "adapter_installation_id": pick("adapter_installation_id", "installation_id"),
            "adapter_asset_id": pick("adapter_asset_id", "asset_id", "id"),
            "format": pick("format", "adapter_format"),
            "content_sha256": pick("content_sha256", "sha256", "digest"),
            "base_installation_id": pick("base_installation_id", "base_model_installation_id"),
            "base_model_id": pick("base_model_id", "base_model"),
            "base_pinned_revision": pick("base_pinned_revision", "base_revision"),
            "scale": pick("scale", "lora_scale"),
        }
        return {key: value for key, value in result.items() if value is not None}

    @classmethod
    def _validate_worker_adapter_identity(
        cls,
        expected_snapshot: Mapping[str, Any] | None,
        effective_compute: Mapping[str, Any],
        *,
        run_id: str,
    ) -> dict[str, Any] | None:
        expected = cls._adapter_identity(expected_snapshot)
        observed_raw = effective_compute.get("model_adapter")
        observed = observed_raw if isinstance(observed_raw, Mapping) else None
        if expected is None:
            if observed and bool(observed.get("active", observed.get("loaded", False))):
                raise ProtocolIdentityError(
                    "runtime worker reported an adapter for a base-only run",
                    details={"run_id": run_id, "observed_model_adapter": dict(observed)},
                )
            return None
        if observed is None:
            raise ProtocolIdentityError(
                "runtime worker did not report the selected model adapter",
                details={"run_id": run_id, "expected_model_adapter": expected},
            )
        for key in (
            "adapter_id",
            "adapter_installation_id",
            "adapter_asset_id",
            "format",
            "content_sha256",
            "base_installation_id",
            "base_model_id",
            "base_pinned_revision",
        ):
            expected_value = expected.get(key)
            observed_value = observed.get(key)
            if expected_value is not None and observed_value is None and key in {
                "adapter_asset_id",
                "format",
                "content_sha256",
                "base_installation_id",
            }:
                raise ProtocolIdentityError(
                    "runtime worker omitted model adapter identity",
                    details={"run_id": run_id, "field": key},
                )
            if expected_value is not None and observed_value is not None and str(expected_value) != str(observed_value):
                raise ProtocolIdentityError(
                    "runtime worker reported a different model adapter identity",
                    details={
                        "run_id": run_id,
                        "field": key,
                        "expected": expected_value,
                        "observed": observed_value,
                    },
                )
        if expected.get("scale") is not None:
            try:
                expected_scale = float(expected["scale"])
                observed_scale = float(observed.get("scale"))
            except (TypeError, ValueError) as exc:
                raise ProtocolIdentityError(
                    "runtime worker reported an invalid model adapter scale",
                    details={"run_id": run_id},
                ) from exc
            if not math.isfinite(observed_scale) or abs(expected_scale - observed_scale) > 1e-6:
                raise ProtocolIdentityError(
                    "runtime worker reported a different model adapter scale",
                    details={"run_id": run_id, "expected_scale": expected_scale, "observed_scale": observed_scale},
                )
        return dict(observed)

    def execute_sync(self, run: RunEnvelope[Any]) -> ExecutionResult:
        return self.execute_sync_with_progress(run)

    def execute_sync_with_progress(
        self,
        run: RunEnvelope[Any],
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExecutionResult:
        task = run.task.model_dump(mode="json") if hasattr(run.task, "model_dump") else dict(run.task)
        run_adapter_snapshot = run.adapter_snapshot
        if run_adapter_snapshot is None:
            binding = getattr(run, "adapter_binding", None)
            candidate = getattr(binding, "snapshot", None) if binding is not None else None
            if isinstance(candidate, Mapping):
                run_adapter_snapshot = dict(candidate)
        # Task models intentionally keep engine-specific fields only.  The
        # ACE worker needs the discriminator because cover/repaint payloads
        # have no ``type`` field of their own; the MiniMax worker validates its
        # strict task schema and must not receive this orchestration field.
        if run.engine_id in {"ace-step-1.5", "ace-music-v1-flash"}:
            task.setdefault("task_type", run.task_type)
        started = time.perf_counter()

        def progress(data: dict[str, Any]) -> None:
            # The queue owns the mutable ExecutionRun and turns this callback
            # into durable RunEvents.  Keep the adapter's envelope immutable;
            # direct callers that do not provide a callback still receive the
            # same result without telemetry.
            if progress_callback is not None:
                try:
                    progress_callback(dict(data))
                except Exception:
                    # Observer failures must never invalidate a valid worker
                    # result or strand the child in ``busy``.
                    pass

        execute_kwargs: dict[str, Any] = {
            "progress_callback": progress,
            "config": (
                {"memory_mode": run.runtime.requested_memory_mode}
                if run.runtime.requested_memory_mode is not None
                else None
            ),
            "parent_artifacts": (
                {run.derivation.parent_artifact_id: run.derivation.parent_run_id}
                if run.derivation is not None and run.derivation.parent_artifact_id is not None
                else None
            ),
            "installation": run.installation_snapshot,
            "component_installations": run.component_installation_snapshots,
            # The snapshot is server-resolved and immutable.  RuntimeManager
            # validates it again before dispatch and the child verifies the
            # managed bytes/base identity.
            "adapter_snapshot": run_adapter_snapshot,
        }
        try:
            response = self.manager.execute(
                run.runtime.profile_id,
                run.id,
                task,
                **execute_kwargs,
            )
        except TypeError as exc:
            # Keep source compatibility with tiny embedding managers written
            # before W7.  A manager that explicitly rejects the new keyword
            # may retry without it only for a base-only run; adapter-bound runs
            # must fail closed rather than silently dropping the binding.
            if run_adapter_snapshot is not None or "adapter_snapshot" not in str(exc):
                raise
            execute_kwargs.pop("adapter_snapshot", None)
            response = self.manager.execute(run.runtime.profile_id, run.id, task, **execute_kwargs)
        generated: list[GeneratedArtifact] = []
        try:
            for item in response.artifacts:
                media_type = str(item["media_type"])
                payload = self.manager.staging.read_validated(run.id, item)
                if media_type == "audio/wav":
                    audio_payload = self._read_wav(payload)
                    metadata = dict(item.get("audio") or {})
                    metadata["sample_rate"] = int(metadata.get("sample_rate") or 8000)
                    payload = audio_payload
                else:
                    metadata = {}
                generated.append(
                    GeneratedArtifact(
                        id=str(item["id"]),
                        kind=str(item.get("kind") or "artifact"),
                        media_type=media_type,
                        payload=payload,
                        metadata=metadata,
                        take_index=int(item.get("take_index", 0)),
                        parent_artifact_id=item.get("parent_artifact_id"),
                        lineage=dict(item.get("lineage") or {}),
                    )
                )
        finally:
            # Once payloads are read into memory, no worker-controlled file is
            # retained.  Final history paths are written only by HistoryStore.
            try:
                self.manager.staging.cleanup(run.id)
            except Exception:
                # Cleanup is best-effort after bytes have crossed the trust
                # boundary; never mask a valid result or an earlier worker
                # error with a path-removal exception.
                pass
        if not generated:
            raise WorkerSupervisorError("isolated worker returned no artifacts")
        effective_compute = dict(response.effective_compute)
        model_adapter = self._validate_worker_adapter_identity(
            run_adapter_snapshot,
            effective_compute,
            run_id=run.id,
        )
        effective_payload = dict(getattr(response, "effective_payload", {}) or {})
        if not effective_payload:
            # Compatibility workers do not emit a generic effective payload.
            effective_payload = dict(task)
        warnings = list(getattr(response, "warnings", []) or [])
        snapshot = run.installation_snapshot or {}
        identity_payload = snapshot.get("identity") if isinstance(snapshot, dict) else None
        identity_payload = identity_payload if isinstance(identity_payload, dict) else snapshot
        model_id = str(
            (identity_payload or {}).get("model_id")
            or effective_compute.get("model_id")
            or "isolated-runtime"
        )
        task_caption = str(
            task.get("caption")
            or task.get("prompt")
            or effective_payload.get("caption")
            or effective_payload.get("prompt")
            or ""
        )
        task_lyrics = str(task.get("lyrics") or effective_payload.get("lyrics") or "")
        duration_raw = task.get("duration_seconds") or task.get("duration") or task.get("requested_duration")
        if run.task_type == "sheetsage2.transcribe":
            duration_raw = task["end_seconds"] - task["start_seconds"]
        elif run.task_type not in {"yue2.generate", "ace-step-1.5.cover", "ace-step-1.5.repaint"} and duration_raw is None:
            duration_raw = effective_payload.get("requested_duration") or effective_payload.get("duration")
        try:
            duration = float(duration_raw) if duration_raw is not None else None
        except (TypeError, ValueError):
            duration = None
        requested_seed_value = task.get("seed")
        requested_seed = int(requested_seed_value) if requested_seed_value is not None else None
        resolved_seed_value = effective_compute.get("resolved_seed")
        if resolved_seed_value is None:
            if requested_seed is None:
                raise WorkerSupervisorError(
                    "isolated worker did not report a resolved seed",
                    details={"run_id": run.id},
                )
            resolved_seed = requested_seed
        else:
            resolved_seed = int(resolved_seed_value)
        effective_memory_mode = str(effective_compute.get("memory_mode") or self.profile.memory_mode)
        runtime_observed = effective_compute.get("runtime_version")
        model_pinned_revision = (
            (identity_payload or {}).get("pinned_revision")
            or effective_compute.get("model_pinned_revision")
        )
        model_observed_revision = (
            (identity_payload or {}).get("observed_revision")
            or effective_compute.get("model_observed_revision")
        )
        provenance = ProvenanceRecord(
            engine_id=run.engine_id,
            installation_id=run.installation_id,
            runtime_profile_id=run.runtime.profile_id,
            adapter_id=str((run.runtime_profile_snapshot or {}).get("adapter_id") or "isolated"),
            model=ModelIdentity(
                model_id=model_id,
                pinned_revision=model_pinned_revision,
                observed_revision=model_observed_revision,
            ),
            runtime=RuntimeRevision(
                package_name=str(
                    effective_compute.get("runtime_package")
                    or self.profile.runtime_kind
                ),
                pinned_revision=(
                    str(effective_compute.get("runtime_pinned_revision"))
                    if effective_compute.get("runtime_pinned_revision") is not None
                    else None
                ),
                observed_revision=(
                    str(effective_compute.get("runtime_observed_revision"))
                    if effective_compute.get("runtime_observed_revision") is not None
                    else None
                ),
                observed_version=(str(runtime_observed) if runtime_observed is not None else None),
            ),
            app_source_revision=(
                str(effective_compute.get("app_source_revision"))
                if effective_compute.get("app_source_revision") is not None
                else None
            ),
            requested_seed=requested_seed,
            resolved_seed=resolved_seed,
            requested_memory_mode=run.runtime.requested_memory_mode,
            effective_memory_mode=effective_memory_mode,
            device=str(effective_compute.get("device") or self.profile.device),
            dtype=str(effective_compute.get("dtype") or self.profile.dtype),
            model_components=(
                dict(effective_compute.get("component_models"))
                if isinstance(effective_compute.get("component_models"), Mapping)
                else {}
            ),
            adapter_installation_id=(
                run.adapter_installation_id
                or (
                    run.adapter_binding.adapter_installation_id
                    if getattr(run, "adapter_binding", None) is not None
                    else None
                )
                or (model_adapter or {}).get("adapter_installation_id")
            ),
            adapter_asset_id=(
                run.adapter_asset_id
                or (
                    run.adapter_binding.adapter_asset_id
                    if getattr(run, "adapter_binding", None) is not None
                    else None
                )
                or (model_adapter or {}).get("adapter_asset_id")
            ),
            adapter_snapshot=(
                dict(run_adapter_snapshot)
                if isinstance(run_adapter_snapshot, Mapping)
                else None
            ),
        )
        runtime_package_value = effective_compute.get("runtime_package") or self.profile.runtime_kind
        history_fields = {
                "model": model_id,
                "model_revision": model_pinned_revision,
                "caption": task_caption,
                "lyrics": task_lyrics,
                "instrumental": bool(task.get("instrumental", False)),
                "seed": resolved_seed,
                "requested_duration": duration,
                "generation_seconds": float(effective_compute.get("generation_seconds") or (time.perf_counter() - started)),
                "memory_mode": effective_memory_mode,
                "requested_memory_mode": run.runtime.requested_memory_mode,
                "effective_memory_mode": effective_memory_mode,
                "dtype": str(effective_compute.get("dtype") or self.profile.dtype),
                "gpu": str(effective_compute.get("device") or self.profile.device),
                "torch_version": effective_compute.get("torch_version"),
                # Preserve the legacy field for MiniMax/reference while not
                # mislabelling ACE-Step's native runtime as Diffusers.
                "diffusers_version_or_commit": (
                    effective_compute.get("runtime_pinned_revision")
                    or effective_compute.get("runtime_version")
                )
                if str(runtime_package_value).lower() == "diffusers"
                else None,
                "runtime_version_or_revision": (
                    effective_compute.get("runtime_pinned_revision")
                    or effective_compute.get("runtime_version")
                ),
                "runtime_package": runtime_package_value,
                "runtime_pinned_revision": effective_compute.get("runtime_pinned_revision"),
                "runtime_observed_revision": effective_compute.get("runtime_observed_revision"),
                "runtime_version": effective_compute.get("runtime_version"),
                "app_source_revision": effective_compute.get("app_source_revision"),
                "python_executable": effective_compute.get("python_executable"),
                "job_type": task.get("type") or task.get("task_type") or run.task_type,
                "backend": str(
                    runtime_package_value
                    or (run.runtime_profile_snapshot or {}).get("adapter_id")
                    or self.profile.runtime_kind
                ),
                "effective_payload": effective_payload,
                "warnings": warnings,
                "effective_compute": dict(effective_compute),
                "requested_payload": dict(task),
                "task_type": run.task_type,
                "model_adapter": model_adapter,
                "adapter_snapshot": (
                    dict(run_adapter_snapshot)
                    if isinstance(run_adapter_snapshot, Mapping)
                    else None
                ),
            }
        try:
            return ExecutionResult(
                artifacts=tuple(generated),
                provenance=provenance,
                history_fields=history_fields,
                # Effective payload/warnings remain additive for runtimes that
                # have adopted the W5 ExecutionResult extension.  Adapter
                # identity is carried by provenance/history fields so this
                # bridge remains compatible with the pre-W7 dataclass.
                effective_payload=effective_payload,
                warnings=warnings,
            )
        except TypeError as exc:
            # Keep source compatibility with an embedding application that
            # still imports the pre-W5 ExecutionResult dataclass.
            if "effective_payload" not in str(exc) and "warnings" not in str(exc):
                raise
            return ExecutionResult(
                artifacts=tuple(generated),
                provenance=provenance,
                history_fields=history_fields,
            )

    def cancel_sync(self, run_id: str) -> bool:
        try:
            result = self.manager.cancel(
                self.profile.id,
                run_id,
                force=self.supports_forced_cancel,
            )
            return bool(result.get("accepted") or result.get("cancelled"))
        except Exception:
            return False


def build_runtime_router() -> APIRouter:
    router = APIRouter(prefix="/api/runtime", tags=["runtime"])

    def manager(request: Request) -> RuntimeManager:
        return request.app.state.runtime_manager

    @router.get("/profiles/{profile_id}/status", response_model=RuntimeStatusResponse)
    async def profile_status(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).status(profile_id)

    @router.post("/profiles/{profile_id}/start", response_model=RuntimeStatusResponse)
    async def profile_start(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).start(profile_id)

    @router.post("/profiles/{profile_id}/load")
    async def profile_load(profile_id: str, request: Request, payload: RuntimeActionRequest | None = None) -> dict[str, Any]:
        async with request.app.state.runtime_lifecycle_lock:
            return await asyncio.to_thread(manager(request).load, profile_id, payload.payload if payload is not None else {})

    @router.post("/profiles/{profile_id}/unload")
    async def profile_unload(profile_id: str, request: Request, payload: RuntimeActionRequest | None = None) -> dict[str, Any]:
        async with request.app.state.runtime_lifecycle_lock:
            return await asyncio.to_thread(manager(request).unload, profile_id, payload.payload if payload is not None else {})

    @router.post("/profiles/{profile_id}/stop", response_model=RuntimeStatusResponse)
    async def profile_stop(profile_id: str, request: Request) -> dict[str, Any]:
        manager(request).stop(profile_id)
        return manager(request).status(profile_id)

    @router.post("/profiles/{profile_id}/restart", response_model=RuntimeStatusResponse)
    async def profile_restart(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).restart(profile_id)

    @router.get("/profiles/{profile_id}/logs")
    async def profile_logs(profile_id: str, request: Request) -> dict[str, Any]:
        return {"profile_id": profile_id, "lines": manager(request).logs(profile_id)}

    @router.get("/scheduler")
    async def scheduler_status(request: Request) -> dict[str, Any]:
        return manager(request).scheduler.snapshot()

    @router.get("/instances")
    async def runtime_instances(
        request: Request,
        engine_id: str | None = None,
        profile_id: str | None = None,
        state: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        return {
            "instances": manager(request).list_instances(
                engine_id=engine_id,
                profile_id=profile_id,
                state=state,
                limit=limit,
            )
        }

    @router.get("/instances/{instance_id}")
    async def runtime_instance(instance_id: str, request: Request) -> dict[str, Any]:
        return manager(request).get_instance(instance_id)

    @router.get("/instances/{instance_id}/events")
    async def runtime_instance_events(instance_id: str, request: Request) -> dict[str, Any]:
        return {
            "instance_id": instance_id,
            "events": manager(request).instance_events(instance_id),
        }

    @router.get("/profiles/{profile_id}/instances")
    async def profile_instances(
        profile_id: str,
        request: Request,
        state: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        return {
            "profile_id": profile_id,
            "instances": manager(request).list_instances(
                profile_id=profile_id,
                state=state,
                limit=limit,
            ),
        }

    @router.get("/status")
    async def runtime_status(request: Request) -> dict[str, Any]:
        profiles = manager(request).domain_store.list_runtime_profiles()
        return {
            "profiles": [manager(request).status(str(item["id"])) for item in profiles],
            "instances": manager(request).list_instances(),
            "scheduler": manager(request).scheduler.snapshot(),
        }

    return router


router = build_runtime_router()


def build_runtime_alias_router() -> APIRouter:
    """Compatibility aliases alongside the W3 ``/api/runtime`` namespace."""
    aliases = APIRouter(prefix="/api/runtime-profiles", tags=["runtime"])

    def manager(request: Request) -> RuntimeManager:
        return request.app.state.runtime_manager

    @aliases.get("/{profile_id}/status", response_model=RuntimeStatusResponse)
    async def profile_status(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).status(profile_id)

    @aliases.post("/{profile_id}/start", response_model=RuntimeStatusResponse)
    async def profile_start(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).start(profile_id)

    @aliases.post("/{profile_id}/load")
    async def profile_load(profile_id: str, request: Request, payload: RuntimeActionRequest | None = None) -> dict[str, Any]:
        return manager(request).load(profile_id, payload.payload if payload is not None else {})

    @aliases.post("/{profile_id}/unload")
    async def profile_unload(profile_id: str, request: Request, payload: RuntimeActionRequest | None = None) -> dict[str, Any]:
        return manager(request).unload(profile_id, payload.payload if payload is not None else {})

    @aliases.post("/{profile_id}/stop", response_model=RuntimeStatusResponse)
    async def profile_stop(profile_id: str, request: Request) -> dict[str, Any]:
        manager(request).stop(profile_id)
        return manager(request).status(profile_id)

    @aliases.post("/{profile_id}/restart", response_model=RuntimeStatusResponse)
    async def profile_restart(profile_id: str, request: Request) -> dict[str, Any]:
        return manager(request).restart(profile_id)

    @aliases.get("/{profile_id}/logs")
    async def profile_logs(profile_id: str, request: Request) -> dict[str, Any]:
        return {"profile_id": profile_id, "lines": manager(request).logs(profile_id)}

    return aliases


runtime_alias_router = build_runtime_alias_router()


__all__ = [
    "RuntimeActionRequest",
    "RuntimeStatusResponse",
    "RuntimeExecuteResponse",
    "RuntimeManager",
    "build_runtime_router",
    "router",
    "build_runtime_alias_router",
    "runtime_alias_router",
]
