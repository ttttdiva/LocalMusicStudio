"""Backward-compatible Job API facade over the generic execution queue."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, AsyncIterator

from .engine_contracts import RunEnvelope, RuntimeProfile
from .engine_registry import EngineRegistry, get_engine_registry
from .errors import (
    InvalidRequestError,
    JobNotFoundError,
    ModelInstallationNotFoundError,
    QueueBusyError,
    RuntimeProfileNotFoundError,
)
from .execution import (
    ExecutionPersistence,
    ExecutionQueue,
    ExecutionRun,
    TERMINAL_STATUSES,
)
from .history import HistoryStore
from .resource_scheduler import ResourceScheduler
from .schemas import (
    ErrorResponse,
    GenerateRequest,
    JobResponse,
    JobStatus,
)


TERMINAL_JOB_RETENTION = 200


class _ScheduledRuntimeAdapter:
    """Acquire a shared resource lease when a queued run actually starts."""

    def __init__(
        self,
        runtime: Any,
        scheduler: ResourceScheduler,
        profile_provider: Any,
        *,
        timeout: float,
    ) -> None:
        self.runtime = runtime
        self.scheduler = scheduler
        self.profile_provider = profile_provider
        self.timeout = max(0.1, float(timeout))
        self.capabilities = runtime.capabilities

    def execute_sync(self, envelope: RunEnvelope[Any]) -> Any:
        snapshot = envelope.runtime_profile_snapshot
        if isinstance(snapshot, dict):
            profile = RuntimeProfile.model_validate(snapshot)
        else:
            profile = self.profile_provider(envelope.runtime.profile_id)
        lease = self.scheduler.acquire(profile, envelope.id, timeout=self.timeout)
        try:
            return self.runtime.execute_sync(envelope)
        finally:
            self.scheduler.release(lease)

    def execute_sync_with_progress(
        self,
        envelope: RunEnvelope[Any],
        *,
        progress_callback: Any | None = None,
    ) -> Any:
        """Optional progress-aware variant preserving scheduler ownership."""

        snapshot = envelope.runtime_profile_snapshot
        if isinstance(snapshot, dict):
            profile = RuntimeProfile.model_validate(snapshot)
        else:
            profile = self.profile_provider(envelope.runtime.profile_id)
        lease = self.scheduler.acquire(profile, envelope.id, timeout=self.timeout)
        try:
            execute_with_progress = getattr(
                self.runtime,
                "execute_sync_with_progress",
                None,
            )
            if callable(execute_with_progress):
                return execute_with_progress(
                    envelope,
                    progress_callback=progress_callback,
                )
            return self.runtime.execute_sync(envelope)
        finally:
            self.scheduler.release(lease)

    def cancel_sync(self, run_id: str) -> bool:
        return bool(self.runtime.cancel_sync(run_id))


@dataclass
class Job:
    request: GenerateRequest
    _run: ExecutionRun

    @property
    def id(self) -> str:
        return self._run.id

    @property
    def created_at(self):
        return self._run.created_at

    @property
    def started_at(self):
        return self._run.started_at

    @property
    def finished_at(self):
        return self._run.finished_at

    @property
    def status(self) -> JobStatus:
        return self._run.status

    @property
    def history_id(self) -> str | None:
        return self._run.history_id

    @property
    def error(self):
        return self._run.error

    @property
    def elapsed_seconds(self) -> float | None:
        return self._run.elapsed_seconds

    @property
    def events(self):
        return self._run.events

    @property
    def _event_condition(self):
        return self._run._event_condition

    @property
    def resolved_seed(self) -> int | None:
        result = self._run.result
        if result is None:
            return None
        return result.provenance.resolved_seed

    def emit(
        self,
        status: JobStatus,
        phase: str,
        message: str | None = None,
    ) -> None:
        self._run.emit(status, phase, message)

    def snapshot(self) -> JobResponse:
        error = None
        if self.error is not None:
            error = ErrorResponse(
                code=self.error.code,
                message=self.error.message,
                details=self.error.details,
            )

        return JobResponse(
            id=self.id,
            status=self.status,
            request=self.request,
            created_at=self.created_at.isoformat(),
            started_at=(
                self.started_at.isoformat()
                if self.started_at is not None
                else None
            ),
            finished_at=(
                self.finished_at.isoformat()
                if self.finished_at is not None
                else None
            ),
            elapsed_seconds=self.elapsed_seconds,
            history_id=self.history_id,
            error=error,
        )


class GenerationQueue:
    """Existing MiniMax Job facade.

    Request compatibility lives here/inside the registered engine mapper.
    Scheduling and resource limits live in ExecutionQueue.
    """

    def __init__(
        self,
        manager: Any,
        history: HistoryStore,
        *,
        concurrency: int | None = None,
        engine_registry: EngineRegistry | None = None,
        persistence: ExecutionPersistence | None = None,
        resource_scheduler: ResourceScheduler | None = None,
        resource_timeout: float = 30.0,
        legacy_subprocess: bool = False,
    ) -> None:
        self.manager = manager
        self.history = history
        self.engine_registry = (
            engine_registry or get_engine_registry()
        )

        registration = self.engine_registry.default_registration()
        runtime = registration.runtime_binder(manager)

        self._registration = registration
        self._execution = ExecutionQueue(
            runtime,
            history,
            concurrency=concurrency,
            persistence=persistence,
        )

        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._events_drained: set[str] = set()
        self.runtime_manager: Any | None = None
        # Explicit manager/test callers retain the historical in-process
        # compatibility path.  The production app opts this facade into the
        # promoted stable subprocess profile via ``attach_runtime_manager``.
        self._legacy_subprocess_enabled = bool(legacy_subprocess)
        self.resource_scheduler = resource_scheduler or ResourceScheduler(default_gpu_capacity=1)
        self.resource_timeout = max(0.1, float(resource_timeout))
        self._resource_scheduling_enabled = resource_scheduler is not None
        self._unload_reserved = False
        self._subprocess_admissions = 0
        if self._resource_scheduling_enabled:
            self._wrap_resource_runtime(self.resource_scheduler)

    def _wrap_resource_runtime(self, scheduler: ResourceScheduler) -> None:
        runtime = self._execution.runtime
        if isinstance(runtime, _ScheduledRuntimeAdapter):
            runtime.scheduler = scheduler
            runtime.timeout = self.resource_timeout
            runtime.profile_provider = self._profile_for_run
            return
        self._execution.runtime = _ScheduledRuntimeAdapter(
            runtime,
            scheduler,
            self._profile_for_run,
            timeout=self.resource_timeout,
        )
        self._execution.capabilities = self._execution.runtime.capabilities

    def _profile_for_run(self, profile_id: str) -> Any:
        if self.engine_registry.catalog_store is not None:
            return self.engine_registry.get_profile(
                self._registration.definition.id,
                profile_id,
            )
        return self._registration.runtime_profile

    def _legacy_profile(self) -> Any:
        """Resolve the durable stable profile used by compatibility jobs."""

        if self.engine_registry.catalog_store is not None:
            return self.engine_registry.get_profile(
                self._registration.definition.id,
                self._registration.runtime_profile.id,
            )
        return self._registration.runtime_profile

    def _legacy_uses_subprocess(self, profile: Any) -> bool:
        """Whether compatibility jobs follow RuntimeManager's worker queue."""

        return bool(
            self._legacy_subprocess_enabled
            and getattr(profile, "execution_mode", "in_process") == "subprocess"
            and self.runtime_manager is not None
        )

    def _explicit_manager_fallback(self, profile: Any, registration: Any) -> bool:
        """Preserve injected fake-manager compatibility after profile promotion."""

        if self._legacy_subprocess_enabled or self.runtime_manager is None:
            return False
        if getattr(profile, "execution_mode", "in_process") != "subprocess":
            return False
        if getattr(profile, "id", None) != getattr(registration.runtime_profile, "id", None):
            return False
        # A caller that supplies a worker factory explicitly is asking for
        # the isolated path even when it also injects a manager for tests.
        return getattr(self.runtime_manager, "worker_factory", None) is None

    def _isolated_queue_for_run(self, run_id: str) -> Any | None:
        """Find the RuntimeManager queue that owns a compatibility run."""

        manager = self.runtime_manager
        queues = getattr(manager, "_queues", {}) if manager is not None else {}
        if not isinstance(queues, dict):
            return None
        for isolated_queue in list(queues.values()):
            try:
                isolated_queue.get(run_id)
            except JobNotFoundError:
                continue
            return isolated_queue
        return None

    def attach_resource_scheduler(self, scheduler: ResourceScheduler) -> None:
        with self._lock:
            if self._execution.has_nonterminal():
                raise RuntimeError("cannot rebind resource scheduler with active runs")
            self.resource_scheduler = scheduler
            self._resource_scheduling_enabled = True
            self._wrap_resource_runtime(scheduler)

    def attach_runtime_manager(
        self,
        runtime_manager: Any,
        *,
        legacy_subprocess: bool | None = None,
    ) -> None:
        """Attach optional W3 process-isolated dispatch.

        The legacy MiniMax execution queue remains untouched; only a runtime
        profile explicitly marked ``execution_mode=subprocess`` takes this
        branch.
        """
        with self._lock:
            if self._execution.has_nonterminal():
                raise RuntimeError("cannot rebind runtime manager with active runs")
            self.runtime_manager = runtime_manager
            if legacy_subprocess is not None:
                self._legacy_subprocess_enabled = bool(legacy_subprocess)
            scheduler = getattr(runtime_manager, "scheduler", None)
            if scheduler is not None and all(callable(getattr(scheduler, name, None)) for name in ("acquire", "release")):
                self.resource_scheduler = scheduler
                self._resource_scheduling_enabled = True
                timeout = getattr(runtime_manager, "resource_timeout", None)
                if timeout is not None:
                    self.resource_timeout = max(0.1, float(timeout))
                self._wrap_resource_runtime(scheduler)

    def attach_persistence(self, persistence: ExecutionPersistence) -> None:
        self._execution.attach_persistence(persistence)

    def attach_engine_registry(self, registry: EngineRegistry) -> None:
        """Bind this facade to the owning app's isolated registry.

        Embedders may construct a queue before ``create_app``.  Updating the
        resolver keeps legacy and generic submissions on the app's durable
        catalog while retaining the already-created runtime adapter.
        """

        if self._execution.has_nonterminal():
            raise RuntimeError("cannot rebind an active generation queue")
        registration = registry.default_registration()
        rebound_runtime = registration.runtime_binder(self.manager)
        if rebound_runtime.capabilities != self._execution.capabilities:
            raise ValueError(
                "the app registry runtime capabilities do not match the queue"
            )
        self._execution.runtime = rebound_runtime
        self._execution.capabilities = rebound_runtime.capabilities
        self.engine_registry = registry
        self._registration = registration
        if self._resource_scheduling_enabled:
            self._wrap_resource_runtime(self.resource_scheduler)

    @staticmethod
    def _catalog_matches_loaded_runtime(
        installation: Any,
        profile: Any,
        registration: Any,
    ) -> bool:
        """Reject same-ID catalog edits that this process has not loaded."""

        loaded_installation = registration.installation
        loaded_profile = registration.runtime_profile
        return (
            installation.id == loaded_installation.id
            and installation.engine_id == loaded_installation.engine_id
            and installation.model_id == loaded_installation.model_id
            and installation.source == loaded_installation.source
            and installation.location == loaded_installation.location
            and installation.pinned_revision == loaded_installation.pinned_revision
            and profile.id == loaded_profile.id
            and profile.engine_id == loaded_profile.engine_id
            and profile.adapter_id == loaded_profile.adapter_id
            and profile.device_family == loaded_profile.device_family
            and profile.device == loaded_profile.device
            and profile.dtype == loaded_profile.dtype
            and profile.memory_mode == loaded_profile.memory_mode
        )

    def _manager_matches_catalog(
        self,
        installation: Any,
        profile: Any,
    ) -> bool:
        """Ensure the selected catalog describes the actually loaded model."""

        status_getter = getattr(self.manager, "status", None)
        if not callable(status_getter):
            return True
        status = status_getter()
        if not isinstance(status, dict):
            return True
        # Lightweight test/embedding managers may expose only a model label
        # (for example ``model_id='mock'``) without asserting that it is the
        # MiniMax runtime.  Require a runtime identity field before treating
        # model metadata as authoritative; the real ModelManager always has
        # engine_id/model_source.
        has_runtime_identity = any(
            status.get(key) is not None
            for key in ("engine_id", "installation_id", "model_source")
        )
        loaded_installation_id = status.get("installation_id")
        if has_runtime_identity and loaded_installation_id is not None and str(loaded_installation_id) != installation.id:
            return False
        loaded_profile_id = status.get("runtime_profile_id")
        if loaded_profile_id is not None and str(loaded_profile_id) != profile.id:
            return False
        model_id = status.get("model_id")
        if has_runtime_identity and model_id is not None and str(model_id) != installation.model_id:
            return False
        source = status.get("model_source")
        if has_runtime_identity and source is not None and str(source) != installation.source:
            return False
        if has_runtime_identity and installation.location is not None:
            model_path = status.get("model_path")
            if model_path is not None:
                try:
                    observed_path = str(Path(str(model_path)).expanduser().resolve())
                except (OSError, RuntimeError):
                    observed_path = str(model_path)
                if observed_path != installation.location:
                    return False
        # Device/dtype/memory are mutable MiniMax lifecycle settings.  They
        # may legitimately differ from the code default after a successful
        # model load (for example ``cuda:1`` or float16), so the catalog gate
        # must not reject a healthy legacy load solely on effective compute.
        # Profile metadata edits are still rejected by
        # ``_catalog_matches_loaded_runtime`` above; W3 will make selected
        # profile compute state explicit for isolated workers.
        return True

    async def submit(self, request: GenerateRequest) -> Job:
        if self._unload_reserved:
            raise QueueBusyError(details={"action": "wait_for_unload"})
        # Legacy requests resolve the same durable defaults as generic runs;
        # they are intentionally pinned to the stable MiniMax compatibility
        # IDs, independent of generic default changes.
        installation = self._registration.installation
        profile = self._registration.runtime_profile
        if self.engine_registry.catalog_store is not None:
            installation = self.engine_registry.get_installation(
                self._registration.definition.id,
                self._registration.installation.id,
            )
            profile = self.engine_registry.get_profile(
                self._registration.definition.id,
                self._registration.runtime_profile.id,
            )
            if not installation.enabled or not installation.usable:
                raise InvalidRequestError(
                    "The stable model installation is disabled or unusable.",
                    details={"installation_id": installation.id},
                )
            if not profile.enabled:
                raise InvalidRequestError(
                    "The stable runtime profile is disabled.",
                    details={"runtime_profile_id": profile.id},
                )
            # The in-process compatibility adapter must match the loaded
            # ModelManager identity exactly.  A promoted subprocess profile
            # owns its own installation in RuntimeManager and therefore does
            # not consult the control-plane manager at all.
            if (
                profile.execution_mode != "subprocess"
                or self._explicit_manager_fallback(profile, self._registration)
            ) and (
                not self._catalog_matches_loaded_runtime(
                    installation,
                    profile,
                    self._registration,
                )
                or not self._manager_matches_catalog(installation, profile)
            ):
                raise InvalidRequestError(
                    "The durable default configuration is not loaded by this process.",
                    details={
                        "installation_id": installation.id,
                        "runtime_profile_id": profile.id,
                        "action": "load_model_or_select_loaded_default",
                    },
                )
        job_id = str(uuid.uuid4())
        envelope = self._registration.compatibility_mapper(
            request,
            job_id,
        )
        if self.engine_registry.catalog_store is not None:
            # Legacy requests still use stable MiniMax IDs, but capture the
            # selected catalog state at submission so queued jobs cannot be
            # reinterpreted by a later profile edit.
            envelope = replace(
                envelope,
                engine_snapshot=self._registration.definition.model_dump(mode="json"),
                task_snapshot=self._registration.definition.tasks[0].model_dump(mode="json"),
                installation_snapshot=installation.model_dump(mode="json"),
                runtime_profile_snapshot=profile.model_dump(mode="json"),
            )
        # Resource reservation happens inside the execution worker, not while
        # accepting the HTTP request.  This preserves the legacy FIFO queue:
        # later jobs remain queued instead of blocking submission behind an
        # active subprocess/GPU lease.
        if self._legacy_uses_subprocess(profile):
            runtime_manager = self.runtime_manager
            if runtime_manager is None:
                # This should only be reachable for an embedding caller that
                # opted into the flag without attaching a RuntimeManager.
                raise InvalidRequestError(
                    "The stable compatibility profile has no isolated worker manager.",
                    details={
                        "engine_id": envelope.engine_id,
                        "runtime_profile_id": envelope.runtime.profile_id,
                        "action": "configure_runtime_manager",
                    },
                )
            run = await runtime_manager.submit_envelope(envelope)
        else:
            run = await self._execution.submit(envelope)
        job = Job(request=request, _run=run)

        with self._lock:
            self._jobs[job.id] = job

        return job

    async def submit_envelope(self, envelope: RunEnvelope[Any]) -> ExecutionRun:
        if self._unload_reserved:
            raise QueueBusyError(details={"action": "wait_for_unload"})
        # W2 keeps the in-process compatibility queue intentionally bound to
        # the MiniMax runtime. A configured non-default engine/installation/
        # profile must fail explicitly until W3 provides process-isolated
        # dispatch; never silently route it through MiniMax.
        registration = self.engine_registry.get(envelope.engine_id)
        try:
            installation = self.engine_registry.get_installation(
                envelope.engine_id,
                envelope.installation_id,
            )
            profile = self.engine_registry.get_profile(
                envelope.engine_id,
                envelope.runtime.profile_id,
            )
        except (JobNotFoundError, KeyError, ModelInstallationNotFoundError, RuntimeProfileNotFoundError):
            # Registry methods normally raise typed catalog errors; retain a
            # single explicit request error for custom compatibility stubs.
            raise InvalidRequestError(
                "The requested model installation/runtime profile is unavailable.",
                details={"engine_id": envelope.engine_id},
            ) from None
        if not installation.enabled or not installation.usable:
            raise InvalidRequestError(
                "The requested model installation is disabled or unusable.",
                details={"engine_id": envelope.engine_id, "installation_id": installation.id},
            )
        if not profile.enabled:
            raise InvalidRequestError(
                "The requested runtime profile is disabled.",
                details={"engine_id": envelope.engine_id, "runtime_profile_id": profile.id},
            )
        if profile.execution_mode != "subprocess" and profile.adapter_id != registration.runtime_profile.adapter_id:
            raise InvalidRequestError(
                "The requested runtime profile adapter is not registered for this engine.",
                details={
                    "engine_id": envelope.engine_id,
                    "runtime_profile_id": profile.id,
                    "adapter_id": profile.adapter_id,
                },
            )
        if profile.execution_mode == "subprocess":
            # W4 promotes the stable catalog profile to a subprocess. Keep
            # explicitly injected fake/in-process managers working for legacy
            # tests and embedders when no worker factory was supplied; this
            # fallback is limited to the stable registration.
            if self._explicit_manager_fallback(profile, registration):
                if not self._catalog_matches_loaded_runtime(
                    installation,
                    profile,
                    self._registration,
                ) or not self._manager_matches_catalog(installation, profile):
                    raise InvalidRequestError(
                        "The requested model installation/runtime profile is not loaded by this process.",
                        details={
                            "engine_id": envelope.engine_id,
                            "installation_id": envelope.installation_id,
                            "runtime_profile_id": envelope.runtime.profile_id,
                            "action": "load_model_or_select_loaded_default",
                        },
                    )
                return await self._execution.submit(envelope)
            runtime_manager = self.runtime_manager
            if runtime_manager is None:
                raise InvalidRequestError(
                    "The requested runtime profile has no isolated worker manager.",
                    details={
                        "engine_id": envelope.engine_id,
                        "runtime_profile_id": profile.id,
                        "action": "configure_runtime_manager",
                    },
                )
            # Recheck while holding the same admission lock used by
            # ``reserve_unload``.  This closes the race where an isolated
            # queue is created after unload has scanned existing queues.
            with self._lock:
                if self._unload_reserved:
                    raise QueueBusyError(details={"action": "wait_for_unload"})
                self._subprocess_admissions += 1
            try:
                return await runtime_manager.submit_envelope(envelope)
            finally:
                with self._lock:
                    self._subprocess_admissions = max(0, self._subprocess_admissions - 1)
        if registration.definition.id != self._registration.definition.id:
            raise InvalidRequestError(
                "This process has no runtime dispatch for the requested engine.",
                details={
                    "engine_id": envelope.engine_id,
                    "action": "select_supported_runtime",
                },
            )
        if not self._catalog_matches_loaded_runtime(
            installation,
            profile,
            self._registration,
        ) or not self._manager_matches_catalog(installation, profile):
            raise InvalidRequestError(
                "The requested model installation/runtime profile is not loaded by this process.",
                details={
                    "engine_id": envelope.engine_id,
                    "installation_id": envelope.installation_id,
                    "loaded_installation_id": self._registration.installation.id,
                    "runtime_profile_id": envelope.runtime.profile_id,
                    "loaded_runtime_profile_id": self._registration.runtime_profile.id,
                    "action": "load_model_or_select_loaded_default",
                },
            )
        return await self._execution.submit(envelope)

    async def enqueue(self, request: GenerateRequest) -> Job:
        return await self.submit(request)

    def get(self, job_id: str) -> Job:
        with self._lock:
            try:
                return self._jobs[job_id]
            except KeyError as exc:
                raise JobNotFoundError() from exc

    def get_run(self, run_id: str) -> ExecutionRun:
        try:
            return self._execution.get(run_id)
        except JobNotFoundError:
            isolated_queue = self._isolated_queue_for_run(run_id)
            if isolated_queue is not None:
                return isolated_queue.get(run_id)
            raise

    def list(self, *, limit: int = 100) -> list[JobResponse]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda job: job.created_at,
                reverse=True,
            )
        return [
            job.snapshot()
            for job in jobs[: max(0, limit)]
        ]

    def has_nonterminal(self) -> bool:
        if self._execution.has_nonterminal():
            return True
        manager = self.runtime_manager
        queues = getattr(manager, "_queues", {}) if manager is not None else {}
        return any(queue.has_nonterminal() for queue in queues.values())

    has_pending = has_nonterminal

    def reserve_unload(self) -> None:
        with self._lock:
            if self._unload_reserved:
                raise QueueBusyError(details={"action": "wait_for_unload"})
            # Set the gate before inspecting isolated queues so no new worker
            # submission can race the check.  Existing isolated work remains
            # visible through their per-profile execution queues.
            self._unload_reserved = True
            legacy_reserved = False
            try:
                self._execution.reserve_exclusive_operation()
                legacy_reserved = True
                manager = self.runtime_manager
                queues = getattr(manager, "_queues", {}) if manager is not None else {}
                if self._subprocess_admissions or any(queue.has_nonterminal() for queue in queues.values()):
                    self._execution.release_exclusive_operation()
                    legacy_reserved = False
                    self._unload_reserved = False
                    raise QueueBusyError(details={"action": "wait_for_jobs"})
            except BaseException:
                if legacy_reserved:
                    self._execution.release_exclusive_operation()
                self._unload_reserved = False
                raise

    def release_unload(self) -> None:
        with self._lock:
            self._unload_reserved = False
            self._execution.release_exclusive_operation()

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        isolated_queue = self._isolated_queue_for_run(job_id)
        if isolated_queue is not None:
            isolated_queue.cancel(job_id)
        else:
            self._execution.cancel(job_id)
        return job

    def cancel_run(self, run_id: str) -> ExecutionRun:
        try:
            return self._execution.cancel(run_id)
        except JobNotFoundError:
            isolated_queue = self._isolated_queue_for_run(run_id)
            if isolated_queue is not None:
                return isolated_queue.cancel(run_id)
            raise

    def _prune_terminal_jobs(self) -> None:
        with self._lock:
            terminal_jobs = [
                job
                for job in self._jobs.values()
                if (
                    job.status in TERMINAL_STATUSES
                    and job.id in self._events_drained
                )
            ]

            if len(terminal_jobs) <= TERMINAL_JOB_RETENTION:
                return

            terminal_jobs.sort(
                key=lambda item: (
                    item.finished_at or item.created_at
                ),
                reverse=True,
            )
            keep_ids = {
                job.id
                for job in terminal_jobs[
                    :TERMINAL_JOB_RETENTION
                ]
            }

            active_ids = {
                job.id
                for job in self._jobs.values()
                if job.status not in TERMINAL_STATUSES
            }

            for job_id in list(self._jobs):
                if job_id in keep_ids or job_id in active_ids:
                    continue
                job = self._jobs[job_id]
                if (
                    job.status in TERMINAL_STATUSES
                    and job_id in self._events_drained
                ):
                    del self._jobs[job_id]
                    self._events_drained.discard(job_id)
                    owner = self._isolated_queue_for_run(job_id) or self._execution
                    owner.discard(job_id)

    async def events(
        self,
        job_id: str,
        *,
        poll_interval: float = 0.1,
    ) -> AsyncIterator[dict[str, Any]]:
        self.get(job_id)
        isolated_queue = self._isolated_queue_for_run(job_id)
        owner = isolated_queue or self._execution
        async for event in owner.events(job_id, poll_interval=poll_interval):
            yield event

        with self._lock:
            self._events_drained.add(job_id)
        self._prune_terminal_jobs()

    async def wait(
        self,
        job_id: str,
        *,
        timeout: float | None = None,
    ) -> Job:
        job = self.get(job_id)
        isolated_queue = self._isolated_queue_for_run(job_id)
        owner = isolated_queue or self._execution
        await owner.wait(job_id, timeout=timeout)
        return job

    async def close(self) -> None:
        await self._execution.close()
        # A queue can be used directly by an embedder without the app
        # lifespan's RuntimeManager.aclose hook.  Drain isolated profile
        # queues as well so their worker threads cannot outlive the facade.
        manager = self.runtime_manager
        queues = getattr(manager, "_queues", {}) if manager is not None else {}
        if isinstance(queues, dict):
            for isolated_queue in list(queues.values()):
                if isolated_queue is self._execution:
                    continue
                try:
                    await isolated_queue.close()
                except Exception:
                    # Preserve the historical close contract: one malformed
                    # profile queue must not prevent other queues from
                    # shutting down.
                    continue

    def _wait_for_execution(self) -> None:
        self._execution.wait_for_idle_sync()

    def reopen(self) -> None:
        self._execution.reopen()


JobQueue = GenerationQueue
InferenceQueue = GenerationQueue


__all__ = [
    "Job",
    "GenerationQueue",
    "JobQueue",
    "InferenceQueue",
    "TERMINAL_STATUSES",
    "TERMINAL_JOB_RETENTION",
]
