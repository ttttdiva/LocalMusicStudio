"""Engine-neutral execution queue."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Mapping, Protocol, runtime_checkable

from .engine_contracts import (
    ExecutionResult,
    ExecutionResultStore,
    RunEnvelope,
    RuntimeExecutionAdapter,
)
from .errors import (
    ArtifactIntegrityError,
    BackendError,
    JobCancellationError,
    JobNotFoundError,
    OutputWriteError,
    PersistenceUnavailableError,
    QueueBusyError,
    QueueClosedError,
    classify_exception,
)
from .schemas import JobStatus


logger = logging.getLogger("minimax")

TERMINAL_STATUSES = {
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
}

COMPLETION_VALIDATION_ERRORS = (
    ArtifactIntegrityError,
    OutputWriteError,
    ValueError,
    TypeError,
    KeyError,
    OverflowError,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@runtime_checkable
class ExecutionPersistence(Protocol):
    def persist_execution_event(
        self,
        run: "ExecutionRun",
        event: dict[str, Any],
    ) -> None:
        ...


@dataclass
class ExecutionRun:
    envelope: RunEnvelope[Any]
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    status: JobStatus = JobStatus.QUEUED
    history_id: str | None = None
    error: BackendError | None = None
    result: ExecutionResult | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    _event_condition: threading.Condition = field(
        default_factory=threading.Condition,
        repr=False,
    )
    history_record: dict[str, Any] | None = None
    _event_sink: Callable[["ExecutionRun", dict[str, Any]], None] | None = field(
        default=None,
        repr=False,
    )
    # Process-isolated adapters acknowledge cancellation before their child
    # has actually unwound.  Keep this flag out of the public wire schema and
    # publish CANCELLED only after execute_sync returns (and its resource
    # lease has been released).
    cancel_requested: bool = False

    @property
    def id(self) -> str:
        return self.envelope.id

    @property
    def elapsed_seconds(self) -> float | None:
        start = self.started_at or self.created_at
        end = self.finished_at or _now()
        return max(0.0, (end - start).total_seconds())

    def _emit_locked(
        self,
        status: JobStatus,
        phase: str,
        message: str | None = None,
        *,
        data: Mapping[str, Any] | None = None,
        persist: bool = True,
    ) -> None:
        """Publish one state/event transition while _event_condition is held.

        Non-completion transitions publish in-memory state before persistence
        so cancellation observes SAVING while its durable event is being
        written. COMPLETED is different: the persistence sink validates and
        finalizes artifacts, so completion is published only after that sink
        succeeds. This prevents a rejected artifact from appearing completed
        in memory while the durable row remains saving.
        """

        event = {
            "job_id": self.id,
            "status": status.value,
            "phase": phase,
            "elapsed_seconds": self.elapsed_seconds or 0.0,
            "message": message,
            # Keep structured worker/UI telemetry alongside the stable event
            # envelope.  ``data`` is intentionally copied so an observer
            # cannot mutate the event after it has been persisted.
            "data": dict(data or {}),
            "created_at": _now().isoformat(),
        }

        # Terminal transitions are a durability boundary.  Publish them only
        # after the sink has accepted the event so callers waiting on a
        # terminal in-memory status cannot observe ``FAILED``/``CANCELLED``
        # while SQLite is still ``SAVING``.  If the sink itself fails, still
        # make the run terminal and notify waiters before propagating the
        # persistence error; this prevents a stranded in-memory run while
        # preserving the failure for the caller's recovery path.
        if (
            status is JobStatus.COMPLETED
            and persist
            and self._event_sink is not None
        ):
            # Completion validation is performed by the persistence sink.  If
            # it rejects the artifact, leave the in-memory run in SAVING so
            # the outer error path can classify/clean up the committed
            # history before publishing FAILED.
            self._event_sink(self, event)
            self.status = status
            self.events.append(event)
            self._event_condition.notify_all()
            return

        if (
            status in {JobStatus.FAILED, JobStatus.CANCELLED}
            and persist
            and self._event_sink is not None
        ):
            try:
                self._event_sink(self, event)
            except BaseException:
                self.status = status
                self.events.append(event)
                self._event_condition.notify_all()
                raise
            self.status = status
            self.events.append(event)
            self._event_condition.notify_all()
            return

        self.status = status
        try:
            if persist and self._event_sink is not None:
                self._event_sink(self, event)
        finally:
            self.events.append(event)
            self._event_condition.notify_all()

    def emit(
        self,
        status: JobStatus,
        phase: str,
        message: str | None = None,
        *,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        with self._event_condition:
            self._emit_locked(status, phase, message, data=data)


class ExecutionQueue:
    def __init__(
        self,
        runtime: RuntimeExecutionAdapter,
        result_store: ExecutionResultStore,
        *,
        concurrency: int | None = None,
        persistence: ExecutionPersistence | None = None,
    ) -> None:
        maximum = int(runtime.capabilities.max_concurrency)
        limit = maximum if concurrency is None else int(concurrency)

        if limit < 1 or limit > maximum:
            raise ValueError(
                "concurrency must be between 1 and the runtime capability "
                f"max_concurrency={maximum}"
            )

        self.runtime = runtime
        self.result_store = result_store
        self.capabilities = runtime.capabilities
        self.concurrency = limit
        self.persistence = persistence

        self._runs: dict[str, ExecutionRun] = {}
        self._pending: deque[ExecutionRun] = deque()
        self._active_run_ids: set[str] = set()
        self._lock = threading.RLock()
        self._execution_slots = threading.BoundedSemaphore(limit)
        self._worker_count = 0
        self._closed = False
        self._exclusive_reserved = False

    def attach_persistence(self, persistence: ExecutionPersistence) -> None:
        with self._lock:
            if self._runs or self._pending or self._active_run_ids:
                raise ValueError(
                    "persistence must be attached before runs are submitted"
                )
            self.persistence = persistence

    def _event_sink(
        self,
    ) -> Callable[[ExecutionRun, dict[str, Any]], None] | None:
        persist = getattr(self.persistence, "persist_execution_event", None)
        return persist if callable(persist) else None

    def _cleanup_invalid_committed_history(
        self,
        run: ExecutionRun,
        error: BackendError,
    ) -> None:
        """Best-effort cleanup after deterministic completion validation fails.

        The compatibility history is written before durable artifact
        finalization. If finalization proves that history invalid, remove only
        that just-created history record when the result store exposes the
        existing HistoryStore-style delete API. The failed durable run never
        keeps a history_id, even if cleanup itself cannot be completed.
        """

        history_id = run.history_id
        if history_id is None:
            return

        details = dict(error.details)
        details["history_id"] = history_id
        delete = getattr(self.result_store, "delete", None)
        if callable(delete):
            try:
                delete(history_id)
            except Exception as cleanup_exc:
                details["history_cleanup"] = "failed"
                details["history_cleanup_error"] = type(cleanup_exc).__name__
                logger.exception(
                    "invalid_history_cleanup_failed id=%s history_id=%s",
                    run.id,
                    history_id,
                )
            else:
                details["history_cleanup"] = "deleted"
        else:
            details["history_cleanup"] = "unavailable"

        error.details = details
        run.history_id = None
        run.history_record = None

    async def submit(
        self,
        envelope: RunEnvelope[Any],
    ) -> ExecutionRun:
        with self._lock:
            if self._closed:
                raise QueueClosedError()
            if self._exclusive_reserved:
                raise QueueBusyError(
                    details={"action": "wait_for_unload"}
                )
            if envelope.id in self._runs:
                raise ValueError(
                    f"duplicate run id: {envelope.id}"
                )

            run = ExecutionRun(
                envelope=envelope,
                _event_sink=self._event_sink(),
            )
            run.emit(JobStatus.QUEUED, "queued")
            self._runs[run.id] = run
            self._pending.append(run)
            self._start_workers_locked()
            return run

    def _start_workers_locked(self) -> None:
        if self._closed:
            return

        runnable = sum(
            1
            for run in self._pending
            if run.status is JobStatus.QUEUED
        )
        available = self.concurrency - self._worker_count
        count = min(runnable, available)

        for _ in range(count):
            self._worker_count += 1
            asyncio.create_task(self._worker_loop())

    async def _worker_loop(self) -> None:
        try:
            while True:
                with self._lock:
                    run: ExecutionRun | None = None
                    while self._pending:
                        candidate = self._pending.popleft()
                        if candidate.status is JobStatus.QUEUED:
                            run = candidate
                            break
                    if run is None:
                        return

                    closed = self._closed

                if closed:
                    run.finished_at = _now()
                    run.emit(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Queue closed before job started",
                    )
                    continue

                loop = asyncio.get_running_loop()
                future = loop.run_in_executor(
                    None,
                    self._process_sync,
                    run,
                )

                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    # asyncio task cancellation must not abandon an active
                    # native/CUDA thread. Wait for the actual execution to
                    # leave its capability slot before allowing loop teardown.
                    await asyncio.shield(future)
                    raise
        finally:
            with self._lock:
                self._worker_count = max(
                    0,
                    self._worker_count - 1,
                )
                if not self._closed:
                    self._start_workers_locked()

    def _process_sync(self, run: ExecutionRun) -> None:
        with self._execution_slots:
            with self._lock:
                self._active_run_ids.add(run.id)
            try:
                self._process_sync_impl(run)
            finally:
                with self._lock:
                    self._active_run_ids.discard(run.id)

    def _process_sync_impl(self, run: ExecutionRun) -> None:
        try:
            with self._lock:
                if run.status is JobStatus.CANCELLED:
                    return
                if run.status is not JobStatus.QUEUED:
                    return
                run.started_at = _now()
                run.emit(JobStatus.LOADING, "Preparing")

            run.emit(JobStatus.GENERATING, "Generating")

            # Subprocess-capable adapters may expose an additive progress
            # method.  Keep the long-standing ``execute_sync(envelope)``
            # contract for MiniMax and third-party adapters while giving the
            # queue a callback tied to the actual mutable ExecutionRun so
            # worker progress becomes durable RunEvents.
            def progress(data: dict[str, Any]) -> None:
                if not isinstance(data, dict):
                    return
                fraction = data.get("fraction")
                worker_message = data.get("message")
                message = (
                    # A worker's own human-readable status (for example the
                    # current stage and generated seconds) is more useful
                    # than the generic label; it is bounded for the event log.
                    worker_message.strip()[:300]
                    if isinstance(worker_message, str) and worker_message.strip()
                    else f"Worker progress {float(fraction) * 100:.0f}%"
                    if isinstance(fraction, (int, float))
                    else "Worker progress"
                )
                try:
                    run.emit(
                        JobStatus.GENERATING,
                        "progress",
                        message,
                        data=dict(data),
                    )
                except Exception:
                    # Progress is diagnostic/UI telemetry.  Persistence or
                    # observer failures must never invalidate a valid result.
                    pass

            execute_with_progress = getattr(
                self.runtime,
                "execute_sync_with_progress",
                None,
            )
            if callable(execute_with_progress):
                result = execute_with_progress(
                    run.envelope,
                    progress_callback=progress,
                )
            else:
                result = self.runtime.execute_sync(run.envelope)

            # An interruptible future runtime may have accepted cancellation
            # while execute_sync was returning.
            if run.status is JobStatus.CANCELLED:
                return
            with run._event_condition:
                if run.cancel_requested:
                    run.finished_at = _now()
                    run._emit_locked(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Active runtime cancellation completed",
                    )
                    return

            # Saving is the commit boundary.  Serialize the cancellation check
            # and transition so cancellation either wins before SAVING or sees
            # SAVING and is rejected without producing a cancelled/artifact
            # split-brain record.
            with run._event_condition:
                if run.status is JobStatus.CANCELLED:
                    return
                if run.cancel_requested:
                    run.finished_at = _now()
                    run._emit_locked(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Active runtime cancellation completed",
                    )
                    return
                run.result = result
                run._emit_locked(JobStatus.SAVING, "saving", "Saving")

            metadata = self.result_store.save_execution(
                run.envelope,
                result,
            )
            run.history_id = str(metadata["id"])
            run.history_record = metadata
            # HistoryStore has written the compatibility record at this point;
            # the durable DomainStore sink still has to validate/finalize
            # artifacts.  Keep this as a same-status transition so the
            # database status enum and migration remain unchanged while the
            # UI can distinguish the finalization boundary.
            run.emit(
                JobStatus.SAVING,
                "finalizing",
                "Finalizing artifacts",
                data={"history_id": run.history_id},
            )
            run.finished_at = _now()
            run.emit(JobStatus.COMPLETED, "completed")
        except BaseException as exc:
            error = classify_exception(exc)
            with run._event_condition:
                if run.status is JobStatus.CANCELLED:
                    return
                if run.cancel_requested:
                    run.finished_at = _now()
                    run._emit_locked(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Active runtime cancellation completed",
                    )
                    return

                completion_persistence_failed = (
                    run.status is JobStatus.SAVING
                    and run.history_record is not None
                )
                if (
                    completion_persistence_failed
                    and isinstance(exc, PersistenceUnavailableError)
                ):
                    # The filesystem v1 history was committed and validated by
                    # HistoryStore, but durable SQLite completion is
                    # temporarily unavailable. Preserve that record for the
                    # existing startup recovery path. This is the only
                    # completion failure allowed to publish COMPLETED without
                    # a successful durable completion event.
                    logger.exception(
                        "job_completion_persistence_failed id=%s history_id=%s",
                        run.id,
                        run.history_id,
                    )
                    run._emit_locked(
                        JobStatus.COMPLETED,
                        "completed",
                        "Durable completion metadata will be recovered on restart",
                        persist=False,
                    )
                    return

                if (
                    completion_persistence_failed
                    and isinstance(exc, COMPLETION_VALIDATION_ERRORS)
                ):
                    self._cleanup_invalid_committed_history(run, error)

                run.error = error
                run.finished_at = _now()
                failed_phase = run.status.value
                logger.exception(
                    "job_failed id=%s phase=%s elapsed=%.3f",
                    run.id,
                    failed_phase,
                    run.elapsed_seconds or 0.0,
                )
                try:
                    run._emit_locked(
                        JobStatus.FAILED,
                        "failed",
                        run.error.message,
                    )
                except Exception:
                    # A failed persistence sink must not strand the in-memory
                    # run. _emit_locked has already published FAILED and
                    # notified waiters before re-raising the sink exception.
                    logger.exception(
                        "job_failure_event_persistence_failed id=%s code=%s",
                        run.id,
                        run.error.code,
                    )

    def get(self, run_id: str) -> ExecutionRun:
        with self._lock:
            try:
                return self._runs[run_id]
            except KeyError as exc:
                raise JobNotFoundError() from exc

    def list(self) -> list[ExecutionRun]:
        with self._lock:
            return sorted(
                self._runs.values(),
                key=lambda run: run.created_at,
                reverse=True,
            )

    def has_nonterminal(self) -> bool:
        with self._lock:
            return bool(self._active_run_ids) or any(
                run.status not in TERMINAL_STATUSES
                for run in self._runs.values()
            )

    def reserve_exclusive_operation(self) -> None:
        with self._lock:
            if self._exclusive_reserved:
                raise QueueBusyError(
                    details={"action": "wait_for_unload"}
                )
            if self._active_run_ids or any(
                run.status not in TERMINAL_STATUSES
                for run in self._runs.values()
            ):
                raise QueueBusyError(
                    details={"action": "wait_for_jobs"}
                )
            self._exclusive_reserved = True

    def release_exclusive_operation(self) -> None:
        with self._lock:
            self._exclusive_reserved = False

    def cancel(self, run_id: str) -> ExecutionRun:
        run = self.get(run_id)

        with self._lock:
            with run._event_condition:
                if run.status is JobStatus.QUEUED:
                    run.finished_at = _now()
                    run._emit_locked(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Job cancelled while queued",
                    )
                    return run

                if run.status in TERMINAL_STATUSES:
                    return run

                if run.status is JobStatus.SAVING:
                    raise JobCancellationError(
                        "This run is finalizing artifacts and can no longer "
                        "be cancelled safely.",
                        details={
                            "status": JobStatus.SAVING.value,
                            "interruptible": self.capabilities.interruptible,
                            "runtime_active": False,
                        },
                    )

                forced_cancel = bool(getattr(self.runtime, "supports_forced_cancel", False))
                if not self.capabilities.interruptible and not forced_cancel:
                    raise JobCancellationError(
                        details={
                            "status": run.status.value,
                            "interruptible": False,
                            "supports_forced_cancel": False,
                        }
                    )

        accepted = bool(self.runtime.cancel_sync(run.id))
        if not accepted:
            raise JobCancellationError(
                details={
                    "status": run.status.value,
                    "interruptible": True,
                    "runtime_accepted": False,
                }
            )

        with self._lock:
            with run._event_condition:
                if run.status in TERMINAL_STATUSES:
                    return run
                if run.status is JobStatus.SAVING:
                    # Cancellation was requested while runtime work was still
                    # active, but the runtime returned and saving won the race.
                    # Never overwrite the saving run with CANCELLED after
                    # artifacts may have started committing.
                    raise JobCancellationError(
                        "This run reached artifact finalization before "
                        "cancellation could be committed.",
                        details={
                            "status": JobStatus.SAVING.value,
                            "interruptible": True,
                            "runtime_accepted": True,
                            "runtime_active": False,
                        },
                    )

                if getattr(self.runtime, "deferred_cancellation", False):
                    # The child has acknowledged the request, but its
                    # execute call still owns the worker/lease.  Publish a
                    # same-status phase instead of claiming terminal
                    # cancellation until that call unwinds.
                    run.cancel_requested = True
                    run._emit_locked(
                        run.status,
                        "cancelling",
                        "Cancellation requested; waiting for runtime cleanup",
                        data={"accepted": True, "deferred": True},
                    )
                    run._event_condition.notify_all()
                    return run

                run.finished_at = _now()
                run._emit_locked(
                    JobStatus.CANCELLED,
                    "cancelled",
                    "Active run cancellation accepted by runtime",
                )
        return run

    async def events(
        self,
        run_id: str,
        *,
        poll_interval: float = 0.1,
    ) -> AsyncIterator[dict[str, Any]]:
        run = self.get(run_id)
        index = 0

        while True:
            with run._event_condition:
                pending = run.events[index:]
                index = len(run.events)
                terminal = (
                    run.status in TERMINAL_STATUSES
                    and not pending
                )

            for event in pending:
                yield event

            if terminal:
                return

            await asyncio.sleep(poll_interval)

    async def wait(
        self,
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionRun:
        run = self.get(run_id)

        async def _wait() -> ExecutionRun:
            while run.status not in TERMINAL_STATUSES:
                await asyncio.sleep(0.02)
            return run

        if timeout is None:
            return await _wait()
        return await asyncio.wait_for(_wait(), timeout=timeout)

    def discard(self, run_id: str) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if (
                run is not None
                and run.status in TERMINAL_STATUSES
            ):
                self._runs.pop(run_id, None)

    async def close(self) -> None:
        with self._lock:
            self._closed = True
            for run in self._runs.values():
                if run.status is JobStatus.QUEUED:
                    run.finished_at = _now()
                    run.emit(
                        JobStatus.CANCELLED,
                        "cancelled",
                        "Queue closed before job started",
                    )

        # Native work is never killed. Wait until every capability slot can be
        # acquired, proving all active execute_sync calls have returned.
        await asyncio.to_thread(self.wait_for_idle_sync)

    def wait_for_idle_sync(self) -> None:
        acquired = 0
        try:
            for _ in range(self.concurrency):
                self._execution_slots.acquire()
                acquired += 1
        finally:
            for _ in range(acquired):
                self._execution_slots.release()

    def reopen(self) -> None:
        with self._lock:
            self._closed = False


__all__ = [
    "ExecutionRun",
    "ExecutionQueue",
    "TERMINAL_STATUSES",
]
