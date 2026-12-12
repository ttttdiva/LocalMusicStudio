from __future__ import annotations

import asyncio
import logging
import time
import threading

import numpy as np
import pytest

from backend.history import HistoryStore
from backend.errors import JobCancellationError, QueueClosedError
from backend.queue import GenerationQueue
from backend.schemas import GenerateRequest, JobStatus, MemoryMode


class _QueueManager:
    pipe = object()
    backend = object()
    dtype = "bfloat16"
    model_id = "mock"

    def __init__(self, *, delay=0, requested_mode="full"):
        self.delay = delay
        self.requested_mode = requested_mode
        self.calls: list[int] = []
        self.active = 0
        self.max_active = 0

    def status(self):
        return {
            "memory_mode": "full",
            "requested_memory_mode": self.requested_mode,
            "dtype": self.dtype,
            "gpu": {},
            "model_id": self.model_id,
            "model_revision": "mock",
        }

    def generate_sync(self, *, seed, **kwargs):
        self.calls.append(seed)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            return np.zeros((1, 2, 8), dtype=np.float32), 44_100, 0.01
        finally:
            self.active -= 1


def _request(seed: int) -> GenerateRequest:
    return GenerateRequest(caption="caption", lyrics="[Verse]\nwords", duration=10, seed=seed)


def test_queue_fifo_single_concurrency_and_sse_phases(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager(delay=0.01)
        queue = GenerationQueue(manager, HistoryStore(tmp_path), concurrency=1)
        jobs = [await queue.submit(_request(seed)) for seed in (1, 2, 3)]
        await asyncio.gather(*(queue.wait(job.id, timeout=5) for job in jobs))
        assert [job.status for job in jobs] == [JobStatus.COMPLETED] * 3
        assert manager.calls == [1, 2, 3]
        assert manager.max_active == 1
        events = []
        async for event in queue.events(jobs[0].id):
            events.append(event)
        assert [event["status"] for event in events] == [
            "queued",
            "loading",
            "generating",
            "saving",
            "saving",
            "completed",
        ]
        assert [event["phase"] for event in events] == [
            "queued",
            "Preparing",
            "Generating",
            "saving",
            "finalizing",
            "completed",
        ]
        assert all("percent" not in event and "eta" not in event for event in events)
        await queue.close()

    asyncio.run(run())


def test_queue_cancel_only_queued_jobs(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager(delay=0.05)
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        first = await queue.submit(_request(1))
        second = await queue.submit(_request(2))
        cancelled = queue.cancel(second.id)
        assert cancelled.status is JobStatus.CANCELLED
        await queue.wait(first.id, timeout=5)
        # The cancelled second item never reaches the backend.
        assert manager.calls == [1]
        await queue.close()

    asyncio.run(run())


def test_queue_history_records_requested_memory_mode(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager()
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        request = GenerateRequest(caption="caption", lyrics="[Verse]\nwords", duration=10, seed=8, memory_mode=MemoryMode.FULL)
        job = await queue.submit(request)
        await queue.wait(job.id, timeout=5)
        records = queue.history.list(limit=None)
        assert records and records[0]["memory_mode"] == "full"
        assert records[0]["requested_memory_mode"] == "full"
        await queue.close()

    asyncio.run(run())


def test_queue_rejects_requested_mode_different_from_loaded_pipe(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager(requested_mode="auto")
        history = HistoryStore(tmp_path)
        queue = GenerationQueue(manager, history)
        request = GenerateRequest(caption="caption", lyrics="words", duration=10, seed=9, memory_mode=MemoryMode.FULL)
        job = await queue.submit(request)
        await queue.wait(job.id, timeout=5)
        assert job.status is JobStatus.FAILED
        assert job.error is not None
        assert job.error.code == "model_reload_required"
        assert manager.calls == []
        assert history.list(limit=None) == []
        await queue.close()

    asyncio.run(run())


def test_queue_auto_request_matches_auto_loaded_mode_even_when_effective_full(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager(requested_mode="auto")
        history = HistoryStore(tmp_path)
        queue = GenerationQueue(manager, history)
        request = GenerateRequest(caption="caption", lyrics="words", duration=10, seed=10, memory_mode=MemoryMode.AUTO)
        job = await queue.submit(request)
        await queue.wait(job.id, timeout=5)
        assert job.status is JobStatus.COMPLETED
        records = history.list(limit=None)
        assert records[0]["memory_mode"] == "full"
        assert records[0]["requested_memory_mode"] == "auto"
        await queue.close()

    asyncio.run(run())


def test_queue_failure_logs_job_id_and_traceback(tmp_path, caplog) -> None:
    async def run() -> None:
        manager = _QueueManager()
        manager.pipe = None
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        previous = logging.getLogger("minimax").propagate
        logging.getLogger("minimax").propagate = True
        try:
            with caplog.at_level(logging.ERROR, logger="minimax"):
                job = await queue.submit(_request(77))
                await queue.wait(job.id, timeout=5)
            assert job.status is JobStatus.FAILED
            assert any(
                job.id in record.getMessage() and (record.exc_info or record.exc_text)
                for record in caplog.records
            )
        finally:
            logging.getLogger("minimax").propagate = previous
            await queue.close()

    asyncio.run(run())


def test_cancel_gate_before_worker_claim_prevents_backend_call(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager()
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        job = await queue.submit(_request(99))
        # A queued cancellation is deterministic even if the worker has just
        # dequeued the item: _process_sync_impl claims it atomically.
        queue.cancel(job.id)
        await asyncio.sleep(0.05)
        assert job.status is JobStatus.CANCELLED
        assert manager.calls == []
        await queue.close()

    asyncio.run(run())


def test_running_cancel_returns_structured_conflict(tmp_path) -> None:
    async def run() -> None:
        started = threading.Event()
        release = threading.Event()

        class BlockingManager(_QueueManager):
            def generate_sync(self, **kwargs):
                started.set()
                release.wait(timeout=5)
                return super().generate_sync(**kwargs)

        manager = BlockingManager()
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        job = await queue.submit(_request(4))
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        with pytest.raises(JobCancellationError) as raised:
            queue.cancel(job.id)
        assert raised.value.status_code == 409
        release.set()
        await queue.wait(job.id, timeout=5)
        await queue.close()

    asyncio.run(run())


def test_queue_rejects_after_close_and_reopens_explicitly(tmp_path) -> None:
    queue = GenerationQueue(_QueueManager(), HistoryStore(tmp_path))

    async def first_loop() -> None:
        job = await queue.submit(_request(10))
        await queue.wait(job.id, timeout=5)

    # Leave the queue associated with one loop, then submit from another. The
    # queue's migration path must not permit overlapping worker threads.
    asyncio.run(first_loop())

    async def second_loop() -> None:
        job = await queue.submit(_request(11))
        await queue.wait(job.id, timeout=5)
        await queue.close()
        with pytest.raises(QueueClosedError):
            await queue.submit(_request(12))
        queue.reopen()
        reopened = await queue.submit(_request(13))
        await queue.wait(reopened.id, timeout=5)
        await queue.close()

    asyncio.run(second_loop())


def test_close_waits_for_active_thread_and_never_overlaps_reopened_job(tmp_path) -> None:
    async def run() -> None:
        manager = _QueueManager(delay=0.03)
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        active = await queue.submit(_request(20))
        # Ensure the worker has entered generation before closing. close() must
        # wait for this thread instead of cancelling its asyncio waiter.
        for _ in range(100):
            if manager.calls:
                break
            await asyncio.sleep(0.002)
        await queue.close()
        assert active.status is JobStatus.COMPLETED
        queue.reopen()
        reopened = await queue.submit(_request(21))
        await queue.wait(reopened.id, timeout=5)
        assert reopened.status is JobStatus.COMPLETED
        assert manager.max_active == 1
        await queue.close()

    asyncio.run(run())


def test_queue_prunes_terminal_jobs_after_sse_delivery(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.queue.TERMINAL_JOB_RETENTION", 2)

    async def run() -> None:
        manager = _QueueManager()
        queue = GenerationQueue(manager, HistoryStore(tmp_path))
        jobs = [await queue.submit(_request(seed)) for seed in range(4)]
        for job in jobs:
            await queue.wait(job.id, timeout=5)
            async for _event in queue.events(job.id):
                pass
        assert len(queue._jobs) == 2
        await queue.close()

    asyncio.run(run())
