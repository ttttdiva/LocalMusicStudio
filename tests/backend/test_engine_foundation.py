from __future__ import annotations

import asyncio
import hashlib
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.config import (
    AppSettings,
    ENGINE_ID,
    ENGINE_TASK_TYPE,
    MODEL_INSTALLATION_ID,
    RUNTIME_ADAPTER_ID,
    RUNTIME_PROFILE_ID,
)
from backend.engine_contracts import (
    ExecutionResult,
    GeneratedArtifact,
    ModelIdentity,
    ProvenanceRecord,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeCapabilities,
    RuntimeRevision,
)
from backend.engine_registry import (
    get_engine_registry,
    reset_engine_registry,
)
from backend.engines.ace_step_15 import ACE_ENGINE_ID
from backend.errors import JobCancellationError, QueueBusyError
from backend.execution import ExecutionQueue, ExecutionRun
from backend.history import HistoryStore
from backend.queue import GenerationQueue
from backend.schemas import GenerateRequest, JobStatus


class _Manager:
    pipe = object()
    backend = object()
    dtype = "bfloat16"
    model_id = "MiniMaxAI/MiniMax-Music3"
    device = "cuda"
    state = "ready"

    def preflight(self, device=None):
        return {
            "cuda_available": True,
            "gpu_name": "Mock GPU",
            "torch_version": "mock",
        }

    def status(self):
        return {
            "state": "ready",
            "engine_id": ENGINE_ID,
            "model_id": self.model_id,
            "model_path": "mock",
            "model_source": "local",
            "model_revision": "pinned-model",
            "model_observed_revision": None,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": "full",
            "requested_memory_mode": "auto",
            "gpu": self.preflight(),
            "backend": {"loaded": True},
        }

    def generate_sync(self, **kwargs):
        return (
            np.zeros((1, 2, 8), dtype=np.float32),
            44_100,
            0.01,
        )


def test_registry_contains_minimax_default_and_ace_engine() -> None:
    reset_engine_registry()
    registry = get_engine_registry()
    discovery = registry.discovery()

    assert discovery.default_engine_id == ENGINE_ID
    assert len(discovery.engines) == 7
    assert {item.definition.id for item in discovery.engines} == {
        ENGINE_ID, ACE_ENGINE_ID, "auk", "audio-tools", "yue2", "sheetsage2", "ace-music-v1-flash"}
    # The compatibility facade keeps MiniMax; the Studio preference is separate.
    assert discovery.studio_default_engine_id in {ENGINE_ID, "ace-music-v1-flash"}

    item = next(item for item in discovery.engines if item.definition.id == ENGINE_ID)
    assert item.definition.id == ENGINE_ID
    assert item.definition.task_type == ENGINE_TASK_TYPE
    assert item.installation.id == MODEL_INSTALLATION_ID
    assert item.runtime_profile.id == RUNTIME_PROFILE_ID
    assert item.runtime_profile.adapter_id == RUNTIME_ADAPTER_ID
    assert item.capabilities.max_concurrency == 1
    assert item.capabilities.streaming is False
    assert item.capabilities.interruptible is False
    assert item.capabilities.device_families == ["cuda"]


def test_generate_request_wire_contract_has_no_engine_id() -> None:
    request = GenerateRequest(
        caption="caption",
        lyrics="[Verse]\nwords",
        duration=10,
        seed=1,
    )
    assert "engine_id" not in request.model_dump()

    with pytest.raises(ValidationError):
        GenerateRequest.model_validate(
            {
                "caption": "caption",
                "lyrics": "[Verse]\nwords",
                "duration": 10,
                "seed": 1,
                "engine_id": ENGINE_ID,
            }
        )


def test_compatibility_mapper_preserves_exact_text() -> None:
    registry = get_engine_registry()
    request = GenerateRequest(
        caption="  exact caption\r\n",
        lyrics="[Verse]\r\nexact words\r\n",
        duration=10,
        seed=None,
    )

    run = registry.default_registration().compatibility_mapper(
        request,
        "run-1",
    )

    assert run.engine_id == ENGINE_ID
    assert run.task_type == ENGINE_TASK_TYPE
    assert run.task.caption == "  exact caption\r\n"
    assert run.task.lyrics == "[Verse]\r\nexact words\r\n"
    assert run.task.seed is None


def test_run_envelope_preserves_legacy_eight_positional_arguments() -> None:
    runtime = RunRuntimeSelection(profile_id="legacy.runtime")
    created_at = "2026-08-30T00:00:00+00:00"

    run = RunEnvelope(
        "legacy-positional",
        "legacy-engine",
        "legacy-installation",
        "legacy.task",
        {"value": 1},
        runtime,
        7,
        created_at,
    )

    assert run.schema_version == 7
    assert run.created_at == created_at
    assert run.project_id is None
    assert run.composition_version_id is None
    assert run.derivation is None
    assert run.runtime is runtime
    assert run.task == {"value": 1}


def test_execution_run_preserves_legacy_positional_arguments() -> None:
    envelope = RunEnvelope(
        id="legacy-execution-run",
        engine_id="legacy-engine",
        installation_id="legacy.default",
        task_type="legacy.task",
        task={"value": 1},
        runtime=RunRuntimeSelection(profile_id="legacy.runtime"),
    )
    baseline = ExecutionRun(envelope=envelope)
    events = [
        {
            "job_id": envelope.id,
            "status": "queued",
            "phase": "queued",
        }
    ]
    condition = threading.Condition()

    run = ExecutionRun(
        envelope,
        baseline.created_at,
        None,
        None,
        JobStatus.QUEUED,
        "legacy-history",
        None,
        None,
        events,
        condition,
    )

    assert run.created_at == baseline.created_at
    assert run.history_id == "legacy-history"
    assert run.error is None
    assert run.result is None
    assert run.events is events
    assert run._event_condition is condition
    assert run.history_record is None
    assert run._event_sink is None


def test_job_queue_persists_v1_run_artifact_and_provenance(
    tmp_path,
) -> None:
    async def run_test() -> None:
        manager = _Manager()
        history = HistoryStore(tmp_path / "outputs")
        queue = GenerationQueue(manager, history)

        caption = "  exact caption\n"
        lyrics = "[Verse]\nexact words\n"
        request = GenerateRequest(
            caption=caption,
            lyrics=lyrics,
            duration=10,
            seed=None,
        )

        job = await queue.submit(request)
        await queue.wait(job.id, timeout=5)

        assert job.status is JobStatus.COMPLETED
        assert job.resolved_seed is not None

        record = history.get(job.history_id)
        assert record["schema_version"] == 1
        assert record["caption"] == caption
        assert record["lyrics"] == lyrics
        assert record["caption_sha256"] == hashlib.sha256(
            caption.encode("utf-8")
        ).hexdigest()
        assert record["lyrics_sha256"] == hashlib.sha256(
            lyrics.encode("utf-8")
        ).hexdigest()

        assert record["run"]["id"] == job.id
        assert record["run"]["engine_id"] == ENGINE_ID
        assert (
            record["run"]["installation_id"]
            == MODEL_INSTALLATION_ID
        )
        assert (
            record["run"]["task"]["seed"]
            is None
        )

        provenance = record["provenance"]
        assert provenance["engine_id"] == ENGINE_ID
        assert (
            provenance["resolved_seed"]
            == record["seed"]
        )
        assert provenance["requested_seed"] is None
        assert (
            provenance["requested_memory_mode"]
            == "auto"
        )
        assert (
            provenance["effective_memory_mode"]
            == "full"
        )

        artifact = record["artifacts"][0]
        wav = history.audio_path(record["id"])
        assert artifact["id"] == "audio.primary"
        assert artifact["media_type"] == "audio/wav"
        assert artifact["sha256"] == hashlib.sha256(
            wav.read_bytes()
        ).hexdigest()
        assert artifact["size_bytes"] == wav.stat().st_size
        assert artifact["audio"]["sample_rate"] == 44_100
        assert artifact["audio"]["channels"] == 2
        assert artifact["audio"]["frames"] == 8

        await queue.close()

    asyncio.run(run_test())


def test_legacy_v0_history_is_read_without_fabricated_provenance(
    tmp_path,
) -> None:
    store = HistoryStore(tmp_path)
    legacy = store.save_metadata(
        {
            "id": "legacy",
            "created_at": "2026-08-01T00:00:00+00:00",
            "caption": " legacy caption ",
            "lyrics": "[Verse]\nlegacy\n",
            "seed": 7,
            "requested_duration": 10,
            "memory_mode": "full",
        },
        history_id="legacy",
    )

    assert "schema_version" not in legacy

    loaded = store.get("legacy")
    assert loaded["schema_version"] == 0
    assert loaded["caption"] == " legacy caption "
    assert loaded["lyrics"] == "[Verse]\nlegacy\n"
    assert "provenance" not in loaded
    assert "artifacts" not in loaded


def test_discovery_api_is_additive_and_reports_capability(
    tmp_path,
) -> None:
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        frontend_dist=tmp_path / "missing",
    )
    manager = _Manager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)

    with TestClient(
        create_app(
            settings,
            manager=manager,
            history=history,
            queue=queue,
        )
    ) as client:
        response = client.get("/api/engines")
        assert response.status_code == 200
        payload = response.json()
        assert payload["default_engine_id"] == ENGINE_ID
        assert len(payload["engines"]) == 7
        assert {item["definition"]["id"] for item in payload["engines"]} == {
            ENGINE_ID,
            ACE_ENGINE_ID,
            "auk",
            "audio-tools",
            "yue2",
            "sheetsage2",
            "ace-music-v1-flash",
        }
        assert payload["studio_default_engine_id"] in {ENGINE_ID, "ace-music-v1-flash"}

        capabilities = client.get(
            f"/api/engines/{ENGINE_ID}/capabilities"
        )
        assert capabilities.status_code == 200
        assert (
            capabilities.json()["capabilities"][
                "max_concurrency"
            ]
            == 1
        )

        missing = client.get(
            "/api/engines/does-not-exist/capabilities"
        )
        assert missing.status_code == 404
        assert missing.json()["code"] == "engine_not_found"


class _GenericRuntime:
    capabilities = RuntimeCapabilities(
        max_concurrency=2,
        streaming=False,
        interruptible=False,
        requires_explicit_load=False,
        device_families=["test"],
        output_media_types=["application/octet-stream"],
    )

    def __init__(self):
        self.active = 0
        self.max_active = 0

    def cancel_sync(self, run_id: str) -> bool:
        return False

    def execute_sync(self, run):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.03)
            return ExecutionResult(
                artifacts=(
                    GeneratedArtifact(
                        id="test",
                        kind="test",
                        media_type="application/octet-stream",
                        payload=b"x",
                    ),
                ),
                provenance=ProvenanceRecord(
                    engine_id=run.engine_id,
                    installation_id=run.installation_id,
                    runtime_profile_id=run.runtime.profile_id,
                    adapter_id="test",
                    model=ModelIdentity(model_id="test"),
                    runtime=RuntimeRevision(
                        package_name="test",
                    ),
                ),
                history_fields={},
            )
        finally:
            self.active -= 1


class _GenericStore:
    def save_execution(
        self,
        run,
        result,
        *,
        history_id=None,
    ):
        return {"id": f"history-{run.id}"}


def test_generic_executor_uses_runtime_capability_not_universal_one(
) -> None:
    async def run_test() -> None:
        runtime = _GenericRuntime()
        queue = ExecutionQueue(runtime, _GenericStore())

        runs = []
        for index in range(3):
            envelope = RunEnvelope(
                id=f"run-{index}",
                engine_id="contract-test",
                installation_id="contract-test.default",
                task_type="contract-test.task",
                task={"index": index},
                runtime=RunRuntimeSelection(
                    profile_id="contract-test.runtime"
                ),
            )
            runs.append(await queue.submit(envelope))

        await asyncio.gather(
            *(
                queue.wait(run.id, timeout=5)
                for run in runs
            )
        )

        assert runtime.max_active == 2
        await queue.close()

    asyncio.run(run_test())


def test_terminal_event_publication_updates_status_atomically() -> None:
    envelope = RunEnvelope(
        id="run-atomic-event",
        engine_id="contract-test",
        installation_id="contract-test.default",
        task_type="contract-test.task",
        task={"index": 1},
        runtime=RunRuntimeSelection(
            profile_id="contract-test.runtime"
        ),
    )
    execution_run = ExecutionRun(envelope=envelope)
    execution_run.emit(JobStatus.LOADING, "Preparing")
    execution_run.emit(JobStatus.GENERATING, "Generating")

    class _GatedCondition:
        def __init__(self) -> None:
            self.condition = threading.Condition()
            self.entered = threading.Event()

        def __enter__(self):
            self.entered.set()
            self.condition.__enter__()
            return self

        def __exit__(self, *args):
            return self.condition.__exit__(*args)

        def notify_all(self) -> None:
            self.condition.notify_all()

    gated = _GatedCondition()
    execution_run._event_condition = gated
    gated.condition.acquire()
    emitter = threading.Thread(
        target=execution_run.emit,
        args=(JobStatus.COMPLETED, "completed"),
    )
    emitter.start()

    try:
        assert gated.entered.wait(timeout=1)
        assert execution_run.status is JobStatus.GENERATING
    finally:
        gated.condition.release()

    emitter.join(timeout=1)
    assert not emitter.is_alive()
    assert execution_run.status is JobStatus.COMPLETED
    assert execution_run.events[-1]["status"] == "completed"


def test_active_cancellation_keeps_queue_busy_until_execution_returns() -> None:
    async def run_test() -> None:
        class _InterruptibleBlockingRuntime(_GenericRuntime):
            capabilities = RuntimeCapabilities(
                max_concurrency=1,
                streaming=False,
                interruptible=True,
                requires_explicit_load=False,
                device_families=["test"],
                output_media_types=["application/octet-stream"],
            )

            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()

            def cancel_sync(self, run_id: str) -> bool:
                return True

            def execute_sync(self, run):
                self.started.set()
                self.release.wait(timeout=5)
                return super().execute_sync(run)

        runtime = _InterruptibleBlockingRuntime()
        queue = ExecutionQueue(runtime, _GenericStore())
        envelope = RunEnvelope(
            id="run-active-cancel",
            engine_id="contract-test",
            installation_id="contract-test.default",
            task_type="contract-test.task",
            task={"index": 1},
            runtime=RunRuntimeSelection(
                profile_id="contract-test.runtime"
            ),
        )
        run = await queue.submit(envelope)
        assert await asyncio.to_thread(runtime.started.wait, 5)

        cancelled = queue.cancel(run.id)
        assert cancelled.status is JobStatus.CANCELLED
        assert queue.has_nonterminal()
        with pytest.raises(QueueBusyError):
            queue.reserve_exclusive_operation()

        runtime.release.set()
        for _ in range(100):
            if not queue.has_nonterminal():
                break
            await asyncio.sleep(0.01)
        assert not queue.has_nonterminal()

        queue.reserve_exclusive_operation()
        queue.release_exclusive_operation()
        await queue.close()

    asyncio.run(run_test())


def test_saving_transition_is_a_cancellation_barrier() -> None:
    async def run_test() -> None:
        class _InterruptibleRuntime(_GenericRuntime):
            capabilities = RuntimeCapabilities(
                max_concurrency=1,
                streaming=False,
                interruptible=True,
                requires_explicit_load=False,
                device_families=["test"],
                output_media_types=["application/octet-stream"],
            )

            def __init__(self) -> None:
                super().__init__()
                self.cancel_calls = 0

            def cancel_sync(self, run_id: str) -> bool:
                self.cancel_calls += 1
                return True

        class _BlockingPersistence:
            def __init__(self) -> None:
                self.saving_entered = threading.Event()
                self.release_saving = threading.Event()

            def persist_execution_event(
                self,
                run: ExecutionRun,
                event: dict,
            ) -> None:
                if event["status"] == JobStatus.SAVING.value:
                    self.saving_entered.set()
                    assert self.release_saving.wait(timeout=5)

        class _BlockingStore(_GenericStore):
            def __init__(self) -> None:
                self.save_entered = threading.Event()
                self.release_save = threading.Event()
                self.save_calls = 0

            def save_execution(
                self,
                run,
                result,
                *,
                history_id=None,
            ):
                self.save_calls += 1
                self.save_entered.set()
                assert self.release_save.wait(timeout=5)
                return super().save_execution(
                    run,
                    result,
                    history_id=history_id,
                )

        runtime = _InterruptibleRuntime()
        persistence = _BlockingPersistence()
        store = _BlockingStore()
        queue = ExecutionQueue(
            runtime,
            store,
            persistence=persistence,
        )
        envelope = RunEnvelope(
            id="run-saving-cancel-race",
            engine_id="contract-test",
            installation_id="contract-test.default",
            task_type="contract-test.task",
            task={"index": 1},
            runtime=RunRuntimeSelection(
                profile_id="contract-test.runtime"
            ),
        )

        run = await queue.submit(envelope)
        assert await asyncio.to_thread(
            persistence.saving_entered.wait,
            5,
        )

        cancel_task = asyncio.create_task(
            asyncio.to_thread(queue.cancel, run.id)
        )
        await asyncio.sleep(0.05)
        assert not cancel_task.done()

        persistence.release_saving.set()
        assert await asyncio.to_thread(store.save_entered.wait, 5)

        with pytest.raises(JobCancellationError) as exc_info:
            await asyncio.wait_for(cancel_task, timeout=2)

        assert exc_info.value.details["status"] == "saving"
        assert runtime.cancel_calls == 0
        assert run.status is JobStatus.SAVING

        store.release_save.set()
        completed = await queue.wait(run.id, timeout=5)
        assert completed.status is JobStatus.COMPLETED
        assert completed.history_id == f"history-{run.id}"
        assert store.save_calls == 1

        await queue.close()

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "failing_status",
    [
        JobStatus.LOADING.value,
        JobStatus.GENERATING.value,
    ],
)
def test_persistence_failure_cannot_strand_run(
    failing_status: str,
) -> None:
    async def run_test() -> None:
        class _FailingPersistence:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def persist_execution_event(
                self,
                run: ExecutionRun,
                event: dict,
            ) -> None:
                status = str(event["status"])
                self.calls.append(status)
                if status in {
                    failing_status,
                    JobStatus.FAILED.value,
                }:
                    raise OSError(
                        f"simulated persistence outage at {status}"
                    )

        persistence = _FailingPersistence()
        queue = ExecutionQueue(
            _GenericRuntime(),
            _GenericStore(),
            persistence=persistence,
        )
        envelope = RunEnvelope(
            id=f"run-persistence-failure-{failing_status}",
            engine_id="contract-test",
            installation_id="contract-test.default",
            task_type="contract-test.task",
            task={"index": 1},
            runtime=RunRuntimeSelection(
                profile_id="contract-test.runtime"
            ),
        )

        run = await queue.submit(envelope)
        terminal = await queue.wait(run.id, timeout=2)

        assert terminal.status is JobStatus.FAILED
        assert terminal.error is not None
        assert persistence.calls[0] == JobStatus.QUEUED.value
        assert failing_status in persistence.calls
        assert JobStatus.FAILED.value in persistence.calls

        await asyncio.wait_for(queue.close(), timeout=2)
        assert not queue.has_nonterminal()

    asyncio.run(run_test())
