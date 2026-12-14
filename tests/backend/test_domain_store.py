from __future__ import annotations

import asyncio
import hashlib
import shutil
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pytest

from backend.domain_store import DomainStore
from backend.engine_contracts import (
    ExecutionResult,
    GeneratedArtifact,
    ModelIdentity,
    ProvenanceRecord,
    RunDerivation,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeCapabilities,
    RuntimeRevision,
)
from backend.errors import (
    ArtifactIntegrityError,
    PersistenceUnavailableError,
    ProjectNotFoundError,
)
from backend.execution import ExecutionQueue, ExecutionRun
from backend.history import HistoryStore
from backend.schemas import JobStatus, JobType


class _Runtime:
    capabilities = RuntimeCapabilities(
        max_concurrency=1,
        streaming=False,
        interruptible=False,
        requires_explicit_load=False,
        device_families=["test"],
        output_media_types=["audio/wav", "application/octet-stream"],
    )

    def cancel_sync(self, run_id: str) -> bool:
        return False

    def execute_sync(self, run: RunEnvelope[dict]) -> ExecutionResult:
        provenance = ProvenanceRecord(
            engine_id=run.engine_id,
            installation_id=run.installation_id,
            runtime_profile_id=run.runtime.profile_id,
            adapter_id="test.adapter",
            model=ModelIdentity(
                model_id="test/model",
                pinned_revision="model-pin",
            ),
            runtime=RuntimeRevision(
                package_name="test-runtime",
                pinned_revision="runtime-pin",
            ),
            requested_seed=run.to_record().task.get("seed"),
            resolved_seed=7,
            requested_memory_mode=run.runtime.requested_memory_mode,
            effective_memory_mode="full",
            device="test",
            dtype="float32",
        )
        return ExecutionResult(
            artifacts=(
                GeneratedArtifact(
                    id="audio.primary",
                    kind="audio",
                    media_type="audio/wav",
                    payload=np.zeros((1, 2, 80), dtype=np.float32),
                    metadata={"sample_rate": 8_000},
                ),
                GeneratedArtifact(
                    id="analysis.raw",
                    kind="analysis",
                    media_type="application/octet-stream",
                    payload=b"abc",
                ),
            ),
            provenance=provenance,
            history_fields={
                "caption": "  exact caption\r\n",
                "lyrics": "[Verse]\r\nexact words\r\n",
                "instrumental": False,
                "seed": 7,
                "requested_duration": 10,
                "generation_seconds": 0.1,
                "memory_mode": "full",
                "requested_memory_mode": "auto",
                "dtype": "float32",
                "gpu": "test",
                "model": "test/model",
                "model_revision": "model-pin",
                "torch_version": "test",
                "diffusers_version_or_commit": "runtime-pin",
                "job_type": JobType.FULL,
            },
        )


async def _submit(
    queue: ExecutionQueue,
    run_id: str,
    *,
    derivation: RunDerivation | None = None,
) -> None:
    envelope = RunEnvelope(
        id=run_id,
        engine_id="test",
        installation_id="test.default",
        task_type="test.generate",
        task={"seed": None},
        runtime=RunRuntimeSelection(
            profile_id="test.runtime",
            requested_memory_mode="auto",
        ),
        derivation=derivation,
    )
    await queue.submit(envelope)
    await queue.wait(run_id, timeout=3)


def test_migration_wal_and_project_composition_invariants(tmp_path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    assert store.schema_version == 1
    assert store.journal_mode == "wal"
    assert DomainStore(tmp_path / "state.sqlite3").schema_version == 1

    project = store.create_project(name=" exact project ")
    composition = store.create_composition_version(
        project["id"],
        caption="  exact caption\r\n",
        lyrics="[Verse]\r\nwords\r\n",
        references=[{"artifact": "reference.wav"}],
        creative_snapshot={"concept": "demo"},
    )
    assert composition["caption"] == "  exact caption\r\n"
    assert composition["lyrics"] == "[Verse]\r\nwords\r\n"
    assert composition["caption_sha256"] == hashlib.sha256(
        composition["caption"].encode("utf-8")
    ).hexdigest()

    connection = sqlite3.connect(store.db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE composition_versions SET caption='changed' WHERE id=?",
                (composition["id"],),
            )
        connection.rollback()
        connection.execute(
            "INSERT INTO schema_migrations(version, name, applied_at) VALUES(2, 'future', ?)",
            (datetime.now(timezone.utc).isoformat(),),
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(RuntimeError):
        DomainStore(tmp_path / "state.sqlite3")

    # Remove the synthetic future migration so the original store remains usable.
    connection = sqlite3.connect(store.db_path)
    try:
        connection.execute("DELETE FROM schema_migrations WHERE version=2")
        connection.commit()
    finally:
        connection.close()

    store.delete_project(project["id"])
    with pytest.raises(ProjectNotFoundError):
        store.get_project(project["id"])


def test_run_events_multi_artifact_lineage_selection_and_integrity(tmp_path) -> None:
    async def run_test() -> None:
        history = HistoryStore(tmp_path / "outputs")
        store = DomainStore(tmp_path / "state.sqlite3")
        queue = ExecutionQueue(_Runtime(), history, persistence=store)

        await _submit(queue, "parent")
        parent = store.get_run("parent")
        assert parent["status"] == "completed"
        connection = sqlite3.connect(store.db_path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE runs SET status='failed' WHERE id='parent'"
                )
            connection.rollback()
        finally:
            connection.close()
        assert [event["status"] for event in store.list_run_events("parent")] == [
            "queued",
            "loading",
            "generating",
            "saving",
            "saving",
            "completed",
        ]

        takes = store.list_takes("parent")
        assert len(takes) == 1
        assert len(takes[0]["artifacts"]) == 2
        primary = next(
            item for item in takes[0]["artifacts"] if item["key"] == "audio.primary"
        )
        assert primary["audio"]["sample_rate"] == 8_000

        selection = store.select_take(
            "parent",
            take_id=takes[0]["id"],
            artifact_id=primary["id"],
            note="preferred",
        )
        assert store.get_current_selection("parent")["id"] == selection["id"]

        await _submit(
            queue,
            "child",
            derivation=RunDerivation(
                parent_run_id="parent",
                parent_artifact_id=primary["id"],
                kind="derived-test",
                parameters={"amount": 0.5},
            ),
        )
        assert store.get_run_lineage("child")["parent_run_id"] == "parent"
        assert "child" in store.get_run_lineage("parent")["child_run_ids"]

        path, _ = store.resolve_artifact_file(primary["id"])
        if shutil.which("ffmpeg"):
            assert path.with_suffix(".opus").read_bytes().startswith(b"OggS")
            assert history.get(parent["history_id"])["opus_exports"] == [
                str(path.with_suffix(".opus").relative_to(history.root))
            ]
        path.write_bytes(path.read_bytes() + b"tamper")
        with pytest.raises(ArtifactIntegrityError):
            store.resolve_artifact_file(primary["id"])

        await queue.close()

    asyncio.run(run_test())


def test_finalization_transaction_rolls_back_on_unsafe_artifact_path(tmp_path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    envelope = RunEnvelope(
        id="unsafe",
        engine_id="test",
        installation_id="test.default",
        task_type="test.generate",
        task={"seed": 1},
        runtime=RunRuntimeSelection(profile_id="test.runtime"),
    )
    run = ExecutionRun(
        envelope=envelope,
        _event_sink=store.persist_execution_event,
    )
    run.emit(JobStatus.QUEUED, "queued")
    run.started_at = datetime.now(timezone.utc)
    run.emit(JobStatus.LOADING, "Preparing")
    run.emit(JobStatus.GENERATING, "Generating")
    run.emit(JobStatus.SAVING, "Saving")

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    run.history_id = "unsafe-history"
    run.history_record = {
        "_storage_root": str(tmp_path / "artifacts"),
        "schema_version": 1,
        "id": run.history_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": [
            {
                "id": "escape",
                "kind": "binary",
                "media_type": "application/octet-stream",
                "path": "../outside.bin",
                "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                "size_bytes": outside.stat().st_size,
            }
        ],
        "provenance": ProvenanceRecord(
            engine_id="test",
            installation_id="test.default",
            runtime_profile_id="test.runtime",
            adapter_id="test.adapter",
            model=ModelIdentity(model_id="test/model"),
            runtime=RuntimeRevision(package_name="test"),
        ).model_dump(mode="json"),
    }

    with pytest.raises(ArtifactIntegrityError):
        run.emit(JobStatus.COMPLETED, "completed")
    assert store.get_run("unsafe")["status"] == "saving"
    assert store.list_takes("unsafe") == []

    assert store.reconcile_interrupted_runs() == 1
    assert store.get_run("unsafe")["error"]["code"] == "process_restarted"


def test_completion_integrity_failure_is_failed_and_cleans_history(tmp_path) -> None:
    class _UnsafeReturnedHistory(HistoryStore):
        def save_execution(
            self,
            run,
            result,
            *,
            history_id=None,
        ):
            record = super().save_execution(
                run,
                result,
                history_id=history_id,
            )
            record["artifacts"][0]["path"] = "../escape.wav"
            return record

    async def run_test() -> None:
        history = _UnsafeReturnedHistory(tmp_path / "outputs-invalid")
        store = DomainStore(tmp_path / "invalid-state.sqlite3")
        queue = ExecutionQueue(_Runtime(), history, persistence=store)

        await _submit(queue, "invalid-completion")
        run = queue.get("invalid-completion")
        durable = store.get_run("invalid-completion")

        assert run.status is JobStatus.FAILED
        assert run.error is not None
        assert run.error.code == "artifact_integrity_error"
        assert run.error.details["history_cleanup"] == "deleted"
        assert durable["status"] == "failed"
        assert durable["error"]["code"] == "artifact_integrity_error"
        assert durable["history_id"] is None
        assert durable["provenance"] is None
        assert store.list_takes("invalid-completion") == []
        assert history.list(limit=None) == []
        assert [
            event["status"]
            for event in store.list_run_events("invalid-completion")
        ] == [
            "queued",
            "loading",
            "generating",
            "saving",
            "saving",
            "failed",
        ]

        await queue.close()

    asyncio.run(run_test())


def test_transient_completion_persistence_uses_v1_recovery(tmp_path) -> None:
    class _FailCompletedOnce:
        def __init__(self, store: DomainStore) -> None:
            self.store = store
            self.failed = False

        def persist_execution_event(
            self,
            run: ExecutionRun,
            event: dict,
        ) -> None:
            if (
                event["status"] == JobStatus.COMPLETED.value
                and not self.failed
            ):
                self.failed = True
                raise PersistenceUnavailableError(
                    "simulated transient persistence outage"
                )
            self.store.persist_execution_event(run, event)

    async def run_test() -> None:
        history = HistoryStore(tmp_path / "outputs-transient")
        store = DomainStore(tmp_path / "transient-state.sqlite3")
        persistence = _FailCompletedOnce(store)
        queue = ExecutionQueue(
            _Runtime(),
            history,
            persistence=persistence,
        )

        await _submit(queue, "recover-completion")
        run = queue.get("recover-completion")
        assert run.status is JobStatus.COMPLETED
        assert store.get_run("recover-completion")["status"] == "saving"
        assert history.list(limit=None)

        assert store.recover_v1_history(history) == 1
        assert store.get_run("recover-completion")["status"] == "completed"

        await queue.close()

    asyncio.run(run_test())
