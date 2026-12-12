from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3

import numpy as np
import pytest

from backend.domain_store import DomainStore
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
from backend.execution import ExecutionQueue
from backend.history import HistoryStore
from backend.schemas import JobType


class _Runtime:
    capabilities = RuntimeCapabilities(
        max_concurrency=1,
        streaming=False,
        interruptible=False,
        requires_explicit_load=False,
        device_families=["test"],
        output_media_types=["audio/wav"],
    )

    def cancel_sync(self, run_id: str) -> bool:
        return False

    def execute_sync(self, run: RunEnvelope[dict]) -> ExecutionResult:
        provenance = ProvenanceRecord(
            engine_id=run.engine_id,
            installation_id=run.installation_id,
            runtime_profile_id=run.runtime.profile_id,
            adapter_id="test.adapter",
            model=ModelIdentity(model_id="test/model"),
            runtime=RuntimeRevision(package_name="test-runtime"),
            resolved_seed=3,
            requested_memory_mode="auto",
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
            ),
            provenance=provenance,
            history_fields={
                "caption": "caption",
                "lyrics": "[Verse]\nwords\n",
                "instrumental": False,
                "seed": 3,
                "requested_duration": 10,
                "generation_seconds": 0.1,
                "memory_mode": "full",
                "requested_memory_mode": "auto",
                "dtype": "float32",
                "gpu": "test",
                "model": "test/model",
                "model_revision": None,
                "torch_version": "test",
                "diffusers_version_or_commit": "test",
                "job_type": JobType.FULL,
            },
        )


def test_v0_is_read_through_and_v1_recovery_is_idempotent(tmp_path) -> None:
    legacy = HistoryStore(tmp_path / "legacy")
    legacy.save_metadata(
        {
            "id": "legacy",
            "created_at": "2026-08-01T00:00:00+00:00",
            "caption": " legacy caption ",
            "lyrics": "[Verse]\nlegacy\n",
            "seed": 7,
        },
        history_id="legacy",
    )
    legacy_path = next((tmp_path / "legacy").rglob("metadata.json"))
    before_legacy = legacy_path.read_bytes()
    store = DomainStore(tmp_path / "state.sqlite3")
    assert store.recover_v1_history(legacy) == 0
    assert legacy.get("legacy")["schema_version"] == 0
    assert legacy_path.read_bytes() == before_legacy

    async def create_v1() -> HistoryStore:
        history = HistoryStore(tmp_path / "v1")
        source_store = DomainStore(tmp_path / "source.sqlite3")
        queue = ExecutionQueue(_Runtime(), history, persistence=source_store)
        envelope = RunEnvelope(
            id="recover-me",
            engine_id="test",
            installation_id="test.default",
            task_type="test.generate",
            task={"seed": None},
            runtime=RunRuntimeSelection(
                profile_id="test.runtime",
                requested_memory_mode="auto",
            ),
        )
        await queue.submit(envelope)
        await queue.wait("recover-me", timeout=3)
        await queue.close()
        return history

    history = asyncio.run(create_v1())
    metadata_path = next((tmp_path / "v1").rglob("metadata.json"))
    before_v1 = metadata_path.read_bytes()

    recovered = DomainStore(tmp_path / "recovered.sqlite3")
    assert recovered.recover_v1_history(history) == 1
    assert recovered.get_run("recover-me")["status"] == "completed"
    assert recovered.recover_v1_history(history) == 0
    assert metadata_path.read_bytes() == before_v1


def test_v1_recovery_skips_malformed_wav_with_matching_hash_and_size(tmp_path) -> None:
    async def create_v1_history() -> HistoryStore:
        history = HistoryStore(tmp_path / "v1-corrupt")
        source_store = DomainStore(tmp_path / "source-corrupt.sqlite3")
        queue = ExecutionQueue(_Runtime(), history, persistence=source_store)

        for run_id in ("corrupt-me", "recover-after-corrupt"):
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
            )
            await queue.submit(envelope)
            await queue.wait(run_id, timeout=3)

        await queue.close()
        return history

    history = asyncio.run(create_v1_history())

    corrupt_metadata_path = None
    for metadata_path in (tmp_path / "v1-corrupt").rglob("metadata.json"):
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if payload.get("run", {}).get("id") == "corrupt-me":
            corrupt_metadata_path = metadata_path
            break

    assert corrupt_metadata_path is not None
    corrupt_wav = corrupt_metadata_path.parent / "song.wav"
    malformed = b"RIFF\x00\x00\x00\x00WAVE"
    corrupt_wav.write_bytes(malformed)

    payload = json.loads(corrupt_metadata_path.read_text(encoding="utf-8"))
    artifact = payload["artifacts"][0]
    artifact["sha256"] = hashlib.sha256(malformed).hexdigest()
    artifact["size_bytes"] = len(malformed)
    corrupt_metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    recovered = DomainStore(tmp_path / "recovered-corrupt.sqlite3")
    assert recovered.recover_v1_history(history) == 1
    assert recovered.get_run("recover-after-corrupt")["status"] == "completed"

    recovered_ids = {
        run["id"] for run in recovered.list_runs(limit=10)
    }
    assert recovered_ids == {"recover-after-corrupt"}


def test_v1_recovery_skips_malformed_artifact_shapes_and_continues(tmp_path) -> None:
    async def create_v1_history() -> HistoryStore:
        history = HistoryStore(tmp_path / "v1-shape")
        source_store = DomainStore(tmp_path / "source-shape.sqlite3")
        queue = ExecutionQueue(_Runtime(), history, persistence=source_store)

        for run_id in (
            "artifact-not-object",
            "artifact-missing-path",
            "recover-after-bad-shape",
        ):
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
            )
            await queue.submit(envelope)
            await queue.wait(run_id, timeout=3)

        await queue.close()
        return history

    history = asyncio.run(create_v1_history())
    metadata_by_run = {}
    for metadata_path in (tmp_path / "v1-shape").rglob("metadata.json"):
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_by_run[payload["run"]["id"]] = (
            metadata_path,
            payload,
        )

    path, payload = metadata_by_run["artifact-not-object"]
    payload["artifacts"] = ["bad"]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    path, payload = metadata_by_run["artifact-missing-path"]
    del payload["artifacts"][0]["path"]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    recovered = DomainStore(tmp_path / "recovered-shape.sqlite3")
    assert recovered.recover_v1_history(history) == 1
    assert (
        recovered.get_run("recover-after-bad-shape")["status"]
        == "completed"
    )
    assert {
        run["id"] for run in recovered.list_runs(limit=10)
    } == {"recover-after-bad-shape"}


def test_v1_recovery_does_not_hide_sqlite_programming_errors(
    tmp_path,
    monkeypatch,
) -> None:
    history = HistoryStore(tmp_path / "v1-programming-error")
    history.save_metadata(
        {
            "schema_version": 1,
            "id": "programming-error",
            "run": {
                "id": "programming-error",
                "engine_id": "test",
                "installation_id": "test.default",
                "task_type": "test.generate",
            },
            "provenance": {},
            "artifacts": [
                {
                    "id": "artifact",
                    "kind": "binary",
                    "media_type": "application/octet-stream",
                    "path": "artifact.bin",
                    "sha256": "0" * 64,
                    "size_bytes": 1,
                }
            ],
        },
        history_id="programming-error",
    )
    recovered = DomainStore(tmp_path / "programming-error.sqlite3")

    def fail_with_programming_error(record, root):
        raise sqlite3.ProgrammingError("simulated programming error")

    monkeypatch.setattr(
        recovered,
        "_recover_one_v1",
        fail_with_programming_error,
    )
    with pytest.raises(sqlite3.ProgrammingError):
        recovered.recover_v1_history(history)
