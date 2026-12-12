"""W6 backend contracts used by the Project/Take browser workflow."""

from __future__ import annotations

import asyncio
import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.domain_store import DomainStore
from backend.engine_contracts import (
    EngineComponentDefinition,
    ExecutionResult,
    GeneratedArtifact,
    ModelIdentity,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeCapabilities,
    RuntimeProfile,
    RuntimeRevision,
    ProvenanceRecord,
)
from backend.engine_registry import get_engine_registry, reset_engine_registry
from backend.errors import RunStateConflictError
from backend.execution import ExecutionQueue
from backend.history import HistoryStore
from backend.worker_supervisor import WorkerSupervisor


def test_discovery_serializes_code_owned_component_installation_roles() -> None:
    reset_engine_registry()
    discovery = get_engine_registry().discovery()
    ace = next(item for item in discovery.engines if item.definition.id == "ace-step-1.5")
    assert all(isinstance(item, EngineComponentDefinition) for item in ace.components)
    assert {
        (item.role, item.installation_id)
        for item in ace.components
    } == {
        ("primary", "ace-step-1.5.xl-sft"),
        ("language_model", "ace-step-1.5.lm-4b"),
    }
    minimax = next(item for item in discovery.engines if item.definition.id == "minimax-music3")
    assert [(item.role, item.installation_id) for item in minimax.components] == [
        ("primary", minimax.installation.id),
    ]


class _EventRuntime:
    capabilities = RuntimeCapabilities(
        max_concurrency=1,
        streaming=False,
        interruptible=False,
        requires_explicit_load=False,
        device_families=["cpu"],
        output_media_types=["audio/wav"],
    )

    def cancel_sync(self, run_id: str) -> bool:
        return False

    def execute_sync(self, run: RunEnvelope[dict]) -> ExecutionResult:
        return ExecutionResult(
            artifacts=(
                GeneratedArtifact(
                    id="audio.primary",
                    kind="audio",
                    media_type="audio/wav",
                    payload=np.zeros((1, 2, 8), dtype=np.float32),
                    metadata={"sample_rate": 8_000},
                ),
            ),
            provenance=ProvenanceRecord(
                engine_id=run.engine_id,
                installation_id=run.installation_id,
                runtime_profile_id=run.runtime.profile_id,
                adapter_id="w6.reference",
                model=ModelIdentity(model_id="w6/model", pinned_revision="pin"),
                runtime=RuntimeRevision(package_name="w6-reference"),
                resolved_seed=3,
                device="cpu",
                dtype="float32",
                effective_memory_mode="none",
            ),
            history_fields={
                "caption": "w6",
                "lyrics": "lyrics",
                "seed": 3,
                "model": "w6/model",
                "gpu": "cpu",
                "memory_mode": "none",
                "generation_seconds": 0.01,
            },
        )


def test_run_event_data_and_finalizing_phase_are_durable(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = DomainStore(tmp_path / "state.sqlite3")
        queue = ExecutionQueue(
            _EventRuntime(),
            HistoryStore(tmp_path / "outputs"),
            persistence=store,
        )
        envelope = RunEnvelope(
            id="w6-run",
            engine_id="w6",
            installation_id="w6.installation",
            task_type="w6.generate",
            task={"seed": 3},
            runtime=RunRuntimeSelection(profile_id="w6.profile"),
        )
        await queue.submit(envelope)
        await queue.wait(envelope.id, timeout=5)
        events = store.list_run_events(envelope.id)
        assert [(event["status"], event["phase"]) for event in events] == [
            ("queued", "queued"),
            ("loading", "Preparing"),
            ("generating", "Generating"),
            ("saving", "saving"),
            ("saving", "finalizing"),
            ("completed", "completed"),
        ]
        finalizing = next(event for event in events if event["phase"] == "finalizing")
        assert finalizing["data"]["history_id"]
        await queue.close()

    asyncio.run(scenario())


def test_no_current_selection_has_stable_reason(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    connection = store._connect()
    try:
        # A minimal durable run row is enough to exercise the projection.
        connection.execute(
            """INSERT INTO runs(
                id, engine_id, installation_id, task_type,
                requested_payload_json, runtime_profile_id,
                requested_compute_json, status, submitted_at,
                warnings_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                "selection-run",
                "w6",
                "w6.installation",
                "w6.generate",
                "{}",
                "w6.profile",
                "{}",
                "completed",
                "2026-01-01T00:00:00+00:00",
                "[]",
            ),
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(RunStateConflictError) as exc_info:
        store.get_current_selection("selection-run")
    assert exc_info.value.details == {
        "run_id": "selection-run",
        "reason": "no_current_selection",
    }


def _write_source(path: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(100)
        handle.writeframes(b"\x00\x00" * 20)
    payload = path.read_bytes()
    return {
        "artifact_id": "source-artifact",
        "parent_run_id": "parent-run",
        "relative_path": "inputs/source.wav",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
        "media_type": "audio/wav",
    }


def test_reference_worker_reports_identity_multitake_and_managed_lineage(tmp_path: Path) -> None:
    profile = RuntimeProfile(
        id="w6.reference",
        engine_id="w6-reference",
        adapter_id="reference",
        device_family="cpu",
        device="cpu",
        dtype="float32",
        memory_mode="none",
        execution_mode="subprocess",
        runtime_kind="reference",
    )
    installation = {
        "id": "w6.installation",
        "engine_id": profile.engine_id,
        "model_id": "w6/model",
        "source": "local",
        "identity": {"model_id": "w6/model", "pinned_revision": "pin"},
    }
    components = {
        "primary": installation,
        "language_model": {
            "id": "w6.lm",
            "engine_id": profile.engine_id,
            "model_id": "w6/lm",
            "source": "local",
            "identity": {"model_id": "w6/lm", "pinned_revision": "lm-pin"},
        },
    }
    supervisor = WorkerSupervisor(
        profile,
        startup_timeout=15,
        request_timeout=10,
        staging_root=tmp_path / "staging",
    )
    try:
        supervisor.start()
        loaded = supervisor.load({"installation": installation, "components": components})
        assert loaded["runtime_identity"]["model_id"] == "w6/model"
        assert loaded["runtime_identity"]["component_models"]["language_model"]["model_id"] == "w6/lm"
        stage = tmp_path / "staging" / "run"
        descriptor = _write_source(stage / "inputs" / "source.wav")
        result = supervisor.execute(
            "run",
            {"source_artifact_id": "source-artifact", "num_takes": 2, "audio_seconds": 0.01},
            stage_dir=stage,
            inputs={"source": descriptor},
        )
        artifacts = result["manifest"]["artifacts"]
        assert [item["take_index"] for item in artifacts] == [0, 1]
        assert [item["relative_path"] for item in artifacts] == ["song.wav", "song-1.wav"]
        assert all(item["parent_artifact_id"] == "source-artifact" for item in artifacts)
        assert all(item["parent_run_id"] == "parent-run" for item in artifacts)
        assert result["effective_compute"]["managed_source"]["artifact_id"] == "source-artifact"
    finally:
        supervisor.stop()
