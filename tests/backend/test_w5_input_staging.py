from __future__ import annotations

import wave
from pathlib import Path

import pytest

from backend.runtime_api import RuntimeManager
from backend.staging import StagingManager, StagingValidationError, sha256_file


def _wav(path: Path, *, frames: int = 20, sample_rate: int = 10) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frames * 2)


class _Store:
    def __init__(self, source: Path) -> None:
        self.source = source

    def get_artifact(self, artifact_id: str) -> dict[str, object]:
        return {
            "id": artifact_id,
            "run_id": "parent-run",
            "media_type": "audio/wav",
            "sha256": sha256_file(self.source),
            "size_bytes": self.source.stat().st_size,
            "audio": {
                "sample_rate": 10,
                "channels": 2,
                "subtype": "PCM_16",
                "bit_depth": 16,
                "frames": 20,
                "duration": 2.0,
            },
        }

    def resolve_artifact_file(self, artifact_id: str) -> tuple[Path, str]:
        return self.source, "audio/wav"


def test_stage_input_copies_hash_checked_private_descriptor(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    _wav(source)
    manager = StagingManager(tmp_path / "staging")
    manager.create("run")
    descriptor = manager.stage_input(
        "run",
        source,
        artifact_id="artifact-1",
        parent_run_id="parent-run",
        sha256=sha256_file(source),
        size_bytes=source.stat().st_size,
        audio={
            "sample_rate": 10,
            "channels": 2,
            "subtype": "PCM_16",
            "bit_depth": 16,
            "frames": 20,
            "duration": 2.0,
        },
    )
    assert descriptor["relative_path"] == "inputs/source.wav"
    assert "path" not in descriptor
    staged = tmp_path / "staging" / "run" / "inputs" / "source.wav"
    assert staged.is_file()
    assert sha256_file(staged) == descriptor["sha256"]


def test_staging_rejects_worker_publishing_reserved_input_path(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    _wav(source)
    manager = StagingManager(tmp_path / "staging")
    manager.create("run")
    manager.stage_input("run", source, artifact_id="artifact-1")
    with pytest.raises(StagingValidationError, match="managed input"):
        manager.validate(
            {
                "run_id": "run",
                "artifacts": [
                    {
                        "id": "bad",
                        "kind": "audio",
                        "media_type": "audio/wav",
                        "relative_path": "inputs/source.wav",
                        "sha256": sha256_file(source),
                        "size_bytes": source.stat().st_size,
                    }
                ],
            }
        )


def test_runtime_manager_resolves_only_committed_artifact_ids(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    _wav(source)
    manager = RuntimeManager(
        domain_store=_Store(source),
        staging_root=tmp_path / "staging",
        worker_factory=lambda profile: None,  # not reached by this helper
    )
    run_root = manager.staging.create("run")
    descriptors = manager._stage_managed_inputs(
        run_id="run",
        run_root=run_root,
        payload={"source_artifact_id": "artifact-1"},
        parent_artifacts={"artifact-1": "parent-run"},
    )
    assert descriptors["source"]["artifact_id"] == "artifact-1"
    assert descriptors["source"]["relative_path"] == "inputs/source.wav"
    with pytest.raises(Exception, match="source_artifact_id"):
        manager._stage_managed_inputs(
            run_id="run2",
            run_root=manager.staging.create("run2"),
            payload={"source_path": str(source)},
            parent_artifacts=None,
        )
