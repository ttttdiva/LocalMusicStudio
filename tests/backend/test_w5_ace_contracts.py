from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from backend.domain_store import DomainStore
from backend.engine_contracts import ModelIdentity, ProvenanceRecord, RunEnvelope, RunRuntimeSelection, RuntimeRevision
from backend.engine_registry import get_engine_registry, reset_engine_registry
from backend.engines.ace_step_15 import (
    ACE_COVER_TASK_ID,
    ACE_ENGINE_ID,
    ACE_LM_INSTALLATION_ID,
    ACE_LM_MODEL_ID,
    ACE_LM_MODEL_REVISION,
    ACE_RUNTIME_ADAPTER_ID,
    ACE_RUNTIME_PROFILE_ID,
    ACE_TEXT2MUSIC_TASK_ID,
    ACE_XL_INSTALLATION_ID,
    ACE_XL_MODEL_ID,
    ACE_XL_MODEL_REVISION,
    AceCoverTask,
    AceRepaintTask,
    AceText2MusicTask,
    build_ace_step_registration,
)


def test_ace_tasks_are_strict_and_keep_managed_audio_inputs() -> None:
    task = AceText2MusicTask.model_validate(
        {
            "caption": "  bright synth  ",
            "lyrics": "[Verse]\nhello",
            "duration_seconds": 30,
            "num_inference_steps": 12,
            "bpm": 120,
            "keyscale": "C major",
            "timesignature": "4",
        }
    )
    assert task.caption == "  bright synth  "
    assert task.steps == 12
    assert task.num_inference_steps == 12

    with pytest.raises(ValidationError):
        AceText2MusicTask.model_validate({"caption": "", "lyrics": ""})
    with pytest.raises(ValidationError):
        AceText2MusicTask.model_validate({"caption": "x", "src_audio_path": "x.wav"})

    cover = AceCoverTask.model_validate({"source_artifact_id": "artifact-1"})
    assert cover.source_artifact_id == "artifact-1"
    with pytest.raises(ValidationError):
        AceCoverTask.model_validate({"source_artifact_id": "D:/input.wav"})
    with pytest.raises(ValidationError):
        AceCoverTask.model_validate({"source_artifact_id": "artifact-1", "duration_seconds": 10})

    repaint = AceRepaintTask.model_validate(
        {
            "source_artifact_id": "artifact-1",
            "repaint_start_seconds": 1,
            "repaint_end_seconds": 5,
        }
    )
    assert repaint.repaint_end_seconds > repaint.repaint_start_seconds
    with pytest.raises(ValidationError):
        AceRepaintTask.model_validate(
            {
                "source_artifact_id": "artifact-1",
                "repaint_start_seconds": 5,
                "repaint_end_seconds": 5,
            }
        )


def test_ace_registration_exposes_two_pinned_component_installations() -> None:
    registration = build_ace_step_registration()
    assert registration.definition.id == ACE_ENGINE_ID
    assert [task.definition.id for task in registration.tasks] == [
        ACE_TEXT2MUSIC_TASK_ID,
        ACE_COVER_TASK_ID,
        f"{ACE_ENGINE_ID}.repaint",
    ]
    assert registration.component_installation_ids == {
        "primary": ACE_XL_INSTALLATION_ID,
        "language_model": ACE_LM_INSTALLATION_ID,
    }
    rows = {item.id: item for item in registration.installations}
    assert rows[ACE_XL_INSTALLATION_ID].identity == ModelIdentity(
        model_id=ACE_XL_MODEL_ID,
        pinned_revision=ACE_XL_MODEL_REVISION,
    )
    assert rows[ACE_LM_INSTALLATION_ID].identity == ModelIdentity(
        model_id=ACE_LM_MODEL_ID,
        pinned_revision=ACE_LM_MODEL_REVISION,
    )
    assert registration.runtime_profile.id == ACE_RUNTIME_PROFILE_ID
    assert registration.runtime_profile.adapter_id == ACE_RUNTIME_ADAPTER_ID
    assert registration.runtime_profile.execution_mode == "subprocess"
    assert registration.runtime_profile.environment == ".venv-acestep"


def test_catalog_bootstrap_keeps_minimax_and_ace_tombstones_separate(tmp_path) -> None:
    reset_engine_registry()
    registry = get_engine_registry()
    store = DomainStore(tmp_path / "state.sqlite3")
    registry.attach_catalog_store(store)

    ace_rows = store.list_model_installations(engine_id=ACE_ENGINE_ID)
    assert [row["id"] for row in ace_rows] == [ACE_LM_INSTALLATION_ID, ACE_XL_INSTALLATION_ID]
    assert store.get_default_model_installation(ACE_ENGINE_ID)["id"] == ACE_XL_INSTALLATION_ID
    assert store.get_default_runtime_profile(ACE_ENGINE_ID)["id"] == ACE_RUNTIME_PROFILE_ID
    assert len(store.list_model_installations(engine_id="minimax-music3")) == 1

    # Deleting only the LM component leaves a durable tombstone; re-bootstrap
    # must not recreate it or disturb MiniMax's stable rows.
    store.delete_model_installation(ACE_LM_INSTALLATION_ID)
    registry.attach_catalog_store(store)
    with pytest.raises(Exception):
        store.get_model_installation(ACE_LM_INSTALLATION_ID)
    assert len(store.list_model_installations(engine_id="minimax-music3")) == 1


def test_component_snapshot_and_provenance_are_additive(tmp_path) -> None:
    reset_engine_registry()
    store = DomainStore(tmp_path / "state.sqlite3")
    assert store.latest_schema_version == 6
    connection = store._connect()
    try:
        run_columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(runs)")}
        provenance_columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(provenance)")}
    finally:
        connection.close()
    assert "component_installation_snapshots_json" in run_columns
    assert "model_components_json" in provenance_columns

    envelope = RunEnvelope(
        id="ace-components",
        engine_id=ACE_ENGINE_ID,
        installation_id=ACE_XL_INSTALLATION_ID,
        task_type=ACE_TEXT2MUSIC_TASK_ID,
        task=AceText2MusicTask(caption="x"),
        runtime=RunRuntimeSelection(profile_id=ACE_RUNTIME_PROFILE_ID),
        component_installation_snapshots={
            "primary": {"id": ACE_XL_INSTALLATION_ID, "model_id": ACE_XL_MODEL_ID},
            "language_model": {"id": ACE_LM_INSTALLATION_ID, "model_id": ACE_LM_MODEL_ID},
        },
    )
    record = envelope.to_record()
    assert record.component_installation_snapshots["language_model"]["id"] == ACE_LM_INSTALLATION_ID
    provenance = ProvenanceRecord(
        engine_id=ACE_ENGINE_ID,
        installation_id=ACE_XL_INSTALLATION_ID,
        runtime_profile_id=ACE_RUNTIME_PROFILE_ID,
        adapter_id=ACE_RUNTIME_ADAPTER_ID,
        model=ModelIdentity(model_id=ACE_XL_MODEL_ID, pinned_revision=ACE_XL_MODEL_REVISION),
        runtime=RuntimeRevision(package_name="ace-step"),
        model_components=record.component_installation_snapshots,
    )
    assert json.loads(json.dumps(provenance.model_dump(mode="json")))["model_components"]["primary"]["id"] == ACE_XL_INSTALLATION_ID
