from __future__ import annotations

from pathlib import Path

import pytest

from backend.engine_contracts import RuntimeProfile
from backend.runtime_workers import (
    ACE_ADAPTER_IDS,
    ACE_ENGINE_ID,
    ACE_RUNTIME_ADAPTER_ID,
    ACE_RUNTIME_KIND,
    ACE_RUNTIME_PROFILE_ID,
    ace_step_worker_factory,
)


def _profile(**overrides: object) -> RuntimeProfile:
    values = {
        "id": ACE_RUNTIME_PROFILE_ID,
        "engine_id": ACE_ENGINE_ID,
        "adapter_id": ACE_RUNTIME_ADAPTER_ID,
        "device_family": "cuda",
        "device": "cuda",
        "dtype": "bfloat16",
        "memory_mode": "full",
        "execution_mode": "subprocess",
        "runtime_kind": ACE_RUNTIME_KIND,
        "environment": None,
        "resource_class": "gpu",
        "capabilities": {"supports_terminate": True, "cancel_strategy": "terminate_owned"},
    }
    values.update(overrides)
    return RuntimeProfile.model_validate(values)


def test_ace_factory_is_code_owned_and_rejects_wrong_binding(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="ACE-Step"):
        ace_step_worker_factory(_profile(engine_id="other-engine"), staging_root=tmp_path)
    with pytest.raises(Exception, match="execution_mode=subprocess"):
        ace_step_worker_factory(_profile(execution_mode="in_process"), staging_root=tmp_path)
    with pytest.raises(Exception, match="allowlisted"):
        ace_step_worker_factory(_profile(adapter_id="arbitrary.adapter"), staging_root=tmp_path)
    assert ACE_RUNTIME_ADAPTER_ID in ACE_ADAPTER_IDS


def test_ace_worker_protocol_lifecycle_and_effective_payload(tmp_path: Path) -> None:
    supervisor = ace_step_worker_factory(
        _profile(),
        staging_root=tmp_path / "staging",
        cwd=Path.cwd(),
        startup_timeout=10,
        request_timeout=15,
        shutdown_timeout=2,
        auto_restart=False,
    )
    installation = {
        "id": "ace-step-1.5.xl-sft",
        "engine_id": ACE_ENGINE_ID,
        "source": "local",
        "location": str(tmp_path),
        "model_id": "ACE-Step/acestep-v15-xl-sft",
        "pinned_revision": "d06de46b4622f781cf07f4a013a67d591ca52819",
        "observed_revision": None,
        "enabled": True,
        "usable": True,
    }
    try:
        started = supervisor.start()
        assert started["state"] == "ready"
        assert started["runtime_identity"]["adapter_id"] == ACE_RUNTIME_ADAPTER_ID
        loaded = supervisor.load(
            {
                "runtime_profile": _profile().model_dump(mode="json"),
                "installation": installation,
                "config": {"test_mode": True, "backend": "pt"},
            }
        )
        assert loaded["loaded"] is True
        stage = tmp_path / "staging" / "run"
        response = supervisor.execute(
            "run",
            {"task_type": "ace-step-1.5.text2music", "caption": "test", "duration": 0.02, "seed": 7},
            stage_dir=stage,
            config={"test_mode": True},
        )
        assert response["effective_payload"]["seed"] == 7
        assert response["effective_payload"]["task_type"] == "ace-step-1.5.text2music"
        assert response["warnings"][0]["code"] == "test_mode"
        assert response["effective_compute"]["python_executable"]
        assert response["manifest"]["artifacts"][0]["media_type"] == "audio/wav"
        assert supervisor.unload()["loaded"] is False
    finally:
        supervisor.stop()


def test_ace_worker_rejects_vllm_configuration(tmp_path: Path) -> None:
    supervisor = ace_step_worker_factory(
        _profile(),
        staging_root=tmp_path / "staging",
        cwd=Path.cwd(),
        startup_timeout=10,
        request_timeout=10,
        shutdown_timeout=2,
        auto_restart=False,
    )
    installation = {
        "id": "ace-step-1.5.xl-sft",
        "engine_id": ACE_ENGINE_ID,
        "source": "local",
        "location": str(tmp_path),
        "model_id": "ACE-Step/acestep-v15-xl-sft",
        "pinned_revision": "d06de46b4622f781cf07f4a013a67d591ca52819",
        "enabled": True,
        "usable": True,
    }
    try:
        supervisor.start()
        with pytest.raises(Exception, match="PT backend"):
            supervisor.load(
                {
                    "runtime_profile": _profile().model_dump(mode="json"),
                    "installation": installation,
                    "config": {"test_mode": True, "use_vllm": True},
                }
            )
    finally:
        supervisor.stop()


def test_ace_worker_maps_multiple_takes_to_one_run(tmp_path: Path) -> None:
    """A batch request yields immutable Take ordinals under one Run."""

    supervisor = ace_step_worker_factory(
        _profile(),
        staging_root=tmp_path / "staging",
        cwd=Path.cwd(),
        startup_timeout=10,
        request_timeout=10,
        shutdown_timeout=2,
        auto_restart=False,
    )
    installation = {
        "id": "ace-step-1.5.xl-sft",
        "engine_id": ACE_ENGINE_ID,
        "source": "local",
        "location": str(tmp_path),
        "model_id": "ACE-Step/acestep-v15-xl-sft",
        "pinned_revision": "d06de46b4622f781cf07f4a013a67d591ca52819",
        "observed_revision": None,
        "enabled": True,
        "usable": True,
    }
    try:
        supervisor.start()
        supervisor.load(
            {
                "runtime_profile": _profile().model_dump(mode="json"),
                "installation": installation,
                "config": {"test_mode": True, "backend": "pt"},
            }
        )
        response = supervisor.execute(
            "multi-run",
            {
                "task_type": "ace-step-1.5.text2music",
                "caption": "two candidates",
                "duration": 0.02,
                "seed": 19,
                "num_takes": 2,
            },
            stage_dir=tmp_path / "staging" / "multi-run",
            config={"test_mode": True},
        )
        artifacts = response["manifest"]["artifacts"]
        assert len(artifacts) == 2
        assert [item["take_index"] for item in artifacts] == [0, 1]
        assert [item["relative_path"] for item in artifacts] == ["song.wav", "song-1.wav"]
        assert response["effective_payload"]["resolved_seeds"] == [19, 20]
    finally:
        supervisor.stop()
