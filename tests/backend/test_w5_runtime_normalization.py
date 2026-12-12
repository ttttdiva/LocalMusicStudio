from __future__ import annotations

import io
import wave
from pathlib import Path

from backend.engine_contracts import ModelIdentity, RunEnvelope, RunRuntimeSelection, RuntimeProfile
from backend.runtime_api import RuntimeExecuteResponse
from backend.runtime_api import _SubprocessExecutionAdapter
from backend.staging import StagingManager


def _profile() -> RuntimeProfile:
    return RuntimeProfile(
        id="ace-step-1.5.cuda-bfloat16",
        engine_id="ace-step-1.5",
        adapter_id="ace-step-1.5.native",
        device_family="cuda",
        device="cuda",
        dtype="bfloat16",
        memory_mode="full",
        execution_mode="subprocess",
        runtime_kind="ace-step-1.5",
        capabilities={"supports_terminate": True},
    )


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(100)
        handle.writeframes(b"\x00\x00" * 20)
    return output.getvalue()


class _Manager:
    def __init__(self, root: Path) -> None:
        self.staging = StagingManager(root)

    def execute(self, profile_id: str, run_id: str, payload: dict[str, object], **kwargs: object) -> RuntimeExecuteResponse:
        stage = self.staging.create(run_id)
        data = _wav_bytes()
        (stage / "song.wav").write_bytes(data)
        manifest = {
            "run_id": run_id,
            "artifacts": [
                {
                    "id": "audio.primary",
                    "kind": "audio",
                    "media_type": "audio/wav",
                    "relative_path": "song.wav",
                    "sha256": __import__("hashlib").sha256(data).hexdigest(),
                    "size_bytes": len(data),
                    "audio": {
                        "sample_rate": 100,
                        "channels": 2,
                        "subtype": "PCM_16",
                        "bit_depth": 16,
                        "frames": 10,
                        "duration": 0.1,
                    },
                }
            ],
        }
        return RuntimeExecuteResponse(
            run_id=run_id,
            profile_id=profile_id,
            lease_id="lease",
            manifest=manifest,
            artifacts=manifest["artifacts"],
            effective_compute={
                "resolved_seed": 91,
                "memory_mode": "full",
                "device": "cuda",
                "dtype": "bfloat16",
                "runtime_package": "ace-step",
                "component_models": {"primary": {"model_id": "ACE-Step/acestep-v15-xl-sft"}},
            },
            effective_payload={"task_type": "ace-step-1.5.text2music", "seed": 91, "duration_seconds": 0.1},
            warnings=[{"code": "normalization", "message": "default applied"}],
        )


def test_subprocess_adapter_preserves_generic_effective_payload_and_warnings(tmp_path: Path) -> None:
    profile = _profile()
    manager = _Manager(tmp_path / "staging")
    adapter = _SubprocessExecutionAdapter(manager, profile)
    run = RunEnvelope(
        id="run",
        engine_id=profile.engine_id,
        installation_id="ace-step-1.5.xl-sft",
        task_type="ace-step-1.5.text2music",
        task={"caption": "brief", "lyrics": "words", "duration_seconds": 0.1, "seed": 91},
        runtime=RunRuntimeSelection(profile_id=profile.id),
        installation_snapshot={
            "id": "ace-step-1.5.xl-sft",
            "engine_id": profile.engine_id,
            "source": "hub",
            "model_id": "ACE-Step/acestep-v15-xl-sft",
            "identity": {"model_id": "ACE-Step/acestep-v15-xl-sft", "pinned_revision": "d06de46b4622f781cf07f4a013a67d591ca52819"},
        },
        runtime_profile_snapshot=profile.model_dump(mode="json"),
    )
    result = adapter.execute_sync(run)
    assert result.history_fields["effective_payload"]["task_type"] == "ace-step-1.5.text2music"
    assert result.history_fields["warnings"][0]["code"] == "normalization"
    assert result.provenance.model.model_id == "ACE-Step/acestep-v15-xl-sft"
    assert result.provenance.model_components["primary"]["model_id"] == "ACE-Step/acestep-v15-xl-sft"
    if hasattr(result, "effective_payload"):
        assert result.effective_payload["seed"] == 91
        assert result.warnings[0]["code"] == "normalization"
