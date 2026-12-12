from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pytest

from backend.engine_contracts import (
    ModelIdentity,
    ModelInstallation,
    RunEnvelope,
    RunRuntimeSelection,
)
from backend.engines.ace_step_15 import (
    ACE_ENGINE_ID,
    ACE_RUNTIME_PROFILE,
    ACE_XL_INSTALLATION,
)
from backend.engines.minimax_music3 import MiniMaxMusic3ExecutionAdapter
from backend.errors import UnsupportedCapabilityError
from backend.runtime_api import RuntimeManager
from backend.runtime_protocol import MessageType, decode_message, encode_message, make_message
from backend.workers.acestep_worker import AceStepWorker


def _adapter_snapshot(path: Path, *, scale: float = 0.5) -> dict[str, object]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "id": "ace.adapter.asset",
        "asset_id": "ace.adapter.asset",
        "installation_id": "ace.adapter.installation",
        "adapter_installation_id": "ace.adapter.installation",
        "adapter_asset_id": "ace.adapter.asset",
        "adapter_id": "ace.adapter.asset",
        "engine_id": ACE_ENGINE_ID,
        "asset_kind": "adapter",
        "format": "peft-lora",
        "base_installation_id": ACE_XL_INSTALLATION.id,
        "base_model_id": ACE_XL_INSTALLATION.model_id,
        "base_pinned_revision": ACE_XL_INSTALLATION.pinned_revision,
        "content_sha256": digest,
        "size_bytes": len(payload),
        "source_kind": "managed",
        "managed_path": str(path),
        "scale": scale,
    }


def test_load_payload_accepts_only_typed_adapter_snapshot() -> None:
    message = make_message(
        MessageType.LOAD,
        payload={"adapter": {"format": "peft-lora", "scale": 0.5}},
    )
    decoded = decode_message(encode_message(message))
    assert decoded.payload["adapter_snapshot"] == decoded.payload["adapter"]


def test_minimax_adapter_request_fails_closed() -> None:
    run = RunEnvelope(
        id="adapter-run",
        engine_id="minimax-music3",
        installation_id="minimax-music3.default",
        task_type="minimax-music3.text2music",
        task={"caption": "test", "duration": 10.0},
        runtime=RunRuntimeSelection(profile_id="minimax-music3.default"),
        adapter_snapshot={"format": "peft-lora"},
    )
    with pytest.raises(UnsupportedCapabilityError) as exc_info:
        MiniMaxMusic3ExecutionAdapter(manager=None).execute_sync(run)
    assert exc_info.value.code == "unsupported_capability"


def test_ace_worker_binds_and_clears_adapter_in_test_mode(tmp_path: Path) -> None:
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(b"adapter-bytes")
    worker = AceStepWorker()
    worker._write = lambda message: None  # type: ignore[method-assign]
    profile = ACE_RUNTIME_PROFILE.model_dump(mode="json")
    installation = ACE_XL_INSTALLATION.model_dump(mode="json")
    snapshot = _adapter_snapshot(path)
    worker._load(
        make_message(
            MessageType.LOAD,
            payload={
                "runtime_profile": profile,
                "installation": installation,
                "adapter_snapshot": snapshot,
                "config": {"test_mode": True},
            },
        )
    )
    assert worker._model_adapter is not None
    assert worker._model_adapter["content_sha256"] == snapshot["content_sha256"]
    # A subsequent base-only load reuses the deterministic test runtime and
    # clears the previous adapter rather than leaving sticky PEFT state.
    worker._load(
        make_message(
            MessageType.LOAD,
            payload={
                "runtime_profile": profile,
                "installation": installation,
                "config": {"test_mode": True},
            },
        )
    )
    assert worker._model_adapter is None
    assert worker._adapter_status["loaded"] is False


def test_runtime_adapter_fingerprint_is_separate_from_base() -> None:
    profile = ACE_RUNTIME_PROFILE
    installation = ACE_XL_INSTALLATION
    manager = object.__new__(RuntimeManager)
    first = {"format": "peft-lora", "base_installation_id": installation.id, "content_sha256": "a" * 64, "scale": 0.5}
    second = {"format": "peft-lora", "base_installation_id": installation.id, "content_sha256": "b" * 64, "scale": 0.5}
    assert manager._adapter_fingerprint(first) != manager._adapter_fingerprint(second)
    assert manager._adapter_fingerprint(None) is None
