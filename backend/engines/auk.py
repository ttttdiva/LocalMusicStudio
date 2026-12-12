"""AuK and deterministic CPU editing registrations; no ML imports."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from ..audio_edit.contracts import AukEditTask, AudioToolsTask
from ..config import repo_root
from ..engine_contracts import (EngineDefinition, ModelInstallation, ModelIdentity, RuntimeProfile,
    RuntimeCapabilities, TaskDefinition)
from ..engine_registry import EngineRegistration, TaskRegistration
from ..errors import InvalidRequestError


def _isolated_only(*args: Any, **kwargs: Any) -> Any:
    raise InvalidRequestError("Audio editing is available through its isolated runtime and /api/audio/edits.")


def build_audio_registrations() -> tuple[EngineRegistration, ...]:
    registrations = []
    for engine, label, model in (("auk", "AuK · AI音声編集", AukEditTask), ("audio-tools", "Audio Tools · CPU基本編集", AudioToolsTask)):
        is_auk = engine == "auk"
        task = TaskDefinition(id=f"{engine}.edit", display_name=label)
        capabilities = RuntimeCapabilities(max_concurrency=1, streaming=False, interruptible=True,
            requires_explicit_load=True, device_families=["cuda" if is_auk else "cpu"], output_media_types=["audio/wav", "application/json"])
        if is_auk:
            root = Path(os.getenv("AUK_MODELS_DIR", str(repo_root() / "models")))
            installations = tuple(ModelInstallation(id=f"auk.{variant}", engine_id=engine, source="local", location=str(root / folder),
                identity=ModelIdentity(model_id=hub), is_default=variant == "base") for variant, folder, hub in (
                    ("base", "AuK", "tencent/AuK"), ("flash", "AuK-Flash", "tencent/AuK-Flash"),
                    ("encoder", "Qwen2.5-Omni-3B", "Qwen/Qwen2.5-Omni-3B")))
        else:
            installations = (ModelInstallation(id="audio-tools.builtin", engine_id=engine, source="builtin",
                identity=ModelIdentity(model_id="local/audio-tools"), is_default=True),)
        profile = RuntimeProfile(id=f"{engine}.{'cuda-default' if is_auk else 'cpu'}", engine_id=engine,
            adapter_id=f"{engine}.native", runtime_kind=engine, device_family="cuda" if is_auk else "cpu",
            device="cuda:0" if is_auk else "cpu", dtype="bfloat16" if is_auk else "float32",
            memory_mode="full" if is_auk else "none", execution_mode="subprocess",
            environment=os.getenv("AUK_WORKER_ENV", str(repo_root() / ".venv-auk")) if is_auk else None,
            resource_class="gpu" if is_auk else "cpu", exclusive_device=is_auk,
            capabilities={**capabilities.model_dump(), "supports_terminate": True, "multi_artifact": True,
                          "tasks": [task.id], "editor": True}, is_default=True)
        registrations.append(EngineRegistration(definition=EngineDefinition(id=engine, display_name=label, tasks=[task]),
            installation=installations[0], runtime_profile=profile, capabilities=capabilities,
            task_model=model, compatibility_mapper=_isolated_only, runtime_binder=_isolated_only,
            tasks=(TaskRegistration(definition=task, task_model=model),), installations=installations,
            component_installation_ids={"encoder": "auk.encoder"} if is_auk else {}))
    return tuple(registrations)
