"""Code-owned ACE Music v1 Flash catalog entry (official HTTP service).

The control plane imports no model code.  Execution is always the isolated
``backend.workers.acemusic_worker`` subprocess, which drives the official
``acemusic`` service; see :mod:`backend.acemusic_flash`.
"""
from __future__ import annotations

from typing import Any

from ..acemusic_flash import paths as flash
from ..acemusic_flash.contracts import MAX_DURATION_SECONDS, MIN_DURATION_SECONDS, FlashGenerateTask, FlashRetakeTask
from ..acemusic_flash.models import MODEL_REVISION, verify_models
from ..engine_contracts import (EngineDefinition, ModelIdentity, ModelInstallation, RuntimeCapabilities,
                                RuntimeProfile, TaskDefinition, TaskLimits)
from ..engine_registry import EngineRegistration, TaskRegistration
from ..errors import InvalidRequestError

RETAKE_TASK_ID = f"{flash.ENGINE_ID}.retake"

GENERATE_DEFINITION = TaskDefinition(
    id=flash.TASK_ID,
    display_name="Flash · 曲を生成",
    schema_version=1,
    limits=TaskLimits(min_duration_seconds=MIN_DURATION_SECONDS, max_duration_seconds=MAX_DURATION_SECONDS),
)
RETAKE_DEFINITION = TaskDefinition(
    id=RETAKE_TASK_ID,
    display_name="Flash · 冒頭を残して再生成",
    schema_version=1,
    limits=TaskLimits(),
)

CAPABILITIES = RuntimeCapabilities(
    max_concurrency=1,
    streaming=True,
    interruptible=True,
    requires_explicit_load=True,
    device_families=["cuda"],
    output_media_types=["audio/wav", "text/vnd.abc", "application/json"],
)


def _isolated_only(*args: Any, **kwargs: Any) -> Any:
    raise InvalidRequestError(
        "ACE Music v1 Flash runs only through its isolated worker and the official acemusic service.",
        details={"runtime_profile_id": flash.PROFILE_ID},
    )


def flash_ready() -> bool:
    """Cheap readiness check used for the Studio default (no hashing)."""
    runtime = flash.runtime_paths()
    if not runtime.executable.is_file() or not runtime.receipt.is_file():
        return False
    return bool(verify_models(flash.models_dir(), hash_small=False)["loadable"])


def build_flash_registration() -> EngineRegistration:
    installation = ModelInstallation(
        id=flash.INSTALLATION_ID,
        engine_id=flash.ENGINE_ID,
        source="local",
        location=str(flash.models_dir()),
        identity=ModelIdentity(model_id=flash.MODEL_REPOSITORY, pinned_revision=MODEL_REVISION),
        is_default=True,
    )
    profile = RuntimeProfile(
        id=flash.PROFILE_ID,
        engine_id=flash.ENGINE_ID,
        adapter_id=flash.ADAPTER_ID,
        device_family="cuda",
        device="cuda:0",
        dtype="bfloat16",
        memory_mode="full",
        execution_mode="subprocess",
        runtime_kind=flash.RUNTIME_KIND,
        environment=None,
        resource_class="gpu",
        max_concurrency=1,
        exclusive_device=True,
        capabilities={
            **CAPABILITIES.model_dump(),
            "supports_terminate": True,
            "cancel_strategy": "official_stop",
            "multi_artifact": True,
            "live_preview": "pcm",
            "official_ui": True,
            "tasks": [flash.TASK_ID, RETAKE_TASK_ID],
            "runtime_version": flash.RUNTIME_VERSION,
        },
        is_default=True,
    )
    definition = EngineDefinition(
        id=flash.ENGINE_ID,
        display_name="ACE Music v1 Flash",
        task_type=flash.TASK_ID,
        tasks=[GENERATE_DEFINITION, RETAKE_DEFINITION],
    )
    return EngineRegistration(
        definition=definition,
        installation=installation,
        runtime_profile=profile,
        capabilities=CAPABILITIES,
        task_model=FlashGenerateTask,
        compatibility_mapper=_isolated_only,
        runtime_binder=_isolated_only,
        tasks=(
            TaskRegistration(definition=GENERATE_DEFINITION, task_model=FlashGenerateTask),
            TaskRegistration(definition=RETAKE_DEFINITION, task_model=FlashRetakeTask),
        ),
        installations=(installation,),
        runtime_profiles=(profile,),
    )


__all__ = ["RETAKE_TASK_ID", "build_flash_registration", "flash_ready"]
