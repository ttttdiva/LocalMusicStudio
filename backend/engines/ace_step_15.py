"""Code-owned ACE-Step 1.5 contracts and catalog registration.

The control plane intentionally contains no ACE-Step, Torch, or Diffusers
imports.  The native runtime is loaded by the isolated worker selected from
the ``ace-step-1.5.cuda-bfloat16`` profile; this module only defines the
typed public task payloads and immutable catalog identities used to prepare a
run.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ..engine_contracts import (
    EngineDefinition,
    ExecutionResult,
    ModelIdentity,
    ModelInstallation,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeCapabilities,
    RuntimeProfile,
    TaskDefinition,
    TaskLimits,
)
from ..engine_registry import EngineRegistration, TaskRegistration
from ..errors import InvalidRequestError


ACE_ENGINE_ID = "ace-step-1.5"
ACE_TEXT2MUSIC_TASK_ID = f"{ACE_ENGINE_ID}.text2music"
ACE_COVER_TASK_ID = f"{ACE_ENGINE_ID}.cover"
ACE_REPAINT_TASK_ID = f"{ACE_ENGINE_ID}.repaint"

ACE_XL_INSTALLATION_ID = f"{ACE_ENGINE_ID}.xl-sft"
ACE_LM_INSTALLATION_ID = f"{ACE_ENGINE_ID}.lm-4b"
ACE_XL_MODEL_ID = "ACE-Step/acestep-v15-xl-sft"
ACE_LM_MODEL_ID = "ACE-Step/acestep-5Hz-lm-4B"
ACE_XL_MODEL_REVISION = "d06de46b4622f781cf07f4a013a67d591ca52819"
ACE_LM_MODEL_REVISION = "0a3ec94b557aea7d508da38b31cfe7341f6ff737"

ACE_RUNTIME_PROFILE_ID = f"{ACE_ENGINE_ID}.cuda-bfloat16"
ACE_RUNTIME_ADAPTER_ID = f"{ACE_ENGINE_ID}.native"
ACE_RUNTIME_KIND = ACE_ENGINE_ID
ACE_WORKER_ENVIRONMENT = ".venv-acestep"
ACE_RUNTIME_SOURCE_REVISION = "dce621408bee8c31b4fcf4811682eb9359e1bc94"

ACE_MIN_DURATION_SECONDS = 10.0
ACE_MAX_DURATION_SECONDS = 600.0
ACE_DEFAULT_DURATION_SECONDS = 60.0
ACE_DEFAULT_STEPS = 8
ACE_MAX_STEPS = 100
ACE_MAX_TAKES = 8
ACE_MAX_LM_NEW_TOKENS = 8192
ACE_MAX_TEXT_LENGTH = 4096


def _preserve_text(value: Any, *, field_name: str) -> str:
    """Validate text without trimming or normalizing user input."""

    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if len(value) > ACE_MAX_TEXT_LENGTH:
        raise ValueError(f"{field_name} exceeds the maximum length")
    return value


def _optional_text(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    value = _preserve_text(value, field_name=field_name)
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty when supplied")
    return value


def _validate_seed(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer or null")
    if value < 0 or value > 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    return int(value)


def _validate_num_takes(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("num_takes must be an integer")
    if not 1 <= value <= ACE_MAX_TAKES:
        raise ValueError(f"num_takes must be between 1 and {ACE_MAX_TAKES}")
    return int(value)


class AceText2MusicTask(BaseModel):
    """ACE-Step text/lyrics-to-music request.

    ``steps`` accepts the upstream ``num_inference_steps`` spelling as an
    input alias, while the durable/public payload uses the concise ``steps``
    name.  All generation and language-model controls are bounded so a
    malformed request cannot create an unbounded worker allocation.
    """

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    caption: str = Field(
        default="",
        validation_alias=AliasChoices("caption", "prompt"),
    )
    lyrics: str = ""
    duration_seconds: float = Field(
        default=ACE_DEFAULT_DURATION_SECONDS,
        ge=ACE_MIN_DURATION_SECONDS,
        le=ACE_MAX_DURATION_SECONDS,
        validation_alias=AliasChoices("duration_seconds", "duration"),
    )
    seed: int | None = None
    num_takes: int = Field(default=1, ge=1, le=ACE_MAX_TAKES)
    instrumental: bool = False
    vocal_language: str = "en"
    bpm: int | None = Field(default=None, ge=1, le=300)
    keyscale: str | None = None
    timesignature: str | None = None
    steps: int = Field(
        default=ACE_DEFAULT_STEPS,
        ge=1,
        le=ACE_MAX_STEPS,
        validation_alias=AliasChoices("steps", "num_inference_steps"),
    )
    guidance_scale: float = Field(default=7.0, ge=0.0, le=20.0)
    shift: float = Field(default=3.0, gt=0.0, le=10.0)
    cfg_interval_start: float = Field(default=0.0, ge=0.0, le=1.0)
    cfg_interval_end: float = Field(default=1.0, ge=0.0, le=1.0)
    # Controls consumed by the optional 4B language-model stage.  The native
    # worker may map these to its currently supported LM sampler parameters.
    lm_temperature: float = Field(default=0.85, ge=0.0, le=2.0)
    lm_cfg_scale: float = Field(
        default=2.0,
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices("lm_cfg_scale", "lm_guidance_scale"),
    )
    lm_top_k: int = Field(default=50, ge=0, le=1000)
    lm_top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    lm_repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    lm_max_new_tokens: int = Field(default=2048, ge=1, le=ACE_MAX_LM_NEW_TOKENS)
    thinking: bool = True
    use_cot_metas: bool = True
    use_cot_caption: bool = True
    use_cot_language: bool = True

    @field_validator("caption", "lyrics", mode="before")
    @classmethod
    def validate_prompt_text(cls, value: Any, info: Any) -> str:
        return _preserve_text(value, field_name=str(info.field_name))

    @field_validator("seed", mode="before")
    @classmethod
    def validate_seed_field(cls, value: Any) -> int | None:
        return _validate_seed(value)

    @field_validator("num_takes", mode="before")
    @classmethod
    def validate_num_takes_field(cls, value: Any) -> int:
        return _validate_num_takes(value)

    @field_validator("vocal_language", mode="before")
    @classmethod
    def validate_language(cls, value: Any) -> str:
        return _optional_text(value, field_name="vocal_language") or "en"

    @field_validator("keyscale", "timesignature", mode="before")
    @classmethod
    def validate_music_metadata(cls, value: Any, info: Any) -> str | None:
        return _optional_text(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def validate_text_task(self) -> "AceText2MusicTask":
        if not self.caption.strip() and not self.lyrics.strip():
            raise ValueError("caption or lyrics must be non-empty")
        if self.cfg_interval_start > self.cfg_interval_end:
            raise ValueError("cfg_interval_start must be <= cfg_interval_end")
        return self

    @property
    def num_inference_steps(self) -> int:
        """Upstream spelling used by native pipeline adapters."""

        return self.steps


class _AceAudioSourceTask(BaseModel):
    """Shared managed source-artifact fields for audio-conditioned tasks."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    source_artifact_id: str
    caption: str = ""
    lyrics: str = ""
    seed: int | None = None
    num_takes: int = Field(default=1, ge=1, le=ACE_MAX_TAKES)

    @field_validator("source_artifact_id", mode="before")
    @classmethod
    def validate_source_artifact_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("source_artifact_id must be a non-empty managed artifact id")
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("source_artifact_id must identify a managed artifact, not a path")
        return value

    @field_validator("caption", "lyrics", mode="before")
    @classmethod
    def validate_source_text(cls, value: Any, info: Any) -> str:
        return _preserve_text(value, field_name=str(info.field_name))

    @field_validator("seed", mode="before")
    @classmethod
    def validate_source_seed(cls, value: Any) -> int | None:
        return _validate_seed(value)

    @field_validator("num_takes", mode="before")
    @classmethod
    def validate_source_num_takes(cls, value: Any) -> int:
        return _validate_num_takes(value)


class AceCoverTask(_AceAudioSourceTask):
    """Timbre/style cover using one managed source audio artifact."""

    audio_cover_strength: float = Field(default=1.0, ge=0.0, le=1.0)


class AceRepaintTask(_AceAudioSourceTask):
    """Regenerate a bounded time range of one managed source artifact."""

    repaint_start_seconds: float = Field(default=0.0, ge=0.0)
    repaint_end_seconds: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_repaint_range(self) -> "AceRepaintTask":
        if self.repaint_end_seconds <= self.repaint_start_seconds:
            raise ValueError("repaint_end_seconds must be greater than repaint_start_seconds")
        return self


ACE_TEXT2MUSIC_DEFINITION = TaskDefinition(
    id=ACE_TEXT2MUSIC_TASK_ID,
    display_name="ACE-Step Text to Music",
    schema_version=1,
    limits=TaskLimits(
        min_duration_seconds=ACE_MIN_DURATION_SECONDS,
        max_duration_seconds=ACE_MAX_DURATION_SECONDS,
    ),
)
ACE_COVER_DEFINITION = TaskDefinition(
    id=ACE_COVER_TASK_ID,
    display_name="ACE-Step Cover",
    schema_version=1,
    limits=TaskLimits(),
)
ACE_REPAINT_DEFINITION = TaskDefinition(
    id=ACE_REPAINT_TASK_ID,
    display_name="ACE-Step Repaint",
    schema_version=1,
    limits=TaskLimits(),
)

ACE_ENGINE_DEFINITION = EngineDefinition(
    id=ACE_ENGINE_ID,
    display_name="ACE-Step 1.5",
    task_type=ACE_TEXT2MUSIC_TASK_ID,
    task_schema_version=1,
    tasks=[ACE_TEXT2MUSIC_DEFINITION, ACE_COVER_DEFINITION, ACE_REPAINT_DEFINITION],
)

ACE_XL_INSTALLATION = ModelInstallation(
    id=ACE_XL_INSTALLATION_ID,
    engine_id=ACE_ENGINE_ID,
    source="hub",
    location=None,
    identity=ModelIdentity(
        model_id=ACE_XL_MODEL_ID,
        pinned_revision=ACE_XL_MODEL_REVISION,
        observed_revision=None,
    ),
    is_default=True,
)
ACE_LM_INSTALLATION = ModelInstallation(
    id=ACE_LM_INSTALLATION_ID,
    engine_id=ACE_ENGINE_ID,
    source="hub",
    location=None,
    identity=ModelIdentity(
        model_id=ACE_LM_MODEL_ID,
        pinned_revision=ACE_LM_MODEL_REVISION,
        observed_revision=None,
    ),
    is_default=False,
)

ACE_RUNTIME_PROFILE = RuntimeProfile(
    id=ACE_RUNTIME_PROFILE_ID,
    engine_id=ACE_ENGINE_ID,
    adapter_id=ACE_RUNTIME_ADAPTER_ID,
    device_family="cuda",
    device="cuda",
    dtype="bfloat16",
    memory_mode="full",
    execution_mode="subprocess",
    runtime_kind=ACE_RUNTIME_KIND,
    environment=ACE_WORKER_ENVIRONMENT,
    resource_class="gpu",
    max_concurrency=1,
    exclusive_device=True,
    capabilities={
        "max_concurrency": 1,
        "streaming": False,
        "interruptible": False,
        "supports_terminate": True,
        "cancel_strategy": "terminate_owned",
        "multi_artifact": True,
        "reference_audio": True,
        "tasks": [
            ACE_TEXT2MUSIC_TASK_ID,
            ACE_COVER_TASK_ID,
            ACE_REPAINT_TASK_ID,
        ],
        "requires_explicit_load": True,
        "device_families": ["cuda"],
        "output_media_types": ["audio/wav"],
        # W7 adapter capability metadata is intentionally additive to the
        # strict RuntimeCapabilities projection.  Only the ACE subprocess
        # exposes the code-owned PEFT-LoRA binding surface.
        "supports_adapters": True,
        "adapter_formats": ["peft-lora"],
        "supported_adapter_formats": ["peft-lora"],
        "adapter_scale_range": {"min": 0.0, "max": 1.0},
        "tensor_backend": "pt",
        "dtype": "bfloat16",
    },
    is_default=True,
)

ACE_RUNTIME_CAPABILITIES = RuntimeCapabilities(
    max_concurrency=1,
    streaming=False,
    interruptible=False,
    requires_explicit_load=True,
    device_families=["cuda"],
    output_media_types=["audio/wav"],
)


class AceStep15ExecutionAdapter:
    """Compatibility binder that fails closed outside the ACE worker.

    ACE-Step is process-isolated by design.  Keeping a typed binder on the
    registration preserves the engine-registry interface while preventing a
    caller from accidentally importing/instantiating ACE in the control
    process.
    """

    capabilities = ACE_RUNTIME_CAPABILITIES

    def __init__(self, manager: Any | None = None) -> None:
        self.manager = manager

    def cancel_sync(self, run_id: str) -> bool:
        return False

    def execute_sync(self, run: RunEnvelope[Any]) -> ExecutionResult:
        raise InvalidRequestError(
            "ACE-Step 1.5 execution is available only through its isolated worker.",
            details={"runtime_profile_id": ACE_RUNTIME_PROFILE_ID},
        )


def ace_request_to_run(request: Any, run_id: str) -> RunEnvelope[Any]:
    """Map a compatible text request to an ACE text2music envelope."""

    payload = (
        request.model_dump(mode="python")
        if isinstance(request, BaseModel)
        else dict(request)
        if isinstance(request, Mapping)
        else {}
    )
    # Legacy GenerateRequest uses ``duration``; keep this mapper narrow and
    # explicit rather than allowing arbitrary request fields through.
    if "duration_seconds" not in payload and "duration" in payload:
        payload["duration_seconds"] = payload.pop("duration")
    task = AceText2MusicTask.model_validate(payload)
    return RunEnvelope(
        id=run_id,
        engine_id=ACE_ENGINE_ID,
        installation_id=ACE_XL_INSTALLATION_ID,
        task_type=ACE_TEXT2MUSIC_TASK_ID,
        task=task,
        runtime=RunRuntimeSelection(profile_id=ACE_RUNTIME_PROFILE_ID),
        component_installation_snapshots={
            "primary": ACE_XL_INSTALLATION.model_dump(mode="json"),
            "language_model": ACE_LM_INSTALLATION.model_dump(mode="json"),
        },
    )


def build_ace_step_registration() -> EngineRegistration:
    return EngineRegistration(
        definition=ACE_ENGINE_DEFINITION,
        installation=ACE_XL_INSTALLATION,
        runtime_profile=ACE_RUNTIME_PROFILE,
        capabilities=ACE_RUNTIME_CAPABILITIES,
        task_model=AceText2MusicTask,
        compatibility_mapper=ace_request_to_run,
        runtime_binder=AceStep15ExecutionAdapter,
        tasks=(
            TaskRegistration(
                definition=ACE_TEXT2MUSIC_DEFINITION,
                task_model=AceText2MusicTask,
            ),
            TaskRegistration(
                definition=ACE_COVER_DEFINITION,
                task_model=AceCoverTask,
            ),
            TaskRegistration(
                definition=ACE_REPAINT_DEFINITION,
                task_model=AceRepaintTask,
            ),
        ),
        installations=(ACE_XL_INSTALLATION, ACE_LM_INSTALLATION),
        runtime_profiles=(ACE_RUNTIME_PROFILE,),
        component_installation_ids={
            "primary": ACE_XL_INSTALLATION_ID,
            "language_model": ACE_LM_INSTALLATION_ID,
        },
    )


# Concise aliases make imports pleasant for callers that follow the engine's
# branded name while preserving the explicit ``Ace*`` class names above.
ACE_TEXT2MUSIC_TASK = AceText2MusicTask
ACE_COVER_TASK = AceCoverTask
ACE_REPAINT_TASK = AceRepaintTask


__all__ = [
    "ACE_ENGINE_ID",
    "ACE_TEXT2MUSIC_TASK_ID",
    "ACE_COVER_TASK_ID",
    "ACE_REPAINT_TASK_ID",
    "ACE_XL_INSTALLATION_ID",
    "ACE_LM_INSTALLATION_ID",
    "ACE_XL_MODEL_ID",
    "ACE_LM_MODEL_ID",
    "ACE_XL_MODEL_REVISION",
    "ACE_LM_MODEL_REVISION",
    "ACE_RUNTIME_PROFILE_ID",
    "ACE_RUNTIME_ADAPTER_ID",
    "ACE_RUNTIME_KIND",
    "ACE_WORKER_ENVIRONMENT",
    "ACE_RUNTIME_SOURCE_REVISION",
    "AceText2MusicTask",
    "AceCoverTask",
    "AceRepaintTask",
    "ACE_TEXT2MUSIC_TASK",
    "ACE_COVER_TASK",
    "ACE_REPAINT_TASK",
    "ACE_ENGINE_DEFINITION",
    "ACE_XL_INSTALLATION",
    "ACE_LM_INSTALLATION",
    "ACE_RUNTIME_PROFILE",
    "ACE_RUNTIME_CAPABILITIES",
    "AceStep15ExecutionAdapter",
    "ace_request_to_run",
    "build_ace_step_registration",
]
