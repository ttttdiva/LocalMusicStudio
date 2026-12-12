"""MiniMax Music 3 engine definition and Diffusers runtime adapter."""

from __future__ import annotations

import asyncio
import gc
import importlib.metadata
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..config import (
    DIFFUSERS_COMMIT,
    ENGINE_ID,
    ENGINE_TASK_TYPE,
    MAX_DURATION,
    MIN_DURATION,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    MODEL_REVISION,
    PREVIEW_DURATION,
    RUNTIME_ADAPTER_ID,
    RUNTIME_PROFILE_ID,
)
from ..engine_contracts import (
    EngineDefinition,
    ExecutionResult,
    GeneratedArtifact,
    ModelIdentity,
    ModelInstallation,
    ProvenanceRecord,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeCapabilities,
    RuntimeProfile,
    RuntimeRevision,
    TaskLimits,
    TaskDefinition,
)
from ..engine_registry import EngineRegistration, TaskRegistration
from ..errors import (
    BackendError,
    CorruptModelError,
    CUDAOutOfMemoryError,
    GenerationError,
    IncompatibleDiffusersError,
    InvalidRequestError,
    ModelReloadRequiredError,
    UnsupportedCapabilityError,
)
from ..schemas import (
    MAX_SAFE_SEED,
    GenerateRequest,
    JobType,
    MemoryMode,
    scan_inline_section_tags,
    validate_duration,
    validate_seed,
)


FULL_GPU_HEADROOM_BYTES = 3 * 1024**3
FULL_GPU_TOTAL_BYTES = 24 * 1024**3
CPU_OFFLOAD_TOTAL_BYTES = 12 * 1024**3

REQUIRED_COMPONENTS = (
    "condition_encoder",
    "language_model",
    "rvq_depth_decoder",
    "scheduler",
    "tokenizer",
    "transformer",
    "vocoder",
)


class MiniMaxMusic3Task(BaseModel):
    """Typed engine-specific task.

    No generic orchestration code needs to understand these fields.
    """

    model_config = ConfigDict(extra="forbid")

    caption: str
    lyrics: str
    duration: float = Field(ge=MIN_DURATION, le=MAX_DURATION)
    seed: int | None = None
    instrumental: bool = False
    type: JobType = JobType.FULL

    @field_validator("caption", "lyrics", mode="before")
    @classmethod
    def preserve_text(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("lyrics")
    @classmethod
    def validate_lyrics_field(cls, value: str) -> str:
        if scan_inline_section_tags(value):
            raise ValueError(
                "section tag and lyrics must be on separate lines"
            )
        return value

    @field_validator("duration", mode="before")
    @classmethod
    def validate_duration_field(cls, value: Any) -> float:
        return validate_duration(value)

    @field_validator("seed", mode="before")
    @classmethod
    def validate_seed_field(cls, value: Any) -> int | None:
        return validate_seed(value)

    @model_validator(mode="after")
    def validate_preview_duration(self) -> "MiniMaxMusic3Task":
        if self.type is JobType.PREVIEW and self.duration != PREVIEW_DURATION:
            raise ValueError("preview jobs must use a 10 second duration")
        return self


MINIMAX_ENGINE_DEFINITION = EngineDefinition(
    id=ENGINE_ID,
    display_name="MiniMax Music 3",
    task_type=ENGINE_TASK_TYPE,
    limits=TaskLimits(
        min_duration_seconds=MIN_DURATION,
        max_duration_seconds=MAX_DURATION,
        preview_duration_seconds=PREVIEW_DURATION,
    ),
    tasks=[
        TaskDefinition(
            id=ENGINE_TASK_TYPE,
            display_name="Text to music",
            schema_version=1,
            limits=TaskLimits(
                min_duration_seconds=MIN_DURATION,
                max_duration_seconds=MAX_DURATION,
                preview_duration_seconds=PREVIEW_DURATION,
            ),
        )
    ],
)

MINIMAX_INSTALLATION = ModelInstallation(
    id=MODEL_INSTALLATION_ID,
    engine_id=ENGINE_ID,
    source="local",
    location=None,
    identity=ModelIdentity(
        model_id=MODEL_ID,
        pinned_revision=MODEL_REVISION,
        observed_revision=None,
    ),
    is_default=True,
)

MINIMAX_RUNTIME_PROFILE = RuntimeProfile(
    id=RUNTIME_PROFILE_ID,
    engine_id=ENGINE_ID,
    adapter_id=RUNTIME_ADAPTER_ID,
    device_family="cuda",
    device="cuda",
    dtype="bfloat16",
    memory_mode=MemoryMode.AUTO.value,
    capabilities={
        # MiniMax deliberately has no model-adapter binding surface.  Keep
        # this explicit so a catalog/runtime request cannot silently fall
        # through to arbitrary Diffusers/PEFT loading.
        "supports_adapters": False,
        "adapter_formats": [],
        "supported_adapter_formats": [],
    },
    is_default=True,
)

MINIMAX_RUNTIME_CAPABILITIES = RuntimeCapabilities(
    max_concurrency=1,
    streaming=False,
    interruptible=False,
    requires_explicit_load=True,
    device_families=["cuda"],
    output_media_types=["audio/wav"],
)


def select_memory_mode(
    requested: str | MemoryMode,
    preflight: dict[str, Any] | None = None,
) -> tuple[MemoryMode, dict[str, Any] | None]:
    mode = MemoryMode(requested)
    if mode is not MemoryMode.AUTO:
        return mode, None

    info = preflight or {}
    total_bytes = int(info.get("total_vram_bytes", 0) or 0)
    free_bytes = int(info.get("free_vram_bytes", 0) or 0)

    if (
        total_bytes >= FULL_GPU_TOTAL_BYTES
        and free_bytes >= FULL_GPU_HEADROOM_BYTES
    ):
        selected = MemoryMode.FULL
        reason = (
            "Selected full GPU mode because total VRAM is at least 24 GiB "
            "and free VRAM leaves at least 3 GiB headroom."
        )
    elif total_bytes >= CPU_OFFLOAD_TOTAL_BYTES:
        selected = MemoryMode.CPU_OFFLOAD
        reason = (
            "Selected CPU offload because total VRAM is at least 12 GiB "
            "but does not meet the full GPU free-memory headroom requirement."
        )
    else:
        selected = MemoryMode.AGGRESSIVE
        reason = (
            "Selected aggressive low VRAM mode because total VRAM "
            "is below 12 GiB."
        )

    return selected, {
        "mode": selected.value,
        "reason": reason,
        "total_vram_bytes": total_bytes,
        "free_vram_bytes": free_bytes,
    }


def observed_diffusers_runtime() -> RuntimeRevision:
    observed_version: str | None = None
    observed_revision: str | None = None

    try:
        distribution = importlib.metadata.distribution("diffusers")
        observed_version = distribution.version
        raw_direct_url = distribution.read_text("direct_url.json")
        if raw_direct_url:
            direct_url = json.loads(raw_direct_url)
            vcs_info = direct_url.get("vcs_info")
            if isinstance(vcs_info, dict):
                commit_id = vcs_info.get("commit_id")
                if commit_id:
                    observed_revision = str(commit_id)
    except (
        importlib.metadata.PackageNotFoundError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ):
        pass

    return RuntimeRevision(
        package_name="diffusers",
        pinned_revision=DIFFUSERS_COMMIT,
        observed_revision=observed_revision,
        observed_version=observed_version,
    )


def app_source_revision() -> str | None:
    return (
        os.getenv("LOCALMUSICSTUDIO_SOURCE_REVISION")
        or os.getenv("GITHUB_SHA")
        or None
    )


def torch_dtype(dtype: str, torch_module: Any | None = None) -> Any:
    torch = torch_module
    if torch is None:
        import torch as torch  # type: ignore

    key = str(dtype).lower().replace("torch.", "")
    mapping = {
        "bfloat16": getattr(torch, "bfloat16", None),
        "bf16": getattr(torch, "bfloat16", None),
        "float16": getattr(torch, "float16", None),
        "fp16": getattr(torch, "float16", None),
        "float32": getattr(torch, "float32", None),
        "fp32": getattr(torch, "float32", None),
    }
    resolved = mapping.get(key)
    if resolved is None:
        raise ValueError(f"unsupported dtype: {dtype}")
    return resolved


class GenerationOutput:
    __slots__ = ("audio", "sampling_rate", "generation_seconds")

    def __init__(
        self,
        audio: Any,
        sampling_rate: int,
        generation_seconds: float,
    ) -> None:
        self.audio = audio
        self.sampling_rate = int(sampling_rate)
        self.generation_seconds = float(generation_seconds)


class MiniMaxMusic3RuntimeAdapter:
    """Own all MiniMax Music 3 + Diffusers runtime knowledge."""

    name = "diffusers"
    adapter_id = RUNTIME_ADAPTER_ID
    capabilities = MINIMAX_RUNTIME_CAPABILITIES

    def __init__(
        self,
        pipe: Any | None = None,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        self.pipe = pipe
        self.device = device
        self.dtype = dtype

    @staticmethod
    def _components_manager(device: str) -> Any | None:
        try:
            from diffusers import ComponentsManager  # type: ignore
        except (ImportError, AttributeError):
            try:
                from diffusers.modular_pipelines import (  # type: ignore
                    ComponentsManager,
                )
            except (ImportError, AttributeError):
                return None

        try:
            manager = ComponentsManager()
            manager.enable_auto_cpu_offload(device=device)
        except (AttributeError, TypeError) as exc:
            raise IncompatibleDiffusersError(
                "This Diffusers build cannot configure "
                "ComponentsManager CPU offload.",
                details={"memory_mode": "cpu_offload"},
                cause=exc,
            ) from exc
        return manager

    def load_pipeline(
        self,
        *,
        model_ref: str,
        local_dir: Path | None,
        cache_dir: str | None,
        device: str,
        dtype: str,
        memory_mode: MemoryMode,
        pipeline_factory: Callable[[str], Any] | None = None,
        on_components_loading: Callable[[], None] | None = None,
    ) -> Any:
        self.device = device
        self.dtype = dtype

        if pipeline_factory is not None:
            pipe = pipeline_factory(model_ref)
            self.pipe = pipe
            return pipe

        try:
            from diffusers import ModularPipeline  # type: ignore
        except (ImportError, AttributeError) as exc:
            raise IncompatibleDiffusersError(cause=exc) from exc

        kwargs: dict[str, Any] = {}
        if cache_dir and local_dir is None:
            kwargs["cache_dir"] = cache_dir
        if local_dir is None:
            kwargs["revision"] = MODEL_REVISION

        if memory_mode in (MemoryMode.CPU_OFFLOAD, MemoryMode.AGGRESSIVE):
            components_manager = self._components_manager(device)
            if components_manager is None:
                raise IncompatibleDiffusersError(
                    "This Diffusers build does not provide ComponentsManager "
                    "required for CPU offload.",
                    details={"memory_mode": memory_mode.value},
                )
            kwargs["components_manager"] = components_manager

        pipe = ModularPipeline.from_pretrained(model_ref, **kwargs)
        self.pipe = pipe

        if on_components_loading is not None:
            on_components_loading()

        load_kwargs: dict[str, Any] = {"dtype": torch_dtype(dtype)}
        if local_dir is not None:
            load_kwargs.update(
                pretrained_model_name_or_path=str(local_dir),
                local_files_only=True,
            )
        else:
            load_kwargs["revision"] = MODEL_REVISION

        pipe.load_components(**load_kwargs)

        missing_components: list[str] = []
        for name in REQUIRED_COMPONENTS:
            try:
                present = getattr(pipe, name, None) is not None
            except Exception:
                present = False
            if not present:
                missing_components.append(name)

        if missing_components:
            raise CorruptModelError(
                "The MiniMax Music 3 pipeline loaded with missing components; "
                "verify the local snapshot and retry.",
                details={
                    "missing_components": missing_components,
                    "action": "redownload_model",
                },
            )

        if memory_mode is MemoryMode.FULL:
            pipe.to(device)
        elif memory_mode is MemoryMode.AGGRESSIVE:
            try:
                from diffusers.hooks import apply_group_offloading  # type: ignore
            except (ImportError, AttributeError) as exc:
                raise IncompatibleDiffusersError(
                    "This Diffusers build does not provide group offloading "
                    "required for aggressive low VRAM mode.",
                    details={"memory_mode": memory_mode.value},
                    cause=exc,
                ) from exc

            language_model = getattr(pipe, "language_model", None)
            if language_model is None:
                raise IncompatibleDiffusersError(
                    "The loaded pipeline has no language_model for aggressive "
                    "group offloading.",
                    details={"memory_mode": memory_mode.value},
                )

            import torch  # type: ignore

            apply_group_offloading(
                language_model,
                onload_device=torch.device(device),
                offload_type="leaf_level",
                use_stream=True,
            )

        return pipe

    @staticmethod
    def cleanup_pipeline(pipe: Any | None) -> BaseException | None:
        if pipe is None:
            return None

        first_error: BaseException | None = None
        try:
            mover = getattr(pipe, "to", None)
            if callable(mover):
                mover("cpu")
        except BaseException as exc:
            first_error = exc

        try:
            del pipe
            gc.collect()
        except BaseException as exc:
            if first_error is None:
                first_error = exc

        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        except BaseException as exc:
            if first_error is None:
                first_error = exc

        return first_error

    def cleanup_partial_pipeline(self) -> BaseException | None:
        pipe = self.pipe
        self.pipe = None
        return self.cleanup_pipeline(pipe)

    def detach_pipeline(self) -> None:
        self.pipe = None

    @staticmethod
    def runtime_revision() -> RuntimeRevision:
        return observed_diffusers_runtime()

    def status(self) -> dict[str, Any]:
        sampling_rate = (
            getattr(self.pipe, "sampling_rate", None)
            if self.pipe is not None
            else None
        )
        return {
            "backend": self.name,
            "adapter_id": self.adapter_id,
            "loaded": self.pipe is not None,
            "device": self.device,
            "dtype": self.dtype,
            "sampling_rate": sampling_rate,
            # Legacy field remains the pinned known-good revision.
            "diffusers_version_or_commit": DIFFUSERS_COMMIT,
            # Additive observed runtime information.
            "runtime_revision": self.runtime_revision().model_dump(mode="json"),
        }

    def generate_sync(
        self,
        *,
        caption: str,
        lyrics: str,
        duration: float,
        seed: int,
    ) -> GenerationOutput:
        if self.pipe is None:
            raise GenerationError("The model is not loaded")

        started = time.perf_counter()
        try:
            import torch  # type: ignore

            generator = torch.Generator(device=self.device).manual_seed(
                int(seed)
            )
            result = self.pipe(
                prompt=caption,
                lyrics=lyrics,
                audio_duration=float(duration),
                generator=generator,
                output="audios",
                output_type="pt",
            )

            audio = result[0] if isinstance(result, (tuple, list)) else result
            if isinstance(result, dict):
                audio = result.get("audios", result.get("audio", result))
                if isinstance(audio, (tuple, list)):
                    audio = audio[0]
            else:
                wrapped = getattr(result, "audios", None)
                if wrapped is None:
                    wrapped = getattr(result, "audio", None)
                if wrapped is not None:
                    audio = (
                        wrapped[0]
                        if isinstance(wrapped, (tuple, list))
                        else wrapped
                    )

            sampling_rate = int(getattr(self.pipe, "sampling_rate"))
            return GenerationOutput(
                audio=audio,
                sampling_rate=sampling_rate,
                generation_seconds=time.perf_counter() - started,
            )
        except RuntimeError as exc:
            text = str(exc).lower()
            if "out of memory" in text or (
                "cuda" in text and "memory" in text
            ):
                raise CUDAOutOfMemoryError(cause=exc) from exc
            raise GenerationError(cause=exc) from exc
        except (AttributeError, TypeError, ValueError) as exc:
            raise GenerationError(
                "Diffusers returned an invalid audio result",
                cause=exc,
            ) from exc

    async def generate(self, **kwargs: Any) -> GenerationOutput:
        return await asyncio.to_thread(self.generate_sync, **kwargs)


def _extract_generation_output(result: Any) -> GenerationOutput:
    if hasattr(result, "audio") and hasattr(result, "sampling_rate"):
        return GenerationOutput(
            audio=result.audio,
            sampling_rate=int(result.sampling_rate),
            generation_seconds=float(
                getattr(result, "generation_seconds", 0.0)
            ),
        )

    if isinstance(result, (tuple, list)) and len(result) >= 2:
        return GenerationOutput(
            audio=result[0],
            sampling_rate=int(result[1]),
            generation_seconds=float(
                result[2] if len(result) > 2 else 0.0
            ),
        )

    if isinstance(result, dict):
        audio = result.get("audio", result.get("audios"))
        if isinstance(audio, (tuple, list)):
            audio = audio[0]
        return GenerationOutput(
            audio=audio,
            sampling_rate=int(result["sampling_rate"]),
            generation_seconds=float(
                result.get("generation_seconds", 0.0)
            ),
        )

    raise GenerationError("The runtime returned no audio artifact")


def _normalize_memory_mode(value: Any) -> str:
    try:
        return MemoryMode(value).value
    except (TypeError, ValueError):
        return str(value)


class MiniMaxMusic3ExecutionAdapter:
    """Engine-specific bridge from generic RunEnvelope to ModelManager.

    The generic execution queue never sees caption/lyrics or MiniMax fields.
    """

    capabilities = MINIMAX_RUNTIME_CAPABILITIES

    def __init__(self, manager: Any) -> None:
        self.manager = manager

    def cancel_sync(self, run_id: str) -> bool:
        # Runtime capability advertises interruptible=False.  Never pretend
        # that a live ModularPipeline invocation was interrupted.
        return False

    def execute_sync(
        self,
        run: RunEnvelope[Any],
    ) -> ExecutionResult:
        if any(
            getattr(run, name, None) is not None
            for name in ("adapter_snapshot", "adapter_binding", "adapter_installation_id", "adapter_asset_id")
        ):
            raise UnsupportedCapabilityError(
                "MiniMax Music 3 does not support model adapters",
                details={"engine_id": ENGINE_ID, "capability": "peft-lora"},
            )
        if run.engine_id != ENGINE_ID:
            raise InvalidRequestError(
                "Run engine does not match the MiniMax Music 3 adapter.",
                details={
                    "expected_engine_id": ENGINE_ID,
                    "engine_id": run.engine_id,
                },
            )
        if run.task_type != ENGINE_TASK_TYPE:
            raise InvalidRequestError(
                "Run task type does not match the MiniMax Music 3 adapter.",
                details={
                    "expected_task_type": ENGINE_TASK_TYPE,
                    "task_type": run.task_type,
                },
            )

        task = (
            run.task
            if isinstance(run.task, MiniMaxMusic3Task)
            else MiniMaxMusic3Task.model_validate(run.task)
        )

        if (
            getattr(self.manager, "pipe", None) is None
            or getattr(self.manager, "backend", None) is None
        ):
            raise BackendError(
                "The model is not loaded",
                details={"action": "load_model"},
            )

        # Snapshot runtime configuration before invoking the model.
        status = self.manager.status()

        loaded_requested = _normalize_memory_mode(
            status.get(
                "requested_memory_mode",
                status.get("memory_mode", MemoryMode.AUTO.value),
            )
        )
        explicit_requested = run.runtime.requested_memory_mode

        if explicit_requested is not None:
            requested = _normalize_memory_mode(explicit_requested)
            if requested != loaded_requested:
                raise ModelReloadRequiredError(
                    details={
                        "differences": {
                            "memory_mode": {
                                "loaded_requested": loaded_requested,
                                "requested": requested,
                            }
                        },
                        "action": "unload_then_load",
                    }
                )
        else:
            requested = loaded_requested

        effective = _normalize_memory_mode(
            status.get("memory_mode", requested)
        )

        resolved_seed = task.seed
        if resolved_seed is None:
            resolved_seed = random.SystemRandom().randint(
                0,
                MAX_SAFE_SEED,
            )

        generation = _extract_generation_output(
            self.manager.generate_sync(
                caption=task.caption,
                lyrics=task.lyrics,
                duration=task.duration,
                seed=resolved_seed,
            )
        )

        gpu_info = status.get("gpu")
        if not isinstance(gpu_info, dict):
            gpu_info = {}

        model_id = str(
            status.get("model_id")
            or getattr(self.manager, "model_id", MODEL_ID)
        )
        pinned_model_revision = status.get("model_revision")
        if pinned_model_revision is None and model_id == MODEL_ID:
            pinned_model_revision = MODEL_REVISION

        observed_model_revision = status.get("model_observed_revision")

        provenance = ProvenanceRecord(
            engine_id=ENGINE_ID,
            installation_id=MODEL_INSTALLATION_ID,
            runtime_profile_id=RUNTIME_PROFILE_ID,
            adapter_id=RUNTIME_ADAPTER_ID,
            model=ModelIdentity(
                model_id=model_id,
                pinned_revision=(
                    str(pinned_model_revision)
                    if pinned_model_revision is not None
                    else None
                ),
                observed_revision=(
                    str(observed_model_revision)
                    if observed_model_revision is not None
                    else None
                ),
            ),
            runtime=observed_diffusers_runtime(),
            app_source_revision=app_source_revision(),
            requested_seed=task.seed,
            resolved_seed=resolved_seed,
            requested_memory_mode=requested,
            effective_memory_mode=effective,
            device=str(
                status.get(
                    "device",
                    getattr(self.manager, "device", "cuda"),
                )
            ),
            dtype=str(
                status.get(
                    "dtype",
                    getattr(self.manager, "dtype", "bfloat16"),
                )
            ),
        )

        return ExecutionResult(
            artifacts=(
                GeneratedArtifact(
                    id="audio.primary",
                    kind="audio",
                    media_type="audio/wav",
                    payload=generation.audio,
                    metadata={
                        "sample_rate": generation.sampling_rate,
                    },
                ),
            ),
            provenance=provenance,
            history_fields={
                "caption": task.caption,
                "lyrics": task.lyrics,
                "instrumental": task.instrumental,
                "seed": resolved_seed,
                "requested_duration": task.duration,
                "generation_seconds": generation.generation_seconds,
                "memory_mode": effective,
                "requested_memory_mode": requested,
                "dtype": str(
                    status.get(
                        "dtype",
                        getattr(self.manager, "dtype", "bfloat16"),
                    )
                ),
                "gpu": gpu_info.get("gpu_name"),
                "model": model_id,
                "model_revision": pinned_model_revision,
                "torch_version": gpu_info.get("torch_version"),
                "diffusers_version_or_commit": DIFFUSERS_COMMIT,
                "job_type": task.type,
            },
        )


def minimax_request_to_run(
    request: GenerateRequest,
    run_id: str,
) -> RunEnvelope[MiniMaxMusic3Task]:
    task = MiniMaxMusic3Task(
        caption=request.caption,
        lyrics=request.lyrics,
        duration=request.duration,
        seed=request.seed,
        instrumental=request.instrumental,
        type=request.type,
    )
    return RunEnvelope(
        id=run_id,
        engine_id=ENGINE_ID,
        installation_id=MODEL_INSTALLATION_ID,
        task_type=ENGINE_TASK_TYPE,
        task=task,
        runtime=RunRuntimeSelection(
            profile_id=RUNTIME_PROFILE_ID,
            requested_memory_mode=(
                request.memory_mode.value
                if request.memory_mode is not None
                else None
            ),
        ),
    )


def build_minimax_registration() -> EngineRegistration:
    return EngineRegistration(
        definition=MINIMAX_ENGINE_DEFINITION,
        installation=MINIMAX_INSTALLATION,
        runtime_profile=MINIMAX_RUNTIME_PROFILE,
        capabilities=MINIMAX_RUNTIME_CAPABILITIES,
        task_model=MiniMaxMusic3Task,
        compatibility_mapper=minimax_request_to_run,
        runtime_binder=MiniMaxMusic3ExecutionAdapter,
        tasks=(
            TaskRegistration(
                definition=MINIMAX_ENGINE_DEFINITION.tasks[0],
                task_model=MiniMaxMusic3Task,
            ),
        ),
    )


__all__ = [
    "FULL_GPU_HEADROOM_BYTES",
    "FULL_GPU_TOTAL_BYTES",
    "CPU_OFFLOAD_TOTAL_BYTES",
    "REQUIRED_COMPONENTS",
    "MiniMaxMusic3Task",
    "MiniMaxMusic3RuntimeAdapter",
    "MiniMaxMusic3ExecutionAdapter",
    "GenerationOutput",
    "MINIMAX_ENGINE_DEFINITION",
    "MINIMAX_INSTALLATION",
    "MINIMAX_RUNTIME_PROFILE",
    "MINIMAX_RUNTIME_CAPABILITIES",
    "select_memory_mode",
    "observed_diffusers_runtime",
    "torch_dtype",
    "minimax_request_to_run",
    "build_minimax_registration",
]
