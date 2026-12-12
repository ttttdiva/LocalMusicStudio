"""Structured, user-facing backend errors.

The exception classes keep a safe message for the API while preserving the
original exception for logging.  Tracebacks are never sent to the frontend.
"""

from __future__ import annotations

from typing import Any


class BackendError(Exception):
    code = "backend_error"
    status_code = 500
    default_message = "The backend could not complete the request."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.details = details or {}
        self.cause = cause
        super().__init__(self.message)


class CUDAUnavailableError(BackendError):
    code = "cuda_unavailable"
    status_code = 503
    default_message = "MiniMax Music 3 official inference currently requires CUDA."


class CUDAOutOfMemoryError(BackendError):
    code = "cuda_oom"
    status_code = 507
    default_message = (
        "Generation failed because GPU memory was exhausted. "
        "Try CPU Offload / Aggressive Low VRAM mode or a shorter duration."
    )


class ModelDownloadError(BackendError):
    code = "model_download_failed"
    status_code = 502
    default_message = "The model could not be downloaded from Hugging Face."


class ModelLoadError(BackendError):
    code = "model_load_failed"
    status_code = 500
    default_message = "The MiniMax Music 3 model could not be loaded."


class ModelReloadRequiredError(ModelLoadError):
    """A live pipeline cannot be replaced without an explicit unload."""

    code = "model_reload_required"
    status_code = 409
    default_message = (
        "A different model configuration was requested while the model is loaded. "
        "Unload the current model before loading the new configuration."
    )


class SettingsChangeBlockedError(BackendError):
    """Compute/model defaults cannot change during an active lifecycle call."""

    code = "settings_change_blocked"
    status_code = 409
    default_message = (
        "Model and compute settings cannot change while generation or a model "
        "lifecycle operation is active. Wait for it to finish and try again."
    )


class IncompatibleDiffusersError(ModelLoadError):
    code = "incompatible_diffusers"
    default_message = "The installed Diffusers version does not include MiniMax Music 3 support."


class CorruptModelError(ModelLoadError):
    code = "corrupt_model"
    default_message = "The model files appear incomplete or corrupted."


class EngineNotFoundError(BackendError):
    code = "engine_not_found"
    status_code = 404
    default_message = "The requested generation engine was not found."


class ModelInstallationNotFoundError(BackendError):
    code = "model_installation_not_found"
    status_code = 404
    default_message = "The requested model installation was not found."


class RuntimeProfileNotFoundError(BackendError):
    code = "runtime_profile_not_found"
    status_code = 404
    default_message = "The requested runtime profile was not found."


class LabComparisonNotFoundError(BackendError):
    code = "lab_comparison_not_found"
    status_code = 404
    default_message = "The Lab comparison was not found."


class LabComparisonItemNotFoundError(BackendError):
    code = "lab_comparison_item_not_found"
    status_code = 404
    default_message = "The Lab comparison item was not found."


class RuntimeInstanceNotFoundError(BackendError):
    code = "runtime_instance_not_found"
    status_code = 404
    default_message = "The requested runtime instance was not found."


class CatalogConflictError(BackendError):
    code = "catalog_conflict"
    status_code = 409
    default_message = "The catalog record conflicts with an existing record."


class ComparisonNotControlledError(BackendError):
    """Candidates do not differ only along the requested Lab dimension."""

    code = "comparison_not_controlled"
    status_code = 409
    default_message = "The selected candidates are not a controlled comparison."


class InvalidRequestError(BackendError):
    code = "invalid_request"
    status_code = 422
    default_message = "The request is invalid."


class JobNotFoundError(BackendError):
    code = "job_not_found"
    status_code = 404
    default_message = "The generation job was not found."


class JobCancellationError(BackendError):
    code = "job_cancellation_unsupported"
    status_code = 409
    default_message = (
        "This generation is already running and cannot be safely cancelled. "
        "Only queued jobs can be cancelled."
    )


class QueueClosedError(BackendError):
    code = "queue_closed"
    status_code = 409
    default_message = "The generation queue is closed and is not accepting new jobs."


class QueueBusyError(BackendError):
    code = "queue_busy"
    status_code = 409
    default_message = "Unload is unavailable while generation jobs are queued or running."


class PersistenceUnavailableError(BackendError):
    code = "persistence_unavailable"
    status_code = 503
    default_message = "Durable persistence is temporarily unavailable."


class ProjectNotFoundError(BackendError):
    code = "project_not_found"
    status_code = 404
    default_message = "The project was not found."


class CompositionVersionNotFoundError(BackendError):
    code = "composition_version_not_found"
    status_code = 404
    default_message = "The composition version was not found."


class RunNotFoundError(BackendError):
    code = "run_not_found"
    status_code = 404
    default_message = "The run was not found."


class ArtifactNotFoundError(BackendError):
    code = "artifact_not_found"
    status_code = 404
    default_message = "The artifact was not found."


class ArtifactIntegrityError(BackendError):
    code = "artifact_integrity_error"
    status_code = 409
    default_message = "The artifact does not match its immutable metadata."


class RunStateConflictError(BackendError):
    code = "run_state_conflict"
    status_code = 409
    default_message = "The run cannot transition from its current state."


class UnsupportedTaskTypeError(BackendError):
    code = "unsupported_task_type"
    status_code = 422
    default_message = "The requested task type is not supported by this engine."


class UnsupportedTaskFieldsError(BackendError):
    code = "unsupported_task_fields"
    status_code = 422
    default_message = (
        "The task contains fields that are not supported by this engine task."
    )


class UnsupportedCapabilityError(BackendError):
    """The selected engine/runtime cannot provide a requested capability."""

    code = "unsupported_capability"
    status_code = 422
    default_message = "The selected runtime does not support this capability."


class HistoryNotFoundError(BackendError):
    code = "history_not_found"
    status_code = 404
    default_message = "The history item was not found."


class OutputWriteError(BackendError):
    code = "output_write_failed"
    status_code = 500
    default_message = "The generated WAV file could not be written."


class GenerationError(BackendError):
    code = "generation_failed"
    status_code = 500
    default_message = "Audio generation failed."


class RuntimeExecutionError(BackendError):
    """Structured wrapper for failures reported by an isolated runtime."""

    code = "runtime_execution_error"
    status_code = 502
    default_message = "The isolated runtime could not complete the request."


def classify_exception(exc: BaseException) -> BackendError:
    """Map common runtime failures to safe structured exceptions."""

    if isinstance(exc, BackendError):
        return exc
    runtime_code = getattr(exc, "code", None)
    if isinstance(runtime_code, str) and runtime_code.startswith("runtime_"):
        error = RuntimeExecutionError(
            str(getattr(exc, "message", None) or str(exc)),
            details=dict(getattr(exc, "details", {}) or {}),
            cause=exc,
        )
        # Preserve the precise protocol/supervisor code while keeping a safe
        # HTTP status for the API and durable Run error record.
        error.code = runtime_code
        if "timeout" in runtime_code:
            error.status_code = 504
        elif "cancel" in runtime_code:
            error.status_code = 409
        elif "resource" in runtime_code or "busy" in runtime_code:
            error.status_code = 409
        else:
            error.status_code = 503
        return error
    text = str(exc).lower()
    if "out of memory" in text or "cuda error" in text and "memory" in text:
        return CUDAOutOfMemoryError(cause=exc)
    if "cuda" in text and ("not available" in text or "no cuda" in text):
        return CUDAUnavailableError(cause=exc)
    if "diffusers" in text and ("version" in text or "modularpipeline" in text):
        return IncompatibleDiffusersError(cause=exc)
    if "download" in text or "hugging face" in text or "huggingface" in text:
        return ModelDownloadError(cause=exc)
    return GenerationError(cause=exc)


__all__ = [
    "BackendError",
    "CUDAUnavailableError",
    "CUDAOutOfMemoryError",
    "ModelDownloadError",
    "ModelLoadError",
    "ModelReloadRequiredError",
    "SettingsChangeBlockedError",
    "IncompatibleDiffusersError",
    "CorruptModelError",
    "EngineNotFoundError",
    "ModelInstallationNotFoundError",
    "RuntimeProfileNotFoundError",
    "LabComparisonNotFoundError",
    "LabComparisonItemNotFoundError",
    "RuntimeInstanceNotFoundError",
    "CatalogConflictError",
    "ComparisonNotControlledError",
    "InvalidRequestError",
    "JobNotFoundError",
    "JobCancellationError",
    "QueueClosedError",
    "QueueBusyError",
    "PersistenceUnavailableError",
    "ProjectNotFoundError",
    "CompositionVersionNotFoundError",
    "RunNotFoundError",
    "ArtifactNotFoundError",
    "ArtifactIntegrityError",
    "RunStateConflictError",
    "UnsupportedTaskTypeError",
    "UnsupportedTaskFieldsError",
    "UnsupportedCapabilityError",
    "HistoryNotFoundError",
    "OutputWriteError",
    "GenerationError",
    "RuntimeExecutionError",
    "classify_exception",
]
