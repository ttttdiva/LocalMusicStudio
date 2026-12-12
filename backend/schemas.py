"""Typed API/domain schemas and input validation.

Prompt strings are intentionally *not* stripped or normalized.  Whitespace is
part of the model input and therefore part of reproducibility.  Validators
only use ``str.strip()`` to decide whether a value is empty and return the
original value unchanged.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import DEFAULT_DURATION, MAX_DURATION, MIN_DURATION, MODEL_ID, MODEL_REVISION, PREVIEW_DURATION, ModelSource
from .engine_contracts import ArtifactRecord, ProvenanceRecord, RunRecord


class MemoryMode(str, Enum):
    AUTO = "auto"
    FULL = "full"
    # ``FULL_GPU`` is retained as a Python-level alias for callers that used
    # the UI label; the wire value is the concise contract value ``full``.
    FULL_GPU = "full"
    CPU_OFFLOAD = "cpu_offload"
    AGGRESSIVE = "aggressive"

    @classmethod
    def _missing_(cls, value: object):
        if value == "full_gpu":
            return cls.FULL
        if value == "aggressive_low_vram":
            return cls.AGGRESSIVE
        return None


class ModelState(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    LOADING = "loading"
    READY = "ready"
    GENERATING = "generating"
    UNLOADING = "unloading"
    ERROR = "error"


class JobStatus(str, Enum):
    QUEUED = "queued"
    LOADING = "loading"
    GENERATING = "generating"
    DECODING = "decoding"
    SAVING = "saving"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    FULL = "full"
    PREVIEW = "preview"


INLINE_SECTION_TAG_RE = re.compile(r"^\s*\[[^\]]+\]\s+\S")
SUPPORTED_SECTION_TAGS = (
    "Intro",
    "Verse",
    "Pre-Chorus",
    "Chorus",
    "Post-Chorus",
    "Bridge",
    "Instrumental",
    "Solo",
    "Outro",
)

CUDA_DEVICE_RE = re.compile(r"^cuda(?::([0-9]+))?$")
SUPPORTED_DTYPES = ("bfloat16", "float16")

# JavaScript clients use Number for seeds; keep the API/history integer within
# the exact JSON-safe range rather than accepting values that silently round
# in the browser.
MAX_SAFE_SEED = 2**53 - 1


class LyricsIssue(BaseModel):
    line_number: int
    line: str
    message: str = (
        "A section tag and lyrics appear on the same line. "
        "Put the lyrics on the following line so they are not silently lost."
    )
    suggested: str | None = None


class LyricsValidationError(ValueError):
    """Raised when lyrics cannot be sent safely to the model."""

    def __init__(self, message: str, issues: list[LyricsIssue] | None = None):
        super().__init__(message)
        self.issues = issues or []


def scan_inline_section_tags(lyrics: str) -> list[LyricsIssue]:
    """Return section-tag/lyrics-on-one-line issues without mutating input."""

    if not isinstance(lyrics, str):
        return []
    issues: list[LyricsIssue] = []
    for number, line in enumerate(lyrics.splitlines(), start=1):
        if INLINE_SECTION_TAG_RE.match(line):
            match = re.match(r"^(\s*)\[([^\]]+)\](\s+)(\S.*)$", line)
            suggested = None
            if match:
                indent, tag, _space, text = match.groups()
                suggested = f"{indent}[{tag}]\n{indent}{text}"
            issues.append(LyricsIssue(line_number=number, line=line, suggested=suggested))
    return issues


def validate_lyrics(lyrics: str, *, allow_empty: bool = False) -> None:
    """Validate lyrics while preserving exact user-entered bytes.

    ``allow_empty`` is useful for internal diagnostics only.  The generation
    API leaves it false because the official open-weight contract requires a
    non-empty lyrics string (instrumental requests should send explicit
    ``[Intro]\\n(instrumental)`` lyrics).
    """

    if not isinstance(lyrics, str):
        raise LyricsValidationError("Lyrics must be a string")
    if not allow_empty and not lyrics.strip():
        raise LyricsValidationError("Lyrics must not be empty")
    issues = scan_inline_section_tags(lyrics)
    if issues:
        raise LyricsValidationError("Section tags must be on their own line", issues)


def validate_duration(value: float | int) -> float:
    try:
        duration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be a number") from exc
    if not math.isfinite(duration):
        raise ValueError("duration must be finite")
    if duration < MIN_DURATION or duration > MAX_DURATION:
        raise ValueError(f"duration must be between {MIN_DURATION:g} and {MAX_DURATION:g} seconds")
    return duration


def validate_seed(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer")
    if value < 0 or value > MAX_SAFE_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SAFE_SEED}")
    return value


def validate_cuda_device(value: str) -> str:
    """Require an explicit CUDA device (``cuda`` or ``cuda:N``)."""

    if not isinstance(value, str) or CUDA_DEVICE_RE.fullmatch(value) is None:
        raise ValueError("device must be 'cuda' or 'cuda:N'")
    return value


def validate_dtype(value: str) -> str:
    if not isinstance(value, str) or value not in SUPPORTED_DTYPES:
        raise ValueError("dtype must be bfloat16 or float16")
    return value


class GenerateRequest(BaseModel):
    """Request accepted by the generation queue.

    Aliases are kept for clients that call the operation ``prompt`` or
    ``max_duration``; the canonical response always uses ``caption`` and
    ``duration``.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    caption: str = Field(..., description="Caption passed verbatim to Diffusers")
    lyrics: str = Field(..., description="Lyrics passed verbatim to Diffusers")
    duration: float = Field(DEFAULT_DURATION, ge=MIN_DURATION, le=MAX_DURATION)
    seed: int | None = Field(default=None)
    memory_mode: MemoryMode | None = None
    instrumental: bool = False
    type: JobType = JobType.FULL

    @field_validator("caption", "lyrics", mode="before")
    @classmethod
    def preserve_and_check_text(cls, value: Any) -> Any:
        # Do not return value.strip(): whitespace and line endings affect
        # generation reproducibility.
        if not isinstance(value, str):
            raise ValueError("must be a string")
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("lyrics")
    @classmethod
    def reject_unsafe_lyrics(cls, value: str) -> str:
        issues = scan_inline_section_tags(value)
        if issues:
            raise ValueError("section tag and lyrics must be on separate lines")
        return value

    @field_validator("duration", mode="before")
    @classmethod
    def check_duration(cls, value: Any) -> float:
        return validate_duration(value)

    @field_validator("seed", mode="before")
    @classmethod
    def check_seed(cls, value: Any) -> int | None:
        return validate_seed(value)

    @model_validator(mode="after")
    def preview_is_ten_seconds(self) -> "GenerateRequest":
        # A preview endpoint sets the duration explicitly.  Rejecting a
        # mismatched `type=preview` avoids pretending that a long request was a
        # preview; no input text is changed here.
        if self.type is JobType.PREVIEW and self.duration != PREVIEW_DURATION:
            raise ValueError("preview jobs must use a 10 second duration")
        return self


class ModelLoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    model_id: str | None = None
    model_source: ModelSource | None = None
    local_path: str | None = None
    hf_cache_path: str | None = None
    device: str | None = None
    dtype: Literal["bfloat16", "float16"] | None = None
    memory_mode: MemoryMode | None = None

    @field_validator("model_id", mode="before")
    @classmethod
    def validate_model_id(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("model_id must be a non-empty string")
        return value

    @field_validator("local_path", "hf_cache_path", mode="before")
    @classmethod
    def preserve_paths(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, str):
            raise ValueError("path must be a string")
        return value

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str | None) -> str | None:
        return validate_cuda_device(value) if value is not None else None

    @field_validator("dtype")
    @classmethod
    def validate_dtype_field(cls, value: str | None) -> str | None:
        return validate_dtype(value) if value is not None else None


class JobEvent(BaseModel):
    job_id: str
    status: JobStatus
    phase: str
    elapsed_seconds: float
    message: str | None = None
    created_at: str


class JobResponse(BaseModel):
    id: str
    status: JobStatus
    request: GenerateRequest
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_seconds: float | None = None
    history_id: str | None = None
    error: "ErrorResponse | None" = None


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class AudioMetadata(BaseModel):
    sample_rate: int
    channels: int
    subtype: str = "PCM_16"
    bit_depth: int = 16
    duration: float
    frames: int


class HistoryMetadata(BaseModel):
    schema_version: int = 1
    id: str
    created_at: str
    model: str = MODEL_ID
    model_revision: str | None = MODEL_REVISION
    backend: str = "diffusers"
    caption: str
    lyrics: str
    instrumental: bool = False
    caption_sha256: str
    lyrics_sha256: str
    seed: int
    requested_duration: float
    actual_duration: float
    sample_rate: int
    channels: int
    subtype: str = "PCM_16"
    bit_depth: int = 16
    frames: int | None = None
    memory_mode: str
    dtype: str
    requested_memory_mode: str = "auto"
    gpu: str | None = None
    torch_version: str | None = None
    diffusers_version_or_commit: str | None = None
    generation_seconds: float
    type: JobType = JobType.FULL
    audio_path: str | None = None
    run: RunRecord | None = None
    artifacts: list[ArtifactRecord] = Field(default_factory=list)
    provenance: ProvenanceRecord | None = None


class SettingsResponse(BaseModel):
    model_id: str
    model_path: str
    model_source: str = ModelSource.LOCAL.value
    hf_cache_path: str | None = None
    output_dir: str
    log_dir: str
    frontend_dist: str | None = None
    history_retention: str = "keep_all"
    restart_required: bool = False
    model_reload_required: bool = False
    changed_fields: list[str] = Field(default_factory=list)
    restart_required_fields: list[str] = Field(default_factory=list)
    model_reload_required_fields: list[str] = Field(default_factory=list)
    device: str
    dtype: str
    memory_mode: str
    host: str
    port: int


__all__ = [
    "MemoryMode",
    "ModelSource",
    "ModelState",
    "JobStatus",
    "JobType",
    "LyricsIssue",
    "LyricsValidationError",
    "scan_inline_section_tags",
    "validate_lyrics",
    "validate_duration",
    "validate_seed",
    "validate_cuda_device",
    "validate_dtype",
    "CUDA_DEVICE_RE",
    "SUPPORTED_DTYPES",
    "MAX_SAFE_SEED",
    "GenerateRequest",
    "ModelLoadRequest",
    "JobEvent",
    "JobResponse",
    "ErrorResponse",
    "AudioMetadata",
    "HistoryMetadata",
    "SettingsResponse",
    "SUPPORTED_SECTION_TAGS",
]
