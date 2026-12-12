"""Typed public tasks for ACE Music v1 Flash.

Bounds mirror the official service's own validation (``acemusic/options.py``
of release v0.1.0) so a request 74 accepts is one the service accepts:
caption required, caption + lyrics <= 4096 characters, duration <= 600 s,
BPM <= 300, DiT steps 1-100, guidance 1-20 and the per-stage sampling ranges.
Fields that are left ``None`` are omitted from the HTTP request so the
service applies its evaluated defaults.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TEXT_CHARS = 4096
MAX_DURATION_SECONDS = 600.0
MIN_DURATION_SECONDS = 5.0
MAX_SEED = 2**32 - 1
SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _seed(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("seed must be an integer or null")
    if not 0 <= value <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
    return value


class FlashSampling(BaseModel):
    """Language-model sampling of the music stage (official ranges)."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.05, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    top_p: float | None = Field(default=None, ge=0.01, le=1.0)
    penalty: float | None = Field(default=None, ge=1.0, le=2.0)

    def request_value(self) -> dict[str, Any] | None:
        values = {key: value for key, value in self.model_dump().items() if value is not None}
        return {"music": values} if values else None


class FlashGenerateTask(BaseModel):
    """Description (+ optional lyrics or ABC score) to a full song."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    caption: str
    lyrics: str = ""
    instrumental: bool = False
    duration: float | None = Field(
        default=None,
        ge=MIN_DURATION_SECONDS,
        le=MAX_DURATION_SECONDS,
        validation_alias=AliasChoices("duration", "duration_seconds"),
    )
    seed: int | None = None
    # Official default: write an ABC score (melody + chords) before the music.
    abc: bool = True
    score: str | None = None
    bpm: float | None = Field(default=None, ge=30, le=300)
    keyscale: str | None = Field(default=None, max_length=32)
    # Beats per bar, as the plan writes it ("3", "4", ...); "3/4" is accepted.
    timesignature: str | None = Field(default=None, pattern=r"^(?:[1-9]|1[0-2])$")
    streaming: bool = True
    steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=1.0, le=20.0)
    sampling: FlashSampling | None = None
    # Legacy Studio field.  A preview is a short normal song; it is recorded.
    type: Literal["full", "preview"] = "full"

    @field_validator("caption", "lyrics", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _seed_field(cls, value: Any) -> int | None:
        return _seed(value)

    @field_validator("timesignature", mode="before")
    @classmethod
    def _metre(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        text = str(value).strip()
        return text.split("/", 1)[0].strip()

    @field_validator("keyscale", "score", mode="before")
    @classmethod
    def _optional(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return value if value.strip() else None

    @model_validator(mode="after")
    def _check(self) -> "FlashGenerateTask":
        if not self.caption.strip():
            raise ValueError("caption is required")
        lyrics = "" if self.instrumental else self.lyrics
        if len(self.caption.strip()) + len(lyrics.strip()) > MAX_TEXT_CHARS:
            raise ValueError(f"caption and lyrics together must fit {MAX_TEXT_CHARS} characters")
        if self.score is not None:
            if len(self.score) > 60_000:
                raise ValueError("score is too long")
            if not re.search(r"^K:", self.score, re.M):
                raise ValueError("score must be ABC notation with a K: header")
        return self

    def service_request(self) -> dict[str, Any]:
        """The exact JSON body for ``POST /api/sessions``."""
        body: dict[str, Any] = {
            "caption": self.caption,
            "lyrics": "" if self.instrumental else self.lyrics,
            "abc": bool(self.abc or self.score),
            "streaming": self.streaming,
            "batch": 1,
            "concurrency": 1,
        }
        optional = {
            "duration": self.duration,
            "seed": self.seed,
            "score": self.score,
            "bpm": self.bpm,
            "keyscale": self.keyscale,
            "timesignature": self.timesignature,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
        }
        body.update({key: value for key, value in optional.items() if value is not None})
        sampling = self.sampling.request_value() if self.sampling else None
        if sampling:
            body["sampling"] = sampling
        return body


class FlashRetakeTask(BaseModel):
    """Keep the opening of a managed Flash take and write the rest again.

    ``source_artifact_id`` names a managed WAV produced by a Flash run; the
    control plane resolves the official song id from that run's record.  The
    service rounds the cut down to a whole 80 ms music token.
    """

    model_config = ConfigDict(extra="forbid")

    source_artifact_id: str
    keep_seconds: float = Field(gt=0, le=MAX_DURATION_SECONDS)
    seed: int | None = None
    # Server-resolved; a caller-supplied value is ignored and replaced.
    source_session_id: str | None = None

    @field_validator("source_artifact_id", mode="before")
    @classmethod
    def _artifact(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip() or any(ch in value for ch in "/\\") or ".." in value:
            raise ValueError("source_artifact_id must identify a managed artifact")
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _seed_field(cls, value: Any) -> int | None:
        return _seed(value)

    @field_validator("source_session_id")
    @classmethod
    def _session(cls, value: str | None) -> str | None:
        if value is not None and not SESSION_ID_PATTERN.fullmatch(value):
            raise ValueError("source_session_id must be an official 32-hex song id")
        return value


__all__ = [
    "FlashGenerateTask",
    "FlashRetakeTask",
    "FlashSampling",
    "MAX_SEED",
    "MAX_DURATION_SECONDS",
    "MIN_DURATION_SECONDS",
    "SESSION_ID_PATTERN",
]
