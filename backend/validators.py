"""Public validation helpers kept separate from HTTP schemas."""

from __future__ import annotations

import random

from .schemas import (
    INLINE_SECTION_TAG_RE,
    MAX_SAFE_SEED,
    LyricsIssue,
    LyricsValidationError,
    scan_inline_section_tags,
    validate_duration,
    validate_lyrics,
    validate_seed,
)


def duration_to_samples(duration: float | int, sample_rate: int) -> int:
    """Convert seconds to a sample count without changing requested duration."""

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return int(round(validate_duration(duration) * sample_rate))


seconds_to_samples = duration_to_samples


def resolve_seed(seed: int | None, *, rng: random.Random | None = None) -> int:
    """Return a valid deterministic seed, generating one only when omitted."""

    value = validate_seed(seed)
    if value is not None:
        return value
    source = rng or random.SystemRandom()
    return int(source.randint(0, MAX_SAFE_SEED))


__all__ = [
    "INLINE_SECTION_TAG_RE",
    "LyricsIssue",
    "LyricsValidationError",
    "scan_inline_section_tags",
    "validate_lyrics",
    "validate_duration",
    "validate_seed",
    "duration_to_samples",
    "seconds_to_samples",
    "resolve_seed",
]
