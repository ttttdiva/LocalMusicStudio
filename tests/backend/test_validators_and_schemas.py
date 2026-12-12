from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.schemas import (
    GenerateRequest,
    JobType,
    LyricsValidationError,
    MAX_SAFE_SEED,
    MemoryMode,
    ModelLoadRequest,
    scan_inline_section_tags,
    validate_duration,
    validate_lyrics,
    validate_seed,
)
from backend.validators import duration_to_samples, resolve_seed


def test_prompt_whitespace_is_preserved_and_instrumental_flag_is_explicit() -> None:
    caption = "  bright track  \n"
    lyrics = "\n[Intro]\n(instrumental)\n"
    request = GenerateRequest(caption=caption, lyrics=lyrics, instrumental=True, seed=7, duration=10)
    assert request.caption == caption
    assert request.lyrics == lyrics
    assert request.instrumental is True
    assert request.type is JobType.FULL


def test_inline_section_tag_is_rejected_without_mutating_text() -> None:
    issues = scan_inline_section_tags("[Verse] Walking down the street")
    assert len(issues) == 1
    assert issues[0].line_number == 1
    assert issues[0].suggested == "[Verse]\nWalking down the street"
    with pytest.raises(LyricsValidationError):
        validate_lyrics("[Verse] Walking down the street")
    with pytest.raises(ValidationError):
        GenerateRequest(caption="caption", lyrics="[Verse] Walking down the street", duration=10)


@pytest.mark.parametrize("value", [9.99, 300.01, 0, float("nan"), float("inf")])
def test_duration_bounds(value: float) -> None:
    with pytest.raises(ValueError):
        validate_duration(value)
    with pytest.raises(ValidationError):
        GenerateRequest(caption="c", lyrics="words", duration=value)


def test_duration_conversion_and_seed_handling() -> None:
    assert duration_to_samples(10, 44_100) == 441_000
    assert validate_seed(0) == 0
    assert validate_seed(MAX_SAFE_SEED) == MAX_SAFE_SEED
    assert resolve_seed(12) == 12
    assert 0 <= resolve_seed(None) <= MAX_SAFE_SEED
    with pytest.raises(ValueError):
        validate_seed(True)
    with pytest.raises(ValueError):
        validate_seed(-1)
    with pytest.raises(ValueError):
        validate_seed(MAX_SAFE_SEED + 1)
    with pytest.raises(ValidationError):
        GenerateRequest(caption="c", lyrics="words", duration=10, seed=MAX_SAFE_SEED + 1)


def test_preview_requires_ten_seconds_and_memory_mode_aliases() -> None:
    preview = GenerateRequest(caption="c", lyrics="words", type="preview", duration=10)
    assert preview.type is JobType.PREVIEW
    assert MemoryMode("full_gpu") is MemoryMode.FULL
    with pytest.raises(ValidationError):
        GenerateRequest(caption="c", lyrics="words", type="preview", duration=30)


@pytest.mark.parametrize("device", ["cpu", "cuda:-1", "cuda:gpu", "CUDA", " cuda", "cuda:1 "])
def test_model_load_rejects_non_cuda_device(device: str) -> None:
    with pytest.raises(ValidationError):
        ModelLoadRequest(device=device)


@pytest.mark.parametrize("dtype", ["float32", "fp16", "torch.float16", "", "BF16"])
def test_model_load_rejects_unsupported_dtype(dtype: str) -> None:
    with pytest.raises(ValidationError):
        ModelLoadRequest(dtype=dtype)


def test_model_load_accepts_cuda_indices_and_supported_dtypes() -> None:
    assert ModelLoadRequest(device="cuda:1", dtype="float16").device == "cuda:1"
