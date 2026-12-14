"""Offline checks for the optional external-audio Flash pipeline."""
import hashlib
import numpy as np
import pytest

from scripts.music_production.flash_external_assets import sha256
from scripts.music_production.flash_external_contract import (
    FPS, HOP, RATE, music_cursor, reference_text, select_audio,
    validate_codes, validate_duration, validate_latent,
)


def test_reference_chooses_loudest_aligned_window():
    pcm = np.zeros((RATE * 4, 2), dtype=np.float32)
    pcm[RATE:RATE * 2] = 0.4
    selected, start = select_audio(pcm, "reference", 1)
    assert start == FPS
    assert selected.shape == (RATE, 2)
    assert np.allclose(selected, 0.4)


def test_continuation_uses_even_frame_boundary_without_mutation():
    pcm = np.ones((51 * HOP + 11, 2), dtype=np.float32) * 0.2
    result, start = select_audio(pcm, "continue", None)
    assert start == 0
    assert len(result) == 50 * HOP
    assert len(pcm) == 51 * HOP + 11
    np.testing.assert_array_equal(result, pcm[:len(result)])


@pytest.mark.parametrize("bad", [np.array([-1]), np.array([32768]), np.array([1.5]), np.array([[1]])])
def test_reject_invalid_codes(bad):
    with pytest.raises(ValueError):
        validate_codes(bad, 1)


def test_validate_latent_requires_exact_frames_and_finite():
    z = np.zeros((50, 128), dtype=np.float64)
    assert validate_latent(z, 50).dtype == np.float32
    with pytest.raises(ValueError):
        validate_latent(z, 51)
    z[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_latent(z, 50)


def test_music_cursor_keeps_raw_and_vocab_ids_separate():
    state = {"plan": "<think>plan</think>", "condition": {"caption": "test"},
             "stage": "plan", "lm_complete": True, "ids": [999]}
    cursor = music_cursor(state, [8, 9], np.array([0, 17, 32767]), 200000, 232767)
    assert cursor["stage"] == "music"
    assert cursor["prefix"] == [8, 9]
    assert cursor["ids"] == [200000, 200017, 232767]
    assert cursor["music_tokens"] == [0, 17, 32767]
    assert "lm_complete" not in cursor
    assert state["lm_complete"] is True
    assert state["ids"] == [999]
    assert reference_text(np.array([0, 17, 32767])) == "<|00000|><|00017|><|32767|>"


def test_duration_has_room_for_new_music():
    validate_duration(15, 250)
    for duration in [14.99, float("nan"), 601]:
        with pytest.raises(ValueError):
            validate_duration(duration, 250)


def test_digest_works_on_python310(tmp_path):
    file = tmp_path / "asset"
    file.write_bytes(b"abc")
    assert sha256(file) == hashlib.sha256(b"abc").hexdigest()
