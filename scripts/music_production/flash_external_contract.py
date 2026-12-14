"""Array and cursor contracts for opt-in external audio generation.

The community audio encoder produces raw codec codes, not LM vocabulary IDs.
Flash's timeline uses 25 frames/s, stereo 48 kHz PCM and 128 latent channels.
"""
from __future__ import annotations

import math
import numpy as np

RATE = 48000
FPS = 25
HOP = RATE // FPS
CHANNELS = 128
VOCAB = 32768
MAX_SECONDS = 600


def select_audio(pcm, mode, seconds):
    """Select a frame-aligned prefix or loudest reference; do not alter the source."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or not np.isfinite(pcm).all():
        raise ValueError("expected finite stereo PCM at 48 kHz")
    total = len(pcm) // HOP
    if total < FPS:
        raise ValueError("source must contain at least one second")
    if seconds is not None and (not math.isfinite(seconds) or not 1 <= seconds <= MAX_SECONDS):
        raise ValueError("seconds must be between 1 and 600")
    if mode == "continue":
        if seconds is None and total > (MAX_SECONDS - 5) * FPS:
            raise ValueError("source exceeds the continuation limit; specify --seconds")
        n = min(total, int(seconds * FPS) if seconds is not None else total)
        n = n // 2 * 2  # official retake boundary (80 ms)
        if n < 2 or n > (MAX_SECONDS - 5) * FPS:
            raise ValueError("prefix must leave at least five seconds for generation")
        start = 0
    elif mode == "reference":
        n = min(total, int((seconds if seconds is not None else 40) * FPS))
        if n > 40 * FPS:
            raise ValueError("reference is limited to 40 seconds")
        frame_power = np.mean(pcm[:total * HOP].reshape(total, HOP, 2) ** 2,
                              axis=(1, 2), dtype=np.float64)
        cumulative = np.concatenate(([0.0], np.cumsum(frame_power)))
        start = int(np.argmax(cumulative[n:] - cumulative[:-n]))
    else:
        raise ValueError("unknown mode")
    return np.ascontiguousarray(pcm[start * HOP:(start + n) * HOP]), start


def validate_codes(codes, frames):
    codes = np.asarray(codes)
    if codes.ndim != 1 or len(codes) != frames or codes.dtype.kind not in "iu":
        raise ValueError(f"expected exactly {frames} integer codec codes, got {codes.shape}")
    if np.any(codes < 0) or np.any(codes >= VOCAB):
        raise ValueError("raw codec codes must be in 0..32767")
    return codes.astype(np.int32, copy=False)


def validate_latent(latent, frames):
    latent = np.asarray(latent)
    if latent.shape != (frames, CHANNELS) or latent.dtype.kind != "f" or not np.isfinite(latent).all():
        raise ValueError(f"invalid Flash latent shape/type/values: {latent.shape}")
    return np.ascontiguousarray(latent, dtype=np.float32)


def reference_text(codes):
    codes = validate_codes(codes, len(codes))
    return "".join(f"<|{int(code):05d}|>" for code in codes)


def music_cursor(plan_state, prefix_ids, codes, first, last):
    """Build the same resumable state shape as official Session.fork."""
    if last - first + 1 != VOCAB or not plan_state.get("condition") or not plan_state.get("plan"):
        raise ValueError("incompatible Flash tokenizer or incomplete plan")
    codes = validate_codes(codes, len(codes))
    state = dict(plan_state)
    state.pop("lm_complete", None)
    state.pop("attempt", None)
    state.update(stage="music", prefix=list(prefix_ids),
                 ids=[int(x) + first for x in codes],
                 music_tokens=codes.tolist(), music_id_range=[first, last])
    return state


def validate_duration(total, frames):
    if not math.isfinite(total) or not 5 <= total <= MAX_SECONDS:
        raise ValueError("duration must be in 5..600 seconds")
    if total * FPS - frames < 5 * FPS:
        raise ValueError("total duration must exceed retained audio by at least 5 seconds")
