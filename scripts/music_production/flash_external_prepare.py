"""Encode external audio in the existing, pinned YuE2 environment.

Run through flash_external.py, not the normal service. No inference weights are
loaded into the control plane or the official Flash HTTP runtime.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from flash_external_assets import (
    ASSETS, LATENT_REV, LATENT_WEIGHT, TOKENIZER_REV, TOKENIZER_WEIGHT,
    verify_asset_group, verify_vae,
)
from flash_external_contract import (
    FPS, HOP, RATE, reference_text, select_audio, validate_codes, validate_latent,
)


def decode(source: Path, output: Path, limit: float):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for audio decoding")
    subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
         "-i", str(source), "-map", "0:a:0", "-vn", "-t", str(limit),
         "-ar", str(RATE), "-ac", "2", "-c:a", "pcm_f32le", str(output)],
        check=True, timeout=180,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("reference", "continue"))
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    import math
    if args.seconds is not None and (not math.isfinite(args.seconds) or not 1 <= args.seconds <= 600):
        raise ValueError("invalid selected duration")
    if not math.isfinite(args.gain_db) or not -24 <= args.gain_db <= 0:
        raise ValueError("latent gain must be in -24..0 dB")
    source = args.audio.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    scratch = out / "decoded.wav"
    try:
        import numpy as np
        import soundfile as sf
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the managed YuE2 environment")
        # Never let inference silently fetch code or model assets.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_MODULES_CACHE"] = str(ASSETS / "hf-modules")
        inference = verify_asset_group("inference")
        tokenizer_dir = verify_asset_group("tokenizer", hashes=True)
        latent_dir = verify_asset_group("latent", hashes=True) if args.mode == "continue" else None
        vae = verify_vae(args.vae) if latent_dir is not None else None
        limit = args.seconds + 0.08 if args.mode == "continue" and args.seconds else 601.0
        decode(source, scratch, limit)
        pcm, sr = sf.read(scratch, dtype="float32", always_2d=True)
        if sr != RATE:
            raise RuntimeError("decoded audio clock mismatch")
        if limit == 601.0 and len(pcm) > 600 * RATE:
            raise ValueError("source is longer than 600 seconds; trim the input first")
        pcm, start = select_audio(pcm, args.mode, args.seconds)
        frames = len(pcm) // HOP
        waveform = torch.from_numpy(pcm.T.copy())
        sys.path.insert(0, str(inference))
        from wannabe_tokenizer import WannabeTokenizer
        print(f"Encoding {frames} frames to music codes", flush=True)
        tokenizer = WannabeTokenizer(tokenizer_dir / TOKENIZER_WEIGHT, device=args.device)
        if tokenizer.offset != 0:
            raise ValueError("Flash codec must have no frame offset")
        codes = validate_codes(tokenizer.tokenize(waveform, batch_windows=1), frames)
        del tokenizer
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        np.save(out / "codes.npy", codes, allow_pickle=False)
        (out / "reference.txt").write_text(reference_text(codes), encoding="utf-8")
        if latent_dir is not None:
            # Source is already 48 kHz stereo. The reviewed pinned translator
            # is invoked against the verified local YuE2 VAE, never a Hub ID.
            spec = importlib.util.spec_from_file_location("flash_community_encoder", latent_dir / "flash_encode.py")
            if spec is None or spec.loader is None:
                raise RuntimeError("translator source unavailable")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print(f"Encoding {frames} frames to Flash latents", flush=True)
            wave = waveform[None] * (10 ** (args.gain_db / 20))
            yue = module.yue2_latent(wave, str(vae), args.device)
            latent = validate_latent(
                module.translate(yue, str(latent_dir / LATENT_WEIGHT), args.device).numpy(), frames)
            np.save(out / "latent.npy", latent, allow_pickle=False)
            np.save(out / "pcm.npy", pcm, allow_pickle=False)
        meta = {
            "schema": 1, "mode": args.mode, "source": str(source),
            "start_frame": start, "frames": frames, "seconds": frames / FPS,
            "sample_rate": RATE, "tokenizer_revision": TOKENIZER_REV,
            "latent_revision": LATENT_REV if latent_dir is not None else None,
            "latent_gain_db": args.gain_db,
        }
        (out / "prepared.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    finally:
        scratch.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
