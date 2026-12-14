#!/usr/bin/env python3
"""Turn media into a tiny black MP4 for audio-focused video ingestion."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs" / "astra-input"
MONO_AUDIO_KBPS = 96
STEREO_AUDIO_KBPS = 160


def audio_stream(ffprobe, source):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=channels,sample_rate,codec_name,profile,bit_rate",
         "-of", "json", str(source)],
        check=True, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError("No audio stream found")
    if len(streams) > 1:
        print(f"  Note: using the first of {len(streams)} audio streams.")
    return streams[0]


def publish(temp_file, output_dir, stem):
    # Reserve a new filename without ever replacing an existing conversion.
    for number in range(1, 100000):
        suffix = "" if number == 1 else f"-{number}"
        target = output_dir / f"{stem}.astra{suffix}.mp4"
        try:
            with target.open("xb"):
                pass
        except FileExistsError:
            continue
        try:
            os.replace(temp_file, target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target
    raise RuntimeError("Too many output files with the same name")


def convert(source, output_dir, ffmpeg, ffprobe):
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Expected a media file, not a directory")
    stream = audio_stream(ffprobe, source)
    source_channels = int(stream.get("channels") or 2)
    channels = min(source_channels, 2)
    source_rate = int(stream.get("sample_rate") or 48000)
    rate = source_rate if source_rate in (44100, 48000) else 48000
    if source_channels > 2:
        print(f"  Note: downmixing {source_channels} channels to stereo.")
    if source_rate != rate:
        print(f"  Note: resampling {source_rate} Hz to {rate} Hz.")
    # Retain stereo and the original 44.1/48 kHz rate for music analysis.
    # Avoid another lossy encode when compatible AAC-LC is already compact.
    # Allow 5% overshoot because the encoder's bitrate target is approximate.
    target_kbps = MONO_AUDIO_KBPS if channels == 1 else STEREO_AUDIO_KBPS
    try:
        source_bps = int(stream.get("bit_rate") or 0)
    except (TypeError, ValueError):
        source_bps = 0
    if (stream.get("codec_name") == "aac" and stream.get("profile") == "LC"
            and source_channels == channels and source_rate == rate
            and 0 < source_bps <= target_kbps * 1050):
        audio_args = ["-c:a", "copy"]
        print(f"  Audio: AAC stream copy ({source_bps / 1000:.0f} kbps).")
    else:
        audio_args = ["-c:a", "aac", "-profile:a", "aac_low",
                      "-b:a", f"{target_kbps}k",
                      "-ar", str(rate), "-ac", str(channels)]
        print(f"  Audio: AAC-LC, {target_kbps} kbps target.")
    # The source video is discarded; the source audio is never modified.
    with tempfile.TemporaryDirectory(prefix=".astra-", dir=output_dir) as tmp:
        temp_file = Path(tmp) / "video.mp4"
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
             "-i", str(source), "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1",
             "-map", "1:v:0", "-map", "0:a:0", "-map_metadata", "-1",
             "-map_chapters", "-1", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "35", "-g", "60", "-pix_fmt", "yuv420p",
             *audio_args, "-shortest", "-movflags", "+faststart", str(temp_file)],
            check=True,
        )
        return publish(temp_file, output_dir, source.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Audio or video files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        parser.exit(1, "FFmpeg and FFprobe must be available on PATH.\n")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for source in args.inputs:
        print(f"Converting: {source}", flush=True)
        try:
            result = convert(source, out, ffmpeg, ffprobe)
            original_mb = source.stat().st_size / 1_000_000
            output_mb = result.stat().st_size / 1_000_000
            print(f"  OK: {result} ({original_mb:.2f} MB -> {output_mb:.2f} MB)",
                  flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"  ERROR: {source}: {exc}", file=sys.stderr, flush=True)
            failed += 1
    print(f"Completed: {len(args.inputs) - failed}/{len(args.inputs)}; output: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
