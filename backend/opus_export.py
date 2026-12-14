"""Shared lightweight, non-destructive listening-copy export."""
from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

OPUS_BITRATE = "64k"


class OpusExportError(RuntimeError):
    """The WAV master remains valid even if its listening copy fails."""


def _ffmpeg(executable: str, *args: str) -> None:
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-loglevel", "error", "-nostdin", *args],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=180, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OpusExportError(f"FFmpeg could not run: {exc}") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-1500:]
        raise OpusExportError(f"FFmpeg exited {result.returncode}: {detail}")


def _verify(executable: str, path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise OpusExportError("Opus output is missing or is not a regular file")
    with path.open("rb") as stream:
        header = stream.read(64)
    if not header.startswith(b"OggS") or b"OpusHead" not in header:
        raise OpusExportError("Output is not an Ogg Opus stream")
    _ffmpeg(executable, "-xerror", "-i", str(path), "-map", "0:a:0", "-f", "null", "-")


def export_opus(source: Path) -> Path:
    """Create/verify the sibling .opus with libopus 64k VBR, never modify WAV.

    FFmpeg/libopus is an optional system dependency for managed history.
    Existing copies are validated and not replaced. A failed conversion leaves
    no partially written final .opus file.
    """
    source = Path(source).absolute()
    if source.suffix.lower() != ".wav" or not source.is_file() or source.is_symlink():
        raise OpusExportError("Opus export requires a regular WAV master")
    destination = source.with_suffix(".opus")
    executable = shutil.which("ffmpeg")
    if not executable:
        raise OpusExportError("FFmpeg with libopus was not found on PATH")
    temporary = destination.with_name(f".{destination.stem}-{uuid.uuid4().hex}.opus")
    try:
        if destination.exists() or destination.is_symlink():
            _verify(executable, destination)
            return destination
        _ffmpeg(
            executable, "-n", "-i", str(source), "-map", "0:a:0",
            "-c:a", "libopus", "-b:a", OPUS_BITRATE, "-vbr", "on",
            "-compression_level", "10", "-application", "audio", str(temporary),
        )
        _verify(executable, temporary)
        if destination.exists() or destination.is_symlink():
            _verify(executable, destination)
        else:
            os.replace(temporary, destination)
        return destination
    except OSError as exc:
        raise OpusExportError(f"Opus output could not be saved: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
