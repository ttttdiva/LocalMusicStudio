"""Measure user-selected audio intervals and compare beat-aligned transcription events.

Read-only. Nothing here infers musical intent, taste, a stem, or a definitive score.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import butter, sosfilt

RATE = 44100


def decode(path: Path) -> np.ndarray:
    # Bound the input to local files and the first audio stream. Preserve the
    # decoded start as time zero even for videos with an offset or a long tail.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    audio = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-i", str(path.resolve(strict=True)), "-map", "0:a:0",
         "-ac", "2", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
        stdout=subprocess.PIPE, check=True, creationflags=flags,
    )
    return np.frombuffer(audio.stdout, dtype="<f4").reshape(-1, 2)


def db(samples):
    return float(10 * np.log10(np.mean(np.square(samples, dtype=np.float64)) + 1e-12))


def measure(samples, windows, beat_lab=None):
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Empty or non-finite audio")
    mid = samples.mean(axis=1)
    side = (samples[:, 0] - samples[:, 1]) / 2
    # Filter continuously, not from zero at the start of each region.
    def band(low, high):
        return sosfilt(butter(4, (low, high), btype="bandpass", fs=RATE, output="sos"), mid)

    low, high = band(35, 120), band(6000, 12000)
    results = []
    for start, end in windows:
        i, j = round(start * RATE), round(end * RATE)
        if not 0 <= i < j <= len(mid):
            raise ValueError(f"Out of audio range: {start}..{end}")
        s = slice(i, j)
        m, d = db(mid[s]), db(side[s])
        row = dict(start=start, end=end, rms_dbfs=round(db(samples[s]), 1),
                   low_dbfs=round(db(low[s]), 1), high_dbfs=round(db(high[s]), 1),
                   side_mid_db=round(d - m, 1) if min(d, m) > -119 else None)
        if beat_lab is not None:
            levels = {}
            for time, beat in beat_lab:
                if start <= time and time + .152 <= end:
                    a, b = round((time + .012) * RATE), round((time + .152) * RATE)
                    levels.setdefault(int(beat), []).append(db(low[a:b]))
            row["median_low_attack_by_beat"] = {
                k: round(float(np.median(v)), 1) for k, v in levels.items()
            }
        results.append(row)
    return {"seconds": round(len(mid) / RATE, 6), "windows": results}


def compare(beats, notes, passages, steps=4):
    """Compare onset positions, then pitch classes at shared positions only."""
    if len(beats) < 2 or not np.isfinite(beats).all() or np.any(np.diff(beats) <= 0):
        raise ValueError("Beat times must increase")
    if not np.isfinite(notes).all() or np.any(notes[:, 0] >= notes[:, 1]):
        raise ValueError("Invalid melody events")
    first = None
    result = []
    size = None
    for start, end, tonic in passages:
        left, right = (int(np.argmin(abs(beats - v))) for v in (start, end))
        if (not np.isfinite([start, end]).all() or not 0 <= tonic < 12 or right <= left or
                max(abs(beats[left] - start), abs(beats[right] - end)) > .025):
            raise ValueError("Use beat boundaries and a tonic pitch class in 0..11")
        grid = beats[left:right + 1]
        if size is not None and len(grid) != size:
            raise ValueError("Select the same number of beats in each passage")
        size = len(grid)
        region = notes[(notes[:, 0] >= grid[0]) & (notes[:, 0] < grid[-1])]
        cells = {}
        counts = [0] * 12
        for onset, _, pitch in region:
            pos = round(np.interp(onset, grid, np.arange(size)) * steps)
            degree = (int(pitch) - tonic) % 12
            if pos >= (size - 1) * steps or pos in cells:
                raise ValueError("Ambiguous onset grid. Choose more subdivisions or a monophonic part.")
            cells[pos] = degree
            counts[degree] += 1
        if first is None:
            first = cells
        shared = cells.keys() & first.keys()
        result.append(dict(start=start, end=end, tonic=tonic, beats=size-1, notes=len(cells),
                           onset_intersection=len(shared), onset_union=len(cells.keys() | first.keys()),
                           same_relative_pc=sum(cells[i] == first[i] for i in shared),
                           attacks_per_relative_pc=counts))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    w = cmd.add_parser("levels", help="RMS in seconds, e.g. 1.2:5 6:12")
    w.add_argument("media", type=Path)
    w.add_argument("regions", nargs="+")
    w.add_argument("--beat-lab", type=Path, help="Group low-band attacks by notated beat number")
    c = cmd.add_parser("compare", help="SheetSage2 folder and START:END:TONIC regions (C=0)")
    c.add_argument("folder", type=Path)
    c.add_argument("regions", nargs="+")
    c.add_argument("--steps", type=int, choices=range(1, 49), default=4)
    args = cli.parse_args()
    try:
        if args.command == "levels":
            grid = np.loadtxt(args.beat_lab, usecols=(0, 1), ndmin=2) if args.beat_lab else None
            windows = [[float(v) for v in r.split(":")] for r in args.regions]
            data = measure(decode(args.media), windows, grid)
        else:
            beats = np.loadtxt(args.folder / "beat.lab", usecols=0, ndmin=1)
            notes = np.loadtxt(args.folder / "melody_vocal.lab", usecols=(0, 1, 2), ndmin=2)
            passages = [(float(a), float(b), int(t)) for a, b, t in (r.split(":") for r in args.regions)]
            data = compare(beats, notes, passages, args.steps)
    except (OSError, ValueError, OverflowError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
