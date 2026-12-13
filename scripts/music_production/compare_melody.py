"""Compare a cover's re-transcribed vocal melody with the original's (SheetSage2 outputs).

Notes are mapped to each song's own beat grid (beat.lab from SheetSage2), so small tempo
differences and a shorter/longer intro do not break the alignment. Both melodies are
rasterized at 4 steps per beat, the best global offset in whole steps (+-12 beats) is
searched, and then:
  pc_agreement       share of steps, where both sing, with the same pitch class
  vocal_recall       share of the original's sung steps where the cover also sings
  vocal_extra        share of the cover's sung steps where the original does not sing
  bars_matching      4-beat bars (with >=2 shared sung steps) whose pc agreement >= 0.6
  octave_offset      median (cover - original) pitch over agreeing steps, in semitones
  tempo_bpm          median tempo of each beat grid

    python compare_melody.py ORIGINAL_DIR COVER_DIR [--limit-seconds N] [--json OUT]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SPB = 4  # steps per beat


def load_notes(folder: Path, part="vocal"):
    notes = []
    for line in (folder / f"melody_{part}.lab").read_text(encoding="utf-8").splitlines():
        if line.strip():
            s, e, p = line.split("\t")[:3]
            notes.append((float(s), float(e), int(p)))
    return notes


def load_beats(folder: Path):
    times = [float(l.split("\t")[0]) for l in (folder / "beat.lab").read_text(encoding="utf-8").splitlines() if l.strip()]
    beats = np.asarray(times)
    if len(beats) < 2 or not np.isfinite(beats).all() or np.any(np.diff(beats) <= 0):
        raise ValueError("beat grid must have at least two strictly increasing finite times")
    return beats


def to_beats(t, beats):
    # linear inside the grid, extrapolated with the edge periods outside it
    if t <= beats[0]:
        return (t - beats[0]) / (beats[1] - beats[0])
    if t >= beats[-1]:
        return len(beats) - 1 + (t - beats[-1]) / (beats[-1] - beats[-2])
    return float(np.interp(t, beats, np.arange(len(beats))))


def roll(notes, beats, steps, offset_steps=0):
    r = np.full(steps, -1, dtype=np.int32)
    for s, e, p in notes:
        a = int(round(to_beats(s, beats) * SPB)) + offset_steps + 64
        b = max(int(round(to_beats(e, beats) * SPB)) + offset_steps + 64, a + 1)
        r[max(a, 0):max(min(b, steps), 0)] = p
    return r


def metrics(o, c):
    both = (o >= 0) & (c >= 0)
    n_both = int(both.sum())
    pc = float(((o[both] - c[both]) % 12 == 0).mean()) if n_both else 0.0
    recall = float(n_both / max((o >= 0).sum(), 1))
    extra = float(((c >= 0) & (o < 0)).sum() / max((c >= 0).sum(), 1))
    agree = both & ((o - c) % 12 == 0)
    octave = float(np.median(c[agree] - o[agree])) if agree.any() else None
    total = ok = 0
    for i in range(0, len(o), 4 * SPB):
        oo, cc = o[i:i + 4 * SPB], c[i:i + 4 * SPB]
        b = (oo >= 0) & (cc >= 0)
        if (oo >= 0).sum() >= 2 and b.sum() >= 2:
            total += 1
            ok += int(((oo[b] - cc[b]) % 12 == 0).mean() >= 0.6)
    return {"pc_agreement": round(pc, 3), "vocal_recall": round(recall, 3), "vocal_extra": round(extra, 3),
            "bars_matching": ok, "bars_compared": total, "bars_matching_ratio": round(ok / total, 3) if total else None,
            "octave_offset_semitones": octave, "steps_both": n_both}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("cover", type=Path)
    parser.add_argument("--limit-seconds", type=float, default=None, help="only original notes before this time")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.limit_seconds is not None and args.limit_seconds <= 0:
        parser.error("--limit-seconds must be positive")
    ob, cb = load_beats(args.original), load_beats(args.cover)
    on, cn = load_notes(args.original), load_notes(args.cover)
    if args.limit_seconds is not None:
        on = [n for n in on if n[0] < args.limit_seconds]
        cn = [n for n in cn if n[0] < args.limit_seconds + 5]
    steps = int((max(len(ob), len(cb)) + 40) * SPB) + 128
    o = roll(on, ob, steps)
    if args.limit_seconds is not None:
        last = int(round(to_beats(args.limit_seconds, ob) * SPB)) + 64
        o[last:] = -1
    best = None
    for off in range(-12 * SPB, 12 * SPB + 1):
        c = roll(cn, cb, steps, off)
        if args.limit_seconds is not None:
            c[last:] = -1
        m = metrics(o, c)
        key = (m["pc_agreement"] * m["vocal_recall"], -m["vocal_extra"], -abs(off))
        if best is None or key > best[0]:
            best = (key, off, m)
    _, off, m = best
    m["best_offset_beats"] = off / SPB
    m["original_vocal_notes"], m["cover_vocal_notes"] = len(on), len(cn)
    m["tempo_bpm"] = {"original": round(60 / float(np.median(np.diff(ob))), 1),
                      "cover": round(60 / float(np.median(np.diff(cb))), 1)}
    text = json.dumps(m, indent=1, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
