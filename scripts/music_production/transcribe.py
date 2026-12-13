"""Extract full / melody-only ABC using an installed, trusted SheetSage2 runtime."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TAIL_GRID_ERROR = "cannot be represented on the decoded subbeat grid"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--temp-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mode", choices=("both", "full", "melody_only"), default="both")
    args = p.parse_args()
    audio, model_path, encoder = (x.resolve(strict=True) for x in (args.audio, args.model, args.encoder))
    out, tmp = args.out.resolve(), args.temp_dir.resolve()
    if not audio.is_file() or not model_path.is_dir() or not encoder.is_dir():
        p.error("audio must be a file; model and encoder must be existing directories")
    repo = Path(__file__).resolve().parents[2]
    scratch = (repo / ".local" / "tmp").resolve()
    if not tmp.is_relative_to(scratch) or tmp == scratch:
        p.error("--temp-dir must be a task directory under .local/tmp")
    if any(out == x or out.is_relative_to(x) for x in (model_path, encoder)):
        p.error("do not write into model directories")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("output must be a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(tmp)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel

    data, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("invalid audio samples")
    report = {"audio": str(audio), "sample_rate": rate, "seconds": len(mono) / rate,
              "model": str(model_path), "encoder": str(encoder), "device": args.device, "runs": {}}
    start = time.monotonic()
    model = AutoModel.from_pretrained(str(model_path), base_model_path=str(encoder),
                                    trust_remote_code=True, local_files_only=True).eval().to(args.device)
    report["load_seconds"] = round(time.monotonic() - start, 1)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    modes = ("full", "melody_only") if args.mode == "both" else (args.mode,)
    failed = False
    for name in modes:
        dest = out / name
        dest.mkdir()
        start = time.monotonic()
        padding = 0
        entry = {}
        try:
            try:
                result = model.transcribe(mono, sampling_rate=rate, output_dir=str(dest),
                                          melody_only=name == "melody_only")
            except Exception as exc:
                if TAIL_GRID_ERROR not in str(exc):
                    raise
                padding = 1
                result = model.transcribe(np.pad(mono, (0, rate)), sampling_rate=rate,
                                          output_dir=str(dest), melody_only=name == "melody_only")
            abc = result.get("abc") or ""
            error = result.get("abc_error")
            valid = bool(abc and any(s.startswith("K:") for s in abc.splitlines()) and not error)
            if valid:
                (out / f"{name}.abc").write_text(abc, encoding="utf-8")
            entry.update(abc_chars=len(abc), abc_error=error,
                         warnings=[str(w) for w in result.get("warnings") or []],
                         events=len(result.get("events") or []), valid=valid)
            failed |= not valid
        except Exception as exc:
            entry.update(valid=False, error=str(exc))
            failed = True
        entry.update(seconds=round(time.monotonic() - start, 1), padding_seconds=padding)
        report["runs"][name] = entry
        if args.device.startswith("cuda"):
            report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        (out / "transcribe_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({name: entry}, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
