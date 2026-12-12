#!/usr/bin/env python3
"""Download and verify the MiniMax Music 3 Direct-Diffusers model subset.

The public repository also contains SGLang/ComfyUI artifacts (a second Qwen
copy, DAC/FVAE checkpoints, demo audio, and figures).  Direct Diffusers only
needs the seven component directories plus four root metadata files; the
default selection is about 28.5 GB instead of the full repository.  Hugging
Face's cache and local directory writes are resumable: if a transfer is
interrupted, rerun this command without deleting the partial directory.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import MODEL_ID, MODEL_REVISION, default_hf_cache_dir, default_model_path
from backend.model_download import download_snapshot, resolve_download_paths, validate_downloaded_snapshot
from backend.model_snapshot import invalid_json_files, missing_required_files


def _path(value: str | None, default: Path, env_name: str) -> Path:
    return Path(value or os.environ.get(env_name) or default).expanduser()


def validate(local_dir: Path) -> bool:
    missing = missing_required_files(local_dir)
    if missing:
        print(f"[download] incomplete model at {local_dir}", file=sys.stderr)
        print("[download] missing or empty files:", file=sys.stderr)
        for relative in missing:
            print(f"  - {relative}", file=sys.stderr)
    invalid = invalid_json_files(local_dir)
    if invalid:
        print("[download] invalid JSON metadata:", file=sys.stderr)
        for relative in invalid:
            print(f"  - {relative}", file=sys.stderr)
    if missing or invalid:
        return False
    print(f"[download] verified Direct Diffusers components at {local_dir}")
    return True


def download(args: argparse.Namespace) -> int:
    local_dir, cache_dir = resolve_download_paths(local_dir=args.local_dir, cache_dir=args.cache_dir)
    print(f"[download] model      : {MODEL_ID}")
    print(f"[download] revision   : {args.revision}")
    print(f"[download] local dir  : {local_dir}")
    print(f"[download] HF cache   : {cache_dir}")
    print(f"[download] selection  : {'full repository' if args.full else 'Direct Diffusers subset (~28.5 GB)'}")

    if args.check:
        return 0 if validate(local_dir) else 2

    try:
        download_snapshot(local_dir=local_dir, cache_dir=cache_dir, revision=args.revision, full=args.full)
    except Exception as exc:  # noqa: BLE001 - preserve actionable Hub error
        print(f"[ERROR] model download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("[download] Rerun the same command to resume; do not delete the HF cache.", file=sys.stderr)
        return 2
    return 0 if validate(local_dir) else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", help=f"destination (default: {default_model_path()})")
    parser.add_argument("--cache-dir", help=f"Hugging Face cache (default: {default_hf_cache_dir()})")
    parser.add_argument(
        "--revision",
        default=MODEL_REVISION,
        help=f"Hub revision (default: pinned {MODEL_REVISION})",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="download the full repository, including SGLang/ComfyUI artifacts (much larger)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only verify required Direct Diffusers files; do not contact Hugging Face",
    )
    args = parser.parse_args()
    return download(args)


if __name__ == "__main__":
    raise SystemExit(main())
