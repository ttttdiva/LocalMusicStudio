#!/usr/bin/env python3
"""Download explicitly requested AuK snapshots and write verified local receipts.

Run in the API/downloader environment. --check never contacts Hugging Face.
Downloads resume through Hugging Face's cache; this script deletes no weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from backend.audio_edit.model_files import MANIFEST_NAME, file_sha256, inspect_snapshot, missing_model_files

MODELS = {
    "base": ("tencent/AuK", "AuK", ["auk_base.safetensors", "vae.safetensors", "config.yaml"]),
    "flash": ("tencent/AuK-Flash", "AuK-Flash", ["auk_flash.safetensors", "vae.safetensors", "config.yaml"]),
    "encoder": ("Qwen/Qwen2.5-Omni-3B", "Qwen2.5-Omni-3B", ["*.json", "*.safetensors", "*.model", "*.txt"]),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["base", "flash", "both"], default="base")
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("AUK_MODELS_DIR", ROOT / "models")))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    for key in MODELS: parser.add_argument(f"--{key}-revision", default="main", help="Commit/ref resolved to an immutable Hub SHA before download")
    args = parser.parse_args()
    keys = (["base", "flash"] if args.variant == "both" else [args.variant]) + ["encoder"]
    for key in keys:
        model_id, folder, patterns = MODELS[key]
        destination = args.root.expanduser().resolve() / folder
        if not args.check:
            from huggingface_hub import HfApi, snapshot_download
            info = HfApi().model_info(model_id, revision=getattr(args, f"{key}_revision"), files_metadata=True)
            revision = info.sha
            if not revision: raise RuntimeError(f"Hub returned no immutable revision for {model_id}")
            print(f"Downloading {model_id} @ {revision} into {destination}", flush=True)
            allowed = patterns + ["LICENSE*", "README*", "NOTICE*", "*.tiktoken"]
            wanted = {item.rfilename: item for item in (info.siblings or [])
                      if any(fnmatch.fnmatch(item.rfilename, pattern) for pattern in allowed)}
            if not wanted: raise RuntimeError("Hub returned no files for the requested component")
            snapshot_download(repo_id=model_id, revision=revision, local_dir=str(destination),
                cache_dir=str(args.cache_dir) if args.cache_dir else None, allow_patterns=list(wanted))
            for path in destination.rglob("*"):
                relative = path.relative_to(destination)
                if not path.is_file() or ".cache" in relative.parts or path.name in {MANIFEST_NAME, MANIFEST_NAME + ".tmp"}:
                    continue
                if path.suffix in {".safetensors", ".json", ".yaml", ".bin", ".model", ".txt"} and relative.as_posix() not in wanted:
                    raise RuntimeError(f"Old/unrecognized model file remains: {relative}. Nothing was deleted; use a clean component directory.")
            files = []
            for name, metadata in sorted(wanted.items()):
                path = destination / name
                if not path.resolve().is_relative_to(destination) or not path.is_file():
                    raise ValueError("Snapshot contains an external symlink or missing file")
                digest = file_sha256(path)
                lfs = getattr(metadata, "lfs", None)
                expected = getattr(lfs, "sha256", None) if not isinstance(lfs, dict) else lfs.get("sha256")
                if expected and digest != expected:
                    raise RuntimeError(f"Downloaded model file failed the Hub SHA-256 check: {name}")
                blob_id = getattr(metadata, "blob_id", None)
                if not lfs and blob_id and len(blob_id) == 40:
                    data = path.read_bytes()
                    git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                    if git_hash != blob_id: raise RuntimeError(f"Downloaded config failed the Hub Git blob check: {name}")
                files.append({"path": name, "size_bytes": path.stat().st_size, "sha256": digest})
            receipt = {"schema_version": 1, "model_id": model_id, "revision": revision,
                       "downloaded_at": datetime.now(timezone.utc).isoformat(), "files": files}
            temporary = destination / (MANIFEST_NAME + ".tmp")
            temporary.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary.replace(destination / MANIFEST_NAME)
        identity = inspect_snapshot(destination, model_id, verify_hashes=True)
        if identity["verification"] == "no_receipt":
            raise RuntimeError(f"{destination}: no download receipt; cannot verify a manually copied model revision")
        missing = missing_model_files(destination, model_id)
        if missing:
            raise RuntimeError(f"Missing required files for {model_id}: {', '.join(missing)}")
        print(json.dumps(identity, ensure_ascii=False))
    print("Snapshots verified. Keep AUK_MODELS_DIR equal to --root when starting LocalMusicStudio.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"AuK model setup: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
