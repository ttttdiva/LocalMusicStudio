"""Local model snapshot receipts; never downloads or follows remote model code."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

MANIFEST_NAME = "localmusicstudio-snapshot.json"


def missing_model_files(root: Path | None, model_id: str) -> list[str]:
    """Check required loader inputs, including every indexed encoder shard."""
    if model_id != "Qwen/Qwen2.5-Omni-3B":
        weight = {"tencent/AuK": "auk_base.safetensors", "tencent/AuK-Flash": "auk_flash.safetensors"}[model_id]
        names = ["config.yaml", weight, "vae.safetensors"]
    else:
        names = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"]
        index = root / "model.safetensors.index.json" if root is not None else None
        if index is not None and index.is_file():
            try:
                if index.stat().st_size > 4 * 1024 * 1024:
                    raise ValueError("oversized index")
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if not shards or any(not isinstance(s, str) or Path(s).name != s or "/" in s or "\\" in s or ":" in s or s in {".", ".."} for s in shards):
                    raise ValueError("invalid shard names")
                names.extend(sorted(shards))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                return ["model.safetensors.index.json (invalid)"]
        else:
            names.append("model.safetensors")
    return [name for name in names if root is None or not (root / name).is_file() or (root / name).stat().st_size == 0]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_snapshot(directory: Path, model_id: str, *, verify_hashes: bool = False) -> dict:
    """Return observed identity only when a complete receipt is present.

    Hand-installed directories remain usable without a receipt, but are
    explicitly reported as revision-unverified. Receipts do not constitute a
    license grant; the original model/repository terms must also be retained.
    """
    root = directory.expanduser().resolve(strict=True)
    manifest = root / MANIFEST_NAME
    if not manifest.is_file():
        return {"model_id": model_id, "observed_revision": None, "verification": "no_receipt"}
    if manifest.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Model snapshot receipt is too large")
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Unsupported model receipt schema")
    if value.get("model_id") != model_id or not re.fullmatch(r"[a-f0-9]{40}", str(value.get("revision", ""))):
        raise ValueError("Model snapshot receipt has a mismatched model or revision")
    files = value.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= 2000:
        raise ValueError("Model snapshot receipt has no bounded file list")
    seen = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid model receipt file entry")
        name = item.get("path", "")
        relative = Path(name)
        if not name or relative.is_absolute() or name.startswith("/") or ":" in name or ".." in relative.parts or "\\" in name or name in seen:
            raise ValueError("Unsafe or duplicate model receipt path")
        seen.add(name)
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Model receipt path escaped its snapshot")
        if path.stat().st_size != item.get("size_bytes"):
            raise ValueError(f"Model snapshot file size changed: {name}")
        expected = item.get("sha256", "")
        if not re.fullmatch(r"[a-f0-9]{64}", str(expected)):
            raise ValueError("Model receipt contains an invalid SHA-256")
        if verify_hashes and file_sha256(path) != expected:
            raise ValueError(f"Model snapshot integrity check failed: {name}")
    # Every model/config asset that the local loader can consume must be
    # accounted for. Do not claim a pinned snapshot if an unrecorded shard or
    # changed configuration was placed beside it after download.
    for path in root.rglob("*"):
        if not path.is_file() or ".cache" in path.relative_to(root).parts:
            continue
        if path.suffix in {".safetensors", ".json", ".yaml", ".bin", ".model", ".txt"} and path.name != MANIFEST_NAME:
            if path.relative_to(root).as_posix() not in seen:
                raise ValueError(f"Unrecorded model/config asset: {path.name}")
    return {"model_id": model_id, "observed_revision": value["revision"],
            "manifest_sha256": file_sha256(manifest), "verification": "sha256" if verify_hashes else "sizes_only"}
