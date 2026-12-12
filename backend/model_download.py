"""Model download helpers shared by ModelManager and scripts."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    ENGINE_ID,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    MODEL_REVISION,
    default_hf_cache_dir,
    default_model_path,
)
from .model_snapshot import DIRECT_DIFFUSERS_PATTERNS, missing_snapshot_components, snapshot_complete


INSTALLATION_MARKER_NAME = ".localmusicstudio-installation.json"


def write_installation_marker(
    path: str | Path,
    *,
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
) -> Path:
    """Atomically write the identity of a successfully installed snapshot.

    The marker is deliberately written only by the download/validation path;
    merely discovering an existing local snapshot must not fabricate an
    observed revision.
    """

    root = Path(path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    marker = root / INSTALLATION_MARKER_NAME
    tmp = marker.with_name(f"{marker.name}.tmp")
    payload = {
        "schema_version": 1,
        "engine_id": ENGINE_ID,
        "installation_id": MODEL_INSTALLATION_ID,
        "model_id": model_id,
        "revision": revision,
    }

    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, marker)
    finally:
        tmp.unlink(missing_ok=True)

    return marker


def read_installation_marker(path: str | Path) -> dict[str, Any] | None:
    """Read and validate an installation identity marker, if present."""

    marker = Path(path).expanduser().resolve() / INSTALLATION_MARKER_NAME
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != 1:
        return None
    if payload.get("engine_id") != ENGINE_ID:
        return None
    if payload.get("installation_id") != MODEL_INSTALLATION_ID:
        return None
    if not isinstance(payload.get("model_id"), str):
        return None
    if not isinstance(payload.get("revision"), str):
        return None

    return payload


@dataclass(slots=True)
class DownloadProgress:
    state: str = "idle"
    destination: str | None = None
    cache_dir: str | None = None
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    message: str | None = None
    error: dict[str, Any] | None = None
    progress: dict[str, Any] | None = None


def resolve_download_paths(
    *,
    local_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[str, str]:
    destination = Path(local_dir or default_model_path()).expanduser().resolve()
    cache = Path(cache_dir or default_hf_cache_dir() or Path.home() / ".cache" / "huggingface").expanduser().resolve()
    return str(destination), str(cache)


def download_snapshot(
    *,
    local_dir: str | Path,
    cache_dir: str | Path,
    revision: str = MODEL_REVISION,
    full: bool = False,
) -> None:
    from huggingface_hub import snapshot_download

    destination = Path(local_dir).expanduser()
    cache = Path(cache_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": MODEL_ID,
        "revision": revision,
        "local_dir": str(destination),
        "cache_dir": str(cache),
    }
    if not full:
        kwargs["allow_patterns"] = list(DIRECT_DIFFUSERS_PATTERNS)
    snapshot_download(**kwargs)


def validate_downloaded_snapshot(path: str | Path) -> tuple[bool, list[str]]:
    issues = missing_snapshot_components(path)
    return not issues, issues


class ModelDownloadManager:
    """Legacy async wrapper kept for app routes that delegate to ModelManager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._manager: Any | None = None

    def bind(self, manager: Any) -> None:
        self._manager = manager

    def status(self) -> dict[str, Any]:
        if self._manager is None:
            return {"state": "idle"}
        return self._manager.download_status()

    async def start(self, *, local_dir: str | Path, cache_dir: str | Path | None = None) -> dict[str, Any]:
        if self._manager is None:
            raise RuntimeError("ModelDownloadManager is not bound to a ModelManager")
        return await self._manager.download(local_dir=local_dir, cache_dir=cache_dir)


_download_manager: ModelDownloadManager | None = None
_download_lock = threading.Lock()


def get_download_manager() -> ModelDownloadManager:
    global _download_manager
    with _download_lock:
        if _download_manager is None:
            _download_manager = ModelDownloadManager()
        return _download_manager


__all__ = [
    "DownloadProgress",
    "INSTALLATION_MARKER_NAME",
    "ModelDownloadManager",
    "download_snapshot",
    "get_download_manager",
    "read_installation_marker",
    "resolve_download_paths",
    "validate_downloaded_snapshot",
    "write_installation_marker",
]
