"""Persist application settings to ``config/settings.json``."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

PERSISTED_FIELDS = (
    "model_id",
    "model_path",
    "hf_cache_dir",
    "output_dir",
    "log_dir",
    "history_retention",
    "memory_mode",
    "device",
    "dtype",
    "host",
    "port",
    "model_source",
)


def settings_path(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[1]
    return root / "config" / "settings.json"


def load_persisted_settings(repo_root: Path | None = None) -> dict[str, Any]:
    path = settings_path(repo_root)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {key: payload[key] for key in PERSISTED_FIELDS if key in payload}


def settings_to_persisted_dict(settings: Any) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for field in PERSISTED_FIELDS:
        value = getattr(settings, field, None)
        if value is None and field != "hf_cache_dir":
            continue
        if field in {"output_dir", "log_dir"} and value is not None:
            data[field] = str(value)
        else:
            data[field] = value
    return data


def save_settings(settings: Any, repo_root: Path | None = None) -> Path:
    """Atomically persist settings (temp file + ``os.replace``)."""

    path = settings_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = settings_to_persisted_dict(settings)
    fd, temp_name = tempfile.mkstemp(prefix=".settings-", suffix=".json", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return path


__all__ = [
    "PERSISTED_FIELDS",
    "settings_path",
    "load_persisted_settings",
    "settings_to_persisted_dict",
    "save_settings",
]
