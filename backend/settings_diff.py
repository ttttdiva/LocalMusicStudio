"""Diff helpers for settings updates (restart / model reload hints)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RESTART_REQUIRED_FIELDS = frozenset({"host", "port", "log_dir", "frontend_dist"})
MODEL_RELOAD_REQUIRED_FIELDS = frozenset(
    {"model_id", "model_path", "hf_cache_path", "hf_cache_dir", "device", "dtype", "memory_mode", "model_source"}
)


@dataclass(frozen=True, slots=True)
class SettingsDiff:
    changed_fields: list[str]
    restart_required_fields: list[str]
    model_reload_required_fields: list[str]
    restart_required: bool
    model_reload_required: bool


def _normalize_field(name: str) -> str:
    if name == "hf_cache_dir":
        return "hf_cache_path"
    return name


def _values_equal(before: Any, after: Any, *, path_field: bool = False) -> bool:
    if path_field:
        from pathlib import Path

        def canonical(value: Any) -> str | None:
            if value is None:
                return None
            return str(Path(value).expanduser().resolve())

        return canonical(before) == canonical(after)
    return before == after


def compute_settings_diff(before: dict[str, Any], after: dict[str, Any]) -> SettingsDiff:
    changed: list[str] = []
    for key in sorted(set(before) | set(after)):
        normalized = _normalize_field(key)
        path_field = normalized in {"model_path", "hf_cache_path", "output_dir", "log_dir", "frontend_dist"}
        if not _values_equal(before.get(key), after.get(key), path_field=path_field):
            if normalized not in changed:
                changed.append(normalized)
    restart_fields = [field for field in changed if field in RESTART_REQUIRED_FIELDS]
    reload_fields = [field for field in changed if field in MODEL_RELOAD_REQUIRED_FIELDS]
    return SettingsDiff(
        changed_fields=changed,
        restart_required_fields=restart_fields,
        model_reload_required_fields=reload_fields,
        restart_required=bool(restart_fields),
        model_reload_required=bool(reload_fields),
    )


__all__ = [
    "RESTART_REQUIRED_FIELDS",
    "MODEL_RELOAD_REQUIRED_FIELDS",
    "SettingsDiff",
    "compute_settings_diff",
]
