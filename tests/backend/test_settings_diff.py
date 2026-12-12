from __future__ import annotations

from backend.config import AppSettings
from backend.settings_diff import compute_settings_diff


def test_history_retention_alone_does_not_require_restart() -> None:
    before = AppSettings.built_in_defaults().as_settings_dict()
    after = dict(before)
    after["history_retention"] = "last_50"
    diff = compute_settings_diff(before, after)
    assert diff.changed_fields == ["history_retention"]
    assert diff.restart_required is False
    assert diff.model_reload_required is False


def test_model_source_change_requires_reload_not_restart() -> None:
    before = AppSettings.built_in_defaults().as_settings_dict()
    after = dict(before)
    after["model_source"] = "hub"
    diff = compute_settings_diff(before, after)
    assert diff.model_reload_required is True
    assert diff.restart_required is False


def test_log_dir_change_requires_restart_only() -> None:
    before = AppSettings.built_in_defaults().as_settings_dict()
    after = dict(before)
    after["log_dir"] = "/tmp/other-logs"
    diff = compute_settings_diff(before, after)
    assert diff.restart_required is True
    assert diff.model_reload_required is False
