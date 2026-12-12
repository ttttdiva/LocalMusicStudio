from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backend.config import AppSettings, ModelSource, default_hf_cache_dir, default_model_path
from backend.settings_diff import compute_settings_diff
from backend.settings_store import save_settings


def test_settings_persist_and_reload(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: tmp_path / "settings.json")
    settings = AppSettings.built_in_defaults()
    settings.model_id = "custom/model"
    settings.host = "0.0.0.0"
    settings.port = 9001
    settings.model_source = ModelSource.HUB.value
    save_settings(settings, repo_root=tmp_path)
    loaded = AppSettings.from_persisted_and_env(root=tmp_path)
    assert loaded.model_id == "custom/model"
    assert loaded.host == "0.0.0.0"
    assert loaded.port == 9001
    assert loaded.model_source == ModelSource.HUB.value


def test_settings_atomic_write_uses_replace(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config" / "settings.json"
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: path)
    settings = AppSettings.built_in_defaults()
    save_settings(settings, repo_root=tmp_path)
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "frontend_dist" not in payload
    assert payload["model_path"] == str(default_model_path())


def test_env_override_beats_persisted(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: tmp_path / "settings.json")
    settings = AppSettings.built_in_defaults()
    settings.host = "127.0.0.1"
    settings.port = 8000
    save_settings(settings, repo_root=tmp_path)
    monkeypatch.setenv("MINIMAX_HOST", "10.0.0.5")
    monkeypatch.setenv("MINIMAX_PORT", "7777")
    loaded = AppSettings.from_sources(root=tmp_path)
    assert loaded.host == "10.0.0.5"
    assert loaded.port == 7777


def test_restart_fields_only_for_server_paths() -> None:
    before = AppSettings.built_in_defaults().as_settings_dict()
    after = dict(before)
    after["history_retention"] = "last_10"
    diff = compute_settings_diff(before, after)
    assert diff.changed_fields == ["history_retention"]
    assert diff.restart_required is False
    assert diff.model_reload_required is False

    after["host"] = "0.0.0.0"
    diff = compute_settings_diff(before, after)
    assert "host" in diff.restart_required_fields
    assert diff.restart_required is True

    after = dict(before)
    after["dtype"] = "float16"
    diff = compute_settings_diff(before, after)
    assert diff.model_reload_required is True
    assert diff.restart_required is False


def test_hf_cache_null_clears_to_default_in_settings_update(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr('backend.settings_store.settings_path', lambda repo_root=None: tmp_path / 'settings.json')
    from fastapi.testclient import TestClient

    from backend.app import create_app
    from backend.history import HistoryStore
    from backend.queue import GenerationQueue

    class _Manager:
        pipe = None
        model_id = "mock"
        model_path = "mock"
        hf_cache_path = "/old"
        device = "cuda"
        dtype = "bfloat16"
        memory_mode = "auto"
        model_source = ModelSource.LOCAL

        def preflight(self, *_args, **_kwargs):
            return {"cuda_available": True}

    settings = AppSettings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    manager = _Manager()
    app = create_app(settings, manager=manager, history=HistoryStore(settings.output_dir), queue=GenerationQueue(manager, HistoryStore(settings.output_dir)))
    with TestClient(app) as client:
        response = client.put("/api/settings", json={"hf_cache_path": None})
        assert response.status_code == 200
        assert response.json()["hf_cache_path"] == str(default_hf_cache_dir())
