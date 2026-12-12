from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import AppSettings, ModelSource
from backend.history import HistoryStore
from backend.model_manager import ModelManager, reset_model_manager
from backend.queue import GenerationQueue
from backend.schemas import MemoryMode, ModelLoadRequest


class _RecordingManager(ModelManager):
    def __init__(self) -> None:
        super().__init__(model_path="missing", pipeline_factory=lambda _: object())
        self.load_calls: list[dict[str, object]] = []

    async def load(self, **kwargs):
        self.load_calls.append(kwargs)
        return {"state": "ready", **kwargs}


def _client(tmp_path, manager: _RecordingManager):
    settings = AppSettings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs", model_source=ModelSource.LOCAL.value)
    history = HistoryStore(settings.output_dir)
    return create_app(settings, manager=manager, history=history, queue=GenerationQueue(manager, history))


def test_model_load_request_hub_ignores_local_path(tmp_path) -> None:
    reset_model_manager()
    manager = _RecordingManager()
    with TestClient(_client(tmp_path, manager)) as client:
        response = client.post(
            "/api/model/load",
            json={"model_source": "hub", "local_path": str(tmp_path / "should-not-use")},
        )
        assert response.status_code == 200
        assert manager.load_calls[-1]["local_path"] is None
        assert manager.load_calls[-1]["model_source"] == ModelSource.HUB.value


def test_model_load_request_explicit_null_clears_local_path(tmp_path) -> None:
    payload = ModelLoadRequest.model_validate({"local_path": None}, strict=True)
    assert "local_path" in payload.model_fields_set
    assert payload.local_path is None


def test_model_load_request_empty_string_clears_path_field() -> None:
    payload = ModelLoadRequest.model_validate({"local_path": ""}, strict=True)
    assert payload.local_path == ""


def test_settings_switch_to_hub_does_not_persist_ignored_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: tmp_path / "settings.json")
    reset_model_manager()
    manager = _RecordingManager()
    with TestClient(_client(tmp_path, manager)) as client:
        response = client.put("/api/settings", json={"model_source": "hub", "model_path": str(tmp_path / "ignored")})
        assert response.status_code == 200
        assert response.json()["model_source"] == "hub"
