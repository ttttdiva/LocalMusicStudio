from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import AppSettings
from backend.history import HistoryStore
from backend.model_manager import ModelManager
from backend.queue import GenerationQueue


class _ApiManager:
    pipe = object()
    backend = object()
    dtype = "bfloat16"
    model_id = "mock"
    device = "cuda"
    state = "ready"

    def preflight(self, device=None):
        return {"cuda_available": True, "gpu_name": "Mock GPU", "torch_version": "mock"}

    def status(self):
        return {"state": "ready", "model_id": self.model_id, "model_path": "mock", "device": self.device, "memory_mode": "full", "dtype": self.dtype, "gpu": self.preflight(), "backend": {"loaded": True}}

    def generate_sync(self, **kwargs):
        return np.zeros((1, 2, 8), dtype=np.float32), 44_100, 0.01


def _app(tmp_path, *, frontend_dist: Path | None = None):
    settings = AppSettings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs", frontend_dist=frontend_dist)
    manager = _ApiManager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    return create_app(settings, manager=manager, history=history, queue=queue)


def test_api_health_contract_and_api_404_is_not_html(tmp_path) -> None:
    with TestClient(_app(tmp_path)) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/system").json()["cuda_available"] is True
        assert client.get("/api/does-not-exist").status_code == 404
        assert client.get("/api/does-not-exist").headers["content-type"].startswith("application/json")
        assert client.get("/api/model/status").json()["state"] == "ready"


def test_production_static_index_assets_and_spa_fallback(tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>music</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
    with TestClient(_app(tmp_path, frontend_dist=dist)) as client:
        assert client.get("/").text == "<html>music</html>"
        assert client.get("/assets/app.js").text == "console.log('ok')"
        assert client.get("/studio").text == "<html>music</html>"


def test_unbuilt_frontend_returns_explicit_json_404(tmp_path) -> None:
    with TestClient(_app(tmp_path, frontend_dist=tmp_path / "missing-dist")) as client:
        response = client.get("/")
        assert response.status_code == 404
        assert response.json()["code"] == "frontend_not_built"


def test_settings_updates_retention_and_history_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: tmp_path / "settings.json")
    with TestClient(_app(tmp_path)) as client:
        new_output = tmp_path / "new-output"
        response = client.put(
            "/api/settings",
            json={"output_dir": str(new_output), "history_retention": "Keep the last 10", "host": "0.0.0.0"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["history_retention"] == "last_10"
        assert payload["restart_required"] is True
        assert Path(client.app.state.history.root) == new_output.resolve()
        invalid = client.put("/api/settings", json={"history_retention": "keep 999"})
        assert invalid.status_code == 422


def test_settings_are_future_defaults_and_do_not_mutate_live_model_status(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.settings_store.settings_path", lambda repo_root=None: tmp_path / "settings.json")
    with TestClient(_app(tmp_path)) as client:
        response = client.put(
            "/api/settings",
            json={"model_id": "future/model", "device": "cuda:1", "dtype": "float16", "memory_mode": "full"},
        )
        assert response.status_code == 200
        assert response.json()["model_id"] == "future/model"
        status = client.get("/api/model/status").json()
        assert status["model_id"] == "mock"
        assert status["device"] == "cuda"
        assert status["dtype"] == "bfloat16"


@pytest.mark.parametrize("payload", [{"device": "cpu"}, {"device": "cuda:bad"}, {"dtype": "float32"}])
def test_settings_reject_unsupported_device_or_dtype(tmp_path, payload) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.put("/api/settings", json=payload)
        assert response.status_code == 422


def test_compute_settings_are_rejected_during_generation(tmp_path) -> None:
    app = _app(tmp_path)
    app.state.manager.state = "generating"
    with TestClient(app) as client:
        response = client.put("/api/settings", json={"dtype": "float16"})
        assert response.status_code == 409
        assert response.json()["code"] == "settings_change_blocked"


def test_model_load_cuda_preflight_error_keeps_structured_status(tmp_path) -> None:
    settings = AppSettings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    manager = ModelManager(model_path=tmp_path / "missing-model")
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    with TestClient(create_app(settings, manager=manager, history=history, queue=queue)) as client:
        response = client.post(
            "/api/model/load",
            json={"model_id": "mock/model", "device": "cuda", "dtype": "bfloat16", "memory_mode": "full"},
        )
        assert response.status_code == 503
        assert response.json()["code"] == "cuda_unavailable"


@pytest.mark.parametrize("method", ["get", "delete"])
def test_history_malformed_id_is_structured_404(tmp_path, method: str) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = getattr(client, method)("/api/history/%2E%2E")
        assert response.status_code == 404
        assert response.headers["content-type"].startswith("application/json")


def test_model_unload_rejects_queued_jobs_then_succeeds(tmp_path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        first = client.post("/api/jobs", json={"caption": "c", "lyrics": "words", "duration": 10, "seed": 1})
        second = client.post("/api/jobs", json={"caption": "c", "lyrics": "words", "duration": 10, "seed": 2})
        assert first.status_code == second.status_code == 200
        blocked = client.post("/api/model/unload")
        assert blocked.status_code == 409
        assert blocked.json()["code"] == "queue_busy"
        client.post(f"/api/jobs/{second.json()['id']}/cancel")
