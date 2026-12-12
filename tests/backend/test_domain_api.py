from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import AppSettings
from backend.domain_store import DomainStore
from backend.history import HistoryStore
from backend.queue import GenerationQueue


class _ApiManager:
    pipe = object()
    backend = object()
    dtype = "bfloat16"
    model_id = "MiniMaxAI/MiniMax-Music3"
    device = "cuda"
    state = "ready"

    def __init__(self, *, block: bool = False) -> None:
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()

    def preflight(self, device=None):
        return {
            "cuda_available": True,
            "gpu_name": "Mock GPU",
            "torch_version": "mock",
        }

    def status(self):
        return {
            "state": "ready",
            "engine_id": "minimax-music3",
            "model_id": self.model_id,
            "model_path": "mock",
            "model_source": "local",
            "model_revision": "model-pin",
            "model_observed_revision": None,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": "full",
            "requested_memory_mode": "auto",
            "gpu": self.preflight(),
            "backend": {"loaded": True},
        }

    def generate_sync(self, **kwargs):
        self.started.set()
        if self.block:
            assert self.release.wait(timeout=5)
        return np.zeros((1, 2, 80), dtype=np.float32), 8_000, 0.01


def _app(tmp_path, *, block: bool = False):
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        frontend_dist=tmp_path / "missing-dist",
    )
    manager = _ApiManager(block=block)
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    domain_store = DomainStore(tmp_path / "state" / "localmusicstudio.sqlite3")
    app = create_app(
        settings,
        manager=manager,
        history=history,
        queue=queue,
        domain_store=domain_store,
    )
    return app, manager


def _valid_task(**extra):
    payload = {
        "caption": "  exact caption\r\n",
        "lyrics": "[Verse]\r\nexact words\r\n",
        "duration": 10,
        "seed": 1,
        "instrumental": False,
        "type": "full",
    }
    payload.update(extra)
    return payload


def test_domain_api_project_run_and_error_contracts(tmp_path, mock_gpu_probe) -> None:
    app, _manager = _app(tmp_path)
    with TestClient(app) as client:
        project = client.post("/api/projects", json={"name": "Project"})
        assert project.status_code == 201
        project_id = project.json()["id"]

        composition = client.post(
            f"/api/projects/{project_id}/compositions",
            json={
                "caption": "  exact caption\r\n",
                "lyrics": "[Verse]\r\nexact words\r\n",
                "references": [],
                "creative_snapshot": {"concept": "test"},
            },
        )
        assert composition.status_code == 201

        extra = client.post(
            "/api/runs",
            json={
                "engine_id": "minimax-music3",
                "task": _valid_task(unsupported_field=True),
            },
        )
        assert extra.status_code == 422
        assert extra.json()["code"] == "unsupported_task_fields"
        assert extra.json()["details"]["fields"] == ["unsupported_field"]

        wrong_task = client.post(
            "/api/runs",
            json={
                "engine_id": "minimax-music3",
                "task_type": "minimax-music3.not-real",
                "task": _valid_task(),
            },
        )
        assert wrong_task.status_code == 422
        assert wrong_task.json()["code"] == "unsupported_task_type"

        missing = client.get("/api/runs/does-not-exist")
        assert missing.status_code == 404
        assert missing.json()["code"] == "run_not_found"
        assert client.get("/api/artifacts/does-not-exist").status_code == 404

        submitted = client.post(
            "/api/runs",
            json={
                "project_id": project_id,
                "composition_version_id": composition.json()["id"],
                "engine_id": "minimax-music3",
                "task": _valid_task(),
            },
        )
        assert submitted.status_code == 202
        run_id = submitted.json()["id"]
        assert submitted.json()["requested_payload"]["caption"] == "  exact caption\r\n"

        for _ in range(100):
            run = client.get(f"/api/runs/{run_id}").json()
            if run["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.01)
        assert run["status"] == "completed"
        assert client.get(f"/api/runs/{run_id}/events").status_code == 200
        assert client.get(f"/api/runs/{run_id}/takes").json()

        # Compatibility history stays readable through the original endpoint.
        history = client.get("/api/history")
        assert history.status_code == 200
        assert any(item.get("run", {}).get("id") == run_id for item in history.json())

        # Existing MiniMax compatibility request still forbids engine_id.
        compatibility = client.post(
            "/api/jobs",
            json={**_valid_task(), "engine_id": "minimax-music3"},
        )
        assert compatibility.status_code == 422


def test_generic_minimax_active_cancel_remains_409(tmp_path, mock_gpu_probe) -> None:
    app, manager = _app(tmp_path, block=True)
    with TestClient(app) as client:
        submitted = client.post(
            "/api/runs",
            json={
                "engine_id": "minimax-music3",
                "task": _valid_task(),
            },
        )
        assert submitted.status_code == 202
        run_id = submitted.json()["id"]
        assert manager.started.wait(timeout=2)

        queued = client.post(
            "/api/runs",
            json={
                "engine_id": "minimax-music3",
                "task": _valid_task(seed=2),
            },
        )
        assert queued.status_code == 202
        queued_cancel = client.post(
            f"/api/runs/{queued.json()['id']}/cancel"
        )
        assert queued_cancel.status_code == 200
        assert queued_cancel.json()["status"] == "cancelled"

        cancelled = client.post(f"/api/runs/{run_id}/cancel")
        assert cancelled.status_code == 409
        assert cancelled.json()["code"] == "job_cancellation_unsupported"

        manager.release.set()
        for _ in range(100):
            status = client.get(f"/api/runs/{run_id}").json()["status"]
            if status in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.01)
        assert status == "completed"
