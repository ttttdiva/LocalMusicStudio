from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.domain_api import router as domain_router
from backend.errors import BackendError


class _Store:
    """Small durable-store double for the API shape tests."""

    def __init__(self) -> None:
        self.runs = {
            "run-a": {"id": "run-a", "project_id": "project", "composition_version_id": "composition", "engine_id": "engine-a", "runtime_profile_id": "profile", "status": "completed", "requested_seed": 1, "timing": {"generation_seconds": 2.0}},
            "run-b": {"id": "run-b", "project_id": "project", "composition_version_id": "composition", "engine_id": "engine-b", "runtime_profile_id": "profile", "status": "completed", "requested_seed": 1, "timing": {"generation_seconds": 2.5}},
        }
        self.artifacts = {
            "artifact-a": {"id": "artifact-a", "run_id": "run-a", "take_id": "take-a", "media_type": "audio/wav", "audio": {"duration": 10.0}},
            "artifact-b": {"id": "artifact-b", "run_id": "run-b", "take_id": "take-b", "media_type": "audio/wav", "audio": {"duration": 10.0}},
        }

    def list_runs(self, *, limit: int = 100, project_id: str | None = None, engine_id: str | None = None) -> list[dict[str, Any]]:
        rows = list(self.runs.values())
        if project_id is not None:
            rows = [row for row in rows if row["project_id"] == project_id]
        if engine_id is not None:
            rows = [row for row in rows if row["engine_id"] == engine_id]
        return rows[:limit]

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self.runs[run_id]

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        return self.artifacts[artifact_id]

    def list_takes(self, run_id: str) -> list[dict[str, Any]]:
        artifact = next(item for item in self.artifacts.values() if item["run_id"] == run_id)
        return [{"id": artifact["take_id"], "run_id": run_id, "ordinal": 0, "artifacts": [artifact]}]


def _app() -> FastAPI:
    app = FastAPI()
    app.state.domain_store = _Store()

    @app.exception_handler(BackendError)
    async def _backend_error(_request, exc: BackendError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content={"code": exc.code, "message": exc.message, "details": exc.details})

    app.include_router(domain_router)
    return app


def test_lab_candidates_and_ids_only_comparison_lifecycle() -> None:
    with TestClient(_app()) as client:
        candidates = client.get("/api/lab/candidates", params={"project_id": "project"})
        assert candidates.status_code == 200
        assert {item["artifact_id"] for item in candidates.json()} == {"artifact-a", "artifact-b"}

        created = client.post(
            "/api/lab/comparisons",
            json={"project_id": "project", "composition_version_id": "composition", "kind": "engine", "candidates": [{"id": "artifact-a"}, {"id": "artifact-b"}], "basis": {"seed": None}},
        )
        assert created.status_code == 201
        comparison = created.json()
        comparison_id = comparison["id"]
        item_id = comparison["items"][0]["id"]

        review = client.patch(f"/api/lab/comparisons/{comparison_id}/items/{item_id}/review", json={"item_id": item_id, "rating": 5, "note": "clear", "favorite": True})
        assert review.status_code == 200
        winner = client.put(f"/api/lab/comparisons/{comparison_id}/winner", json={"winner_item_id": item_id})
        assert winner.status_code == 200
        adoption = client.put(f"/api/lab/comparisons/{comparison_id}/adoption", json={"item_id": item_id, "adopted": True})
        assert adoption.status_code == 200
        assert client.get(f"/api/lab/comparisons/{comparison_id}/events").status_code == 200


def test_lab_comparison_rejects_duplicate_ids_and_oversized_notes() -> None:
    with TestClient(_app()) as client:
        duplicate = client.post("/api/lab/comparisons", json={"candidates": [{"id": "artifact-a"}, {"id": "artifact-a"}], "kind": "engine"})
        assert duplicate.status_code == 422
        comparison = client.post("/api/lab/comparisons", json={"candidates": [{"id": "artifact-a"}, {"id": "artifact-b"}], "kind": "engine"}).json()
        oversized = client.patch(f"/api/lab/comparisons/{comparison['id']}/items/{comparison['items'][0]['id']}/review", json={"item_id": comparison["items"][0]["id"], "note": "x" * 4001})
        assert oversized.status_code == 422
